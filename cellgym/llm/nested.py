"""Nested rollout search on the classical rule: spend the tries where the rule leaves a choice.

    python -m cellgym.llm.nested --extra name=dir:part ... [--rollouts 2] [--passes 4] [--jobs 7] [--out FILE.jsonl]

The classical placer (cellgym.llm.classical) spends N tries as N independent random placements. This spends
them as lookahead instead (level-1 nested Monte-Carlo search, no model): a placement is built once, and at
every step where the rule's shortlist (cellgym.llm.hybrid.Guide) has more than one column, each option is
completed --rollouts times at random under the same rule. The best completed placement seen so far is
remembered and its move is followed, so the result never gets worse along the way. One pass costs about
decisions x options x rollouts completions; --passes repeats it with new random numbers and keeps the best.

Per set: mean breaks of the best placement after each pass, with the mean number of completions spent, to be
read against the classical placer's best of the same number of tries. --objective dens:T changes what "best"
means: first a channel density of at most T (the template has 8 tracks), then fewest breaks. --out writes the best placement per
pass in the row format of cellgym.llm.infer (sample = pass), replayed through fmt.Placer first.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import time
import zlib
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean

from cellgym.llm import fmt as F
from cellgym.llm.hybrid import Guide
from cellgym.llm.infer import load_sets


def finished(gd: Guide) -> bool:
    return gd.pend is None and (gd.mn, gd.mp) == gd.s.full


def rollout(gd: Guide, rng: random.Random, cols: list, cap: int) -> int:
    """Complete `gd` at random under the rule (gd and cols are changed); breaks, or 10**6 at the step cap."""
    while not finished(gd):
        if len(cols) > cap:
            return 10 ** 6
        c = rng.choice(gd.shortlist())
        gd.step(c)
        cols.append(c)
    return max(gd.breaks, 0)


def make_key(objective: str):
    """Cost of a finished placement, smaller is better. "breaks": breaks only. "dens:T": first bring the
    channel density (cellgym.llm.congest.density) down to T, then fewest breaks, then lowest density."""
    if objective == "breaks":
        return lambda b, cols: (b,)
    from cellgym.llm.congest import density
    t = int(objective.split(":")[1])

    def key(b, cols):
        d = density(cols) if b < 10 ** 6 else 10 ** 6
        return (max(d - t, 0), b, d)
    return key


def one_pass(nl: dict, rng: random.Random, n_roll: int, key=lambda b, cols: (b,)):
    """(cost key, columns, completions spent) of one nested pass."""
    cap = 4 * len(nl["devices"]) + 4
    gd, cols = Guide(nl), []
    best, best_cols, spent = (10 ** 7,), None, 0
    while not finished(gd) and len(cols) <= cap:
        short = gd.shortlist()
        if len(short) > 1:
            for c in short:
                for _ in range(n_roll):
                    g2, c2 = copy.copy(gd), cols + [c]
                    g2.step(c)
                    b = key(rollout(g2, rng, c2, cap), c2)
                    spent += 1
                    if b < best:
                        best, best_cols = b, c2
            c = best_cols[len(cols)]
        else:
            c = short[0]
        gd.step(c)
        cols.append(c)
    if best_cols is None:               # no choice anywhere: the single forced placement
        best, best_cols, spent = key(max(gd.breaks, 0), cols), cols, 1
    return best, best_cols, spent


def _cell(job):
    s, c, nl, n_roll, passes, objective = job
    from cellgym.llm.bound import breaks
    from cellgym.llm.congest import density
    rng, key = random.Random(zlib.crc32(c.encode())), make_key(objective)
    out, best, keep, total, t0 = [], (10 ** 7,), None, 0, time.time()
    for _ in range(passes):
        b, cols, spent = one_pass(nl, rng, n_roll, key)
        total += spent
        p = F.Placer(nl)
        ok = all(p.step(tuple(x)) for x in cols) and p.done()
        if ok and b < best:
            best, keep = b, cols
        out.append((breaks(keep) if keep else 10 ** 6, total, keep, density(keep) if keep else None))
    return s, c, out, time.time() - t0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--extra", nargs="+", required=True)
    ap.add_argument("--rollouts", type=int, default=2)
    ap.add_argument("--passes", type=int, default=4)
    ap.add_argument("--objective", default="breaks", help="breaks | dens:T")
    ap.add_argument("--jobs", type=int, default=7)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    extra = [tuple(x.split("=", 1)) for x in a.extra]
    sets = load_sets([n for n, _ in extra], extra)
    jobs = [(s, c, nl, a.rollouts, a.passes, a.objective) for s in sets for c, nl in sets[s][0].items()]
    jobs.sort(key=lambda j: -len(j[2]["devices"]))
    res, secs = defaultdict(dict), defaultdict(list)
    with ProcessPoolExecutor(a.jobs) as ex:
        for s, c, out, dt in ex.map(_cell, jobs):
            res[s][c] = out
            secs[s].append(dt)
    print("| set | cells | " + " | ".join(f"pass {i + 1}: breaks / density (completions)" for i in range(a.passes)) + " | s per cell |")
    print("|" + "---|" * (3 + a.passes))
    for s in sets:
        r = res[s]
        print(f"| {s} | {len(r)} | " + " | ".join(
            f"{mean(v[i][0] for v in r.values()):.2f} / {mean(v[i][3] for v in r.values()):.1f} ({mean(v[i][1] for v in r.values()):.0f})" for i in range(a.passes))
            + f" | {mean(secs[s]):.1f} |")
    if a.out:
        with open(a.out, "w") as f:
            for s in sets:
                for c, out in res[s].items():
                    for i, (b, total, cols, d) in enumerate(out):
                        f.write(json.dumps({"set": s, "cell": c, "sample": i, "status": "done" if cols else "stuck",
                                            "cols": cols or [], "breaks": b, "density": d, "completions": total}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
