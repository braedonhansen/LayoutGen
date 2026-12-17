"""Picker labels that say which option is better: per-option rollout values at each decision.

    python -m cellgym.llm.valuedata --plans out/synthbig/plans.jsonl --out out/llm/data_val1
        [--rollouts 6] [--passes 2] [--objective breaks|dens] [--rename 0.9] [--max-cells N] [--jobs 7]

cellgym.llm.hybriddata labels a decision with the column one good placement happened to take there, which is
a noisy teacher: several columns may be as good, and the one taken says nothing against the others. Here the
netlist alone is used (the placements in --plans are ignored). Each cell is placed by the nested rollout
search of cellgym.llm.nested, and at every step where the rule's shortlist has two or more columns each
option is completed --rollouts times at random under the rule; an option's value is its best completion
(breaks; with --objective dens the pair (breaks, channel density)). If the options do not all tie, one
example is written per option whose value equals the best: prompt = fmt.Placer.state(), target = the column.
Decisions where every option ties carry no information and are dropped. The search then follows the best
placement seen so far, so the states are those of a good placement.

--passes repeats this per cell with new random numbers (and a new renaming for train cells). Cells are split
95 / 5 into train / val by id as in hybriddata. Writes step_train.jsonl, step_val.jsonl, manifest.json.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import time
import zlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from cellgym.llm import fmt as F


def _cell(job):
    nl0, n_roll, passes, objective, rename, seed = job
    from cellgym.llm.congest import density
    from cellgym.llm.hybrid import Guide
    from cellgym.llm.nested import finished, rollout
    rng = random.Random(zlib.crc32(f"{nl0['id']}/{seed}".encode()))
    split = "val" if zlib.crc32(nl0["id"].encode()) % 20 == 0 else "train"
    dens = objective == "dens"
    key = (lambda b, cols: (b, density(cols) if b < 10 ** 6 else 10 ** 6)) if dens else (lambda b, cols: (b,))
    out, stat = [], Counter()
    for _ in range(passes):
        nl = nl0
        if split == "train" and rng.random() < rename:
            L, N = F.rename_map(nl0, rng)
            nl = F.renamed_netlist(nl0, L, N)
        cap = 4 * len(nl["devices"]) + 4
        p, gd, cols = F.Placer(nl), Guide(nl), []
        best, best_cols = (10 ** 7,), None
        while not finished(gd) and len(cols) <= cap:
            legal = set(p.legal())
            short = [c for c in gd.shortlist() if c in legal] or gd.shortlist()
            if len(short) > 1:
                stat["decisions"] += 1
                val = {}
                for c in short:
                    for _r in range(n_roll):
                        g2, c2 = copy.copy(gd), cols + [c]
                        g2.step(c)
                        v = key(rollout(g2, rng, c2, cap), c2)
                        val[c] = min(val.get(c, v), v)
                        if v < best:
                            best, best_cols = v, c2
                top = min(val.values())
                good = [c for c in short if val[c] == top]
                if len(good) < len(short):
                    stat["informative"] += 1
                    state = p.state()
                    for c in good:
                        out.append((state, " " + F.col_text(c)))
                c = best_cols[len(cols)]
            else:
                c = short[0]
            if not p.step(c):
                stat["illegal"] += 1
                break
            gd.step(c)
            cols.append(c)
        stat["passes"] += 1
        stat["breaks"] += max(gd.breaks, 0)
    stat["examples"] = len(out)
    return split, out, stat


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plans", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--rollouts", type=int, default=6)
    ap.add_argument("--passes", type=int, default=2)
    ap.add_argument("--objective", choices=["breaks", "dens"], default="breaks")
    ap.add_argument("--rename", type=float, default=0.9)
    ap.add_argument("--max-cells", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=7)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    t0 = time.time()
    cells = {}
    for f in a.plans:
        for l in f.read_text().splitlines():
            r = json.loads(l)
            cells[r["id"]] = r["netlist"]
    ids = sorted(cells)
    if a.max_cells:
        random.Random(a.seed).shuffle(ids)
        ids = sorted(ids[:a.max_cells])
    jobs = [(cells[c], a.rollouts, a.passes, a.objective, a.rename, a.seed) for c in ids]
    a.out.mkdir(parents=True, exist_ok=True)
    files = {s: open(a.out / f"step_{s}.jsonl", "w", newline="\n") for s in ("train", "val")}
    n, stat = Counter(), Counter()
    with ProcessPoolExecutor(a.jobs) as ex:
        for i, (split, out, st) in enumerate(ex.map(_cell, jobs, chunksize=4)):
            stat.update(st)
            n[split] += len(out)
            for s, t in out:
                files[split].write(json.dumps({"prompt": s, "target": t}) + "\n")
            if (i + 1) % 500 == 0:
                print(f"{i + 1} / {len(jobs)} cells {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
    for f in files.values():
        f.close()
    m = {"plans": [str(p) for p in a.plans], "cells": len(ids), "rollouts": a.rollouts, "passes": a.passes,
         "objective": a.objective, "rename": a.rename, "state": F.STATE_VERSION, "counts": dict(n), "stats": dict(stat),
         "informative_fraction": round(stat["informative"] / max(1, stat["decisions"]), 3),
         "mean_breaks_of_search": round(stat["breaks"] / max(1, stat["passes"]), 3), "seconds": round(time.time() - t0, 1)}
    (a.out / "manifest.json").write_text(json.dumps(m, indent=1) + "\n", newline="\n")
    print(json.dumps(m, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
