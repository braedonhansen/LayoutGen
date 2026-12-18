"""Route many candidate placements per cell and keep one record per candidate.

    python -m cellgym.llm.routelab --src FILE.jsonl[:K] --extra name=dir:part ... [--sets NAME ...] --out FILE.jsonl
        [--per-cell 16] [--slack 2] [--seed 0] [--jobs 6]

routecmp routes the few candidates a selection rule picks and keeps the best. This keeps everything: it is
the data for two questions. (1) Selection headroom: how much smaller is the best routed candidate than the
one the rule (fewest columns, then lowest channel density) would have picked? (2) Labels for a learned
predictor of routed tracks / area from a placement (cellgym.llm.ranklab).

Per cell: the distinct finished placements among the first K samples with at most --slack breaks more than
the fewest, ordered by (channel density, columns) as `routecmp :dens+S` does. Up to --per-cell are routed:
the first 4 of that order (what the recipe routes) and a seeded random draw from the rest. Each is routed
at its smallest-area track count and checked with the fast checker. Record: set, cell, cols, ncols, density,
rank (position in the rule's order), status, area_um2, tracks, width_nm, height_nm, secs.

Prints, per set, the mean area of: the rule's first candidate, the best of its first 4, and the best of
all routed (the oracle), each relative to the best of the first 4, on cells where the first 4 have a pass.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean

from cellgym.llm.infer import load_sets

_CELLS = {}


def _init(sets):
    global _CELLS
    _CELLS = sets


def _one(job):
    s, c, rank, cols = job
    from cellgym.baselines import common as C
    from cellgym.bench.evaluate import evaluate
    nl, t0 = _CELLS[s][0][c], time.time()
    rec = {"set": s, "cell": c, "rank": rank, "cols": cols, "ncols": len(cols)}
    try:
        rt = C.route_min_area([[tuple(x) for x in cols]], nl)
        ev = evaluate(rt.text, nl)
        if ev.stage == "pass":
            rec.update(status="pass", area_um2=ev.width_nm * ev.height_nm / 1e6, tracks=rt.tracks,
                       width_nm=ev.width_nm, height_nm=ev.height_nm)
        else:
            rec.update(status=ev.stage)
    except C.BaselineError as e:
        rec.update(status="route:" + e.reason)
    except Exception as e:  # noqa: BLE001
        rec.update(status="error:" + type(e).__name__)
    rec["secs"] = round(time.time() - t0, 2)
    return rec


def pick(rows, per_cell, slack, seed, density):
    """[(set, cell, rank, cols)]: see the module docstring."""
    by = defaultdict(dict)
    for r in rows:
        if r.get("status") == "done" and r.get("cols"):
            by[(r["set"], r["cell"])].setdefault(json.dumps(r["cols"]), r["cols"])
    jobs = []
    for (s, c), d in sorted(by.items()):
        n = min(map(len, d.values()))
        pool = sorted((x for x in d.values() if len(x) <= n + 2 * slack), key=lambda x: (density(x), len(x)))
        idx = list(range(len(pool)))
        rest = idx[4:]
        random.Random(f"{seed}/{s}/{c}").shuffle(rest)
        for i in sorted(idx[:4] + rest[:max(0, per_cell - 4)]):
            jobs.append((s, c, i, pool[i]))
    return jobs


def summary(recs):
    by = defaultdict(lambda: defaultdict(list))
    for r in recs:
        by[r["set"]][r["cell"]].append(r)
    print("| set | cells | cells with a pass in the rule's first 4 | candidates routed per cell | pass rate | rule's first / best of first 4 | "
          "oracle / best of first 4 | cells where the oracle is outside the first 4 | route s mean |")
    print("|" + "---|" * 9)
    for s, cells in by.items():
        first, orac, outside, n4 = [], [], 0, 0
        for c, rs in cells.items():
            top = [r for r in rs if r["rank"] < 4 and r["status"] == "pass"]
            if not top:
                continue
            n4 += 1
            b4 = min(r["area_um2"] for r in top)
            r0 = [r for r in rs if r["rank"] == 0 and r["status"] == "pass"]
            if r0:
                first.append(r0[0]["area_um2"] / b4)
            best = min(r["area_um2"] for r in rs if r["status"] == "pass")
            orac.append(best / b4)
            outside += best < b4 - 1e-9
        allr = [r for rs in cells.values() for r in rs]
        print(f"| {s} | {len(cells)} | {n4} | {len(allr) / len(cells):.1f} | {mean(r['status'] == 'pass' for r in allr):.3f} | "
              f"{mean(first):.4f} | {mean(orac):.4f} | {outside} | {mean(r['secs'] for r in allr):.1f} |")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="file.jsonl[:K]")
    ap.add_argument("--extra", nargs="*", default=[])
    ap.add_argument("--sets", nargs="*", default=[], help="standard set names (infer.SETS)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--per-cell", type=int, default=16)
    ap.add_argument("--slack", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--summary-only", action="store_true", help="only print the table for an existing --out")
    a = ap.parse_args(argv)
    if a.summary_only:
        summary([json.loads(l) for l in a.out.read_text().splitlines()])
        return 0
    extra = [tuple(x.split("=", 1)) for x in a.extra]
    sets = load_sets(list(a.sets) + [n for n, _ in extra], extra)
    from cellgym.llm.congest import density
    path, _, k = a.src.rpartition(":") if a.src.rsplit(":", 1)[-1].isdigit() else (a.src, "", "0")
    k = int(k)
    rows = []
    with open(path) as f:
        for l in f:
            r = json.loads(l)
            if r["set"] in sets and (k == 0 or r.get("sample", 0) < k):
                rows.append(r)
    jobs = pick(rows, a.per_cell, a.slack, a.seed, density)
    order = sorted(range(len(jobs)), key=lambda i: -len(jobs[i][3]))       # longest first
    recs = []
    with ProcessPoolExecutor(a.jobs, initializer=_init, initargs=(sets,)) as ex, a.out.open("w") as f:
        for i, rec in enumerate(ex.map(_one, [jobs[i] for i in order])):
            rec["density"] = density(rec["cols"])
            recs.append(rec)
            f.write(json.dumps(rec) + "\n")
            if (i + 1) % 100 == 0:
                f.flush()
                print(f"{i + 1} / {len(jobs)} routed", file=sys.stderr, flush=True)
    summary(recs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
