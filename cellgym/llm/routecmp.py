"""Route the fewest-column placements of several sample files and compare absolute area per cell.

    python -m cellgym.llm.routecmp --src hybrid32=FILE.jsonl:32 classical1000=FILE2.jsonl:1000:dens+1 ...
        --extra name=dir:part ... [--max-routed 4] [--jobs 8] [--out FILE.json]

For sets with no Euler area reference (the large probes) cellgym.llm.score has nothing to divide by; this
compares sources with each other instead. Per source and cell: among the first K samples (the `:K` suffix, 0 =
all) the finished placements with the fewest columns, up to --max-routed distinct ones in file order, each
routed at its smallest-area track count (baselines.common.route_min_area) and checked with the fast checker
(bench.evaluate). A third suffix picks the candidates instead: `:dens` orders the fewest-column placements
by channel density (lowest first), `:dens+S` also admits placements with up to S more breaks. A cell passes if one of them passes; its area is the smallest passing one.

Per set: cells passing per source, mean columns, mean channel density of the routed candidates
(cellgym.llm.congest.density; the template allows at most 8 channel tracks), and on the cells that pass in every source the mean area
(um^2), mean tracks and the mean per-cell area ratio to the first source. Failure stages are counted per
routed placement.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict  # noqa: F401
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean

from cellgym.llm.infer import load_sets

_CELLS = {}


_TMAX = 0


def _init(sets, max_tracks=0):
    """max_tracks > 0 lifts the template's channel-track limit for this process (an experiment: the taller
    template has no ground-truth DRC behind it)."""
    global _CELLS, _TMAX
    _CELLS, _TMAX = sets, max_tracks
    if max_tracks:
        import cellgym.baselines.common as C
        import cellgym.dsl.plan as P
        import cellgym.dsl.template as T
        T.MAX_CHANNEL_TRACKS = P.MAX_CHANNEL_TRACKS = C.MAX_CHANNEL_TRACKS = max_tracks


def _one(job):
    src, s, c, cols = job
    from cellgym.baselines import common as C
    from cellgym.bench.evaluate import evaluate
    nl, t0 = _CELLS[s][0][c], time.time()
    try:
        rt = (C.route_min_area([[tuple(x) for x in cols]], nl, t_max=_TMAX) if _TMAX
              else C.route_min_area([[tuple(x) for x in cols]], nl))
        ev = evaluate(rt.text, nl)
    except C.BaselineError as e:
        return src, s, c, "route:" + e.reason, None, None, time.time() - t0
    except Exception as e:  # noqa: BLE001
        return src, s, c, "error:" + type(e).__name__, None, None, time.time() - t0
    if ev.stage != "pass":
        return src, s, c, ev.stage, None, None, time.time() - t0
    return src, s, c, "pass", ev.width_nm * ev.height_nm / 1e6, rt.tracks, time.time() - t0


def candidates(rows, mode, max_routed, density):
    """{(set, cell): [placements to route]}. mode "fewcol": the fewest-column placements in file order.
    "dens" / "dens+S": the placements with at most S breaks more than the fewest (2 columns each), ordered
    by (channel density, columns). Distinct placements only, at most max_routed."""
    slack = int(mode.split("+")[1]) if "+" in mode else 0
    by = defaultdict(dict)
    for r in rows:
        if r.get("status") == "done" and r.get("cols"):
            by[(r["set"], r["cell"])].setdefault(json.dumps(r["cols"]), r["cols"])
    out = {}
    for key, d in by.items():
        n = min(map(len, d.values()))
        pool = [c for c in d.values() if len(c) <= n + (2 * slack if mode.startswith("dens") else 0)]
        if mode.startswith("dens"):
            pool.sort(key=lambda c: (density(c), len(c)))
        out[key] = pool[:max_routed]
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", nargs="+", required=True, help="name=file.jsonl[:K[:fewcol|dens|dens+S]]")
    ap.add_argument("--extra", nargs="*", default=[])
    ap.add_argument("--max-routed", type=int, default=4)
    ap.add_argument("--max-tracks", type=int, default=0, help="experiment: allow up to N channel tracks (template limit 8)")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    extra = [tuple(x.split("=", 1)) for x in a.extra]
    sets = load_sets([n for n, _ in extra], extra)
    from cellgym.llm.congest import density
    names, jobs, ncol, dens, cache = [], [], defaultdict(dict), defaultdict(list), {}
    for spec in a.src:
        name, rest = spec.split("=", 1)
        parts = rest.split(":")
        mode = parts.pop() if not parts[-1].isdigit() and len(parts) > 1 and parts[-2].isdigit() else "fewcol"
        k = int(parts.pop()) if parts[-1].isdigit() else 0
        path = ":".join(parts)
        names.append(name)
        if path not in cache:
            cache[path] = [json.loads(l) for l in Path(path).read_text().splitlines()]
        rows = [r for r in cache[path] if r["set"] in sets and (k == 0 or r.get("sample", 0) < k)]
        for key, cand in candidates(rows, mode, a.max_routed, density).items():
            ncol[name][key] = min(len(c) for c in cand)
            for cols in cand:
                dens[(key[0], name)].append(density(cols))
                jobs.append((name, key[0], key[1], cols))
    jobs.sort(key=lambda j: -len(j[3]))         # longest first
    res = defaultdict(lambda: defaultdict(list))
    stages = defaultdict(Counter)
    secs = defaultdict(list)
    with ProcessPoolExecutor(a.jobs, initializer=_init, initargs=(sets, a.max_tracks)) as ex:
        for i, (src, s, c, st, area, trk, dt) in enumerate(ex.map(_one, jobs)):
            stages[(s, src)][st] += 1
            secs[s].append(dt)
            if st == "pass":
                res[(s, src)][c].append((area, trk))
            if (i + 1) % 50 == 0:
                print(f"{i + 1} / {len(jobs)} routed", file=sys.stderr, flush=True)
    print("| set | cells | source | cells passing | mean columns | channel density | on cells passing in all: n | area um^2 | tracks | area / "
          + names[0] + " | failures | route s mean |")
    print("|" + "---|" * 12)
    summ = {}
    for s in sets:
        cells = list(sets[s][0])
        common = [c for c in cells if all(res[(s, n)].get(c) for n in names)]
        best = {n: {c: min(res[(s, n)][c]) for c in common} for n in names}
        for n in names:
            ok = res[(s, n)]
            cols = [ncol[n][(s, c)] for c in cells if (s, c) in ncol[n]]
            fail = {k: v for k, v in stages[(s, n)].items() if k != "pass"}
            row = {"cells": len(cells), "cells_passing": len(ok), "mean_columns": round(mean(cols), 2) if cols else None,
                   "density": round(mean(dens[(s, n)]), 2) if dens[(s, n)] else None, "common": len(common),
                   "area_um2": round(mean(best[n][c][0] for c in common), 3) if common else None,
                   "tracks": round(mean(best[n][c][1] for c in common), 2) if common else None,
                   "area_ratio": round(mean(best[n][c][0] / best[names[0]][c][0] for c in common), 4) if common else None,
                   "failures": fail, "route_secs_mean": round(mean(secs[s]), 1) if secs[s] else None}
            summ[f"{s}/{n}"] = row
            print(f"| {s} | {row['cells']} | {n} | {row['cells_passing']} | {row['mean_columns']} | {row['density']} | {row['common']} | "
                  f"{row['area_um2']} | {row['tracks']} | {row['area_ratio']} | {fail or '-'} | {row['route_secs_mean']} |")
    if a.out:
        a.out.write_text(json.dumps({"src": a.src, "max_routed": a.max_routed, "sets": summ}, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
