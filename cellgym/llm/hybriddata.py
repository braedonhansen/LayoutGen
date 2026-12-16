"""Training data for the model as the picker inside the classical placer (cellgym.llm.hybrid).

    python -m cellgym.llm.hybriddata --plans out/synthbig/plans.jsonl --out out/llm/data_hyb1
        [--relabel TRIES --keep 4] [--rename 0.9] [--jobs 8] [--seed 0]

In the hybrid the model is asked only where the rule's shortlist has more than one column. This writes step
examples (prompt = fmt.Placer.state(), target = the column, as cellgym.llm.build does) for exactly those
steps: each labelled placement is replayed through fmt.Placer and hybrid.Guide, and a step becomes an example
only if the shortlist there has two or more columns and the label is one of them. Forced steps are dropped.

Labels: by default the placements in --plans (for out/synthbig: classical best of 1,000, up to 2 per cell,
in the order found). With --relabel N each cell is placed N times by classical.Greedy (smart) and up to --keep
distinct fewest-break placements are kept, lowest channel density first (cellgym.llm.congest.density), so
that among equally short placements the model is shown the ones that are easier to route.

Cells are split 95 / 5 into train / val by id; train cells are renamed with probability --rename as in
cellgym.llm.build. Writes step_train.jsonl, step_val.jsonl, manifest.json.
"""

from __future__ import annotations

import argparse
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
    nl, labels, relabel, keep, rename, seed = job
    from cellgym.llm.classical import Greedy
    from cellgym.llm.congest import density
    from cellgym.llm.hybrid import Guide
    rng = random.Random(zlib.crc32(f"{nl['id']}/{seed}".encode()))
    stat = Counter()
    if relabel:
        g, best, found = Greedy(nl), 10 ** 6, {}
        for _ in range(relabel):
            path = []
            b = g.one(rng, path)
            if b < best:
                best, found = b, {}
            if b == best:
                found.setdefault(tuple(path), None)
        stat["winners"] = len(found)
        labels = sorted(found, key=density)[:keep]
        stat["breaks"] = best
        stat["density"] = sum(map(density, labels))
    split = "val" if zlib.crc32(nl["id"].encode()) % 20 == 0 else "train"
    out = []
    for cols in labels:
        cols, n = [tuple(c) for c in cols], nl
        if split == "train" and rng.random() < rename:
            L, N = F.rename_map(nl, rng)
            f = lambda x: L.get(x, N.get(x, x))     # noqa: E731
            n = F.renamed_netlist(nl, L, N)
            cols = [(c[0], *map(f, c[1:])) for c in cols]
        p, gd = F.Placer(n), Guide(n)
        try:
            for c in cols:
                legal = set(p.legal())
                short = [x for x in gd.shortlist() if x in legal]
                if len(short) > 1 and c in short:
                    out.append((p.state(), " " + F.col_text(c)))
                    stat["decisions"] += 1
                elif len(short) > 1:
                    stat["label_off_shortlist"] += 1
                stat["steps"] += 1
                if not p.step(c):
                    raise ValueError("illegal")
                gd.step(c)
            stat["placements"] += 1
        except (KeyError, StopIteration, ValueError):
            stat["dropped_placements"] += 1
    return split, out, stat


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plans", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--relabel", type=int, default=0)
    ap.add_argument("--keep", type=int, default=4)
    ap.add_argument("--rename", type=float, default=0.9)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    t0 = time.time()
    cells, labels = {}, {}
    for f in a.plans:
        for l in f.read_text().splitlines():
            r = json.loads(l)
            cells[r["id"]] = r["netlist"]
            labels.setdefault(r["id"], []).append(F.plan_columns(r["plan"]))
    jobs = [(cells[c], labels[c], a.relabel, a.keep, a.rename, a.seed) for c in sorted(cells)]
    a.out.mkdir(parents=True, exist_ok=True)
    files = {s: open(a.out / f"step_{s}.jsonl", "w", newline="\n") for s in ("train", "val")}
    n, stat = Counter(), Counter()
    with ProcessPoolExecutor(a.jobs) as ex:
        for i, (split, out, st) in enumerate(ex.map(_cell, jobs, chunksize=8)):
            stat.update(st)
            n[split] += len(out)
            for s, t in out:
                files[split].write(json.dumps({"prompt": s, "target": t}) + "\n")
            if (i + 1) % 1000 == 0:
                print(f"{i + 1} / {len(jobs)} cells {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
    for f in files.values():
        f.close()
    m = {"plans": [str(p) for p in a.plans], "cells": len(cells), "relabel": a.relabel, "keep": a.keep,
         "rename": a.rename, "state": F.STATE_VERSION, "counts": dict(n), "stats": dict(stat),
         "decisions_per_placement": round(stat["decisions"] / max(1, stat["placements"]), 2),
         "seconds": round(time.time() - t0, 1)}
    (a.out / "manifest.json").write_text(json.dumps(m, indent=1) + "\n", newline="\n")
    print(json.dumps(m, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
