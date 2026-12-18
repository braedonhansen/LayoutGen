"""How far are these layouts from hand-made library cells at the same transistor sizes?

The generated cells size transistors up with stack depth; sky130_fd_sc_hd "_1" cells use one size
(nmos 0.65 um, pmos 1.0 um). This re-routes placements already found (routelab records) with every
transistor set to those sizes, and compares area, width and height with the hand-made single-stage
inverting gates (nand, nor, a..oi, o..ai) that have the same number of inputs. Same transistor count
and sizes, not the same logic function. hd sizes come from the PDK's LEF (out/handgap/hd_lef_1.json).

  python -m cellgym.llm.handgap --src out/llm/rank/std.jsonl --sets val test_id ood6_dev ood7_dev ood8_dev \
      --out out/handgap/unit.jsonl [--per-cell 4] [--jobs 2]
"""
from __future__ import annotations

import argparse
import copy
import json
import re
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean, median

from cellgym.llm.infer import load_sets

WN, WP = 0.65, 1.0
_CELLS = None


def _init(sets):
    global _CELLS
    _CELLS = sets


def unit(nl):
    nl = copy.deepcopy(nl)
    for d in nl["devices"]:
        d["w"] = WN if d["type"] == "nmos" else WP
    nl["max_w_n"], nl["max_w_p"] = WN, WP
    return nl


def _one(job):
    s, c, cands = job
    from cellgym.baselines import common as C
    from cellgym.bench.evaluate import evaluate
    nl = unit(_CELLS[s][0][c])
    best = None
    for cols in cands:
        try:
            rt = C.route_min_area([[tuple(x) for x in cols]], nl)
            ev = evaluate(rt.text, nl)
        except Exception:  # noqa: BLE001
            continue
        if ev.stage == "pass":
            a = ev.width_nm * ev.height_nm / 1e6
            if best is None or a < best["area_um2"]:
                best = {"area_um2": a, "width_nm": ev.width_nm, "height_nm": ev.height_nm, "tracks": rt.tracks, "ncols": len(cols)}
    rec = {"set": s, "cell": c, "inputs": len(nl["inputs"]), "per_side": nl["n_devices"] // 2, "status": "pass" if best else "fail"}
    rec.update(best or {})
    return rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--sets", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-cell", type=int, default=4)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--hd", default="out/handgap/hd_lef_1.json")
    a = ap.parse_args(argv)
    by, orig = defaultdict(list), {}
    for line in open(a.src):
        r = json.loads(line)
        if r["set"] in a.sets:
            by[(r["set"], r["cell"])].append(r)
            if r["status"] == "pass":
                k = (r["set"], r["cell"])
                if k not in orig or r["area_um2"] < orig[k]["area_um2"]:
                    orig[k] = r
    if not Path(a.out).exists():
        sets = load_sets(a.sets)
        jobs = [(s, c, [r["cols"] for r in sorted(rs, key=lambda r: (r["ncols"], r["density"]))[:a.per_cell]])
                for (s, c), rs in sorted(by.items())]
        with ProcessPoolExecutor(a.jobs, initializer=_init, initargs=(sets,)) as ex, open(a.out, "w") as f:
            for rec in ex.map(_one, jobs, chunksize=4):
                f.write(json.dumps(rec) + "\n")
    recs = [json.loads(line) for line in open(a.out)]
    hd = defaultdict(list)
    for name, d in json.loads(Path(a.hd).read_text()).items():
        if re.fullmatch(r"(nand|nor)\d|[ao]\d+[oa]i", name):
            hd[len(d["pins"]) - 1].append((name, d["w"] * d["h"], d["w"]))
    print(f"cells {len(recs)}, routed at unit sizes {sum(r['status'] == 'pass' for r in recs)}", file=sys.stderr)
    print("| inputs | hd cells | hd area um^2 (median; range) | ours: cells | per side | area um^2 at hd sizes | width um | height um | tracks | "
          "ours / hd area | width / hd | height / hd | area um^2 as generated (stack-scaled sizes) |")
    print("|" + "---|" * 13)
    g = defaultdict(list)
    for r in recs:
        if r["status"] == "pass":
            g[r["inputs"]].append(r)
    for n in sorted(g):
        rs = g[n]
        if n not in hd:
            ha = hw = None
        else:
            ha, hw = median(x[1] for x in hd[n]), median(x[2] for x in hd[n])
        ar, w, h = mean(r["area_um2"] for r in rs), mean(r["width_nm"] for r in rs) / 1000, mean(r["height_nm"] for r in rs) / 1000
        og = mean(orig[(r["set"], r["cell"])]["area_um2"] for r in rs)
        print(f"| {n} | {len(hd.get(n, []))} | " + (f"{ha:.2f}; {min(x[1] for x in hd[n]):.2f}-{max(x[1] for x in hd[n]):.2f}" if ha else "-") +
              f" | {len(rs)} | {mean(r['per_side'] for r in rs):.1f} | {ar:.2f} | {w:.2f} | {h:.2f} | {mean(r['tracks'] for r in rs):.2f} | " +
              (f"{ar / ha:.2f} | {w / hw:.2f} | {h / 2.72:.2f}" if ha else "- | - | -") + f" | {og:.2f} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
