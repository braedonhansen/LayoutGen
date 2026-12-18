"""Does the placement model read the netlist, or its spelling? Rewrites that keep the circuit the same.

  make    copies of a set of cells under meaning-preserving rewrites of the netlist text:
            v0      as generated
            r1..rN  inputs and internal nets renamed (the training augmentation: fmt.rename_map)
            s1..sN  device lines in a random order
            d1..dN  drain and source swapped on a random half of the devices
            l1..lN / n1..nN  only the inputs / only the internal nets renamed (--kinds)
            m1..mN / o1..oN  n / p nets renamed keeping their sort order / the cell's own names permuted
  report  from one infer/hybrid output file over those copies (greedy, one placement per cell and copy):
          per rewrite family, how often the placement has the same number of columns as v0's, the mean
          columns, the spread over copies, and the best over the copies of a family (rewrites as a
          source of tries) against sampled tries on v0.

  python -m cellgym.llm.invprobe make --src out/probe3/i10d20 out/probe3/stage3 --out out/inv --n 4
  python -m cellgym.llm.invprobe report --greedy out/llm/inv/greedy.jsonl [--sampled out/llm/inv/t07.jsonl]
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev

from cellgym.llm import fmt as F


def net_map(nl, kind, rng):
    """m: new numbers for the n / p nets that keep their (string) sort order, so the state lines list the
    same nets in the same places under other tokens.  o: the cell's own names permuted among its nets, so
    the tokens are the same set and only which net carries which name (and the order) changes."""
    nets = sorted({t for d in nl["devices"] for t in (d["drain"], d["source"]) if F._NET_WORD.fullmatch(t)})
    nm = {}
    for fam in "np":
        own = [x for x in nets if x[0] == fam]
        if kind == "m":
            new = sorted(f"{fam}{k}" for k in rng.sample(range(1, F.NET_MAX + 1), len(own)))
        else:
            new = own[:]
            rng.shuffle(new)
        nm.update(zip(own, new))
    return nm


def variant(nl, kind, rng):
    if kind in "mo":
        return F.renamed_netlist(nl, {}, net_map(nl, kind, rng))
    if kind in "rln":
        L, N = F.rename_map(nl, rng)
        return F.renamed_netlist(nl, L if kind != "n" else {}, N if kind != "l" else {})
    out = dict(nl)
    dev = [dict(d) for d in nl["devices"]]
    if kind == "s":
        rng.shuffle(dev)
    else:
        for d in dev:
            if rng.random() < 0.5:
                d["drain"], d["source"] = d["source"], d["drain"]
    out["devices"] = dev
    return out


def cmd_make(a):
    cells, index = {}, {}
    for src in a.src:
        idx = json.loads((src / "index.json").read_text())
        for c, v in idx.items():
            cells[c] = json.loads((src / "cells" / f"{c}.json").read_text())
            index[c] = dict(v, part="all", src=src.name)
    names = ["v0"] + [f"{k}{i}" for k in a.kinds for i in range(1, a.n + 1)]
    for name in names:
        d = a.out / name
        (d / "cells").mkdir(parents=True, exist_ok=True)
        for c, nl in cells.items():
            v = nl if name == "v0" else variant(nl, name[0], random.Random(f"{a.seed}/{name}/{c}"))
            (d / "cells" / f"{c}.json").write_text(json.dumps(v))
        (d / "index.json").write_text(json.dumps(index))
    print(f"{len(cells)} cells x {len(names)} copies -> {a.out}: " + " ".join(names))
    return 0


def best_cols(path):
    """{(set, cell): fewest columns among finished placements}, and the count of rows."""
    out, n = {}, defaultdict(int)
    for line in open(path):
        r = json.loads(line)
        k = (r["set"], r["cell"])
        n[k] += 1
        if r.get("status") == "done" and r.get("cols"):
            out[k] = min(out.get(k, 10 ** 9), len(r["cols"]))
    return out, n


def cmd_report(a):
    g, _ = best_cols(a.greedy)
    sets = sorted({s for s, _ in g})
    cells = sorted({c for s, c in g if s == "v0"})
    src = json.loads((a.dir / "v0" / "index.json").read_text())
    kinds = [k for k in "rlnmosd" if any(s[0] == k and s != "v0" for s in sets)]
    fam = {k: [s for s in sets if s[0] == k and s != "v0"] for k in kinds}
    label = {"r": "renamed", "l": "inputs renamed only", "n": "internal nets renamed only", "m": "nets renamed, sort order kept",
             "o": "the same net names permuted", "s": "device lines shuffled",
             "d": "drain/source swapped"}
    samp = best_cols(a.sampled)[0] if a.sampled else {}
    groups = sorted({src[c]["src"] for c in cells})
    print("| cells | n | v0 greedy columns | rewrite | copies finished | same columns as v0 | mean columns | "
          "sd over copies | better / worse than v0 | best of the copies + v0 | v0 best of sampled tries |")
    print("|" + "---|" * 11)
    for grp in groups + ["ALL"]:
        cs = [c for c in cells if (grp == "ALL" or src[c]["src"] == grp) and ("v0", c) in g]
        for k in kinds:
            same, cols, sd, better, worse, best, fin, tot = [], [], [], 0, 0, [], 0, 0
            for c in cs:
                v0 = g[("v0", c)]
                vs = [g[(s, c)] for s in fam[k] if (s, c) in g]
                fin += len(vs)
                tot += len(fam[k])
                if not vs:
                    continue
                same += [x == v0 for x in vs]
                cols += vs
                sd.append(pstdev(vs + [v0]))
                better += sum(x < v0 for x in vs)
                worse += sum(x > v0 for x in vs)
                best.append(min(vs + [v0]))
            sm = [samp[("v0", c)] for c in cs if ("v0", c) in samp]
            print(f"| {grp} | {len(cs)} | {mean(g[('v0', c)] for c in cs):.2f} | {label[k]} | {fin}/{tot} | {mean(same):.3f} | "
                  f"{mean(cols):.2f} | {mean(sd):.2f} | {better} / {worse} | {mean(best):.2f} | " + (f"{mean(sm):.2f} |" if sm else "- |"))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--src", nargs="+", type=Path, required=True)
    m.add_argument("--out", type=Path, required=True)
    m.add_argument("--n", type=int, default=4)
    m.add_argument("--seed", type=int, default=0)
    m.add_argument("--kinds", default="rsd", help="r renamed, l inputs only, n internal nets only, s shuffled, d drain/source")
    r = sub.add_parser("report")
    r.add_argument("--greedy", required=True)
    r.add_argument("--sampled", default=None)
    r.add_argument("--dir", type=Path, default=Path("out/inv"))
    a = ap.parse_args(argv)
    return cmd_make(a) if a.cmd == "make" else cmd_report(a)


if __name__ == "__main__":
    raise SystemExit(main())
