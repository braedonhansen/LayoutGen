"""The model inside the classical placer: the rule makes the shortlist, the model picks from it.

    python -m cellgym.llm.hybrid --model DIR --out FILE.jsonl --extra name=dir:part ... [--k 32]
        [--temperature 0.7] [--pick model|uniform] [--rule smart|plain] [--batch 96] [--gpu-frac 0.5]

cellgym.llm.classical.Greedy picks uniformly at random among the moves its rule leaves (continue both rows
if a gate allows it, prefer moves whose next state can continue; on a break restart on odd-degree nets from
which a gate can follow). Here the same shortlist is turned into fmt.Placer columns and the step model
(cellgym.llm.infer.LM, state from Placer.state()) samples among them at --temperature. A shortlist of one is
taken without a model call. --pick uniform is the control: it is the classical placer run through this code
path, no model loaded.

Output rows are those of `cellgym.llm.infer --mode step` (set, cell, sample, status, cols) plus `breaks` and
`model_calls`, so cellgym.llm.classical and cellgym.llm.bound read the file as model samples. Prints mean
breaks per set for the first sample and the best of 8 / 32 / k samples.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
import zlib
from collections import defaultdict
from pathlib import Path
from statistics import mean

from cellgym.llm import fmt as F
from cellgym.llm.classical import Greedy
from cellgym.llm.infer import LM, load_sets


class Guide:
    """Tracks the regret.Solver state of one placement and gives the rule's shortlist as Placer columns."""

    def __init__(self, nl: dict, rule: str = "smart"):
        self.g = Greedy(nl, rule)
        self.s = self.g.s
        self.smart = rule == "smart"
        self.st = None          # (mn, mp, fn, fp) after the last sd column
        self.mn = self.mp = 0
        self.pend = None        # states allowed after the gate column just placed
        self.breaks = -1

    def _good(self, states: list) -> list:
        if not self.smart or len(states) < 2:
            return states
        good = [x for x in states if (x[0], x[1]) == self.s.full or self.g._moves(x)]
        return good or states

    def _cont(self):
        """{gate: [allowed next states]} for the continuing moves the rule keeps (empty: break)."""
        cont = self.s._cont(*self.st) if self.st else {}
        good = set(self._good([x for ss in cont.values() for x in ss]))
        return {g: [x for x in ss if x in good] for g, ss in cont.items() if good & ss}

    def shortlist(self) -> list[tuple]:
        if self.pend is not None:
            return sorted({("sd", x[2], x[3]) for x in self.pend})
        cont = self._cont()
        if cont:
            return [("g", g) for g in sorted(cont)]
        s, g = self.s, self.g
        starts = [(self.mn, self.mp, a, b) for a in s.terms("n", self.mn) for b in s.terms("p", self.mp)]
        if self.smart:
            live = [x for x in starts if g._moves(x)]
            if live:
                on, op = g._odd("n", self.mn), g._odd("p", self.mp)
                top = max((x[2] in on) + (x[3] in op) for x in live)
                starts = [x for x in live if (x[2] in on) + (x[3] in op) == top]
        return sorted({("sd", x[2], x[3]) for x in starts})

    def step(self, c: tuple) -> None:
        if c[0] == "g":
            self.pend = self._cont()[c[1]]
        elif self.pend is not None:
            self.st = next(x for x in self.pend if x[2:] == c[1:])
            self.mn, self.mp, self.pend = self.st[0], self.st[1], None
        else:
            self.breaks += 1
            self.st = (self.mn, self.mp, c[1], c[2])


def run(lm, sets, k, temperature, rule, out):
    jobs = []       # [set, cell, sample, placer, guide, cap, status, model calls, rng]
    for s, (cells, _) in sets.items():
        for cid, nl in cells.items():
            for j in range(k):
                jobs.append([s, cid, j, F.Placer(nl), Guide(nl, rule), 4 * len(nl["devices"]) + 4, "run", 0,
                             random.Random(zlib.crc32(f"{cid}/{j}".encode()))])
    rounds = 0
    while True:
        act = [jb for jb in jobs if jb[6] == "run"]
        if not act:
            break
        rounds += 1
        ask, prompts, tries, picks = [], [], [], []
        for jb in act:
            legal = set(jb[3].legal())
            short = [c for c in jb[4].shortlist() if c in legal] or sorted(legal)
            if not short:
                jb[6] = "stuck"
            elif len(short) == 1:
                picks.append((jb, short[0]))
            elif lm is None:
                picks.append((jb, jb[8].choice(short)))
            else:
                ask.append(jb)
                prompts.append(jb[3].state())
                tries.append(lm.trie([" " + F.col_text(c) for c in short]))
        if ask:
            for jb, r in zip(ask, lm.generate(prompts, temperature, 16, 1, tries)):
                jb[7] += 1
                picks.append((jb, F.parse_col(r[0])))
        for jb, c in picks:
            if c is None or not jb[3].step(c):
                jb[6] = "illegal"
                continue
            jb[4].step(c)
            if jb[3].done():
                jb[6] = "done"
            elif len(jb[3].cols) >= jb[5]:
                jb[6] = "cap"
        if rounds % 20 == 0:
            print(f"round {rounds}: {sum(jb[6] == 'run' for jb in jobs)} running, {len(ask)} asked", flush=True)
    best = defaultdict(lambda: defaultdict(list))
    with open(out, "w") as f:
        for s, cid, j, p, g, _, st, calls, _ in jobs:
            f.write(json.dumps({"set": s, "cell": cid, "sample": j, "status": st, "cols": p.cols,
                                "breaks": max(g.breaks, 0), "model_calls": calls}) + "\n")
            if st == "done":
                best[s][cid].append(max(g.breaks, 0))
    ks = sorted({n for n in (1, 8, 32, k) if n <= k})
    print("| set | cells with a placement | " + " | ".join(f"best of {n}" for n in ks) + " | model calls per sample |")
    print("|" + "---|" * (3 + len(ks)))
    calls = defaultdict(list)
    for jb in jobs:
        calls[jb[0]].append(jb[7])
    for s in sets:
        b = best[s]
        if b:
            print(f"| {s} | {len(b)} / {len(sets[s][0])} | " + " | ".join(f"{mean(min(v[:n]) for v in b.values()):.2f}" for n in ks)
                  + f" | {mean(calls[s]):.0f} |")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--k", type=int, default=32)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--pick", choices=["model", "uniform"], default="model")
    ap.add_argument("--rule", choices=["smart", "plain"], default="smart")
    ap.add_argument("--batch", type=int, default=96)
    ap.add_argument("--gpu-frac", type=float, default=0.5, help="cap on this process's share of GPU memory")
    ap.add_argument("--sets", nargs="*", default=None)
    ap.add_argument("--extra", nargs="*", default=[])
    a = ap.parse_args(argv)
    t0 = time.time()
    extra = [tuple(x.split("=", 1)) for x in a.extra]
    sets = load_sets(a.sets or ([n for n, _ in extra] if extra else None), extra)
    lm = None
    if a.pick == "model":
        import torch
        torch.cuda.set_per_process_memory_fraction(a.gpu_frac)
        lm = LM(a.model, a.batch)
    run(lm, sets, a.k, a.temperature, a.rule, a.out)
    print(f"done in {time.time() - t0:.0f}s -> {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
