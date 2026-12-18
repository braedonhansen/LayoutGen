"""Pick the placement to route without routing it: predictors of routed area from the placement alone.

Input is routelab output (one record per routed candidate placement). Trains on one file, tests on others.
Predictors, all scored the same way (lower score = route this first):

  rule     (channel density, columns): the selection rule in use
  width    columns only; columns, then density
  ridge    ridge regression on hand features, features and log area centred per cell
  mlp      small MLP ensemble on the same features (log area) plus a fail classifier
  scores   any external predictor: --scores name=FILE.jsonl with {"set","cell","rank","score"}

Per cell, the candidates are routed in predictor order until one passes. Reported per test set: area of that
pick / oracle (the best of all routed candidates), routes used, and the same for the best of the first 4.

  python -m cellgym.llm.ranklab --train out/llm/rank/train.jsonl --test out/llm/rank/test.jsonl \
      --test out/llm/rank/std.jsonl [--scores lm=out/llm/rank/lm_scores.jsonl] [--seed 0]
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import Counter, defaultdict
from statistics import mean

import numpy as np

from cellgym.llm.congest import RAILS, profile, spans


def feats(cols) -> list[float]:
    n = len(cols)
    g = [i for i, c in enumerate(cols) if c[0] == "g"]
    sd = [i for i, c in enumerate(cols) if c[0] != "g"]
    breaks = sum(cols[i][0] != "g" and cols[i + 1][0] != "g" for i in range(n - 1))
    p = profile(cols)
    mx = max(p) if p else 0
    sp = spans(cols)
    ln = [b - a for a, b in sp.values()] or [0]
    # every net with more than one column, same-row nets included
    at = defaultdict(list)
    for i, c in enumerate(cols):
        if c[0] == "g":
            at[("g", c[1])].append(i)
        else:
            at[("n", c[1])].append(i)
            at[("p", c[2])].append(i)
    prof = {k: [0] * n for k in "gnp"}
    for (k, net), xs in at.items():
        if net in RAILS or len(xs) < 2:
            continue
        for x in range(xs[0], xs[-1] + 1):
            prof[k][x] += 1
    gate_multi = [xs for (k, net), xs in at.items() if k == "g" and len(xs) > 1]
    tot = [a + b + c for a, b, c in zip(prof["g"], prof["n"], prof["p"])]
    top = sorted(p, reverse=True)
    return [
        n, len(g), len(sd), breaks,
        mx, mean(p), float(np.std(p)), mean(top[:3]), mean(top[: max(1, n // 4)]),
        sum(x >= mx for x in p), sum(x >= mx - 1 for x in p), sum(x >= 0.75 * mx for x in p) / n,
        len(sp), sum(ln), max(ln), mean(ln),
        max(prof["g"]), max(prof["n"]), max(prof["p"]), max(tot), mean(tot),
        len(gate_multi), sum(xs[-1] - xs[0] for xs in gate_multi),
        sum(c[0] != "g" and c[1] == c[2] for c in cols),
        sum(c[0] != "g" and c[1] in RAILS for c in cols), sum(c[0] != "g" and c[2] in RAILS for c in cols),
        len({c[1] for c in cols if c[0] == "g"}),
        sum(len(xs) for (k, net), xs in at.items() if k != "g" and net not in RAILS and len(xs) > 1),
    ]


def load(path):
    by = defaultdict(list)
    for line in open(path):
        r = json.loads(line)
        r["ok"] = r["status"] == "pass"
        r["x"] = feats(r["cols"])
        by[(r["set"], r["cell"])].append(r)
    return by


def centred(by, with_y=True):
    """Rows centred per cell: features, log area (passed rows only)."""
    X, Y = [], []
    for rs in by.values():
        x = np.array([r["x"] for r in rs], float)
        x = x - x.mean(0)
        ok = [i for i, r in enumerate(rs) if r["ok"]]
        if with_y and len(ok) > 1:
            y = np.log([rs[i]["area_um2"] for i in ok])
            xo = np.array([rs[i]["x"] for i in ok], float)
            X.append(xo - xo.mean(0))
            Y.append(y - y.mean())
    return np.concatenate(X), np.concatenate(Y)


def fit_ridge(by, lam=1.0):
    X, Y = centred(by)
    sd = X.std(0) + 1e-9
    Z = X / sd
    w = np.linalg.solve(Z.T @ Z + lam * np.eye(Z.shape[1]), Z.T @ Y)

    def score(rs):
        x = np.array([r["x"] for r in rs], float)
        return list(((x - x.mean(0)) / sd) @ w)

    return score


def fit_mlp(by, seed=0, members=5, epochs=200):
    import torch

    cells = list(by.values())
    rows = [(r, rs) for rs in cells for r in rs]

    def mat(rs):
        x = np.array([r["x"] for r in rs], float)
        return np.concatenate([x, x - x.mean(0)], 1)

    X = np.concatenate([mat(rs) for rs in cells])
    mu, sd = X.mean(0), X.std(0) + 1e-9
    ok = np.array([r["ok"] for r, _ in rows])
    # log area relative to the cell's mean passed log area
    y = np.zeros(len(rows))
    i = 0
    for rs in cells:
        a = [math.log(r["area_um2"]) for r in rs if r["ok"]]
        m = mean(a) if a else 0.0
        for r in rs:
            y[i] = math.log(r["area_um2"]) - m if r["ok"] else 0.0
            i += 1
    Xt = torch.tensor((X - mu) / sd, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.float32)
    okt = torch.tensor(ok, dtype=torch.float32)
    nets = []
    for m in range(members):
        torch.manual_seed(seed * 100 + m)
        net = torch.nn.Sequential(torch.nn.Linear(Xt.shape[1], 64), torch.nn.ReLU(), torch.nn.Linear(64, 64),
                                  torch.nn.ReLU(), torch.nn.Linear(64, 2))
        opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-2)
        for _ in range(epochs):
            perm = torch.randperm(len(Xt))
            for b in range(0, len(Xt), 256):
                ix = perm[b:b + 256]
                out = net(Xt[ix])
                loss = ((out[:, 0] - yt[ix]) ** 2 * okt[ix]).sum() / okt[ix].sum().clamp(min=1) * 100 + \
                    torch.nn.functional.binary_cross_entropy_with_logits(out[:, 1], 1 - okt[ix])
                opt.zero_grad()
                loss.backward()
                opt.step()
        nets.append(net.eval())

    def score(rs, fail_weight=0.05):
        with torch.no_grad():
            x = torch.tensor((mat(rs) - mu) / sd, dtype=torch.float32)
            o = torch.stack([n(x) for n in nets]).mean(0)
        return list((o[:, 0] + fail_weight * torch.sigmoid(o[:, 1])).numpy())

    return score


def evaluate(by, score):
    """per set: pick1/oracle, routes to the first pass, best of first 4 / oracle, cells where the first fails."""
    out = defaultdict(lambda: defaultdict(list))
    for (s, c), rs in by.items():
        okr = [r for r in rs if r["ok"]]
        if not okr:
            continue
        best = min(r["area_um2"] for r in okr)
        sc = score(rs)
        order = [r for _, _, r in sorted(zip(sc, range(len(rs)), rs), key=lambda t: (t[0], t[1]))]
        k = next(i for i, r in enumerate(order) if r["ok"])
        o = out[s]
        o["pick1"].append(order[k]["area_um2"] / best)
        o["routes"].append(k + 1)
        top = [r["area_um2"] for r in order[:4] if r["ok"]]
        o["best4"].append((min(top) if top else order[k]["area_um2"]) / best)
        o["first_fails"].append(k > 0)
        o["hit"].append(order[k]["area_um2"] <= best + 1e-9)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--test", action="append", required=True)
    ap.add_argument("--scores", action="append", default=[])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-mlp", action="store_true")
    a = ap.parse_args(argv)
    tr = load(a.train)
    print(f"train: {len(tr)} cells, {sum(map(len, tr.values()))} routed candidates", file=sys.stderr)
    preds = {
        "rule (density, columns)": lambda rs: [r["density"] * 1000 + r["ncols"] for r in rs],
        "columns only": lambda rs: [r["ncols"] for r in rs],
        "columns, then density": lambda rs: [r["ncols"] * 1000 + r["density"] for r in rs],
        "random": lambda rs: [random.Random(f"{a.seed}/{r['cell']}/{r['rank']}").random() for r in rs],
        "ridge on features": fit_ridge(tr),
    }
    if not a.no_mlp:
        preds["MLP on features"] = fit_mlp(tr, a.seed)
    for spec in a.scores:
        name, path = spec.split("=", 1)
        tab = {}
        for line in open(path):
            d = json.loads(line)
            tab[(d["set"], d["cell"], d["rank"])] = d["score"]
        preds[name] = lambda rs, tab=tab: [tab.get((r["set"], r["cell"], r["rank"]), 1e9) for r in rs]
    for path in a.test:
        te = load(path)
        res = {n: evaluate(te, f) for n, f in preds.items()}
        sets = list(next(iter(res.values())))
        print(f"\n### {path}: first pick / oracle (routes used until a pass)\n")
        print("| set | cells | " + " | ".join(preds) + " |")
        print("|" + "---|" * (len(preds) + 2))
        for s in sets + ["ALL"]:
            def col(n, key):
                v = [x for t in (sets if s == "ALL" else [s]) for x in res[n][t][key]]
                return v
            print(f"| {s} | {len(col(next(iter(preds)), 'pick1'))} | " +
                  " | ".join(f"{mean(col(n, 'pick1')):.4f} ({mean(col(n, 'routes')):.2f})" for n in preds) + " |")
        print(f"\n### {path}: best of first 4 / oracle; share of cells where the first pick is the oracle\n")
        print("| set | " + " | ".join(preds) + " |")
        print("|" + "---|" * (len(preds) + 1))
        for s in sets + ["ALL"]:
            def col(n, key):
                return [x for t in (sets if s == "ALL" else [s]) for x in res[n][t][key]]
            print(f"| {s} | " + " | ".join(f"{mean(col(n, 'best4')):.4f}; {mean(col(n, 'hit')):.2f}" for n in preds) + " |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
