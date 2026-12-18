"""A language model as a predictor of routed area: read a placement, write its tracks and width.

  data   routelab records -> {"prompt","target"} jsonl for cellgym.llm.train
  score  a trained model on routelab records -> scores for cellgym.llm.ranklab --scores, plus accuracy

Target "T/WW": T = channel tracks of the routed layout (1-9), "x" if it did not route; WW = two digits,
round(100 * (width / reference width - 0.5)), where the reference width is a linear fit on gate columns,
diffusion columns and breaks (fitted on the training records, stored next to the data as *.fit.json).
Failed candidates have target "x".

Prompt formats (--fmt):
  raw    the columns as placed: "[A]" a gate column, "n1/p3" a diffusion column (n net / p net)
  prof   raw plus a computed line: the channel density at every column, and max density, columns, breaks

Scoring reads token probabilities, not samples: P(x), E[T] over the digit tokens, then E[WW] given the
most likely T (first digit given T, second digit given the most likely first digit). Score (lower first):
  reference width * (0.5 + E[WW]/100) * (h0 + 340 nm * E[T]) * (1 + 0.05 * P(x))
h0 is the cell's height without channel tracks (fixed by its transistor sizes, known before routing).

  python -m cellgym.llm.arealm data --src out/llm/rank/train.jsonl --fmt raw --out out/llm/rank/lm_raw.jsonl
  python -m cellgym.llm.arealm score --model out/llm/area_raw/model --fmt raw --fit out/llm/rank/lm_raw.fit.json \
      --src out/llm/rank/test.jsonl --out out/llm/rank/lm_raw.test.scores.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from statistics import mean

import numpy as np

from cellgym.llm.congest import profile


def wfeat(cols):
    n = len(cols)
    ng = sum(c[0] == "g" for c in cols)
    br = sum(cols[i][0] != "g" and cols[i + 1][0] != "g" for i in range(n - 1))
    return [ng, n - ng, br, 1.0]


def prompt(cols, fmt):
    body = " ".join(f"[{c[1]}]" if c[0] == "g" else f"{c[1]}/{c[2]}" for c in cols)
    s = f"placement, {len(cols)} columns\n{body}\n"
    if fmt == "prof":
        p = profile(cols)
        br = wfeat(cols)[2]
        s += "density: " + " ".join(map(str, p)) + f"\nmax {max(p)}, columns {len(cols)}, breaks {br}\n"
    return s + "out:"


def windex(width, ref):
    return int(min(99, max(0, round(100 * (width / ref - 0.5)))))


def records(paths):
    seen, out = set(), []
    for p in paths:
        for line in open(p):
            r = json.loads(line)
            k = (r["set"], r["cell"], json.dumps(r["cols"]))
            if k not in seen:
                seen.add(k)
                out.append(r)
    return out


def cmd_data(a):
    R = records(a.src)
    ok = [r for r in R if r["status"] == "pass"]
    X = np.array([wfeat(r["cols"]) for r in ok])
    w = np.linalg.lstsq(X, np.array([r["width_nm"] for r in ok], float), rcond=None)[0]
    fit = a.out.replace(".jsonl", ".fit.json")
    json.dump({"w": list(w)}, open(fit, "w"))
    n = 0
    with open(a.out, "w") as f:
        for r in R:
            if r["status"] == "pass":
                ref = float(np.dot(wfeat(r["cols"]), w))
                t = f"{min(9, r['tracks'])}/{windex(r['width_nm'], ref):02d}"
            else:
                t = "x"
            f.write(json.dumps({"prompt": prompt(r["cols"], a.fmt), "target": t}) + "\n")
            n += 1
    print(f"{n} examples ({len(ok)} routed, {n - len(ok)} failed) -> {a.out}; width fit -> {fit}")
    return 0


def cmd_score(a):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from cellgym.llm.train import pick_device

    w = np.array(json.load(open(a.fit))["w"])
    tok = AutoTokenizer.from_pretrained(a.model)
    dev = pick_device()
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16).to(dev).eval()
    enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
    dig = [enc(str(d)) for d in range(10)]
    assert all(len(x) == 1 for x in dig) and len(enc("x")) == 1 and enc("6/49") == dig[6] + enc("/") + dig[4] + dig[9], \
        "tokenizer does not split the target as assumed"
    dig = [x[0] for x in dig]
    xid, slash = enc("x")[0], enc("/")
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    def last_logits(seqs):
        out = [None] * len(seqs)
        order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
        i = 0
        while i < len(order):
            L, j = len(seqs[order[i]]), i
            while j < len(order) and len(seqs[order[j]]) * (j - i + 1) <= a.batch_tokens:
                j += 1
            j = max(j, i + 1)
            idx = order[i:j]
            L = max(len(seqs[k]) for k in idx)
            x = torch.full((len(idx), L), pad, dtype=torch.long)
            att = torch.zeros_like(x)
            for b, k in enumerate(idx):
                x[b, :len(seqs[k])] = torch.tensor(seqs[k])
                att[b, :len(seqs[k])] = 1
            with torch.no_grad():
                lg = model(input_ids=x.to(dev), attention_mask=att.to(dev)).logits
            for b, k in enumerate(idx):
                out[k] = lg[b, len(seqs[k]) - 1].float().cpu()
            i = j
        return torch.stack(out)

    R = records(a.src)
    P = [enc(prompt(r["cols"], a.fmt)) for r in R]
    l1 = last_logits(P)
    p1 = torch.softmax(l1[:, dig[1:] + [xid]], 1)              # tracks 1..9, fail
    pf = p1[:, 9]
    pt = p1[:, :9] / p1[:, :9].sum(1, keepdim=True)
    et = (pt * torch.arange(1, 10)).sum(1)
    tb = pt.argmax(1) + 1
    P2 = [p + [dig[int(t)]] + slash for p, t in zip(P, tb)]
    pa = torch.softmax(last_logits(P2)[:, dig], 1)
    d1 = pa.argmax(1)
    P3 = [p + [dig[int(d)]] for p, d in zip(P2, d1)]
    pb = torch.softmax(last_logits(P3)[:, dig], 1)
    ew = 10 * d1.float() + (pb * torch.arange(10)).sum(1)

    h0 = {}
    for r in R:
        if r["status"] == "pass":
            h0[(r["set"], r["cell"])] = r["height_nm"] - 340 * r["tracks"]
    stats = defaultdict(list)
    with open(a.out, "w") as f:
        for i, r in enumerate(R):
            ref = float(np.dot(wfeat(r["cols"]), w))
            h = h0.get((r["set"], r["cell"]))
            sc = 1e9 if h is None else ref * (0.5 + float(ew[i]) / 100) * (h + 340 * float(et[i])) * (1 + 0.05 * float(pf[i])) / 1e6
            f.write(json.dumps({"set": r["set"], "cell": r["cell"], "rank": r["rank"], "score": sc, "p_fail": round(float(pf[i]), 4),
                                "e_tracks": round(float(et[i]), 3), "e_w": round(float(ew[i]), 2)}) + "\n")
            s = stats[r["set"]]
            if r["status"] == "pass":
                wi = windex(r["width_nm"], ref)
                s.append(("pass", int(tb[i]) == min(9, r["tracks"]), abs(float(et[i]) - r["tracks"]), abs(r["density"] - r["tracks"]),
                          r["density"] == r["tracks"], abs(float(ew[i]) - wi), wi, float(pf[i])))
            else:
                s.append(("fail", float(pf[i])))
    print("| set | routed | tracks exact: model | tracks exact: channel density | tracks abs error: model | density | "
          "width index abs error: model | constant (set median) | failed | mean P(fail) on failed | on routed |")
    print("|" + "---|" * 11)
    for s, v in stats.items():
        ok = [x for x in v if x[0] == "pass"]
        fl = [x for x in v if x[0] == "fail"]
        med = float(np.median([x[6] for x in ok]))
        print(f"| {s} | {len(ok)} | {mean(x[1] for x in ok):.3f} | {mean(x[4] for x in ok):.3f} | {mean(x[2] for x in ok):.2f} | "
              f"{mean(x[3] for x in ok):.2f} | {mean(x[5] for x in ok):.2f} | {mean(abs(x[6] - med) for x in ok):.2f} | {len(fl)} | "
              f"{(mean(x[1] for x in fl) if fl else float('nan')):.2f} | {mean(x[7] for x in ok):.2f} |")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("data")
    d.add_argument("--src", nargs="+", required=True)
    d.add_argument("--fmt", choices=["raw", "prof"], default="raw")
    d.add_argument("--out", required=True)
    s = sub.add_parser("score")
    s.add_argument("--model", required=True)
    s.add_argument("--src", nargs="+", required=True)
    s.add_argument("--fmt", choices=["raw", "prof"], default="raw")
    s.add_argument("--fit", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--batch-tokens", type=int, default=24000)
    a = ap.parse_args(argv)
    return cmd_data(a) if a.cmd == "data" else cmd_score(a)


if __name__ == "__main__":
    raise SystemExit(main())
