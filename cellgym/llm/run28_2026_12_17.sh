#!/bin/bash
# run28: is there area left in the choice among placements? Per-candidate routing (routelab) on probe3
# (test), on a new set of training cells out/probe4, and on the standard sets. CPU only, 6 processes.
#   bash cellgym/llm/run28_2026_12_17.sh        (WSL distro Ubuntu, venv ~/lg-env)
cd "$(dirname "$0")/../.." || exit 1
source "${LG_ENV:-$HOME/lg-env}/bin/activate"
export PYTHONPATH=. CELLGYM_STATE=v3
P=out/llm/progress; K=out/llm/rank; R=out/probe4; E=out/llm/scale/probe3
mkdir -p $K $R
say() { echo "run28 $* $(date)" >> $P; }
say start
X3=""; X4=""
for s in i10d20 i12d24 i14d28 i16d32 stage3 stage4; do X3="$X3 p3_$s=out/probe3/$s:all"; X4="$X4 p4_$s=$R/$s:all"; done
# 1. test: 24 candidates per cell from classical 128 on probe3
[ -f $K/test.txt ] || python -m cellgym.llm.routelab --src $E/uniform1000.jsonl:128 --extra $X3 --per-cell 24 --jobs 6 --out $K/test.jsonl > $K/test.txt 2> $K/test.err || say "FAILED test"
say "test routed"
# 2. training cells: same generators, 140 per set, minus the probe3 cells
if [ ! -f $R/ready ]; then
  for spec in 10:20:5 12:24:5 14:28:6 16:32:6; do
    python -m cellgym.llm.probe --out $R --spec $spec --count 140 > $R/gen_${spec//:/_}.log 2>&1 &
  done
  python -m cellgym.llm.probe --out $R --stages 3 --per-side 12:20 --outputs 1:2 --max-primary 7 --count 140 > $R/gen_stage3.log 2>&1 &
  python -m cellgym.llm.probe --out $R --stages 4 --per-side 20:28 --outputs 1:2 --max-primary 8 --count 140 > $R/gen_stage4.log 2>&1 &
  wait
  python - > $R/overlap.txt 2>&1 <<'PY'
import json
from pathlib import Path
seen = set()
for d in Path("out/probe3").iterdir():
    if (d / "index.json").exists():
        seen |= set(json.loads((d / "index.json").read_text()))
for d in sorted(Path("out/probe4").iterdir()):
    f = d / "index.json"
    if f.exists():
        idx = json.loads(f.read_text())
        drop = [c for c in idx if c in seen]
        for c in drop:
            idx.pop(c)
        f.write_text(json.dumps(idx, indent=1) + "\n")
        print(d.name, "cells", len(idx), "dropped (in probe3)", len(drop))
PY
  touch $R/ready
fi
say "probe4 built: $(tr '\n' ';' < $R/overlap.txt)"
if [ ! -f $K/train_src.jsonl ]; then
  for s in i10d20 i12d24 i14d28 i16d32 stage3 stage4; do
    python -m cellgym.llm.hybrid --pick uniform --k 128 --extra $X4 --sets p4_$s --out $K/u_$s.jsonl > $K/u_$s.txt 2>&1 &
  done
  wait
  cat $K/u_*.jsonl > $K/train_src.jsonl && rm $K/u_*.jsonl
fi
say "probe4 placed"
# 3. train labels: 12 candidates per cell
[ -f $K/train.txt ] || python -m cellgym.llm.routelab --src $K/train_src.jsonl --extra $X4 --per-cell 12 --jobs 6 --out $K/train.jsonl > $K/train.txt 2> $K/train.err || say "FAILED train"
say "train routed"
# 4. standard sets: 12 candidates per cell from classical 128
[ -f $K/std.txt ] || python -m cellgym.llm.routelab --src out/llm/scale/std/uniform128.jsonl --per-cell 12 --jobs 6 --out $K/std.jsonl \
  --sets val test_id ood6_dev ood7_dev ood8_dev ood9_all ood10_all oodstack5_dev oodstack6_all ooddev10_dev ooddev11_dev ooddev12_all > $K/std.txt 2> $K/std.err || say "FAILED std"
say "std routed"
echo "RUN28_DONE $(date)" >> $P
