#!/bin/bash
# run29 (labels): more routed candidates per probe4 cell for the area predictors. CPU only, 6 processes.
# Same pool and order as run28 step 3, another random draw (seed 1), 28 per cell; merge by (set, cell, rank).
#   bash cellgym/llm/run29_labels_2026_12_17.sh        (WSL distro Ubuntu, venv ~/lg-env)
cd "$(dirname "$0")/../.." || exit 1
source "${LG_ENV:-$HOME/lg-env}/bin/activate"
export PYTHONPATH=. CELLGYM_STATE=v3
P=out/llm/progress; K=out/llm/rank; R=out/probe4
say() { echo "run29 $* $(date)" >> $P; }
say "labels start"
X4=""
for s in i10d20 i12d24 i14d28 i16d32 stage3 stage4; do X4="$X4 p4_$s=$R/$s:all"; done
[ -f $K/train2.txt ] || python -m cellgym.llm.routelab --src $K/train_src.jsonl --extra $X4 --per-cell 28 --seed 1 --jobs 6 --out $K/train2.jsonl > $K/train2.txt 2> $K/train2.err || say "FAILED train2"
say "labels routed"
echo "RUN29_LABELS_DONE $(date)" >> $P
