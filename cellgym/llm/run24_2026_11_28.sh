#!/bin/bash
# Route the hybrid and classical placements of run23 and compare pass rate and absolute area
# (cellgym/llm/routecmp.py). Adds a classical 1,000-try sample file with columns (uniform pick through
# hybrid.py) for every probe but 64 per side, where the trial showed nothing routes for any source.
#   bash cellgym/llm/run24_2026_11_28.sh     last progress line RUN24_DONE; at most 8 processes
cd "$(dirname "$0")/../.." || exit 1
source "${LG_ENV:-$HOME/lg-env}/bin/activate"
export PYTHONPATH=. CELLGYM_STATE=v3
D=out/llm; P=$D/progress; E=$D/scale/hybrid
say() { echo "$* $(date)" >> $P; }
X=""; for s in i8d14 i10d16 i12d20 i16d24; do X="$X $s=out/probe/$s:all"; done
for s in i16d32 i20d48 i24d64 stage4; do X="$X $s=out/probe2/$s:all"; done
say "run24 start"
if [ ! -f $E/uniform1000.jsonl ]; then
  python -m cellgym.llm.hybrid --pick uniform --k 1000 --extra $X --sets i8d14 i10d16 i12d20 i16d24 --out $E/u1000_a.jsonl > $E/u1000_a.txt 2>&1 &
  python -m cellgym.llm.hybrid --pick uniform --k 1000 --extra $X --sets i16d32 stage4 --out $E/u1000_b.jsonl > $E/u1000_b.txt 2>&1 &
  python -m cellgym.llm.hybrid --pick uniform --k 1000 --extra $X --sets i20d48 --out $E/u1000_c.jsonl > $E/u1000_c.txt 2>&1 &
  wait
  cat $E/u1000_a.jsonl $E/u1000_b.jsonl $E/u1000_c.jsonl > $E/uniform1000.jsonl && rm $E/u1000_?.jsonl
fi
say "run24 classical 1000 placed"
python -m cellgym.llm.routecmp --src hybrid32=$E/model.jsonl:32 hybrid128=$E/model.jsonl:128 classical32=$E/uniform.jsonl:32 \
  classical128=$E/uniform.jsonl:128 classical1000=$E/uniform1000.jsonl:1000 --extra $X --max-routed 4 --jobs 8 \
  --out $E/routecmp.json > $E/routecmp.txt 2> $E/routecmp.err
echo "RUN24_DONE $(date)" >> $P
