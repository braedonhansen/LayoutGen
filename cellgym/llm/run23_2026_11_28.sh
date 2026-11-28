#!/bin/bash
# Hybrid: the classical placer's rule makes the shortlist, step05big picks from it (cellgym/llm/hybrid.py).
# 128 placements per cell at T = 0.7 on the run22 probes, a uniform-pick control through the same code path,
# then the comparison with the classical placer at 32 / 128 / 1,000 tries. No training.
#   [MODEL=out/llm/step05big/model K=128 JOBS=8] bash cellgym/llm/run23_2026_11_28.sh    last line RUN23_DONE
cd "$(dirname "$0")/../.." || exit 1
source "${LG_ENV:-$HOME/lg-env}/bin/activate"
export PYTHONPATH=. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CELLGYM_STATE=v3
D=out/llm; P=$D/progress; E=$D/scale/hybrid; K=${K:-128}; J=${JOBS:-8}; mkdir -p $E
say() { echo "$* $(date)" >> $P; }
X=""; for s in i8d14 i10d16 i12d20 i16d24; do X="$X $s=out/probe/$s:all"; done
for s in i16d32 i20d48 i24d64 stage4; do X="$X $s=out/probe2/$s:all"; done
say "run23 start"
[ -f $E/uniform.jsonl ] || python -m cellgym.llm.hybrid --pick uniform --k $K --extra $X --out $E/uniform.jsonl > $E/uniform.txt 2>&1
say "run23 uniform control done"
[ -f $E/model.jsonl ] || python -m cellgym.llm.hybrid --model ${MODEL:-$D/step05big/model} --k $K --extra $X --out $E/model.jsonl > $E/model.txt 2>&1
say "run23 hybrid sampled"
for k in 32 $K; do
  python -m cellgym.llm.classical $E/model.jsonl --k $k --extra $X --tries 32 $K 1000 --jobs $J --out $E/classical_k$k.json > $E/classical_k$k.txt 2>&1
done
python -m cellgym.llm.bound $E/model.jsonl --k $K --extra $X --out $E/bound_k$K.json > $E/bound_k$K.txt 2>&1
echo "RUN23_DONE $(date)" >> $P
