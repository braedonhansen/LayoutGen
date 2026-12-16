#!/bin/bash
# A model trained for the picker role in the hybrid (cellgym/llm/hybrid.py): only the steps where the
# classical rule leaves a choice (cellgym/llm/hybriddata.py). Continues step05big; evaluates in the hybrid on
# the run22 probes at greedy, T = 0.3 (8 placements) and T = 0.7 (32 placements).
#   TAG=pick1 DATA=out/llm/data_hyb1 [EPOCHS=2 BASE=out/llm/step05big/model] bash cellgym/llm/run25_2026_12_15.sh
#   last progress line "RUN25_DONE <tag>". GPU memory is capped (micro-tokens 2048, --gpu-frac 0.5 at inference).
cd "$(dirname "$0")/../.." || exit 1
source "${LG_ENV:-$HOME/lg-env}/bin/activate"
export PYTHONPATH=. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CELLGYM_STATE=v3
D=out/llm; P=$D/progress; N=${TAG:?TAG}; O=$D/$N; E=$D/scale/hybrid; mkdir -p $E
say() { echo "$* $(date)" >> $P; }
say "run25 start $N"
if [ ! -d $O/model ]; then
  python -m cellgym.llm.train --model ${BASE:-$D/step05big/model} --data ${DATA:?DATA}/step_train.jsonl --val $DATA/step_val.jsonl \
    --out $O --epochs ${EPOCHS:-2} --micro-tokens 2048 --tokens-per-step 65536 --lr ${LR:-5e-5} --seed 1 > $D/${N}_train.log 2>&1 \
    || { say "$N train FAILED"; exit 1; }
fi
say "$N trained"
X=""; for s in i8d14 i10d16 i12d20 i16d24; do X="$X $s=out/probe/$s:all"; done
for s in i16d32 i20d48 i24d64 stage4; do X="$X $s=out/probe2/$s:all"; done
[ -f $E/${N}_t0.jsonl ]  || python -m cellgym.llm.hybrid --model $O/model --k 1 --temperature 0 --extra $X --out $E/${N}_t0.jsonl > $E/${N}_t0.txt 2>&1
[ -f $E/${N}_t03.jsonl ] || python -m cellgym.llm.hybrid --model $O/model --k 8 --temperature 0.3 --extra $X --out $E/${N}_t03.jsonl > $E/${N}_t03.txt 2>&1
[ -f $E/${N}_t07.jsonl ] || python -m cellgym.llm.hybrid --model $O/model --k 32 --temperature 0.7 --extra $X --out $E/${N}_t07.jsonl > $E/${N}_t07.txt 2>&1
echo "RUN25_DONE $N $(date)" >> $P
