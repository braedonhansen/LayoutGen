#!/bin/bash
# run29 (GPU): a language model as area predictor. Qwen2.5-0.5B fine-tuned to read a placement and write
# its routed tracks and width (cellgym.llm.arealm), two prompt formats: raw columns, and raw + a computed
# channel-density line. Trained on the run28 probe4 labels, scored on probe3 and the standard sets,
# compared with the rules and the feature models (cellgym.llm.ranklab). One GPU job at a time.
#   bash cellgym/llm/run29_lm_2026_12_17.sh [TAG TRAINFILES...]      (WSL distro Ubuntu, venv ~/lg-env)
# TAG (default a) names the outputs; TRAINFILES default to out/llm/rank/train.jsonl.
cd "$(dirname "$0")/../.." || exit 1
source "${LG_ENV:-$HOME/lg-env}/bin/activate"
export PYTHONPATH=. HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
P=out/llm/progress; K=out/llm/rank
TAG=${1:-a}; shift
SRC="${*:-$K/train.jsonl}"
EP=${LM_EPOCHS:-6}
say() { echo "run29 lm $TAG $* $(date)" >> $P; }
say start
SC=""
for f in raw prof; do
  D=$K/lm_${TAG}_$f; M=out/llm/area_${TAG}_$f
  [ -f $D.jsonl ] || python -m cellgym.llm.arealm data --src $SRC --fmt $f --out $D.jsonl > $D.data.txt 2>&1 || say "FAILED data $f"
  [ -f $M/done.json ] || python -m cellgym.llm.train --model Qwen/Qwen2.5-0.5B --data $D.jsonl --out $M --epochs $EP --lr 1e-4 \
      --micro-tokens 2048 --tokens-per-step 16384 --seed 0 > $M.train.log 2>&1 || say "FAILED train $f"
  say "trained $f"
  for t in ${LM_TESTS:-test std}; do
    [ -f $D.$t.scores.jsonl ] || python -m cellgym.llm.arealm score --model $M/model --fmt $f --fit $D.fit.json --src $K/$t.jsonl \
        --out $D.$t.scores.jsonl > $D.$t.acc.txt 2> $D.$t.err || say "FAILED score $f $t"
  done
  say "scored $f"
  SC="$SC LM_$f"
done
for t in ${LM_TESTS:-test std}; do
  CELLGYM_DEVICE=cpu python -m cellgym.llm.ranklab --train ${RL_TRAIN:-$K/train.jsonl} --test $K/$t.jsonl \
      --scores "LM raw=$K/lm_${TAG}_raw.$t.scores.jsonl" --scores "LM + density line=$K/lm_${TAG}_prof.$t.scores.jsonl" \
      > $K/ranklab_${TAG}_$t.txt 2> $K/ranklab_${TAG}_$t.err || say "FAILED ranklab $t"
done
say done
echo "RUN29_LM_${TAG}_DONE $(date)" >> $P
