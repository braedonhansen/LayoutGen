#!/bin/bash
# run29 (GPU, arm b): the area-predictor language model with about three times the probe4 labels and no
# small cells (train.jsonl + train2.jsonl), tested like arm c. Separates label count from size coverage.
cd "$(dirname "$0")/../.." || exit 1
P=out/llm/progress; K=out/llm/rank
while ! grep -aq "RUN29_LABELS_DONE" $P; do sleep 30; done
while ! grep -aq "run29 inv2 done" $P; do sleep 30; done
cat $K/train.jsonl $K/train2.jsonl > $K/trainb.jsonl
LM_TESTS="test std_te" RL_TRAIN=$K/trainb.jsonl bash cellgym/llm/run29_lm_2026_12_17.sh b $K/trainb.jsonl
