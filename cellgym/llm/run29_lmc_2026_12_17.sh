#!/bin/bash
# run29 (GPU, arm c): the area-predictor language model with small cells in training: probe4 labels plus
# half of the standard-set labels (cells split by id hash), tested on probe3 and the other half.
cd "$(dirname "$0")/../.." || exit 1
while ! grep -aq "run29 inv big done" out/llm/progress; do sleep 30; done
LM_TESTS="test std_te" RL_TRAIN=out/llm/rank/trainc.jsonl bash cellgym/llm/run29_lm_2026_12_17.sh c out/llm/rank/trainc.jsonl
