#!/bin/bash
# run29 (invariance, part 5): for scale next to part 4, 8 sampled tries of the hybrid and of the classical
# rule alone (uniform pick) on the original spelling.
cd "$(dirname "$0")/../.." || exit 1
source "${LG_ENV:-$HOME/lg-env}/bin/activate"
export PYTHONPATH=. CELLGYM_STATE=v3 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
O=out/llm/inv; M=out/llm/step05big/model
python -m cellgym.llm.hybrid --model $M --k 8 --temperature 0.7 --extra v0=out/inv/v0:all --out $O/hyb_t07.jsonl > $O/hyb_t07.log 2>&1
python -m cellgym.llm.hybrid --pick uniform --k 8 --extra v0=out/inv/v0:all --out $O/uni_k8.jsonl > $O/uni_k8.log 2>&1
echo "run29 inv5 done $(date)" >> out/llm/progress
