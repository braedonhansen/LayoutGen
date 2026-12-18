#!/bin/bash
# run29 (invariance, part 2): which part of the renaming moves the placement: only the input letters (l1-l4)
# or only the internal nets (n1-n4). Same model and cells as run29_inv; waits for the area-predictor arm c.
cd "$(dirname "$0")/../.." || exit 1
source "${LG_ENV:-$HOME/lg-env}/bin/activate"
export PYTHONPATH=. CELLGYM_STATE=v3 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
P=out/llm/progress; O=out/llm/inv; M=out/llm/step05big/model
while ! grep -aq "RUN29_LM_c_DONE" $P; do sleep 30; done
X=""; for v in l1 l2 l3 l4 n1 n2 n3 n4; do X="$X $v=out/inv2/$v:all"; done
echo "run29 inv2 start $(date)" >> $P
[ -f $O/big_ln.jsonl ] || python -m cellgym.llm.infer --model $M --mode step --k 1 --temperature 0 --batch 96 --extra $X --out $O/big_ln.jsonl > $O/big_ln.log 2>&1 || echo "run29 inv2 FAILED" >> $P
cat $O/big_greedy.jsonl $O/big_ln.jsonl > $O/big_all.jsonl
python -m cellgym.llm.invprobe report --greedy $O/big_all.jsonl --sampled $O/big_t07.jsonl > $O/big_report2.txt 2> $O/big_report2.err
echo "run29 inv2 done $(date)" >> $P
