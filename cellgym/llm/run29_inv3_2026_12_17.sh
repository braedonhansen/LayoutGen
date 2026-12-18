#!/bin/bash
# run29 (invariance, part 3): do the net names act through their tokens or through the order they give the
# state lines? m1-m4: new numbers, same sort order. o1-o4: the cell's own names permuted. Waits for arm b.
cd "$(dirname "$0")/../.." || exit 1
source "${LG_ENV:-$HOME/lg-env}/bin/activate"
export PYTHONPATH=. CELLGYM_STATE=v3 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
P=out/llm/progress; O=out/llm/inv; M=out/llm/step05big/model
while ! grep -aq "RUN29_LM_b_DONE" $P; do sleep 30; done
X=""; for v in m1 m2 m3 m4 o1 o2 o3 o4; do X="$X $v=out/inv3/$v:all"; done
echo "run29 inv3 start $(date)" >> $P
[ -f $O/big_mo.jsonl ] || python -m cellgym.llm.infer --model $M --mode step --k 1 --temperature 0 --batch 96 --extra $X --out $O/big_mo.jsonl > $O/big_mo.log 2>&1 || echo "run29 inv3 FAILED" >> $P
cat $O/big_all.jsonl $O/big_mo.jsonl > $O/big_all3.jsonl
python -m cellgym.llm.invprobe report --greedy $O/big_all3.jsonl --sampled $O/big_t07.jsonl > $O/big_report3.txt 2> $O/big_report3.err
echo "run29 inv3 done $(date)" >> $P
