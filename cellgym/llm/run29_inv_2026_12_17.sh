#!/bin/bash
# run29 (invariance): the placement model (step05big, state v3) on 240 probe3 cells under rewrites of the
# netlist that keep the circuit the same (cellgym.llm.invprobe): greedy on 13 copies, 8 sampled tries on
# the original. GPU, one job. Waits for the area-predictor job to finish.
cd "$(dirname "$0")/../.." || exit 1
source "${LG_ENV:-$HOME/lg-env}/bin/activate"
export PYTHONPATH=. CELLGYM_STATE=v3 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
P=out/llm/progress; O=out/llm/inv; M=${INV_MODEL:-out/llm/step05big/model}; TAG=${INV_TAG:-big}
mkdir -p $O
while ! grep -aq "RUN29_LM_a_DONE" $P; do sleep 30; done
X=""; for v in v0 r1 r2 r3 r4 s1 s2 s3 s4 d1 d2 d3 d4; do X="$X $v=out/inv/$v:all"; done
echo "run29 inv $TAG start $(date)" >> $P
[ -f $O/${TAG}_greedy.jsonl ] || python -m cellgym.llm.infer --model $M --mode step --k 1 --temperature 0 --batch 96 --extra $X --out $O/${TAG}_greedy.jsonl > $O/${TAG}_greedy.log 2>&1 || echo "run29 inv FAILED greedy" >> $P
[ -f $O/${TAG}_t07.jsonl ] || python -m cellgym.llm.infer --model $M --mode step --k 8 --temperature 0.7 --batch 96 --extra v0=out/inv/v0:all --out $O/${TAG}_t07.jsonl > $O/${TAG}_t07.log 2>&1 || echo "run29 inv FAILED t07" >> $P
python -m cellgym.llm.invprobe report --greedy $O/${TAG}_greedy.jsonl --sampled $O/${TAG}_t07.jsonl > $O/${TAG}_report.txt 2> $O/${TAG}_report.err
echo "run29 inv $TAG done $(date)" >> $P
