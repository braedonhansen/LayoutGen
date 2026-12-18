#!/bin/bash
# run29 (invariance, part 4): the same rename probe with the model as the picker inside the classical rule
# (hybrid, greedy pick, one placement per copy): does the shortlist take the spelling out of the answer?
cd "$(dirname "$0")/../.." || exit 1
source "${LG_ENV:-$HOME/lg-env}/bin/activate"
export PYTHONPATH=. CELLGYM_STATE=v3 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
P=out/llm/progress; O=out/llm/inv; M=out/llm/step05big/model
X=""; for v in v0 r1 r2 r3 r4 s1 s2 s3 s4; do X="$X $v=out/inv/$v:all"; done
echo "run29 inv4 start $(date)" >> $P
[ -f $O/hyb_greedy.jsonl ] || python -m cellgym.llm.hybrid --model $M --k 1 --temperature 0 --extra $X --out $O/hyb_greedy.jsonl > $O/hyb_greedy.log 2>&1 || echo "run29 inv4 FAILED" >> $P
python -m cellgym.llm.invprobe report --greedy $O/hyb_greedy.jsonl > $O/hyb_report.txt 2> $O/hyb_report.err
echo "run29 inv4 done $(date)" >> $P
