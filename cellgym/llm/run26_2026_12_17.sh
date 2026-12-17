#!/bin/bash
# The 24-hour batch of 2026-12-17: which path is worth following after run22-25?
#   A  value-labelled pickers: per-option rollout values as labels (cellgym/llm/valuedata.py), objective
#      breaks (pick3) and (breaks, density) (pick4), both continuing step05big; pick5 = the same labels from
#      the base model, with no full-step stage at all.
#   B  larger probes (out/probe3, 40 cells per set at 20-32 per side and 3-4 stages) so that differences
#      between pickers can be told from noise; every picker evaluated there (greedy, 8 at T=0.3, 32 at T=0.7).
#   C  the hybrid on the standard test sets with the release model as picker, scored for area against Euler
#      at 1 / 4 / 8 / 32 placements, and the classical placer alone scored the same way (never routed there).
#   D  a taller template (up to 16 channel tracks) on the 48 and 64 per side probes, fast checker only.
#   E  on probe3: classical 128 / 1,000, nested search, and routing of the pickers' placements.
# One GPU job at a time (GPU chain, foreground); CPU work in one background chain at <= 6 processes.
#   bash cellgym/llm/run26_2026_12_17.sh      progress in out/llm/progress, last line RUN26_DONE
cd "$(dirname "$0")/../.." || exit 1
source "${LG_ENV:-$HOME/lg-env}/bin/activate"
export PYTHONPATH=. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CELLGYM_STATE=v3
D=out/llm; P=$D/progress; E=$D/scale/probe3; S=$D/scale/std; H=$D/scale/hybrid; R=out/probe3
mkdir -p $E $S $R
say() { echo "run26 $* $(date)" >> $P; }
waitfor() { while [ ! -e "$1" ]; do sleep 60; done; }
X3=""; for s in i10d20 i12d24 i14d28 i16d32 stage3 stage4; do X3="$X3 p3_$s=$R/$s:all"; done
say "start"

cpu_chain() {
  # B: probes
  if [ ! -f $R/ready ]; then
    for spec in 10:20:5 12:24:5 14:28:6 16:32:6; do
      timeout 5400 python -m cellgym.llm.probe --out $R --spec $spec --count 40 > $R/gen_${spec//:/_}.log 2>&1 &
    done
    timeout 5400 python -m cellgym.llm.probe --out $R --stages 3 --per-side 12:20 --outputs 1:2 --max-primary 7 --count 40 > $R/gen_stage3.log 2>&1 &
    timeout 5400 python -m cellgym.llm.probe --out $R --stages 4 --per-side 20:28 --outputs 1:2 --max-primary 8 --count 40 > $R/gen_stage4.log 2>&1 &
    wait
    python - > $R/overlap.txt 2>&1 <<'PY'
import json
from pathlib import Path
train = {json.loads(l)["id"] for l in open("out/synthbig/plans.jsonl")}
for d in sorted(Path("out/probe3").iterdir()):
    f = d / "index.json"
    if f.exists():
        idx = json.loads(f.read_text())
        drop = [c for c in idx if c in train]
        for c in drop:
            idx.pop(c)
        f.write_text(json.dumps(idx, indent=1) + "\n")
        print(d.name, "cells", len(idx), "dropped (in the training corpus)", len(drop))
PY
    touch $R/ready; say "probe3 built: $(tr '\n' ';' < $R/overlap.txt)"
  fi
  # A: value labels
  [ -f $D/data_val1/manifest.json ] || python -m cellgym.llm.valuedata --plans out/synthbig/plans.jsonl --out $D/data_val1 --jobs 6 > $D/data_val1.log 2>&1
  say "data_val1 built"
  [ -f $D/data_val2/manifest.json ] || python -m cellgym.llm.valuedata --plans out/synthbig/plans.jsonl --out $D/data_val2 --objective dens --jobs 6 > $D/data_val2.log 2>&1
  say "data_val2 built"
  # D: taller template, fast checker only
  [ -f $H/routecmp_tall.txt ] || python -m cellgym.llm.routecmp --max-tracks 16 --max-routed 4 --jobs 6 \
    --src nested_dens8=$H/nested_dens8.jsonl:4 nested_breaks=$H/nested_r2.jsonl:4 hybrid128=$H/model.jsonl:128:dens+2 classical128=$H/uniform.jsonl:128:dens+2 \
    --extra i20d48=out/probe2/i20d48:all i24d64=out/probe2/i24d64:all --out $H/routecmp_tall.json > $H/routecmp_tall.txt 2> $H/routecmp_tall.err
  say "tall template routed"
  # E: classical and nested on probe3
  if [ ! -f $E/uniform1000.jsonl ]; then
    for s in i10d20 i12d24 i14d28 i16d32 stage3 stage4; do
      python -m cellgym.llm.hybrid --pick uniform --k 1000 --extra $X3 --sets p3_$s --out $E/u_$s.jsonl > $E/u_$s.txt 2>&1 &
    done
    wait
    cat $E/u_*.jsonl > $E/uniform1000.jsonl && rm $E/u_*.jsonl
  fi
  say "probe3 classical 1000 placed"
  [ -f $E/nested.jsonl ] || python -m cellgym.llm.nested --extra $X3 --rollouts 2 --passes 4 --jobs 6 --out $E/nested.jsonl > $E/nested.txt 2>&1
  [ -f $E/classical.txt ] || python -m cellgym.llm.classical none --extra $X3 --tries 1 8 32 128 1000 --jobs 6 --out $E/classical.json > $E/classical.txt 2>&1
  say "probe3 nested and classical done"
  # C: standard sets, classical alone and scores
  waitfor $S/gpu_done
  if [ ! -f $S/uniform128.jsonl ]; then
    python -m cellgym.llm.hybrid --pick uniform --k 128 --sets val test_id ood6_dev ood7_dev ood8_dev --out $S/u_a.jsonl > $S/u_a.txt 2>&1 &
    python -m cellgym.llm.hybrid --pick uniform --k 128 --sets ood9_all ood10_all oodstack5_dev --out $S/u_b.jsonl > $S/u_b.txt 2>&1 &
    python -m cellgym.llm.hybrid --pick uniform --k 128 --sets oodstack6_all ooddev10_dev ooddev11_dev ooddev12_all adder --out $S/u_c.jsonl > $S/u_c.txt 2>&1 &
    wait
    cat $S/u_a.jsonl $S/u_b.jsonl $S/u_c.jsonl > $S/uniform128.jsonl && rm $S/u_?.jsonl
  fi
  say "std classical placed"
  for spec in e2_t0:1 e2_t07:4 e2_t07:8 e2_t07:32 uniform128:8 uniform128:32 uniform128:128; do
    f=${spec%%:*}; k=${spec##*:}
    [ -f $S/score_${f}_k$k.txt ] || python -m cellgym.llm.score $S/$f.jsonl --jobs 6 --tracks area --select fewcol --k $k --tag fewcol_k$k > $S/score_${f}_k$k.txt 2>&1
    say "std scored $f k$k"
  done
  touch $E/cpu_done; say "cpu chain done"
}

ev() {  # tag model: the picker inside the hybrid on probe3
  [ -f $E/$1_t0.jsonl ]  || python -m cellgym.llm.hybrid --model $2 --k 1 --temperature 0 --extra $X3 --out $E/$1_t0.jsonl > $E/$1_t0.txt 2>&1
  [ -f $E/$1_t03.jsonl ] || python -m cellgym.llm.hybrid --model $2 --k 8 --temperature 0.3 --extra $X3 --out $E/$1_t03.jsonl > $E/$1_t03.txt 2>&1
  [ -f $E/$1_t07.jsonl ] || python -m cellgym.llm.hybrid --model $2 --k 32 --temperature 0.7 --extra $X3 --out $E/$1_t07.jsonl > $E/$1_t07.txt 2>&1
  say "probe3 evaluated $1"
}
trn() {  # tag base data epochs
  [ -d $D/$1/model ] || python -m cellgym.llm.train --model $2 --data $3/step_train.jsonl --val $3/step_val.jsonl --out $D/$1 \
    --epochs $4 --micro-tokens 2048 --tokens-per-step 65536 --lr 5e-5 --seed 1 > $D/$1_train.log 2>&1 || { say "$1 train FAILED"; return 1; }
  say "$1 trained"
}

cpu_chain > $D/run26_cpu.log 2>&1 &

# C (GPU part): the release model as the picker on the standard sets
[ -f $S/e2_t0.jsonl ]  || python -m cellgym.llm.hybrid --model $D/step05v3s_e2/model --k 1 --temperature 0 --out $S/e2_t0.jsonl > $S/e2_t0.txt 2>&1
[ -f $S/e2_t07.jsonl ] || python -m cellgym.llm.hybrid --model $D/step05v3s_e2/model --k 32 --temperature 0.7 --out $S/e2_t07.jsonl > $S/e2_t07.txt 2>&1
touch $S/gpu_done; say "std hybrid sampled"
waitfor $R/ready
ev step05big $D/step05big/model
ev pick1 $D/pick1/model
ev pick2 $D/pick2/model
waitfor $D/data_val1/manifest.json
trn pick3 $D/step05big/model $D/data_val1 2 && ev pick3 $D/pick3/model
waitfor $D/data_val2/manifest.json
trn pick4 $D/step05big/model $D/data_val2 2 && ev pick4 $D/pick4/model
trn pick5 Qwen/Qwen2.5-0.5B $D/data_val1 2 && ev pick5 $D/pick5/model
waitfor $E/cpu_done
SRC="classical1000=$E/uniform1000.jsonl:1000:dens nested=$E/nested.jsonl:4:dens"
for t in step05big pick3 pick4 pick5; do
  [ -f $E/${t}_t0.jsonl ] && SRC="$SRC ${t}_1=$E/${t}_t0.jsonl:1 ${t}_8=$E/${t}_t03.jsonl:8:dens"
done
python -m cellgym.llm.routecmp --src $SRC --extra $X3 --max-routed 4 --jobs 7 --out $E/routecmp.json > $E/routecmp.txt 2> $E/routecmp.err
echo "RUN26_DONE $(date)" >> $P
