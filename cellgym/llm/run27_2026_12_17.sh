#!/bin/bash
# run27: ground truth (KLayout + Magic + Netgen) for the two new claims of run26.
#   bash cellgym/llm/run27_2026_12_17.sh export     in the WSL distro Ubuntu (venv ~/lg-env)
#   bash cellgym/llm/run27_2026_12_17.sh audit      in Ubuntu-22.04 as root (conda env cellgym), after export
# 1. classical128: the layouts the classical placer deploys on the standard test sets with 128 tries
#    (fewest-column selection, area-optimal tracks), one per cell.
# 2. tall16: the classical placements at 48 and 64 devices per side routed with up to 16 channel tracks
#    (CELLGYM_MAX_TRACKS=16), every routed fewest-column layout, fast-check failures included.
cd "$(dirname "$0")/../.." || exit 1
G=out/gtaudit; P=out/llm/progress
say() { echo "run27 $* $(date)" >> $P; }
if [ "$1" = export ]; then
  source "${LG_ENV:-$HOME/lg-env}/bin/activate"; export PYTHONPATH=. CELLGYM_STATE=v3
  python -m cellgym.llm.gtexport out/llm/scale/std/uniform128.jsonl --out $G/classical128 --k 128 --jobs 6 > $G/classical128.export.txt 2>&1 || say "FAILED export classical128"
  say "exported classical128"
  CELLGYM_MAX_TRACKS=16 python -m cellgym.llm.gtexport out/llm/scale/hybrid/uniform.jsonl --out $G/tall16 --k 128 --all-routed --jobs 6 \
    --extra i20d48=out/probe2/i20d48:all i24d64=out/probe2/i24d64:all --sets i20d48 i24d64 > $G/tall16.export.txt 2>&1 || say "FAILED export tall16"
  say "exported tall16"
elif [ "$1" = audit ]; then
  source ~/miniforge3/etc/profile.d/conda.sh; conda activate cellgym; export PDK_ROOT=$HOME/pdk PYTHONPATH=.
  python -m cellgym.check.audit $G/classical128 --cells $G/classical128 --jobs 6 --workdir $HOME/gt/classical128 \
    --json $G/classical128.audit.json --md $G/classical128.audit.md > $G/classical128.audit.txt 2>&1 || say "FAILED audit classical128"
  say "audited classical128"
  CELLGYM_MAX_TRACKS=16 python -m cellgym.check.audit $G/tall16 --cells $G/tall16 --jobs 6 --workdir $HOME/gt/tall16 \
    --json $G/tall16.audit.json --md $G/tall16.audit.md > $G/tall16.audit.txt 2>&1 || say "FAILED audit tall16"
  say "audited tall16"
else
  echo "usage: $0 export|audit"; exit 2
fi
