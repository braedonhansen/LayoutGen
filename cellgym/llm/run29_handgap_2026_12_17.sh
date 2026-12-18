#!/bin/bash
# run29 (hand-made gap): re-route found placements at sky130_fd_sc_hd "_1" transistor sizes. CPU, 2 processes.
cd "$(dirname "$0")/../.." || exit 1
source "${LG_ENV:-$HOME/lg-env}/bin/activate"
export PYTHONPATH=. CELLGYM_STATE=v3
python -m cellgym.llm.handgap --src out/llm/rank/std.jsonl --out out/handgap/unit.jsonl --jobs 2 \
  --sets val test_id ood6_dev ood7_dev ood8_dev ood9_all ood10_all oodstack5_dev oodstack6_all > out/handgap/unit.txt 2> out/handgap/unit.err
echo "run29 handgap done $(date)" >> out/llm/progress
