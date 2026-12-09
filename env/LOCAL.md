# Running locally (RTX 3090 PC, 2026-11-23)

Machine: RTX 3090 24 GB, 16 threads, WSL2 Ubuntu 26.04 with 28 GB RAM. Everything
below runs in WSL from the Windows checkout (`/mnt/c/Users/<you>/LayoutGen`);
`out/` is gitignored and has to be rebuilt (or copied) per machine.

## What runs here

| Work | Local? | Notes |
|---|---|---|
| Netlists, DSL, renderer, fast checker, baselines, tests | yes | stdlib; 233 tests pass in WSL |
| Synthetic corpus + dev/probe sets (CPU) | yes | synth5 takes 20 min at 15 jobs; 11-12-per-side Euler labels are the slow part |
| Tiny GPT pretrain / GRPO (`cellgym.synth`, `cellgym.rl`) | yes | was a 4 GB 3050; a 4090 pod did 4000 steps in ~7 min |
| Qwen2.5-0.5B SL (`cellgym.llm.train`) | yes | 24 GB, same as the 4090 pod; measured 69 min against the pod's 32 |
| Step-policy RL (`cellgym.llm.rl`) | yes | pod run was 4.9 h on an A40 (roughly 3090 speed): an overnight job |
| Bigger bases (1.5B-3B full fine-tune, 7B LoRA) | yes, not yet tried | needs `--grad-ckpt` or smaller `--micro-tokens` |
| Ground truth (KLayout + Magic + Netgen) | yes, in a second distro | WSL distro `Ubuntu-22.04` (this one is 26.04, where the KLayout `.deb` deps are gone); see "Ground truth" below |

No pod is needed for anything on the current roadmap. A pod only buys wall-clock
(parallel runs) from here on.

## Ground truth (second WSL distro, 2026-11-26)

`wsl --install -d Ubuntu-22.04 --no-launch`, then `env/SETUP.md` as root inside it (about 10 min: miniforge
env `cellgym` with Magic 8.3.465 and Netgen 1.5.272, KLayout 0.30.12, PDK open_pdks `792ef67` in `/root/pdk`).
The distro has no GPU stack and no venv; it is only used for audits. The two distros share the checkout
through `/mnt/c`, so layouts are exported in `Ubuntu` and audited in `Ubuntu-22.04`:

```bash
# in Ubuntu (lg-env): write the layouts a sample file deploys (fewest-column, k = 32) as .plan + .json
python -m cellgym.llm.gtexport out/llm/k32/TAG/samples.jsonl --out out/gtaudit/TAG --k 32 --jobs 4
# in Ubuntu-22.04 as root: wsl -d Ubuntu-22.04 -u root -- bash script.sh
source ~/miniforge3/etc/profile.d/conda.sh; conda activate cellgym; export PDK_ROOT=$HOME/pdk PYTHONPATH=.
python -m cellgym.check.audit out/gtaudit/TAG --cells out/gtaudit/TAG --jobs 6 --workdir $HOME/gt/TAG   --json out/gtaudit/TAG.audit.json --md out/gtaudit/TAG.audit.md
```

Timing: 1,249 layouts in 11-14 min at 6-12 jobs; export of the same set takes longer than that at 4 jobs (routing).
`wsl -- bash -c '... $VAR ...'` from Git Bash expands `$VAR` before the inner shell sees it: put anything
that uses shell variables in a script file and run that.

## Setup (no sudo)

```bash
uv venv --python 3.12 ~/lg-env
uv pip install -p ~/lg-env/bin/python torch --index-url https://download.pytorch.org/whl/cu128
uv pip install -p ~/lg-env/bin/python "transformers>=4.46,<5" accelerate numpy pytest safetensors
source ~/lg-env/bin/activate && cd /mnt/c/Users/<you>/LayoutGen && export PYTHONPATH=.
python -m cellgym.netlists.generate --out out/cells      # 5 s
python -m cellgym.baselines.euler --out out/plans        # 40 s
python -m pytest tests -q                                # 2.5 min; rl tests need out/cells
```

Installed here: torch 2.11.0+cu128, transformers 4.57.6. Run from Git Bash with
`MSYS_NO_PATHCONV=1 wsl -d Ubuntu -- bash /mnt/c/...script.sh` (Git Bash rewrites
`/mnt/...` paths otherwise).

## Rebuilding `out/`

```bash
python -m cellgym.synth.generate --out out/synth5 --cache out/synth5/topologies.json --max-inputs 5 \
  --max-stack 4 --extra-devices 4 --max-devices 9 --renames 6 --jobs 14
#   -> 31184 plans, 10079 cells, 1934 topologies (about 20 min); matches run2's corpus exactly.
#   No --placements: synth5 used the default (4). With --placements 3 you get 24,616 plans / 1,932 topologies.
python -m cellgym.llm.build --out out/llm/data --steps-per-plan 0
bash cellgym/llm/run_local.sh step05_local 0             # SL + sample + score on val/test_id
```

Reproduction check (2026-11-24, `step05_local`, seed 0): 539,063 step examples and 944
optimizer steps, identical to the pod run; training 69 min (4090 pod: 32 min), sampling
34 s for val + test_id at k=8.

| set | per-sample / pass@8 | W/W_euler mean / best-of-8 | pod step05 |
|---|---|---|---|
| val (15) | 100 / 100 | 1.108 / 0.999 | 100 / 100, 1.108 / 0.994 |
| test_id (25) | 100 / 100 | 1.094 / 1.003 | 100 / 100, 1.092 / 0.999 |

`out/ood6` rebuilt with default arguments (1 min): 968 cells, 801 pool / 167 dev, as in
`bench/pretrain_runs.md`.

The other eval sets, the probes, the area references and the trade-off cache come from the bundles
in `bench/results/` (see `bench/HANDOFF.md`, "Restore the local state"); the bundled `out/ood6` is
identical to the local rebuild. Each `out/<set>_build.txt` records that set's generator arguments.

Local runs: `cellgym/llm/run11_2026_11_24.sh` (SL + two 60-step RL runs, weights kept under
`out/llm`). Keep the PC from sleeping while it runs.

Later the same day: `run12` (k = 32 sampling, fewest-column scoring), `run13` (entropy coefficient sweep),
`run14` (stage probes at k = 32 under three spellings) and `run15` (SL on synth5 + the 2-stage corpus,
`out/llm/step05v2s`, 91 min). Rebuild the 2-stage corpus (6 min at 8 jobs):

```bash
python -m cellgym.llm.stagecorpus --out out/synth2s --stages 2 --count 2500 --per-side 3:9 --seed 9100   --exclude out/probe/stage2 out/probe/stage3 --jobs 8      # 7,975 plans, 2,413 cells
```

2026-11-25: `run16` (second seed, 90 min training + 2 h evaluation), `run17` (temperature sweep, 1.8 h for two
models), `run18` (self-distillation: 55 min sampling 5,000 training cells at k = 8, 18 min fine-tune, 2.2 h
evaluation). Greedy label-match on the training cells, 7 min per model:

```bash
python -m cellgym.llm.distill sample --model out/llm/<model>/model --plans out/synth5/plans.jsonl out/synth2s/plans.jsonl   --cells 5000 --k 1 --temperature 0 --seed 0 --out out/distill1_greedy/<model>
python -m cellgym.llm.distill select --out out/distill1_greedy/<model> --keep 1     # prints at_label / above_label
```

WSL exports `NAME` (the PC name) into every shell: never use `$NAME` as a script variable (run18 did, and
wrote its outputs under the PC name until renamed).

Do not edit a `run*.sh` while it is running: bash reads the file as it goes and the run breaks.

2026-11-26 timings (3090): 1 epoch on `data_v3s` 107 min, 2 epochs 205 min; `regret` on 5,000 cells ~8-12 min
(CPU); run12 on one model 95 min. State-v3 models: prefix every command with `CELLGYM_STATE=v3`.

# Running on a Mac (Apple silicon, 2026-12-08)

Machine: Apple M6, 12-core GPU, 32 GB unified memory, macOS. Training and inference run on the
Apple GPU through PyTorch's MPS backend, with the same code as the 3090.

## Device selection

`cellgym/llm/train.py` (`pick_device`) and `cellgym/llm/infer.py` pick the device themselves: CUDA if
present, else MPS, else CPU. Set `CELLGYM_DEVICE=cuda|mps|cpu` to force one. bf16 autocast follows the
device; fused AdamW is used on CUDA only. Nothing to change when switching machines.

Weights move freely between the two: a model trained on the 3090 loads on the Mac and the reverse
(bf16 safetensors). Copy `out/llm/<name>/` across. The same seed does not give bit-identical weights on
the two backends (different kernels), so treat cross-machine runs like a second seed.

Still CUDA-only: `cellgym/llm/rl.py` (step-policy RL). `cellgym/synth/*` and `cellgym/rl/grpo.py` fall back
to CPU, not MPS, on a Mac.

## Setup (no sudo, no Homebrew)

```bash
# uv from its GitHub release (aarch64-apple-darwin), placed in ~/.local/bin
uv venv --python 3.12 .venv            # in the repo; .venv is git-ignored
uv pip install -p .venv/bin/python torch "transformers>=4.46,<5" accelerate numpy pytest safetensors
export PYTHONPATH=.                    # and CELLGYM_STATE=v3 for v3 models
.venv/bin/python -m cellgym.netlists.generate --out out/cells
.venv/bin/python -m cellgym.baselines.euler --out out/plans
.venv/bin/python -m pytest tests -q    # 75 s
```

Installed: torch 2.15.0, transformers 4.57.6. The default macOS wheel includes MPS; no index URL needed.
Loading a Qwen tokenizer prints an "incorrect regex pattern ... fix_mistral_regex" warning in this
transformers version; it is a false alarm for Qwen (outputs match the 3090).

## What runs here

| Work | Mac? | Notes |
|---|---|---|
| Netlists, DSL, renderer, fast checker, baselines, tests | yes | 313 passed, 18 skipped (below) |
| Qwen2.5-0.5B SL (`cellgym.llm.train`) | runs, not usable yet | out of memory, very slow; see Training speed |
| Sampling / scoring (`cellgym.llm.infer`, `score`) | yes, MPS | `step05v3s_e2` loads in ~5 s |
| Step-policy RL (`cellgym.llm.rl`) | no | CUDA-only for now |
| Ground truth (KLayout + Magic + Netgen) | no | stays on the 3090 PC's WSL `Ubuntu-22.04` |

Test skips on the Mac (none are device-related): KLayout / Magic / Netgen / sky130A PDK and the
sky130_fd_sc_hd liberty are not installed; `out/synth5` and `out/synth4` are not built here (build synth5 as in
"Rebuilding `out/`" above to clear those); one sweep needs `--runslow`.

## Training speed

Not working yet. First test (2026-12-08): fine-tune from `step05big` on 6,000 rows of the `synthbig` step data,
`--micro-tokens 4096 --tokens-per-step 65536` (run22's settings, 23 steps planned). It ran 54 min without reaching
the first log line (step 20) and then failed with `torch.OutOfMemoryError: MPS ... Insufficient Memory`. For
reference the 3090 does this setup at 4.27 s/step (step05big). So on this Mac it is at least ~30x slower than
the 3090 and runs out of memory; it is not usable for real training until that is fixed.

Untried: smaller `--micro-tokens` (e.g. 1024), `--grad-ckpt`, `PYTORCH_MPS_HIGH_WATERMARK_RATIO`, timing a
single micro-batch to find where the time goes, and whether variable batch shapes make MPS memory grow.
