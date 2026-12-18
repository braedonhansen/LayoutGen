# Handoff: continuing on another machine (written 2026-11-24, updated 2026-11-27 after the fourth local session)

Branch `m4-benchmark`. Everything needed to pick the work up is in this repo; nothing below depends on
the machine it was written on. Full results and reasoning: [`llm_runs.md`](llm_runs.md) (read the last
six sections first). The project plan and open-item list live in the private notebook doc on claude.ai,
not in this repo.

## Where the work stands (updated 2026-12-17, sixth local 3090 session)

- **Scale path (2026-11-27/28, `llm_runs.md` last three sections).** A search-free randomised greedy placer
  (`cellgym/llm/classical.py`) matches or beats the release model on columns on every set and keeps working to
  64 per side (within 1.6-3.3% of the column floor). `step05big` (run22: step05v3s_e2 + 1 epoch with 8,000
  cells at 10-32 per side and 3-4 stages, labelled by that placer, `cellgym/llm/bigcorpus.py`) equals the
  placer's best of 1,000 with 32 samples at 14-24 per side (66 of 70 cells), is level with it at equal sample
  count there, and is behind from 32 per side up; it is ahead on 1 of 110 cells and far slower. It is not a
  release candidate: standard test sets, routing and area were not run on it.
- **Hybrid (run23, `cellgym/llm/hybrid.py`): the classical rule makes the shortlist, step05big picks.** At equal
  tries it beats the classical placer on every probe set from 8 tries up, also at 48 and 64 per side (outside
  training); hybrid best of 32 = classical best of 1,000 up to 48 per side. It does not go below classical
  best of 1,000 (6 fewer / 99 same / 5 more of 110 cells at 128 tries) except perhaps at 64 per side (3.5
  against 4.0-4.2, 10 cells, still falling). Wall-clock about equal (GPU against one core).
- **Routed (run24, `cellgym/llm/routecmp.py`).** To 24 per side and 4 stages all 80 cells route and pass for both
  methods; hybrid 32 is 0.3-3% smaller in area than classical 32 and level with classical 1,000. From 32 per
  side the 8-track template is the limit: channel density 9 / 13 / 17 at 32 / 48 / 64 per side, 7-9 / 0-3 / 0 of
  10 cells route, and the hybrid is no better on routability. Next, in order: (1) density-aware selection:
  among fewest- and near-fewest-column placements pick the lowest `congest.density`, measure cells routed and
  area at 32-48 per side for both methods; (2) if that helps, make density part of the hybrid's pick (shortlist
  by rule, score by model, break ties by density) or of the labels; (3) decide whether to raise
  `MAX_CHANNEL_TRACKS` (needs DRC ground truth on the taller template); (4) the release model as the picker on
  the standard test sets; (5) ground-truth audit of the routed probe layouts. Keep CPU jobs at 8 and
  cap GPU memory in training (run22 filled the card; the user wants headroom).
- **2026-12-15/17 session (`llm_runs.md`, last three sections).** (1) Density-ordered candidate selection
  (`routecmp.py --src name=file:K:dens+S`): 0.5-1.5% smaller area, 10 of 10 route at 32 per side, no fix at 48.
  (2) Picker-only models `pick1` / `pick2` (`hybriddata.py`, `run25_2026_12_15.sh`; decision steps only, 13% of
  steps, about 1 h of training): as good as step05big inside the hybrid, not better; density-preferring labels
  did not lower density. (3) `nested.py`, a model-free lookahead search: same break counts as every other
  method up to 48 per side (so columns are done there), better only at 64 per side; with density as the
  objective 48 and 64 per side still do not fit the 8-track template. Weights `out/llm/pick1`, `out/llm/pick2`
  are on the 3090 PC only.
- **run26 (2026-12-17, `run26_2026_12_17.sh`, `llm_runs.md` last section, tables in
  `bench/results/run26_2026_12_17/`).** (A) Pickers on per-option rollout values (`valuedata.py`; pick3 breaks,
  pick4 breaks then density, pick5 from the base model): no better than step05big from 8 tries up on six new
  40-cell probe sets (`out/probe3`); one greedy pass stays at 2-7 breaks against 1-3 best known; the two
  density-labelled pickers are 0.4 breaks better greedy, the only repeated signal. (C) **On the standard test
  sets the classical placer alone, scored with the release recipe, is smaller than the release model at 32
  tries on 11 of 12 sets and 0.9-3.1% under Euler at 128 tries**; the release model as picker changes nothing
  at 32 samples. (B/E) On probe3 classical 1,000 with density selection has the smallest routed area on
  every set. (D) With up to 16 tracks (`CELLGYM_MAX_TRACKS=16`, or `routecmp --max-tracks 16`) 48 and 64 per
  side route and pass the fast checker (10 of 10 for classical 128). Weights `pick3`-`pick5` are on the 3090
  PC only and are not worth moving.
- **Reading of run26: placement is saturated.** No learned variant beats a randomised greedy rule with
  selection on columns or area at any size measured; the model only saves tries, and tries are cheap. The
  measured headroom is elsewhere: at equal transistor sizes the layouts are about 40% larger than hand-made
  sky130_fd_sc_hd cells (run29 C: 12-18% width, 19-27% height, 26 cells with a reference), which belongs to
  the template and the router, against the 1-3% placement is fought over. See "Next steps".
- **Framing since 2026-12-17: a side project exploring EDA, not a release.** Findings are recorded as
  exploration; the thread worth showing is capability failed -> what the model saw -> data change -> result.
- **run28 / run29** (`bench/llm_runs.md`): candidates of one cell differ by 20% in routed area; fewest columns
  first beats the density-first order in use (first pick 1.8% over the best candidate against 4.0%) and
  feature models and a fine-tuned LM only match it; the LM reads routed tracks from a placement only when a
  computed density line is in its input (2-6% exact on unseen sizes without, 37-58% with); the placement
  model is invariant to device order but its greedy answer changes with net names on 82% of cells.
  Later the same night: with small cells in the labels the raw input does as well as the density line
  (0.53-0.65), three times the large-cell labels fix in-range accuracy but not smaller cells, and make the
  density-line model transfer worse; tokens alone and order alone each change the placement on 77% of cells.
  Not done: columns-first as the default selection order (`routecmp` still uses density first); the
  canonical-name retrain.
- **Release candidate: `step05v3s_e2`** (state v3, 2 epochs; second seed `step05v3s_e2_s2`). It replaces
  step05v2s: level at best-of-32, better at best-of-8 on the far sets, stage probes with selection measured
  (0.995 / 1.014 on 2 / 3 stages). Both seeds agree to 0.006 at best-of-32 on every set with 75 cells or more.
  **Needs `CELLGYM_STATE=v3` on every infer/score/distill command.**
- **Ground truth now runs on the 3090 PC** (WSL distro `Ubuntu-22.04`, see `env/LOCAL.md`). All 4,137 layouts deployed by step05v2s and both seeds of step05v3s_e2 (single-stage sets, stage probes, large probes) are clean under KLayout DRC, Magic DRC and Netgen LVS; the fast checker agreed on every one. On the 1,234 single-stage test cells an exact solver finishes, step05v3s_e2 is at the minimum column count on 1,177.
  Export with `python -m cellgym.llm.gtexport`, audit with `python -m cellgym.check.audit`; summaries in
  `bench/results/gt_audit_2026_11_26/`.
- **Large probes** (8-16 inputs, 14-24 per side; `run21_2026_11_26.sh`): at k = 32 every cell passes and the
  column count is within 2.4-4.5% of a search-free lower bound (`regret.break_lower_bound`,
  `python -m cellgym.llm.bound`). The Euler search and the exact solver do not finish there.
- `cellgym/llm/reproduce.sh [SEED]` chains corpora, training, evaluation and layout export for the release
  model. Run end to end from a clean clone on 2026-11-27 (6 h 45 min after corpora): data byte-identical, results
  within 0.004 of seed 1 on single-stage sets, one 3-stage cell of 30 without a passing layout (the fewest-column
  rule has no fallback to the next column count; worth adding).
- `README.md` has a "Learned placement model" section with the release tables and the stated limits.
- Open for discussion with the owner: the headline is parity with the Euler baseline (0.98-1.01), not a win;
  the argument for the model is that it keeps working where the search stops. Weights are not published
  (publishing needs the owner's go-ahead).

- 2026-11-26 additions (last four sections of `llm_runs.md`): `cellgym/llm/regret.py` gives the exact per-step
  break regret of a placement; state v3 (`CELLGYM_STATE=v3`, an `odd:` line) and two models on it,
  `step05v3s` (1 epoch) and `step05v3s_e2` (2 epochs), script `run20_2026_11_26.sh`. **v3 models need
  `CELLGYM_STATE=v3` on every infer/score/distill command.** step05v3s_e2 is level with step05v2s at
  best-of-32, better at best-of-8 on the far sets, and its stage probes with selection are unmeasured, so
  step05v2s stays the current model until run14 is run on it.
- 2026-11-25 additions: a second seed of step05v2s (`step05v2s_s2`, run16) reproduces the 3-stage result;
  the single-shot mean was studied (run17 temperature, run18 distillation). `step05v2s_d1` / `_d2` are the
  distilled models (better single-shot mean, d1 same best-of-32).

- Previous model: `step05v2s` (SL only, Qwen2.5-0.5B step policy, v2 state; weights in `out/llm/step05v2s/model`
  on the 3090 PC, not in the repo). **Trained on:** <= 5 inputs, <= 9 devices per side, stack <= 4, 1-2 stages,
  1 output. **Tested on:** 6-10 inputs, stack 5-6, 10-12 per side, probes up to 16 inputs / 24 per side,
  3 stages with 1-2 outputs. The top rung of every axis stays unseen.
- **Deployment recipe: sample k = 32, route only the fewest-column placements** (`score --select fewcol --k 32`;
  3-5 routed per cell). With it step05v2s is at or below Euler area on 6-10 inputs, stack 5-6 and 10 per
  side, 1.011 at 11 and 1.003 at 12 per side, 1.005 on 2-stage and 1.017 on unseen 3-stage cells (one draw;
  level with step05v2 on the single-stage sets).
- Everything runs locally now (`env/LOCAL.md`); no pod is needed. Scripts `cellgym/llm/run11..run16_2026_11_24.sh`, `run17..run18_2026_11_25.sh`, `run19..run20_2026_11_26.sh`.
- Findings of this session (details in `llm_runs.md`, the 2026-11-24 sections):
  - RL with an entropy bonus is not worth it at k > 8: fixed coefficient 0.05 collapses diversity (rl8), 0.3 and
    0.6 diverge (rl10, rl11), per-step break shaping is neutral (rl9), and "SL, sample more" beats every RL
    model at k = 32. rl6's good result came from its controller's late push, not from a small bonus.
  - The composition gap was diffusion breaks at stage boundaries. More samples and a familiar spelling of the
    stage nets help a little; putting 2-stage cells in the corpus (`cellgym/llm/stagecorpus.py`) fixes most of
    it, carries to 3 stages, and costs nothing on single-stage cells.
- Area is a column-count problem (r = 0.93); there is no track lever.

## Next steps (in order)

0. **After run26 (2026-12-17), the order below is superseded at the top:** (a) done, run27: 1,249 classical
   layouts on the standard sets and 29 layouts with 10-16 tracks at 48 / 64 per side are all clean under KLayout, Magic
   and Netgen (`bench/results/run27_2026_12_17/`); the default track limit is still 8;
   (b) decide the release: the honest headline is the pipeline plus a search-free placer that beats the Euler
   reference, with the model as a measured negative result on placement, or the model release as planned with
   that comparison stated; (c) the gap to hand-made cells (template height, routing on li1 / poly, shared
   contacts) is where area is left, and is where a learned component would have to be aimed (track
   assignment, routing choices), not at column order; (d) if a learned placer is still wanted, it needs an
   objective the rule cannot evaluate in milliseconds (routed area or routability predicted from a
   placement, as a ranker over the rule's candidates).

1. The remaining gap is the **mean** (k = 1): 6-19% above Euler on unseen sets at T = 0.7, and it is
   already present on the training cells (a fitting / lookahead problem, not generalisation). Measured so far,
   greedy label-match on the 5,000 cells of `out/distill1` (7 min per model, the metric to move first):
   step05v2s 42%, + state v3 50%, + second epoch 62%; distillation rounds on v2 42% -> 54% -> 59%. Every one of
   these improves the fit to training cells much more than held-out greedy area, which moves by 0.00-0.02 and
   gets worse on 3 stages for both the 2-epoch and the twice-distilled model. Per-step regret says the loss is
   now spread over all steps (start 10%, gate/sd 2% each, restarts 15% wrong), no single target left. Next, in
   order: (a) done 2026-11-26 (run14 and run17 on `step05v3s_e2`: it replaces step05v2s); (b) distill from step05v3s_e2 (run18 with
   `CELLGYM_STATE=v3`, `BASE=step05v3s_e2`, data built in v3) since distillation gave the best held-out greedy;
   (c) the 3-stage regression under better fitting: more 2-stage cells or 3-stage cells in the corpus;
   (d) a larger base (Qwen2.5-1.5B). More epochs on state v2 alone was not measured (`run19` exists, ~7 h for 3).
2. Area references for the 14-24-per-side probes (needs a compact search). Columns now have a lower bound
   (`cellgym.llm.bound`); area there is still unreferenced.
3. Second seed for step05v2 (single-stage training only; still one seed). step05v2s has two
   (`out/llm/step05v2s_s2`, run16): the 3-stage result reproduces (best-of-32 1.014 / 1.007), seed spread is
   <= 0.002 at fewest-column best-of-32 on all single-stage sets but 12 per side (0.011), and up to 0.025 on
   the plain k = 8 mean.
4. Multi-output training cells (the 3-stage probe's `OUT1 OUT2` are still unseen tokens), then a 4-stage probe
   as the new top rung.
5. Release packaging: decide where the weights go, write a model card from the README section, add a
   fallback to the next column count in fewest-column selection and re-measure the 3-stage pass rate.

## Restore the local state

`out/` is git-ignored. No model weights from run7 or run10 exist anywhere (the pods are gone), so the
saved samples are the only record of those policies. They are bundled in [`results/`](results/):

```bash
mkdir -p out/llm/run7 out/llm/run10/a out/llm/run10/b out/llm/run10/c
tar xzf bench/results/results_run7.tgz    -C out/llm/run7
tar xzf bench/results/results_run10_a.tgz -C out/llm/run10/a   # step05v2 (SL, v2 state)
tar xzf bench/results/results_run10_b.tgz -C out/llm/run10/b   # rl6
tar xzf bench/results/results_run10_c.tgz -C out/llm/run10/c   # rl7
tar xzf bench/results/local_state_2026_11_24.tgz               # out/arearef, out/tradeoff, out/probe
tar xzf bench/results/eval_sets_2026_11_24.tgz                 # out/ood6..10, oodstack5/6, ooddev10..12, adder
tar xzf bench/results/scale_state_2026_11_29.tgz               # out/probe2, run22-24 samples, tables and logs
mkdir -p out/synthbig && xz -dc bench/results/synthbig_plans_2026_11_27.jsonl.xz > out/synthbig/plans.jsonl
```

The last bundle holds the unseen-axis test sets as built (each `out/<set>_build.txt` records the
generator parameters). `cellgym/llm/infer.py` `SETS` maps set names to these directories.

### Switching machines (written 2026-11-29)

The two bundles added on 2026-11-29 hold everything from the scale work that cannot be rebuilt byte for byte:
the `out/probe2` cells, the large-cell corpus `out/synthbig/plans.jsonl` (its labels come from the classical
placer, whose tie-breaking follows hash order, so a rebuild gives different labels), and the sample files
behind the run22-24 tables (`out/llm/scale/step05big/{t0,k32}.jsonl`, `out/llm/scale/hybrid/{model,uniform}.jsonl`).
Not bundled: `out/llm/scale/hybrid/uniform1000.jsonl` (100 MB; `run24_2026_11_28.sh` rebuilds it in 8 min,
not identical) and `out/llm/data_big` (rebuilt from the corpora by the `cellgym.llm.build` line of run22).

**Model weights are not in the repo and exist only on the 3090 PC** (958 MB each, `model.safetensors`
sha256 prefix): `out/llm/step05v3s_e2` (release candidate, 1a79ed9fb388b603), `out/llm/step05v3s_e2_s2`
(3a42bb564c936cd0), `out/llm/step05big` (e0d475ba6a1365c4). On another machine either copy those three
`model/` directories over, or retrain:

- `step05v3s_e2`: `bash cellgym/llm/reproduce.sh` (6 h 45 min on the 3090 from a clean clone; results within
  0.004 on single-stage sets, not the same weights).
- `step05big`: restore `out/synthbig/plans.jsonl` as above, then `bash cellgym/llm/run22_2026_11_27.sh`
  (it skips the corpus step when the file exists; training 4 h 33 min; it filled the 24 GB card, lower
  `--micro-tokens` first). Then `run23` and `run24` for the hybrid and routing tables.

Every run22-24 table can be re-derived from the bundled sample files without any weights
(`cellgym.llm.classical`, `cellgym.llm.bound`, `cellgym.llm.routecmp`); only new sampling needs a model.

Rebuild the rest (all free, deterministic):

```bash
python -m cellgym.netlists.generate --out out/cells
python -m cellgym.baselines.euler --out out/plans
python -m cellgym.llm.build --out out/llm/data_v2 --steps-per-plan 0   # SL data, v2 state
python -m cellgym.llm.tradeoff --report                                # rewrites out/tradeoff/report.md
python -m pytest tests                                                 # last full run: 302 passed, 11 skipped
```

A pod run needs the repo plus `out/arearef`, `out/probe` and the test-set directories uploaded to the pod
(the run scripts expect them shipped, not built there). Ground truth
(KLayout, Magic, Netgen) needs the WSL2 environment in [`../env/SETUP.md`](../env/SETUP.md); on the 3090 PC
it is the `Ubuntu-22.04` distro (`../env/LOCAL.md`).

## Machine setup for pod runs

- `runpodctl` on the PATH, and an API key in the environment variable `RUNPOD_API_KEY_LAYOUTGEN`
  (Pods read/write + Billing read). `pod_watch.sh` maps it to `RUNPOD_API_KEY` for its own calls only.
  Do not reuse or overwrite any other `RUNPOD_API_KEY` on the machine.
- An SSH key registered with RunPod. Pass the public key as `env.PUBLIC_KEY` when creating the pod;
  `startSsh` alone injected the string "null".
- Image `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404`, then
  `pip install --break-system-packages transformers==4.57.1`.
- A40: billed about $0.59/h (the listed price can be about half the billed rate; check billing right
  after creation). An RTX 5090 billed $1.39/h against a listed $0.69.
- No volume was used: a dropped host loses everything on the pod (run8 was lost this way). Pull bundles
  as they are produced; download from the pod runs at about 4 MB/s. Score locally, not on the pod.
- Watcher: `bash cellgym/llm/pod_watch.sh POD_ID IP PORT DONE_MARKER LOCAL_DIR [MAX_HOURS] [BUNDLE_GLOB]`.
  It pulls bundles on every poll and deletes the pod on the done marker, a dead host, or the deadline.
  Its delete path has not yet been exercised on a real pod, so confirm the pod is gone after the first use.
- Run scripts to copy from: `cellgym/llm/run10_2026_11_19.sh` (latest), `run7_2026_11_18.sh`.

## Working rules carried over

- Never leave a billed pod idle. Terminating it is the first action when a run finishes (an idle pod cost
  about $5 on 2026-11-20; spend that session was $10.20 against a $7 cap).
- Report every result as trained-on against tested-on, per axis.
- Environment switches: `CELLGYM_STATE=v1|v2|v3` (step state, default v2; the release model is v3), `CELLGYM_AREAREF=heur|euler+heur`.
