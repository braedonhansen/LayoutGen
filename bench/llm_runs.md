# Pretrained-LM runs: abstraction over OOD axes (2026-11-11)

Question: can the system succeed on sizes it was never trained on, if the representation carries no
size-dependent symbol and the environment holds the bookkeeping? Everything below trains only on
the synth5 corpus (<= 5 inputs, <= 9 devices per side, stack <= 4) and is tested zero-shot on every axis.
No 6+-input, 10+-per-side or stack-5+ cell is in training. (synth8 in pretrain_runs.md trained on
10-12-per-side cells and does not count as OOD on that axis.)

Code: `cellgym/llm/` (fmt, build, train, infer, score, probe; run scripts `run*_2026_11_11.sh`).
Base: Qwen2.5-0.5B (base), full fine-tune, plain text in Qwen's own tokenizer (numbers split into
digits). Augmentation: inputs renamed order-preserving onto random A-Z letters and internal nets onto
random numbers <= 40 (90% of train rows), so names are an invariance, not an axis; input count stays
untrained.

## Two pipelines

- **one-shot** (`oneshot05`): prompt = netlist text, target = the whole plan body (col/route/pin lines).
  2 epochs (653 steps, 28 min on a 4090), unconstrained sampling k=4 T=0.7.
- **step-wise placement** (`step05`): each step the model sees only an environment-computed state:
  ```
  left nmos: B OUT-n1 | B VSS-n3 | C OUT-n1 ...      unplaced devices (gate drain-source)
  left pmos: ...
  last: sd n=n2 p=p3 | g A | sd n=n3 p=OUT          last 3 columns
  next:
  ```
  and writes one column (`g B` / `sd n=n1 p=p2`). The environment (`fmt.Placer`) lists the legal
  columns and generation is restricted to them (token trie), stops when every device is placed, and the
  Euler baseline's router (`route_best`) adds contacts, routes and pins. No column numbers, no plan
  length, no netlist size in the input apart from the shrinking device lists. 1 epoch over every step
  of every corpus plan (539k examples, 944 steps, 32 min). k=8 T=0.7.
- **random-legal baseline**: the same environment and router, uniform over legal columns. It shows how
  much the environment alone solves.

## Results (per-sample / pass@k; W/W_euler = mean width of passing samples over the Euler reference,
best-of-k = narrowest passing sample per cell)

| set (cells) | step05 | step05 W/W_e (mean / best-of-8) | random legal | oneshot05 (k=4) | oneshot05 W/W_e | tiny one-shot synth7 ropeA (k=8, constrained) |
|---|---|---|---|---|---|---|
| val (15) | 100 / 100 | 1.108 / 0.994 | 7.5 / 33 | 66.7 / 93.3 | 1.019 | pass@1 66.7 |
| test_id (25) | 100 / 100 | 1.092 / 0.999 | 15 / 48 | 70.0 / 96.0 | 1.026 | pass@1 56.0 |
| ood6 dev (167) | 100 / 100 | 1.106 / 1.008 | 1.4 / 10 | 46.7 / 79.6 | 1.019 | 34.1 / 74.9 |
| ood7 dev (205) | 100 / 100 | 1.091 / 1.004 | 0.3 / 2.4 | 34.5 / 68.8 | 1.010 | 3.7 / 16.6 |
| ood8 dev (120) | 100 / 100 | 1.092 / 1.008 | 0.3 / 2.5 | 24.8 / 55.8 | 0.997 | 0.2 / 1.7 |
| ood9, 9 inputs (200) | **100 / 100** | 1.092 / 1.010 | 0 / 0 | 0.2 / 0.5 | - | 0 / 0 |
| ood10, 10 inputs (145) | **100 / 100** | 1.069 / 1.005 | 0 / 0 | 0 / 0 | - | 0 / 0 |
| oodstack5 dev (75) | 77.2 / 100 | 1.131 / 1.026 | 0.7 / 5.3 | 17.3 / 46.7 | 1.015 | 0.3 / 2.7 |
| oodstack6 (174) | 82.3 / 100 | 1.118 / 1.018 | 0.1 / 0.6 | 13.9 / 34.5 | 1.018 | 0 / 0 |
| ooddev10, 10/side (87) | 56.8 / **97.7** | 1.128 / 1.041 | 0 / 0 | 0.3 / 1.1 | - | 0 / 0 |
| ooddev11, 11/side (19) | 35.5 / **89.5** | 1.141 / 1.068 | 0 / 0 | 0 / 0 | - | 0 / 0 |
| ooddev12, 12/side (15) | 20.8 / **73.3** | 1.122 / 1.062 | 0 / 0 | 0 / 0 | - | 0 / 0 |
| probe 8 inputs 14/side (30, no Euler label) | 27.5 / 70.0 (k=4) | - | 0 / 0 | - | - | - |
| adder stages (2) | 100 / 100 | 1.181 / 1.000 | 18.8 / 100 | 62.5 / 100 | 1.005 | 93.8 / 100 |

- **Step-wise generalizes on every axis tried.** Every step05 placement finishes; every failure is
  `route:no-routing`: the router finds no legal routing for that placement. (The Euler reference fails to
  route about half of the 10-12-per-side candidate cells too; those cells are not in the sets.) The
  random-legal baseline is ~0 on every OOD set (it wanders into breaks until the column cap), so the
  result is the learned policy, not the environment.
- Placement quality: ~9-14% wider than Euler per sample, at or near Euler with best-of-8 (1.00-1.07),
  up to 12 per side. Euler search is exponential in devices per side (2 min per 12-per-side cell); the
  policy is linear (one short decision per column).
- **One-shot with a pretrained LM helps on inputs but hits the length wall.** ood7 16.6 -> 68.8 and
  ood8 1.7 -> 55.8 pass@k vs the tiny one-shot model, at Euler width (it picks contacts and routes
  itself). It still drops to 0 at 9-10 inputs and 10+ per side, almost all `device-missing`: the plan
  closes early, the same length prior as before. Digit tokens and pretraining alone don't fix it.
- **Not yet separated: pretraining vs format.** The scratch-init control (same step data, 8x512
  transformer) crashed at model construction (`layer_types=None`; fixed in train.py, not rerun). Without
  it, the step result shows the format + environment works with a pretrained 0.5B. It does not show the
  pretraining is needed.
- Probes i10d16 / i12d20 weren't built in time (sampling large irredundant networks is slow); only
  i8d14 ran.

## Caveats

- In step mode the router is the Euler baseline's router, so the learned part is placement only.
  One-shot learns everything, which is a different task.
- Pass rates for step mode are bounded by the router, not the model; W/W_euler is the policy's measure.
- Pod note: all runs finished at 11:09 UTC; the pod then sat idle ~7 h because the local watcher died
  with a PC crash (total 9.2 h, ~$8.16).

## Next

1. Rerun the scratch control (format vs pretraining), ~40 min.
2. Width: GRPO on the step policy with the width reward (each step is a short, checkable action; the
   reward is final width), or learn contact choice too.
3. Routing as the next learned stage in the same step style (route one net per step from an
   environment state), since the router is now the failure point at 10+ per side and stack 5-6.
4. Bigger probes (14-20 per side, 10-12 inputs) once built on CPU ahead of time.

## Control, replicate and RL (2026-11-11, second pod, A40)

**Trained on** (every model below): <= 5 inputs, <= 9 devices per side, stack <= 4. Supervised on Euler
step decisions; the RL model adds group-relative policy-gradient RL on the same in-distribution cells
(corpus TRAIN topologies; checkpoint chosen on corpus VAL topologies). **Tested on** sets never seen in SL
or RL: 6-10 inputs, 10-12 devices per side, stack 5-6, and an 8-input / 14-per-side probe.

Per-sample / pass@k (k=8; probe k=4), width = passing samples' W / W_euler (mean, best-of-k):

| set | trained up to -> tested | scratch 102M, SL | Qwen 0.5B SL, seed 1 | **Qwen 0.5B SL + RL** |
|---|---|---|---|---|
| val / test_id | in distribution | 100 / 100, 1.23 / 1.06 | 100 / 100, 1.08 / 0.99 | 100 / 100, 1.065 / 1.004 |
| ood6-8 dev | 5 -> 6-8 inputs | 100 / 100, 1.21 / 1.03 | 100 / 100, 1.08-1.10 / 1.01 | 100 / 100, 1.06-1.07 / 1.00-1.01 |
| ood9 / ood10 | 5 -> 9 / 10 inputs | 100 / 100, 1.21 / 1.04 | 100 / 100, 1.09 / 1.01 | **100 / 100, 1.05-1.07 / 1.01** |
| oodstack5 dev | stack 4 -> 5 | 72 / 100, 1.22 / 1.07 | 75 / 100, 1.13 / 1.03 | 81 / 97, 1.08 / 1.01 |
| oodstack6 | stack 4 -> 6 | 84 / 100, 1.25 / 1.06 | 85 / 100, 1.11 / 1.02 | 87 / 100, 1.08 / 1.02 |
| ooddev10 dev | 9 -> 10 per side | 49 / 98, 1.24 / 1.10 | 55 / 97, 1.12 / 1.04 | 59 / 94, 1.11 / 1.05 |
| ooddev11 dev | 9 -> 11 per side | 28 / 79, 1.26 / 1.13 | 32 / 84, 1.16 / 1.10 | 42 / 90, 1.13 / 1.10 |
| ooddev12 | 9 -> 12 per side | 20 / 73, 1.26 / 1.19 | 24 / 87, 1.15 / 1.12 | 33 / 73, 1.07 / 1.07 |
| probe i8d14 (20) | 5 & 9 -> 8 inputs & 14 per side | 24 / 60 | 43 / 80 | 33 / 75 |
| adder stages | composed cells | 94 / 100 | 94 / 100 | 88 / 100, best 0.99 |

- **Pretraining is not what generalizes; the format is.** The scratch control (no pretraining) reaches the
  same pass rates on every OOD axis. Pretraining buys placement quality: width 1.21-1.26x -> 1.08-1.16x per sample.
- **Seed replicate** reproduces the first run (step05) within noise.
- **RL** (80 steps x 32 cells x 8 placements, width reward, in-distribution cells only) moves width toward
  Euler on every set, including the never-seen ones: per sample 1.08-1.10 -> 1.05-1.07 at 6-10 inputs,
  1.13 -> 1.08 at stack 5-6. It also raises the per-sample pass rate at 10-12 per side (55/32/24 ->
  59/42/33), because routable placements earn reward. Best-of-8 stays at or just above Euler
  (1.00-1.01 at <= 10 inputs). Not under Euler on average yet. In-distribution val moved slowly (reward
  0.731 -> 0.744): the reward varies little within a group, so more steps / higher lr is the next knob.
- RL implementation note: the first attempt used full-vocabulary log-probs while sampling over legal
  tokens; negative advantages pushed mass onto illegal tokens (log-prob drift of -2 nats in 40 steps,
  no gain). Fixed by renormalizing over the legal-token set at each position (`rl.Policy._logps`).
- Cost: A40 pod 4.9 h, about $2.90. Models saved locally: `out/llm/rl2_best`, `out/llm/step05s1_model`.

## RL for routability: channel-density penalty (2026-11-12, A40, rl3)

**Trained on**: <= 5 inputs, <= 9 per side, stack <= 4. SL as step05s1 (seed 1, retrained), then RL with
the rl2 settings (80 steps x 32 cells x 8, lr 2e-6, beta 0.02, in-distribution TRAIN topologies only) and
reward = width reward - 0.15 * max(0, D - 2), D = channel density (`cellgym/llm/congest.py`: max number of
channel nets, i.e. nets touching both rows or a gate, whose column span covers one column). **Tested on**
the same never-seen sets as rl2.

Why density: on step05s1's OOD samples, D <= 3 routes 100%, D = 4 routes 34-73%, D = 5 10-40%, D = 6 0-25%.

| set | trained up to -> tested | rl2 (width only) per-sample / pass@8, mean D | **rl3 (width + density)** per-sample / pass@8, mean D | rl3 W/W_e mean / best |
|---|---|---|---|---|
| ood6-10 | 5 -> 6-10 inputs | 100 / 100, 1.0-2.6 | 100 / 100, 1.0-2.6 | 1.05-1.07 / 1.00-1.02 |
| oodstack5 / 6 | stack 4 -> 5 / 6 | 81 / 97, 87 / 100; D 3.5 | 81 / 99, 87 / 100; D 3.8 / 3.5 | 1.09 / 1.02-1.03 |
| ooddev10 | 9 -> 10 per side | 59 / 94, D 4.20 | 63 / 97, D 4.21 | 1.10 / 1.04 |
| ooddev11 | 9 -> 11 per side | 42 / 90, D 4.45 | 41 / 84, D 4.32 | 1.10 / 1.05 |
| ooddev12 | 9 -> 12 per side | 33 / 73, D 4.78 | 28 / 80, D 4.79 | 1.09 / 1.05 |
| probe i8d14 (k=4) | 5 & 9 -> 8 inputs & 14 per side | 33 / 75 | 34 / 70 | - |

- **Negative result: the density penalty did not lower density, in distribution or out.** In-distribution
  val D stayed at 3.43 through RL; OOD D is unchanged (4.2-4.8). Pass rates are within noise of rl2.
- Reason: in the training range D is almost fixed by the cell (always <= 3, little spread within a group
  of 8 placements of one cell), so the penalty gives the policy almost no contrast to learn from. A
  reward that only bites outside the training range can't be learned inside it.
- The OOD cells are dense by nature: the Euler reference plans for the same cells have D = 4-6 too
  (ooddev10: 113 at 3, 319 at 4, 99 at 5), and they route because Euler searches many placements and keeps a
  routable one. So the policy's placements are not more congested than Euler's; routing at D >= 4 depends
  on finer structure (which nets share columns, stub and pad positions) than the max-density number.
- Cost: A40 3.2 h ~= $1.90 (+ ~$0.05 for an H200 pod that billed $3.79/h, not the listed $0.50; killed in 1 min).

## Free channel tracks and an area objective (2026-11-18/19, A40, run7: step05s1 retrained + rl4)

**Trained on** (both models): <= 5 inputs, <= 9 devices per side, stack <= 4, 1 stage, 1 output. SL as step05s1
(seed 1, retrained). rl4 = SL + 80 steps of RL (32 cells x 8, lr 4e-6, beta 0.02) on in-distribution TRAIN
topologies only, with the area reward below. **Tested on** sets never seen in SL or RL: 6-10 inputs, 10-12 per
side, stack 5-6, and six probe sets built for this run (8/10/12/16 inputs at 14/16/20/24 per side; 2-stage and
3-stage cells, the first test of composition).

### What changed in the formulation

Every remaining OOD miss was `route:no-routing` in a fixed 3-track channel (the Euler reference fails on about
half of the 10-12-per-side candidates too), so those pass rates measured the template, not the policy.

- **Channel tracks are a per-plan parameter T** (1-8, default 3; optional `tracks N` plan line; SPEC.md). Height
  moves 0.34 um per track, as it already does with stack depth. At T = 3 everything is byte-identical (all 323
  Euler plans). Ground truth (KLayout DRC + Magic DRC + Netgen LVS): 199 / 199 routed layouts pass at T = 1-6
  (40 cells), no disagreement with the fast checker; split contacts keep the "PMOS index - NMOS index >= 2" rule
  (7 hand-built variants pass). T = 7-8 are allowed but not audited. One renderer fix, independent of T: a met1
  route with all endpoints in one column drew a pad under the met1 minimum area.
- **Objective = area.** `route_min_area` routes a placement at the track count with the smallest
  width x height (first T that routes, then up to 3 more while width still shrinks; matches an exhaustive scan
  on 283 cells). First-T-that-routes is not the area optimum for ~45% of cells.
- **The Euler reference gets the same freedom** (`cellgym.llm.arearef`): its placement re-routed with
  `route_min_area`. Area ratios below are against that. RL reward = max(0.05, 1 + (A_ref - A) / A_ref).

### Results (k = 8, T = 0.7; per-sample / pass@8)

| set | trained up to -> tested | SL, fixed 3 tracks | rl4, fixed 3 tracks | SL, free tracks | rl4, free tracks | SL area / Euler area (mean, best-of-8) | **rl4 area / Euler area** (mean, best-of-8) | mean tracks SL / rl4 |
|---|---|---|---|---|---|---|---|---|
| val / test_id | in distribution | 100 / 100 | 100 / 100 | 100 / 100 | 100 / 100 | 1.102, 1.007 / 1.086, 1.011 | 1.056, 1.013 / 1.033, 1.009 | 2.5 / 2.7 |
| ood6-8 dev | 5 -> 6-8 inputs | 100 / 100 | 100 / 100 | 100 / 100 | 100 / 100 | 1.08-1.09, 1.00-1.01 | 1.05, 1.02-1.03 | 2.4-2.8 / 2.3-2.8 |
| ood9 / ood10 | 5 -> 9 / 10 inputs | 100 / 100 | 100 / 100 | 100 / 100 | 100 / 100 | 1.088, 1.014 / 1.069, 1.010 | 1.059, 1.029 / 1.038, 1.019 | 2.4, 1.8 / 2.4, 1.7 |
| oodstack5 dev | stack 4 -> 5 | 77 / 100 | 80 / 97 | 100 / 100 | 100 / 100 | 1.143, 1.030 | 1.086, 1.027 | 3.4 / 3.4 |
| oodstack6 | stack 4 -> 6 | 83 / 99 | 88 / 98 | 100 / 100 | 100 / 100 | 1.125, 1.026 | 1.084, 1.028 | 3.3 / 3.2 |
| ooddev10 dev | 9 -> 10 per side | 56 / 98 | 63 / 84 | 100 / 100 | 100 / 100 | 1.178, 1.038 | 1.128, 1.069 | 3.7 / 3.7 |
| ooddev11 dev | 9 -> 11 per side | 32 / 84 | 38 / 63 | 100 / 100 | 99.3 / 100 | 1.188, 1.058 | 1.176, 1.084 | 4.0 / 4.0 |
| ooddev12 | 9 -> 12 per side | 21 / 87 | 43 / 80 | 100 / 100 | 100 / 100 | 1.207, 1.053 | 1.129, 1.047 | 4.3 / 4.0 |

Probe sets (k = 4, no Euler reference, so pass and tracks only):

| probe (cells) | trained up to -> tested | SL, fixed 3 tracks | rl4, fixed 3 tracks | SL, free tracks | rl4, free tracks | mean tracks SL / rl4 |
|---|---|---|---|---|---|---|
| i8d14 (20) | 5 & 9 -> 8 inputs & 14 per side | 29 / 70 | 35 / 55 | 100 / 100 | 100 / 100 | 4.0 / 4.0 |
| i10d16 (20) | -> 10 inputs & 16 per side | 18 / 50 | 44 / 60 | 100 / 100 | 100 / 100 | 4.4 / 4.1 |
| i12d20 (20) | -> 12 inputs & 20 per side, stack 5 | 9 / 30 | 6 / 15 | 100 / 100 | 100 / 100 | 5.0 / 4.8 |
| i16d24 (10) | -> 16 inputs & 24 per side, stack 5 | 5 / 20 | 0 / 0 | 100 / 100 | 92.5 / 100 | 4.9 / 4.8 |
| stage2 (30) | 1 -> 2 stages | 83 / 93 | 83 / 90 | 100 / 100 | 100 / 100 | 2.9 / 3.0 |
| stage3 (30) | 1 -> 3 stages, 1-2 outputs | 36 / 67 | 43 / 67 | 99.2 / 100 | 100 / 100 | 3.9 / 3.9 |

- **The routing wall was the template.** With free tracks the SL-only policy passes 100% per sample on every
  set (one stage3 sample aside), out to 16 inputs / 24 per side and to 3-stage, 2-output cells, none of which
  it trained on. Composition (gates driven by internal nets, several outputs) works zero-shot. At a fixed
  3 tracks the same placements pass 5-29% at 14-24 per side; the Euler placer itself routed 28/30 stage2 and
  19/30 stage3 cells at 3 tracks.
- **The cost of size is area, not failure.** Against Euler with the same freedom, SL samples are 7-10% larger
  in the training range and at 6-10 inputs, 13-14% at stack 5-6, 18-21% at 10-12 per side. Best-of-8 stays
  within 1-6%. The policy's placements need 3.7-4.3 tracks at 10-12 per side, where the Euler references
  use 3-5.
- **Area RL on in-distribution cells transfers to every unseen set, on the mean.** In-distribution val area
  ratio 1.145 -> 1.081 over 80 steps (monotone, not flat at the end); per-sample area on the unseen sets
  1.07-1.09 -> 1.04-1.06 (6-10 inputs), 1.13-1.14 -> 1.08-1.09 (stack 5-6), 1.18 / 1.19 / 1.21 ->
  1.13 / 1.18 / 1.13 (10 / 11 / 12 per side). The reward is dense (no zeros once every placement routes), which
  is likely why it moves faster than rl2's width reward (val reward 0.855 -> 0.919 here vs 0.731 -> 0.744).
- **The gain is width, not tracks.** Mean tracks did not move (val 3.28 -> 3.33 in training; unchanged on OOD
  sets). The policy did not learn to place for fewer tracks.
- **RL collapsed sampling diversity, and best-of-8 got worse.** Distinct placements per cell (of 8) fell from
  5.4-7.7 to 2.2-4.1. Best-of-8 area is flat or worse on most sets (ood8 1.011 -> 1.027, ooddev10 1.038 ->
  1.069, ooddev11 1.058 -> 1.084), and at fixed 3 tracks pass@8 at 10 / 11 per side dropped 98 -> 84 and
  84 -> 63 even though per-sample pass rose. A system that takes the best of k is not better after this RL;
  a system that takes one sample is.
- **New failure after RL: placements that never finish.** rl4 has 5 `cap` episodes (1 each on ood7 and
  ooddev11, 3 of 40 on i16d24); SL has none.

### Not done / caveats

- A second RL run (rl5: 150 more steps from rl4) was lost at step ~50 when the pod's host dropped; rl4's
  weights went with it (no volume). Its log to that point showed the per-batch area ratio still falling
  (about 1.06-1.09) with 8-13 of 32 groups already flat, i.e. more collapse.
- Probe sets have no Euler area reference, so probe quality is tracks only. i12d20 and i16d24 are at stack 5
  (20+ per side cannot exist at stack 4), so they mix size with stack.
- The corpus reference is the narrowest 3-track Euler plan re-routed, not the minimum-area Euler placement,
  which is slightly generous to the model.
- `cellgym/synth/tokens.py` (old tiny-model tokenizer) and `cellgym/llm/route_env.py` are not track-aware.
- Cost: A40 about 4.6 h at $0.59/h, about $2.7 of the $7 cap (billing showed $2.10 when checked; it may lag).
  An RTX 5090 listed at $0.69/h billed $1.39/h and was deleted within seconds.

### Next

1. Keep diversity through RL: an entropy term over the legal-move distribution (or a stronger KL anchor /
   lower lr), and select the checkpoint on best-of-k, not the mean. Save checkpoints off the pod.
2. Make tracks learnable: the policy never sees the channel, so it cannot trade a column for a track. Show the
   open channel nets in the step state, now that the area reward gives the contrast.
3. Euler area references for the probe sets (cheap for stage2/3; needs a time-limited search at 16-24 per side).

## Channel-aware state and entropy-regularized area RL (2026-11-20, A40, run10: step05v2 + rl6 + rl7)

**Trained on** (all models): <= 5 inputs, <= 9 devices per side, stack <= 4, 1 stage, 1 output. step05v2 = SL
as step05s1 (seed 1) with the v2 step state. rl6 = step05v2 + 60 RL steps (32 cells x 8, lr 4e-6, beta 0.02,
area reward, in-distribution TRAIN topologies only) with an entropy bonus; rl7 = 60 more steps from rl6.
**Tested on** the same never-seen sets as run7, plus Euler area references for the 2- and 3-stage probes.

### What changed

- **v2 step state** (`CELLGYM_STATE=v2`, default; v1 = the old state): one extra line, `open: A n3 OUT`, the
  non-rail nets that already appear in a placed column and still appear in an unplaced device, i.e. the nets
  crossing the frontier. Its length is the channel load there, not the cell size (+12% characters).
- **Entropy bonus over the legal-move distribution** with an adaptive coefficient (`--ent-target 0.7`:
  hold 70% of the first batch's per-step entropy; `--ent-coef 0.02`, `--ent-lr 0.3`, clipped at 1.0). Groups
  with equal rewards now stay in the update so the bonus acts on collapsed cells.
- **Checkpoint selection** on (mean area + best-of-k area) / 2 (`--select both`).
- **Probe references** (`arearef --search`): Euler area references for stage2 (30/30) and stage3 (26/30).
  The Euler search did not finish on any 14-24-per-side probe cell (run at a 20 s limit, 2 GB RAM free), so
  those sets still have no reference; a heuristic one (best of 2-17 routed random placements) is kept in
  `out/arearef/<set>.heur.json`, off by default.

### Results (free tracks, k = 8, probes k = 4; area / Euler area as mean, best-of-k)

| set | trained up to -> tested | SL v1 (run7) | SL v2 | rl4 (run7: 80 steps, no entropy, v1) | **rl6 (60 steps, entropy, v2)** |
|---|---|---|---|---|---|
| val / test_id | in distribution | 1.102, 1.007 / 1.086, 1.011 | 1.085, 1.002 / 1.069, 1.002 | 1.056, 1.013 / 1.033, 1.009 | 1.053, 0.996 / 1.034, 0.998 |
| ood6-8 dev | 5 -> 6-8 inputs | 1.08-1.09, 1.00-1.01 | 1.08-1.09, 1.00-1.01 | 1.05, 1.02-1.03 | 1.05-1.06, 1.00 |
| ood9 / ood10 | 5 -> 9 / 10 inputs | 1.088, 1.014 / 1.069, 1.010 | 1.083, 1.007 / 1.064, 1.004 | 1.059, 1.029 / 1.038, 1.019 | 1.057, 1.002 / 1.046, 1.004 |
| oodstack5 dev | stack 4 -> 5 | 1.143, 1.030 | 1.130, 1.029 | 1.086, 1.027 | 1.084, 1.017 |
| oodstack6 | stack 4 -> 6 | 1.125, 1.026 | 1.124, 1.034 | 1.084, 1.028 | 1.096, 1.016 |
| ooddev10 dev | 9 -> 10 per side | 1.178, 1.038 | 1.166, 1.031 | 1.128, 1.069 | 1.104, 1.010 |
| ooddev11 dev | 9 -> 11 per side | 1.188, 1.058 | 1.173, 1.040 | 1.176, 1.084 | 1.142, 1.043 |
| ooddev12 | 9 -> 12 per side | 1.207, 1.053 | 1.203, 1.054 | 1.129, 1.047 | 1.152, 1.041 |
| stage2 (30) | 1 -> 2 stages | 1.226, 1.106 | 1.214, 1.106 | 1.163, 1.100 | 1.173, 1.077 |
| stage3 (26 of 30 with a reference) | 1 -> 3 stages, 1-2 outputs | 1.314, 1.190 | 1.341, 1.201 | 1.259, 1.160 | 1.291, 1.144 |

Per-sample pass with free tracks is 100% for SL v2 and rl6 on every set, except stage3 (98.3% / 99.2%).
rl6 has no `cap` episodes (rl4 had 5). Fixed 3 tracks, per-sample / pass@8, SL v2 -> rl6: stack 5
76 / 99 -> 80 / 99, stack 6 84 / 100 -> 85 / 99, 10 per side 60 / 97 -> 61 / 95, 11 per side 30 / 84 ->
41 / 74, 12 per side 21 / 93 -> 28 / 67 (the last two sets are 19 and 15 cells).

- **The v2 state alone changes nothing in SL**: pass, area, tracks and diversity match SL v1 within about a
  point. Expected, since the SL labels are the same Euler placements.
- **With the entropy bonus, RL improves the mean and best-of-8 together, on every unseen set.** Best-of-8
  area is at Euler up to 10 inputs (1.00) and within 1-4% at stack 5-6 and 10-12 per side; rl4 had made
  best-of-8 worse on most of those sets. The mean is about as good as rl4's with 20 fewer steps.
  Distinct placements per 8: SL 5.2-7.7, rl4 2.2-4.1, rl6 4.0-6.7.
- **Composition is the weakest axis on quality.** With a true Euler reference, SL samples are 21-23% larger
  on 2-stage cells and 31-34% on 3-stage cells (best-of-4 11% and 19-20%); rl6 brings best-of-4 to 8% and
  14%. Every size axis is at most 20% (mean) and 5% (best-of-8).
- **Tracks still do not move** (mean tracks unchanged on every set, in training 3.30 -> 3.35), even with
  the channel visible. RL still improves width only.
- **The entropy controller oscillated, and the second half bought nothing.** Entropy fell to 43-47% of its
  start from step ~30 (target 70%), the coefficient climbed from 0.014 to its 1.0 limit, entropy then
  recovered to 63-69% and the coefficient dropped back to ~0. During the overshoot in-distribution val area
  went 1.087 -> 1.178 (step 80) -> 1.092 (step 120), never beating step 60, so rl7/best is rl7's starting
  point (= rl6/last) and its samples are a second draw from the step-60 policy, not a new model.
- **Confound:** rl4 used the v1 state, so rl4 -> rl6 mixes the entropy bonus with the state change. The state
  did nothing in SL and tracks did not move, so the bonus is the likelier cause; this run does not prove it.

### Cost and an operations failure

- run10 pod: 13.6 h, **$7.51**, of which the job was 4.9 h (~$2.9). The run finished at 10:50 UTC and the
  results were pulled automatically, but the pod was not terminated until 19:31 UTC: the turn that handled the
  completion notification was cut off before its terminate call, and nothing else could stop the pod. About
  8.6 h (~$5) was idle billing.
- Session total **$10.20** against a $7 cap (run7 pod $2.68, run10 pod $7.51).
- No weights were kept: a time-capped download of rl6/best got 91% of the file before the pod was terminated,
  and the partial file was deleted. step05v2, rl6 and rl7 exist only as samples and logs.

### Next

1. Unattended runs need a terminate that does not depend on a chat turn (a local `runpodctl` in the watcher
   script, or a pod-side self-terminate). Until then every unattended run carries uncapped idle risk.
2. Entropy control: a fixed small coefficient or a lower cap (0.05-0.1) and a slower rate; the adaptive
   rule at lr 0.3 with a 1.0 cap overshoots. 60 steps is where the gain was; more steps need a stable bonus.
3. Tracks: the reward already pays for fewer tracks and the state shows the channel, yet the policy does not
   trade a column for a track. Check whether such trades exist at all (does any placement of a cell reach a
   smaller area with one more column and one less track?) before spending more RL on it.
4. Composition: stage outputs are named `x1`, `OUT1`, tokens the policy never saw; test whether naming them
   like internal nets closes part of the 2-3 stage gap, at zero training cost.

### Second draw from the step-60 policy (rl7/best samples, scored 2026-11-20)

rl7 never beat its starting point, so its selected checkpoint is the step-60 policy and its samples are a second
draw of 8 per cell (believed to be the same weights as rl6/best; not verified, the weights are gone). Area /
Euler area, mean and best-of-8, rl6 samples -> second draw: in distribution 1.053, 0.996 / 1.034, 0.998 ->
1.045, 0.991 / 1.031, 0.992; ood6-10 1.05-1.06, 1.00 -> 1.05-1.06, 1.00; stack 5 / 6 1.084, 1.017 /
1.096, 1.016 -> 1.081, 1.014 / 1.093, 1.015; 10 / 11 / 12 per side 1.104, 1.010 / 1.142, 1.043 /
1.152, 1.041 -> 1.103, 1.010 / 1.124, 1.018 / 1.153, 1.031. Per-sample pass 100% on every set in both. Means
agree within 0.01 except 11 per side (0.02, 19 cells). This bounds sampling noise only: it is one training
run and one seed.

### Operations: unattended pod runs (2026-11-21)

- `cellgym/llm/pod_watch.sh POD IP PORT DONE_MARKER LOCAL_DIR [MAX_HOURS]` runs on the PC, copies result
  bundles every poll and terminates the pod with `runpodctl pod delete` when the done marker appears, when the
  host stops answering for ~10 minutes, or at the deadline. It refuses to start if runpodctl cannot read the
  pod. Launch every unattended run under it; a terminate that waits for a chat turn is what cost 8.6 idle
  hours on run10.
- runpodctl 3.1.1 is installed locally. The watcher uses its own key from the environment variable
  `RUNPOD_API_KEY_LAYOUTGEN` (pods read/write, billing read), mapped to `RUNPOD_API_KEY` for its own calls only;
  the machine's general `RUNPOD_API_KEY` is for something else and is left alone. Pod read and billing read
  were verified; the delete call has not been exercised on a real pod yet, so watch the first run that uses it.
- The watcher still needs the PC awake. Download from a pod to the PC ran at ~4 MB/s (a 1.26 GB model takes
  ~5 minutes): pull weights worth keeping as soon as they exist.

## Is area a width problem or a track problem? (2026-11-21, CPU only, `cellgym/llm/tradeoff.py`)

Question: area RL has never moved the mean track count (rl4, rl6), even with the channel visible in the state.
Is there anything to learn there? **Policies were trained on** <= 5 inputs, <= 9 per side, stack <= 4; the
analysis covers val / test_id (in distribution) and the 6-10 input, stack 5-6 and 10-12-per-side sets
(never trained on).

Method: per cell, pool the distinct placements among 4 x 8 saved samples (step05v2, rl6, step05s1, rl4) plus
the stored Euler placement (712 cells, 14,211 placements, about 20 per cell; the five 6-10-input sets cut to 60
cells each), and route every placement at every T = 1..8. Full report: `out/tradeoff/report.md`
(`python -m cellgym.llm.tradeoff --report`).

- **Area is a width problem, and width is a column-count problem.** Within a cell, area follows the column
  count (r = 0.93) and width (r = 0.89), not tracks (r = 0.04). Within-cell variance of log area is 116%
  width, 22% height, -38% covariance: narrower placements tend to need more tracks (r = -0.38).
- **Column-for-track trades are rare and small.** A placement with more than the fewest columns is the
  smallest in 20 of 712 cells (2.8%; 14 of them by fewer tracks), worth 0.08% of area averaged over all cells
  (2.8% where it exists, max 9.5%). One track is 5.7% of the height and one column 4.7% of the width, so a
  break buys a track at about break-even. On 21 small in-distribution cells with ~300 random legal placements
  each the answer is the same (1 cell, 0.10% mean).
- **The policy's gap to the best known placement is columns.** SL 12.3% = width 12.0% x height 0.3%; rl6
  9.0% = width 8.6% x height 0.4%. On the stack and 10-12-per-side sets the height part is 1.3% and comes with
  1.3 extra columns (breaks), so removing breaks recovers it; it is not a trade.
- **Ordering at a fixed column count is a real lever**, about 4% area range among a cell's fewest-column
  placements, mostly through width.
- **The best known placement is about 1.5% under the Euler reference** (below it in 45% of cells), so Euler
  is a slightly soft target.
- **Column count is a free, instant proxy for area.** Picking, among a cell's 8 samples, those with the
  fewest columns (no routing; ties averaged) against the routed best-of-8, area / Euler area:

| set | trained up to -> tested | SL mean of 8 | SL fewest-column pick | SL routed best-of-8 | rl6 mean of 8 | rl6 fewest-column pick | rl6 routed best-of-8 |
|---|---|---|---|---|---|---|---|
| val / test_id | in distribution | 1.085 / 1.069 | 1.015 / 1.015 | 1.002 / 1.002 | 1.053 / 1.034 | 1.005 / 1.005 | 0.996 / 0.998 |
| ood6-10 (60 cells each) | 5 -> 6-10 inputs | 1.07-1.09 | 1.010-1.016 | 1.00-1.01 | 1.05-1.06 | 1.006-1.013 | 0.99-1.01 |
| oodstack5 / 6 | stack 4 -> 5 / 6 | 1.130 / 1.124 | 1.045 / 1.051 | 1.029 / 1.034 | 1.084 / 1.096 | 1.032 / 1.029 | 1.017 / 1.016 |
| ooddev10 / 11 / 12 | 9 -> 10 / 11 / 12 per side | 1.166 / 1.173 / 1.203 | 1.044 / 1.051 / 1.069 | 1.031 / 1.040 / 1.054 | 1.104 / 1.142 / 1.152 | 1.024 / 1.056 / 1.049 | 1.010 / 1.043 / 1.041 |

  The fewest-column samples include the routed best in 89-100% of cells and sit 1.0-1.7% above it on average.

What this changes:

1. The "make tracks learnable" line is closed: there is no meaningful track lever in this template. The
   `open:` state line is not needed for it (it did nothing in SL either).
2. Selection among samples does not need the router. Sample many placements, keep the fewest-column ones,
   route only those: a larger k costs LM time only.
3. Breaks are known step by step, so RL can use a dense per-step reward (the plan's potential-based shaping)
   and search (beam over columns with the policy as prior) can run without routing.

Caveats: the pool is a sample from policies that imitate Euler placements, so "no trade found" is evidence,
not proof; 27.7% of placements have a T curve truncated at a capped search (this can hide a win by more
tracks, never by fewer); the multi-stage probes are not in this analysis.

## Router-free selection against k (2026-11-24, CPU only, `cellgym/llm/selectk.py`)

HANDOFF step 1, first half. **Policies were trained on** <= 5 inputs, <= 9 per side, stack <= 4 (SL = step05v2,
RL = rl6); the cells are val / test_id (in distribution) and the never-trained 6-10 input, stack 5-6 and
10-12-per-side sets (710 cells with an Euler area reference and all 8 samples in the trade-off cache).
Nothing is routed here: the routed curves come from `out/tradeoff/placements.jsonl`. Per k, averaged over
random k-subsets of a cell's 8 samples: `fewcol` = the fewest-column samples with ties averaged (no routing),
`fewroute` = the best of the fewest-column samples (route only those), `best` = routed best-of-k. Area / Euler
area; full table for k = 1..8: `out/tradeoff/selectk.md` (`python -m cellgym.llm.selectk`).

| group | trained up to -> tested | policy | k=1 | k=2 fewroute / best | k=4 fewroute / best | k=8 fewcol | k=8 fewroute / best | placements routed at k=8 (of distinct) |
|---|---|---|---|---|---|---|---|---|
| val / test_id (40) | in distribution | SL | 1.076 | 1.038 / 1.038 | 1.015 / 1.015 | 1.015 | 1.002 / 1.002 | 2.4 of 5.4 |
| | | rl6 | 1.041 | 1.016 / 1.016 | 1.004 / 1.004 | 1.005 | 0.997 / 0.997 | 2.4 of 4.2 |
| ood6-10 (300) | 5 -> 6-10 inputs | SL | 1.079 | 1.040 / 1.040 | 1.017 / 1.017 | 1.012 | 1.004 / 1.003 | 2.4 of 6.5 |
| | | rl6 | 1.053 | 1.028 / 1.027 | 1.012 / 1.012 | 1.011 | 1.002 / 1.002 | 2.4 of 5.3 |
| stack 5 / 6 (249) | stack 4 -> 5 / 6 | SL | 1.127 | 1.081 / 1.080 | 1.052 / 1.051 | 1.049 | 1.033 / 1.032 | 2.5 of 7.1 |
| | | rl6 | 1.092 | 1.058 / 1.058 | 1.034 / 1.034 | 1.030 | 1.017 / 1.016 | 2.3 of 5.8 |
| 10-12 per side (121) | 9 -> 10-12 per side | SL | 1.172 | 1.111 / 1.110 | 1.068 / 1.067 | 1.049 | 1.037 / 1.035 | 1.8 of 7.4 |
| | | rl6 | 1.117 | 1.069 / 1.068 | 1.039 / 1.038 | 1.032 | 1.021 / 1.019 | 2.1 of 6.2 |

- **Routing only the fewest-column samples loses 0.000-0.002 of area against routing all of them**, at every k
  and on every set, while routing about a third of the distinct placements (1.8-2.5 of 4-7 at k = 8).
- **Not routing at all** (average of the fewest-column ties) costs 0.8-1.7% against the routed best at k = 8.
- **Best-of-k has not levelled off at k = 8.** The step from k = 4 to k = 8 is still 1.3-3.2% for SL and
  0.7-1.9% for rl6 (largest at stack 5-6 and 10-12 per side). The number routed grows much slower than k
  (1.0 -> 2.4 from k = 1 to 8), so a larger k costs LM time and little routing.
- SL at k = 8 (1.002-1.037) is ahead of rl6 at k = 1 (1.041-1.117) on every group and close to rl6 at k = 4:
  RL and sampling more are partly substitutes; rl6 at k = 8 is still the best point everywhere.

Not shown here: k > 8 (no saved samples; needs the weights, which run11 below keeps) and the 2-3 stage probes.

## Local run11: fixed entropy coefficient and per-step break shaping (2026-11-24, RTX 3090, `run11_2026_11_24.sh`)

**Trained on** (all models): <= 5 inputs, <= 9 devices per side, stack <= 4, 1 stage, 1 output, v2 state.
step05v2 = the run10 SL recipe retrained locally (seed 1, 1053 optimizer steps, 76 min). rl8 = step05v2 + 60 RL
steps as rl6 (32 cells x 8, lr 4e-6, beta 0.02, area reward, `--select both`) but with a **fixed** entropy
coefficient 0.05 instead of the adaptive controller. rl9 = rl8's recipe plus `--break-shape 1` (per-step
advantage bonus for the steps taken before each diffusion break). Each RL run took about 1.6 h.
**Tested on** the same never-seen sets as run10. Weights are kept under `out/llm/{step05v2,rl8,rl9}` on the 3090 PC.

Area / Euler area as mean, best-of-k (free tracks, k = 8, stage probes k = 4):

| set | trained up to -> tested | SL v2 local | rl8 (fixed 0.05) | rl9 (+ break shaping) | rl6 (pod, adaptive) |
|---|---|---|---|---|---|
| val / test_id | in distribution | 1.098, 1.002 / 1.079, 0.994 | 1.044, 1.013 / 1.036, 1.000 | 1.057, 1.011 / 1.023, 0.998 | 1.053, 0.996 / 1.034, 0.998 |
| ood6 / ood7 / ood8 dev | 5 -> 6 / 7 / 8 inputs | 1.085, 0.999 / 1.077, 1.002 / 1.073, 1.008 | 1.057, 1.013 / 1.053, 1.011 / 1.054, 1.019 | 1.053, 1.013 / 1.049, 1.014 / 1.055, 1.023 | 1.05-1.06, 1.00 |
| ood9 / ood10 | 5 -> 9 / 10 inputs | 1.078, 1.007 / 1.064, 1.009 | 1.053, 1.021 / 1.042, 1.012 | 1.052, 1.023 / 1.040, 1.016 | 1.057, 1.002 / 1.046, 1.004 |
| oodstack5 dev | stack 4 -> 5 | 1.128, 1.017 | 1.079, 1.025 | 1.076, 1.026 | 1.084, 1.017 |
| oodstack6 | stack 4 -> 6 | 1.116, 1.018 | 1.069, 1.018 | 1.075, 1.024 | 1.096, 1.016 |
| ooddev10 dev | 9 -> 10 per side | 1.163, 1.028 | 1.094, 1.033 | 1.107, 1.031 | 1.104, 1.010 |
| ooddev11 dev (19) | 9 -> 11 per side | 1.179, 1.045 | 1.136, 1.068 | 1.132, 1.066 | 1.142, 1.043 |
| ooddev12 (15) | 9 -> 12 per side | 1.208, 1.063 | 1.158, 1.047 | 1.136, 1.046 | 1.152, 1.041 |
| stage2 (30) | 1 -> 2 stages | 1.227, 1.101 | 1.127, 1.076 | 1.118, 1.073 | 1.173, 1.077 |
| stage3 (with a reference) | 1 -> 3 stages | 1.346, 1.173 | 1.239, 1.152 | 1.239, 1.150 | 1.291, 1.144 |

Per-sample pass is 100% everywhere except i12d20 (SL 98.8, rl9 98.8) and stage3 (SL 99.2, rl8 98.3, rl9 95.0:
six `route:no-routing` samples); pass@k is 100% on every set for all three.

- **The local SL model reproduces the pod's SL v2** (run10 table) within about a point, mean and best-of-8.
- **A fixed coefficient of 0.05 does not hold diversity.** rl8 improves the mean on every set (as much as rl6,
  more on the stage probes) but best-of-8 gets about 1% worse than SL on the in-distribution and 6-10 input
  sets, the rl4 pattern. Training entropy fell from 0.29 to 0.13 (43%) and distinct placements per 8 from 7.3 to
  4.9; on the 96 eval cells distinct went 3.76 -> 2.58.
- **rl6's advantage came from its controller's late push, not from a small bonus.** rl6's log follows rl8's to
  step 40 (entropy 0.13, eval distinct 2.35); its coefficient then averaged 0.21 over steps 40-50 and 0.74 over
  steps 50-60, and eval distinct went back to 3.33 with best-of-8 1.039 -> 1.026. So the useful coefficient is
  in the 0.2-1.0 range; "fixed small" (the run10 recommendation) was the wrong reading of that run.
- **Break shaping changes nothing measurable.** rl9 against rl8 differs by at most 0.01 on every set with 75+
  cells, in both directions; training curves (area, entropy, distinct) coincide. Its only visible effect is
  more failed samples on stage3. Not worth keeping on.
- Tracks again did not move (training mean 3.33 -> 3.37).

Next (run13): the same 60 steps with a fixed coefficient of 0.3 and 0.6, no break shaping.

## Larger k with fewest-column selection (2026-11-24, local, `run12_2026_11_24.sh`)

**Trained on**: as run11 (<= 5 inputs, <= 9 devices per side, stack <= 4, 1 stage). **Tested on** the never-seen
sets below. One fresh draw of 32 placements per cell from each model; only the fewest-column distinct placements
among the first k are routed (`score --select fewcol --k`), and the best routed area is reported as area / Euler
area. Sampling 32 per cell over all 13 sets took 35-70 min per model on the 3090, scoring 17-30 min for all three k.

| set | trained up to -> tested | SL v2: k=8 / 16 / 32 | rl8: k=8 / 16 / 32 | rl9: k=8 / 16 / 32 |
|---|---|---|---|---|
| val (15) | in distribution | 1.020 / 0.998 / 0.997 | 0.997 / 0.995 / 0.995 | 1.016 / 1.016 / 1.008 |
| test_id (25) | in distribution | 1.010 / 0.994 / 0.988 | 1.005 / 0.994 / 0.994 | 1.004 / 1.002 / 1.000 |
| ood6 dev | 5 -> 6 inputs | 1.002 / 0.992 / 0.987 | 1.011 / 1.005 / 1.002 | 1.019 / 1.012 / 1.008 |
| ood7 dev | 5 -> 7 inputs | 1.004 / 0.994 / 0.987 | 1.007 / 1.003 / 0.997 | 1.015 / 1.010 / 1.004 |
| ood8 dev | 5 -> 8 inputs | 1.005 / 1.000 / 0.992 | 1.015 / 1.010 / 1.005 | 1.018 / 1.012 / 1.004 |
| ood9 | 5 -> 9 inputs | 1.006 / 0.998 / 0.991 | 1.019 / 1.013 / 1.007 | 1.022 / 1.018 / 1.013 |
| ood10 | 5 -> 10 inputs | 1.009 / 1.002 / 0.998 | 1.013 / 1.007 / 1.004 | 1.014 / 1.011 / 1.009 |
| oodstack5 dev | stack 4 -> 5 | 1.016 / 0.996 / 0.987 | 1.021 / 1.014 / 1.006 | 1.027 / 1.014 / 1.009 |
| oodstack6 | stack 4 -> 6 | 1.021 / 1.007 / 0.996 | 1.019 / 1.009 / 1.002 | 1.025 / 1.015 / 1.008 |
| ooddev10 dev | 9 -> 10 per side | 1.024 / 1.006 / 0.998 | 1.029 / 1.026 / 1.017 | 1.034 / 1.024 / 1.016 |
| ooddev11 dev (19) | 9 -> 11 per side | 1.029 / 1.017 / 1.001 | 1.081 / 1.063 / 1.039 | 1.061 / 1.049 / 1.043 |
| ooddev12 (15) | 9 -> 12 per side | 1.069 / 1.046 / 1.018 | 1.059 / 1.038 / 1.020 | 1.024 / 1.021 / 1.017 |

Placements routed per cell at k = 8 / 16 / 32: SL 1.6-2.5 / 2.3-3.3 / 3.0-4.8, rl8 1.5-2.2 / 1.5-2.5 / 1.8-2.9,
rl9 1.3-2.2 / 1.5-2.7 / 1.8-3.2. Pass is 100% on every set at every k. The stage probes were not sampled at k = 32.

- **Plain SL at k = 32 beats both RL models at k = 32 on every unseen set except 12 per side (level, 15
  cells), and matches or beats Euler on all the others** (0.987-1.001; 1.018 at 12 per side). SL keeps gaining 0.5-1.5% per doubling of k; the RL
  models gain about half that, because their extra samples are repeats (routed per cell barely grows).
- **The cost is small.** 32 samples per cell route only 3-5 placements with fewest-column selection, about what
  routing all of k = 8 costs, and sampling is the cheap side.
- **So this RL recipe is not worth its diversity loss at a fixed inference budget above k = 8.** rl8/rl9 are
  better than SL only at k = 1 (the mean) and roughly level at k = 8. An RL policy would have to keep SL's
  diversity while raising the mean to be worth deploying over "SL, sample more"; that is what the run13
  coefficient sweep tests.
- The first 8 of this draw differ from run11's k = 8 draw by up to 0.02 on the 15-25 cell sets (val SL 1.020
  here against 1.002 there), which is the draw-to-draw noise at that size; the 75+ cell sets agree within 0.005.

## Local run13: fixed entropy coefficient 0.3 and 0.6 (2026-11-24, `run13_2026_11_24.sh`)

Same SL model and RL recipe as rl8, **trained on** the same in-distribution cells; only `--ent-coef` differs.
Only rl10 was sampled, and its selected checkpoint is step 0, so its **tested-on** scores are a third draw from
the SL model (e.g. test_id 1.077, 0.994; ood6 1.084, 1.001), not a new model.

| run | fixed coef | training area, steps 0-10 -> last 10 | entropy | KL to SL | eval best-of-8 (96 in-distribution cells) |
|---|---|---|---|---|---|
| rl8 | 0.05 | 1.140 -> 1.090 | 0.29 -> 0.13 | 0.17 | 1.047 -> 1.039 |
| rl10 | 0.3 | 1.152 -> 1.277 | 0.33 -> 0.71 | 0.87 | 1.047 -> 1.070 |
| rl11 | 0.6 (stopped at step 36) | 1.190 -> 1.572 | 0.39 -> 1.10 | 2.5 | 1.047 -> 1.154 (step 20) |

- **A coefficient of 0.3 or more from step 0 outweighs the area reward**: the policy maximises entropy, every
  sample becomes distinct (8.0 of 8) and area gets worse from the first steps. rl11 was stopped as soon as this
  was clear.
- Together with rl8: 0.05 is too weak to stop the collapse and 0.3 is too strong to learn anything. rl6 worked
  because its coefficient was near 0.015 while the mean improved (steps 0-40) and large only for the last 20.
  A constant coefficient has at best a narrow window between 0.05 and 0.3, and the k = 32 result above says the
  prize is small: RL has to beat "SL, sample more", which is already at or below Euler.
- Decision: stop tuning the entropy bonus. If RL is revisited, its objective should be the deployed one (best
  of k after fewest-column selection), not the mean of the samples.

## Composition: more samples and stage-net spelling, no training (2026-11-24, local, `run14_2026_11_24.sh`)

**Trained on**: step05v2 (SL, <= 5 inputs, <= 9 per side, stack <= 4, **1 stage**). **Tested on** the stage probes:
stage2 (30 cells, 6-11 per side, 1 output) and stage3 (30 cells, 8-16 per side, 1-2 outputs; 26 have a Euler
area reference). 32 samples per cell, under three spellings of the nets that connect stages
(`cellgym/llm/renameprobe.py`; cell ids and references unchanged): `x1 x2` as generated (never seen in
training), the next unused input letters, and `n31 n32` (internal-net style). Each spelling is its own draw.

Area / Euler area as mean, best-of-k with every sample routed; the last column routes only the fewest-column
placements among 32:

| set | trained up to -> tested | spelling | k = 4 | k = 32 | fewest-column, k = 32 |
|---|---|---|---|---|---|
| stage2 | 1 -> 2 stages | x1 (as generated) | 1.202, 1.086 | 1.219, 1.026 | 1.026 |
| | | letters | 1.212, 1.099 | 1.196, 1.021 | 1.021 |
| | | n31 | 1.205, 1.095 | 1.206, 1.015 | 1.016 |
| stage3 | 1 -> 3 stages | x1 (as generated) | 1.321, 1.161 | 1.321, 1.088 | 1.090 |
| | | letters | 1.269, 1.156 | 1.272, 1.048 | 1.057 |
| | | n31 | 1.299, 1.161 | 1.285, 1.055 | 1.058 |

Diffusion breaks per placement (stage2 / stage3): Euler label 0.8 / -; sample mean 2.82 / 5.34 (x1),
2.54 / 4.80 (letters), 2.62 / 5.06 (n31); fewest of 32: 1.00 / 2.40, 1.00 / 2.23, 0.97 / 2.07.
Per-sample pass 97.8-99.9% at k = 32 (all failures `route:no-routing`), pass@k 100% everywhere.

- **The composition gap is diffusion breaks.** On stage2 the best of 4 SL samples has more breaks than the
  Euler placement on 18 of 30 cells and fewer on none.
- **Sampling 32 closes most of the best-of-k gap**: 8.6% -> 2.6% (2 stages) and 16.1% -> 8.8% (3 stages),
  and fewest-column selection finds the same placements (within 0.01).
- **Spelling matters on 3-stage cells, not on 2-stage cells.** Either familiar spelling takes the 3-stage
  best-of-32 from 1.088 to about 1.05 and the mean from 1.32 to 1.27-1.29; on stage2 all three are within
  0.01 at k = 32 (30 cells, one draw each, so differences under about 0.02 are noise). The mean stays 20-30%
  above Euler under every spelling: a single-stage model does not place a multi-stage cell well on average.

Next (run15): put 2-stage cells in the training corpus and keep 3 stages as the unseen axis.

## Composition as a trained axis: 2-stage cells in the corpus (2026-11-24, local, `run15_2026_11_24.sh`)

**Trained on** (step05v2s): <= 5 inputs, <= 9 devices per side, stack <= 4, **1-2 stages**, 1 output. Same base,
recipe and seed as step05v2; the corpus is synth5 (31,184 plans) plus `out/synth2s`: 7,975 Euler plans of
2,413 two-stage cells (`cellgym/llm/stagecorpus.py`: 3-9 per side, each stage <= 5 inputs / stack <= 4 / <= 7
per side, mean 0.84 breaks; the 17 generated cells whose id is a stage-probe cell were dropped; 87 cells with
no 3-track routing left out). 663,104 step examples, 1,295 optimizer steps, 91 min on the 3090. Stage nets are
spelled `x<k>` with k drawn from 1-9 in training.
**Tested on**: stage3 (2 -> 3 stages, 1-2 outputs, up to 16 per side: still an unseen axis), stage2 (now a
trained axis; never-seen cells, 3 of 30 above 9 per side), and every single-stage set as before.

Stage probes, area / Euler area as mean, best-of-k (every sample routed; last column fewest-column selection):

| set | model | trained up to -> tested | k = 4 | k = 32 | fewest-column, k = 32 | breaks per placement: mean / fewest of 32 |
|---|---|---|---|---|---|---|
| stage2 | step05v2 | 1 -> 2 stages | 1.202, 1.086 | 1.219, 1.026 | 1.026 | 2.82 / 1.00 |
| | **step05v2s** | 2 stages trained, unseen cells | 1.100, 1.026 | 1.102, 1.002 | 1.005 | 1.66 / 0.83 |
| stage3 | step05v2 | 1 -> 3 stages | 1.321, 1.161 | 1.321, 1.088 | 1.090 | 5.34 / 2.40 |
| | **step05v2s** | 2 -> 3 stages | 1.173, 1.081 | 1.183, 1.014 | 1.017 | 3.80 / 1.77 |

Single-stage sets (k = 8, mean, best-of-8), step05v2 -> step05v2s; each is one draw:

| set | trained up to -> tested | step05v2 | step05v2s |
|---|---|---|---|
| val / test_id | in distribution | 1.098, 1.002 / 1.079, 0.994 | 1.079, 1.004 / 1.059, 0.992 |
| ood6 / ood7 / ood8 dev | 5 -> 6 / 7 / 8 inputs | 1.085, 0.999 / 1.077, 1.002 / 1.073, 1.008 | 1.082, 1.000 / 1.069, 0.999 / 1.062, 1.006 |
| ood9 / ood10 | 5 -> 9 / 10 inputs | 1.078, 1.007 / 1.064, 1.009 | 1.070, 1.005 / 1.056, 1.004 |
| oodstack5 dev / oodstack6 | stack 4 -> 5 / 6 | 1.128, 1.017 / 1.116, 1.018 | 1.121, 1.020 / 1.107, 1.016 |
| ooddev10 / 11 / 12 | 9 -> 10 / 11 / 12 per side | 1.163, 1.028 / 1.179, 1.045 / 1.208, 1.063 | 1.139, 1.016 / 1.176, 1.029 / 1.192, 1.032 |

Per-sample pass is 100% on every single-stage set and on stage2; stage3 98.3% (k = 4) and 99.0% (k = 32), all
`route:no-routing`; i10d16 98.8% (one `cap`). pass@k is 100% everywhere.

- **Training on 2 stages carries to 3 stages.** On the unseen 3-stage probe the mean drops from 32% to 18%
  above Euler and best-of-32 from 8.8% to 1.4%; best-of-4 is now where best-of-32 was. Breaks per placement
  fall from 5.3 to 3.8.
- **2-stage cells are close to solved at k = 32** (1.002), and the mean halves its gap (20% -> 10%).
- **Nothing is lost on single-stage cells.** Every single-stage set is equal or slightly better in the mean
  (by 0.00-0.02) and within 0.005 on best-of-8 except 10-12 per side, which improve by 0.012-0.031 (15-87
  cells; one draw, so only the consistent direction is evidence).
- This departs from the earlier rule of never training on an axis to fix it: 2 stages is now trained. The
  rule's point is kept, the top rung (3 stages, 2 outputs) stays unseen, and it is the rung that improved most.
- The remaining composition gap is the mean (10% / 18%), i.e. breaks at stage boundaries; best-of-32 with
  fewest-column selection is within 2% of Euler on every set measured (largest: stage3 at 1.017; single-stage
  sets at k = 32 are in the next section).

## step05v2s at k = 32 on the single-stage sets (run12 rerun)

`bash cellgym/llm/run12_2026_11_24.sh step05v2s=out/llm/step05v2s/model` (sampling 68 min, scoring 28 min);
outputs in `out/llm/k32/step05v2s/`. Fewest-column selection, area / Euler area at the area-optimal track
count, best over the routed placements among the first k samples. step05v2 is trained on single-stage cells
up to 5 inputs, stack 4, 9 devices per side; step05v2s adds 2-stage cells of 3-9 devices per side. Neither
axis below was widened for step05v2s. One draw per model.

| set | trained up to -> tested | step05v2 k=32 | step05v2s k=8 | k=16 | k=32 |
|---|---|---|---|---|---|
| val (15) | in distribution | 0.997 | 0.993 | 0.992 | 0.987 |
| test_id (25) | in distribution | 0.988 | 0.997 | 0.990 | 0.987 |
| ood6 dev (167) | 5 -> 6 inputs | 0.987 | 0.998 | 0.988 | 0.985 |
| ood7 dev (205) | 5 -> 7 inputs | 0.987 | 0.997 | 0.990 | 0.984 |
| ood8 dev (120) | 5 -> 8 inputs | 0.992 | 1.007 | 0.998 | 0.994 |
| ood9 (200) | 5 -> 9 inputs | 0.991 | 1.003 | 0.997 | 0.992 |
| ood10 (145) | 5 -> 10 inputs | 0.998 | 1.005 | 1.000 | 0.995 |
| oodstack5 dev (75) | stack 4 -> 5 | 0.987 | 1.021 | 1.003 | 0.995 |
| oodstack6 (174) | stack 4 -> 6 | 0.996 | 1.016 | 0.999 | 0.993 |
| ooddev10 dev (87) | 9 -> 10 per side | 0.998 | 1.035 | 1.008 | 0.996 |
| ooddev11 dev (19) | 9 -> 11 per side | 1.001 | 1.041 | 1.019 | 1.011 |
| ooddev12 (15) | 9 -> 12 per side | 1.018 | 1.051 | 1.028 | 1.003 |

Per-sample pass and pass@k are 100% on every set at every k.

- **step05v2s is level with step05v2 at k = 32 on single-stage cells.** Eight of twelve sets are within 0.003
  of each other. The exceptions go both ways: oodstack5 is 0.008 worse (75 cells),
  ooddev11 0.010 worse (19 cells), ooddev12 0.015 better (15 cells), val 0.010 better (15 cells). With one
  draw per model these differences are not resolved.
- **Best-of-32 with fewest-column selection is at or below Euler area on every single-stage set except 11 and
  12 per side** (1.011 and 1.003), and within 2% on every set measured including the stage probes.
- The mean over the routed fewest-column placements is 1.002-1.025 at k = 32 (step05v2: 1.006-1.035).

## Second training seed for step05v2s (run16)

`bash cellgym/llm/run16_2026_11_24.sh 2` -> `out/llm/step05v2s_s2` (same base, data `out/llm/data_v2s` and
recipe as run15, `--seed 2`; 1,295 steps, 90 min, val loss 0.0415). Trained on <= 5 inputs, <= 9 per side,
stack <= 4, 1-2 stages, 1 output, as seed 1. Outputs in `out/llm/stage/step05v2s_s2/` and
`out/llm/k32/step05v2s_s2/`. Seed 2's k = 8 figures are the first 8 of its k = 32 samples; seed 1's k = 8
figures are a separate k = 8 draw. step05v2 (single-stage training only) still has one seed.

Stage probes, area / Euler area (mean, best-of-k):

| tested on | trained -> tested | k | seed 1 | seed 2 |
|---|---|---|---|---|
| stage2 (30) | 2 stages trained, unseen cells | 4 | 1.100, 1.026 | 1.105, 1.045 |
| | | 32 | 1.102, 1.002 | 1.112, 1.000 |
| | | 32 fewcol, best | 1.005 | 1.000 |
| stage3 (30) | 2 -> 3 stages, 1-2 outputs | 4 | 1.173, 1.081 | 1.194, 1.096 |
| | | 32 | 1.183, 1.014 | 1.198, 1.007 |
| | | 32 fewcol, best | 1.017 | 1.013 |

Per-sample pass, seed 2: stage2 100% (k = 4), 99.7% (k = 32); stage3 99.2% (k = 4), 98.6% (k = 32); all
failures `route:no-routing`. pass@k 100%, and 100% per sample under fewest-column selection.

Single-stage sets. Left: best-of-32 with fewest-column selection. Right: plain mean, best-of-8.

| set | trained up to -> tested | fewcol k=32: v2 / s1 / s2 | k=8 mean, best: v2 | s1 | s2 |
|---|---|---|---|---|---|
| val (15) | in distribution | 0.997 / 0.987 / 0.988 | 1.098, 1.002 | 1.079, 1.004 | 1.082, 0.999 |
| test_id (25) | in distribution | 0.988 / 0.987 / 0.986 | 1.079, 0.994 | 1.059, 0.992 | 1.066, 0.996 |
| ood6 dev (167) | 5 -> 6 inputs | 0.987 / 0.985 / 0.986 | 1.085, 0.999 | 1.082, 1.000 | 1.087, 0.999 |
| ood7 dev (205) | 5 -> 7 inputs | 0.987 / 0.984 / 0.986 | 1.077, 1.002 | 1.069, 0.999 | 1.076, 0.998 |
| ood8 dev (120) | 5 -> 8 inputs | 0.992 / 0.994 / 0.993 | 1.073, 1.008 | 1.062, 1.006 | 1.068, 1.006 |
| ood9 (200) | 5 -> 9 inputs | 0.991 / 0.992 / 0.991 | 1.078, 1.007 | 1.070, 1.005 | 1.076, 1.005 |
| ood10 (145) | 5 -> 10 inputs | 0.998 / 0.995 / 0.994 | 1.064, 1.009 | 1.056, 1.004 | 1.059, 1.005 |
| oodstack5 dev (75) | stack 4 -> 5 | 0.987 / 0.995 / 0.996 | 1.128, 1.017 | 1.121, 1.020 | 1.122, 1.013 |
| oodstack6 (174) | stack 4 -> 6 | 0.996 / 0.993 / 0.994 | 1.116, 1.018 | 1.107, 1.016 | 1.117, 1.014 |
| ooddev10 dev (87) | 9 -> 10 per side | 0.998 / 0.996 / 0.997 | 1.163, 1.028 | 1.139, 1.016 | 1.156, 1.027 |
| ooddev11 dev (19) | 9 -> 11 per side | 1.001 / 1.011 / 1.011 | 1.179, 1.045 | 1.176, 1.029 | 1.180, 1.030 |
| ooddev12 (15) | 9 -> 12 per side | 1.018 / 1.003 / 1.014 | 1.208, 1.063 | 1.192, 1.032 | 1.217, 1.058 |

Per-sample pass and pass@k are 100% on every single-stage set for seed 2.

- **The composition result holds across seeds.** On the unseen 3-stage probe both seeds are within 1.5% of
  Euler at best-of-32 (1.014, 1.007; step05v2 1.088) and the mean is 1.18-1.20 (step05v2 1.32). 2-stage
  best-of-32 is 1.002 and 1.000.
- **Seed spread at best-of-32 with fewest-column selection is at most 0.002 on eleven of twelve single-stage
  sets**; the exception is 12 per side (0.011, 15 cells). On the stage probes it is 0.004-0.007 at k = 32 and
  0.015-0.019 at best-of-4.
- **Seed spread of the plain k = 8 mean is up to 0.010 on most sets, 0.017 at 10 per side and 0.025 at 12 per
  side.** That is as large as most of the step05v2 -> step05v2s mean differences reported in the run15
  section: seed 2 is below step05v2 on eight sets and above on four (by 0.001-0.009).
- **Corrections to the run15 reading.** "Every single-stage set is equal or slightly better in the mean" held
  for seed 1 only. The best-of-8 gain at 10 and 12 per side (0.012, 0.031) is not reproduced by seed 2
  (0.001, 0.005); at 11 per side it is (0.016, 0.015). What stands: adding 2-stage cells costs nothing
  resolvable on single-stage cells.
- Two step05v2 -> step05v2s differences at fewcol k = 32 repeat in both seeds and exceed the step05v2s seed
  spread: oodstack5 0.008-0.009 worse, val 0.009-0.010 better (ooddev11 0.010 worse, 19 cells). step05v2 has
  one seed, so its own spread is unmeasured and these are not established.

## Sampling temperature and the single-shot mean (run17)

`bash cellgym/llm/run17_2026_11_25.sh` (no training; outputs in `out/llm/temp/<model>/`). Every llm run before
this sampled at the `infer` default T = 0.7. Both seeds of step05v2s (trained on <= 5 inputs, <= 9 per side,
stack <= 4, 1-2 stages, 1 output), greedy (T = 0, one placement per cell) and T = 0.3 / 0.5 (k = 8). Area /
Euler area at the area-optimal track count; cells are seed 1 / seed 2. The T = 0.7 column is from run15 and
run16 (stage probes: k = 4 mean).

Mean (the expected single-shot result):

| set | trained up to -> tested | T = 0 (greedy) | T = 0.3 | T = 0.5 | T = 0.7 |
|---|---|---|---|---|---|
| val (15) | in distribution | 1.055 / 1.075 | 1.062 / 1.077 | 1.072 / 1.081 | 1.079 / 1.082 |
| test_id (25) | in distribution | 1.039 / 1.049 | 1.046 / 1.056 | 1.060 / 1.056 | 1.059 / 1.066 |
| ood6 dev (167) | 5 -> 6 inputs | 1.057 / 1.061 | 1.059 / 1.065 | 1.070 / 1.077 | 1.082 / 1.087 |
| ood7 dev (205) | 5 -> 7 inputs | 1.039 / 1.050 | 1.049 / 1.056 | 1.060 / 1.064 | 1.069 / 1.076 |
| ood8 dev (120) | 5 -> 8 inputs | 1.045 / 1.051 | 1.053 / 1.053 | 1.055 / 1.059 | 1.062 / 1.068 |
| ood9 (200) | 5 -> 9 inputs | 1.058 / 1.058 | 1.059 / 1.065 | 1.064 / 1.067 | 1.070 / 1.076 |
| ood10 (145) | 5 -> 10 inputs | 1.043 / 1.041 | 1.044 / 1.044 | 1.051 / 1.052 | 1.056 / 1.059 |
| oodstack5 dev (75) | stack 4 -> 5 | 1.105 / 1.126 | 1.100 / 1.109 | 1.111 / 1.125 | 1.121 / 1.122 |
| oodstack6 (174) | stack 4 -> 6 | 1.078 / 1.087 | 1.085 / 1.091 | 1.097 / 1.102 | 1.107 / 1.117 |
| ooddev10 dev (87) | 9 -> 10 per side | 1.115 / 1.145 | 1.126 / 1.135 | 1.135 / 1.148 | 1.139 / 1.156 |
| ooddev11 dev (19) | 9 -> 11 per side | 1.115 / 1.144 | 1.136 / 1.146 | 1.136 / 1.140 | 1.176 / 1.180 |
| ooddev12 (15) | 9 -> 12 per side | 1.184 / 1.191 | 1.182 / 1.191 | 1.182 / 1.207 | 1.192 / 1.217 |
| stage2 (30) | 2 stages trained, unseen cells | 1.084 / 1.085 | 1.081 / 1.089 | 1.099 / 1.102 | 1.100 / 1.105 |
| stage3 (30) | 2 -> 3 stages | 1.134 / 1.190 | 1.141 / 1.179 | 1.176 / 1.181 | 1.173 / 1.194 |

Best-of-8, seed 1 / seed 2, at T = 0.3 | 0.5 | 0.7: ood6 1.009 / 1.012 | 1.001 / 1.005 | 1.000 / 0.999;
ood9 1.016 / 1.018 | 1.005 / 1.008 | 1.005 / 1.005; oodstack6 1.031 / 1.028 | 1.023 / 1.021 | 1.016 / 1.014;
ooddev10 1.036 / 1.030 | 1.017 / 1.030 | 1.016 / 1.027; stage3 1.057 / 1.067 | 1.050 / 1.056 | (k = 4 only).

Pass: greedy 100% on every set for both seeds except one `cap` on oodstack5 (seed 1, 98.7%). T = 0.3 and 0.5:
>= 99.3% per sample on single-stage sets (three `cap`), 98.8-100% on stage3; pass@8 100% everywhere.

- **Greedy removes about a quarter to a third of the mean gap on the input-count sets** (e.g. 6 inputs 8.2-8.7%
  -> 5.7-6.1%, 10 inputs 5.6-5.9% -> 4.1-4.3%) and less on the device-count and stage sets, where the seeds
  disagree by more than the effect (10 per side: 1.115 against 1.145).
- **The gap is mostly not sampling noise.** The policy's single most likely placement is still 4-6% above
  Euler on 6-10 inputs, 8-13% on stack 5-6, 12-19% on 10-12 per side and 8-19% on the stage probes, and
  4-7% in distribution. A lower temperature cannot close it.
- **Lower temperature costs best-of-k**, as expected: best-of-8 at T = 0.3 is 0.01-0.02 worse than at 0.7.
  T = 0.7 stays the setting for sampling many; greedy is the setting if exactly one placement is wanted.

## Self-distillation, one round, and where the mean gap comes from (run18)

`bash cellgym/llm/run18_2026_11_25.sh` (3 h 28 min in all: sampling 55 min, fine-tune 18 min, the rest
evaluation). Tool: `cellgym/llm/distill.py`.

1. step05v2s (seed 1) sampled k = 8 at T = 0.7 on 5,000 cells drawn from its own training corpora (synth5 +
   synth2s, seed 0) -> `out/distill1/samples.jsonl` (40,000 placements, all complete).
2. Per cell, up to 3 distinct fewest-column placements were kept when no wider than the cell's Euler label
   (no router) -> 7,760 plans on 4,034 cells (5,440 synthetic, 431 core_train, 1,889 2-stage).
3. step05v2s was fine-tuned on those only: 129,927 step examples, 1 epoch, 253 steps, lr 2e-5, seed 1 ->
   `out/llm/step05v2s_d1`. Val loss on the original labels rose 0.0415 -> 0.0517 (expected: fewer modes).

The trained axes are unchanged (<= 5 inputs, <= 9 per side, stack <= 4, 1-2 stages, 1 output). The run wrote
its outputs under the name `Fractal` (the script read `$NAME`, which WSL sets to the PC name); the directories
were renamed to `step05v2s_d1` afterwards, the script now reads `$TAG`, and `out/llm/progress` still says
`Fractal` for this run.

### The diagnostic: the gap is already there on the training cells

Column count of the 40,000 samples against the label's (labels are column-minimal: no sample of any model
was ever below its label):

| cells (training corpora) | samples | at label count | mean extra columns |
|---|---|---|---|
| all 5,000 | 40,000 | 32.3% | 1.32 |
| 1 stage, 4-5 per side | 608 | 63-75% | 0.3-0.4 |
| 1 stage, 6 / 7 / 8 / 9 per side | 968 / 2,920 / 8,256 / 19,704 | 48% / 38% / 29% / 25% | 0.69 / 1.01 / 1.31 / 1.60 |
| 2 stages, 5 / 6 / 7 / 8 / 9 per side | 440 / 1,384 / 2,344 / 2,144 / 1,136 | 75% / 63% / 49% / 41% / 32% | 0.30 / 0.50 / 0.82 / 1.04 / 1.35 |

For 19% of the cells (966) none of the 8 samples reached the label's count. The first diffusion break falls
on average 33-47% of the way through the placement. Greedy on the same 5,000 cells
(`out/distill1_greedy/<model>`): step05v2s reaches the label count on 42.0% (mean 1.02 extra columns), seed 2
on 39.8% (1.13), step05v2s_d1 on 54.0% (0.77; 4,034 of these cells are its distillation cells, so that figure
is in-sample).

- **The mean gap is not a generalisation gap.** On cells of the training distribution the policy places an
  Euler-minimal row a third of the time when sampling and 40-42% of the time greedily, falling to a quarter
  at 9 per side. The unseen sets continue that size trend; they do not start it.
- So the single-shot problem is that the step policy does not fit (or cannot look far enough ahead to
  reproduce) its own column-minimal labels. More samples hide it; neither temperature nor more unseen-axis
  data addresses it.

### step05v2s_d1 against step05v2s (seed 1), trained up to -> tested, area / Euler area

| set | trained -> tested | greedy: base -> d1 | T=0.7 mean (k=8): base -> d1 | fewcol best-of-32: base -> d1 |
|---|---|---|---|---|
| val (15) | in distribution | 1.055 -> 1.026 | 1.079 -> 1.057 | 0.987 -> 0.986 |
| test_id (25) | in distribution | 1.039 -> 1.029 | 1.059 -> 1.041 | 0.987 -> 0.989 |
| ood6 dev (167) | 5 -> 6 inputs | 1.057 -> 1.040 | 1.082 -> 1.060 | 0.985 -> 0.991 |
| ood7 dev (205) | 5 -> 7 inputs | 1.039 -> 1.040 | 1.069 -> 1.055 | 0.984 -> 0.987 |
| ood8 dev (120) | 5 -> 8 inputs | 1.045 -> 1.044 | 1.062 -> 1.051 | 0.994 -> 0.994 |
| ood9 (200) | 5 -> 9 inputs | 1.058 -> 1.049 | 1.070 -> 1.056 | 0.992 -> 0.994 |
| ood10 (145) | 5 -> 10 inputs | 1.043 -> 1.032 | 1.056 -> 1.041 | 0.995 -> 0.995 |
| oodstack5 dev (75) | stack 4 -> 5 | 1.105 -> 1.079 | 1.121 -> 1.100 | 0.995 -> 0.991 |
| oodstack6 (174) | stack 4 -> 6 | 1.078 -> 1.071 | 1.107 -> 1.086 | 0.993 -> 0.994 |
| ooddev10 dev (87) | 9 -> 10 per side | 1.115 -> 1.107 | 1.139 -> 1.124 | 0.996 -> 0.995 |
| ooddev11 dev (19) | 9 -> 11 per side | 1.115 -> 1.136 | 1.176 -> 1.180 | 1.011 -> 1.018 |
| ooddev12 (15) | 9 -> 12 per side | 1.184 -> 1.156 | 1.192 -> 1.168 | 1.003 -> 1.004 |
| stage2 (30) | 2 stages trained, unseen cells | 1.084 -> 1.060 | 1.100 (k=4) -> 1.080 | not run |
| stage3 (30) | 2 -> 3 stages | 1.134 -> 1.120 | 1.173 (k=4) -> 1.169 | not run |

Best-of-8 at T = 0.7 for d1: within 0.006 of the base on every single-stage set except ooddev11 (+0.010);
stage2 1.011, stage3 1.043 (k = 8; the base has k = 4 and k = 32 only). Pass, d1: 100% per sample on every
single-stage set at every setting; stage3 greedy 96.7% (1 of 30, `route:no-routing`), 99.2% at T = 0.7;
pass@8 100%. One seed, one distillation draw.

- **One round moves the mean down by 0.011-0.024 on eleven of twelve single-stage sets at T = 0.7** (seed
  spread of that figure: up to 0.010 on most sets, see run16), i.e. it removes roughly a fifth to a quarter
  of the gap. Greedy improves on ten of twelve sets (0.001-0.029), is level on ood7 and worse at 11 per
  side (19 cells).
- **Best-of-32 with fewest-column selection is nearly unchanged**: worse by 0.006 on 6 inputs and 0.007 at
  11 per side, better by 0.004 on stack 5, within 0.003 elsewhere (seed spread 0.002). The deployment recipe
  neither gains nor loses much.
- Distillation is a modest lever for the single-shot case, not a fix: after it greedy is still 3-5% above
  Euler on 6-10 inputs, 7-8% on stack 5-6 and 11-16% on 10-12 per side.

### A reduced second round (step05v2s_d2)

`BASE=step05v2s_d1 TAG=step05v2s_d2 CORPUS=out/distill2 CELLS=2500 SEED=1 EVAL_TEMPS=0 SKIP_K32=1 bash
cellgym/llm/run18_2026_11_25.sh` (38 min): step05v2s_d1 sampled k = 8 on 2,500 freshly drawn training cells,
4,186 plans kept on 2,114 cells, 70,995 step examples, 138 steps at lr 2e-5 -> `out/llm/step05v2s_d2`. Only
greedy was evaluated; best-of-k for d2 is **not measured**.

Label-match on training-distribution cells (share of placements at the label's column count):

| model | T = 0.7 samples | greedy, the 5,000 cells of `out/distill1` |
|---|---|---|
| step05v2s | 32.3% (40,000 samples, those 5,000 cells) | 42.0% |
| step05v2s_d1 | 44.2% (20,000 samples, the 2,500 round-2 cells, mostly not its distillation cells) | 54.0% (largely in-sample) |
| step05v2s_d2 | not run | 58.9% (partly in-sample; 4 `cap`) |

Greedy area / Euler area, base -> d1 -> d2: val 1.055 -> 1.026 -> 1.017; test_id 1.039 -> 1.029 -> 1.011;
ood6 1.057 -> 1.040 -> 1.034; ood7 1.039 -> 1.040 -> 1.041; ood8 1.045 -> 1.044 -> 1.048; ood9 1.058 ->
1.049 -> 1.041; ood10 1.043 -> 1.032 -> 1.031; oodstack5 1.105 -> 1.079 -> 1.072; oodstack6 1.078 -> 1.071 ->
1.077; ooddev10 1.115 -> 1.107 -> 1.096; ooddev11 1.115 -> 1.136 -> 1.106; ooddev12 1.184 -> 1.156 -> 1.123;
stage2 1.084 -> 1.060 -> 1.056; stage3 1.134 -> 1.120 -> 1.150. Greedy pass 100% everywhere except stage3
(96.7%, 1 of 30).

- **Rounds compound, slowly.** The second (half-size) round improves greedy on nine of twelve single-stage
  sets, by up to 0.033 at 11-12 per side (15-19 cells) and 0.001-0.018 on the larger sets; ood7, ood8 and
  oodstack6 are flat or 0.004-0.006 worse; stage3 is worse (30 cells, one draw).
- d1 sampling on fresh training cells matches the label on 44% of samples against the base's 32%: the gain of
  round 1 is not confined to the cells it was distilled on.
- Open: whether best-of-32 survives a second round (run `run12` on `step05v2s_d2`), and where the rounds
  saturate.

## Where a placement loses columns: exact per-step regret (2026-11-26, `cellgym.llm.regret`)

`python -m cellgym.llm.regret --cells out/distill1/cells.json --samples <samples.jsonl> --out out/regret/<name>.json`
computes, by memoised search over the same moves as `fmt.Placer`, the fewest diffusion breaks still reachable
from every state of a cell, and replays a placement against it. The regret of a step is the rise in that number
(plus 1 if the step is itself a break); regrets sum to the placement's breaks minus the cell's minimum. Step
types: `start` (first column), `gate` (a gate column continuing the row), `sd` (the column closing a gate),
`break` (a column directly after an sd column; regret 0 means the break was forced). The search never beat a
label on 1,500 cells checked, so the labels are break-minimal. No CUDA; about 8 minutes per 5,000 cells.

Cells: the 5,000 training-distribution cells of `out/distill1` (drawn from the corpora the models were trained
on). Greedy (T = 0, one placement per cell) unless stated.

| model | mean excess breaks | error rate per step: start / gate / sd / break | share of lost columns: start / gate / sd / break | first mistake is the start column |
|---|---|---|---|---|
| step05v2s | 1.016 | 25.2% / 3.1% / 2.8% / 13.7% | 0.248 / 0.278 / 0.267 / 0.207 | 43.4% |
| step05v2s, T = 0.7, k = 8 | 1.316 | 31.1% / 3.75% / 3.15% / 19.0% | - | 45.9% |
| step05v2s_s2 (seed 2) | - | 24.9% / - / - / - | - | 41.3% |
| step05v2s_d1 | 0.769 | 19.2% / 2.26% / 2.37% / 11.6% | - | - |
| step05v2s_d2 | 0.672 | 16.2% / 1.87% / 2.23% / 11.0% | - | - |

("-": not copied into this table; every figure is in `out/regret/*.json` on the 3090 PC.) For step05v2s the
7,655 break steps include 6,603 forced ones; the first mistake comes on average 13% of the way through the
placement, and the other first mistakes are gate 24.2%, sd 24.2%, break 8.2%.

- **The first column is the most error-prone single step**: a quarter of greedy placements start on a column
  from which the minimum is no longer reachable, and that is the first mistake in 41-46% of the placements
  that lose columns. It costs a quarter of the lost columns.
- **The rest is small per-step lookahead error that adds up**: gate and sd steps are wrong about 3% of the
  time each, but there are many of them, so together they carry 55% of the lost columns. Restart choices after
  a break carry 21%.
- Sampling at T = 0.7 raises every error rate (start 25% -> 31%, break 14% -> 19%), consistent with run17.
- Distillation lowers every rate (start 25% -> 19% -> 16%); it does not single out one step type.
- The two seeds agree on the start-column rate to 0.3 points.

## State v3: an `odd:` line for the start column (run20, 2026-11-26, `run20_2026_11_26.sh`)

Since the first column is the most error-prone step, state v3 (`CELLGYM_STATE=v3`, `fmt.Placer.odd_nets`) adds
one line after `open:`: `odd: n=<nets> p=<nets>`, the nets (rails included) with an odd number of unplaced
device ends in each row. It is a parity count of the device lists, not a search result. **A v3 model needs
`CELLGYM_STATE=v3` for every inference and scoring command**; run12/run14/run17 take it from the environment.

`step05v3s`: same base (Qwen2.5-0.5B), corpora (`synth5` + `synth2s`, rebuilt as `out/llm/data_v3s`: 663,104
step examples), recipe, seed and 1 epoch as step05v2s; 107 min on the 3090. Trained axes unchanged (inputs 1-5,
stack depth <= 4, <= 9 devices per side, 1-2 stages). Only greedy (T = 0, k = 1) was evaluated for this model;
its T = 0.7 mean and best-of-k are **not measured**.

On the 5,000 training-distribution cells of `out/distill1`, greedy:

| | step05v2s | step05v3s |
|---|---|---|
| placements at the label's column count | 42.0% | 50.4% |
| mean excess breaks | 1.016 | 1.003 |
| start column wrong | 25.2% | 15.5% |
| gate / sd step wrong | 3.1% / 2.8% | 3.25% / 2.65% |
| break step with regret | 13.7% (1,052 of 7,655) | 18.4% (1,395 of 7,573) |
| share of lost columns: start / gate / sd / break | 0.248 / 0.278 / 0.267 / 0.207 | 0.154 / 0.304 / 0.261 / 0.281 |

Greedy area / Euler area, trained up to -> tested, step05v2s -> step05v3s (pass 100% except where noted):

| tested on | cells | step05v2s | step05v3s |
|---|---|---|---|
| val (in distribution) | 15 | 1.055 | 1.092 |
| test_id (in distribution) | 25 | 1.039 | 1.022 |
| 6 inputs (trained <= 5) | 167 | 1.057 | 1.055 |
| 7 inputs | 205 | 1.039 | 1.049 |
| 8 inputs | 120 | 1.045 | 1.039 |
| 9 inputs | 200 | 1.058 | 1.060 (99.0% pass, 2 `cap`) |
| 10 inputs | 145 | 1.043 | 1.033 |
| stack depth 5 (trained <= 4) | 75 | 1.105 (98.7%) | 1.096 (98.7%) |
| stack depth 6 | 174 | 1.078 | 1.083 |
| 10 devices per side (trained <= 9) | 87 | 1.115 | 1.124 |
| 11 per side | 19 | 1.115 | 1.137 |
| 12 per side | 15 | 1.184 | 1.165 |
| 2 stages (trained 1-2) | 30 | 1.084 | 1.063 |
| 3 stages | 30 | 1.134 | 1.116 |

- **The line does what it was built for and nothing more.** The start-column error falls from 25% to 15%, and
  eight points more placements reach the label's column count. But the mean number of lost columns is
  unchanged (1.016 -> 1.003): restart choices after a break got worse (more unforced or badly placed breaks),
  so the cells that still go wrong lose more.
- **Held out, greedy area is a wash**: better on six single-stage sets and worse on six, all within 0.04 and
  mostly within 0.01, which is the size of the seed spread measured in run16. Both stage probes are better
  (30 cells each, one draw).
- So the state line alone does not move the single-shot mean. Whether it helps best-of-k is not measured.

## Two epochs on state v3 (step05v3s_e2, 2026-11-26)

`TAG=step05v3s_e2 EPOCHS=2 EVAL_TEMPS=0 SKIP_K32=1 bash cellgym/llm/run20_2026_11_26.sh`: as step05v3s but 2
epochs (2,913 steps, 205 min). Final val loss 0.0320 against 0.0361 after one epoch. The planned 3-epoch run on
state v2 (`run19`) was stopped 20 minutes in to make room for this; **more epochs on state v2 is not measured**,
so epochs and state are not separated beyond the one-epoch v2 -> v3 comparison above.

Greedy on the 5,000 training-distribution cells of `out/distill1`: 61.9% of placements at the label's column
count (3,095; 27 `cap`), mean excess 0.704 columns. One epoch: 50.4%, 1.003. step05v2s: 42.0%, 1.016;
step05v2s_d2 (two distillation rounds): 58.9%, 0.672.

Greedy area / Euler area, trained up to -> tested (pass 100% except where noted):

| tested on | cells | step05v2s | step05v3s (1 epoch) | step05v3s_e2 (2 epochs) |
|---|---|---|---|---|
| val (in distribution) | 15 | 1.055 | 1.092 | 1.057 |
| test_id (in distribution) | 25 | 1.039 | 1.022 | 1.016 |
| 6 inputs (trained <= 5) | 167 | 1.057 | 1.055 | 1.046 |
| 7 inputs | 205 | 1.039 | 1.049 | 1.039 |
| 8 inputs | 120 | 1.045 | 1.039 | 1.040 |
| 9 inputs | 200 | 1.058 | 1.060 (99.0%) | 1.053 (99.5%) |
| 10 inputs | 145 | 1.043 | 1.033 | 1.029 |
| stack depth 5 (trained <= 4) | 75 | 1.105 (98.7%) | 1.096 (98.7%) | 1.088 |
| stack depth 6 | 174 | 1.078 | 1.083 | 1.086 |
| 10 devices per side (trained <= 9) | 87 | 1.115 | 1.124 | 1.124 (98.9%) |
| 11 per side | 19 | 1.115 | 1.137 | 1.109 (94.7%, 1 of 19 fails) |
| 12 per side | 15 | 1.184 | 1.165 | 1.196 |
| 2 stages (trained 1-2) | 30 | 1.084 | 1.063 | 1.048 |
| 3 stages | 30 | 1.134 | 1.116 | 1.178 |

- **More epochs fit the training cells much better** (label-match 50% -> 62%, lost columns 1.00 -> 0.70): the
  one-epoch models were underfit, as suspected in run18.
- **Held out, the gain is small and only inside or near the trained range**: against step05v2s, 0.004-0.023
  better on test_id, 6/9/10 inputs, stack depth 5 and 2 stages; level on val, 7 and 8 inputs; **worse** at
  stack depth 6 (+0.008), 10 and 12 devices per side (+0.009, +0.012) and 3 stages (+0.044, 30 cells), with the
  first greedy failures at 10-11 per side. The fit to training cells does not carry to the far sets.
- For comparison, two distillation rounds (step05v2s_d2, 2 h in total on top of step05v2s) reach a similar
  training-cell fit and better held-out greedy on most sets (e.g. ood6 1.034, ooddev12 1.123) but the same
  3-stage regression (1.150).

Per-step regret of step05v3s_e2, greedy, same 5,000 cells (`out/regret/greedy_step05v3s_e2.json`): error rate
start 10.5%, gate 2.2%, sd 2.2%, break 15.3% (930 of 6,064 break steps); share of lost columns start 0.149 /
gate 0.286 / sd 0.296 / break 0.270. The second epoch lowers every rate (one epoch: 15.5% / 3.25% / 2.65% /
18.4%); what remains is spread over the continuing steps and the restarts, with no single step to target.

### step05v3s_e2 with fewest-column selection (`CELLGYM_STATE=v3 bash cellgym/llm/run12_2026_11_24.sh step05v3s_e2=...`, 95 min)

T = 0.7, area / Euler area, pass 100% on every set for both models. Trained up to -> tested, step05v2s ->
step05v3s_e2:

| tested on | cells | best-of-8 fewcol | best-of-32 fewcol |
|---|---|---|---|
| val (in distribution) | 15 | 0.993 -> 1.009 | 0.987 -> 1.004 |
| test_id (in distribution) | 25 | 0.997 -> 0.994 | 0.987 -> 0.986 |
| 6 inputs (trained <= 5) | 167 | 0.998 -> 0.997 | 0.985 -> 0.986 |
| 7 inputs | 205 | 0.997 -> 0.992 | 0.984 -> 0.984 |
| 8 inputs | 120 | 1.007 -> 0.999 | 0.994 -> 0.992 |
| 9 inputs | 200 | 1.003 -> 1.001 | 0.992 -> 0.991 |
| 10 inputs | 145 | 1.005 -> 1.002 | 0.995 -> 0.995 |
| stack depth 5 (trained <= 4) | 75 | 1.021 -> 1.002 | 0.995 -> 0.983 |
| stack depth 6 | 174 | 1.016 -> 1.001 | 0.993 -> 0.990 |
| 10 devices per side (trained <= 9) | 87 | 1.035 -> 1.010 | 0.996 -> 0.996 |
| 11 per side | 19 | 1.041 -> 1.026 | 1.011 -> 0.998 |
| 12 per side | 15 | 1.051 -> 1.027 | 1.003 -> 1.003 |

- **At 32 samples the two models are level** (within 0.003 on nine of twelve sets; stack depth 5 and 11 per
  side 0.012-0.013 better, val 0.017 worse on 15 cells). The deployment result does not change.
- **At 8 samples step05v3s_e2 is better on the far sets**: 0.015-0.025 at stack depth 5-6 and 10-12 devices
  per side, 0.001-0.008 on the input-count sets. It reaches with 8 samples roughly what step05v2s needs 16 for.
- **Not measured for step05v3s_e2**: the T = 0.7 single-shot mean, and the stage probes with selection (run14).
  Greedy on 3 stages was worse (1.178 against 1.134), so run14 has to be run before this model replaces
  step05v2s. One seed.

## Ground-truth audit of the deployed layouts (2026-11-26, KLayout + Magic + Netgen)

Every pass rate above comes from the fast checker. This is the first audit of **model** layouts against full
ground truth (the M3 audit covered Euler plans and mutants). Toolchain per `env/SETUP.md` in a second WSL
distro (Ubuntu 22.04; see `env/LOCAL.md`): KLayout 0.30.12 with the `sky130A_mr.drc` deck, Magic 8.3.465 full
DRC (excluding only the tapless-cell rules nwell.4, LU.2, LU.3), Netgen 1.5.272 LVS, PDK open_pdks `792ef67`.

`python -m cellgym.llm.gtexport SAMPLES --out DIR --k 32` writes, per cell, the layout the recipe deploys
(fewest-column placements among 32 samples, routed at the area-optimal track count, smallest area that the
fast checker passes); `python -m cellgym.check.audit DIR --cells DIR` runs ground truth on each.

Model step05v2s (trained on <= 5 inputs, stack <= 4, <= 9 per side, 1-2 stages), one layout per cell:

| tested on | layouts | ground-truth clean | fast checker agrees |
|---|---|---|---|
| val, test_id (in distribution) | 40 | 40 | 40 |
| 6-10 inputs | 837 | 837 | 837 |
| stack depth 5-6 | 249 | 249 | 249 |
| 10-12 devices per side | 121 | 121 | 121 |
| adder | 2 | 2 | 2 |
| 2 stages / 3 stages | 30 / 30 | 30 / 30 | 30 / 30 |
| **all** | **1,309** | **1,309** | **1,309** |

- **Every deployed layout is DRC-clean and LVS-correct under the full decks**; no false pass of the fast
  checker in 1,309 layouts. 11 minutes for 1,249 layouts at 12 jobs.
- Not covered: layouts the fast checker rejects (false fails would only cost area, not correctness), the
  14-24-per-side probes, and the other models. Summaries: `bench/results/gt_audit_2026_11_26/`.

## step05v3s_e2: stage probes with selection and the T = 0.7 mean (2026-11-26, run14 base + run17 at T = 0.7, `CELLGYM_STATE=v3`)

Closes the two gaps left in the step05v3s_e2 section. Trained up to 2 stages -> tested, area / Euler area,
step05v2s -> step05v3s_e2 (30 cells per probe, pass@k 100% everywhere):

| tested on | mean, k = 4 | best-of-8 fewcol | best-of-32 fewcol |
|---|---|---|---|
| 2 stages (trained) | 1.100 -> 1.083 | 1.014 -> 1.015 | 1.005 -> 0.995 |
| 3 stages (unseen) | 1.173 -> 1.172 | 1.062 -> 1.038 | 1.017 -> 1.014 |

T = 0.7 single-shot mean on the single-stage sets (k = 8 samples), step05v2s -> step05v3s_e2: val 1.079 ->
1.072; test_id 1.059 -> 1.031; 6 inputs 1.082 -> 1.054; 7 inputs 1.069 -> 1.065; 8 inputs 1.062 -> 1.050;
9 inputs 1.070 -> 1.066; 10 inputs 1.056 -> 1.043; stack 5 1.121 -> 1.130; stack 6 1.107 -> 1.107; 10 per
side 1.139 -> 1.127; 11 per side 1.176 -> 1.156; 12 per side 1.192 -> 1.237 (15 cells). Per-sample pass
99.8-100% (three `cap` samples in 8,000); on 3 stages 1-3 samples per 240-960 fail in routing, pass@k 100%.

- **The greedy 3-stage regression does not show up in sampling**: with selection step05v3s_e2 is level with
  or better than step05v2s on both stage probes at every k measured.
- The sampled mean improves by 0.004-0.028 on nine of twelve single-stage sets, is level at stack depth 6 and
  worse at stack depth 5 (+0.009) and 12 per side (+0.045, 15 cells).
- **Summary of step05v3s_e2 against step05v2s (one seed against one seed): level at best-of-32 everywhere,
  better at best-of-8 on the far sets and on 3 stages, slightly better single-shot mean inside and near the
  trained range.** It is the candidate for the release model; a second seed and the ground-truth audit of its
  layouts are still needed.

## Large probes at k = 32 against a lower bound on columns (run21, 2026-11-26, `run21_2026_11_26.sh`)

The 14-24-per-side probes have no Euler reference: the Euler search does not finish on any of them (20 s
limit, run10), and the exact break search of `regret.Solver` does not finish on the 14-per-side cells in 60 s
either. They had only been sampled at k = 4 and reported as pass rates. Two additions:

- `regret.break_lower_bound`: a search-free floor on diffusion breaks (each row's diffusion graph needs at
  least max(1, odd nets / 2) trails per connected component; a placement with b breaks gives b + 1). It
  ignores that both rows share one gate order, so it is loose; on 300 training cells it never exceeds the
  exact minimum and equals it on more than half.
- `python -m cellgym.llm.bound SAMPLES --k K`: columns of the fewest-column sample (2 x devices per side + 1 +
  breaks) over the bound's columns.

Trained on <= 5 inputs, <= 9 devices per side, stack <= 4 -> tested on the probes; T = 0.7; fewest-column
selection routed at the area-optimal track count. Pass@k (fast checker) is 100% on all four probes for both
models at k = 8 and k = 32, and every routed fewest-column placement passes.

Mean columns / bound columns (cells provably column-minimal), step05v2s | step05v3s_e2:

| tested on | cells | k = 4 | k = 8 | k = 32 |
|---|---|---|---|---|
| 8 inputs, 14 per side | 20 | 1.084 (1) \| 1.065 (2) | 1.074 (1) \| 1.059 (2) | 1.045 (3) \| 1.041 (3) |
| 10 inputs, 16 per side | 20 | 1.039 (4) \| 1.061 (3) | 1.030 (5) \| 1.048 (4) | 1.024 (5) \| 1.024 (6) |
| 12 inputs, 20 per side (stack 5) | 20 | 1.084 (2) \| 1.071 (4) | 1.061 (2) \| 1.044 (7) | 1.032 (3) \| 1.024 (10) |
| 16 inputs, 24 per side (stack 5) | 10 | 1.075 (1) \| 1.069 (1) | 1.049 (1) \| 1.069 (1) | 1.030 (2) \| 1.028 (2) |

- **At up to 16 inputs and 24 devices per side (trained on 5 and 9), 32 samples give a placement within
  2.4-4.5% of a floor on the column count, with every cell routed and passing.** Since the floor is loose, the
  distance to the true minimum is smaller; on 13-21 of 70 cells the placement is provably column-minimal.
- More samples keep paying here: k = 4 -> 32 halves the gap (step05v2s 1.04-1.08 -> 1.02-1.05).
- Sampling cost: 681 s for 70 cells x 32 placements on the 3090 (about 0.3 s per placement, 10 s per cell).
- The two models are level at k = 32; one seed each, 10-20 cells per probe.
- Not measured: area against any reference (columns only; area followed columns with r = 0.93 on the
  referenced sets), and ground truth on these layouts (audit below, when run).

### Audit extended: large probes and step05v3s_e2 (same day)

| model | tested on | layouts | ground-truth clean | fast checker agrees |
|---|---|---|---|---|
| step05v2s | 8-16 inputs at 14-24 per side (run21, k = 32) | 70 | 70 | 70 |
| step05v3s_e2 | val, test_id, 6-10 inputs, stack 5-6, 10-12 per side, adder | 1,249 | 1,249 | 1,249 |
| step05v3s_e2 | 2 stages / 3 stages | 30 / 30 | 30 / 30 | 30 / 30 |
| step05v3s_e2 | 8-16 inputs at 14-24 per side | 70 | 70 | 70 |

With the table above: **2,758 deployed layouts from two models, all clean under KLayout DRC, Magic DRC and
Netgen LVS, including every cell at 14-24 devices per side.** No disagreement with the fast checker.

## Second seed of the 2-epoch state-v3 model (step05v3s_e2_s2, 2026-11-26/27)

`TAG=step05v3s_e2_s2 EPOCHS=2 SEED=2 bash cellgym/llm/run20_2026_11_26.sh`, then run14 base and run21 with
`CELLGYM_STATE=v3` (training 3 h 29 min, everything 6 h 38 min on the 3090). Same data and recipe as
step05v3s_e2; trained on <= 5 inputs, <= 9 devices per side, stack <= 4, 1-2 stages, 1 output. Area / Euler
area at the area-optimal track count, cells are seed 1 / seed 2. Pass@k is 100% on every row for both seeds.

| tested on | cells | greedy | T = 0.7 mean | best-of-8 fewcol | best-of-32 fewcol |
|---|---|---|---|---|---|
| val (in distribution) | 15 | 1.057 / 1.081 | 1.072 / 1.086 | 1.009 / 1.009 | 1.004 / 0.989 |
| test_id (in distribution) | 25 | 1.016 / 1.027 | 1.031 / 1.040 | 0.994 / 0.991 | 0.986 / 0.986 |
| 6 inputs (trained <= 5) | 167 | 1.046 / 1.044 | 1.054 / 1.064 | 0.997 / 0.992 | 0.986 / 0.985 |
| 7 inputs | 205 | 1.039 / 1.036 | 1.065 / 1.062 | 0.992 / 0.991 | 0.984 / 0.983 |
| 8 inputs | 120 | 1.040 / 1.045 | 1.050 / 1.049 | 0.999 / 0.997 | 0.992 / 0.990 |
| 9 inputs | 200 | 1.053 / 1.045 | 1.066 / 1.065 | 1.001 / 0.999 | 0.991 / 0.990 |
| 10 inputs | 145 | 1.029 / 1.031 | 1.043 / 1.045 | 1.002 / 0.998 | 0.995 / 0.993 |
| stack depth 5 (trained <= 4) | 75 | 1.088 / 1.080 | 1.130 / 1.113 | 1.002 / 1.001 | 0.983 / 0.979 |
| stack depth 6 | 174 | 1.086 / 1.072 | 1.107 / 1.105 | 1.001 / 1.001 | 0.990 / 0.984 |
| 10 devices per side (trained <= 9) | 87 | 1.124 / 1.126 | 1.127 / 1.137 | 1.010 / 1.010 | 0.996 / 0.991 |
| 11 per side | 19 | 1.109 / 1.186 | 1.156 / 1.172 | 1.026 / 1.030 | 0.998 / 1.001 |
| 12 per side | 15 | 1.196 / 1.154 | 1.237 / 1.204 | 1.027 / 1.034 | 1.003 / 0.997 |
| 2 stages (trained 1-2) | 30 | 1.048 / 1.088 | 1.080 / 1.092 | 1.015 / 1.004 | 0.995 / 1.001 |
| 3 stages | 30 | 1.178 / 1.171 | 1.176 / 1.168 | 1.038 / 1.028 | 1.014 / 1.012 |

Greedy pass rate: seed 1 99.5% at 9 inputs, 98.9% at 10 per side, 94.7% at 11 per side (one cell each hit the
step cap), 100% elsewhere; seed 2 100% everywhere. Per-sample pass at T = 0.7 is 99.8-100% on single-stage
sets for both seeds; on 3 stages 99.1% / 97.7% at k = 32 (no-routing), 2 stages 100% / 100%.

Large probes at k = 32 (run21), mean columns / bound columns (cells provably column-minimal), pass 100%:

| tested on | cells | seed 1 | seed 2 |
|---|---|---|---|
| 8 inputs, 14 per side | 20 | 1.041 (3) | 1.041 (3) |
| 10 inputs, 16 per side | 20 | 1.024 (6) | 1.024 (6) |
| 12 inputs, 20 per side (stack 5) | 20 | 1.024 (10) | 1.028 (7) |
| 16 inputs, 24 per side (stack 5) | 10 | 1.028 (2) | 1.026 (2) |

Greedy on 5,000 training cells: label column count reached on 61.9% / 59.9%, mean 0.70 / 0.76 extra columns.

- **The deployment figure reproduces across seeds**: best-of-32 with fewest-column selection differs by at
  most 0.006 on every set with 75 cells or more, and by at most 0.015 on the 15-30-cell sets. Both seeds are
  at 0.98-1.00 of Euler area (to two decimals) on every set except 3 stages (1.012-1.014).
- Best-of-8 reproduces to 0.005 on sets with 75 cells or more; the 3-stage and 2-stage figures move by 0.010.
- Single-shot figures (greedy, T = 0.7 mean) move by up to 0.02 on large sets and 0.01-0.08 on the 15-30-cell
  sets (11 per side greedy 1.109 / 1.186), so differences of that size between models on those sets are
  within seed variation.
- Not measured: a third seed; seed variation of the corpus build (both seeds train on the same data).

Ground-truth audit of seed 2's deployed layouts (2026-11-27, same tools and exclusions as the audit sections
above): 1,249 single-stage + 60 stage-probe + 70 large-probe layouts, **1,379 of 1,379 clean** under KLayout
DRC, Magic DRC and Netgen LVS, fast checker in agreement on all. With the earlier audits: 4,137 deployed
layouts from three models (step05v2s, step05v3s_e2 seeds 1 and 2), all clean.

## Column counts against the exact minimum (step05v3s_e2, 2026-11-27, `python -m cellgym.llm.bound --exact 60`)

`python -m cellgym.llm.bound out/llm/k32/step05v3s_e2/samples.jsonl --k 32 --exact 60 --jobs 8`
(`out/bound/step05v3s_e2_k32.txt`, 25 min while an audit shared the CPU). `regret.Solver` gives the fewest
diffusion breaks any placement of the cell can have (both rows sharing one gate order), so
columns = 2 x devices per side + 1 + breaks is minimal exactly when breaks are. One process per cell, 60 s and
3 GB each. Model: step05v3s_e2 seed 1, fewest-column sample among 32 at T = 0.7; trained on <= 5 inputs,
<= 9 per side, stack <= 4, 1-2 stages.

| tested on | cells | solved exactly | model at the minimum | mean breaks, model / minimum |
|---|---|---|---|---|
| val (in distribution) | 15 | 15 | 15 | 0.27 / 0.27 |
| test_id (in distribution) | 25 | 25 | 25 | 0.32 / 0.32 |
| 6 inputs (trained <= 5) | 167 | 167 | 167 | 0.51 / 0.51 |
| 7 inputs | 205 | 205 | 200 | 0.68 / 0.66 |
| 8 inputs | 120 | 120 | 113 | 0.72 / 0.66 |
| 9 inputs | 200 | 200 | 184 | 0.80 / 0.71 |
| 10 inputs | 145 | 145 | 137 | 0.81 / 0.76 |
| stack depth 5 (trained <= 4) | 75 | 75 | 73 | 0.77 / 0.75 |
| stack depth 6 | 174 | 174 | 164 | 0.66 / 0.60 |
| 10 devices per side (trained <= 9) | 87 | 87 | 80 | 0.62 / 0.54 |
| 11 per side | 19 | 19 | 17 | 0.53 / 0.42 |
| 12 per side | 15 | 0 | - | 0.60 / - |
| adder | 2 | 2 | 2 | 0 / 0 |

- **On 1,177 of the 1,234 cells the solver finishes (95.4%), the deployed placement has the minimum possible
  number of columns**; every cell where it does not is one break (one column pair) or more above. In
  distribution and at 6 inputs it is 207 of 207; the worst set is 11 per side (17 of 19) and 9 inputs (92%).
- This is why area sits at parity with the Euler baseline: on these sets the baseline is itself at or near
  the column minimum, so there is no column to win. What is left for area is routing (track count), which is
  not learned.
- The search-free lower bound of run21 is tight on 766 of the 1,234 solved cells (62%), so the 2.4-4.5% gap
  to that bound on the large probes overstates the distance to the minimum.
- Not measured: 12 per side (0 of 15 solved in 60 s, with the audit sharing the CPU) and the 14-24-per-side
  probes (no exact minimum); seed 2; k = 8; whether the cells not at the minimum are ones where Euler is.

## `reproduce.sh` run end to end from a clean clone (2026-11-27)

`git clone` of `m4-benchmark` into `~/lg-repro` (Linux filesystem, nothing copied from the working `out/`),
then `bash cellgym/llm/reproduce.sh 1`. The first attempt stopped at step 3 because `out/llm` did not exist
(fixed in the script); the rerun reused the corpora already built and finished in 6 h 45 min (01:24-08:09).

- Corpora and step examples are deterministic: `out/synth5/plans.jsonl`, `out/synth2s/plans.jsonl` and
  `out/llm/data_v3s/step_train.jsonl` are byte-identical (md5) to the ones the reported models trained on.
- Training is not bit-reproducible on the GPU, so this is a third model with seed 1's settings. Trained on
  <= 5 inputs, <= 9 per side, stack <= 4, 1-2 stages, 1 output. Area / Euler area, best-of-32 fewcol,
  reported seed 1 -> rerun:

| tested on | cells | pass@32 | reported -> rerun |
|---|---|---|---|
| val / test_id (in distribution) | 15 / 25 | 100 / 100 | 1.004 -> 0.989 / 0.986 -> 0.988 |
| 6 / 7 / 8 / 9 / 10 inputs | 167 / 205 / 120 / 200 / 145 | 100 each | 0.986 -> 0.988 / 0.984 -> 0.985 / 0.992 -> 0.991 / 0.991 -> 0.991 / 0.995 -> 0.995 |
| stack depth 5 / 6 | 75 / 174 | 100 / 100 | 0.983 -> 0.982 / 0.990 -> 0.986 |
| 10 / 11 / 12 per side | 87 / 19 / 15 | 100 each | 0.996 -> 0.995 / 0.998 -> 1.002 / 1.003 -> 1.000 |
| 2 stages / 3 stages | 30 / 30 | 100 / **96.7** | 0.995 -> 1.002 / 1.014 -> 1.021 |
| 8-16 inputs at 14-24 per side (columns / bound) | 70 | 100 | 1.041, 1.024, 1.024, 1.028 -> 1.041, 1.026, 1.024, 1.020 |

- **The script reproduces the reported result**: every single-stage set within 0.004 of the reported figure
  except val (15 cells, 0.015); greedy label-match 61.3% (reported 61.9%).
- **One 3-stage cell of 30 has no passing layout in the rerun** (none of its fewest-column placements routes),
  so 3-stage pass@32 with fewest-column selection is 100% / 100% / 96.7% over the three models. The selection
  rule has no fallback to the next column count; that is a recipe gap, not measured further here.
- Greedy pass in the rerun: 99.5% at 7 and 9 inputs, 97.7% at 10 per side, 94.7% at 11 per side, 100% elsewhere.
- Not done for the rerun: the ground-truth audit of its exported layouts (exported to `~/lg-repro/out/gtaudit`).

## A search-free classical placer as the scalable reference (2026-11-27, `cellgym.llm.classical`)

Question: the Euler search stops at 14 devices per side, so is that where the model has the field to itself?
`cellgym/llm/classical.py` is a randomised greedy placer on the same state machine (take a gate that continues
both rows, preferring one whose next state can also continue; otherwise break and restart on odd-degree nets).
No learning, no search, no memo; 1,000 tries take 0.2-0.8 s per cell on the test sets and 1.3-3.0 s at 14-24
per side, on one CPU core. Model: step05v3s_e2 seed 1 (trained on <= 5 inputs, <= 9 per side, stack <= 4,
1-2 stages). Mean diffusion breaks per cell (columns = 2 x devices per side + 1 + breaks); every placement
counted, routed or not.

One placement:

| tested on | cells | model greedy | model T = 0.7 | classical, one try |
|---|---|---|---|---|
| val / test_id (in distribution) | 15 / 25 | 0.73 / 0.48 | 0.87 / 0.67 | 0.93 / 0.92 |
| 6 / 7 / 8 / 9 / 10 inputs | 167 / 205 / 120 / 200 / 145 | 1.04 / 1.22 / 1.25 / 1.61 / 1.28 | 1.22 / 1.49 / 1.33 / 1.75 / 1.45 | 1.54 / 1.72 / 1.42 / 1.79 / 1.62 |
| stack depth 5 / 6 | 75 / 174 | 1.83 / 1.67 | 2.14 / 1.90 | 2.08 / 1.93 |
| 10 / 11 / 12 per side | 87 / 19 / 15 | 2.13 / 1.89 / 3.27 | 2.34 / 2.71 / 3.61 | 2.16 / 2.63 / 3.20 |
| 8 / 10 / 12 / 16 inputs at 14 / 16 / 20 / 24 per side | 20 / 20 / 20 / 10 | not run | 4.94 / 5.61 / 8.89 / 12.19 | 3.45 / 3.15 / 3.45 / 5.70 |

Best of N (model: fewest-column sample of 32 at T = 0.7), and cells where the model has fewer / the same / more
breaks than classical best of 1,000:

| tested on | cells | model best of 32 | classical best of 32 | classical best of 1,000 | model fewer / same / more |
|---|---|---|---|---|---|
| val | 15 | 0.27 | 0.27 | 0.27 | 0 / 15 / 0 |
| test_id | 25 | 0.32 | 0.32 | 0.32 | 0 / 25 / 0 |
| 6 inputs | 167 | 0.51 | 0.51 | 0.51 | 0 / 167 / 0 |
| 7 inputs | 205 | 0.68 | 0.67 | 0.67 | 0 / 203 / 2 |
| 8 inputs | 120 | 0.72 | 0.67 | 0.67 | 0 / 114 / 6 |
| 9 inputs | 200 | 0.80 | 0.72 | 0.71 | 0 / 185 / 15 |
| 10 inputs | 145 | 0.81 | 0.77 | 0.77 | 0 / 138 / 7 |
| stack depth 5 | 75 | 0.77 | 0.76 | 0.75 | 0 / 73 / 2 |
| stack depth 6 | 174 | 0.66 | 0.70 | 0.68 | 7 / 161 / 6 |
| 10 per side | 87 | 0.62 | 0.60 | 0.56 | 1 / 80 / 6 |
| 11 per side | 19 | 0.53 | 0.42 | 0.42 | 0 / 17 / 2 |
| 12 per side | 15 | 0.60 | 0.67 | 0.47 | 0 / 13 / 2 |
| 8 inputs, 14 per side | 20 | 1.30 | 1.05 | 0.95 | 0 / 13 / 7 |
| 10 inputs, 16 per side | 20 | 0.80 | 0.80 | 0.75 | 0 / 19 / 1 |
| 12 inputs, 20 per side | 20 | 1.75 | 1.45 | 1.25 | 0 / 13 / 7 |
| 16 inputs, 24 per side | 10 | 1.80 | 1.50 | 1.50 | 2 / 5 / 3 |

- **The classical placer is at least as good as the model at equal sample count on every set but stack depth 6
  and 12 per side, and better with 1,000 tries, which cost it less than one model sample.** Over the 1,319
  cells the model has fewer breaks on 10 and more on 66. Against the exact minimum (known on 1,234 cells),
  classical best of 1,000 is within 0.02 mean breaks on every set but stack depth 6 (0.68 against 0.60), so it
  is not exact either; stack depth 6 is the one set where the model (0.66) is closer.
- **One placement: the model is better inside and near its training limits and worse far outside them.**
  Greedy beats one classical try by 0.2-0.5 breaks in distribution and at 6-7 inputs, is level at 9 inputs and
  10-12 per side, and at 14-24 per side a model sample has 1.4-2.6 times the breaks of one classical try. So
  the placement skill the model learned does not extend to where the Euler search stops; best-of-32 hides that.
- Consequence for the claims: "keeps working where the search stops" is true but not a contribution, since a
  100-line heuristic does the same faster. No measured regime has the model ahead of a classical method on
  columns.
- Not measured: area and routability of the classical placements (breaks only; they go through the same
  router, not run here); the classical placer against the model at more than 24 per side; rule "plain".

### The classical placer at 32-64 devices per side (same day, no model run)

New probes in `out/probe2` (`python -m cellgym.llm.probe --out out/probe2 --spec 16:32:6 20:48:7 24:64:8
--count 10`, and `--stages 4 --per-side 20:28 --outputs 1:2 --max-primary 8`; 10 cells each; 6- and 8-stage
sets did not build within 15 min each). `python -m cellgym.llm.classical none --extra ... --tries 1 32 1000
--secs 10`. Mean breaks; the floor is `regret.break_lower_bound`, which is loose.

| probe | cells | floor | one try | best of 32 | best of 1,000 | columns / floor columns at 1,000 | s per cell for 1,000 |
|---|---|---|---|---|---|---|---|
| 16 inputs, 32 per side, stack 6 | 10 | 0.30 | 10.5 | 3.4 | 1.9 | 1.025 | 14 |
| 20 inputs, 48 per side, stack 7 | 10 | 0.40 | 14.5 | 3.5 | 2.0 | 1.016 | 44 |
| 24 inputs, 64 per side, stack 8 | 10 | 0.00 | 24.6 | 8.1 | 4.1 | 1.032 | 144 |
| 4 stages, 20-21 per side | 10 | 1.50 | 6.5 | 3.5 | 2.9 | 1.033 | 5 |

- The heuristic does not fall apart in relative terms: best of 1,000 stays within 1.6-3.3% of the floor on
  columns from 14 to 64 per side (14-24 per side: 1.02-1.03 above). In absolute terms it leaves 1.4-4.1
  breaks per cell above the floor, it reaches the floor on 0-2 cells of 10, and a further 10 s of tries does
  not improve it.
- So the room for anything better than this heuristic at these sizes is at most 1.6-3.3% of cell width, less
  if the floor is not attainable (unknown: no exact minimum at these sizes).
- Not measured: the model on these probes; stacks of 6-8 are far outside training and unrealistic for cells,
  and only the 4-stage set stays at stack <= 4.

## Training past the Euler search on classical-placer labels (step05big, run22, 2026-11-27/28, `run22_2026_11_27.sh`)

Question: does a model trained at the sizes where the Euler search stops beat the classical placer there at
equal budget?

- Corpus `out/synthbig` (`cellgym/llm/bigcorpus.py`, 66 min at 8 jobs): 8,000 cells, 15,787 placements.
  5,000 single-stage cells at 10-32 devices per side (stack 4-6), 1,500 each of 3- and 4-stage cells (12-28
  per side, 1-2 outputs). Labels are the classical placer's best of 1,000 tries (up to 2 placements per cell),
  so they are heuristic, not minimal: mean 1.45 breaks, 0.85 above the floor, 2,875 cells at the floor.
  Devices per side are not uniform: 195-855 cells per value up to 20, 214-251 per value from 21 to 32.
  All probe and test-set cells excluded by id.
- Model `out/llm/step05big`: continues `step05v3s_e2` for 1 epoch on synth5 + synth2s + synthbig (1,269,778
  step examples, 3,834 steps, lr 5e-5, seed 1, state v3; 4 h 33 min, val loss 0.040 -> 0.031). The GPU was at
  23.5 of 24 GB during training (shared with a 6.3 GB process that is not ours); cap this next time.
- Trained on: <= 16 inputs, <= 32 per side, stack <= 6, 1-4 stages, 1-2 outputs.
  Tested on: unseen cells at 14-24 per side (inside), at 32 per side with stack 6 and at 4 stages (at the
  edge of training: 241 training cells at 32 per side), and at 48 / 64 per side with stack 7 / 8 (outside).
  Mean diffusion breaks per cell; placements only, nothing routed.

One placement (model greedy; classical one try, which varies between runs, both runs shown):

| tested on | cells | step05big greedy | classical, one try |
|---|---|---|---|
| 8 inputs, 14 per side | 20 | 2.90 | 4.05 / 3.65 |
| 10 inputs, 16 per side | 20 | 3.85 | 3.45 / 3.45 |
| 12 inputs, 20 per side | 20 | 3.80 | 4.05 / 4.00 |
| 16 inputs, 24 per side | 10 | 2.60 | 5.50 / 5.40 |
| 4 stages, 20-21 per side | 10 | 6.00 | 6.40 / 6.60 |
| 16 inputs, 32 per side, stack 6 | 10 | 13.10 | 9.40 / 9.50 |
| 20 inputs, 48 per side, stack 7 | 10 | 21.90 | 14.80 / 17.80 |
| 24 inputs, 64 per side, stack 8 | 8 of 10 finished | 47.75 | 22.25 (same 8 cells) |

Best of N (model: fewest breaks among 32 samples at T = 0.7), and cells where the model has fewer / the same /
more breaks than classical best of 1,000:

| tested on | cells | step05v3s_e2 best of 32 | step05big best of 32 | classical best of 32 | classical best of 1,000 | step05big fewer / same / more |
|---|---|---|---|---|---|---|
| 8 inputs, 14 per side | 20 | 1.30 | 0.95 | 1.10 | 0.95 | 0 / 20 / 0 |
| 10 inputs, 16 per side | 20 | 0.80 | 0.80 | 0.85 | 0.75 | 0 / 19 / 1 |
| 12 inputs, 20 per side | 20 | 1.75 | 1.30 | 1.35 | 1.25 | 0 / 19 / 1 |
| 16 inputs, 24 per side | 10 | 1.80 | 1.50 | 1.60 | 1.50 | 1 / 8 / 1 |
| 4 stages, 20-21 per side | 10 | not run | 3.40 | 3.70 | 2.90 | 0 / 6 / 4 |
| 16 inputs, 32 per side, stack 6 | 10 | not run | 4.00 | 3.10 | 1.90 | 0 / 0 / 10 |
| 20 inputs, 48 per side, stack 7 | 10 | not run | 5.60 | 2.80 | 2.00 | 0 / 1 / 9 |
| 24 inputs, 64 per side, stack 8 | 10 | not run | 15.40 | 8.60 | 4.20 | 0 / 0 / 10 |

Columns over the floor's columns, step05big best of 32: 1.029 / 1.024 / 1.013 / 1.022 at 14-24 per side
(step05v3s_e2: 1.041 / 1.024 / 1.024 / 1.028), 1.044 at 4 stages, 1.057 / 1.053 / 1.119 at 32 / 48 / 64 per
side. Samples that hit the token cap: 1 of 320 at 32 and at 48 per side, 11 of 320 at 64 per side (2 of 10
greedy); every other sample is a complete placement.

- **Training at scale fixed the model at 14-24 per side.** With 32 samples it now equals the classical
  placer's best of 1,000 on 66 of 70 cells (1 fewer, 3 more), where the release model was behind on 18.
  At equal sample count (32) it is 0.05-0.15 breaks ahead of the classical placer on all four sets and 0.3
  ahead at 4 stages; the classical placer's own run-to-run difference at 32 tries is 0.0-0.2 on these sets,
  so this is level, not a win.
- **It does not beat the heuristic anywhere.** It has fewer breaks than classical best of 1,000 on 1 of 110
  cells. From 32 per side up it is behind at every budget: 0.9 breaks at 32 per side, 2.8 at 48, 6.8 at 64
  (best of 32 against best of 32), and one sample has 1.2-2.1 times the breaks of one classical try. 32 per
  side is inside the training range on paper but thinly covered (241 cells, and stack 6 with 16 inputs).
- **Cost is not close.** 32 model samples for the 110 cells took 57 min on the GPU; 1,000 classical tries take
  1-4 s per cell up to 24 per side and 11 / 36 / 132 s at 32 / 48 / 64 per side on one CPU core.
- Reading: the model learned to imitate the heuristic about as well as the heuristic performs, inside the
  sizes it saw densely, and it does not extrapolate in size (same as the release model, one size class up).
  Imitating best-of-1,000 labels cannot be expected to pass best of 1,000; passing it needs labels better
  than the heuristic (the model's own best samples, or a search seeded by them) or a search-time use of the
  model. Not done.
- Not measured: step05big on the standard test sets (regression against step05v3s_e2 unknown; it is not a
  release candidate); routing, area and pass rate of any of these placements; a second seed; training from the
  base model instead of continuing; the classical placer is not reproducible run to run (its tie-breaking
  follows hash order), which is why two one-try columns are shown; cells per set are 10-20.
- Results: `bench/results/scale_2026_11_28/`.

## The model inside the classical placer (hybrid, run23, 2026-11-28, `run23_2026_11_28.sh`)

Question: does the model add anything on top of the classical rule? `cellgym/llm/hybrid.py`: the rule of
`classical.Greedy` (smart) makes the shortlist at every step and step05big samples from it at T = 0.7 in
place of the uniform pick; a shortlist of one is taken without a model call (6 model calls per placement at
14-24 per side, 12-14 at 32-48 per side and 4 stages, 25 at 64 per side). No training. Control: uniform pick
through the same code path (it reproduces the classical placer: best of 32 within 0.1 of `classical.py` on
14-24 per side). 128 placements per cell, all 14,080 complete.

Model trained on <= 32 per side, stack <= 6, 1-4 stages (step05big) -> tested on the run22 probes: 14-24 per
side and 4 stages inside, 32 per side at the edge, 48 and 64 per side outside. Mean breaks per cell; classical
columns show the range over the runs made (control and two `classical.py` runs).

| tested on | cells | hybrid 1 / 8 / 32 / 128 | classical 1 / 8 (control) | classical 32 | classical 128 | classical 1,000 | hybrid 128 fewer / same / more than classical 1,000 |
|---|---|---|---|---|---|---|---|
| 8 inputs, 14 per side | 20 | 2.60 / 1.25 / 1.00 / 0.95 | 3.15 / 1.75 | 1.10-1.20 | 0.95-1.00 | 0.95 | 0 / 20 / 0 |
| 10 inputs, 16 per side | 20 | 2.75 / 0.95 / 0.75 / 0.75 | 3.45 / 1.45 | 0.80-0.95 | 0.75 | 0.75 | 0 / 20 / 0 |
| 12 inputs, 20 per side | 20 | 3.40 / 1.40 / 1.25 / 1.25 | 4.80 / 1.80 | 1.25-1.35 | 1.25-1.35 | 1.25 | 0 / 20 / 0 |
| 16 inputs, 24 per side | 10 | 4.30 / 1.60 / 1.50 / 1.50 | 4.00 / 2.00 | 1.50-1.80 | 1.50 | 1.50 | 0 / 10 / 0 |
| 4 stages, 20-21 per side | 10 | 6.00 / 4.10 / 3.40 / 3.00 | 6.80 / 4.60 | 3.50-4.10 | 3.00-3.30 | 2.90 | 0 / 9 / 1 |
| 16 inputs, 32 per side, stack 6 | 10 | 8.80 / 3.80 / 1.90 / 1.90 | 7.60 / 4.00 | 3.10-3.30 | 2.60-2.70 | 1.90-2.10 | 1 / 8 / 1 |
| 20 inputs, 48 per side, stack 7 | 10 | 7.20 / 2.60 / 2.10 / 2.10 | 10.50 / 6.90 | 2.70-3.90 | 2.20-2.90 | 1.90-2.00 | 0 / 9 / 1 |
| 24 inputs, 64 per side, stack 8 | 10 | 20.60 / 8.80 / 5.60 / 3.50 | 26.40 / 13.60 | 8.60-9.10 | 5.80-7.30 | 4.00-4.20 | 5 / 3 / 2 |

- **At equal tries the hybrid is ahead of the classical placer on every set from 8 tries up**, and the margin
  grows with size: at 32 tries 0.0-0.2 breaks at 14-24 per side, 1.2-1.4 at 32 per side, 0.6-1.8 at 48, 3.0-3.5
  at 64. This is the first measured regime with the model ahead of the classical method on columns, and it
  holds outside the training sizes (48 and 64 per side), where the model alone was 2.8-6.8 behind (run22).
  One placement is level or ahead on 6 of 8 sets, behind at 24 and 32 per side (10 cells each).
- **About 30 times fewer tries for the same result up to 48 per side.** Hybrid best of 32 equals classical best
  of 1,000 within 0.05 at 14-24 per side and within the classical run-to-run range at 32 and 48 per side.
- **It does not go below the classical placer's best of 1,000, except possibly at 64 per side.** Over the 110
  cells hybrid best of 128 has fewer breaks on 6, the same on 99, more on 5. On the 70 cells at 14-24 per side
  the two agree on every cell, which is what both being at the optimum would look like (unknown: no exact
  minimum there). At 64 per side it is 3.50 against 4.00-4.20 (5 fewer / 3 same / 2 more of 10 cells), and
  still falling from 32 to 128 tries; 10 cells, one model seed.
- **Wall-clock is level, not better.** 128 hybrid placements for the 110 cells: 33 min on the GPU (0.14 s per
  placement, GPU memory capped at half the card, 6.9 GB in use on the card in the trial). 1,000 classical
  tries for the same cells: about 33 min on one CPU core (1-4 s per cell to 24 per side, 12 / 37 / 134 s at
  32 / 48 / 64). Hybrid best of 32 would be about 8 min; per-set hybrid time was not recorded.
- Columns over the floor's columns at hybrid best of 128: 1.012-1.029 at 14-24 per side, 1.035 at 4 stages,
  1.024 / 1.017 / 1.027 at 32 / 48 / 64 per side. 1.9-3.5 breaks above the floor remain at 32-64 per side.
- Not measured: routing, area and pass rate of these placements; the release model (step05v3s_e2) as the
  picker; T other than 0.7 and greedy picks; more than 128 hybrid tries (the 64-per-side curve has not
  flattened); whether the remaining gap to the floor is real; a second seed; more than 10 cells per large set.
- Results: `bench/results/hybrid_2026_11_28/`.

### Routing the hybrid and classical placements (run24, same day, `run24_2026_11_28.sh`, `cellgym/llm/routecmp.py`)

The probes have no Euler area reference, so the sources are compared with each other. Per cell: the
fewest-column placements among the first N tries (up to 4 distinct), each routed at its smallest-area track
count and checked with the fast checker; the cell's area is the smallest passing one. Classical placements
with columns come from the uniform-pick control (`hybrid.py --pick uniform`; 1,000 tries added for all sets
but 64 per side). Area ratios are per cell against hybrid best of 32, on cells every source routes.

| tested on | cells | cells routed and passing: hybrid 32 / 128, classical 32 / 128 / 1,000 | area um^2, hybrid 32 | area / hybrid 32: hybrid 128, classical 32 / 128 / 1,000 | tracks, hybrid 32 / classical 1,000 | channel density |
|---|---|---|---|---|---|---|
| 8 inputs, 14 per side | 20 | 20 / 20, 20 / 20 / 20 | 55.0 | 0.996, 1.014 / 0.992 / 0.990 | 3.9 / 4.15 | 4.8-4.9 |
| 10 inputs, 16 per side | 20 | 20 / 20, 20 / 20 / 20 | 60.1 | 1.000, 1.011 / 0.999 / 0.999 | 3.9 / 4.2 | 4.9 |
| 12 inputs, 20 per side | 20 | 20 / 20, 20 / 20 / 20 | 94.4 | 1.000, 1.003 / 0.997 / 0.997 | 4.65 / 5.05 | 6.0-6.1 |
| 16 inputs, 24 per side | 10 | 10 / 10, 10 / 10 / 10 | 111.5 | 1.000, 1.009 / 1.001 / 1.001 | 4.7 / 4.8 | 6.1-6.2 |
| 4 stages, 20-21 per side | 10 | 10 / 10, 10 / 10 / 10 | 82.4 | 0.999, 1.026 / 1.012 / 1.000 | 4.7 / 5.3 | 5.9-6.5 |
| 16 inputs, 32 per side, stack 6 | 10 | 7 / 9, 9 / 9 / 9 | 172.4 (7 cells) | 0.994, 1.030 / 1.011 / 0.998 | 7.1 / 7.0 | 8.8-9.5 |
| 20 inputs, 48 per side, stack 7 | 10 | 0 / 0, 1 / 3 / 3 | - | - | - | 13.1-13.5 |
| 24 inputs, 64 per side, stack 8 | 10 | 0 / 0, 0 / 0 / not run | - | - | - | 17.2-17.3 |

- **Up to 24 per side and at 4 stages every cell routes and passes for every source** (80 cells), so the break
  counts of run23 are counts of real layouts there.
- **Fewer breaks become smaller area, by a little.** Hybrid best of 32 is 0.3-3.0% smaller than classical best
  of 32 on every set; against classical best of 1,000 it is level (0.990-1.001), as the break counts said.
  At 14 per side classical 1,000 is 1.0% smaller at the same column count (more distinct fewest-column
  candidates to route).
- **From 32 per side the router is the limit, not the placer.** The template allows at most 8 channel tracks
  (`template.MAX_CHANNEL_TRACKS`). Mean channel density of the fewest-column placements is 9 at 32 per side
  (7-9 of 10 cells route), 13 at 48 (0-3 of 10) and 17 at 64 (none). Neither placer looks at density.
  The hybrid's possible gain at 64 per side cannot be turned into a layout with this template.
- At 48 per side the classical placer routes 1-3 cells and the hybrid none; at 32 per side hybrid 32 routes 7
  and the others 9. Small counts, but the hybrid is not better on routability and may be worse.
- Consequence: the earlier "area is a column-count problem, there is no track lever" holds to about 24 per
  side. Past that, channel density decides whether a cell exists at all, and no cheap rule for it is in the
  repo. That is where a learned or searched choice has something to win that the classical placer does not
  already have: lowest density among (near-)fewest-column placements.
- Not measured: KLayout / Magic / Netgen on any of these (fast checker only); selecting by density; a taller
  template; whether single-row cells of 48-64 per side with stacks of 7-8 are worth routing at all.

## Selecting routed candidates by channel density (2026-12-15, `routecmp.py --src name=file:K:dens+S`)

Question (HANDOFF next step 1): from 32 per side the 8-track template decides whether a cell routes; does
choosing which placements to route by `congest.density` help? No new placements: the run23 / run24 pools
(hybrid 128 tries, classical 1,000 tries). Candidates per cell, 4 routed: `fewcol` = fewest columns in file
order (run24); `dens` = fewest columns, lowest density first; `dens+1` / `dens+2` = up to 1 / 2 more breaks
allowed, lowest density first. Fast checker.

| tested on | cells | source | cells routed: fewcol / dens / dens+1 / dens+2 | mean density of candidates | area against hybrid fewcol (cells all route) |
|---|---|---|---|---|---|
| 16 inputs, 24 per side | 10 | hybrid 128 | 10 / 10 / 10 / 10 | 6.1 / 5.6 / 5.2 / 5.2 | 1.000 / 0.993 / 0.999 / 0.999 |
| | | classical 1,000 | 10 / 10 / 10 / 10 | 6.2 / 5.5 / 5.0 / 4.9 | 1.001 / 0.995 / 0.998 / 1.012 |
| 4 stages, 20-21 per side | 10 | hybrid 128 | 10 / 10 / 10 / 10 | 6.0 / 5.6 / 5.2 / 5.1 | 1.000 / 0.991 / 0.989 / 0.989 |
| | | classical 1,000 | 10 / 10 / 10 / 10 | 6.5 / 5.7 / 5.0 / 4.9 | 1.001 / 0.985 / 0.990 / 0.991 |
| 16 inputs, 32 per side | 10 | hybrid 128 | 9 / 9 / 9 / 10 | 9.2 / 9.0 / 7.8 / 7.5 | 1.000 / 1.000 / 0.993 / 0.993 (8 cells) |
| | | classical 1,000 | 9 / 9 / 10 / 10 | 9.2 / 8.8 / 7.7 / 7.3 | 0.998 / 0.992 / 0.999 / 1.001 |
| 20 inputs, 48 per side | 10 | hybrid 128 | 0 / 0 / 2 / 2 | 13.4 / 13.1 / 12.3 / 12.2 | - |
| | | classical 1,000 | 3 / 3 / 3 / 3 | 13.2 / 13.2 / 11.9 / 11.7 | - |

- **A small, free gain, not a fix.** Ordering the fewest-column candidates by density costs nothing and gives
  0.5-1.5% smaller area where everything routes (fewer tracks), and with one or two extra breaks allowed all
  10 cells route at 32 per side (from 9). At 48 per side it moves density from 13 to 12 and 0-3 cells route:
  the pools were not generated with density in mind, so there is little low-density material to select.
- Routing 48 per side and up needs density as an objective of the placement itself (or a taller template),
  not a selection step. Not done.
- Adopted from here on: fewest breaks first, lowest density as the tie-break (labels of `hybriddata.py
  --relabel`).

## A model trained only for the picker role (pick1, pick2, run25, 2026-12-15/16, `run25_2026_12_15.sh`)

Question (the user's): in the hybrid the model is asked only where the rule leaves a choice; does training it
on exactly those steps help? `cellgym/llm/hybriddata.py` replays labelled placements through `fmt.Placer` and
`hybrid.Guide` and keeps a step only if the shortlist there has two or more columns: 5.4 of 40 steps per
placement (13%). Both models continue step05big, lr 5e-5, seed 1, micro-tokens 2048 (14.4 GB on the card).

- **pick1**: the existing synthbig labels (classical best of 1,000, up to 2 per cell), decision steps only.
  81,072 train examples, 2 epochs, 70 min (the full-step run22 was 1.27 M examples, 4 h 33 min). Val loss
  0.201 -> 0.183.
- **pick2**: relabelled (`--relabel 500 --keep 4`): 500 classical tries per cell, up to 4 distinct
  fewest-break placements, lowest channel density first (19.6 winners per cell on average to choose from).
  150,672 train examples, 1 epoch, 65 min. Val loss 0.202 -> 0.180.

Trained on <= 32 per side, 1-4 stages -> tested in the hybrid on the run22 probes. Mean breaks per cell;
step05big | pick1 | pick2 as the picker:

| tested on | cells | one greedy pass | best of 8, T = 0.3 | best of 8, T = 0.7 | best of 32, T = 0.7 | classical 1,000 |
|---|---|---|---|---|---|---|
| 8 inputs, 14 per side | 20 | 2.25 \| 2.25 \| 2.20 | 1.30 \| 1.10 \| 1.15 | 1.25 \| 1.15 \| 1.10 | 1.00 \| 0.95 \| 1.00 | 0.95 |
| 10 inputs, 16 per side | 20 | 2.90 \| 1.75 \| 1.50 | 0.90 \| 0.85 \| 0.85 | 0.95 \| 0.80 \| 0.80 | 0.75 \| 0.75 \| 0.75 | 0.75 |
| 12 inputs, 20 per side | 20 | 3.00 \| 2.95 \| 2.25 | 1.40 \| 1.55 \| 1.45 | 1.40 \| 1.45 \| 1.40 | 1.25 \| 1.30 \| 1.30 | 1.25 |
| 16 inputs, 24 per side | 10 | 2.20 \| 1.90 \| 2.20 | 1.70 \| 1.60 \| 1.60 | 1.60 \| 1.50 \| 1.60 | 1.50 \| 1.50 \| 1.60 | 1.50 |
| 4 stages, 20-21 per side | 10 | 5.30 \| 6.20 \| 5.70 | 3.80 \| 3.60 \| 3.60 | 4.10 \| 3.80 \| 3.50 | 3.40 \| 3.10 \| 3.10 | 2.90 |
| 16 inputs, 32 per side | 10 | 9.00 \| 7.80 \| 5.70 | 3.10 \| 3.90 \| 4.20 | 3.80 \| 2.70 \| 3.20 | 1.90 \| 2.00 \| 2.40 | 1.9-2.1 |
| 20 inputs, 48 per side | 10 | 8.10 \| 4.90 \| 6.30 | 3.00 \| 2.80 \| 3.40 | 2.60 \| 3.40 \| 2.80 | 2.10 \| 2.20 \| 2.20 | 1.9-2.0 |
| 24 inputs, 64 per side | 10 | 23.00 \| 21.60 \| 22.60 | 11.70 \| 8.10 \| 8.30 | 8.80 \| 8.40 \| 9.80 | 5.60 \| 5.40 \| 5.60 | 4.0-4.2 |

- **Training only the decision steps is 4-16 times cheaper and gives a picker that is as good, not better.**
  One greedy pass improves on 5-6 of 8 sets (pick2: 0.0-1.4 breaks at 14-24 per side, 3.3 at 32 per side) and
  gets worse on 4 stages; best of 8 moves by -0.4..+1.1 either way; best of 32 is unchanged (within 0.1 up to
  24 per side). With 10-20 cells per set and one seed none of these differences is established.
- **One pass stays far from the best**: 1.5-2.25 breaks against 0.75-1.5 at 14-24 per side for every picker.
  The decision labels are "what one good random placement happened to do", and val loss stops at 0.18: most
  of what is left is label noise, not model capacity.
- **Density labels did not move density.** Mean channel density of pick2's samples is 4.80 / 4.93 / 6.09 /
  6.09 at 14-24 per side against 4.79 / 4.97 / 6.18 / 6.14 for step05big, and 9.35 against 9.44 at 32 per
  side. Preferring low-density winners among 4 kept labels is too weak a signal.
- Not measured: either picker on the standard test sets; routing of their placements; a second seed; pick1's
  recipe from the base model instead of from step05big (whether the full-step pre-training is needed at all).

## Nested rollout search on the classical rule, with breaks and with density as the objective (2026-12-16, `cellgym/llm/nested.py`)

Not discussed beforehand; tried because pick1 pointed at label quality. No model. Where the rule leaves a
choice, every option is completed twice at random under the same rule, the best complete placement seen so
far is remembered and its move followed (level-1 nested Monte-Carlo search). Same shortlist as the classical
placer and the hybrid, so it shows what the tries are worth when spent as lookahead.

Mean breaks, with completions spent (4 passes); classical flat sampling at 128 / 1,000 tries for comparison:

| tested on | cells | nested, pass 1 | nested, pass 4 | classical 128 | classical 1,000 | hybrid 128 (step05big) | s per cell (4 passes) |
|---|---|---|---|---|---|---|---|
| 8 inputs, 14 per side | 20 | 1.00 (80) | 0.95 (317) | 0.95-1.00 | 0.95 | 0.95 | 0.3 |
| 10 inputs, 16 per side | 20 | 0.80 (138) | 0.75 (542) | 0.75 | 0.75 | 0.75 | 0.7 |
| 12 inputs, 20 per side | 20 | 1.40 (43) | 1.25 (156) | 1.25-1.35 | 1.25 | 1.25 | 0.2 |
| 16 inputs, 24 per side | 10 | 1.70 (51) | 1.50 (198) | 1.50 | 1.50 | 1.50 | 0.2 |
| 4 stages, 20-21 per side | 10 | 3.50 (105) | 3.10 (402) | 3.00-3.30 | 2.90 | 3.00 | 0.9 |
| 16 inputs, 32 per side | 10 | 2.20 (136) | 2.20 (535) | 2.60-2.70 | 1.90-2.10 | 1.90 | 3.8 |
| 20 inputs, 48 per side | 10 | 2.80 (71) | 2.20 (391) | 2.20-2.90 | 1.90-2.00 | 2.10 | 5.1 |
| 24 inputs, 64 per side | 10 | 3.00 (1,197) | 3.00 (4,640) | 5.80-7.30 | 4.00-4.20 | 3.50 | 567 |

- **Four different methods stop at the same break counts up to 48 per side** (flat sampling, the hybrid,
  nested search, and 10 more seconds of flat sampling in the earlier run): 0.95 / 0.75 / 1.25 / 1.50 at 14-24
  per side, about 2 at 32-48. That is the best evidence so far that these are the minima the rule can reach,
  and probably the true minima at 14-24 per side. Nothing is left to win on columns there.
- **Only 64 per side has room**: nested search reaches 3.00 in one pass (1,197 completions, about the time of
  1,000 flat tries) against 4.0-4.2 flat and 3.5 for the hybrid at 128.

With `--objective dens:8` the search first brings `congest.density` to the template's 8 tracks, then breaks.
Routed with `routecmp` (4 candidates, fast checker):

| tested on | cells | breaks / density, breaks objective | breaks / density, density objective | cells routed: breaks obj. / density obj. / hybrid 128 dens+2 |
|---|---|---|---|---|
| 16 inputs, 24 per side | 10 | 1.50 / 6.1 | 1.50 / 5.7 | 10 / 10 / 10 |
| 4 stages | 10 | 3.10 / 6.2 | 2.90 / 5.8 | 10 / 10 / 10 |
| 16 inputs, 32 per side | 10 | 2.20 / 9.0 | 2.60 / 7.6 | 7 / 10 / 10 |
| 20 inputs, 48 per side | 10 | 2.20 / 13.2 | 10.50 / 9.9 | 1 / 2 / 2 |
| 24 inputs, 64 per side (1 pass) | 10 | 3.00 / 17.0 | 12.40 / 12.8 | 0 / 0 / 0 |

- **48 and 64 per side do not fit the 8-track template even when density is the objective.** Density falls
  from 13 to 10 and from 17 to 13 at a cost of 8-9 breaks, and 2 and 0 of 10 cells route. These probes have
  20-24 inputs and stacks of 7-8 in one row; the limit is the template, not the placement.
- Up to 32 per side everything routes with either density-aware method (10 of 10).
- Not measured: more rollouts per option or deeper nesting; the density search with more passes at 64 per
  side; a lower bound on density for these cells; nested search as a label source for a picker.

### Where this leaves the model (2026-12-17)

- Columns: solved by cheap methods up to 48 per side; the model inside the rule reaches the same counts in
  about 30 times fewer tries, at equal wall-clock. A picker trained only for that role costs an hour instead
  of 4.5 and is as good.
- Routability: 100% to 32 per side with a density tie-break; past that the template is the limit.
- What a learned picker could still add is the single pass (2 breaks against 1 at 14-24 per side), and that
  needs labels that say which option is better (rollout values per option, as `nested.py` computes), not
  which option a winner took. Not done.

## run26: value-labelled pickers, larger probes, the hybrid and the classical placer on the standard sets, a taller template (2026-12-17, `run26_2026_12_17.sh`, 8 h 50 min)

One batch, five questions. No step failed. Everything in `CELLGYM_STATE=v3`; tables in
`bench/results/run26_2026_12_17/`. One seed per model, one run of the (not reproducible) classical placer.

### New probe sets (`out/probe3`, cells in `bench/results/run26_2026_12_17/probe3_cells.tgz`)

Six sets of 40 cells, none of them in the step05big corpus (0 dropped): 10 / 12 / 14 / 16 inputs with 20 / 24 /
28 / 32 devices per side (stack 5-6), 3 stages (12-20 per side) and 4 stages (20-28 per side). All inside the
range step05big and the pickers were trained on (<= 16 inputs, <= 32 per side, stack <= 6, 1-4 stages), so
this is an in-range test on unseen cells; 40 cells per set against 10-20 before.

### A. Pickers trained on per-option values (`valuedata.py`)

Labels: at each decision of a nested-search pass (6 rollouts per option, 2 passes per cell, 8,000 synthbig
cells) one example per option tied for the best rollout value; decisions where all options tie are dropped.
`data_val1` (objective breaks): 153,414 train examples, 76% of decisions informative, 26 min.
`data_val2` (breaks, then density): 126,983, 82%, 26 min. Training 2 epochs, lr 5e-5, as run25:
pick3 = step05big + val1 (122 min, val loss 0.307 -> 0.281), pick4 = step05big + val2 (107 min, 0.268 ->
0.240), pick5 = base Qwen2.5-0.5B + val1, no full-step stage at all (133 min, 0.385 -> 0.290).

Mean diffusion breaks inside the hybrid, trained range -> tested on probe3 (40 cells per set, every cell
placed by every model):

| tested on | classical 1 / 8 / 32 / 128 / 1,000 | nested, 4 passes | one greedy pass: step05big / pick1 / pick2 / pick3 / pick4 / pick5 | best of 32 at T = 0.7, same order |
|---|---|---|---|---|
| 10 inputs, 20 per side | 5.00 / 1.98 / 1.40 / 1.15 / 1.12 | 1.12 | 3.02 / 2.38 / 2.15 / 2.30 / 2.27 / 2.98 | 1.23 / 1.15 / 1.20 / 1.18 / 1.20 / 1.18 |
| 12 inputs, 24 per side | 5.75 / 1.68 / 0.97 / 0.90 / 0.88 | 0.88 | 2.75 / 2.67 / 2.15 / 2.27 / 2.50 / 2.85 | 0.90 / 0.90 / 0.90 / 0.90 / 0.88 / 0.97 |
| 14 inputs, 28 per side | 7.90 / 4.00 / 2.77 / 2.00 / 1.75 | 1.80 | 5.58 / 6.25 / 5.60 / 6.58 / 5.80 / 6.42 | 1.98 / 1.98 / 1.88 / 2.15 / 2.12 / 1.95 |
| 16 inputs, 32 per side | 8.80 / 4.42 / 2.67 / 2.05 / 1.75 | 1.85 | 6.97 / 6.25 / 6.38 / 6.83 / 5.85 / 7.20 | 2.08 / 2.02 / 2.15 / 2.10 / 1.95 / 2.17 |
| 3 stages | 4.12 / 2.10 / 1.65 / 1.55 / 1.55 | 1.55 | 2.92 / 2.62 / 2.45 / 2.65 / 2.27 / 2.98 | 1.60 / 1.57 / 1.55 / 1.57 / 1.55 / 1.57 |
| 4 stages | 7.55 / 4.55 / 3.85 / 3.23 / 2.92 | 3.00 | 5.55 / 6.38 / 5.72 / 5.80 / 5.53 / 6.28 | 3.23 / 3.02 / 3.00 / 3.15 / 3.17 / 3.30 |

Paired against step05big over all 240 cells (mean difference in breaks, standard error in brackets):

| picker | greedy | best of 8 at T = 0.3 | best of 32 at T = 0.7 |
|---|---|---|---|
| pick1 (decision steps, existing labels) | -0.04 (0.19) | -0.15 (0.08) | -0.06 (0.03) |
| pick2 (decision steps, density-preferring labels) | -0.39 (0.19) | -0.27 (0.07) | -0.05 (0.03) |
| pick3 (values, breaks) | -0.06 (0.22) | -0.13 (0.08) | +0.01 (0.03) |
| pick4 (values, breaks then density) | -0.43 (0.19) | -0.15 (0.08) | -0.02 (0.03) |
| pick5 (values, from the base model) | +0.32 (0.21) | -0.02 (0.08) | +0.03 (0.03) |

- **Value labels do not close the single-pass gap.** One greedy pass gives 2.2-7.2 breaks against 0.9-2.9 for
  the best known; the best pickers (pick2, pick4) are 0.4 breaks better than step05big (two standard errors),
  about a tenth of the gap. A greedy pass is worth about 2-7 classical tries.
- **With 32 tries every picker is the same** (within 0.06 of step05big, 195-205 of 240 cells identical), and
  all sit between classical 128 and classical 1,000. No picker goes below classical 1,000 on a set mean.
- **The full-step stage adds little**: pick5, which never saw a full placement, is 0.3 worse greedy (1.5
  standard errors) and level from 8 tries up.
- **The two pickers with density in the labels are the two best greedy** (pick2, pick4), the only repeated
  signal among five models; it is small.
- Not measured: a second seed for any picker; more rollouts or deeper nesting as the label source; pickers
  outside the trained range; a larger base model.

### B/E. Routed area on probe3 (`routecmp`, up to 4 candidates per cell, fast checker)

Area relative to classical best of 1,000 with density-ordered selection, on the cells where every source
passes (39 / 39 / 18 / 13 / 38 / 29 of 40). The tries are not equal across columns:

| tested on | cells passing: classical 1,000 / nested / step05big 8 / pick4 8 | nested (4 passes) | greedy: step05big / pick3 / pick4 / pick5 | best of 8: step05big / pick3 / pick4 / pick5 |
|---|---|---|---|---|
| 10 inputs, 20 per side | 40 / 40 / 40 / 40 | 1.020 | 1.111 / 1.072 / 1.069 / 1.098 | 1.017 / 1.022 / 1.017 / 1.027 |
| 12 inputs, 24 per side | 40 / 40 / 40 / 40 | 1.020 | 1.091 / 1.062 / 1.076 / 1.096 | 1.023 / 1.020 / 1.012 / 1.015 |
| 14 inputs, 28 per side | 39 / 35 / 38 / 34 | 1.038 | 1.148 / 1.186 / 1.150 / 1.175 | 1.045 / 1.036 / 1.054 / 1.058 |
| 16 inputs, 32 per side | 36 / 31 / 34 / 30 | 1.023 | 1.140 / 1.120 / 1.098 / 1.140 | 1.046 / 1.044 / 1.020 / 1.023 |
| 3 stages | 40 / 40 / 40 / 40 | 1.042 | 1.127 / 1.106 / 1.096 / 1.153 | 1.046 / 1.038 / 1.025 / 1.045 |
| 4 stages | 40 / 39 / 37 / 40 | 1.042 | 1.152 / 1.164 / 1.139 / 1.197 | 1.077 / 1.061 / 1.084 / 1.094 |

- **The classical placer with 1,000 tries and density selection gives the smallest area on every set**; the
  hybrid with 8 tries is 1-9% larger, one greedy pass 6-20% larger.
- **Routability falls from 28 per side**: 39 and 36 of 40 cells route at 28 and 32 per side for classical
  1,000, 30-38 for the pickers (channel density 8-9.3 against the 8-track template). At 20-24 per side and on
  the stage probes 37-40 of 40.
- Nested search finds the same columns but denser channels (its objective was breaks), so 2-4% more area.

### C. The release model as picker, and the classical placer alone, on the standard test sets

`hybrid.py` with step05v3s_e2 (trained on <= 5 inputs, stack <= 4, <= 9 per side, 1-2 stages) and
`--pick uniform` (classical placer, 128 tries), both scored like the release recipe
(`score --tracks area --select fewcol --k K`): fewest-column placements among the first K, routed at the
area-optimal track count. Fast-checker pass 100% per sample and per cell in every row. Best-of-K area / Euler
area; the "model alone" columns are run12 (same model, same recipe, no rule).

| tested on | cells | model alone 8 / 32 | hybrid 1 (greedy) / 4 / 8 / 32 | classical 8 / 32 / 128 |
|---|---|---|---|---|
| val (in distribution) | 15 | 1.009 / 1.004 | 1.048 / 1.020 / 1.000 / 1.004 | 1.002 / 0.988 / 0.985 |
| test_id (in distribution) | 25 | 0.994 / 0.986 | 1.010 / 0.994 / 0.991 / 0.987 | 0.991 / 0.984 / 0.984 |
| 6 inputs (trained <= 5) | 167 | 0.997 / 0.986 | 1.035 / 1.006 / 0.999 / 0.989 | 0.994 / 0.983 / 0.980 |
| 7 inputs | 205 | 0.992 / 0.984 | 1.030 / 1.001 / 0.995 / 0.987 | 0.995 / 0.980 / 0.977 |
| 8 inputs | 120 | 0.999 / 0.992 | 1.023 / 1.002 / 0.997 / 0.992 | 0.996 / 0.988 / 0.986 |
| 9 inputs | 200 | 1.001 / 0.991 | 1.032 / 1.005 / 0.999 / 0.993 | 0.995 / 0.986 / 0.984 |
| 10 inputs | 145 | 1.002 / 0.995 | 1.018 / 1.002 / 0.999 / 0.996 | 0.997 / 0.991 / 0.989 |
| stack depth 5 (trained <= 4) | 75 | 1.002 / 0.983 | 1.057 / 1.011 / 0.998 / 0.986 | 1.005 / 0.976 / 0.969 |
| stack depth 6 | 174 | 1.001 / 0.990 | 1.058 / 1.016 / 1.006 / 0.994 | 1.008 / 0.988 / 0.981 |
| 10 devices per side (trained <= 9) | 87 | 1.010 / 0.996 | 1.076 / 1.021 / 1.006 / 0.994 | 1.029 / 0.992 / 0.981 |
| 11 per side | 19 | 1.026 / 0.998 | 1.073 / 1.025 / 1.006 / 0.995 | 1.042 / 1.002 / 0.977 |
| 12 per side | 15 | 1.027 / 1.003 | 1.112 / 1.034 / 1.015 / 1.002 | 1.040 / 1.002 / 0.991 |

- **The classical placer alone beats the release result.** With 32 tries it is smaller than the
  model at 32 samples on 11 of 12 sets (by 0.001-0.007, val 0.016 on 15 cells; 11 per side is 0.004 behind),
  and with 128 tries it is the smallest on every set: 0.9-3.1% under Euler, against 1.7% under to 0.4% over
  for the model at 32.
  128 tries cost well under a second of one CPU core per cell; the model needs a GPU.
- **The rule does not improve the release model at 32 samples** (within 0.004 on every set). At 8 samples it
  helps only on the farthest sets (11 per side 1.026 -> 1.006, 12 per side 1.027 -> 1.015, 10 per side
  1.010 -> 1.006) and is level elsewhere.
- **At 8 tries the hybrid is ahead of the classical placer on the far sets** (10-12 per side 1.006-1.015
  against 1.029-1.042) and level on the others; at 32 the classical placer has caught up. Same pattern as on
  the large probes: the model saves tries, it does not find smaller layouts.
- So in the release range the claim "the model beats the Euler search on area" also holds for a randomised
  greedy rule with no model, at lower cost. The Euler reference there is one plan per cell, with no selection
  over alternatives.
- Not measured: ground truth on the classical and hybrid layouts (fast checker only); the stage probes with
  this recipe; a second classical run (it is not reproducible run to run).

### D. A taller template on 48 and 64 per side (`routecmp --max-tracks 16`, fast checker only)

The probe2 placements of run23 and the nested-search runs, routed with up to 16 tracks instead of 8
(10 cells per set; outside every model's training range):

| tested on | source | cells passing at 8 tracks (earlier runs) | cells passing at <= 16 tracks | channel density | mean tracks used |
|---|---|---|---|---|---|
| 20 inputs, 48 per side | classical 128, dens+2 | 0-3 | 10 | 12.2 | 9.2 |
| 20 inputs, 48 per side | hybrid 128 (step05big), dens+2 | 2 | 10 | 12.2 | 9.7 |
| 20 inputs, 48 per side | nested, density objective | 2 | 7 | 11.0 | 9.7 |
| 24 inputs, 64 per side | classical 128, dens+2 | 0 | 10 | 16.5 | 14.0 |
| 24 inputs, 64 per side | hybrid 128, dens+2 | 0 | 8 | 16.2 | 15.0 |
| 24 inputs, 64 per side | nested, density objective | 0 | 5 | 12.8 | 11.0 |

- **With 16 tracks every cell at 48 and 64 per side routes and passes the fast checker for the classical
  placer** (10 of 10 on both sets), 8-10 for the hybrid. The limit seen since run24 is the template height.
- Tracks used and area are on the 6 and 3 cells that pass for all four sources, so the area ratios in
  `routecmp_tall.txt` are not conclusive.
- **Not checked against ground truth.** The fast checker was only ever audited on layouts of at most 8 tracks;
  a taller cell changes rail-to-rail height, well and tap geometry. KLayout / Magic / Netgen on these layouts
  is the next step before `MAX_CHANNEL_TRACKS` is raised.

### B/E at equal tries (`routecmp_eq.txt`, same probes, density-ordered selection, up to 4 candidates routed)

Area relative to classical best of 8, on the cells where all seven sources pass (39 / 39 / 28 / 18 / 40 / 33 of
40). Hybrid samples at T = 0.7:

| tested on | classical 32 / 128 | step05big 8 / 32 | pick4 8 / 32 | cells passing: classical 8 / 32 / 128, step05big 8 / 32, pick4 8 / 32 |
|---|---|---|---|---|
| 10 inputs, 20 per side | 0.974 / 0.965 | 0.987 / 0.969 | 0.986 / 0.968 | 40 / 39 / 40, 40 / 40, 40 / 40 |
| 12 inputs, 24 per side | 0.968 / 0.956 | 0.979 / 0.961 | 0.969 / 0.960 | 40 / 40 / 40, 39 / 40, 40 / 40 |
| 14 inputs, 28 per side | 0.959 / 0.948 | 0.977 / 0.946 | 0.963 / 0.947 | 37 / 35 / 38, 38 / 37, 35 / 36 |
| 16 inputs, 32 per side | 0.954 / 0.932 | 0.947 / 0.931 | 0.948 / 0.927 | 32 / 35 / 38, 32 / 37, 32 / 36 |
| 3 stages | 0.942 / 0.929 | 0.953 / 0.932 | 0.948 / 0.930 | 40 / 40 / 40, 40 / 40, 40 / 40 |
| 4 stages | 0.959 / 0.934 | 0.964 / 0.926 | 0.947 / 0.917 | 36 / 40 / 40, 36 / 38, 39 / 39 |

- **At equal tries the hybrid is smaller**: 1-5% under classical at 8 tries on every set, and at 32 tries it is
  level with classical 128 (pick4 from 1.7% smaller on 4 stages to 0.4% larger at 24 per side). So the model
  is worth about a factor of 4 in tries on routed area, as on breaks, and nothing beyond what 128 classical
  tries reach. 128 classical tries cost 0.2-1.6 s of one core per cell on these sets.
- Cells passing does not favour either method (28 and 32 per side are at the edge of the 8-track template).

## run27: ground truth for the run26 claims (2026-12-17, `run27_2026_12_17.sh export` / `audit`, KLayout + Magic + Netgen as in the 2026-11-26 audit)

| layouts | made by | tested on | audited | ground-truth clean | fast checker agrees |
|---|---|---|---|---|---|
| classical128 | classical placer, 128 tries, release recipe, one layout per cell | the 13 standard test sets | 1,249 | 1,249 | 1,249 |
| tall16 | classical placer, 128 tries, fewest columns, up to 16 tracks (`CELLGYM_MAX_TRACKS=16`), every routed candidate | 20 inputs / 48 per side (10 cells, 22 layouts), 24 inputs / 64 per side (7 of 10 cells, 7 layouts) | 29 | 29 | 29 |

- **The classical placer's result on the standard sets holds under the full decks**: every deployed layout
  is DRC-clean and LVS-correct, so "0.9-3.1% under Euler at 128 tries" is not a fast-checker artefact.
- **The taller template is clean on everything audited**: 26 of the 29 layouts use 10-16 tracks (3 use 8),
  none fails KLayout, Magic or Netgen, and the fast checker has no false pass. Small sample (17 cells, one
  placer); the excluded tap / latch-up rules (nwell.4, LU.2, LU.3) are excluded here as in every audit, and a
  taller tapless cell is further from any tap, so that exclusion matters more here than at 8 tracks.
- 3 of 10 cells at 64 per side have no layout in this export: gtexport selects by fewest columns only; with
  density-ordered selection (`routecmp ... :128:dens+2`) all 10 routed and passed the fast checker in run26.
- Not done: raising the default `MAX_CHANNEL_TRACKS`; an audit with density-ordered selection; electrical
  effects of long poly gates across a 16-track channel (not a DRC question).

## run28: how much area is left in the choice among placements (2026-12-17, `routelab.py`, `run28_2026_12_17.sh`, CPU only)

Until now a cell's candidates were ordered by a rule and the first 4 were routed. `routelab.py` routes many
candidates per cell (the rule's first 4 plus a random draw of the rest; pool = distinct finished placements
of the classical placer at 128 tries with at most 2 breaks more than the fewest) and keeps every result.
New cells `out/probe4` (the six probe3 generators, 140 per set, the 40 probe3 ids of each set dropped:
546 cells) give training labels; probe3 (240 cells) is the test; the 12 standard sets are a second test.

| labels | cells | routed candidates | per cell | pass | largest / smallest routed area in a cell |
|---|---|---|---|---|---|
| train (probe4) | 546 | 6,545 | 12 | 0.80-1.00 by set | 1.20 |
| test (probe3) | 240 | 5,698 | 24 | 0.77-0.99 | - |
| standard sets | 1,247 | 14,860 | 12 | 1.00 | - |

- **The rule in use (channel density first, then columns, 2 extra breaks admitted) picks badly at rank 1**:
  its first candidate is 2.1-3.0% larger than the best of its first 4 on probe3, 0.8-3.9% on the standard
  sets, and the best of all routed candidates is another 0.6-2.0% (probe3, 24 per cell) below the best of 4.
- Routed tracks are not the channel density: tracks - density runs from -6 to +2 on probe4 (the router
  also uses the space over diffusion), 0 to +3 on the small standard cells. Width is not fixed by the column
  count either: for one cell and one column count it varies by a few percent with the routing.
- Full tables: `bench/results/run28_2026_12_17/` (`test.txt`, `train.txt`, `std.txt`; the records gzipped).

## run29: predicting routed area from the placement; the gap to hand-made cells; rewrites of the netlist (2026-12-17)

Trained on / tested on, for A and B: probe4 labels (546 cells, 10-16 inputs and 3-4 stages) / probe3 (240
unseen cells, same generators) and the 12 standard sets (1,247 cells, smaller: a size range the predictors
never trained on). One seed. Metric: route the candidates in predictor order until one passes; area of that
layout / the smallest of all routed candidates of the cell ("oracle").

### A. Rules and feature models (`ranklab.py`, numpy / torch on CPU, `bench/results/run29_2026_12_17/ranklab_feat.txt`)

| predictor | probe3: first pick / oracle | best of first 4 / oracle | standard sets: first pick | best of first 4 |
|---|---|---|---|---|
| random order | 1.120 | 1.049 | 1.096 | 1.023 |
| density, then columns (the rule in use) | 1.040 | 1.014 | 1.029 | 1.010 |
| columns, then density | 1.018 | 1.0025 | 1.015 | 1.0024 |
| ridge on 28 hand features | 1.015 | 1.0017 | 1.017 | 1.0041 |
| MLP ensemble on the same features | 1.017 | 1.0020 | 1.014 | 1.0022 |

- **Fewest columns first is the better simple rule**: 1.8% over the oracle against 4.0% for density first.
  An extra break costs more width than a lower density saves in height. Density first routes slightly more
  often at rank 1 on the largest cells (1.02 routes to the first pass against 1.05).
- **Learned feature models do not beat that rule** (1.5-1.7% against 1.8% / 1.5%). The first pick is the
  oracle on about half of the cells for every predictor except random and density-first.
- Not done: `routecmp` / `gtexport` still order by density first (`dens+S`); switching the default.

**More labels do not help the feature models** (`ranklab_feat_b.txt`): refit on 21,428 probe4 candidates
(the first 6,545 plus a second draw of 28 per cell, `run29_labels_2026_12_17.sh`) against 6,545. First pick /
oracle on probe3: ridge 1.0151 (was 1.015), MLP 1.0154 (was 1.017), columns-first 1.0181; on the held-out
half of the standard sets ridge 1.0167, MLP 1.0150, columns-first 1.0153. Three times the data moves
nothing: what is left after the column count is not in these 28 features.

### B. A language model as the predictor (`arealm.py`, `run29_lm_2026_12_17.sh`, Qwen2.5-0.5B, 6 epochs, 13 min each on the 3090)

The model reads a placement as text and writes `T/WW`: routed tracks and a width index (or `x` if it does
not route). Scores use token probabilities (expected tracks, expected width), not samples. Two inputs:
`raw` (the columns only) and `prof` (the columns plus one computed line: the channel density at every
column, and max density, columns, breaks).

| | tracks exact, probe3 (by set) | tracks exact, standard sets (by set) | width index abs error, probe3 | standard sets |
|---|---|---|---|---|
| LM raw | 0.29-0.39 | 0.02-0.46 (0.02-0.06 on 6 of 12 sets) | 1.9-3.8 | 6.6-16.9 |
| LM + density line | 0.44-0.60 | 0.37-0.58 | 1.8-3.2 | 4.3-21.7 |
| channel density taken as the tracks | 0.09-0.44 | 0.38-0.58 | - | - |
| constant width index (set median) | - | - | 1.6-2.9 | 2.5-5.5 |

- **Raw input: the model learns the size prior, not the placement.** In range it is right on a third of
  the candidates; on smaller cells it is wrong almost always (tracks exact 2-6% on six sets), because it
  predicts the track counts of the cell sizes it trained on.
- **One computed line fixes the transfer**: with the density profile in the input, tracks exact is 37-58%
  on the smaller cells (level with density itself) and 44-60% in range (above density on every probe3 set:
  it learned a correction to the count). Same model, same labels, same training time.
- **Width is not learned in either format**: no better than a constant in range, worse out of range.
- **As a selector neither beats columns-first**: first pick / oracle on probe3 1.020 (raw) and 1.019 (+
  density line) against 1.018 for the rule and 1.015 for ridge; standard sets 1.017 / 1.015 / 1.015 / 1.017.
  What is left after the column count looks like routing variation the placement text does not show.
- Unmeasured: other seeds; a larger model; the fail prediction as a pre-filter (mean P(fail) on failed
  candidates 0.02-0.47 against 0.00-0.14 on routed ones with the density line).

**Arm c: small cells added to the training labels** (`run29_lmc_2026_12_17.sh`). Trained on the probe4
labels plus half of the standard-set labels (cells split by a hash of the cell id; 13,977 candidates against
6,545 in arm a), tested on probe3 (unchanged) and on the other half of the standard sets (623 cells, 7,428
candidates). Two things change against arm a at once: the sizes covered and the number of labels (arm b
below separates them).

| | tracks exact, probe3 (by set) | tracks exact, standard-set half (by set) | first pick / oracle, probe3 | standard-set half |
|---|---|---|---|---|
| LM raw | 0.50-0.58 | 0.53-0.65 | 1.0167 | 1.0128 |
| LM + density line | 0.43-0.61 | 0.50-0.63 | 1.0162 | 1.0151 |
| channel density taken as the tracks | 0.09-0.44 | 0.41-0.62 | - | - |
| columns only (rule) | - | - | 1.0181 | 1.0153 |
| ridge / MLP on features (same labels) | - | - | 1.0149 / 1.0171 | 1.0122 / 1.0099 |

- **With the sizes covered, the raw input is as good as the engineered one**: raw goes from 0.02-0.46 to
  0.53-0.65 on small cells and from 0.29-0.39 to 0.50-0.58 on probe3; the density line no longer adds
  anything (it is lower on the two largest probe3 sets, 0.46 / 0.43 against 0.55 / 0.50). The computed line
  was a substitute for coverage: it carried the model to sizes it had no labels for, and stopped mattering
  once it had them.
- Width is still at the level of a constant (abs error 1.7-3.1 against 1.5-3.1 on probe3).
- As a selector the gain stays small: 1.0167 against 1.0181 for columns-first on probe3 (240 cells), 1.0128
  against 1.0153 on the standard-set half; the MLP on hand features is best there (1.0099). All of these are
  within about half a percent of each other; one seed.
- Fail prediction: mean P(fail) 0.53-0.59 on failed candidates of the two largest sets against 0.08 on
  routed ones (raw).

**Arm b: three times the labels, no small cells** (`run29_lmb_2026_12_17.sh`; 21,428 probe4 candidates,
same tests as arm c). Tracks exact, by set:

| trained on | input | probe3 (in range) | standard-set half (smaller cells) |
|---|---|---|---|
| a: 6,545 probe4 | raw | 0.29-0.39 | 0.02-0.46 (full standard sets) |
| a | + density line | 0.44-0.60 | 0.37-0.58 (full standard sets) |
| b: 21,428 probe4 | raw | 0.48-0.56 | 0.01-0.51 (under 0.30 on 9 of 12 sets) |
| b | + density line | 0.46-0.60 | 0.19-0.67 (under density itself on 9 of 12) |
| c: 6,545 probe4 + 7,432 small | raw | 0.50-0.58 | 0.53-0.65 |
| c | + density line | 0.43-0.61 | 0.50-0.63 |
| channel density taken as the tracks | - | 0.09-0.44 | 0.41-0.62 |

- **In range, labels and the computed line are interchangeable**: the raw model with three times the labels
  (0.48-0.56) reaches what the density line gave with a third of them (0.44-0.60). Arm c gets the
  same from 7,432 small-cell labels instead of 14,883 more large ones, so the count alone is not what
  matters; the line stands in for a few thousand to fourteen thousand routed labels, depending on which.
- **Out of range, labels do not help and the line helps less than before**: raw stays wrong on small cells
  (0.01-0.51), and the density-line model, which was level with density at 6,545 labels (0.37-0.58), is now
  below it on 9 of 12 sets (0.19 on 10 inputs against 0.41). With more in-range data the model leans more on
  what it learned about large cells and less on the line it is given. Only labels from the small cells fix
  that (arm c).
- As selectors nothing changes: probe3 1.0152 (raw) / 1.0157 (line) against 1.0181 columns-first;
  standard-set half 1.0153 / 1.0211 against 1.0153.
- One seed per arm; arm a was scored on the full standard sets and b, c on the held-out half.

### C. The gap to hand-made cells at equal transistor sizes (`handgap.py`, `run29_handgap_2026_12_17.sh`)

Generated cells scale transistor width with stack depth; sky130_fd_sc_hd `_1` cells use nmos 0.65 / pmos
1.0 um. 1,126 standard-set cells were re-routed with every transistor at those sizes (their 4 fewest-column
placements, smallest passing layout; all 1,126 pass the fast checker; no KLayout / Magic / Netgen run at
these sizes). Reference: the hd `_1` nand / nor / a..oi / o..ai cells with the same number of transistors
per side, sizes from the PDK LEF. Same transistor count and sizes, not the same function.

| transistors per side | hd cells | ours | width / hd | height / hd | tracks | area / hd |
|---|---|---|---|---|---|---|
| 4 | 8 | 2 | 1.17 | 1.19 | 1.5 | 1.39 |
| 5 | 10 | 5 | 1.18 | 1.20 | 1.6 | 1.41 |
| 6 | 1 | 19 | 1.12 | 1.27 | 2.2 | 1.42 |

- **About 40% more area at equal sizes**: 12-18% in width (about one site per cell) and 19-27% in height
  (1.5-2.2 channel tracks at 0.34 um; hd cells have no dedicated channel and route over the diffusion).
  Only 26 of our cells have 4-6 transistors per side; above 6 there is no hd cell of this kind to compare
  with (`unit_by_devices.txt` extrapolates hd width as n + 1.5 sites, in brackets, not a measurement).
- As generated the same cells are 5.85 um tall on average: 2.72 um is the hd height, 0.92 um is channel
  (2.7 tracks) and 2.2 um is the stack-scaled sizing, a design choice and not layout waste. This replaces
  the "tens of percent in the template and router" wording used after run26.
- Among 12 routed candidates the fewest-track one has 1.97 tracks against 2.71 for the smallest-area one, at
  4.2% more area: height can be bought with width, not for free.

### D. Does the placement model read the circuit or its spelling? (`invprobe.py`, `run29_inv_2026_12_17.sh`)

`step05big` (state v3), greedy, on the 240 probe3 cells and on 12 rewrites of each that leave the circuit
unchanged (4 per family); 238 cells finish as generated. Columns of the finished placement:

| rewrite | same columns as the original | mean columns (original 53.45) | better / worse than the original | best of original + 4 rewrites |
|---|---|---|---|---|
| nets and inputs renamed (the training augmentation) | 0.18 | 53.68 | 355 / 421 | 50.39 |
| device lines shuffled | 0.98 | 53.49 | 3 / 17 | 53.39 |
| drain and source swapped on half the devices | 0.95 | 53.47 | 15 / 33 | 53.32 |
| for scale: 8 sampled tries (T = 0.7) on the original | - | - | - | 50.07 |

- **The order of the lines does not matter, the names do.** The step state is computed by the environment,
  so the order and orientation in which the netlist lists devices barely reach the model (95-98% the same).
  Renaming changes the greedy placement on 82% of the cells, by 2.7 columns (sd), in both directions equally.
- **A new spelling acts like a new sample**: the best of 5 greedy spellings (50.39 columns) is close to the
  best of 8 sampled tries (50.07). Training with 90% renamed cells made the mean invariant, not the answer:
  the model's choice among near-equal options is decided by token identity (and by the order names induce
  in the state lines), which is the same reading as run26: it has no reliable ranking of the options.
- **At equal tries, new spellings are slightly better than sampling** (234 cells where all 5 spellings and
  all 8 samples finish; samples drawn at random from the 8, 200 draws; mean columns of the best try):

  | tries | greedy on K spellings | K samples at T = 0.7 | greedy + (K-1) samples |
  |---|---|---|---|
  | 1 | 53.24 | 54.57 | 53.24 |
  | 2 | 51.64 | 52.44 | 51.89 |
  | 3 | 50.82 | 51.51 | 51.15 |
  | 5 | 50.23 | 50.58 | 50.38 |

  Each spelling gives a greedy-quality answer that differs from the others; a sample pays about 1.3 columns
  for its randomness. The difference is 0.15-0.35 columns (under 1%), one model, one seed; 5 spellings plus
  8 samples reach 49.39.
- **Which names** (`run29_inv2_2026_12_17.sh`, `big_report2.txt`, 4 copies per kind, same 238 cells):

  | renamed | same columns as the original | mean columns | sd over copies | better / worse | best of original + 4 |
  |---|---|---|---|---|---|
  | input letters only | 0.43 | 53.18 | 1.75 | 285 / 260 | 51.23 |
  | internal nets only | 0.21 | 53.73 | 2.67 | 344 / 411 | 50.55 |
  | both (as above) | 0.18 | 53.68 | 2.72 | 355 / 421 | 50.39 |

  The internal net numbers carry most of it: renaming them alone moves the answer almost as often as
  renaming everything. Input letters alone still change it on 57% of the cells. Both grow with size (same
  columns under a full rename: 0.37 on 3-stage cells of 30 columns, 0.04 at 16 inputs / 77 columns): more
  steps, more near-ties to tip.
- **Tokens or order** (`run29_inv3_2026_12_17.sh`, `big_report3.txt`). The state lines list nets sorted by
  name, so a rename changes both the tokens and the order. Two rewrites separate them:

  | internal nets | same columns as the original | mean columns | better / worse | best of original + 4 |
  |---|---|---|---|---|
  | new numbers, same sort order (tokens change, order kept) | 0.23 | 53.60 | 342 / 387 | 50.79 |
  | the cell's own names permuted (tokens kept, order and assignment change) | 0.23 | 53.59 | 355 / 382 | 50.43 |
  | new numbers in random order (both) | 0.21 | 53.73 | 344 / 411 | 50.55 |

  Either one alone is enough: the answer changes on 77% of the cells when only the digits change and on 77%
  when only the order does. The input-letter rename also keeps the order (43% the same), so that one is a
  pure token effect too. There is no single channel to close with a canonical order.
- **Inside the classical rule the spelling matters less, not nothing** (`run29_inv4_2026_12_18.sh`,
  `run29_inv5_2026_12_18.sh`, `hyb_report.txt`): the same model as the picker in the hybrid, greedy pick, 240
  cells. Renamed copies give the same columns as the original on 32% of the cells (18% for the model alone),
  sd 1.62 columns (2.72), better / worse 326 / 327; shuffled device lines 99% the same. Mean columns of the
  best try at equal tries, original spelling unless stated:

  | tries | hybrid, greedy on K spellings | hybrid, K samples (T = 0.7) | classical rule alone, K tries |
  |---|---|---|---|
  | 1 | 51.44 | 52.02 | 53.43 |
  | 2 | 50.48 | 50.70 | 52.02 |
  | 3 | 49.99 | 50.11 | 51.34 |
  | 5 | 49.51 | 49.55 | 50.64 |
  | 8 | - | 49.18 | 50.12 |

  The rule removes the options where the model's ranking was weakest, so fewer steps are left to tip (and
  the hybrid's single greedy pass, 51.44, is 2 columns better than the model's own, 53.45). Spellings and
  samples are equal as a source of tries here. One model, one seed.
- Unmeasured: a model trained with names assigned canonically
  (order and numbers both fixed by the circuit), which would make the answer invariant by construction but
  needs a 6-hour retrain to see whether quality moves.
