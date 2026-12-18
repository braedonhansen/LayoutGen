# CellGym (LayoutGen)

CellGym is an environment for learning standard-cell layout in SKY130. It
enumerates static-CMOS transistor netlists (323 "core" cells, 1 to 6 inputs),
defines a small plan language in which a model chooses the topology (column
order, diffusion sharing, contacts, route tracks), renders plans to DRC-clean
geometry, and scores them with a fast checker (DRC subset + LVS, ~7 ms) that is
audited against full ground truth (KLayout DRC + Magic DRC + Netgen LVS). The
reward is the exact rendered cell width against an Euler-path baseline.

On top of the environment sits a learned placement policy (`cellgym/llm`): a
0.5B-parameter language model that places a cell one column at a time, with a
classical router finishing the layout. Results, limits and how to reproduce
them are in [Learned placement model](#learned-placement-model) below.

This is a side project: an exploration of what a small language model can and
cannot do on a layout problem, and of how the form of its data changes that. It
is not a product or a release. The findings that came out against the model are
part of the result; the short version is in
[What the exploration found](#what-the-exploration-found).

## Install

Python 3.10+, standard library only for everything except ground truth. DRC/LVS
needs the WSL2 environment in [`env/SETUP.md`](env/SETUP.md) (conda env
`cellgym` with Magic and Netgen, KLayout, sky130A PDK pinned to open_pdks
`792ef67`). Run the commands below from the repo root inside that env.

## Quickstart

```bash
python -m cellgym.netlists.generate --out out/cells                 # 1. netlists (323 cells)
python -m cellgym.netlists.schematic --out out/schematics           # 2. schematics (SVG gallery)
python -m cellgym.baselines.euler --out out/plans                   # 3. plans: Euler baseline
python -m cellgym.baselines.naive --out out/plans_naive             #    plans: naive baseline
python -m cellgym.groundtruth.verify out/plans/cg_3i3d_29e68bd3.plan out/cells/cg_3i3d_29e68bd3.json
                                                                    # 4. render + full DRC/LVS
python -m cellgym.check out/plans --cells out/cells                 # 5. fast check
python -m cellgym.bench.score out/plans --name euler --confirm      # 6. score (+ ground truth)
python -m cellgym.viewer.static out/plans --out out/gallery/euler   # 7. layout gallery (index.html)
```

`python -m pytest tests` runs the test suite (EDA tests skip without the
tools; `--runslow` adds the all-cell sweeps).

## Baseline results (v0, ground-truth confirmed)

| split | baseline | n | pass@1 (GT) | mean sites | mean W/W_euler | mean reward | mean breaks |
|---|---|---|---|---|---|---|---|
| test_id | naive | 25 | 1.000 | 14.40 | 1.578 | 0.422 | 5.00 |
| test_id | euler | 25 | 1.000 | 9.32 | 1.000 | 1.000 | 0.32 |
| test_ood | naive | 172 | 1.000 | 16.91 | 1.581 | 0.419 | 6.22 |
| test_ood | euler | 172 | 1.000 | 10.90 | 1.000 | 1.000 | 0.44 |
| all | naive | 323 | 1.000 | 15.91 | 1.588 | 0.412 | 5.72 |
| all | euler | 323 | 1.000 | 10.21 | 1.000 | 1.000 | 0.33 |

W/W_euler and reward use exact widths from `bench/euler_widths_v0.json`;
reward = 1 + (W_euler - W) / W_euler for a passing plan, 0 otherwise. Full
table with medians, breaks and timing: [`bench/results_v0.md`](bench/results_v0.md).
Against hand-made sky130_fd_sc_hd cells matched by function:
[`bench/human_v0.md`](bench/human_v0.md) (20 core cells match hd `_1` cells; mean width hd 5.45 sites, Euler 6.40, naive 8.70, with hd at 2.72 um height and ours at 3.06 to 5.10 um).

## Learned placement model

A Qwen2.5-0.5B model fine-tuned to choose the next column of a placement from a
text description of the cell and of what is placed so far. Deployment recipe:
sample 32 placements at T = 0.7, keep those with the fewest columns, route each
at its area-optimal track count, keep the smallest layout the fast checker
passes. Only placement is learned; routing is the classical router the Euler
baseline also uses.

Trained on generated cells with at most 5 inputs, at most 9 devices per side,
series stack depth at most 4, 1 to 2 stages, 1 output. Tested on cells it was
not trained on, most of them outside those limits. Area / Euler area (below 1
is smaller than the baseline), two training seeds, pass rate 100% on every row:

| tested on | cells | area / Euler area, seed 1 / seed 2 |
|---|---|---|
| val, test_id (inside the training limits) | 15, 25 | 1.004 / 0.989, 0.986 / 0.986 |
| 6 / 7 / 8 / 9 / 10 inputs | 167 / 205 / 120 / 200 / 145 | 0.984 to 0.995 / 0.983 to 0.993 |
| stack depth 5 / 6 | 75 / 174 | 0.983, 0.990 / 0.979, 0.984 |
| 10 / 11 / 12 devices per side | 87 / 19 / 15 | 0.996, 0.998, 1.003 / 0.991, 1.001, 0.997 |
| 2 stages / 3 stages | 30 / 30 | 0.995, 1.014 / 1.001, 1.012 |

Columns against the exact optimum: on the 1,234 of these single-stage cells
where an exact search finishes (all but the 15 at 12 per side), the deployed
placement of seed 1 has the minimum possible number of columns on 1,177
(95.4%), and on 207 of 207 inside the training limits and at 6 inputs.

Beyond the reach of the baseline's search (8 to 16 inputs at 14 to 24 devices
per side, 70 cells, where the Euler search did not finish in 60 s per cell at 14 per side)
every cell is placed, routed and passes; the column count is within 2.4 to 4.1%
of a lower bound that needs no search, for both seeds.

Ground truth: all 4,137 layouts the recipe deploys on these sets for three
models (both seeds of the release model and its predecessor) are clean under KLayout
DRC, Magic DRC and Netgen LVS, with no disagreement with the fast checker.

What this does not show:

- The model matches the Euler baseline on area (within about 2% either way on
  every set); it does not clearly beat it, and on columns there is nothing
  left to win on these sets.
- Working where the exhaustive search stops is not an advantage over classical
  methods: a randomised greedy placer with no search (`cellgym.llm.classical`)
  reaches the same or fewer columns on every set at equal sample count, far
  faster, and at 14 to 24 devices per side one of its tries is better than one
  model sample. No measured regime has the model ahead on columns.
- Training further at those sizes does not change that. A follow-up model
  (`step05big`, not the release model) trained on 8,000 cells of 10 to 32
  devices per side labelled by that placer matches the placer's best of 1,000
  tries with 32 samples at 14 to 24 per side (66 of 70 cells), is behind it from
  32 per side up, and is ahead on 1 of 110 cells. Its routing and area were
  not measured.
- Used inside that placer it does help: when the placer's rule makes the
  shortlist and `step05big` picks from it (`cellgym.llm.hybrid`), 32 tries reach
  what the placer alone needs about 1,000 tries for, up to 48 devices per side,
  and at equal tries the hybrid has fewer breaks on every probe set, including
  sizes it was not trained on. It does not find placements the placer cannot
  find with 1,000 tries (6 cells better, 5 worse, 99 equal of 110), and total
  run time is about equal. Up to 24 devices per side every such placement
  routes and passes the fast checker, and the hybrid's cells are 0.3 to 3%
  smaller than the placer's at 32 tries. From 32 per side the 8-track cell
  template, not the placement, decides whether a cell routes (7 to 9 of 10 at
  32 per side, 0 to 3 at 48, none at 64, for both methods).
- On the standard test sets the same placer with no model is at least as good
  as the release model on routed area: with 32 tries it is smaller on 11 of 12
  sets, and with 128 tries (under a second of one CPU core per cell) it is 0.9
  to 3.1% under the Euler baseline on every set
  (`bench/llm_runs.md`, run26). The Euler baseline is one plan per cell. Using
  the release model as the picker inside the rule changes nothing at 32
  samples and helps at 8 samples only at 10 to 12 devices per side.
- Five picker models trained three different ways (run25, run26), including on
  per-option lookahead values, are equal within noise from 8 tries up; one
  greedy pass stays at 2 to 7 breaks where the best known is 1 to 3.
- With up to 16 routing tracks instead of 8, the cells at 48 and 64 devices per
  side route and pass the fast checker (10 of 10 for the classical placer).
  29 such layouts (17 cells) are clean under KLayout, Magic and Netgen; the
  default limit is still 8 tracks. The classical placer's 1,249 layouts on the
  standard sets are clean under the same decks.
- A single greedy placement is 2 to 20% larger than the baseline (3 to 5% on
  the 6-to-10-input sets); the result above needs 32 samples (about 10 s per
  cell on an RTX 3090 at 14 to 24 devices per side).
- Hand-made sky130_fd_sc_hd cells are narrower and shorter than both the model
  and the baseline ([`bench/human_v0.md`](bench/human_v0.md)).
- Fewest-column selection has no fallback: if none of a cell's fewest-column
  placements routes, the cell fails (seen once, on a 3-stage cell, in three
  trained models).
- Cells are single-output static CMOS without taps; no timing, power or
  parasitics are measured.

Reproduce (24 GB GPU, about 7.5 h on an RTX 3090 including 30 min of corpus
building): `bash cellgym/llm/reproduce.sh`. Run once from a clean clone: the
training data came out byte-identical and the retrained model landed within
0.004 of the seed-1 column on every single-stage set but val (0.015), with one
of the 30 three-stage cells left without a passing layout (pass 96.7% there).
Weights are not published yet. Every run, with what it was trained on and
tested on: [`bench/llm_runs.md`](bench/llm_runs.md).

## What the exploration found

Each line is one measured thing; details, test sets and what is unmeasured are
in [`bench/llm_runs.md`](bench/llm_runs.md).

- **The representation decided what transferred.** A model that wrote a whole
  plan at once passed on 69% of 7-input and 56% of 8-input cells after
  training on at most 5 inputs; the same base model choosing one column at a
  time from a state the environment computes passes on every test set in the
  table above, up to 10 inputs and 12 devices per side.
- **A classical method was the right baseline, and it won.** A randomised greedy
  placer with many tries matches or beats the model at every size measured. The
  model is useful only as a picker inside that placer at small try counts.
- **The model has no firm ranking among near-equal moves.** Renaming the nets of
  a cell changes its greedy answer on 82% of cells while the mean stays the
  same; a new spelling behaves like a new random sample (run29 D).
- **A computed input line substitutes for training coverage.** A model
  predicting routed track count from a placement was wrong on 94 to 98% of
  candidates on six sets of smaller cells than it trained on; adding one
  computed line (channel density per column) made it 37 to 58% right there.
  With the smaller cells in training the raw input does as well and the line
  adds nothing (run29 B).
- **Selection is nearly solved by one rule.** Routing the fewest-column
  placement first is within 1.5 to 1.8% of the best of 12 to 24 routed
  candidates; feature models and language models trained on up to 21,000 routed
  labels gain about 0.3% over it (run28, run29 A).
- **The gap to hand-made cells is in the template, not the placement.** At equal
  transistor sizes the generated cells are about 40% larger than
  sky130_fd_sc_hd cells with the same transistor count (run29 C; 26 cells).

## Benchmark splits

[`bench/splits_v0.json`](bench/splits_v0.json) (committed, hashed, one entry
per cell with its netlist sha256):

| split | cells | contents |
|---|---|---|
| train | 111 | <=5-input cells, stratified by input count and read-once |
| val | 15 | same strata |
| test_id | 25 | same strata |
| test_ood | 172 | all 160 six-input cells + 12 anchor cells: every core realization of AOI21, AOI22, OAI21, OAI211, NAND3, NOR3 and NOT MAJ3 (matched by truth table) |

`python -m cellgym.bench.splits --check` regenerates and compares; the scorer
refuses netlists whose sha256 differs from the split file.

## Status

v0.1 = environment + baselines: netlist generator (M1), plan DSL, validator
and renderer (M2), fast checker audited against ground truth (M3), benchmark
splits, scorer, baselines, human reference and static gallery (M4).

Branch `m4-benchmark` adds the learned placement policy (`cellgym/llm`),
channel tracks as a per-plan parameter (`tracks N`, default 3; see
[`cellgym/dsl/SPEC.md`](cellgym/dsl/SPEC.md)) and the area objective against
an Euler reference routed the same way.

Docs: [`cellgym/netlists/README.md`](cellgym/netlists/README.md) (netlists),
[`cellgym/dsl/SPEC.md`](cellgym/dsl/SPEC.md) (plan format and renderer rules).
License: Apache-2.0.
