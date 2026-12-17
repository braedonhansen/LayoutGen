# M3 fast-checker audit

Ground truth: KLayout deck DRC (sky130A_mr.drc) = 0 AND Magic full DRC = 0 (excluding only the tapless-by-design rules below) AND Netgen LVS match, no property errors.

Excluded Magic rules: `All nwells must contain metal-connected N+ taps (nwell.4)`; `N-diff distance to P-tap must be < 15.0um (LU.2)`; `P-diff distance to N-tap must be < 15.0um (LU.3)`

- layouts audited: 29 (ground truth fails 0, clean 29)
- agree: 29; false pass: 0; false fail: 0 (0.00% of all, 0.00% of ground-truth-clean)
- DRC agree 29/29; LVS agree 29/29
- fast check time: median 306.78 ms, p95 511.24 ms

## Per mutation type

| mutation | n | gt fails | agree | false pass | false fail |
|---|---|---|---|---|---|
| none | 29 | 0 | 29 | 0 | 0 |

## Rules hit (layouts flagged)

| rule | fast checker | ground truth |
|---|---|---|
