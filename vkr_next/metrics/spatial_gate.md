# vkr84_spatial - GATE decision (TZ 8.4)

Written AFTER the 15-part pilot (blocks 0-14) and BEFORE any
50-part run. Criterion fixed in vkr_next/configs/spatial.yaml:
mean_bacc(B_spatial) - max(mean_bacc(A_full_mask),
mean_bacc(C_shuffled)) >= 0.005.

| variant | role | mean BAcc (15 parts) | std |
|---|---|---|---|
| A_full_mask | control 1 (freqs only) | 0.353637 | 0.026773 |
| B_spatial | tested (real coordinates) | 0.356446 | 0.033432 |
| C_shuffled | control 2 (shuffled labels) | 0.354746 | 0.031891 |

gate value = mean(B) - max(mean(A), mean(C)) = **+0.001700** (threshold 0.005)

decision: **STOP_AFTER_PILOT (descriptive only)**

Descriptive only on the pilot (no p-values, per spatial.yaml): paired mean deltas B-A = +0.002809 (repeat signs + - -), B-C = +0.001700 (repeat signs + + -).

Macro-F1 (15 parts): A_full_mask=0.3369; B_spatial=0.3401; C_shuffled=0.3339

Formal Holm tests (family of 2, m=50, q=0.25000215050680274, df=49, full-precision p) are applied ONLY if the gate passes.

written: 2026-12-24 17:19:20