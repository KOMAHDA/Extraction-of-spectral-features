# VKR wave 7 (stages 7.4-7.6): ensemble of H and W - DECISION

experiment_id: `vkr7_ensemble`  |  date: 24.12.2026  |  script:
`normalisation/vkr7_ensemble.py`  |  git: `44aed25fb341`  |  config (written BEFORE
any computation): `vkr_next/configs/ensemble.yaml`

## 1. Criterion (pre-registered in configs/ensemble.yaml, read back before
computing)

- delta BAcc of the ensemble against W >= **+0.005**
- loss of melanoma recall (recall_MM) against W <= **0.02**
- both conditions must hold simultaneously
- the sign of the effect must be shown in all 10 repeats
- **this is a working cost threshold, NOT a statistical-significance
  criterion** (TZ 7.6); the single paired test below is reported separately
  and does not enter the criterion
- on pass -> move to stage 8.2; on zero effect or deterioration -> keep the
  negative result and move to stages 8.1 and 8.3 WITHOUT any weight search

## 2. Main test (pre-specified): ensemble vs W, 50 external blocks

d_i = bacc(ensemble) - bacc(W) recomputed from OOF per block (never taken
from foreign files); m=50, q=0.2500021505068027 (from itnt_audit/metrics/paired_tests.csv),
SE = sqrt((1/m + q) * s2), df=49, p = 2*sf(|t|), CI95 = d +/- t(0.975,49)*SE.

| quantity | value |
|---|---|
| d_mean | +0.003096 (delta_pp = +0.310) |
| s2 / s | 0.00129997 / 0.036055 |
| SE | 0.018735 |
| t, df | 0.1653, 49 |
| p (two-sided) | 8.694216e-01 |
| CI95 | [-0.034553, +0.040745] |
| Holm | not needed: one pre-specified test (m=1 => p_Holm = p = 8.694216e-01) |
| repeat-level mean (pooled 467, secondary) | +0.003226 |

## 3. Sign of the effect in all 10 repeats

- sign_per_repeat (pooled-467 BAcc, ensemble - W): **+ + + + + - + + + -**
  -> positive in 8/10 repeats
- cross-check, sign of the mean of the 5 block-level d_i per repeat:
  + + + + + - + + + -

## 4. Applying the criterion

| condition | value | threshold | result |
|---|---|---|---|
| delta BAcc vs W | +0.003096 | >= 0.005 | FAIL |
| recall_MM loss vs W | -0.018367 (W=0.4918, ensemble=0.5102) | <= 0.02 | PASS |

**CRITERION: FAILED (see which condition did not hold)**

## 5. Decision

**NEGATIVE RESULT -> stages 8.1 and 8.3 WITHOUT weight search**

(the criterion is a working cost threshold, not statistical significance;
no weights were tuned - the ensemble was fixed at 0.5/0.5 before any
result was seen)

## 6. Descriptive comparisons (NO hypothesis tests, TZ 7.5)

Paired differences over the same 50 blocks (t and p intentionally left
empty):

| pair | role | d_mean | CI95 | delta_pp |
|---|---|---|---|---|
| ensemble-W | main | 0.003096 | [-0.034553, 0.040745] | 0.310 |
| ensemble-H | descriptive | 0.029428 | [-0.011156, 0.070011] | 2.943 |
| ensemble-HW | descriptive | 0.010247 | [-0.023428, 0.043922] | 1.025 |

BAcc per repeat (pooled 467) and per block (mean of 50):

| method | repeat-pooled | block-mean |
|---|---|---|
| ensemble_HW | 0.3636 | 0.3637 |
| W | 0.3603 | 0.3606 |
| H | 0.3342 | 0.3343 |
| HW | 0.3535 | 0.3534 |

Macro-F1 (mean over 10 repeats):

| method | macro_f1 |
|---|---|
| ensemble_HW | 0.3435 |
| W | 0.3405 |
| H | 0.3197 |
| HW | 0.3343 |

Precision of positive melanoma predictions precision_MM (mean over 10
repeats; NaN repeats skipped, stage-06 rule):

| method | precision_MM |
|---|---|
| ensemble_HW | 0.4139 |
| W | 0.3590 |
| H | 0.3576 |
| HW | 0.4014 |

Recall (completeness) per class (mean over 10 repeats):

| class | ensemble | W | H | HW |
|---|---|---|---|---|
| NE | 0.4523 | 0.4569 | 0.3731 | 0.3846 |
| BCC | 0.6966 | 0.6782 | 0.6517 | 0.6575 |
| SK | 0.3884 | 0.3442 | 0.3500 | 0.3628 |
| PP | 0.1846 | 0.1981 | 0.2231 | 0.2212 |
| MM | 0.5102 | 0.4918 | 0.5041 | 0.5408 |
| HE | 0.6765 | 0.6735 | 0.5618 | 0.6559 |
| DF | 0.0000 | 0.0400 | 0.0100 | 0.0050 |
| SCC | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

## 7. Stage 7.4 summary (complementarity of H and W)

Four shares over 467 patients, mean over 10 repeats (report in brackets):

- both_correct: mean 0.2985 (29.9%), report 29.9
- only_W: mean 0.1428 (14.3%), report 14.3
- only_H: mean 0.1103 (11.0%), report 11.0
- both_wrong: mean 0.4484 (44.8%), report 44.8
- oracle = share where at least one of the two is right: **0.551606**
  (55.2%), report 55.2% (0.299+0.143+0.110 = 0.552) -
  reproduced; it is an UNREACHABLE upper bound without labels and says
  nothing about the BAcc of the ensemble.

Full-repeat confusion matrices (union of the 5 test parts, 8x8 integers,
T1 order, axis labels include n): `metrics/confusion_fullrepeat_{H,W,HW}.csv`,
cross-checked against itnt_audit/confusion_counts.csv (max|diff| = 0).

NE<->SK and NE<->MM (mean count over 10 full repeats, both directions):

- NE->SK / SK->NE: NE->SK: H=24.2 / W=22.2 / HW=26.8 ; SK->NE: H=20.4 / W=19.2 / HW=21.0
- NE->MM / MM->NE: NE->MM: H=22.0 / W=13.0 / HW=18.2 ; MM->NE: H=6.4 / W=8.6 / HW=5.6

Melanoma on the full repeat (mean count over 10 repeats):
FN = missed melanoma (n=49), FP = false alarm (n=418):

- FN: H=24.3 / W=24.9 / HW=22.5
- FP: H=44.6 / W=43.1 / HW=39.7

## 8. Protection against errors (weights 0 and 1)

| weights (w_H, w_W) -> source | mismatches with TZ tie rule (first in NE..SCC) | mismatches with the original alphabetical tie rule | probabilities |
|---|---|---|---|
| (0, 1) -> W | 27 | 0 | bitwise identical (max|dP|=0) |
| (1, 0) -> H | 50 | 0 | bitwise identical (max|dP|=0) |

All differences under the TZ tie rule are EXACT TIES (rows where two
classes share the maximal probability): the original RF code resolved ties
alphabetically (BCC first), while TZ 7.5 fixes the order NE, BCC, SK, PP,
MM, HE, DF, SCC. With the original tie rule the reproduction is exact (0
mismatches); rounding plays no role - the source probabilities are exact
multiples of 0.005 (200 trees) and max|P - p_source| = 0. Full detail:
`audit/weights_protection.csv`.

## 9. Limitations

- all numbers are internal OOF estimates of a repeated 5-fold CV on the
  same familiar cohort of 467 patients (50 blocks, seed 42); this is not an
  independent validation
- the ensemble weight 0.5/0.5 was fixed in advance; no weight was searched
- the descriptive comparisons with H and HW carry no test (marked in
  `metrics/paired_folds.csv`)
- oracle 55.2% is not attainable in practice and is not a BAcc estimate
