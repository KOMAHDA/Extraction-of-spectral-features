# Errors by diagnosis - definitions (ITNT section 06 / 05)

Script: `normalisation/itnt_errors.py` (experiment_id `itnt_errors`).
All outputs are NEW files; nothing existing was modified.

## Class order

Fixed in EVERY table: **NE, BCC, SK, PP, MM, HE, DF, SCC** (TZ order, not alphabetical).
In `confusion_counts.csv` / `confusion_rates.csv` rows (`y_true_class`) are the true diagnosis,
columns (`y_pred_class`) the predicted one.

## Unit of observation

- *block* = one external test part = `(method, repeat, fold)`, `split_id = repeat * 5 + fold` (50 blocks), ~93 patients.
- *repeat* = 5 blocks pooled on the same 467 patients (each patient appears exactly once per repeat, 10 repeats).
- *cohort*: NE=130, BCC=87, SK=86, PP=52, MM=49, HE=34, DF=20, SCC=9 (467 patients).

## mean vs union (the key reporting rule)

- **mean (over repeats)**: an integer count from ONE confusion matrix, averaged over the 10 repeats.
  A patient therefore contributes up to 10 times; means are used for rates/shares.
- **unique / union**: the number of DISTINCT `patient_key` that satisfied the condition in
  **at least one** of the 10 repeats (union over repeats). This is the number that must be
  quoted as 'patients' in the article - e.g. SCC is 9 patients, never 90 repeat-level forecasts.
- Column names say which is which: `*_mean` = mean over repeats, `n_unique_union` / `*_unique_*` = union of patients.

## per_class.csv

- `n_patients` - patients of the class in the cohort (repeat-invariant).
- `tp_mean, fp_mean, fn_mean, tn_mean` - per-repeat counts (from `confusion_counts.csv`) averaged over 10 repeats;
  `tn_mean = 467 - n_patients - fp_mean` per repeat.
- `recall_mean/sd, precision_mean/sd, f1_mean/sd` - the metric is computed per repeat first, then mean and
  sample sd (ddof=1) over the 10 repeats. `recall_mean` equals the diagonal of `confusion_rates.csv`.
- Unique-patient columns (union over repeats):
  - `tp_unique_ever_correct` - patients of the class predicted correctly in >= 1 repeat;
  - `fn_unique_ever_wrong` - patients of the class predicted incorrectly in >= 1 repeat;
  - `fp_unique_ever_false_alarm` - patients of OTHER classes predicted as this class in >= 1 repeat;
  - `tn_unique_never_predicted` - patients of other classes NEVER predicted as this class in any repeat
    (= 467 - n_patients - fp_unique_ever_false_alarm).
- `n_repeats_predicted` - repeats in which the class was predicted at least once; `never_predicted = 1`
  when it is 0 (then `precision_mean/sd` are left EMPTY).

## zero_division rule (single, explicit)

- Recall = TP / (TP + FN); the denominator is `n_patients > 0` in every repeat -> always defined.
- Precision = TP / (TP + FP); if TP + FP = 0 in a repeat the value is **NaN** (undefined), NOT 0.
  `precision_mean` is the mean over repeats where it is defined; if it is defined in no repeat,
  the cell is left empty and `never_predicted = 1`.
- F1 = 2TP / (2TP + FP + FN) with **sklearn `zero_division=0`**: a zero denominator yields 0 (never happens
  here because every class is present in every repeat, but the rule is fixed in advance).
- Balanced accuracy per block = mean of the 8 recalls (`missing_class = 0` in all 6 x 50 blocks of
  `metrics/folds.csv`, so the 8-class comparison is never blocked).

## confusion_rates.csv

Each cell of a repeat matrix is divided by the number of patients of its `y_true_class`
(row normalisation), then averaged over the 10 repeats (`rate_mean`) with sample sd (`rate_sd`);
`n_patients` repeats the class size. Rows sum to 1.0 in mean.

## class_contributions.csv

For a pair (first, second) and class c, inside EACH of the 50 blocks:
`d_c(block) = recall_first(c, block) - recall_second(c, block)` (recalls recomputed from the OOF counts),
`contribution_c = mean_over_blocks(d_c) / 8`. Then
`sum_contributions` over the 8 classes must equal
`delta_bacc_from_folds = mean_over_blocks(bacc_first - bacc_second)` from `metrics/folds.csv`
(tolerance 1e-6; column `diff`). `delta_bacc_from_oof` is the same quantity recomputed from the OOF
predictions as an extra cross-check (`diff_oof`). `highlight = 1` for MM, SCC, DF (TZ asks to show them).

## disagreements.csv

Sections (`section` column):
- `agreement_repeat` - pair, repeat, one of the 4 groups (both_correct / only_first_correct /
  only_second_correct / both_wrong), count and share = count / 467 for that repeat.
- `agreement_mean` - the same averaged over the 10 repeats plus `n_unique_union` = patients that
  fell into the group in >= 1 repeat (a patient can be in different groups in different repeats,
  so union counts across groups may exceed 467).
- `error_direction_top10` - for H and for W: the 10 most frequent error directions `y_true->y_pred`
  by mean count over repeats (`count`), with the union of patients that made this error in >= 1
  repeat (`n_unique_union`) and `n_repeats_seen`.
- `mm_agreement_mean` - the 4 groups restricted to the 49 MM patients (share denominator = 49).
- `mm_predicted_as` - for W, H and B: which class the 49 MM patients were predicted as, mean over
  repeats and union of patients ever predicted as that class.

## QC

`checks/errors_oof_qc.csv` - completeness re-check of `predictions/multi_oof.csv` under the TZ:
4670 rows per method (28020 total), unique key (method, repeat, patient_key), no missing required fields,
y_true constant per patient, probabilities in [0, 1] and sum = 1 within 1e-6, `score_type = 'proba'
for all 28020 rows (no raw SVM scores in this file), 467 patients per method per repeat, and block
BAcc recomputed from the OOF matches `metrics/folds.csv`.

