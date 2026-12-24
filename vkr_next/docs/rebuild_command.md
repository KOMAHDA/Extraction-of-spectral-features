# VKR 9.3 - REBUILD COMMANDS (step 24, TZ waves 7-9, section 9.3)

Purpose: reproduce the key tables of waves 7-8 and list, in order, the scripts
of waves 1-6 and of the ITNT acceptance with their `experiment_id`.
**Nothing was executed for this document** - only the existence of every
script path was checked (`exists` column, all TRUE, verified by
`normalisation/vkr9_3_fixation.py`).

Rules observed:

- `itnt_audit/` and `normalisation/results_step1/` are READ-ONLY: rebuilds
  write only into their own output directories; never edit delivered files.
- pre-registration files (`vkr_next/configs/wave9_prereg.yaml`,
  `ensemble.yaml`, `h_vs_h1.yaml`, `w_ablation.yaml`, `spatial.yaml`) are
  read BEFORE computation and are changed only by an explicit AMENDMENT.
- run from the repository root:
  `D:\Projects\Extraction-of-spectral-features\Extraction-of-spectral-features`
- exact CLI flags / working directory of each script: see its docstring and
  the companion log `normalisation/<script>_run.log` (or
  `vkr_next/audit/*.log`).

---

## A. Waves 7-8 - rebuild of the key tables (ordered)

```powershell
# 1) vkr7_reconcile - OOF/ splits/ averaging reconciliation (stage 7.1-7.2)
venv\Scripts\python.exe normalisation\vkr7_reconcile.py
#    -> vkr_next/audit/oof_verification.csv, vkr_next/audit/reconciliation.csv,
#       vkr_next/metrics/aggregation_check.csv

# 2) vkr7_binary - binary discrepancies, K frequencies, release hygiene (7.3)
venv\Scripts\python.exe normalisation\vkr7_binary_reconcile.py
#    -> vkr_next/audit/reconciliation.csv, config_comparison.csv,
#       k_frequencies.csv, vkr_next/release/T1_cohort_clean.csv

# 3) vkr7_ensemble - ensemble H+W, main test vs W, criterion 7.6 (7.4-7.6)
#    (reads configs/ensemble.yaml BEFORE any computation)
venv\Scripts\python.exe normalisation\vkr7_ensemble.py
#    -> vkr_next/metrics/ensemble_oof.csv, paired_folds.csv, ensemble_repeats.csv,
#       ensemble_decision.md, vkr_next/figures/ensemble_delta.png

# 4) vkr81_stability - seed stability of the K=64 dictionary, gate 8.1
venv\Scripts\python.exe normalisation\vkr81_stability.py
#    -> normalisation/vkr_next/metrics/stability.csv, stability_summary.csv,
#       stability_gate.md   (NOTE: written under normalisation/vkr_next/,
#       not the repository-root vkr_next/ - path anomaly, files untouched)
#    -> cache normalisation/results_step1/vkr81_cache/ (NOT in git)

# 5) vkr83_hh1 - H vs H1 from existing OOF (8.3 part 1)
venv\Scripts\python.exe normalisation\vkr83_hh1.py
#    -> vkr_next/metrics/h_vs_h1_paired.csv, h_vs_h1_folds.csv,
#       h_vs_h1_contributions.csv, h_vs_h1_repeats.csv

# 6) vkr83_ablation - W feature ablation, family of 2 with Holm (8.3 part 2)
venv\Scripts\python.exe normalisation\vkr83_ablation.py
#    -> vkr_next/metrics/representation_ablation{,_summary,_tests,_contributions}.csv

# 7) vkr84_recon - feasibility of the full-mask spatial control (8.4 recon)
venv\Scripts\python.exe normalisation\vkr84_recon.py
#    -> vkr_next/audit/spatial_recon.csv, spatial_recon_files.csv

# 8) vkr84_spatial - spatial control, pilot 15 parts + gate (8.4)
#    READ-ONLY dataset: FINAL_MASKS_ALL/*.png, registered_cubes/, pixels/*.npz
venv\Scripts\python.exe normalisation\vkr84_spatial.py
#    -> vkr_next/metrics/spatial_{features,pilot15,summary,by_subgroup,per_class}.csv,
#       spatial_gate.md, vkr_next/figures/spatial_pilot.png
#    -> cache normalisation/results_step1/vkr84_cache/ (NOT in git)

# 9) wave reports (docx of waves 7 and 8)
venv\Scripts\python.exe normalisation\vkr7_report.py
venv\Scripts\python.exe normalisation\vkr8_report.py

# 10) step 9.3 itself (this registry; writes only vkr_next/audit + configs CSV)
venv\Scripts\python.exe normalisation\vkr9_3_fixation.py
```

## B. Waves 1-6 and ITNT acceptance - scripts in order (existence checked, NOT run)

| # | experiment_id | script (normalisation/) | exists | notes |
|---|---|---|---|---|
| 1 | smoke / infra_harness | run_experiment.py | TRUE | OOF harness; smoke only |
| 2 | step15c | step15c_binary.py | TRUE | 900 folds, ~2.9 h CPU; family 9 |
| 3 | step16 | step16_tabpfn_catboost.py | TRUE | GPU (TabPFN cuda) + weight download/licence |
| 4 | step17 | step17_prior_correction.py | TRUE | CPU; families rf_v2_9 / xgb_v2_9 |
| 5 | step19 | step19_extend_h2.py | TRUE | CPU; family 45 |
| 6 | step20 | step20_bag_of_words.py | TRUE | CPU; pixel pool cache |
| 7 | step22 | step22_pseudorgb.py | TRUE | GPU (ResNet18 CUDA); external RGB absent |
| 8 | step25a | step25a_roi_cache.py | TRUE | READ-ONLY registered_cubes + masks; ~0.16 GB out; large disk |
| 9 | step21a | step21a_pairwise.py | TRUE | CPU; 28 pairs x 2 models |
| 10 | step15g | step15g_tech_audit.py | TRUE | CPU; permutation test (nperm flag) |
| 11 | step20b | step20b_k_sweep.py | TRUE | CPU; K sweep, stop rule plateau |
| 12 | step22b | step22b_rgb_fixed.py | TRUE | GPU (CUDA); uses step22 embeddings |
| 13 | step25a_qc | step25a_qc_inputs.py | TRUE | READ-ONLY masks/cubes QC |
| 14 | step21a_oriented | step21a_oriented.py | TRUE | READ-ONLY step21a CSVs |
| 15 | step21b | step21b_specialized.py | TRUE | CPU; screening 15 blocks |
| 16 | step25b | step25b_cnn2d.py | TRUE | GPU RTX 3060 Ti; step25a cache |
| 17 | step20b_fix | step20b_fix.py | TRUE | builds step20b_fix_cache (NOT in git) |
| 18 | step20b_fix_binary | step20b_fix_binary.py | TRUE | family 18 (SVM) + descriptive RF 18 |
| 19 | step15d | step15d_erosion.py | TRUE | READ-ONLY pixels/*.npz + mask PNGs |
| 20 | step15g_fix | step15g_fix.py | TRUE | new permutation protocol per TZ |
| 21 | step19b | step19b_binary.py | TRUE | family 36; closes manual features |
| 22 | step15d_bosw | step15d_bosw.py | TRUE | family 24; cache step15d_bosw_cache (NOT in git) |
| 23 | step25_3d | step25_3d_cnn.py | TRUE | GPU RTX 3060 Ti; step25a cache |
| 24 | step25i | step25i_phases.py | TRUE | GPU; precrop cache (NOT in git) |
| 25 | itnt_input | itnt_audit_input.py | TRUE | READ-ONLY; manifest/cohort |
| 26 | itnt_input | itnt_audit_splits.py | TRUE | READ-ONLY splits checks |
| 27 | itnt_input | itnt_audit_stat.py | TRUE | stat export check |
| 28 | itnt_qc | itnt_qc_section07.py | TRUE | READ-ONLY results_step1 |
| 29 | itnt_base | itnt_baseline_diff.py | TRUE | 8 reference recomputations |
| 30 | itnt_binary | itnt_bin_direction.py | TRUE | score direction checks |
| 31 | itnt_binary | itnt_bin_thresholds.py | TRUE | TZ threshold rule (inner OOF) |
| 32 | itnt_binary | itnt_bin_stats.py | TRUE | binary OOF/summary |
| 33 | itnt_qc_groups_strict | itnt_qc_groups_strict.py | TRUE | STRICT group tables |
| 34 | itnt_multiclass | itnt_multiclass.py | TRUE | main 6-variant experiment, 50 blocks |
| 35 | itnt_stats | itnt_stats_stage05.py | TRUE | five main Holm tests + pre-registration |
| 36 | itnt_errors | itnt_errors.py | TRUE | per-diagnosis errors |
| 37 | itnt_release | itnt_release_tables.py | TRUE | T1-T6 |
| 38 | itnt_release | itnt_release_figures.py | TRUE | F1-F4 (SVG+PNG) |
| 39 | itnt_release | itnt_release_claims.py | TRUE | claims36 |
| 40 | itnt_release | itnt_release_verify.py | TRUE | final verification, 0 FAIL expected |
| 41 | (reports) | vkr7_report.py / vkr8_report.py | TRUE | wave reports docx |

Registry CSV with the same list and machine-checked `exists` values:
`vkr_next/audit/vkr9_3_families.csv` (families) and the existence check is
printed by `normalisation/vkr9_3_fixation.py` (51 listed, 0 missing).

## C. What requires GPU / dataset, and what is NOT in git

**GPU (or heavy runtime):**

- `step16_tabpfn_catboost.py` - TabPFN on cuda + internet for weights.
- `step22_pseudorgb.py`, `step22b_rgb_fixed.py` - ResNet18 on CUDA.
- `step25b_cnn2d.py`, `step25_3d_cnn.py`, `step25i_phases.py` - RTX 3060 Ti,
  AMP, ~40 min each; smoke checks first.
- everything else in sections A/B runs on CPU (RF/SVM/XGB, n_jobs=4).

**Dataset - READ-ONLY inputs (never rewritten):**

- `normalisation/registered_cubes/`, `FINAL_MASKS_ALL/*.png`,
  `normalisation/pixels/*.npz`, `features/features_median_abcde.csv`,
  `skin_norm/`, `alignment_comprehensive_comparison.csv`,
  `normalisation/results_step1/` tables (folds/OOF/tests), `splits.json`.

**Caches NOT in git (per `.gitignore`) - rebuild requires re-running the
own script first:**

- `normalisation/results_step1/step20b_fix_cache/` (W features, version
  `step20b_fix_v1_no_padding`; needed by waves 7-8, itnt, 8.3/8.4),
- `normalisation/results_step1/vkr81_cache/`,
- `normalisation/results_step1/vkr84_cache/`,
- `normalisation/results_step1/step15d_bosw_cache/`,
- `normalisation/results_step1/step25i_phases/`,
- `normalisation/results_step1/step25a_precrop/`,
- `normalisation/results_step1/step20_cache/pixel_pool*.npz`,
- `normalisation/results_step1/*_cache_smoke/`.

Not in git: `venv/`. In git (despite the STATUS note): `itnt_audit/cache/`
(1575 tracked files) and most small caches (step16/17/19/20b/21/25*).

**Path anomaly (recorded, not fixed):** outputs of `vkr81_stability.py`
live in `normalisation/vkr_next/metrics/` instead of the repository-root
`vkr_next/metrics/` (script was run with cwd = `normalisation/`).

## D. Notes

- no experiment of waves 1-8 or 9 was re-run while writing this document;
- wave 9 (subgroups 9.1, melanoma/rare classes 9.2) is described only in
  `vkr_next/configs/wave9_prereg.yaml` (written 24.12.2026 17:55:31, before
  any wave-9 computation); its scripts belong to other agents;
- versions for this state: `vkr_next/configs/vkr9_3_versions.csv`
  (python 3.12.4, numpy 2.5.1, pandas 3.0.5, scipy 1.18.0, sklearn 1.9.0,
  matplotlib 3.11.1, git HEAD 74ee42d, seed=42,
  splits.json sha256 70EC0676...45158F).
