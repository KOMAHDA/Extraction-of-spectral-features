# -*- coding: utf-8 -*-
r"""ITNT TZ section 06 - statistics recheck -> checks/tests_15v.csv.

Block A (family="step15v_15c_h2_vs_base_v9", row_type="holm9_recompute"):
  The NINE comparisons H vs B of step15c are re-derived FROM
  results_step1/step15c_folds.csv: 3 tasks x 3 metrics (auc, pr_auc, sens90);
  the metric of each block is averaged over the 3 models WITHIN the block
  (pivot_table default aggfunc="mean" over the model column, exactly as in
  step15c_binary.py lines 310-327: `piv = gb.pivot_table(index="split",
  columns="feature_set", values=met)`, model column is dropped by the
  aggregation), so the unit of comparison is 50 blocks, NOT 150. Corrected
  (Nadeau-Benjio) paired t-test via s1.corrected_ttest with the mean
  restricted train/test sizes of each task (recomputed from splits.json),
  then Holm over the 9 raw p values. Recomputed p / p_holm are compared with
  results_step1/step15c_tests.csv (family="h2_vs_base") and with the TZ
  expectations for the AUC rows in TZ task order:
      MM_vs_NE 0.0463, MM_vs_rest 0.0097, malignant_vs_benign 0.0616.

Block B (family="step20b_fix_binary_v18_verify"):
  The 18 checks of step 20b-binary (SVM family
  "step20b_fix_binary_3x2x3=18" = 3 tasks x 2 comparisons vs H2 x 3 metrics)
  are verified: p is re-derived from the stored t at df = 49, Holm is
  recomputed over the 18 and compared with the stored p_holm; then the
  H vs HW (fs="h2_bosw") deltas AUC/AP/sens90 are printed as summary rows
  (row_type="hw_delta_summary").

Block C (family="step15c_oldrule_reproduce"): the old threshold rule
(quantile of inner-OOF negatives, predicate score > thr, step15c) reproduced
by itnt_bin_thresholds.py is compared block-by-block with step15c_folds.csv
sens90/spec90 for B/H x SVM/RF - proves the new script's baseline path is
bit-identical to the old protocol.

Block D (family="acceptance_15v"): TZ acceptance rule - if the old test is
NOT reproducible, record the discrepancy and the recommendation to drop the
corresponding significance claim (do NOT tune anything to force a match).

Output: itnt_audit/checks/tests_15v.csv (utf-8).
Run from normalisation/:  ..\venv\Scripts\python.exe itnt_bin_stats.py
Prints are ASCII-only.
"""
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

import step1_protocol as s1

OUT = s1.RESULTS_DIR
ROOT = OUT.parent.parent
AUDIT = ROOT / "itnt_audit"
CHECKS = AUDIT / "checks"

TASKS = ["MM_vs_rest", "MM_vs_NE", "malignant_vs_benign"]
METRICS = ("auc", "pr_auc", "sens90")
TZ_AUC_HOLM = {"MM_vs_NE": 0.0463, "MM_vs_rest": 0.0097,
               "malignant_vs_benign": 0.0616}
TOL_P = 1e-5          # folds/tests CSVs are rounded to 6 decimals, so the
TOL_HOLM = 1e-5       # re-derived t/p carry rounding noise (multiplied by
TOL_T = 1e-3          # the Holm ranks); real methodological differences
                      # would show up orders of magnitude larger
COLS = ["family", "row_type", "task", "metric", "comparison", "n_blocks",
        "t", "p_recomputed", "p_stored", "p_holm_recomputed", "p_holm_stored",
        "match", "note"]


def p(msg):
    print(str(msg).encode("ascii", "replace").decode("ascii"), flush=True)


rows = []


def add(family, row_type, task="", metric="", comparison="", n_blocks="",
        t="", p_re="", p_st="", ph_re="", ph_st="", match="", note=""):
    rows.append(dict(family=family, row_type=row_type, task=task,
                     metric=metric, comparison=comparison, n_blocks=n_blocks,
                     t=t, p_recomputed=p_re, p_stored=p_st,
                     p_holm_recomputed=ph_re, p_holm_stored=ph_st,
                     match=match, note=note))


# ==========================================================================
# Block A: 9 tests of step15c re-derived from step15c_folds.csv
# ==========================================================================
FAM_A = "step15v_15c_h2_vs_base_v9"
folds = pd.read_csv(OUT / "step15c_folds.csv")
stored = pd.read_csv(OUT / "step15c_tests.csv")
st_a = stored[stored.family == "h2_vs_base"].copy()
assert len(st_a) == 9, len(st_a)

ids, X, y, le = s1.load_all()
names = np.array(le.classes_)
splits = s1.get_splits(y, OUT / "splits.json")
assert len(splits) == 50

TASK_CFG = {
    "MM_vs_rest": (("MM",), None),
    "MM_vs_NE": (("MM",), ("MM", "NE")),
    "malignant_vs_benign": (("MM", "BCC", "SCC"), None),
}
NTR, NTE = {}, {}
for task, (pos, cls) in TASK_CFG.items():
    sub = (np.ones(len(y), dtype=bool) if cls is None
           else np.isin(names[y], cls))
    NTR[task] = float(np.mean([int(sub[tr].sum()) for tr, _ in splits]))
    NTE[task] = float(np.mean([int(sub[te].sum()) for _, te in splits]))
    p("[sizes] %s n_train=%.1f n_test=%.1f" % (task, NTR[task], NTE[task]))

a_rows = []
for task in TASKS:
    gb = folds[folds.task == task]
    for met in METRICS:
        piv = gb.pivot_table(index="split", columns="feature_set", values=met)
        assert list(piv.columns) == ["base", "h2"], piv.columns
        va, vb = piv["h2"].values, piv["base"].values
        assert len(va) == 50, len(va)
        d, t, pv = s1.corrected_ttest(va, vb, NTR[task], NTE[task])
        a_rows.append(dict(task=task, metric=met, t=t, p=pv,
                           a_mean=float(va.mean()), b_mean=float(vb.mean())))
holm_a = multipletests([r["p"] for r in a_rows], method="holm")[1]
for r, ph in zip(a_rows, holm_a):
    r["p_holm"] = ph

n_match = 0
for r in a_rows:
    srow = st_a[(st_a.task == r["task"]) & (st_a.metric == r["metric"])]
    assert len(srow) == 1, (r["task"], r["metric"])
    srow = srow.iloc[0]
    dp = abs(r["p"] - float(srow.p))
    dph = abs(r["p_holm"] - float(srow.p_holm))
    dt = abs(r["t"] - float(srow.t))
    ok = dp <= TOL_P and dph <= TOL_HOLM and dt <= TOL_T
    n_match += int(ok)
    note = ("recomputed from step15c_folds.csv (rounded to 6 dp): "
            "|dt|=%.2e |dp|=%.2e |dp_holm|=%.2e; metric averaged over the 3 "
            "models WITHIN each block -> unit = 50 blocks (step15c_binary.py "
            "lines 310-327, pivot_table over columns=feature_set drops the "
            "model dimension by its mean); Holm over the 9 raw p values"
            % (dt, dp, dph))
    if r["metric"] == "auc":
        exp = TZ_AUC_HOLM[r["task"]]
        okz = abs(r["p_holm"] - exp) <= 5e-5
        note += ("; TZ expected p_holm=%.4f (%s) -> %s"
                 % (exp, r["task"], "MATCH" if okz else "MISMATCH"))
        ok = ok and okz
    add(FAM_A, "holm9_recompute", task=r["task"], metric=r["metric"],
        comparison="h2_vs_base", n_blocks=50,
        t="%.6f" % r["t"], p_re="%.6g" % r["p"], p_st="%.6g" % float(srow.p),
        ph_re="%.6g" % r["p_holm"], ph_st="%.6g" % float(srow.p_holm),
        match=str(bool(ok)), note=note)
    p("[15v] %-20s %-7s t=%8.4f p=%.6g (stored %.6g) p_holm=%.6g "
      "(stored %.6g, TZ %s) -> %s"
      % (r["task"], r["metric"], r["t"], r["p"], float(srow.p),
         r["p_holm"], float(srow.p_holm),
         ("%.4f" % TZ_AUC_HOLM[r["task"]]) if r["metric"] == "auc" else "-",
         "OK" if ok else "MISMATCH"))
add(FAM_A, "method_note", match="True",
    note="model combination confirmed in code: step15c_binary.py averages the "
         "metric over SVM/RF/XGBoost_balanced INSIDE each block "
         "(pivot_table default aggfunc=mean), then one paired corrected "
         "t-test per (task, metric) on 50 aligned blocks -> the unit of "
         "comparison is 50, NOT 150; Holm family = 3 tasks x 3 metrics = 9 "
         "(auc, pr_auc, sens90), model column '(mean over 3 models)')")
p("[15v] block A: %d/9 rows match (incl. TZ AUC expectations)" % n_match)

# ==========================================================================
# Block B: 18 checks of step20b-fix-binary
# ==========================================================================
FAM_B = "step20b_fix_binary_v18_verify"
t20 = pd.read_csv(OUT / "step20b_fix_binary_tests.csv")
fam = t20[t20.family == "step20b_fix_binary_3x2x3=18"].copy()
assert len(fam) == 18, len(fam)
assert set(fam.model) == {"SVM"}, set(fam.model)
p_re = 2.0 * stats.t.sf(np.abs(fam.t.values), df=49)
holm_re = multipletests(p_re, method="holm")[1]
n18 = 0
for i, (idx, r) in enumerate(fam.iterrows()):
    dp = abs(p_re[i] - float(r.p))
    dph = abs(holm_re[i] - float(r.p_holm))
    ok = dp <= TOL_P and dph <= TOL_HOLM
    n18 += int(ok)
    add(FAM_B, "holm18_recompute", task=r.task, metric=r.metric,
        comparison="%s_vs_%s" % (r.fs, r.b_label), n_blocks=50,
        t="%.6f" % r.t, p_re="%.6g" % p_re[i], p_st="%.6g" % float(r.p),
        ph_re="%.6g" % holm_re[i], ph_st="%.6g" % float(r.p_holm),
        match=str(bool(ok)),
        note="p re-derived from t at df=49, Holm over the 18 rows of family "
             "'step20b_fix_binary_3x2x3=18' (3 tasks x 2 vs h2 x 3 metrics)")
p("[15v] block B: %d/18 Holm rows match" % n18)

# H vs HW summary (fs = h2_bosw vs h2)
for _, r in fam[fam.fs == "h2_bosw"].iterrows():
    d = float(r.a_mean) - float(r.b_mean)
    ok = abs(d - float(r.delta)) <= 1e-5
    add(FAM_B, "hw_delta_summary", task=r.task, metric=r.metric,
        comparison="HW_vs_H", n_blocks=50, t="%.6f" % r.t,
        p_re="%.6g" % float(r.p), ph_re="%.6g" % float(r.p_holm),
        match=str(bool(ok)),
        note="HW (h2_bosw, %.6f) - H (h2, %.6f) = %+.6f; p_holm=%.4g %s"
             % (float(r.a_mean), float(r.b_mean), d, float(r.p_holm),
                "(significant)" if float(r.p_holm) < 0.05 else "(not "
                "significant)"))
    p("[15v] HW-H %-20s %-7s delta=%+.4f p_holm=%.4g"
      % (r.task, r.metric, d, float(r.p_holm)))

# ==========================================================================
# Block C: old threshold rule reproduced by itnt_bin_thresholds.py
# ==========================================================================
FAM_C = "step15c_oldrule_reproduce"
thr_path = AUDIT / "metrics" / "thresholds.csv"
if thr_path.exists():
    thr = pd.read_csv(thr_path)
    old = thr[thr.rule == "old_quantile90_gt"]
    worst = 0.0
    for task in TASKS:
        for fs, m in (("base", "SVM"), ("base", "RF"), ("h2", "SVM"),
                      ("h2", "RF")):
            method = "B" if fs == "base" else "H"
            a = old[(old.task == task) & (old.method == method) &
                    (old.model == m)].sort_values("split")
            b = folds[(folds.task == task) & (folds.feature_set == fs) &
                      (folds.model == m)].sort_values("split")
            assert len(a) == len(b) == 50, (task, fs, m, len(a), len(b))
            ds = float(np.abs(a.test_sens.values - b.sens90.values).max())
            dc = float(np.abs(a.test_spec.values - b.spec90.values).max())
            worst = max(worst, ds, dc)
            add(FAM_C, "oldrule_reproduce", task=task, metric="sens90/spec90",
                comparison="%s/%s" % (method, m), n_blocks=50,
                match=str(ds <= 2e-6 and dc <= 2e-6),
                note="old rule (quantile(oof_neg,0.90), score > thr) from "
                     "itnt_bin_thresholds.py vs step15c_folds.csv: "
                     "max|dsens|=%.2e max|dspec|=%.2e" % (ds, dc))
    # AUC/AP of the new script vs step15c_summary (means, 4-dp rounding)
    summ_new = pd.read_csv(AUDIT / "metrics" / "binary_summary.csv")
    summ_old = pd.read_csv(OUT / "step15c_summary.csv")
    worst_auc = 0.0
    for task in TASKS:
        for fs, m in (("base", "SVM"), ("base", "RF"), ("h2", "SVM"),
                      ("h2", "RF")):
            method = "B" if fs == "base" else "H"
            an = summ_new[(summ_new.task == task) &
                          (summ_new.method == method) &
                          (summ_new.model == m)].iloc[0]
            ao = summ_old[(summ_old.task == task) &
                          (summ_old.feature_set == fs) &
                          (summ_old.model == m)].iloc[0]
            d1 = abs(float(an.auc_mean) - float(ao.auc_mean))
            d2 = abs(float(an.ap_mean) - float(ao.pr_auc_mean))
            worst_auc = max(worst_auc, d1, d2)
    add(FAM_C, "oldrule_reproduce", metric="auc/ap means",
        comparison="B,H x SVM,RF", n_blocks=50,
        match=str(worst_auc <= 1e-4),
        note="binary_summary.csv auc_mean/ap_mean vs step15c_summary.csv "
             "(4-dp rounding): max diff=%.2e" % worst_auc)
    p("[15v] block C: old-rule sens/spec max diff=%.2e, AUC/AP means "
      "max diff=%.2e" % (worst, worst_auc))
else:
    add(FAM_C, "oldrule_reproduce", match="SKIPPED",
        note="itnt_audit/metrics/thresholds.csv not found - run "
             "itnt_bin_thresholds.py first")

# ==========================================================================
# Block D: acceptance (TZ line 135)
# ==========================================================================
all_ok = (n_match == 9) and (n18 == 18)
add("acceptance_15v", "acceptance", n_blocks=9, match=str(all_ok),
    note=("9/9 step15c tests reproduced (p and p_holm, incl. TZ AUC "
          "expectations 0.0097/0.0463/0.0616) and 18/18 step20b-binary Holm "
          "values verified -> the significance claims may be kept as they "
          "are"
          if all_ok else
          "DISCREPANCY: the old test is NOT reproducible - do NOT tune the "
          "numbers; per TZ remove the corresponding significance claim from "
          "the article and record the difference in this file"))
p("[15v] acceptance: %s" % ("PASS" if all_ok else "FAIL"))

df = pd.DataFrame(rows, columns=COLS)
CHECKS.mkdir(parents=True, exist_ok=True)
df.to_csv(CHECKS / "tests_15v.csv", index=False, encoding="utf-8")
p("[save] %s (%d rows)" % (str(CHECKS / "tests_15v.csv"), len(df)))
p("DONE itnt_bin_stats")
