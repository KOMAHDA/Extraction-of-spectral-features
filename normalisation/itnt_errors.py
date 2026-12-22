# -*- coding: utf-8 -*-
r"""ITNT audit, section 06 (multiclass part) -- PER-DIAGNOSIS ERROR ANALYSIS.

Task text: ..\ITNT_..._proverka_rezultatov.txt, section "06 / 05 ERRORS BY
DIAGNOSIS" (rows 96-107, read literally; binary section 07 is NOT handled
here).

Input (read-only):
    predictions/multi_oof.csv  28020 rows = 6 methods (B,H,W,HW,Wcv,H1)
        x 467 patients x 10 repeats; columns task, method, repeat, fold,
        patient_key, y_true, y_pred, score_type, seed, config_hash,
        p_NE..p_SCC, chosen_K.
    metrics/folds.csv          stage 04 block metrics (method, split_id,
        acc, bacc, f1, missing_class, chosen_K) -- used only for the
        additivity cross-check of class contributions.

Class order is FIXED in every table: NE, BCC, SK, PP, MM, HE, DF, SCC
(never alphabetical).  Rows of confusion matrices = true diagnosis,
columns = predicted diagnosis, in that order.

Outputs (NEW files only, itnt_audit/):
    checks/errors_oof_qc.csv          completeness re-check of the OOF
    metrics/confusion_counts.csv      per (method, repeat) 8x8 integer
                                      matrices, long format
    metrics/confusion_rates.csv       each row / n_patients of the class,
                                      mean +- sd over the 10 repeats
    metrics/per_class.csv             TP/FP/FN/TN, Recall/Precision/F1
                                      (mean over repeats) + unique-patient
                                      (union) counts
    metrics/class_contributions.csv   additivity of the per-class recall
                                      gains for pairs (W,H) and (H,B)
    metrics/disagreements.csv         4 agreement groups per repeat, top-10
                                      error directions (H and W), melanoma
                                      (MM) breakdown
    checks/errors_definitions.md      every definition (union vs mean,
                                      zero_division, class order, blocks)

No existing file is modified by this script (the experiments_log.md entry
is appended by the agent afterwards).

Run from normalisation/:
    ..\venv\Scripts\python.exe -u itnt_errors.py
Prints ASCII-only.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
AUD = ROOT / "itnt_audit"
PRED = AUD / "predictions" / "multi_oof.csv"
FOLDS_CSV = AUD / "metrics" / "folds.csv"
METR = AUD / "metrics"
CHK = AUD / "checks"

CLASSES = ["NE", "BCC", "SK", "PP", "MM", "HE", "DF", "SCC"]  # TZ order!
PROB_COLS = ["p_" + c for c in CLASSES]
REQUIRED = ["task", "method", "repeat", "fold", "patient_key", "y_true",
            "y_pred", "score_type", "seed", "config_hash"]
HIGHLIGHT = {"MM", "SCC", "DF"}
METHODS = ["B", "H", "H1", "HW", "W", "Wcv"]
PAIRS = [("W", "H"), ("H", "B")]          # (first, second)
GROUPS = ["both_correct", "only_first_correct", "only_second_correct",
          "both_wrong"]
N_REPEATS = 10
N_PATIENTS = 467
TOL = 1e-6


def p(msg):
    print(msg, flush=True)                # ASCII-only messages


def counts_long(df, by):
    """8x8 confusion counts for every group key in `by`, long format."""
    rows = []
    for keys, g in df.groupby(by, sort=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        ct = pd.crosstab(g["y_true"], g["y_pred"])
        ct = ct.reindex(index=CLASSES, columns=CLASSES, fill_value=0)
        for tc in CLASSES:
            for pc in CLASSES:
                rec = dict(zip(by, keys))
                rec.update(y_true_class=tc, y_pred_class=pc,
                           count=int(ct.loc[tc, pc]))
                rows.append(rec)
    return pd.DataFrame(rows, columns=list(by) + ["y_true_class",
                                                  "y_pred_class", "count"])


# ---------------------------------------------------------------- 1. QC
def qc(df):
    rows = []

    def add(name, ok, detail):
        rows.append(dict(check=name, ok=int(bool(ok)), detail=detail))

    add("rows_total", len(df) == 28020,
        "got=%d expected=28020" % len(df))
    sizes = df.groupby("method").size()
    add("rows_per_method_4670",
        bool((sizes == 4670).all()) and set(sizes.index) == set(METHODS),
        "got=" + ",".join("%s=%d" % kv for kv in sizes.sort_index().items()))
    dup = int(df.duplicated(["method", "repeat", "patient_key"]).sum())
    add("unique_method_repeat_patient", dup == 0, "duplicates=%d" % dup)
    miss = df[REQUIRED].isna().sum().sum()
    add("no_missing_required_fields", miss == 0, "missing=%d" % miss)
    lab_per_key = df.groupby("patient_key")["y_true"].nunique()
    add("y_true_constant_per_patient", bool((lab_per_key == 1).all()),
        "patients with >1 label=%d" % int((lab_per_key > 1).sum()))
    cohort = (df.drop_duplicates("patient_key")["y_true"]
                .value_counts().reindex(CLASSES))
    cohort_str = ",".join("%s=%d" % (k, int(v)) for k, v in cohort.items())
    add("cohort_counts", int(cohort.sum()) == N_PATIENTS
        and bool((cohort > 0).all()), cohort_str)
    per_mr = df.groupby(["method", "repeat"])["patient_key"].nunique()
    add("each_method_repeat_467_patients",
        bool((per_mr == N_PATIENTS).all()),
        "min=%d max=%d" % (per_mr.min(), per_mr.max()))
    per_m = df.groupby("method")["patient_key"].nunique()
    add("each_method_467_patients", bool((per_m == N_PATIENTS).all()),
        "min=%d max=%d" % (per_m.min(), per_m.max()))
    rep = df.groupby("method")["repeat"].nunique()
    add("each_method_10_repeats", bool((rep == N_REPEATS).all()),
        "min=%d max=%d" % (rep.min(), rep.max()))
    st = sorted(df["score_type"].unique().tolist())
    add("score_type_proba_all_rows", st == ["proba"],
        "values=%s (no raw SVM scores in this file)" % st)
    pr = df[PROB_COLS]
    add("probas_in_0_1", bool((pr.min().min() >= 0.0)
                              and (pr.max().max() <= 1.0)),
        "min=%.6g max=%.6g" % (pr.min().min(), pr.max().max()))
    dev = (pr.sum(axis=1) - 1.0).abs().max()
    add("probas_sum_1_tol_1e-6", bool(dev <= TOL),
        "max|sum-1|=%.3g" % dev)
    add("prob_column_order_NE_BCC_SK_PP_MM_HE_DF_SCC",
        [c[2:] for c in PROB_COLS] == CLASSES, ",".join(c[2:] for c in PROB_COLS))
    bad_pred = int((~df["y_pred"].isin(CLASSES)).sum())
    add("y_pred_in_class_set", bad_pred == 0, "bad=%d" % bad_pred)
    add("methods_set", sorted(df["method"].unique().tolist()) == sorted(METHODS),
        ",".join(sorted(df["method"].unique().tolist())))
    folds_ok = sorted(df["fold"].unique().tolist()) == [0, 1, 2, 3, 4]
    add("fold_values_0_4", folds_ok,
        "values=%s" % sorted(df["fold"].unique().tolist()))
    # cross-check with stage-04 folds.csv: recompute block BAcc from OOF
    fo = pd.read_csv(FOLDS_CSV)
    blk = df.copy()
    blk["split_id"] = blk["repeat"] * 5 + blk["fold"]
    rec = []
    for (m, sid), g in blk.groupby(["method", "split_id"]):
        ct = pd.crosstab(g["y_true"], g["y_pred"]).reindex(
            index=CLASSES, columns=CLASSES, fill_value=0)
        r = np.diag(ct.values) / ct.values.sum(axis=1)
        rec.append(dict(method=m, split_id=sid, bacc_oof=float(r.mean())))
    rec = pd.DataFrame(rec)
    mm = fo.merge(rec, on=["method", "split_id"], validate="one_to_one")
    dmax = float((mm["bacc"] - mm["bacc_oof"]).abs().max())
    add("block_bacc_matches_folds_csv", dmax <= TOL,
        "max|bacc_folds-bacc_oof|=%.3g over %d blocks" % (dmax, len(mm)))
    missc = int(fo["missing_class"].sum())
    add("folds_missing_class_zero", missc == 0,
        "missing_class sum=%d (8-class comparison never blocked)" % missc)

    out = pd.DataFrame(rows, columns=["check", "ok", "detail"])
    out.to_csv(CHK / "errors_oof_qc.csv", index=False, encoding="utf-8")
    p("[save] checks/errors_oof_qc.csv rows=%d all_ok=%d"
      % (len(out), int(out["ok"].all())))
    return out


# ------------------------------------------------- 2. confusion matrices
def confusion(df):
    cc = counts_long(df, ["method", "repeat"])
    # --- integrity: every matrix sums to 467, rows to the cohort
    tot = cc.groupby(["method", "repeat"])["count"].sum()
    ok_tot = bool((tot == N_PATIENTS).all())
    n_class = (df.drop_duplicates("patient_key")["y_true"]
                 .value_counts().reindex(CLASSES).astype(int))
    rows_ok = True
    for (m, r), g in cc.groupby(["method", "repeat"]):
        rs = g.groupby("y_true_class")["count"].sum().reindex(CLASSES)
        if not (rs.values == n_class.values).all():
            rows_ok = False
    p("[check] confusion matrices: all 60 sum=467 -> %s ; row sums == "
      "cohort -> %s" % (ok_tot, rows_ok))
    assert ok_tot and rows_ok, "confusion matrix integrity failed"
    cc["n_patients"] = cc["y_true_class"].map(n_class)
    cc.to_csv(METR / "confusion_counts.csv", index=False, encoding="utf-8")
    p("[save] metrics/confusion_counts.csv rows=%d (6 methods x 10 repeats "
      "x 8 x 8, order NE..SCC)" % len(cc))

    # --- rates: row / n_patients of the class, then mean +- sd over repeats
    cc["rate"] = cc["count"] / cc["n_patients"]
    rates = (cc.groupby(["method", "y_true_class", "y_pred_class"], sort=True)
               .agg(rate_mean=("rate", "mean"),
                    rate_sd=("rate", "std"),
                    n_patients=("n_patients", "first"))
               .reset_index())
    rates["rate_sd"] = rates["rate_sd"].fillna(0.0)
    rates = rates[["method", "y_true_class", "y_pred_class", "rate_mean",
                   "rate_sd", "n_patients"]]
    rates.to_csv(METR / "confusion_rates.csv", index=False, encoding="utf-8")
    p("[save] metrics/confusion_rates.csv rows=%d "
      "(mean +- sd over 10 repeats)" % len(rates))
    return cc, rates, n_class


# ------------------------------------------------------- 3. per class
def per_class(df, cc, n_class):
    sub = cc[cc["y_true_class"] == cc["y_pred_class"]][
        ["method", "repeat", "y_true_class", "count"]]
    sub = sub.rename(columns={"y_true_class": "cls", "count": "tp"})
    row = (cc.groupby(["method", "repeat", "y_true_class"])["count"].sum()
             .reset_index().rename(columns={"y_true_class": "cls",
                                            "count": "row_sum"}))
    col = (cc.groupby(["method", "repeat", "y_pred_class"])["count"].sum()
             .reset_index().rename(columns={"y_pred_class": "cls",
                                            "count": "col_sum"}))
    m = sub.merge(row, on=["method", "repeat", "cls"]).merge(
        col, on=["method", "repeat", "cls"], how="left").fillna(
        {"col_sum": 0})
    m["fp"] = m["col_sum"] - m["tp"]
    m["fn"] = m["row_sum"] - m["tp"]
    m["tn"] = N_PATIENTS - m["row_sum"] - m["fp"]
    # per-repeat metrics, then mean +- sd over repeats
    with np.errstate(divide="ignore", invalid="ignore"):
        m["recall"] = m["tp"] / m["row_sum"]          # always defined
        # Precision: NaN when the class was not predicted at all in this
        # repeat (zero_division -> NaN, see checks/errors_definitions.md)
        m["precision"] = np.where(m["tp"] + m["fp"] > 0,
                                  m["tp"] / (m["tp"] + m["fp"]), np.nan)
        # F1: sklearn zero_division=0
        den = 2 * m["tp"] + m["fp"] + m["fn"]
        m["f1"] = np.where(den > 0, 2 * m["tp"] / den, 0.0)

    agg = (m.groupby(["method", "cls"])
             .agg(tp_mean=("tp", "mean"), tp_sd=("tp", "std"),
                  fn_mean=("fn", "mean"), fp_mean=("fp", "mean"),
                  tn_mean=("tn", "mean"),
                  recall_mean=("recall", "mean"), recall_sd=("recall", "std"),
                  precision_mean=("precision", "mean"),
                  precision_sd=("precision", "std"),
                  f1_mean=("f1", "mean"), f1_sd=("f1", "std"))
             .reset_index())
    pred_reps = (m.assign(pred=m["tp"] + m["fp"])
                   .groupby(["method", "cls"])["pred"]
                   .apply(lambda s: int((s > 0).sum()))
                   .rename("n_repeats_predicted").reset_index())
    agg = agg.merge(pred_reps, on=["method", "cls"])

    # unique-patient (union over repeats) counts
    u = []
    for meth in METHODS:
        dm = df[df["method"] == meth]
        for c in CLASSES:
            true_c = dm[dm["y_true"] == c]
            pred_c = dm[dm["y_pred"] == c]
            tp_u = true_c[true_c["y_pred"] == c]["patient_key"].nunique()
            fn_u = true_c[true_c["y_pred"] != c]["patient_key"].nunique()
            fp_u = pred_c[pred_c["y_true"] != c]["patient_key"].nunique()
            n_c = int(n_class[c])
            u.append(dict(method=meth, cls=c, n_patients=n_c,
                          tp_unique_ever_correct=tp_u,
                          fn_unique_ever_wrong=fn_u,
                          fp_unique_ever_false_alarm=fp_u,
                          tn_unique_never_predicted=(N_PATIENTS - n_c) - fp_u))
    u = pd.DataFrame(u)
    out = u.merge(agg, on=["method", "cls"], validate="one_to_one")
    out["never_predicted"] = (out["n_repeats_predicted"] == 0).astype(int)
    # Precision undefined (empty) when the class was never predicted
    out["precision_mean"] = out["precision_mean"].where(
        out["never_predicted"] == 0, np.nan)
    out["precision_sd"] = out["precision_sd"].where(
        out["never_predicted"] == 0, np.nan)
    out["highlight"] = out["cls"].isin(HIGHLIGHT).astype(int)
    out = out.rename(columns={"cls": "y_true_class"})
    cols = ["method", "y_true_class", "n_patients", "tp_mean", "tp_sd",
            "fp_mean", "fn_mean", "tn_mean", "recall_mean", "recall_sd",
            "precision_mean", "precision_sd", "f1_mean", "f1_sd",
            "n_repeats_predicted", "never_predicted",
            "tp_unique_ever_correct", "fn_unique_ever_wrong",
            "fp_unique_ever_false_alarm", "tn_unique_never_predicted",
            "highlight"]
    out = out[cols].sort_values(["method", "y_true_class"],
                                key=lambda s: s.map(
                                    {c: i for i, c in enumerate(CLASSES)})
                                if s.name == "y_true_class" else s)
    out.to_csv(METR / "per_class.csv", index=False, encoding="utf-8")
    p("[save] metrics/per_class.csv rows=%d (6 methods x 8 classes); "
      "never_predicted classes: %s"
      % (len(out), out[out["never_predicted"] == 1]
         [["method", "y_true_class"]].to_dict("records")))
    # consistency: recall_mean must equal the confusion_rates diagonal
    return out, m


# ------------------------------------------- 4. class contributions
def contributions(df, n_class):
    fo = pd.read_csv(FOLDS_CSV)
    blk = df.copy()
    blk["split_id"] = blk["repeat"] * 5 + blk["fold"]
    cb = counts_long(blk, ["method", "split_id"])
    cb["row_sum"] = cb.groupby(["method", "split_id", "y_true_class"])[
        "count"].transform("sum")
    cb["recall"] = np.where(cb["row_sum"] > 0,
                            cb["count"] / cb["row_sum"], np.nan)
    diag = cb[cb["y_true_class"] == cb["y_pred_class"]]

    rows = []
    checks = []
    for first, second in PAIRS:
        sel = diag[diag["method"].isin([first, second])]
        piv = sel.pivot_table(index=["split_id", "y_true_class"],
                              columns="method", values="recall")
        d = (piv[first] - piv[second]).dropna()   # MultiIndex (split, class)
        d = d.reindex(pd.MultiIndex.from_product(
            [sorted(d.index.get_level_values("split_id").unique()), CLASSES],
            names=["split_id", "y_true_class"]))
        assert not d.isna().any(), "missing recall block for %s" % pair
        n_blocks = d.index.get_level_values("split_id").nunique()
        contrib = d.groupby(level="y_true_class").mean().reindex(CLASSES) / 8.0
        d_mean = d.groupby(level="y_true_class").mean().reindex(CLASSES)
        d_sd = d.groupby(level="y_true_class").std(ddof=1).reindex(CLASSES)
        sum_c = float(contrib.sum())
        fa = fo[fo["method"] == first].set_index("split_id")["bacc"]
        fb = fo[fo["method"] == second].set_index("split_id")["bacc"]
        delta_folds = float((fa - fb).mean())
        # same quantity recomputed from the OOF predictions
        bacc_oof = (diag[diag["method"] == first].pivot(
            index="split_id", columns="y_true_class", values="recall")
            .reindex(columns=CLASSES).mean(axis=1))
        bacc_oof2 = (diag[diag["method"] == second].pivot(
            index="split_id", columns="y_true_class", values="recall")
            .reindex(columns=CLASSES).mean(axis=1))
        delta_oof = float((bacc_oof - bacc_oof2).mean())
        diff = sum_c - delta_folds
        pair = "%s-%s" % (first, second)
        for c in CLASSES:
            rows.append(dict(
                pair=pair, y_true_class=c,
                d_mean_over_blocks=float(d_mean[c]),
                d_sd_over_blocks=float(d_sd[c]),
                contribution=float(contrib[c]),
                highlight=int(c in HIGHLIGHT),
                n_blocks=n_blocks,
                sum_contributions=sum_c,
                delta_bacc_from_folds=delta_folds,
                diff=diff,
                delta_bacc_from_oof=delta_oof,
                diff_oof=sum_c - delta_oof))
        checks.append((pair, n_blocks, sum_c, delta_folds, diff, delta_oof))
        p("[contrib] %s: sum(contributions)=%.12f  mean dBAcc(folds)=%.12f  "
          "diff=%.3g (n_blocks=%d, dBacc(OOF)=%.12f, diff_oof=%.3g)"
          % (pair, sum_c, delta_folds, diff, n_blocks, delta_oof,
             sum_c - delta_oof))
        assert abs(diff) <= TOL, "additivity failed for %s: %g" % (pair, diff)

    out = pd.DataFrame(rows)
    out.to_csv(METR / "class_contributions.csv", index=False, encoding="utf-8")
    p("[save] metrics/class_contributions.csv rows=%d (2 pairs x 8 classes)"
      % len(out))
    return out


# ------------------------------------------------- 5. disagreements
def _agreement_long(dm, first, second, restrict=None):
    """Patient-level 4-group membership per repeat for a method pair."""
    a = dm[dm["method"] == first][["repeat", "patient_key", "y_true", "y_pred"]]
    b = dm[dm["method"] == second][["repeat", "patient_key", "y_pred"]]
    m = a.merge(b, on=["repeat", "patient_key"], suffixes=("_f", "_s"),
                validate="one_to_one")
    if restrict == "MM":
        m = m[m["y_true"] == "MM"]
    ok_f = m["y_pred_f"] == m["y_true"]
    ok_s = m["y_pred_s"] == m["y_true"]
    m["group"] = np.select(
        [ok_f & ok_s, ok_f & ~ok_s, ~ok_f & ok_s],
        [GROUPS[0], GROUPS[1], GROUPS[2]], default=GROUPS[3])
    return m


def disagreements(df):
    rows = []
    denom = N_PATIENTS

    # --- (a) 4 agreement groups per repeat + mean + union over repeats
    for first, second in PAIRS:
        pair = "%s-%s" % (first, second)
        m = _agreement_long(df, first, second)
        assert len(m) == N_REPEATS * denom
        per_rep = (m.groupby(["repeat", "group"]).size()
                    .unstack(fill_value=0).reindex(columns=GROUPS,
                                                    fill_value=0))
        for r in per_rep.index:
            for g in GROUPS:
                cnt = int(per_rep.loc[r, g])
                rows.append(dict(section="agreement_repeat", pair=pair,
                                 method="", repeat=int(r), key=g,
                                 count=cnt, share=cnt / denom,
                                 n_unique_union=np.nan, note=""))
        mean_cnt = per_rep.mean()
        union = m.groupby("group")["patient_key"].nunique().reindex(GROUPS,
                                                                    fill_value=0)
        for g in GROUPS:
            rows.append(dict(
                section="agreement_mean", pair=pair, method="", repeat="mean",
                key=g, count=float(mean_cnt[g]),
                share=float(mean_cnt[g]) / denom,
                n_unique_union=int(union[g]),
                note="count/share = mean over 10 repeats; n_unique_union = "
                     "patients in this group in >=1 repeat (union)"))
        p("[disag] %s: mean counts %s ; union %s"
          % (pair,
             ",".join("%s=%.2f" % (g, mean_cnt[g]) for g in GROUPS),
             ",".join("%s=%d" % (g, union[g]) for g in GROUPS)))

    # --- (b) top-10 error directions for H and for W
    for meth in ["H", "W"]:
        # full 10 x 8 x 8 counts (zeros included) -> unbiased mean over
        # the 10 repeats for every error direction
        cc_m = counts_long(df[df["method"] == meth], ["repeat"])
        err = cc_m[cc_m["y_true_class"] != cc_m["y_pred_class"]].copy()
        means = (err.groupby(["y_true_class", "y_pred_class"])["count"].mean()
                 .rename("mean_count").sort_values(ascending=False))
        n_rep_seen = (err[err["count"] > 0]
                      .groupby(["y_true_class", "y_pred_class"])["repeat"]
                      .nunique().rename("n_repeats_seen"))
        e = df[(df["method"] == meth) & (df["y_pred"] != df["y_true"])]
        union = (e.groupby(["y_true", "y_pred"])["patient_key"].nunique()
                 .rename("uniq"))
        top = means.head(10).reset_index().rename(
            columns={"y_true_class": "y_true", "y_pred_class": "y_pred"})
        top = top.merge(union, on=["y_true", "y_pred"], how="left")
        top = top.merge(n_rep_seen.reset_index().rename(
            columns={"y_true_class": "y_true", "y_pred_class": "y_pred"}),
            on=["y_true", "y_pred"], how="left")
        for _, r in top.iterrows():
            key = "%s->%s" % (r["y_true"], r["y_pred"])
            rows.append(dict(
                section="error_direction_top10", pair="", method=meth,
                repeat="mean", key=key, count=float(r["mean_count"]),
                share=float(r["mean_count"]) / denom,
                n_unique_union=int(r["uniq"]),
                note="mean count over 10 repeats; n_unique_union = patients "
                     "with this error in >=1 repeat; n_repeats_seen=%d"
                     % int(r["n_repeats_seen"])))
        p("[disag] %s top-10 errors: %s"
          % (meth, "; ".join("%s->%s=%.2f" % (r["y_true"], r["y_pred"],
                                              r["mean_count"])
                             for _, r in top.iterrows())))

    # --- (c) melanoma (MM) breakdown
    for first, second in PAIRS:
        pair = "%s-%s" % (first, second)
        m = _agreement_long(df, first, second, restrict="MM")
        n_mm = m["patient_key"].nunique()
        per_rep = (m.groupby(["repeat", "group"]).size()
                    .unstack(fill_value=0).reindex(columns=GROUPS,
                                                    fill_value=0))
        mean_cnt = per_rep.mean()
        union = m.groupby("group")["patient_key"].nunique().reindex(GROUPS,
                                                                    fill_value=0)
        for g in GROUPS:
            rows.append(dict(
                section="mm_agreement_mean", pair=pair, method="",
                repeat="mean", key=g, count=float(mean_cnt[g]),
                share=float(mean_cnt[g]) / n_mm,
                n_unique_union=int(union[g]),
                note="among the %d MM patients; count/share = mean over 10 "
                     "repeats; n_unique_union = MM patients in this group "
                     "in >=1 repeat (union)" % n_mm))
        p("[disag] %s MM patients (n=%d): %s | union %s"
          % (pair, n_mm,
             ",".join("%s=%.2f" % (g, mean_cnt[g]) for g in GROUPS),
             ",".join("%s=%d" % (g, union[g]) for g in GROUPS)))

    for meth in ["W", "H", "B"]:
        e = df[(df["method"] == meth) & (df["y_true"] == "MM")]
        n_mm = e["patient_key"].nunique()
        per_rep = (e.groupby(["repeat", "y_pred"]).size()
                    .unstack(fill_value=0).reindex(columns=CLASSES,
                                                    fill_value=0))
        mean_cnt = per_rep.mean()
        union = e.groupby("y_pred")["patient_key"].nunique().reindex(CLASSES,
                                                                     fill_value=0)
        for c in CLASSES:
            rows.append(dict(
                section="mm_predicted_as", pair="", method=meth,
                repeat="mean", key=c, count=float(mean_cnt[c]),
                share=float(mean_cnt[c]) / n_mm,
                n_unique_union=int(union[c]),
                note="MM patients predicted as this class; count/share = "
                     "mean over 10 repeats; n_unique_union = MM patients "
                     "ever predicted as this class (union)"))
        p("[disag] %s MM predicted as: %s"
          % (meth, ",".join("%s=%.2f" % (c, mean_cnt[c]) for c in CLASSES)))

    out = pd.DataFrame(rows, columns=["section", "pair", "method", "repeat",
                                      "key", "count", "share",
                                      "n_unique_union", "note"])
    out.to_csv(METR / "disagreements.csv", index=False, encoding="utf-8")
    p("[save] metrics/disagreements.csv rows=%d" % len(out))
    return out


# ------------------------------------------------------ definitions
def write_definitions(n_class, qc_out, contrib_out):
    lines = []
    a = lines.append
    a("# Errors by diagnosis - definitions (ITNT section 06 / 05)")
    a("")
    a("Script: `normalisation/itnt_errors.py` (experiment_id "
      "`itnt_errors`).")
    a("All outputs are NEW files; nothing existing was modified.")
    a("")
    a("## Class order")
    a("")
    a("Fixed in EVERY table: **NE, BCC, SK, PP, MM, HE, DF, SCC** "
      "(TZ order, not alphabetical).")
    a("In `confusion_counts.csv` / `confusion_rates.csv` rows "
      "(`y_true_class`) are the true diagnosis,")
    a("columns (`y_pred_class`) the predicted one.")
    a("")
    a("## Unit of observation")
    a("")
    a("- *block* = one external test part = `(method, repeat, fold)`, "
      "`split_id = repeat * 5 + fold` (50 blocks), ~93 patients.")
    a("- *repeat* = 5 blocks pooled on the same 467 patients "
      "(each patient appears exactly once per repeat, 10 repeats).")
    a("- *cohort*: " + ", ".join("%s=%d" % (c, int(n_class[c]))
                                 for c in CLASSES) + " (467 patients).")
    a("")
    a("## mean vs union (the key reporting rule)")
    a("")
    a("- **mean (over repeats)**: an integer count from ONE confusion "
      "matrix, averaged over the 10 repeats.")
    a("  A patient therefore contributes up to 10 times; means are used "
      "for rates/shares.")
    a("- **unique / union**: the number of DISTINCT `patient_key` that "
      "satisfied the condition in")
    a("  **at least one** of the 10 repeats (union over repeats). This is "
      "the number that must be")
    a("  quoted as 'patients' in the article - e.g. SCC is 9 patients, "
      "never 90 repeat-level forecasts.")
    a("- Column names say which is which: `*_mean` = mean over repeats, "
      "`n_unique_union` / `*_unique_*` = union of patients.")
    a("")
    a("## per_class.csv")
    a("")
    a("- `n_patients` - patients of the class in the cohort "
      "(repeat-invariant).")
    a("- `tp_mean, fp_mean, fn_mean, tn_mean` - per-repeat counts "
      "(from `confusion_counts.csv`) averaged over 10 repeats;")
    a("  `tn_mean = 467 - n_patients - fp_mean` per repeat.")
    a("- `recall_mean/sd, precision_mean/sd, f1_mean/sd` - the metric is "
      "computed per repeat first, then mean and")
    a("  sample sd (ddof=1) over the 10 repeats. `recall_mean` equals the "
      "diagonal of `confusion_rates.csv`.")
    a("- Unique-patient columns (union over repeats):")
    a("  - `tp_unique_ever_correct` - patients of the class predicted "
      "correctly in >= 1 repeat;")
    a("  - `fn_unique_ever_wrong` - patients of the class predicted "
      "incorrectly in >= 1 repeat;")
    a("  - `fp_unique_ever_false_alarm` - patients of OTHER classes "
      "predicted as this class in >= 1 repeat;")
    a("  - `tn_unique_never_predicted` - patients of other classes NEVER "
      "predicted as this class in any repeat")
    a("    (= 467 - n_patients - fp_unique_ever_false_alarm).")
    a("- `n_repeats_predicted` - repeats in which the class was predicted "
      "at least once; `never_predicted = 1`")
    a("  when it is 0 (then `precision_mean/sd` are left EMPTY).")
    a("")
    a("## zero_division rule (single, explicit)")
    a("")
    a("- Recall = TP / (TP + FN); the denominator is `n_patients > 0` in "
      "every repeat -> always defined.")
    a("- Precision = TP / (TP + FP); if TP + FP = 0 in a repeat the value "
      "is **NaN** (undefined), NOT 0.")
    a("  `precision_mean` is the mean over repeats where it is defined; "
      "if it is defined in no repeat,")
    a("  the cell is left empty and `never_predicted = 1`.")
    a("- F1 = 2TP / (2TP + FP + FN) with **sklearn `zero_division=0`**: "
      "a zero denominator yields 0 (never happens")
    a("  here because every class is present in every repeat, but the rule "
      "is fixed in advance).")
    a("- Balanced accuracy per block = mean of the 8 recalls "
      "(`missing_class = 0` in all 6 x 50 blocks of")
    a("  `metrics/folds.csv`, so the 8-class comparison is never blocked).")
    a("")
    a("## confusion_rates.csv")
    a("")
    a("Each cell of a repeat matrix is divided by the number of patients "
      "of its `y_true_class`")
    a("(row normalisation), then averaged over the 10 repeats "
      "(`rate_mean`) with sample sd (`rate_sd`);")
    a("`n_patients` repeats the class size. Rows sum to 1.0 in mean.")
    a("")
    a("## class_contributions.csv")
    a("")
    a("For a pair (first, second) and class c, inside EACH of the 50 "
      "blocks:")
    a("`d_c(block) = recall_first(c, block) - recall_second(c, block)` "
      "(recalls recomputed from the OOF counts),")
    a("`contribution_c = mean_over_blocks(d_c) / 8`. Then")
    a("`sum_contributions` over the 8 classes must equal")
    a("`delta_bacc_from_folds = mean_over_blocks(bacc_first - "
      "bacc_second)` from `metrics/folds.csv`")
    a("(tolerance 1e-6; column `diff`). `delta_bacc_from_oof` is the same "
      "quantity recomputed from the OOF")
    a("predictions as an extra cross-check (`diff_oof`). "
      "`highlight = 1` for MM, SCC, DF (TZ asks to show them).")
    a("")
    a("## disagreements.csv")
    a("")
    a("Sections (`section` column):")
    a("- `agreement_repeat` - pair, repeat, one of the 4 groups "
      "(both_correct / only_first_correct /")
    a("  only_second_correct / both_wrong), count and share = count / 467 "
      "for that repeat.")
    a("- `agreement_mean` - the same averaged over the 10 repeats plus "
      "`n_unique_union` = patients that")
    a("  fell into the group in >= 1 repeat (a patient can be in different "
      "groups in different repeats,")
    a("  so union counts across groups may exceed 467).")
    a("- `error_direction_top10` - for H and for W: the 10 most frequent "
      "error directions `y_true->y_pred`")
    a("  by mean count over repeats (`count`), with the union of patients "
      "that made this error in >= 1")
    a("  repeat (`n_unique_union`) and `n_repeats_seen`.")
    a("- `mm_agreement_mean` - the 4 groups restricted to the 49 MM "
      "patients (share denominator = 49).")
    a("- `mm_predicted_as` - for W, H and B: which class the 49 MM "
      "patients were predicted as, mean over")
    a("  repeats and union of patients ever predicted as that class.")
    a("")
    a("## QC")
    a("")
    a("`checks/errors_oof_qc.csv` - completeness re-check of "
      "`predictions/multi_oof.csv` under the TZ:")
    a("4670 rows per method (28020 total), unique key "
      "(method, repeat, patient_key), no missing required fields,")
    a("y_true constant per patient, probabilities in [0, 1] and sum = 1 "
      "within 1e-6, `score_type = 'proba'")
    a("for all 28020 rows (no raw SVM scores in this file), 467 patients "
      "per method per repeat, and block")
    a("BAcc recomputed from the OOF matches `metrics/folds.csv`.")
    a("")
    (CHK / "errors_definitions.md").write_text("\n".join(lines) + "\n",
                                               encoding="utf-8")
    p("[save] checks/errors_definitions.md lines=%d" % len(lines))


def main():
    p("[load] predictions/multi_oof.csv")
    df = pd.read_csv(PRED)
    p("[load] rows=%d methods=%s" % (len(df),
                                     sorted(df["method"].unique())))
    qc_out = qc(df)
    cc, rates, n_class = confusion(df)
    pc, _ = per_class(df, cc, n_class)
    contrib = contributions(df, n_class)
    disag = disagreements(df)
    write_definitions(n_class, qc_out, contrib)
    p("[done] itnt_errors finished; all QC ok=%d"
      % int(qc_out["ok"].all()))


if __name__ == "__main__":
    main()
