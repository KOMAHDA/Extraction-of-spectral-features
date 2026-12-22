# -*- coding: utf-8 -*-
"""ITNT stage 08 (handover): build release/T1..T6 tables from ready CSV files.

Read-only inputs: itnt_audit/{input,checks,metrics,predictions}/*.csv
Outputs: itnt_audit/release/T1_cohort.csv ... T6_checks.csv
No model is re-fitted; only aggregation/formatting of already produced files.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(r"D:\Projects\Extraction-of-spectral-features\Extraction-of-spectral-features")
AUD = ROOT / "itnt_audit"
REL = AUD / "release"
REL.mkdir(parents=True, exist_ok=True)

EXPECTED_CLASSES = [("NE", 130), ("BCC", 87), ("SK", 86), ("PP", 52),
                    ("MM", 49), ("HE", 34), ("DF", 20), ("SCC", 9)]
RARE_CLASSES = {"DF": 1, "SCC": 1}


def rd(relpath):
    return pd.read_csv(AUD / relpath)


def save(df, name):
    path = REL / name
    df.to_csv(path, index=False, encoding="utf-8", lineterminator="\n")
    print("wrote %s (%d rows, %d cols)" % (path.name, len(df), df.shape[1]))


# ---------------------------------------------------------------- T1 cohort
def build_t1():
    cohort = rd("input/cohort.csv")
    flow = rd("checks/cohort_flow.csv")
    bino = pd.read_csv(AUD / "predictions/binary_oof.csv", usecols=["task", "method", "repeat"])
    bsum = rd("metrics/binary_summary.csv")

    rows = []
    # 1) final composition by diagnosis
    inc = cohort[cohort["included"] == 1]
    counts = inc["label"].value_counts().to_dict()
    for cls, n in EXPECTED_CLASSES:
        rows.append({
            "section": "diagnosis",
            "item": cls,
            "n_patients": int(counts.get(cls, -1)),
            "n_negative": "",
            "n_oof_rows_per_method": "",
            "detail": "final multiclass cohort (included=1); n matches cohort_flow 4_final_cohort",
            "source": "input/cohort.csv (included=1); checks/cohort_flow.csv",
        })
    total = sum(counts.get(c, 0) for c, _ in EXPECTED_CLASSES)
    assert total == 467, "sum of 8 classes must be 467, got %d" % total
    assert len(inc) == 467, "included rows must be 467, got %d" % len(inc)
    rows.append({
        "section": "diagnosis",
        "item": "SUM_8_CLASSES",
        "n_patients": total,
        "n_negative": "",
        "n_oof_rows_per_method": "",
        "detail": "assert: NE130+BCC87+SK86+PP52+MM49+HE34+DF20+SCC9 = 467 (OK)",
        "source": "input/cohort.csv; checks/cohort_flow.csv",
    })

    # 2) selection stages
    stage_reason = {
        "0_602_protocol": "protocol list before QC (report v8); records not on disk, unverifiable",
        "1_602_to_480": "-122: not on disk (no registration / no mask); folder count 488 = 480 patients + 8 service",
        "2_480_to_467": "-13 local candidates checked and NOT returned: 9 has_registered_fft=0, 3 cubes in bad_ids, 1 not established",
        "3_467_to_466_skin": "-1: patient 675495 excluded from the skin branch only (rejected_final)",
        "4_final_cohort": "main multiclass cohort 467",
    }
    for _, r in flow[flow["step"].isin(stage_reason)].iterrows():
        rows.append({
            "section": "selection_stage",
            "item": r["step"],
            "n_patients": int(r["to_n"]) if not pd.isna(r["to_n"]) else "",
            "n_negative": "",
            "n_oof_rows_per_method": "",
            "detail": stage_reason[r["step"]],
            "source": "checks/cohort_flow.csv",
        })

    # 3) exclusions with reasons
    reasons = cohort["reason"].fillna("(blank, included)").value_counts().to_dict()
    for reason in sorted(reasons, key=lambda k: -reasons[k]):
        if reason == "(blank, included)":
            continue
        rows.append({
            "section": "exclusion_reason",
            "item": reason,
            "n_patients": int(reasons[reason]),
            "n_negative": "",
            "n_oof_rows_per_method": "",
            "detail": "excluded from the 467 cohort (or from the skin branch only, see detail)",
            "source": "input/cohort.csv (reason column)",
        })

    # 4) binary tasks
    task_pos = {"MM_vs_NE": 49, "MM_vs_rest": 49, "malignant_vs_benign": 145}
    task_neg = {"MM_vs_NE": 130, "MM_vs_rest": 418, "malignant_vs_benign": 322}
    task_oof = {"MM_vs_NE": 1790, "MM_vs_rest": 4670, "malignant_vs_benign": 4670}
    for task in ["MM_vs_NE", "MM_vs_rest", "malignant_vs_benign"]:
        n_rows = int((bino["task"] == task).sum() // bino[bino["task"] == task]["method"].nunique())
        assert n_rows == task_oof[task], (task, n_rows)
        bs = bsum[(bsum["task"] == task) & (bsum["role"] == "primary")].iloc[0]
        assert int(bs["n_pos"]) == task_pos[task] and int(bs["n_neg"]) == task_neg[task]
        rows.append({
            "section": "binary_task",
            "item": task,
            "n_patients": task_pos[task],
            "n_negative": task_neg[task],
            "n_oof_rows_per_method": n_rows,
            "detail": "positive/negative cases; OOF rows per method = 10 repeats x cohort "
                      "(MM_vs_NE cohort 179 = 49+130)",
            "source": "predictions/binary_oof.csv; metrics/binary_summary.csv",
        })

    df = pd.DataFrame(rows, columns=["section", "item", "n_patients", "n_negative",
                                     "n_oof_rows_per_method", "detail", "source"])
    save(df, "T1_cohort.csv")
    return df


# ------------------------------------------------------------- T2 multiclass
def build_t2():
    folds = rd("metrics/folds.csv")
    repeats = rd("metrics/repeats.csv")
    summary = rd("metrics/summary.csv")
    ksel = rd("checks/k_selection.csv")

    rows = []
    order = ["B", "H", "W", "HW", "Wcv", "H1"]
    for m in order:
        f = folds[folds["method"] == m]
        r = repeats[repeats["method"] == m]
        s = summary[summary["method"] == m].iloc[0]
        assert len(f) == 50 and len(r) == 10, (m, len(f), len(r))
        row = {
            "method": m,
            "n_features": s["n_features"],
            "n_blocks": len(f),
            "in_planned_contrasts": 0 if m == "H1" else 1,
            "blocks50_bacc_mean": f["bacc"].mean(),
            "blocks50_bacc_sd": f["bacc"].std(ddof=1),
            "blocks50_f1_mean": f["f1"].mean(),
            "blocks50_f1_sd": f["f1"].std(ddof=1),
            "blocks50_acc_mean": f["acc"].mean(),
            "blocks50_acc_sd": f["acc"].std(ddof=1),
            "repeats10_bacc_mean": r["bacc"].mean(),
            "repeats10_bacc_sd": r["bacc"].std(ddof=1),
            "repeats10_f1_mean": r["f1"].mean(),
            "repeats10_f1_sd": r["f1"].std(ddof=1),
            "repeats10_acc_mean": r["acc"].mean(),
            "repeats10_acc_sd": r["acc"].std(ddof=1),
            "source": "metrics/folds.csv (mean over 50 blocks); metrics/repeats.csv "
                      "(pooled over 10 repeats); n_features from metrics/summary.csv",
            "note": "",
        }
        # cross-check against the delivered summary (must be identical up to 1e-12)
        for a, b in [("blocks50_bacc_mean", "bacc_blocks_mean"),
                     ("blocks50_bacc_sd", "bacc_blocks_sd"),
                     ("repeats10_bacc_mean", "bacc_repeats_mean")]:
            assert abs(row[a] - s[b]) < 1e-12, (m, a, row[a], s[b])
        if m == "H1":
            row["note"] = ("control variant: tmed + ABCD without dispersion (157 features); "
                           "NOT part of the 5 pre-planned contrasts, reference only")
        if m == "Wcv":
            row["note"] = "inner K selected per block (K=16/32/64), see K_SELECTION row"
        rows.append(row)

    # K selection row (from checks/k_selection.csv)
    ch = ksel[ksel["chosen"] == True]  # noqa: E712
    k_counts = ch["K"].value_counts().to_dict()
    assert k_counts == {16: 9, 32: 14, 64: 27}, k_counts
    rows.append({
        "method": "K_SELECTION(Wcv)",
        "n_features": "19/35/67",
        "n_blocks": 50,
        "in_planned_contrasts": 0,
        "blocks50_bacc_mean": "",
        "blocks50_bacc_sd": "",
        "blocks50_f1_mean": "",
        "blocks50_f1_sd": "",
        "blocks50_acc_mean": "",
        "blocks50_acc_sd": "",
        "repeats10_bacc_mean": "",
        "repeats10_bacc_sd": "",
        "repeats10_f1_mean": "",
        "repeats10_f1_sd": "",
        "repeats10_acc_mean": "",
        "repeats10_acc_sd": "",
        "source": "checks/k_selection.csv",
        "note": "inner selection of K for Wcv: K16 chosen in 9 blocks, K32 in 14, K64 in 27 "
                "(of 50); rule: max mean inner BAcc, exact tie -> smaller K",
    })

    df = pd.DataFrame(rows, columns=["method", "n_features", "n_blocks", "in_planned_contrasts",
                                     "blocks50_bacc_mean", "blocks50_bacc_sd",
                                     "blocks50_f1_mean", "blocks50_f1_sd",
                                     "blocks50_acc_mean", "blocks50_acc_sd",
                                     "repeats10_bacc_mean", "repeats10_bacc_sd",
                                     "repeats10_f1_mean", "repeats10_f1_sd",
                                     "repeats10_acc_mean", "repeats10_acc_sd",
                                     "source", "note"])
    save(df, "T2_multiclass.csv")
    return df


# -------------------------------------------------------------- T3 contrasts
def build_t3():
    pt = rd("metrics/paired_tests.csv")
    assert len(pt) == 5, len(pt)
    rows = []
    for _, r in pt.iterrows():
        rows.append({
            "pair": r["pair"],
            "metric": r["metric"],
            "n_blocks": int(r["m"]),
            "d_mean": r["d_mean"],
            "delta_pp": r["delta_pp"],
            "ci95_lo": r["ci_lo"],
            "ci95_hi": r["ci_hi"],
            "t": r["t"],
            "df": int(r["df"]),
            "p_raw": r["p"],
            "p_holm": r["p_holm"],
            "conclusion": r["conclusion"],
            "search_character": "retrospective",
            "family": r["family"],
            "source": "metrics/paired_tests.csv",
        })
    df = pd.DataFrame(rows, columns=["pair", "metric", "n_blocks", "d_mean", "delta_pp",
                                     "ci95_lo", "ci95_hi", "t", "df", "p_raw", "p_holm",
                                     "conclusion", "search_character", "family", "source"])
    save(df, "T3_contrasts.csv")
    return df


# ------------------------------------------------------------- T4 diagnoses
def build_t4():
    pc = rd("metrics/per_class.csv")
    cc = rd("metrics/class_contributions.csv")
    methods = ["B", "H", "W"]
    rows = []
    for cls, n in EXPECTED_CLASSES:
        w_h = cc[(cc["pair"] == "W-H") & (cc["y_true_class"] == cls)]["contribution"]
        h_b = cc[(cc["pair"] == "H-B") & (cc["y_true_class"] == cls)]["contribution"]
        assert len(w_h) == 1 and len(h_b) == 1, cls
        for m in methods:
            r = pc[(pc["method"] == m) & (pc["y_true_class"] == cls)].iloc[0]
            assert int(r["n_patients"]) == n, (m, cls)
            rows.append({
                "method": m,
                "class": cls,
                "n_patients": n,
                "recall_mean": r["recall_mean"],
                "recall_sd": r["recall_sd"],
                "precision_mean": r["precision_mean"],
                "f1_mean": r["f1_mean"],
                "contribution_W_minus_H": float(w_h.iloc[0]),
                "contribution_H_minus_B": float(h_b.iloc[0]),
                "tp_unique_ever_correct": int(r["tp_unique_ever_correct"]),
                "never_predicted": int(r["never_predicted"]),
                "rare": RARE_CLASSES.get(cls, 0),
                "source": "metrics/per_class.csv; contributions from metrics/class_contributions.csv",
            })
    assert sum(n for _, n in EXPECTED_CLASSES) == 467
    df = pd.DataFrame(rows, columns=["method", "class", "n_patients", "recall_mean",
                                     "recall_sd", "precision_mean", "f1_mean",
                                     "contribution_W_minus_H", "contribution_H_minus_B",
                                     "tp_unique_ever_correct", "never_predicted", "rare",
                                     "source"])
    save(df, "T4_diagnoses.csv")
    return df


# ---------------------------------------------------------------- T5 binary
def build_t5():
    bs = rd("metrics/binary_summary.csv")
    th = rd("metrics/thresholds.csv")
    th = th[th["rule"] == "new_maxspec90_ge"].copy()
    rows = []
    task_order = ["MM_vs_NE", "MM_vs_rest", "malignant_vs_benign"]
    for task in task_order:
        for method in ["B", "H", "W", "HW"]:
            for model in ["SVM", "RF"]:
                r = bs[(bs["task"] == task) & (bs["method"] == method) & (bs["model"] == model)].iloc[0]
                t = th[(th["task"] == task) & (th["method"] == method) & (th["model"] == model)]
                assert len(t) == 50, (task, method, model, len(t))
                # actual spec/sens must equal the delivered summary means
                assert abs(t["test_spec"].mean() - r["spec90_mean"]) < 1e-6
                assert abs(t["test_sens"].mean() - r["sens90_mean"]) < 1e-6
                rows.append({
                    "task": task,
                    "n_pos": int(r["n_pos"]),
                    "n_neg": int(r["n_neg"]),
                    "method": method,
                    "model": model,
                    "role": r["role"],
                    "n_blocks": int(r["n_blocks"]),
                    "roc_auc_mean": r["auc_mean"],
                    "roc_auc_sd": r["auc_sd"],
                    "ap_mean": r["ap_mean"],
                    "ap_definition": "average_precision (step-wise; NOT trapezoid PR area)",
                    "sens_at_spec90_mean": r["sens90_mean"],
                    "spec_actual_mean": r["spec90_mean"],
                    "threshold_mean": t["threshold"].mean(),
                    "threshold_sd": t["threshold"].std(ddof=1),
                    "source": "metrics/binary_summary.csv; threshold from metrics/thresholds.csv "
                              "(rule=new_maxspec90_ge, mean over 50 blocks)",
                    "note": "primary model for the article" if model == "SVM"
                            else "descriptive only, not for headline claims",
                })
    df = pd.DataFrame(rows, columns=["task", "n_pos", "n_neg", "method", "model", "role",
                                     "n_blocks", "roc_auc_mean", "roc_auc_sd", "ap_mean",
                                     "ap_definition", "sens_at_spec90_mean", "spec_actual_mean",
                                     "threshold_mean", "threshold_sd", "source", "note"])
    save(df, "T5_binary.csv")
    return df


# --------------------------------------------------------------- T6 checks
def build_t6():
    dev = rd("checks/deviations.csv")
    qc = rd("checks/qc.csv")
    bdiff = rd("checks/baseline_diff.csv")
    rows = []

    strict_note = "в статью брать strict_bacc (use STRICT columns of itnt_qc_groups_strict_comparison.csv)"
    strict_checks = set(dev[dev["status"] == "FIXED_STRICT"]["check"])
    for _, r in dev.iterrows():
        infl = str(r["influence"])
        if r["status"] == "FIXED_STRICT":
            infl = strict_note + "; " + infl
        rows.append({
            "section": "deviation",
            "check": r["check"],
            "expectation": r["expectation"],
            "fact": r["fact"],
            "status": r["status"],
            "influence_article": infl,
            "source_file": "checks/deviations.csv",
        })
    for _, r in qc.iterrows():
        infl = ""
        if r["status"] == "DEVIATION":
            if r["check"] in strict_checks:
                infl = strict_note
            else:
                infl = "see checks/deviations.csv for the article-level wording"
        rows.append({
            "section": "qc",
            "check": r["check"],
            "expectation": r["expectation"],
            "fact": r["fact"],
            "status": r["status"],
            "influence_article": infl,
            "source_file": "checks/qc.csv",
        })
    for _, r in bdiff.iterrows():
        ok = bool(r["match_after_rounding"])
        rows.append({
            "section": "baseline_diff",
            "check": r["ref"],
            "expectation": "published %s (%s)" % (r["published"], r["source_file"]),
            "fact": "recomputed mean over %d blocks = %s (round4 = %s); diff = %s"
                    % (int(r["n_blocks"]), r["recomputed_mean_raw"], r["recomputed_round4"], r["diff"]),
            "status": "OK" if ok else "MISMATCH",
            "influence_article": str(r["cause"]) + "; published figure reproducible after rounding",
            "source_file": "checks/baseline_diff.csv",
        })
    decision_rows = [
        ("decision.B", "canonical base B = snv(per-patient median, no trim) + ABCD, float64",
         "bacc = 0.2959 (mean of 50 blocks)"),
        ("decision.H", "canonical H (H2) = snv(tmed 5% trim) + ABCD + disp, float64",
         "bacc = 0.3343 (mean of 50 blocks)"),
        ("decision.H1", "control H1 = snv(tmed) + ABCD without dispersion",
         "bacc = 0.2993 float64 / 0.2990 float32 (never quote both as one number)"),
        ("decision.W", "canonical W = BoSW K64 (PCA(10)+KMeans on TRAIN pixels only) + 3 stats",
         "bacc = 0.3606 (mean of 50 blocks)"),
    ]
    for name, exp, fact in decision_rows:
        rows.append({
            "section": "decision",
            "check": name,
            "expectation": exp,
            "fact": fact,
            "status": "OK",
            "influence_article": "canonical implementations fixed for the article",
            "source_file": "checks/decision.md",
        })
    df = pd.DataFrame(rows, columns=["section", "check", "expectation", "fact", "status",
                                     "influence_article", "source_file"])
    assert (df["section"] == "deviation").sum() == len(dev)
    assert (df["section"] == "qc").sum() == len(qc)
    save(df, "T6_checks.csv")
    return df


def main():
    build_t1()
    build_t2()
    build_t3()
    build_t4()
    build_t5()
    build_t6()
    print("all release tables written to %s" % REL)


if __name__ == "__main__":
    main()
