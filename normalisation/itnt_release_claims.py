# -*- coding: utf-8 -*-
"""ITNT stage 08: release/claims.csv - every article claim linked to a table/row/metric."""
import sys
from pathlib import Path

import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(r"D:\Projects\Extraction-of-spectral-features\Extraction-of-spectral-features")
REL = ROOT / "itnt_audit" / "release"


def fnum(x, nd=6):
    return ("%%.%df" % nd) % float(x)


def main():
    t1 = pd.read_csv(REL / "T1_cohort.csv")
    t2 = pd.read_csv(REL / "T2_multiclass.csv")
    t3 = pd.read_csv(REL / "T3_contrasts.csv")
    t4 = pd.read_csv(REL / "T4_diagnoses.csv")
    t5 = pd.read_csv(REL / "T5_binary.csv")
    t6 = pd.read_csv(REL / "T6_checks.csv")

    def t2row(m):
        return t2[t2["method"] == m].iloc[0]

    def t3row(p):
        return t3[t3["pair"] == p].iloc[0]

    def t5row(task, m, model="SVM"):
        return t5[(t5["task"] == task) & (t5["method"] == m) & (t5["model"] == model)].iloc[0]

    def t4row(m, c):
        return t4[(t4["method"] == m) & (t4["class"] == c)].iloc[0]

    rows = []
    n = [0]

    def add(text, table, row_filter, metric, value, limitation, source):
        n[0] += 1
        rows.append({"claim_id": "C%02d" % n[0], "claim_text": text, "table": table,
                     "row_or_filter": row_filter, "metric": metric, "value": value,
                     "limitation": limitation, "source_file": source})

    # --- reference figures (T2)
    b, h, w = t2row("B"), t2row("H"), t2row("W")
    hw, wcv, h1 = t2row("HW"), t2row("Wcv"), t2row("H1")
    add("Baseline RF B (SNV + ABCD, 157 features) reaches BAcc %s over 50 blocks."
        % fnum(b["blocks50_bacc_mean"], 4),
        "T2_multiclass", "method=B", "blocks50_bacc_mean",
        fnum(b["blocks50_bacc_mean"]),
        "mean over 50 blocks (not the pooled 10-repeat value %s); published rounded to 0.2959"
        % fnum(b["repeats10_bacc_mean"], 4),
        "itnt_audit/metrics/folds.csv")
    add("Handcrafted dispersion variant H (250 features) reaches BAcc %s over 50 blocks."
        % fnum(h["blocks50_bacc_mean"], 4),
        "T2_multiclass", "method=H", "blocks50_bacc_mean",
        fnum(h["blocks50_bacc_mean"]),
        "mean over 50 blocks; published rounded to 0.3343; float32 build gives 0.3344",
        "itnt_audit/metrics/folds.csv")
    add("BoSW-only variant W (67 features, K=64) reaches the highest planned BAcc %s."
        % fnum(w["blocks50_bacc_mean"], 4),
        "T2_multiclass", "method=W", "blocks50_bacc_mean",
        fnum(w["blocks50_bacc_mean"]),
        "mean over 50 blocks; published rounded to 0.3606; dictionary fit on TRAIN pixels only",
        "itnt_audit/metrics/folds.csv")
    add("Concatenation HW (317 features) gives BAcc %s, adaptive-K Wcv %s, control H1 %s."
        % (fnum(hw["blocks50_bacc_mean"], 4), fnum(wcv["blocks50_bacc_mean"], 4),
           fnum(h1["blocks50_bacc_mean"], 4)),
        "T2_multiclass", "method in (HW,Wcv,H1)", "blocks50_bacc_mean",
        "%s / %s / %s" % (fnum(hw["blocks50_bacc_mean"], 4),
                          fnum(wcv["blocks50_bacc_mean"], 4),
                          fnum(h1["blocks50_bacc_mean"], 4)),
        "H1 is a control variant without dispersion and is NOT part of the 5 planned contrasts",
        "itnt_audit/metrics/folds.csv")
    add("Inner selection of K for Wcv: K16 chosen in 9 blocks, K32 in 14, K64 in 27 (of 50).",
        "T2_multiclass", "method=K_SELECTION(Wcv)", "chosen_K_counts",
        "K16=9, K32=14, K64=27",
        "selection rule: max mean inner BAcc, exact tie -> smaller K; no significance test on K",
        "itnt_audit/checks/k_selection.csv")
    add("Two column schemes are reported for every metric: blocks50 (mean+-sd of 50 blocks) and "
        "repeats10 (mean+-sd of 10 pooled repeats); the published figures are the blocks50 ones.",
        "T2_multiclass", "all rows", "blocks50_* vs repeats10_*",
        "blocks50 BAcc B/H/W = %s / %s / %s" % (fnum(b["blocks50_bacc_mean"], 4),
                                                fnum(h["blocks50_bacc_mean"], 4),
                                                fnum(w["blocks50_bacc_mean"], 4)),
        "the two schemes must never be mixed in one sentence (max difference ~0.0007)",
        "itnt_audit/metrics/folds.csv; itnt_audit/metrics/repeats.csv")

    # --- contrasts (T3)
    for pair, claim in [
        ("HW-B", "HW is significantly better than B (Holm-corrected)."),
        ("W-B", "W is significantly better than B (Holm-corrected)."),
        ("H-B", "The advantage of H over B is NOT confirmed."),
        ("W-H", "The advantage of W over H is NOT confirmed."),
        ("Wcv-H", "The advantage of Wcv over H is NOT confirmed."),
    ]:
        r = t3row(pair)
        add("%s delta BAcc = %s pp, 95%% CI [%s, %s] pp, p_raw=%s, p_Holm=%s -> %s."
            % (pair, fnum(r["delta_pp"], 3), fnum(100 * r["ci95_lo"], 3),
               fnum(100 * r["ci95_hi"], 3), fnum(r["p_raw"]), fnum(r["p_holm"]), claim),
            "T3_contrasts", "pair=%s" % pair, "delta_pp / ci95 / p_holm",
            "%s pp [%s, %s], p_Holm=%s" % (fnum(r["delta_pp"], 3), fnum(100 * r["ci95_lo"], 3),
                                           fnum(100 * r["ci95_hi"], 3), fnum(r["p_holm"])),
            "paired corrected t over m=50 blocks, Holm over the 5 pre-planned pairs; "
            "search character = retrospective (exploratory, not confirmatory)",
            "itnt_audit/metrics/paired_tests.csv")
    add("All five contrasts carry an explicit retrospective (search) marker.",
        "T3_contrasts", "all rows", "search_character", "retrospective",
        "the article must not present them as pre-registered confirmatory tests",
        "itnt_audit/metrics/paired_tests.csv")

    # --- diagnoses (T4)
    scc_h, scc_w, scc_b = t4row("H", "SCC"), t4row("W", "SCC"), t4row("B", "SCC")
    add("SCC (n=9) is never predicted correctly: recall = 0, precision = 0, "
        "tp_unique_ever_correct = 0 for B, H and W.",
        "T4_diagnoses", "class=SCC, methods B/H/W", "recall_mean / tp_unique_ever_correct",
        "recall=0.0, tp_unique=0 (B, H, W)",
        "rare class with only 9 patients; F1 = 0 by the zero_division=0 rule; "
        "never_predicted = 0 means it appears in predictions but only as a false positive",
        "itnt_audit/metrics/per_class.csv")
    mm_h = t4row("H", "MM")
    add("Melanoma is the largest single contributor to the H-B gain: contribution = %s "
        "(of the total +0.038313)." % fnum(mm_h["contribution_H_minus_B"], 5),
        "T4_diagnoses", "method=H, class=MM", "contribution_H_minus_B",
        fnum(mm_h["contribution_H_minus_B"], 6),
        "contribution is a mean per-block recall difference divided by the number of classes; "
        "descriptive decomposition, not a significance test",
        "itnt_audit/metrics/class_contributions.csv")
    mm_w = t4row("W", "MM")
    add("For W vs H the MM contribution is slightly negative (%s) while HE and NE dominate "
        "the +2.63 pp gain." % fnum(mm_w["contribution_W_minus_H"], 5),
        "T4_diagnoses", "method=W, class=MM", "contribution_W_minus_H",
        fnum(mm_w["contribution_W_minus_H"], 6),
        "the overall W-H contrast is not significant, so no class-level claim follows from it",
        "itnt_audit/metrics/class_contributions.csv")
    df_w = t4row("W", "DF")
    add("Dermatofibroma (n=20) is a rare class: recall stays near zero "
        "(B %s, H %s, W %s)." % (fnum(t4row("B", "DF")["recall_mean"], 3),
                                 fnum(t4row("H", "DF")["recall_mean"], 3),
                                 fnum(df_w["recall_mean"], 3)),
        "T4_diagnoses", "class=DF (rare=1)", "recall_mean",
        "B=%s H=%s W=%s" % (fnum(t4row("B", "DF")["recall_mean"], 3),
                            fnum(t4row("H", "DF")["recall_mean"], 3),
                            fnum(df_w["recall_mean"], 3)),
        "rare=1: 20 patients, recall averaged over 10 repeats with zero_division=0",
        "itnt_audit/metrics/per_class.csv")
    add("Every T4 row carries the union metric tp_unique_ever_correct (patients of the class "
        "predicted correctly at least once in 10 repeats).",
        "T4_diagnoses", "all rows", "tp_unique_ever_correct",
        "e.g. MM: B=%d H=%d W=%d of 49" % (t4row("B", "MM")["tp_unique_ever_correct"],
                                            t4row("H", "MM")["tp_unique_ever_correct"],
                                            t4row("W", "MM")["tp_unique_ever_correct"]),
        "union over repeats is NOT the same as mean recall and must be labelled as such",
        "itnt_audit/metrics/per_class.csv")

    # --- cohort (T1)
    add("The final multiclass cohort is 467 patients: NE130 BCC87 SK86 PP52 MM49 HE34 DF20 SCC9.",
        "T1_cohort", "section=diagnosis, item=SUM_8_CLASSES", "n_patients", "467",
        "602 is a protocol list that is not on disk (status НЕ ДОСТУПНО) and is quoted as such",
        "itnt_audit/input/cohort.csv; itnt_audit/checks/cohort_flow.csv")
    add("Selection flow: 602 protocol -> 480 on disk -> 467 analysis -> 466 skin branch.",
        "T1_cohort", "section=selection_stage", "n_patients", "602 -> 480 -> 467 -> 466",
        "the 602 step cannot be re-derived; 480 and 467 are counted from disk; "
        "675495 leaves only the skin branch",
        "itnt_audit/checks/cohort_flow.csv")
    add("Exclusions are itemised with reasons: 122 not on disk, 9 without registered cube, "
        "3 in bad_ids, 1 not established, 1 rejected for the skin branch.",
        "T1_cohort", "section=exclusion_reason", "n_patients",
        "122 / 9 / 3 / 1 / 1",
        "class labels of the 122 unidentifiable records come from the old report and are not verified",
        "itnt_audit/input/cohort.csv")
    add("Binary tasks: MM_vs_NE 49/130 (1790 OOF rows per method), MM_vs_rest 49/418 (4670), "
        "malignant_vs_benign 145/322 (4670).",
        "T1_cohort", "section=binary_task", "n_pos / n_neg / n_oof_rows_per_method",
        "49/130/1790; 49/418/4670; 145/322/4670",
        "OOF rows count 10 repeats; the same patient appears once per repeat",
        "itnt_audit/predictions/binary_oof.csv")

    # --- binary (T5)
    for task in ["MM_vs_NE", "MM_vs_rest", "malignant_vs_benign"]:
        hh = t5row(task, "H")
        ww = t5row(task, "HW")
        add("SVM ROC-AUC on %s: H %s, HW %s (B %s, W %s)."
            % (task, fnum(hh["roc_auc_mean"], 4), fnum(ww["roc_auc_mean"], 4),
               fnum(t5row(task, "B")["roc_auc_mean"], 4),
               fnum(t5row(task, "W")["roc_auc_mean"], 4)),
            "T5_binary", "task=%s, model=SVM" % task, "roc_auc_mean",
            "H=%s HW=%s" % (fnum(hh["roc_auc_mean"], 4), fnum(ww["roc_auc_mean"], 4)),
            "mean of 50 block-wise AUCs; RF rows are descriptive only; "
            "recomputation from the released OOF file (scores rounded to 6 dp) agrees within 1.6e-4",
            "itnt_audit/metrics/binary_summary.csv")
    r = t5row("MM_vs_rest", "H")
    add("Threshold operating point (rule: max sensitivity at specificity >= 90%%): "
        "H/MM_vs_rest sens@90 = %s, actually achieved spec = %s, mean threshold = %s."
        % (fnum(r["sens_at_spec90_mean"], 4), fnum(r["spec_actual_mean"], 4),
           fnum(r["threshold_mean"], 4)),
        "T5_binary", "task=MM_vs_rest, method=H, model=SVM",
        "sens_at_spec90_mean / spec_actual_mean / threshold_mean",
        "sens=%s spec=%s thr=%s" % (fnum(r["sens_at_spec90_mean"], 4),
                                    fnum(r["spec_actual_mean"], 4),
                                    fnum(r["threshold_mean"], 4)),
        "threshold is a mean over 50 differently fitted models (score scales are per-block); "
        "the realised specificity is reported, not the nominal 0.90",
        "itnt_audit/metrics/binary_summary.csv; itnt_audit/metrics/thresholds.csv")
    add("AP in T5/F4 means average_precision (step-wise), NOT the trapezoidal PR area.",
        "T5_binary", "all rows", "ap_definition",
        "average_precision",
        "the two definitions differ numerically; the article must name which one is quoted",
        "itnt_audit/metrics/binary_summary.csv")
    add("RF rows are marked role=descriptive and are not used for headline claims.",
        "T5_binary", "model=RF", "role", "descriptive",
        "SVM is the primary model (role=primary) for all three tasks",
        "itnt_audit/metrics/binary_summary.csv")

    # --- checks (T6)
    st = t6[t6["status"] == "FIXED_STRICT"]
    add("Group QC: for the article use strict_bacc from itnt_qc_groups_strict_comparison.csv "
        "(NCC>=0.8 0.3338 vs delivered 0.3514; NCC<0.8 0.2861 vs 0.2616; "
        "saturation>5%% 0.3202 vs 0.1726).",
        "T6_checks", "status=FIXED_STRICT", "influence_article",
        "strict_bacc: 0.3338 / 0.2861 / 0.3202 (H2)",
        "delivered group numbers come from models retrained on the group subset; "
        "deltas vs delivered reach +0.148 and -0.177",
        "itnt_audit/checks/itnt_qc_groups_strict_comparison.csv")
    dev602 = t6[t6["check"] == "cohort.602_not_on_disk"].iloc[0]
    add("Deviation: the 602 record protocol list is not on disk and cannot be re-counted.",
        "T6_checks", "check=cohort.602_not_on_disk", "status", dev602["status"],
        "the flow table must cite 602 as a plan value; no patient may be returned retroactively",
        "itnt_audit/checks/deviations.csv")
    devs = t6[(t6["check"] == "groups.saturation_columns") & (t6["section"] == "deviation")].iloc[0]
    add("Deviation: 15/467 (sat_frac_bbox) and 14/466 (sat_frac_roi64) are two different "
        "saturation columns; the article must name the column.",
        "T6_checks", "check=groups.saturation_columns", "status", devs["status"],
        "both TZ numbers reproduce; the 14-patient set is a subset of the 15-patient set",
        "itnt_audit/checks/deviations.csv")
    ok_checks = int((t6["status"] == "OK").sum())
    dev_checks = int((t6["status"] == "DEVIATION").sum())
    fixed_checks = int((t6["status"] == "FIXED_STRICT").sum())
    add("Check ledger: %d OK, %d DEVIATION, %d FIXED_STRICT, %d НЕ ДОСТУПНО; "
        "all deviations carry an article-level explanation."
        % (ok_checks, dev_checks, fixed_checks, int((t6["status"] == "НЕ ДОСТУПНО").sum())),
        "T6_checks", "all rows", "status",
        "OK=%d DEVIATION=%d FIXED_STRICT=%d" % (ok_checks, dev_checks, fixed_checks),
        "baseline figures: 8/8 published values reproduce after rounding to 4 decimals",
        "itnt_audit/checks/qc.csv; itnt_audit/checks/deviations.csv; "
        "itnt_audit/checks/baseline_diff.csv")

    # --- limitations / do-not-cite
    add("LIMITATION: repeated 5-fold CV over 10 repeats is not an independent external "
        "validation; all numbers are internal OOF estimates.",
        "T2_multiclass", "all rows", "study design", "repeated CV (50 blocks / 10 repeats)",
        "no external test set exists in this dataset",
        "itnt_audit/metrics/folds.csv")
    add("LIMITATION: Wcv = 0.3503 exceeds H = 0.3343 numerically, but Wcv-H is not "
        "statistically confirmed (p_Holm=0.609).",
        "T3_contrasts", "pair=Wcv-H", "p_holm", fnum(t3row("Wcv-H")["p_holm"]),
        "do not claim adaptive-K superiority; K itself was selected inner-CV without a "
        "significance test",
        "itnt_audit/metrics/paired_tests.csv")
    add("DO NOT CITE 0.3571: that was the pre-fix BoSW-only K=32 maximum produced by the "
        "zero-padding artefact; after the fix K32 = 0.3418 and the corrected maximum is "
        "K64 = 0.3606.",
        "T6_checks", "section=baseline_diff (BoSW_K32_step20bfix)", "published / recomputed",
        "old 0.3571 -> fixed 0.3418; K64 = 0.3606",
        "padding artefact (np.zeros 467x1000, 52 patients <1000 px) was removed in step20b_fix; "
        "0 artificial spectra remain",
        "itnt_audit/checks/baseline_diff.csv; itnt_audit/checks/qc.csv")

    # --- figure provenance (TZ: every figure needs its source table)
    add("F1 is a schematic: it has NO source table; every box is documented in "
        "checks/decision.md (canonical B/H/H1/W) and checks/qc.csv (train-only fit of PCA "
        "and the BoSW dictionary).",
        "T2_multiclass", "figure=F1_scheme (itnt_audit/figures/F1_scheme.svg/.png)",
        "figure source table", "none (schematic)",
        "do not treat the diagram as a data figure; feature counts and fit scope only",
        "itnt_audit/checks/decision.md; itnt_audit/checks/qc.csv")
    add("F2/F3/F4 are rebuildable from release/F2_data.csv, release/F3_data.csv and "
        "release/F4_roc_data.csv + release/F4_pr_data.csv; the AUC/AP numbers in the F4 legend "
        "are taken from T5 (SVM primary).",
        "T5_binary", "figures=F2,F3,F4", "figure source tables",
        "F2_data(5 rows), F3_data(128), F4_roc_data(1212), F4_pr_data(1212)",
        "F4 curves are block-averaged on a common 101-point grid; score scales were checked "
        "per task (max/min std ratio 1.06-1.18 <= 1.20) before the methods were drawn together",
        "itnt_audit/release/F2_data.csv; F3_data.csv; F4_roc_data.csv; F4_pr_data.csv")

    df = pd.DataFrame(rows, columns=["claim_id", "claim_text", "table", "row_or_filter",
                                     "metric", "value", "limitation", "source_file"])
    assert len(df) >= 15, len(df)
    assert df["claim_id"].is_unique
    df.to_csv(REL / "claims.csv", index=False, encoding="utf-8", lineterminator="\n")
    print("wrote release/claims.csv (%d claims)" % len(df))


if __name__ == "__main__":
    main()
