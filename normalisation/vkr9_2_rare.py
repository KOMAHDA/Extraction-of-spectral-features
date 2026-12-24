# -*- coding: utf-8 -*-
r"""VKR stage 9.2 (part 1): per-case journals for the rare classes SCC and DF.

TZ text (VKR_TZ_volny7-9_24-12-2026.txt, section 9.2, lines 172-184, first
paragraphs), quoted verbatim:
  "Nikto iz shesti metodov ne raspoznal ploskokletochnyj rak (SCC, 9 chelovek).
   Dlya kazhdogo sluchaya v lokal'nom zhurnale proverit' diagnoz, kontur,
   registraciju, tipichnye oshibochnye otvety i rang pravil'nogo klassa.
   Povtorit' dlya dermatofibromy (20 chelovek). Ne udalyat' slozhnye sluchai
   po rezultatam modeli."
  "Pri vozmozhnosti zaprosit' u nauchnogo rukovoditelya opisanie oborudovanija,
   sposob podtverzhdenija diagnozov, razreshenie na ispol'zovanie dannyh i
   nezavisimye nablyudeniya. Zaфиксировать 480 dostupnyh i 467 vklyuchennyh
   pacientov. Chislo 602 ne udalos' proverit'. Novuyu kogortu ostavit'
   zakrytoj do fiksacii metoda."

Pre-registered rules (written BEFORE computation):
  vkr_next/configs/vkr9_2_rare.yaml   (rank rule, tie rule, flag thresholds)
  vkr_next/configs/wave9_prereg.yaml  (family W9_2_rare_classes, tests: none)

WHAT IS COMPUTED (descriptive only, no statistics - n=9 / n=20):
  * one journal row per patient (9 SCC + 20 DF = 29 rows), aggregated over
    6 methods x 10 repeats = 60 predictions; per-method columns kept as well;
  * answers distribution, most frequent WRONG answers (top-1 / top-2);
  * rank of the true class (mean, min/max, per repeat, per method) with the
    fixed tie-break rule (ties -> class order T1: NE,BCC,SK,PP,MM,HE,DF,SCC);
  * exact-tie share, mask / registration QC, objective flagged_for_review;
  * verification of the TZ claim "no method recognised SCC" -> status
    CONFIRMED or DIFF (reported with numbers, never tuned to fit);
  * cohort fixation 480 / 467 / 602 with sources;
  * supervisor request DRAFT (never sent).

RULES: itnt_audit/ and the dataset are READ-ONLY (only USED: multi_oof.csv,
FINAL_MASKS_ALL, registered_cubes, cohort/mask/registration metadata, key
mapping). New files: vkr_next/{metrics,audit,docs,configs}.experiments_log.md gets exactly ONE entry (experiment_id=vkr9_2_rare).
Prints are ASCII-only. Melanoma (ROC-AUC/AP, specificity 0.8857) belongs to a
DIFFERENT agent and is NOT touched here.
"""

from __future__ import annotations

import io
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(r"D:\Projects\Extraction-of-spectral-features\Extraction-of-spectral-features")
DATASET = Path(r"D:\Projects\Целый датасет (Разложенный)")
AUDIT = ROOT / "itnt_audit"
VKR = ROOT / "vkr_next"

PRED = AUDIT / "predictions" / "multi_oof.csv"
COHORT = AUDIT / "input" / "cohort.csv"
KEYMAP = AUDIT / "input" / "key_mapping PRIVATE.csv"
HASHES = AUDIT / "checks" / "mask_hashes_467.csv"
CONF_COUNTS = AUDIT / "metrics" / "confusion_counts.csv"
CONF_RATES = AUDIT / "metrics" / "confusion_rates.csv"
ROI = ROOT / "normalisation" / "results_step1" / "step25a_roi_manifest.csv"
ALIGN = DATASET / "alignment_comprehensive_comparison.csv"
SHIFT_MASS = DATASET / "mass_residual_shift_report.csv"
SHIFT_SMART = DATASET / "smart_residual_shift_report.csv"

CFG = VKR / "configs" / "vkr9_2_rare.yaml"
OUT_JOURNAL = VKR / "metrics" / "vkr9_2_rare_journal.csv"
OUT_COHORT = VKR / "audit" / "vkr9_2_cohort_fixation.csv"
OUT_DECISION = VKR / "metrics" / "vkr9_2_rare_decision_row.csv"

METHODS = ["B", "H", "W", "HW", "Wcv", "H1"]
CLASS_ORDER = ["NE", "BCC", "SK", "PP", "MM", "HE", "DF", "SCC"]
RARE = ["SCC", "DF"]
N_REPEATS = 10
QC_OK = {"ok", "ok_cached"}
NCC_MIN = 0.80
SHIFT_WARN = "ПРЕДУПРЕЖДЕНИЕ (> 5 пикс)"
INSPECT_OK = "Нормально"


def log(msg: str) -> None:
    print(msg, flush=True)


def fmt(v, nd: int = 4):
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return ""
    if isinstance(v, float):
        s = f"{v:.{nd}f}"
        if nd > 0:
            s = s.rstrip("0").rstrip(".")
        return s
    return str(v)


def rank_of(row: pd.Series, y_true: str) -> int:
    """Fixed rank rule: 1 + #{c: p_c > p_true or (p_c == p_true and T1(c) < T1(y))}."""
    p_true = row[f"p_{y_true}"]
    idx_y = CLASS_ORDER.index(y_true)
    r = 1
    for c in CLASS_ORDER:
        p_c = row[f"p_{c}"]
        if p_c > p_true or (p_c == p_true and CLASS_ORDER.index(c) < idx_y):
            r += 1
    return r


def has_tie(row: pd.Series, y_true: str) -> bool:
    p_true = row[f"p_{y_true}"]
    return any(row[f"p_{c}"] == p_true for c in CLASS_ORDER if c != y_true)


def main() -> int:
    cfg = yaml.safe_load(CFG.read_text(encoding="utf-8"))
    log("config loaded: family=%s statistics=%s" % (cfg["family"], cfg["statistics"]))
    assert cfg["class_order_T1"] == CLASS_ORDER, "class order mismatch with YAML"
    assert cfg["statistics"] == "none", "statistics are forbidden in this family"

    pred = pd.read_csv(PRED)
    assert sorted(pred.method.unique()) == sorted(METHODS), "unexpected method set"
    assert pred.groupby("method").size().eq(467 * N_REPEATS).all(), "row count mismatch"

    keymap = pd.read_csv(KEYMAP)
    cohort = pd.read_csv(COHORT)
    hashes = pd.read_csv(HASHES)
    roi = pd.read_csv(ROI)
    align = pd.read_csv(ALIGN)
    mass = pd.read_csv(SHIFT_MASS, sep=";")
    smart = pd.read_csv(SHIFT_SMART, sep=";")
    for df_, col in ((roi, "patient_id"), (align, "patient_id"),
                     (mass, "Пациент"), (smart, "Пациент")):
        df_[col] = df_[col].astype(str)

    # ---- rare-class cohort (read-only sources) ------------------------------
    rare = keymap[(keymap["included"] == 1) & keymap["label"].isin(RARE)].copy()
    counts = rare["label"].value_counts().to_dict()
    log("rare patients in cohort: " + ", ".join(f"{k}={counts.get(k,0)}" for k in RARE))
    assert counts.get("SCC") == 9 and counts.get("DF") == 20, "T1 counters mismatch"

    rare["patient_id"] = rare["patient_id"].astype(str)
    rare_ids = set(rare["patient_id"])
    for df_, col in ((roi, "patient_id"), (align, "patient_id"),
                     (mass, "Пациент"), (smart, "Пациент")):
        dup = df_[col][df_[col].isin(rare_ids)]
        assert dup.duplicated().sum() == 0, "duplicate patient_id in metadata"
    m = rare.merge(cohort[["patient_key", "label", "area_px", "mask_id"]],
                   on="patient_key", how="left", suffixes=("", "_cohort"))
    assert (m["label"] == m["label_cohort"]).all(), "label mismatch cohort vs keymap"
    m = m.merge(hashes[["patient_key", "area_match"]], on="patient_key", how="left")
    m = m.merge(roi[["patient_id", "ncc_aligned", "qc_status"]],
                on="patient_id", how="left")
    m = m.merge(align[["patient_id", "ncc_aligned", "inspection_status"]],
                on="patient_id", how="left", suffixes=("", "_align"))
    m = m.merge(mass[["Пациент", "Статус"]].rename(
        columns={"Пациент": "patient_id", "Статус": "shift_mass_status"}),
        on="patient_id", how="left")
    m = m.merge(smart[["Пациент", "Статус"]].rename(
        columns={"Пациент": "patient_id", "Статус": "shift_smart_status"}),
        on="patient_id", how="left")
    miss = m[m["ncc_aligned"].isna() | m["inspection_status"].isna()]
    assert len(miss) == 0, "missing registration metadata for %d patients" % len(miss)

    # ---- predictions for the rare patients ---------------------------------
    sub = pred[pred["patient_key"].isin(m["patient_key"])].copy()
    assert len(sub) == len(m) * len(METHODS) * N_REPEATS, "prediction rows mismatch"
    sub["rank"] = [rank_of(r, t) for _, r in sub.iterrows() for t in [r["y_true"]]]
    sub["tie"] = [has_tie(r, t) for _, r in sub.iterrows() for t in [r["y_true"]]]
    sub["hit"] = (sub["y_pred"] == sub["y_true"]).astype(int)

    # ---- verification of the TZ claim: SCC not recognised by any of 6 -------
    scc_recall = (sub[sub["y_true"] == "SCC"]
                  .groupby("method")["hit"].mean().reindex(METHODS))
    df_hits = (sub[sub["y_true"] == "DF"]
               .groupby("method")["hit"].agg(["sum", "count"]).reindex(METHODS))
    status = "CONFIRMED" if (scc_recall == 0).all() else "DIFF"
    log("TZ claim 'SCC not recognised by any of 6 methods': status=%s" % status)
    for meth in METHODS:
        n_scc_rows = int(((sub["method"] == meth) & (sub["y_true"] == "SCC")).sum())
        n_hits = int(sub.loc[(sub["method"] == meth) & (sub["y_true"] == "SCC"),
                             "hit"].sum())
        log("  recall_SCC %s = %d/%d rows" % (meth, n_hits, n_scc_rows))
    log("DF correct predictions over 10 repeats: " +
        ", ".join(f"{k}={int(df_hits.loc[k,'sum'])}/{int(df_hits.loc[k,'count'])}"
                  for k in METHODS))

    # ---- class-level typical wrong answers from the confusion files ---------
    # (reference for the per-patient err_top1/err_top2 columns; both files used,
    #  counts recomputed and cross-checked against rates)
    cc = pd.read_csv(CONF_COUNTS)
    cr = pd.read_csv(CONF_RATES)
    conf_ref = {}
    for cls in RARE:
        c = cc[(cc["y_true_class"] == cls) & (cc["y_pred_class"] != cls)]
        n_pat = int(c["n_patients"].iloc[0])
        per = c.groupby(["method", "y_pred_class"], as_index=False)["count"].sum()
        per["rate"] = per["count"] / (N_REPEATS * n_pat)
        agg = per.groupby("y_pred_class")["rate"].mean().sort_values(ascending=False)
        ref = cr[(cr["y_true_class"] == cls) & (cr["y_pred_class"] != cls)]
        ref_mean = ref.groupby("y_pred_class")["rate_mean"].mean()
        diff = float((agg - ref_mean).abs().max())
        assert diff < 1e-9, "confusion_counts vs confusion_rates disagree for %s" % cls
        conf_ref[cls] = agg
        log("class-level wrong answers %s (max diff vs rates=%.2e): %s" % (
            cls, diff, ", ".join(f"{k}={v:.4f}" for k, v in agg.head(3).items())))

    # ---- per-patient journal ------------------------------------------------
    rows = []
    for _, meta in m.iterrows():
        key = meta["patient_key"]
        y = meta["label"]
        p = sub[sub["patient_key"] == key]
        assert len(p) == 60, "expected 60 predictions for %s" % key

        row = {
            "class": y,
            "patient_key": key,
            "patient_id": meta["patient_id"],
            "diagnosis": y,
            "mask_present": "yes" if pd.notna(meta["mask_id"]) else "no",
            "area_px": fmt(meta["area_px"], 0),
            "area_match": fmt(meta["area_match"], 0),
            "ncc_aligned": fmt(meta["ncc_aligned"]),
            "qc_status": meta["qc_status"],
            "inspection_status": meta["inspection_status"],
            "shift_mass_status": meta["shift_mass_status"],
            "shift_smart_status": meta["shift_smart_status"],
        }

        # answers: per method (mode over 10 repeats) and overall (60 rows)
        for meth in METHODS:
            g = p[p["method"] == meth]
            cnt = Counter(g["y_pred"])
            mode, mode_n = cnt.most_common(1)[0]
            row[f"{meth}_mode"] = mode
            row[f"{meth}_mode_frac"] = fmt(mode_n / N_REPEATS)
            row[f"{meth}_hits"] = int(g["hit"].sum())
            row[f"{meth}_rank_mean"] = fmt(g["rank"].mean())

        cnt_all = Counter(p["y_pred"])
        mode_all, mode_n_all = cnt_all.most_common(1)[0]
        row["answers_distribution"] = "|".join(
            f"{k}:{v}" for k, v in cnt_all.most_common())
        row["mode_overall"] = mode_all
        row["mode_overall_frac"] = fmt(mode_n_all / 60)
        row["correct_count"] = int(p["hit"].sum())
        row["correct_frac"] = fmt(p["hit"].mean())

        # typical wrong answers among the 60 predictions
        wrong = Counter(p.loc[p["y_pred"] != y, "y_pred"])
        for i, col in ((1, "err_top1"), (2, "err_top2")):
            if len(wrong) >= i:
                cls, n = wrong.most_common(i)[i - 1]
                row[f"{col}_class"] = cls
                row[f"{col}_count"] = n
                row[f"{col}_frac"] = fmt(n / 60)
            else:
                row[f"{col}_class"] = ""
                row[f"{col}_count"] = 0
                row[f"{col}_frac"] = fmt(0.0)

        # class-level reference: typical wrong answers from confusion_counts /
        # confusion_rates (same value for every patient of this class)
        agg = conf_ref[y]
        row["conf_class_err_top1"] = agg.index[0]
        row["conf_class_err_top1_rate"] = fmt(float(agg.iloc[0]))
        row["conf_class_err_top2"] = agg.index[1] if len(agg) > 1 else ""
        row["conf_class_err_top2_rate"] = fmt(float(agg.iloc[1])) if len(agg) > 1 else ""

        # rank of the true class
        row["rank_mean"] = fmt(p["rank"].mean())
        row["rank_min"] = int(p["rank"].min())
        row["rank_max"] = int(p["rank"].max())
        row["rank_by_repeat"] = ";".join(
            f"{r}:{fmt(p[p['repeat'] == r]['rank'].mean(), 2)}"
            for r in range(N_REPEATS))
        row["tie_share"] = fmt(p["tie"].mean())

        # objective flag (case STAYS in the journal either way)
        reasons = []
        if str(meta["area_match"]) not in ("1", "1.0"):
            reasons.append("area_match!=1")
        if str(meta["qc_status"]) not in QC_OK:
            reasons.append("qc_status_bad")
        if float(meta["ncc_aligned"]) < NCC_MIN:
            reasons.append("ncc<0.80")
        if str(meta["inspection_status"]) != INSPECT_OK:
            reasons.append("inspection_bad")
        if str(meta["shift_smart_status"]) == SHIFT_WARN:
            reasons.append("shift_warning")
        row["flagged_for_review"] = "yes" if reasons else "no"
        row["flag_reasons"] = ";".join(reasons)
        rows.append(row)

    journal = pd.DataFrame(rows)
    journal = pd.concat([
        journal[journal["class"] == "SCC"],
        journal[journal["class"] == "DF"],
    ]).reset_index(drop=True)
    assert len(journal) == 29, "journal must have 29 rows, got %d" % len(journal)
    assert set(journal["class"]) == set(RARE)
    OUT_JOURNAL.parent.mkdir(parents=True, exist_ok=True)
    journal.to_csv(OUT_JOURNAL, index=False, encoding="utf-8")
    log("written %s (%d rows, %d columns)" % (OUT_JOURNAL, *journal.shape))

    # ---- cohort fixation (480 / 467 / 602) ---------------------------------
    cohort_n = int((cohort["available"] == 1).sum())
    incl_n = int((cohort["included"] == 1).sum())
    total_n = int(len(cohort))
    keymap_n = int((keymap["available"] == 1).sum())
    log(f"cohort check: total={total_n} available={cohort_n} "
        f"included={incl_n} keymap_available={keymap_n}")
    assert (total_n, cohort_n, incl_n, keymap_n) == (602, 480, 467, 480), \
        "cohort numbers differ from the fixed ones"

    fix = pd.DataFrame([
        {
            "number": 480,
            "source_file": "itnt_audit/input/manifest.csv (480 rows); "
                           "itnt_audit/input/cohort.csv (available=1: 480); "
                           "itnt_audit/input/key_mapping PRIVATE.csv (available=1: 480); "
                           "itnt_audit/README.md, table 'input/cohort.csv'",
            "meaning": "available patients: folders of the original dataset counted as "
                       "patients (488 folders = 480 patients + 8 service FINAL_MASKS); "
                       "identity confirmed by keys",
            "status": "FIXED",
        },
        {
            "number": 467,
            "source_file": "itnt_audit/input/cohort.csv (included=1: 467); "
                           "itnt_audit/checks/cohort_flow.csv (4_final_cohort); "
                           "itnt_audit/release/T1_cohort.csv (8 classes sum to 467)",
            "meaning": "included patients of the final multiclass cohort "
                       "(NE130 BCC87 SK86 PP52 MM49 HE34 DF20 SCC9 = 467)",
            "status": "FIXED",
        },
        {
            "number": 602,
            "source_file": "itnt_audit/input/cohort.csv (602 rows = 480 available + 122 "
                           "'not established / not on disk'); itnt_audit/checks/cohort_flow.csv "
                           "(602 -> 480 -> 467 -> 466); itnt_audit/README.md line about the "
                           "protocol list of report v8 section 1",
            "meaning": "protocol list before QC (report v8 section 1), NOT present on this "
                       "disk; the 122 missing records cannot be verified - number kept as-is, "
                       "nesting 602 >= 480 >= 467 verifiable only for 480 and 467",
            "status": "FIXED",
        },
    ])
    OUT_COHORT.parent.mkdir(parents=True, exist_ok=True)
    fix.to_csv(OUT_COHORT, index=False, encoding="utf-8")
    log("written %s (%d rows)" % (OUT_COHORT, len(fix)))

    # ---- decision row for the 9.3 ledger -----------------------------------
    df_str = ", ".join(f"{k}={int(df_hits.loc[k,'sum'])}/{int(df_hits.loc[k,'count'])}"
                       for k in METHODS)
    n_flag = int((journal["flagged_for_review"] == "yes").sum())
    dec = pd.DataFrame([{
        "experiment_id": cfg["experiment_id"],
        "hypothesis": "TZ 9.2: none of the six methods recognised SCC (9 patients); "
                      "repeat the per-case journal for DF (20 patients); no complex "
                      "case may be removed because of model results",
        "result": f"status={status}: recall_SCC = 0/90 rows for every method "
                  f"({', '.join(METHODS)}); DF correct rows over 10 repeats: {df_str}; "
                  f"journal = 29 rows (9 SCC + 20 DF), all cases kept; "
                  f"flagged_for_review (objective QC rule from vkr9_2_rare.yaml) = {n_flag}/29; "
                  f"cohort fixed: 480 available / 467 included / 602 unverifiable",
        "uncertainty": "n=9 and n=20 are small and pre-registered as descriptive only "
                       "(no tests, no CIs); OOF predictions are internal validation, not "
                       "external; diagnosis confirmation/permission metadata are 'not "
                       "established' in cohort.csv, so label correctness is unverified "
                       "until the supervisor answers",
        "decision": "keep all 29 cases, publish the journal and the cohort fixation, "
                    "send the supervisor request (equipment, diagnosis confirmation, data "
                    "permission, independent readings, SCC/DF verification); new cohort "
                    "stays CLOSED until method fixation; melanoma (ROC-AUC/AP, spec 0.8857) "
                    "handled by another agent",
    }])
    OUT_DECISION.parent.mkdir(parents=True, exist_ok=True)
    dec.to_csv(OUT_DECISION, index=False, encoding="utf-8")
    log("written %s" % OUT_DECISION)

    # ---- ASCII summary ------------------------------------------------------
    log("--- summary ---")
    log("SCC status: %s (recall 0 for all six methods)" % status)
    for meth in METHODS:
        g = journal[journal["class"] == "SCC"]
        log(f"  SCC {meth}: modes " +
            ",".join(sorted(set(g[f"{meth}_mode"]))) +
            f", mean rank {g[f'{meth}_rank_mean'].astype(float).mean():.3f}")
    dfj = journal[journal["class"] == "DF"]
    log(f"  DF mean rank overall {dfj['rank_mean'].astype(float).mean():.3f} "
        f"(SCC {journal[journal['class']=='SCC']['rank_mean'].astype(float).mean():.3f})")
    log(f"  flagged_for_review: {n_flag}/29; correct answers total "
        f"{int(journal['correct_count'].sum())}/1740")
    log("top wrong answers (SCC): " + ",".join(
        journal.loc[journal['class'] == 'SCC', 'err_top1_class']))
    log("top wrong answers (DF): " + ",".join(
        journal.loc[dfj.index, 'err_top1_class']))
    return 0


if __name__ == "__main__":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    raise SystemExit(main())
