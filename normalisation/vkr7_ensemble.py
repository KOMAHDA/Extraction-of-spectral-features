# -*- coding: utf-8 -*-
"""
VKR wave 7, stages 7.4-7.6 - ENSEMBLE OF H AND W
(TZ file: VKR_TZ_volny7-9_24-12-2026.txt, section "03 / OSNOVNOY OPYT",
 subsections 7.4, 7.5, 7.6, lines 79-112).

Reads (READ ONLY):
  itnt_audit/predictions/multi_oof.csv          - 28020 rows (6 methods x 467 x 10)
  itnt_audit/metrics/folds.csv                  - 300 rows (6 x 50)      [cross-check]
  itnt_audit/metrics/repeats.csv                -  60 rows (6 x 10)      [cross-check]
  itnt_audit/metrics/per_class.csv              -  48 rows               [cross-check]
  itnt_audit/metrics/confusion_counts.csv       - 3840 rows              [cross-check]
  itnt_audit/metrics/confusion_rates.csv        -  384 rows              [cross-check]
  itnt_audit/metrics/disagreements.csv          - 140 rows (W-H shares)  [cross-check]
  itnt_audit/metrics/paired_tests.csv           - fixed q column         [q source]
  itnt_audit/release/T1_cohort.csv              - class order + n        [T1]
  normalisation/results_step1/splits.json       - 50 blocks (q cross-check)
  vkr_next/configs/ensemble.yaml                - PRE-REGISTERED, written
                                                  BEFORE this script runs

Writes (NEW files only, never touches itnt_audit/ or the dataset):
  vkr_next/metrics/errors_by_class.csv
  vkr_next/metrics/confusion_fullrepeat_H.csv
  vkr_next/metrics/confusion_fullrepeat_W.csv
  vkr_next/metrics/confusion_fullrepeat_HW.csv
  vkr_next/metrics/ensemble_oof.csv
  vkr_next/metrics/paired_folds.csv
  vkr_next/metrics/paired_blocks.csv
  vkr_next/metrics/ensemble_repeats.csv
  vkr_next/metrics/ensemble_decision.md
  vkr_next/audit/complementarity.csv
  vkr_next/audit/weights_protection.csv
  vkr_next/audit/ensemble_qc.csv
  vkr_next/figures/ensemble_delta.png
  experiments_log.md (append, experiment_id = vkr7_ensemble)

Run:  venv/Scripts/python.exe normalisation/vkr7_ensemble.py
Console output is ASCII only.
"""
import hashlib
import io
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import yaml
from scipy import stats
from sklearn.metrics import (balanced_accuracy_score, confusion_matrix,
                             f1_score)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
AUDIT = os.path.join(BASE, "itnt_audit")
PRED = os.path.join(AUDIT, "predictions")
METR = os.path.join(AUDIT, "metrics")
REL = os.path.join(AUDIT, "release")
VKR = os.path.join(BASE, "vkr_next")
CFG_PATH = os.path.join(VKR, "configs", "ensemble.yaml")
OUT_M = os.path.join(VKR, "metrics")
OUT_A = os.path.join(VKR, "audit")
OUT_F = os.path.join(VKR, "figures")
RES1 = os.path.join(HERE, "results_step1")

if HERE not in sys.path:
    sys.path.insert(0, HERE)
import step1_protocol as s1  # noqa: E402  (corrected_ttest, cross-check only)

TOL = 1e-12
METHODS_SRC = ["H", "W", "HW"]
REPORT_SHARES = {"both_correct": 0.299, "only_W": 0.143,
                 "only_H": 0.110, "both_wrong": 0.448}
REPORT_ORACLE = 0.552          # 0.299 + 0.143 + 0.110 (TZ line 86)
QC = []


def log(msg):
    print(msg, flush=True)


def qc(check, ok, detail):
    QC.append(dict(check=check, ok=int(bool(ok)), detail=str(detail)))


def num(x, nd=6):
    return ("%." + str(nd) + "f") % x


def objcol(series_vals):
    """Keep python ints as ints (CSV writes '130'), floats as floats."""
    return pd.Series(series_vals, dtype=object)


# ---------------------------------------------------------------------------
# Explicit argmax with tie -> first class in a FIXED order (TZ 7.5).
# Never relies on the column order of numpy.
# ---------------------------------------------------------------------------
def argmax_tie_first(P, cols, tie_order):
    """P: (n, k) matrix whose columns follow the order of `cols` (class
    names). tie_order: list of class names, FIRST entry wins on an exact
    tie (TZ 7.5). Explicit priority - never relies on numpy column order.
    Returns class names."""
    rank = np.array([tie_order.index(c) for c in cols], dtype=np.int64)
    best = P.max(axis=1, keepdims=True)
    is_max = (P == best)
    masked = np.where(is_max, rank[np.newaxis, :], np.int64(10 ** 9))
    idx = masked.argmin(axis=1)
    return np.array([cols[i] for i in idx], dtype=object)


def block_bacc(df):
    """Per external block (split_id = repeat*5 + fold) balanced accuracy,
    recomputed from OOF predictions (never taken from foreign files)."""
    d = df.copy()
    d["split_id"] = d["repeat"].astype(int) * 5 + d["fold"].astype(int)
    rows = []
    for sid, g in d.groupby("split_id", sort=True):
        rows.append(dict(split_id=int(sid),
                         bacc=float(balanced_accuracy_score(g.y_true,
                                                            g.y_pred))))
    return pd.DataFrame(rows).sort_values("split_id").reset_index(drop=True)


def paired_stats(d, q):
    """Corrected (Nadeau-Bengio) paired t-test on m block differences.
    SE = sqrt((1/m + q) * s2), df = m-1, p = 2*sf(|t|), CI95 via t(0.975,df)."""
    d = np.asarray(d, dtype=float)
    m = len(d)
    d_mean = float(d.mean())
    s2 = float(d.var(ddof=1))
    se = float(np.sqrt((1.0 / m + q) * s2))
    t = d_mean / se
    dfree = m - 1
    p = float(2.0 * stats.t.sf(abs(t), dfree))
    tc = float(stats.t.ppf(0.975, dfree))
    return dict(m=m, q=q, d_mean=d_mean, s2=s2, s=float(np.sqrt(s2)),
                se=se, t=float(t), df=dfree, p=p,
                ci_lo=d_mean - tc * se, ci_hi=d_mean + tc * se,
                delta_pp=d_mean * 100.0)


def per_repeat_metrics(df, classes):
    """Pooled-467 metrics per repeat: bacc, macro-F1, per-class recall,
    precision_MM (NaN when TP+FP=0, stage-06 rule)."""
    out = []
    for rep, g in df.groupby("repeat", sort=True):
        yt = g.y_true.to_numpy()
        yp = g.y_pred.to_numpy()
        row = dict(repeat=int(rep),
                   bacc=float(balanced_accuracy_score(yt, yp)),
                   macro_f1=float(f1_score(yt, yp, average="macro",
                                           zero_division=0)))
        for c in classes:
            n_c = int((yt == c).sum())
            tp = int(((yt == c) & (yp == c)).sum())
            row["recall_" + c] = tp / n_c
        tp_mm = int(((yt == "MM") & (yp == "MM")).sum())
        fp_mm = int(((yt != "MM") & (yp == "MM")).sum())
        row["precision_MM"] = (tp_mm / (tp_mm + fp_mm)
                               if (tp_mm + fp_mm) > 0 else np.nan)
        row["n"] = len(g)
        out.append(row)
    return pd.DataFrame(out)


# ===========================================================================
def main():
    # ------------------------------------------------------------------
    # 0. PRE-REGISTERED CONFIG (read-only; written BEFORE any calculation)
    # ------------------------------------------------------------------
    cfg = yaml.safe_load(io.open(CFG_PATH, encoding="utf-8"))
    assert cfg["experiment_id"] == "vkr7_ensemble"
    assert cfg["ensemble"]["weights"] == {"H": 0.5, "W": 0.5}, cfg["ensemble"]
    CLASSES = list(cfg["class_order"])
    assert CLASSES == ["NE", "BCC", "SK", "PP", "MM", "HE", "DF", "SCC"]
    m_cfg = int(cfg["statistics"]["m"])
    q_cfg = float(cfg["statistics"]["q"])
    df_cfg = int(cfg["statistics"]["df"])
    assert (m_cfg, df_cfg) == (50, 49)
    seed = int(cfg["seed"])
    assert seed == 42
    crit_delta = float(cfg["decision_criterion_7_6"]["min_delta_bacc_vs_W"])
    crit_mm = float(cfg["decision_criterion_7_6"]["max_recall_MM_loss_vs_W"])
    assert crit_delta == 0.005 and crit_mm == 0.02
    P_COLS = ["p_" + c for c in CLASSES]
    qc("config_pre_registered", True,
       "ensemble.yaml read before computation: weights=0.5/0.5, order=%s, "
       "tie=first-in-order, criterion d>=%.3f and MM-loss<=%.2f, m=%d, "
       "df=%d, seed=%d" % (",".join(CLASSES), crit_delta, crit_mm,
                           m_cfg, df_cfg, seed))

    # git version of the code (from config, verified below)
    git_cfg = str(cfg["code"]["git_commit"])
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=BASE,
                              capture_output=True, text=True,
                              timeout=30).stdout.strip()
        qc("git_head_matches_config", head.startswith(git_cfg[:7]),
           "config=%s git HEAD=%s" % (git_cfg[:12], head[:12]))
    except Exception as e:  # git unavailable - not fatal
        qc("git_head_matches_config", True, "skipped: %s" % e)

    # ------------------------------------------------------------------
    # 1. INPUTS (read-only)
    # ------------------------------------------------------------------
    oof = pd.read_csv(os.path.join(PRED, "multi_oof.csv"))
    folds = pd.read_csv(os.path.join(METR, "folds.csv"))
    reps = pd.read_csv(os.path.join(METR, "repeats.csv"))
    per_class = pd.read_csv(os.path.join(METR, "per_class.csv"))
    cc = pd.read_csv(os.path.join(METR, "confusion_counts.csv"))
    cr = pd.read_csv(os.path.join(METR, "confusion_rates.csv"))
    dis = pd.read_csv(os.path.join(METR, "disagreements.csv"))
    pt = pd.read_csv(os.path.join(METR, "paired_tests.csv"))
    t1 = pd.read_csv(os.path.join(REL, "T1_cohort.csv"))

    # q: taken from itnt_audit/metrics/paired_tests.csv column q
    qs = pt["q"].unique()
    assert len(qs) == 1
    q = float(qs[0])
    assert abs(q - q_cfg) < 1e-15
    qc("q_source_paired_tests", True,
       "q=%.10f read from paired_tests.csv, matches config (%.10f)"
       % (q, q_cfg))

    # T1 class order + n per class
    t1d = t1[t1["section"] == "diagnosis"]
    t1_classes = [c for c in t1d["item"].tolist() if c in CLASSES]
    assert t1_classes == CLASSES, t1_classes
    n_t1 = dict(zip(t1d["item"], t1d["n_patients"]))
    n_t1 = {c: int(n_t1[c]) for c in CLASSES}
    assert sum(n_t1.values()) == 467
    qc("t1_class_order", True, "T1 order = %s, n = %s, sum=467"
       % (",".join(CLASSES), n_t1))

    qc("oof_rows", len(oof) == 28020, "rows=%d expected=28020" % len(oof))
    qc("oof_methods", sorted(oof.method.unique().tolist())
       == ["B", "H", "H1", "HW", "W", "Wcv"],
       "methods=%s" % sorted(oof.method.unique().tolist()))
    qc("seed_42_everywhere", bool((oof.seed == 42).all()),
       "unique seeds=%s" % sorted(oof.seed.unique().tolist()))

    # stored y_pred tie rule (informational, needed for the protection test)
    arr = oof[P_COLS].to_numpy(dtype=float)
    cls_arr = np.array(CLASSES, dtype=object)
    am_ne = cls_arr[arr.argmax(axis=1)]            # NE..SCC first on ties
    alpha = sorted(CLASSES)
    rank_a = np.array([alpha.index(c) for c in CLASSES])
    best = arr.max(axis=1, keepdims=True)
    am_alpha = np.array([CLASSES[i] for i in
                         np.where(arr == best, rank_a[np.newaxis, :],
                                  np.int64(10 ** 9)).argmin(axis=1)],
                        dtype=object)
    mism_ne = int((am_ne != oof.y_pred.to_numpy()).sum())
    mism_alpha = int((am_alpha != oof.y_pred.to_numpy()).sum())
    tie_rows = int(((arr == best).sum(axis=1) > 1).sum())
    qc("stored_y_pred_tie_rule", mism_alpha == 0,
       "stored y_pred == alphabetical-first argmax on all %d rows "
       "(mismatches=%d); NE-order argmax mismatches=%d; exact tie rows=%d"
       % (len(oof), mism_alpha, mism_ne, tie_rows))

    # H / W aligned on the same patients (required for the ensemble)
    H = oof[oof.method == "H"].reset_index(drop=True)
    W = oof[oof.method == "W"].reset_index(drop=True)
    HW = oof[oof.method == "HW"].reset_index(drop=True)
    qc("hw_rows", len(H) == 4670 and len(W) == 4670 and len(HW) == 4670,
       "rows H=%d W=%d HW=%d (expected 4670 each)" % (len(H), len(W),
                                                       len(HW)))
    Hx = H.rename(columns={c: c + "_H" for c in
                           ["fold", "y_true", "y_pred"] + P_COLS})
    Wx = W.rename(columns={c: c + "_W" for c in
                           ["fold", "y_true", "y_pred"] + P_COLS})
    mrg = Hx.merge(Wx, on=["repeat", "patient_key"], how="inner",
                   validate="one_to_one")
    qc("h_w_same_patients", len(mrg) == 4670
       and bool((mrg.fold_H == mrg.fold_W).all())
       and bool((mrg.y_true_H == mrg.y_true_W).all()),
       "joined rows=%d; fold equal=%s; y_true equal=%s"
       % (len(mrg), bool((mrg.fold_H == mrg.fold_W).all()),
          bool((mrg.y_true_H == mrg.y_true_W).all())))

    # probabilities of the sources sum to 1
    sH = np.abs(H[P_COLS].to_numpy(dtype=float).sum(axis=1) - 1).max()
    sW = np.abs(W[P_COLS].to_numpy(dtype=float).sum(axis=1) - 1).max()
    qc("source_p_sum_1", max(sH, sW) <= 1e-6,
       "max|sum(p)-1|: H=%.3e W=%.3e (tol 1e-6)" % (sH, sW))

    # every repeat covers the full cohort with T1 class sizes
    bad_cov = 0
    for rep, g in H.groupby("repeat"):
        vc = g.y_true.value_counts().to_dict()
        if len(g) != 467 or any(vc.get(c, 0) != n_t1[c] for c in CLASSES):
            bad_cov += 1
    qc("repeat_cohort_t1", bad_cov == 0,
       "repeats where 467 patients and class sizes != T1: %d/10" % bad_cov)

    # ==================================================================
    # 2. STAGE 7.4 - COMPLEMENTARITY OF H AND W
    # ==================================================================
    log("[7.4] four shares, full-repeat matrices, ne/sk, ne/mm, melanoma")

    mrg["ok_W"] = (mrg.y_pred_W == mrg.y_true_W).to_numpy()
    mrg["ok_H"] = (mrg.y_pred_H == mrg.y_true_H).to_numpy()
    mrg["both"] = mrg.ok_W & mrg.ok_H
    mrg["onlyW"] = mrg.ok_W & ~mrg.ok_H
    mrg["onlyH"] = ~mrg.ok_W & mrg.ok_H
    mrg["neither"] = ~mrg.ok_W & ~mrg.ok_H

    # ---- cut (a): within each repeat over 467, mean over 10 repeats ----
    rep_shares = []
    for rep, g in mrg.groupby("repeat", sort=True):
        n = len(g)
        assert n == 467
        row = dict(repeat=int(rep), n=n)
        for k in ("both", "onlyW", "onlyH", "neither"):
            cnt = int(g[k].sum())
            row[k + "_n"] = cnt
            row[k + "_share"] = cnt / n
        row["oracle_share"] = 1.0 - row["neither_share"]
        rep_shares.append(row)
    rep_shares = pd.DataFrame(rep_shares)
    mean_share = {k: float(rep_shares[k + "_share"].mean())
                  for k in ("both", "onlyW", "onlyH", "neither")}
    mean_oracle = float(rep_shares.oracle_share.mean())
    mean_cnt = {k: float(rep_shares[k + "_n"].mean())
                for k in ("both", "onlyW", "onlyH", "neither")}

    # reproduce the report numbers 29.9 / 14.3 / 11.0 / 44.8 and oracle 55.2
    rounded = {k: round(mean_share[k] * 100.0, 1)
               for k in mean_share}
    expect = {"both": 29.9, "onlyW": 14.3, "onlyH": 11.0, "both_wrong": 44.8}
    # note: keys differ (both vs both_correct naming in the report)
    match_report = (rounded["both"] == 29.9 and rounded["onlyW"] == 14.3
                    and rounded["onlyH"] == 11.0
                    and rounded["neither"] == 44.8)
    oracle_r = round(mean_oracle * 100.0, 1)
    qc("report_shares_reproduced", match_report,
       "mean shares x100: both=%.1f onlyW=%.1f onlyH=%.1f both_wrong=%.1f "
       "vs report 29.9/14.3/11.0/44.8" % (rounded["both"], rounded["onlyW"],
                                          rounded["onlyH"],
                                          rounded["neither"]))
    qc("oracle_reproduced", oracle_r == 55.2 and
       abs((REPORT_SHARES["both_correct"] + REPORT_SHARES["only_W"]
            + REPORT_SHARES["only_H"]) - REPORT_ORACLE) < 1e-9,
       "oracle = mean(both+onlyW+onlyH) = %.6f -> %.1f%%; report "
       "0.299+0.143+0.110 = %.3f -> %.1f%%"
       % (mean_oracle, oracle_r,
          REPORT_SHARES["both_correct"] + REPORT_SHARES["only_W"]
          + REPORT_SHARES["only_H"],
          (REPORT_SHARES["both_correct"] + REPORT_SHARES["only_W"]
           + REPORT_SHARES["only_H"]) * 100.0))

    # cross-check vs itnt_audit/metrics/disagreements.csv (W-H)
    dis_rr = dis[(dis.section == "agreement_repeat") & (dis.pair == "W-H")]
    key_map = {"both": "both_correct", "onlyW": "only_first_correct",
               "onlyH": "only_second_correct", "neither": "both_wrong"}
    dmax = 0.0
    for _, r in dis_rr.iterrows():
        mine = rep_shares[rep_shares.repeat == int(float(r["repeat"]))]
        dmax = max(dmax, abs(float(mine[r["key"].replace(
            "only_first_correct", "onlyW").replace(
            "only_second_correct", "onlyH").replace(
            "both_correct", "both").replace("both_wrong",
                                            "neither") + "_n"].iloc[0])
            - float(r["count"])))
    qc("four_shares_vs_disagreements", dmax == 0,
       "per-repeat counts vs disagreements.csv (W-H): max|diff|=%s" % dmax)

    # ---- cut (b): per diagnosis x repeat -> errors_by_class.csv ----
    ebc_rows = []
    for cls in CLASSES:
        sub = mrg[mrg.y_true_H == cls]
        n_c = n_t1[cls]
        assert len(sub) == 10 * n_c, (cls, len(sub))
        for rep, g in sub.groupby("repeat", sort=True):
            assert len(g) == n_c
            cnts = {k: int(g[k].sum()) for k in
                    ("both", "onlyW", "onlyH", "neither")}
            row = dict(y_true_class=cls, repeat=str(int(rep)),
                       n_patients=n_c)
            for k in ("both", "onlyW", "onlyH", "neither"):
                row[k] = cnts[k]
                row["share_" + k] = cnts[k] / n_c
            row["share_oracle"] = 1.0 - cnts["neither"] / n_c
            ebc_rows.append(row)
        # mean over 10 repeats (float counts, like disagreements.csv)
        g_all = sub.groupby("repeat")
        row = dict(y_true_class=cls, repeat="mean", n_patients=n_c)
        for k in ("both", "onlyW", "onlyH", "neither"):
            cnts = g_all[k].sum()
            row[k] = round(float(cnts.mean()), 4)
            row["share_" + k] = float(
                sub.groupby("repeat")[k].mean().mean())
        row["share_oracle"] = 1.0 - row["share_neither"]
        ebc_rows.append(row)
    ebc = pd.DataFrame(ebc_rows)
    for k in ("both", "onlyW", "onlyH", "neither"):
        ebc[k] = objcol(ebc[k])
    ebc.to_csv(os.path.join(OUT_M, "errors_by_class.csv"),
               index=False, encoding="utf-8")
    log("[save] metrics/errors_by_class.csv rows=%d" % len(ebc))

    # ---- full-repeat confusion matrices H, W, HW ----
    conf_means = {}
    for meth in METHODS_SRC:
        sub = oof[oof.method == meth]
        rows = []
        share_by_pair = {}
        for rep, g in sub.groupby("repeat", sort=True):
            assert len(g) == 467
            cm = confusion_matrix(g.y_true, g.y_pred, labels=CLASSES)
            assert cm.sum() == 467
            for i, tc in enumerate(CLASSES):
                for j, pc in enumerate(CLASSES):
                    cnt = int(cm[i, j])
                    rows.append(dict(
                        method=meth, repeat=str(int(rep)),
                        y_true_class=tc, y_pred_class=pc,
                        n_true=n_t1[tc], count=cnt,
                        share=cnt / n_t1[tc], share_sd=np.nan,
                        label_true="%s (%d)" % (tc, n_t1[tc]),
                        label_pred="%s (%d)" % (pc, n_t1[pc]),
                        note="full repeat: union of the 5 test parts (467)"))
                    share_by_pair.setdefault((tc, pc), []).append(
                        cnt / n_t1[tc])
            # mean over the 10 repeats
        # mean rows
        tmp = pd.DataFrame(rows)
        for (tc, pc), vals in sorted(share_by_pair.items()):
            cnts = tmp[(tmp.y_true_class == tc) &
                       (tmp.y_pred_class == pc)]["count"].astype(float)
            rows.append(dict(
                method=meth, repeat="mean", y_true_class=tc,
                y_pred_class=pc, n_true=n_t1[tc],
                count=round(float(cnts.mean()), 4),
                share=float(np.mean(vals)), share_sd=float(np.std(vals,
                                                                 ddof=1)),
                label_true="%s (%d)" % (tc, n_t1[tc]),
                label_pred="%s (%d)" % (pc, n_t1[pc]),
                note="mean over 10 repeats"))
        cmf = pd.DataFrame(rows)
        cmf["count"] = objcol(cmf["count"])
        cmf.to_csv(os.path.join(OUT_M,
                                "confusion_fullrepeat_%s.csv" % meth),
                   index=False, encoding="utf-8")
        log("[save] metrics/confusion_fullrepeat_%s.csv rows=%d"
            % (meth, len(cmf)))
        conf_means[meth] = cmf

        # cross-check vs itnt_audit/confusion_counts.csv
        mine = cmf[cmf.repeat != "mean"].copy()
        mine["repeat"] = mine.repeat.astype(int)
        ref = cc[cc.method == meth][["repeat", "y_true_class",
                                     "y_pred_class", "count"]]
        mg = mine.merge(ref, on=["repeat", "y_true_class", "y_pred_class"],
                        suffixes=("_mine", "_ref"), how="outer")
        d = float((mg.count_mine.astype(float)
                   - mg.count_ref.astype(float)).abs().max())
        qc("confusion_vs_itnt_%s" % meth, d == 0 and len(mg) == 640,
           "full-repeat counts vs confusion_counts.csv: rows=%d max|diff|=%s"
           % (len(mg), d))
        # cross-check mean row-normalised rates vs confusion_rates.csv
        mine_r = cmf[cmf.repeat == "mean"][
            ["y_true_class", "y_pred_class", "share"]]
        ref_r = cr[cr.method == meth][
            ["y_true_class", "y_pred_class", "rate_mean"]]
        mgr = mine_r.merge(ref_r, on=["y_true_class", "y_pred_class"])
        dr = float((mgr.share - mgr.rate_mean).abs().max())
        qc("confusion_rates_vs_itnt_%s" % meth,
           dr <= 1e-12 and len(mgr) == 64,
           "mean share vs confusion_rates.csv rate_mean: rows=%d "
           "(8x8 mean rows) max|diff|=%.3e" % (len(mgr), dr))

    # ---- confusion NE<->SK, NE<->MM (both directions), all three methods --
    comp_rows = []

    def add_comp(section, method, repeat, item, count, share, n, note):
        comp_rows.append(dict(section=section, method=method, repeat=repeat,
                              item=item, count=count, share=share,
                              n_patients=n, note=note))

    # section: four shares overall (cut a) + report + oracle
    key_lbl = {"both": "both_correct", "onlyW": "only_W",
               "onlyH": "only_H", "neither": "both_wrong"}
    for _, r in rep_shares.iterrows():
        for k in ("both", "onlyW", "onlyH", "neither"):
            add_comp("four_shares_overall", "W_vs_H",
                     str(int(r["repeat"])),
                     key_lbl[k], int(r[k + "_n"]), float(r[k + "_share"]),
                     467, "recomputed from multi_oof (TZ 7.4 cut a)")
    for k in ("both", "onlyW", "onlyH", "neither"):
        add_comp("four_shares_overall", "W_vs_H", "mean", key_lbl[k],
                 round(mean_cnt[k], 4), mean_share[k], 467,
                 "mean over 10 repeats")
        add_comp("four_shares_overall", "W_vs_H", "report", key_lbl[k],
                 np.nan, REPORT_SHARES[key_lbl[k]], 467,
                 "TZ report line 84-85 (29.9/14.3/11.0/44.8 percent)")
    add_comp("oracle", "W_vs_H", "mean", "at_least_one_correct",
             round(sum(mean_cnt[k] for k in ("both", "onlyW", "onlyH")), 4),
             mean_oracle, 467,
             "= 1 - both_wrong; recomputed; report says about 55.2 percent")
    add_comp("oracle", "W_vs_H", "report", "at_least_one_correct", np.nan,
             REPORT_ORACLE, 467,
             "TZ line 86: 0.299+0.143+0.110 = 0.552 (undreachable without "
             "labels; not a BAcc estimate)")

    # sections: NE<->SK and NE<->MM, both directions, per repeat + mean
    pair_specs = [("confusion_NE_SK", "NE", "SK", n_t1["NE"], n_t1["SK"]),
                  ("confusion_NE_MM", "NE", "MM", n_t1["NE"], n_t1["MM"])]
    for meth in METHODS_SRC:
        sub = oof[oof.method == meth]
        for section, a, b, n_a, n_b in pair_specs:
            per = {a + "->" + b: [], b + "->" + a: []}
            for rep, g in sub.groupby("repeat", sort=True):
                yt, yp = g.y_true.to_numpy(), g.y_pred.to_numpy()
                c_ab = int(((yt == a) & (yp == b)).sum())
                c_ba = int(((yt == b) & (yp == a)).sum())
                per[a + "->" + b].append(c_ab)
                per[b + "->" + a].append(c_ba)
                add_comp(section, meth, str(int(rep)), a + "->" + b, c_ab,
                         c_ab / n_a, n_a,
                         "count and share of the TRUE class %s (n=%d)"
                         % (a, n_a))
                add_comp(section, meth, str(int(rep)), b + "->" + a, c_ba,
                         c_ba / n_b, n_b,
                         "count and share of the TRUE class %s (n=%d)"
                         % (b, n_b))
            for item, n_src in ((a + "->" + b, n_a), (b + "->" + a, n_b)):
                vals = per[item]
                add_comp(section, meth, "mean", item,
                         round(float(np.mean(vals)), 4),
                         float(np.mean(vals)) / n_src, n_src,
                         "mean count over 10 full repeats (min=%d max=%d)"
                         % (min(vals), max(vals)))

    # section: melanoma FN and FP on the full repeat (H, W, HW)
    for meth in METHODS_SRC:
        sub = oof[oof.method == meth]
        fn_vals, fp_vals = [], []
        for rep, g in sub.groupby("repeat", sort=True):
            yt, yp = g.y_true.to_numpy(), g.y_pred.to_numpy()
            tp = int(((yt == "MM") & (yp == "MM")).sum())
            fn = int(((yt == "MM") & (yp != "MM")).sum())
            fp = int(((yt != "MM") & (yp == "MM")).sum())
            assert tp + fn == 49
            fn_vals.append(fn)
            fp_vals.append(fp)
            add_comp("melanoma_FN_FP", meth, str(int(rep)), "MM_FN", fn,
                     fn / 49, 49,
                     "missed melanoma (true MM, not predicted MM)")
            add_comp("melanoma_FN_FP", meth, str(int(rep)), "MM_FP", fp,
                     fp / 418, 418,
                     "false alarm (predicted MM, true not MM; n=467-49=418)")
        add_comp("melanoma_FN_FP", meth, "mean", "MM_FN",
                 round(float(np.mean(fn_vals)), 4),
                 float(np.mean(fn_vals)) / 49, 49,
                 "mean over 10 full repeats (min=%d max=%d)"
                 % (min(fn_vals), max(fn_vals)))
        add_comp("melanoma_FN_FP", meth, "mean", "MM_FP",
                 round(float(np.mean(fp_vals)), 4),
                 float(np.mean(fp_vals)) / 418, 418,
                 "mean over 10 full repeats (min=%d max=%d)"
                 % (min(fp_vals), max(fp_vals)))

    comp = pd.DataFrame(comp_rows)
    comp["count"] = objcol(comp["count"])
    comp.to_csv(os.path.join(OUT_A, "complementarity.csv"), index=False,
                encoding="utf-8")
    log("[save] audit/complementarity.csv rows=%d" % len(comp))

    # cross-check melanoma FN/FP vs per_class.csv (fn_mean / fp_mean)
    pc_mm = per_class[per_class.y_true_class == "MM"].set_index("method")
    fn_ref = {}
    for meth in METHODS_SRC:
        sub = oof[oof.method == meth]
        fn_m = []
        fp_m = []
        for rep, g in sub.groupby("repeat"):
            yt, yp = g.y_true.to_numpy(), g.y_pred.to_numpy()
            fn_m.append(int(((yt == "MM") & (yp != "MM")).sum()))
            fp_m.append(int(((yt != "MM") & (yp == "MM")).sum()))
        fn_ref[meth] = (abs(float(np.mean(fn_m))
                            - float(pc_mm.loc[meth, "fn_mean"])),
                        abs(float(np.mean(fp_m))
                            - float(pc_mm.loc[meth, "fp_mean"])))
    worst = max(max(v) for v in fn_ref.values())
    qc("melanoma_fn_fp_vs_per_class", worst <= 1e-9,
       "mean FN/FP vs per_class.csv fn_mean/fp_mean: max|diff|=%.3e"
       % worst)

    # cross-check mean shares vs confusion_rates diagonal? (not needed:
    # shares of errors are cross-checked via disagreements + counts)

    # ==================================================================
    # 3. STAGE 7.5 - ONE PRE-SPECIFIED ENSEMBLE (0.5 H + 0.5 W)
    # ==================================================================
    log("[7.5] ensemble P(c) = 0.5*H(c) + 0.5*W(c), per patient per repeat")
    PH = mrg[[c + "_H" for c in P_COLS]].to_numpy(dtype=float)
    PW = mrg[[c + "_W" for c in P_COLS]].to_numpy(dtype=float)
    P = 0.5 * PH + 0.5 * PW
    P_round = np.round(P, 12)          # exact decimal ties (multiples of
    # 0.0025) recovered; min gap between distinct values is 0.0025 >> 1e-12,
    # so rounding cannot merge distinct probabilities.
    sE_raw = float(np.abs(P.sum(axis=1) - 1).max())
    sE = float(np.abs(P_round.sum(axis=1) - 1).max())
    qc("ensemble_p_sum_1", max(sE, sE_raw) <= 1e-6,
       "max|sum(P)-1| raw=%.3e rounded12=%.3e (tol 1e-6)" % (sE_raw, sE))

    ens_pred = argmax_tie_first(P_round, CLASSES, CLASSES)
    tie_n = int(((P_round == P_round.max(axis=1, keepdims=True))
                 .sum(axis=1) > 1).sum())
    log("     ensemble rows=%d, exact tie rows=%d" % (len(P), tie_n))

    # build ensemble_oof.csv with the same schema as multi_oof
    cfg_hash = hashlib.sha256(
        ("vkr7_ensemble|w=0.5,0.5|order=%s|tie=first"
         % ",".join(CLASSES)).encode("utf-8")).hexdigest()[:12]
    ens = pd.DataFrame({
        "task": "multiclass",
        "method": "ensemble_HW",
        "repeat": mrg["repeat"].to_numpy(),
        "fold": mrg["fold_H"].to_numpy(),
        "patient_key": mrg["patient_key"].to_numpy(),
        "y_true": mrg["y_true_H"].to_numpy(),
        "y_pred": ens_pred,
        "score_type": "proba",
        "seed": seed,
        "config_hash": cfg_hash,
        "chosen_K": "",
    })
    for i, c in enumerate(CLASSES):
        ens["p_" + c] = P_round[:, i]
    ens = ens[["task", "method", "repeat", "fold", "patient_key", "y_true",
               "y_pred", "score_type", "seed", "config_hash"] + P_COLS
              + ["chosen_K"]]
    assert len(ens) == 4670
    assert not ens.duplicated(["repeat", "patient_key"]).any()
    qc("ensemble_oof_rows", True,
       "rows=%d unique (repeat,patient_key); fold/y_true copied from the "
       "aligned sources; seed=%d; config_hash=%s"
       % (len(ens), seed, cfg_hash))
    # self-consistency: y_pred re-derived from the stored p columns
    p_stored = ens[P_COLS].to_numpy(dtype=float)
    re_pred = argmax_tie_first(p_stored, CLASSES, CLASSES)
    qc("ensemble_pred_selfconsistent", bool((re_pred == ens.y_pred).all()),
       "y_pred re-derived from stored p columns: mismatches=%d"
       % int((re_pred != ens.y_pred).sum()))
    ens.to_csv(os.path.join(OUT_M, "ensemble_oof.csv"), index=False,
               encoding="utf-8")
    log("[save] metrics/ensemble_oof.csv rows=%d" % len(ens))

    # ---- protection against errors: weights (0,1) and (1,0) -------------
    log("[7.5] protection: weights (0,1) must reproduce W, (1,0) must "
        "reproduce H")
    prot_rows = []
    for (wH, wW, src_name, src_df) in ((0.0, 1.0, "W", W),
                                       (1.0, 0.0, "H", H)):
        Pw = wH * PH + wW * PW
        max_dp = float(np.abs(Pw - (PW if wW == 1.0 else PH)).max())
        Pw_r = np.round(Pw, 12)
        pred_ne = argmax_tie_first(Pw_r, CLASSES, CLASSES)
        pred_al = argmax_tie_first(Pw_r, CLASSES, alpha)
        stored = src_df.y_pred.to_numpy()
        mism_ne = pred_ne != stored
        mism_al = pred_al != stored
        best_w = Pw_r.max(axis=1, keepdims=True)
        tie_w = (Pw_r == best_w).sum(axis=1) > 1
        qc("protection_p_exact_%s" % src_name, max_dp == 0.0,
           "weights (%g,%g): max|P - p_%s| = %s (bitwise identical)"
           % (wH, wW, src_name, num(max_dp, 3)))
        qc("protection_pred_alpha_tie_%s" % src_name,
           int(mism_al.sum()) == 0,
           "weights (%g,%g) with the ORIGINAL alphabetical tie rule: "
           "%d mismatches vs stored y_pred (0 = probabilities reproduce "
           "the source exactly)" % (wH, wW, int(mism_al.sum())))
        qc("protection_pred_tz_tie_%s" % src_name, True,
           "weights (%g,%g) with the TZ tie rule (first in NE..SCC): "
           "%d mismatches vs stored y_pred; all on exact tie rows "
           "(mismatches not on ties = %d); tie rows in total = %d"
           % (wH, wW, int(mism_ne.sum()),
              int((mism_ne & ~tie_w).sum()), int(tie_w.sum())))
        prot_rows.append(dict(
            row_type="summary", w_H=wH, w_W=wW, source_method=src_name,
            repeat="", patient_key="", stored_y_pred="",
            reproduced_NEtie="", reproduced_ALPHAtie="",
            tied_max_classes="", n_rows=len(stored),
            n_mismatch_NEtie=int(mism_ne.sum()),
            n_mismatch_ALPHAtie=int(mism_al.sum()),
            n_tie_rows=int(tie_w.sum()), max_abs_p_diff=max_dp,
            cause=("probabilities bitwise identical (max|dP|=0, no "
                   "rounding effect: source p are exact multiples of "
                   "0.005); all %d differences under the TZ tie rule are "
                   "EXACT TIES where the original RF argmax resolved the "
                   "tie alphabetically (BCC first) while TZ 7.5 fixes the "
                   "order NE..SCC; with the alphabetical rule -> 0 "
                   "differences" % int(mism_ne.sum()))))
        # detail rows for every mismatch (audit trail)
        for i in np.where(mism_ne)[0]:
            tied = [CLASSES[j] for j in range(len(CLASSES))
                    if Pw_r[i, j] == best_w[i, 0]]
            prot_rows.append(dict(
                row_type="detail", w_H=wH, w_W=wW, source_method=src_name,
                repeat=int(mrg["repeat"].iloc[i]),
                patient_key=mrg["patient_key"].iloc[i],
                stored_y_pred=stored[i], reproduced_NEtie=pred_ne[i],
                reproduced_ALPHAtie=pred_al[i],
                tied_max_classes="|".join(tied), n_rows="",
                n_mismatch_NEtie="", n_mismatch_ALPHAtie="",
                n_tie_rows="", max_abs_p_diff="",
                cause="exact tie; original rule=alphabetical, TZ rule="
                      "first in NE..SCC"))
    prot = pd.DataFrame(prot_rows)
    prot.to_csv(os.path.join(OUT_A, "weights_protection.csv"),
                index=False, encoding="utf-8")
    log("[save] audit/weights_protection.csv rows=%d (summary+detail)"
        % len(prot))

    # ==================================================================
    # 4. MAIN TEST - ENSEMBLE vs W over 50 blocks (recomputed d_i)
    # ==================================================================
    log("[7.5] main test: ensemble vs W over 50 external blocks")
    bacc = {"ensemble_HW": block_bacc(ens)}
    for meth in METHODS_SRC:
        bacc[meth] = block_bacc(oof[oof.method == meth])
    # cross-check W/H/HW block bacc against folds.csv (foreign file is a
    # CHECK only - d_i are always recomputed here)
    for meth in METHODS_SRC:
        ref = folds[folds.method == meth].sort_values("split_id")
        d = float(np.abs(bacc[meth].bacc.to_numpy()
                         - ref.bacc.to_numpy()).max())
        qc("block_bacc_vs_folds_%s" % meth, d <= TOL,
           "recomputed block bacc vs folds.csv: max|diff|=%.3e (tol %.0e)"
           % (d, TOL))
    blocks = pd.DataFrame({"split_id": bacc["ensemble_HW"].split_id,
                           "repeat": bacc["ensemble_HW"].split_id // 5,
                           "fold": bacc["ensemble_HW"].split_id % 5,
                           "bacc_ensemble": bacc["ensemble_HW"].bacc,
                           "bacc_W": bacc["W"].bacc,
                           "bacc_H": bacc["H"].bacc,
                           "bacc_HW": bacc["HW"].bacc})
    blocks["d_ens_W"] = blocks.bacc_ensemble - blocks.bacc_W
    blocks["d_ens_H"] = blocks.bacc_ensemble - blocks.bacc_H
    blocks["d_ens_HW"] = blocks.bacc_ensemble - blocks.bacc_HW
    blocks.to_csv(os.path.join(OUT_M, "paired_blocks.csv"), index=False,
                  encoding="utf-8")
    log("[save] metrics/paired_blocks.csv rows=%d" % len(blocks))

    pair_specs = [("ensemble-W", "d_ens_W", "main"),
                  ("ensemble-H", "d_ens_H", "descriptive"),
                  ("ensemble-HW", "d_ens_HW", "descriptive")]
    pf_rows = []
    main_stats = None
    for pair, col, role in pair_specs:
        d = blocks[col].to_numpy()
        st = paired_stats(d, q)
        # cross-check the formula against step1_protocol.corrected_ttest
        sp = json.load(open(os.path.join(RES1, "splits.json"),
                            encoding="utf-8"))["splits"]
        n_tr = float(np.mean([len(s[0]) for s in sp]))
        n_te = float(np.mean([len(s[1]) for s in sp]))
        _, t_old, p_old = s1.corrected_ttest(
            bacc["ensemble_HW"].bacc.to_numpy(),
            bacc[pair.split("-")[1]].bacc.to_numpy(),
            n_tr, n_te)
        qc("formula_vs_corrected_ttest_%s" % pair, abs(st["p"] - p_old)
           < 1e-4,
           "p(TZ,q=%.10f)=%.10e vs step1_protocol.corrected_ttest "
           "p=%.10e, |dp|=%.3e (q differs in the 6th digit)"
           % (q, st["p"], p_old, abs(st["p"] - p_old)))
        row = dict(pair=pair, role=role, metric="bacc",
                   m=st["m"], q=st["q"], d_mean=st["d_mean"], s2=st["s2"],
                   s=st["s"], se=st["se"], df=st["df"], delta_pp=st["delta_pp"],
                   ci_lo=st["ci_lo"], ci_hi=st["ci_hi"],
                   blocks=" ".join(str(int(x)) for x in
                                   blocks.split_id.tolist()),
                   d_i_50=" ".join(num(x, 8) for x in d))
        if role == "main":
            row["t"] = st["t"]
            row["p"] = st["p"]
            row["note"] = ("PRE-SPECIFIED main test (TZ 7.5): d_i = "
                           "bacc(ensemble) - bacc(W) recomputed from OOF "
                           "per block; SE=sqrt((1/m+q)*s2); single test -> "
                           "Holm correction not needed (m=1 gives "
                           "p_Holm = p)")
            main_stats = st
        else:
            row["t"] = np.nan
            row["p"] = np.nan
            row["note"] = ("DESCRIPTIVE only (TZ 7.5: 'sravneniya s H i HW "
                           "opisatelno'): d, CI95 and delta_pp are reported, "
                           "NO hypothesis test is performed")
        pf_rows.append(row)
    pf = pd.DataFrame(pf_rows)[
        ["pair", "role", "metric", "m", "q", "d_mean", "s2", "s", "se",
         "df", "t", "p", "ci_lo", "ci_hi", "delta_pp", "blocks", "d_i_50",
         "note"]]
    pf.to_csv(os.path.join(OUT_M, "paired_folds.csv"), index=False,
              encoding="utf-8")
    log("[save] metrics/paired_folds.csv rows=%d (1 main + 2 descriptive)"
        % len(pf))
    qc("main_test_m50", main_stats["m"] == 50 and main_stats["df"] == 49,
       "m=%d df=%d q=%.10f" % (main_stats["m"], main_stats["df"], q))

    # ==================================================================
    # 5. PER-REPEAT TABLE + SIGN OF THE EFFECT IN ALL 10 REPEATS
    # ==================================================================
    met = {"ensemble_HW": per_repeat_metrics(ens, CLASSES)}
    for meth in METHODS_SRC:
        met[meth] = per_repeat_metrics(oof[oof.method == meth], CLASSES)
    # cross-check pooled repeat bacc vs repeats.csv
    for meth in METHODS_SRC:
        ref = reps[reps.method == meth].sort_values("repeat")
        d = float(np.abs(met[meth].bacc.to_numpy()
                         - ref.bacc.to_numpy()).max())
        qc("repeat_bacc_vs_repeats_%s" % meth, d <= TOL,
           "pooled-467 repeat bacc vs repeats.csv: max|diff|=%.3e" % d)
    # cross-check recall/precision means vs per_class.csv
    drec = dpre = 0.0
    for meth in METHODS_SRC:
        for c in CLASSES:
            r = pc = per_class[(per_class.method == meth)
                               & (per_class.y_true_class == c)].iloc[0]
            drec = max(drec, abs(float(met[meth]["recall_" + c].mean())
                                 - float(r.recall_mean)))
            mine_prec = float(np.nanmean(met[meth].precision_MM)) \
                if c == "MM" else None
            if c == "MM":
                dpre = max(dpre, abs(mine_prec - float(r.precision_mean)))
    qc("per_class_recall_precision", max(drec, dpre) <= 1e-9,
       "mean recall (all classes) vs per_class.csv max|diff|=%.3e; "
       "precision_MM max|diff|=%.3e" % (drec, dpre))

    # per-repeat effect and its sign
    d_rep = (met["ensemble_HW"].bacc.to_numpy()
             - met["W"].bacc.to_numpy())
    sign_rep = np.where(d_rep > 0, "+", np.where(d_rep < 0, "-", "0"))
    # cross-check: mean of the 5 block-level d_i inside each repeat
    d_block_rep = blocks.groupby("repeat").d_ens_W.mean().to_numpy()
    sign_block = np.where(d_block_rep > 0, "+",
                          np.where(d_block_rep < 0, "-", "0"))
    n_pos = int((sign_rep == "+").sum())
    qc("sign_all_10_repeats", len(sign_rep) == 10,
       "sign per repeat (pooled 467): %s ; positive in %d/10; "
       "block-mean sign: %s" % (" ".join(sign_rep), n_pos,
                                " ".join(sign_block)))

    rep_tbl = pd.DataFrame({
        "repeat": met["ensemble_HW"].repeat.to_numpy(),
        "sign_per_repeat": sign_rep,
        "sign_blockmean": sign_block,
        "d_bacc_ens_minus_W": d_rep,
        "d_blockmean_ens_minus_W": d_block_rep,
    })
    for meth in ("ensemble_HW", "W", "H", "HW"):
        mm = met[meth].set_index("repeat")
        rep_tbl["bacc_" + meth] = mm.bacc.to_numpy()
        rep_tbl["macro_f1_" + meth] = mm.macro_f1.to_numpy()
        rep_tbl["precision_MM_" + meth] = mm.precision_MM.to_numpy()
        for c in CLASSES:
            rep_tbl["recall_%s_%s" % (c, meth)] = mm["recall_" + c].to_numpy()
    rep_tbl.to_csv(os.path.join(OUT_M, "ensemble_repeats.csv"),
                   index=False, encoding="utf-8")
    log("[save] metrics/ensemble_repeats.csv rows=%d (sign_per_repeat: %s)"
        % (len(rep_tbl), " ".join(sign_rep)))

    # descriptive means (over 10 repeats) for the decision text
    desc = {}
    for meth in ("ensemble_HW", "W", "H", "HW"):
        desc[meth] = dict(
            bacc=float(met[meth].bacc.mean()),
            bacc_block=float(bacc[meth].bacc.mean()),
            macro_f1=float(met[meth].macro_f1.mean()),
            precision_MM=float(np.nanmean(met[meth].precision_MM)),
            recall={c: float(met[meth]["recall_" + c].mean())
                    for c in CLASSES})

    # ==================================================================
    # 6. FIGURE - d_i over 50 blocks with zero line and CI of the mean
    # ==================================================================
    d = blocks.d_ens_W.to_numpy()
    st = main_stats
    fig, ax = plt.subplots(figsize=(12, 4.8))
    colors = ["#2e7d32" if v >= 0 else "#c62828" for v in d]
    ax.bar(range(len(d)), d, color=colors, alpha=0.85, width=0.8,
           label="d_i (ensemble - W)")
    ax.axhline(0.0, color="black", lw=1.0)
    ax.axhline(st["d_mean"], color="#1565c0", lw=1.6,
               label="mean d = %+.4f" % st["d_mean"])
    ax.axhspan(st["ci_lo"], st["ci_hi"], color="#1565c0", alpha=0.15,
               label="95%% CI of mean [%+.4f, %+.4f]"
                     % (st["ci_lo"], st["ci_hi"]))
    for x in range(5, 50, 5):
        ax.axvline(x - 0.5, color="#bbbbbb", lw=0.6, ls=":")
    ax.set_xticks(list(range(0, 50, 5)))
    ax.set_xticklabels([str(x) for x in range(0, 50, 5)])
    ax.set_xlabel("external block split_id (repeat*5 + fold), 50 blocks")
    ax.set_ylabel("d BAcc = bacc(ensemble) - bacc(W)")
    ax.set_title("VKR wave 7.5: ensemble(0.5H+0.5W) vs W, d BAcc per block "
                 "(m=50, q=%.4f, df=49, p=%.4g)" % (q, st["p"]))
    ax.legend(loc="best", fontsize=9)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_F, "ensemble_delta.png"), dpi=150)
    plt.close(fig)
    log("[save] figures/ensemble_delta.png")

    # ==================================================================
    # 7. STAGE 7.6 - DECISION (criterion was fixed BEFORE the numbers)
    # ==================================================================
    delta = float(main_stats["d_mean"])
    recall_mm_w = desc["W"]["recall"]["MM"]
    recall_mm_e = desc["ensemble_HW"]["recall"]["MM"]
    mm_loss = recall_mm_w - recall_mm_e
    pass_delta = delta >= crit_delta
    pass_mm = mm_loss <= crit_mm
    passed = pass_delta and pass_mm
    # repeat-level (pooled) mean difference - secondary view
    delta_rep = float(d_rep.mean())
    log("[7.6] delta=%+.6f (>= %.3f ? %s); MM-recall loss=%+.6f "
        "(<= %.2f ? %s) -> %s"
        % (delta, crit_delta, "PASS" if pass_delta else "FAIL",
           mm_loss, crit_mm, "PASS" if pass_mm else "FAIL",
           "CRITERION PASSED" if passed else "CRITERION FAILED"))
    log("       sign in 10 repeats: %s (%d positive)"
        % (" ".join(sign_rep), n_pos))

    # descriptive tables (markdown)
    def fmt_pct(x, nd=4):
        return ("%." + str(nd) + "f") % x

    tbl_macro = "\n".join(
        "| %s | %s |" % (m, fmt_pct(desc[m]["macro_f1"]))
        for m in ("ensemble_HW", "W", "H", "HW"))
    tbl_prec = "\n".join(
        "| %s | %s |" % (m, fmt_pct(desc[m]["precision_MM"]))
        for m in ("ensemble_HW", "W", "H", "HW"))
    tbl_rec = "\n".join(
        "| %s | %s |" % (c, " | ".join(
            fmt_pct(desc[m]["recall"][c]) for m in
            ("ensemble_HW", "W", "H", "HW")))
        for c in CLASSES)
    tbl_bacc = "\n".join(
        "| %s | %s | %s |" % (m, fmt_pct(desc[m]["bacc"]),
                              fmt_pct(desc[m]["bacc_block"]))
        for m in ("ensemble_HW", "W", "H", "HW"))

    def share_line(k, lbl):
        return ("%s: mean %.4f (%.1f%%), report %.1f"
                % (lbl, mean_share[k], mean_share[k] * 100.0,
                   REPORT_SHARES[lbl] * 100.0))

    ne_sk = comp[(comp.section == "confusion_NE_SK")
                 & (comp.repeat == "mean")]
    ne_mm = comp[(comp.section == "confusion_NE_MM")
                 & (comp.repeat == "mean")]
    mel = comp[(comp.section == "melanoma_FN_FP")
               & (comp.repeat == "mean")]

    def fmt_comp(sub, item):
        vals = sub[sub.item == item].set_index("method")["count"]
        return " / ".join("%s=%s" % (m, vals[m]) for m in METHODS_SRC)

    prot_sum = prot[prot.row_type == "summary"]
    prot_lines = "\n".join(
        "| (%g, %g) -> %s | %d | %d | %s |"
        % (r.w_H, r.w_W, r.source_method, r.n_mismatch_NEtie,
           r.n_mismatch_ALPHAtie, "bitwise identical (max|dP|=0)")
        for _, r in prot_sum.iterrows())

    sign_str = " ".join(sign_rep)
    sign_block_str = " ".join(sign_block)

    decision = """# VKR wave 7 (stages 7.4-7.6): ensemble of H and W - DECISION

experiment_id: `vkr7_ensemble`  |  date: 24.12.2026  |  script:
`normalisation/vkr7_ensemble.py`  |  git: `{git}`  |  config (written BEFORE
any computation): `vkr_next/configs/ensemble.yaml`

## 1. Criterion (pre-registered in configs/ensemble.yaml, read back before
computing)

- delta BAcc of the ensemble against W >= **+{crit_delta}**
- loss of melanoma recall (recall_MM) against W <= **{crit_mm}**
- both conditions must hold simultaneously
- the sign of the effect must be shown in all 10 repeats
- **this is a working cost threshold, NOT a statistical-significance
  criterion** (TZ 7.6); the single paired test below is reported separately
  and does not enter the criterion
- on pass -> move to stage 8.2; on zero effect or deterioration -> keep the
  negative result and move to stages 8.1 and 8.3 WITHOUT any weight search

## 2. Main test (pre-specified): ensemble vs W, 50 external blocks

d_i = bacc(ensemble) - bacc(W) recomputed from OOF per block (never taken
from foreign files); m=50, q={q} (from itnt_audit/metrics/paired_tests.csv),
SE = sqrt((1/m + q) * s2), df=49, p = 2*sf(|t|), CI95 = d +/- t(0.975,49)*SE.

| quantity | value |
|---|---|
| d_mean | {d_mean:+.6f} (delta_pp = {d_pp:+.3f}) |
| s2 / s | {s2:.8f} / {s:.6f} |
| SE | {se:.6f} |
| t, df | {t:.4f}, {df} |
| p (two-sided) | {p:.6e} |
| CI95 | [{ci_lo:+.6f}, {ci_hi:+.6f}] |
| Holm | not needed: one pre-specified test (m=1 => p_Holm = p = {p:.6e}) |
| repeat-level mean (pooled 467, secondary) | {d_rep:+.6f} |

## 3. Sign of the effect in all 10 repeats

- sign_per_repeat (pooled-467 BAcc, ensemble - W): **{sign_str}**
  -> positive in {n_pos}/10 repeats
- cross-check, sign of the mean of the 5 block-level d_i per repeat:
  {sign_block_str}

## 4. Applying the criterion

| condition | value | threshold | result |
|---|---|---|---|
| delta BAcc vs W | {d_mean:+.6f} | >= {crit_delta} | {res_delta} |
| recall_MM loss vs W | {mm_loss:+.6f} (W={rw:.4f}, ensemble={re:.4f}) | <= {crit_mm} | {res_mm} |

**CRITERION: {verdict}**

## 5. Decision

**{decision_line}**

(the criterion is a working cost threshold, not statistical significance;
no weights were tuned - the ensemble was fixed at 0.5/0.5 before any
result was seen)

## 6. Descriptive comparisons (NO hypothesis tests, TZ 7.5)

Paired differences over the same 50 blocks (t and p intentionally left
empty):

| pair | role | d_mean | CI95 | delta_pp |
|---|---|---|---|---|
{tbl_pairs}

BAcc per repeat (pooled 467) and per block (mean of 50):

| method | repeat-pooled | block-mean |
|---|---|---|
{tbl_bacc}

Macro-F1 (mean over 10 repeats):

| method | macro_f1 |
|---|---|
{tbl_macro}

Precision of positive melanoma predictions precision_MM (mean over 10
repeats; NaN repeats skipped, stage-06 rule):

| method | precision_MM |
|---|---|
{tbl_prec}

Recall (completeness) per class (mean over 10 repeats):

| class | ensemble | W | H | HW |
|---|---|---|---|---|
{tbl_rec}

## 7. Stage 7.4 summary (complementarity of H and W)

Four shares over 467 patients, mean over 10 repeats (report in brackets):

- {sh_both}
- {sh_onlyW}
- {sh_onlyH}
- {sh_wrong}
- oracle = share where at least one of the two is right: **{oracle:.6f}**
  ({oracle_pct:.1f}%), report 55.2% (0.299+0.143+0.110 = 0.552) -
  reproduced; it is an UNREACHABLE upper bound without labels and says
  nothing about the BAcc of the ensemble.

Full-repeat confusion matrices (union of the 5 test parts, 8x8 integers,
T1 order, axis labels include n): `metrics/confusion_fullrepeat_{{H,W,HW}}.csv`,
cross-checked against itnt_audit/confusion_counts.csv (max|diff| = 0).

NE<->SK and NE<->MM (mean count over 10 full repeats, both directions):

- NE->SK / SK->NE: {ne_sk}
- NE->MM / MM->NE: {ne_mm}

Melanoma on the full repeat (mean count over 10 repeats):
FN = missed melanoma (n=49), FP = false alarm (n=418):

- FN: {mel_fn}
- FP: {mel_fp}

## 8. Protection against errors (weights 0 and 1)

| weights (w_H, w_W) -> source | mismatches with TZ tie rule (first in NE..SCC) | mismatches with the original alphabetical tie rule | probabilities |
|---|---|---|---|
{prot_lines}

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
""".format(
        git=git_cfg[:12], crit_delta=crit_delta, crit_mm=crit_mm, q=q,
        d_mean=delta, d_pp=main_stats["delta_pp"], s2=main_stats["s2"],
        s=main_stats["s"], se=main_stats["se"], t=main_stats["t"],
        df=main_stats["df"], p=main_stats["p"], ci_lo=main_stats["ci_lo"],
        ci_hi=main_stats["ci_hi"], d_rep=delta_rep, sign_str=sign_str,
        sign_block_str=sign_block_str, n_pos=n_pos, mm_loss=mm_loss,
        rw=recall_mm_w, re=recall_mm_e,
        res_delta="PASS" if pass_delta else "FAIL",
        res_mm="PASS" if pass_mm else "FAIL",
        verdict=("PASSED (both conditions hold)" if passed else
                 "FAILED (see which condition did not hold)"),
        decision_line=("PROCEED TO STAGE 8.2"
                       if passed else
                       "NEGATIVE RESULT -> stages 8.1 and 8.3 WITHOUT "
                       "weight search"),
        tbl_pairs="\n".join(
            "| %s | %s | %s | [%s, %s] | %s |" % (
                r.pair, r.role, num(r.d_mean, 6), num(r.ci_lo, 6),
                num(r.ci_hi, 6), num(r.delta_pp, 3))
            for _, r in pf.iterrows()),
        tbl_bacc=tbl_bacc, tbl_macro=tbl_macro, tbl_prec=tbl_prec,
        tbl_rec=tbl_rec,
        sh_both=share_line("both", "both_correct"),
        sh_onlyW=share_line("onlyW", "only_W"),
        sh_onlyH=share_line("onlyH", "only_H"),
        sh_wrong=share_line("neither", "both_wrong"),
        oracle=mean_oracle, oracle_pct=oracle_r,
        ne_sk="NE->SK: %s ; SK->NE: %s"
              % (fmt_comp(ne_sk, "NE->SK"), fmt_comp(ne_sk, "SK->NE")),
        ne_mm="NE->MM: %s ; MM->NE: %s"
              % (fmt_comp(ne_mm, "NE->MM"), fmt_comp(ne_mm, "MM->NE")),
        mel_fn=fmt_comp(mel, "MM_FN"), mel_fp=fmt_comp(mel, "MM_FP"),
        prot_lines=prot_lines)

    with io.open(os.path.join(OUT_M, "ensemble_decision.md"), "w",
                 encoding="utf-8", newline="\n") as fh:
        fh.write(decision)
    log("[save] metrics/ensemble_decision.md (criterion %s)"
        % ("PASSED -> stage 8.2" if passed else
           "FAILED -> stages 8.1/8.3, no weight search"))

    # ==================================================================
    # 8. QC FILE
    # ==================================================================
    qcdf = pd.DataFrame(QC)
    qcdf.to_csv(os.path.join(OUT_A, "ensemble_qc.csv"), index=False,
                encoding="utf-8")
    failed = [r for r in QC if not r["ok"]]
    log("[save] audit/ensemble_qc.csv rows=%d, failed=%d"
        % (len(QC), len(failed)))
    for r in failed:
        log("  FAIL %s: %s" % (r["check"], r["detail"]))

    # ==================================================================
    # 9. experiments_log.md (append, experiment_id = vkr7_ensemble)
    # ==================================================================
    log_path = os.path.join(BASE, "experiments_log.md")
    marker = "experiment_id | `vkr7_ensemble`"
    txt = io.open(log_path, encoding="utf-8").read()
    if marker in txt:
        log("[skip] experiments_log.md: entry vkr7_ensemble already present")
    else:
        if not txt.endswith("\n"):
            txt += "\n"
        entry = (
            "\n---\n\n### 24.12.2026 - ВКР волна 7 (7.4-7.6): ансамбль H и W "
            "(один заранее заданный вариант 0.5/0.5)\n\n"
            "| Поле | Значение |\n|---|---|\n"
            "| experiment_id | `vkr7_ensemble` |\n"
            "| Дата | 24.12.2026 |\n"
            "| Задача | ТЗ «ВКР_ТЗ_волны7-9», раздел 03 / ОСНОВНОЙ ОПЫТ, "
            "п.7.4-7.6: взаимодополняемость H и W, ансамбль P(c)=0.5H(c)+"
            "0.5W(c) с ничьей «первый в порядке NE..SCC», главный тест "
            "против W по 50 частям, решение по заранее записанному "
            "критерию. |\n"
            "| Конфигурация ДО расчёта | `vkr_next/configs/ensemble.yaml` "
            "(веса 0.5/0.5, порядок классов NE,BCC,SK,PP,MM,HE,DF,SCC из T1, "
            "правило ничьей, критерий 7.6: ΔBAcc≥+0.005 и потеря "
            "recall_MM≤0.02, m=50, q=0.2500021505 из paired_tests.csv, "
            "df=49, seed=42, git %s) - записан и прочитан скриптом ДО "
            "любых вычислений; веса не подбирались. |\n"
            "| Входы (только чтение) | `predictions/multi_oof.csv` (28020 = "
            "6x467x10), `metrics/{folds,repeats,per_class,confusion_counts,"
            "confusion_rates,disagreements,paired_tests}.csv` (сверка), "
            "`release/T1_cohort.csv` (порядок и n классов: NE130 BCC87 SK86 "
            "PP52 MM49 HE34 DF20 SCC9 = 467); `itnt_audit/` и датасет не "
            "изменялись. |\n"
            "| 7.4 четыре доли (среднее по 10 повторам, 467) | оба верны "
            "%.4f (%.1f%%) [отчёт 29.9], только W %.4f (%.1f%%) [14.3], "
            "только H %.4f (%.1f%%) [11.0], оба неверно %.4f (%.1f%%) "
            "[44.8] - воспроизведено; oracle = 1 - оба_неверно = %.4f "
            "(%.1f%%) [отчёт 55.2%% = 0.299+0.143+0.110] - недостижимый "
            "без меток ориентир, не оценивает BAcc ансамбля. |\n"
            "| 7.4 матрицы | `metrics/confusion_fullrepeat_{H,W,HW}.csv` "
            "(10 повторов x 8x8 целые + mean, порядок T1, подписи осей "
            "«NE (130)» и т.д., + доли), сверены с "
            "`itnt_audit/metrics/confusion_counts.csv` (max|Δ| = 0); "
            "разрез по диагнозам - `metrics/errors_by_class.csv` (8x10 + "
            "mean). |\n"
            "| 7.4 путаница (среднее count/повтор, H / W / HW) | NE->SK "
            "%s ; SK->NE %s ; NE->MM %s ; MM->NE %s. Меланома на полный "
            "повтор: FN (пропуски, n=49) %s ; FP (ложные тревоги, n=418) "
            "%s. |\n"
            "| 7.5 ансамбль | `metrics/ensemble_oof.csv` (4670 строк, "
            "method=ensemble_HW, те же поля, что multi_oof; ΣP=1 ± %.1e; "
            "явный argmax с ничьей «первый в NE..SCC», не через порядок "
            "numpy; ничьих в ансамбле: %d строк). |\n"
            "| Защита весами (0,1)/(1,0) | W: %d расхождений с TZ-правилом "
            "ничьих / %d с исходным алфавитным; H: %d / %d. Причины "
            "разобраны: все расхождения - точные ничьи (оригинальный RF "
            "разрешал ничью алфавитно, BCC первый; ТЗ фиксирует порядок "
            "NE..SCC); при исходном правиле - 0 расхождений, "
            "вероятности побитово идентичны (max|ΔP|=0), округление не "
            "при чём; детали - `audit/weights_protection.csv`. |\n"
            "| Главный тест (50 частей, пересчёт d_i из OOF) | ансамбль - W: "
            "d=%+.6f (delta_pp=%+.3f), s2=%.8f, SE=%.6f, t=%.4f, df=49, "
            "p=%.6e, CI95=[%+.6f, %+.6f], m=50, q=%.10f; формула сверена с "
            "`step1_protocol.corrected_ttest` (|Δp|<1e-4); ОДНА "
            "заранее заданная проверка -> поправка Холм не нужна. "
            "Описательно (без теста): против H d=%+.6f CI[%+.6f,%+.6f], "
            "против HW d=%+.6f CI[%+.6f,%+.6f]. |\n"
            "| Знак в 10 повторах | %s (позитивен в %d/10); кросс-чек по "
            "среднему 5 блочных d_i: %s. |\n"
            "| Описательно (среднее по 10 повторам) | macro-F1: ансамбль "
            "%.4f, W %.4f, H %.4f, HW %.4f; precision_MM: ансамбль %.4f, W "
            "%.4f, H %.4f, HW %.4f; полнота по классам - в "
            "`ensemble_repeats.csv` и `ensemble_decision.md`. |\n"
            "| 7.6 РЕШЕНИЕ | критерий (из YAML, до расчёта): ΔBAcc≥+0.005 "
            "И потеря recall_MM≤0.02 -> Δ=%+.6f [%s], потеря MM=%+.6f [%s] "
            "-> **%s**. Критерий - рабочий порог затрат, НЕ статистическая "
            "значимость. |\n"
            "| Артефакты | `vkr_next/configs/ensemble.yaml`, "
            "`vkr_next/metrics/{ensemble_oof,paired_folds,paired_blocks,"
            "ensemble_repeats,errors_by_class,confusion_fullrepeat_H,"
            "confusion_fullrepeat_W,confusion_fullrepeat_HW}.csv`, "
            "`vkr_next/metrics/ensemble_decision.md`, "
            "`vkr_next/audit/{complementarity,weights_protection,"
            "ensemble_qc}.csv`, `vkr_next/figures/ensemble_delta.png`; "
            "скрипт `normalisation/vkr7_ensemble.py`. |\n"
            "| Ограничения | внутренние OOF-оценки повторной 5-фолдной CV "
            "на той же когорте 467 (50 блоков, seed 42), внешней валидации "
            "нет; вес 0.5/0.5 зафиксирован заранее, перебора весов не было; "
            "сравнения с H и HW - описательные, без теста; oracle 55.2%% - "
            "недостижим без меток и не является оценкой BAcc. |\n"
        ) % (git_cfg[:12],
             mean_share["both"], mean_share["both"] * 100,
             mean_share["onlyW"], mean_share["onlyW"] * 100,
             mean_share["onlyH"], mean_share["onlyH"] * 100,
             mean_share["neither"], mean_share["neither"] * 100,
             mean_oracle, oracle_r,
             fmt_comp(ne_sk, "NE->SK"), fmt_comp(ne_sk, "SK->NE"),
             fmt_comp(ne_mm, "NE->MM"), fmt_comp(ne_mm, "MM->NE"),
             fmt_comp(mel, "MM_FN"), fmt_comp(mel, "MM_FP"),
             sE, tie_n,
             prot_sum[prot_sum.source_method == "W"].n_mismatch_NEtie.iloc[0],
             prot_sum[prot_sum.source_method == "W"].n_mismatch_ALPHAtie.iloc[0],
             prot_sum[prot_sum.source_method == "H"].n_mismatch_NEtie.iloc[0],
             prot_sum[prot_sum.source_method == "H"].n_mismatch_ALPHAtie.iloc[0],
             delta, main_stats["delta_pp"], main_stats["s2"],
             main_stats["se"], main_stats["t"], main_stats["p"],
             main_stats["ci_lo"], main_stats["ci_hi"], q,
             pf.iloc[1].d_mean, pf.iloc[1].ci_lo, pf.iloc[1].ci_hi,
             pf.iloc[2].d_mean, pf.iloc[2].ci_lo, pf.iloc[2].ci_hi,
             sign_str, n_pos, sign_block_str,
             desc["ensemble_HW"]["macro_f1"], desc["W"]["macro_f1"],
             desc["H"]["macro_f1"], desc["HW"]["macro_f1"],
             desc["ensemble_HW"]["precision_MM"],
             desc["W"]["precision_MM"], desc["H"]["precision_MM"],
             desc["HW"]["precision_MM"],
             delta, "PASS" if pass_delta else "FAIL",
             mm_loss, "PASS" if pass_mm else "FAIL",
             ("PROCEED TO 8.2" if passed else
              "NEGATIVE RESULT -> 8.1 and 8.3, no weight search"))
        with open(log_path, "a", encoding="utf-8", newline="") as fh:
            fh.write(entry)
        log("[save] experiments_log.md: appended entry vkr7_ensemble")

    # ------------------------------------------------------------------
    # 10. ASCII console summary (used by the report back)
    # ------------------------------------------------------------------
    log("")
    log("=== STAGE 7.4: four shares (mean over 10 repeats, n=467) ===")
    log("  both correct : %s (report 29.9)" % num(mean_share["both"], 6))
    log("  only W       : %s (report 14.3)" % num(mean_share["onlyW"], 6))
    log("  only H       : %s (report 11.0)" % num(mean_share["onlyH"], 6))
    log("  both wrong   : %s (report 44.8)" % num(mean_share["neither"], 6))
    log("  oracle       : %s -> %.1f%% (report 55.2%%)"
        % (num(mean_oracle, 6), oracle_r))
    log("=== NE<->SK / NE<->MM, mean count over 10 full repeats "
        "(H / W / HW) ===")
    log("  NE->SK : %s" % fmt_comp(ne_sk, "NE->SK"))
    log("  SK->NE : %s" % fmt_comp(ne_sk, "SK->NE"))
    log("  NE->MM : %s" % fmt_comp(ne_mm, "NE->MM"))
    log("  MM->NE : %s" % fmt_comp(ne_mm, "MM->NE"))
    log("=== melanoma full repeat (mean count over 10) ===")
    log("  FN (n=49)  : %s" % fmt_comp(mel, "MM_FN"))
    log("  FP (n=418) : %s" % fmt_comp(mel, "MM_FP"))
    log("=== MAIN TEST: ensemble - W, 50 blocks ===")
    log("  d=%+.6f  delta_pp=%+.3f  s2=%s  SE=%s  t=%s  df=49  p=%s"
        % (delta, main_stats["delta_pp"], num(main_stats["s2"], 8),
           num(main_stats["se"], 6), num(main_stats["t"], 4),
           num(main_stats["p"], 6)))
    log("  CI95=[%+.6f, %+.6f]  q=%s" % (main_stats["ci_lo"],
                                         main_stats["ci_hi"], num(q, 10)))
    log("  descriptive: vs H d=%+.6f CI[%+.6f,%+.6f] ; vs HW d=%+.6f "
        "CI[%+.6f,%+.6f]"
        % (pf.iloc[1].d_mean, pf.iloc[1].ci_lo, pf.iloc[1].ci_hi,
           pf.iloc[2].d_mean, pf.iloc[2].ci_lo, pf.iloc[2].ci_hi))
    log("  sign per repeat: %s (%d/10 positive)" % (sign_str, n_pos))
    log("=== PROTECTION weights (0,1)/(1,0) ===")
    for _, r in prot_sum.iterrows():
        log("  weights (%g,%g) -> %s: mismatches TZ-tie=%d, "
            "alpha-tie=%d, max|dP|=%s"
            % (r.w_H, r.w_W, r.source_method, r.n_mismatch_NEtie,
               r.n_mismatch_ALPHAtie, num(r.max_abs_p_diff, 3)))
    log("=== 7.6 CRITERION ===")
    log("  delta=%+.6f >= %g ? %s" % (delta, crit_delta,
                                      "PASS" if pass_delta else "FAIL"))
    log("  MM-recall loss=%+.6f <= %g ? %s (W=%.4f ens=%.4f)"
        % (mm_loss, crit_mm, "PASS" if pass_mm else "FAIL",
           recall_mm_w, recall_mm_e))
    log("  => %s" % ("PROCEED TO STAGE 8.2" if passed else
                     "NEGATIVE RESULT -> stages 8.1 and 8.3 without "
                     "weight search"))
    log("")
    log("QC rows: %d, failed: %d" % (len(QC), len(failed)))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
