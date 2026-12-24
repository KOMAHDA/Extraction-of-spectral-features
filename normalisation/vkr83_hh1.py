# -*- coding: utf-8 -*-
r"""VKR stage 8.3 (FIRST HALF): H vs H1 from the existing OOF (plan wave 8, 8.3).

TZ text (VKR_TZ_volny7-9_24-12-2026.txt, section 8.3, lines 139-148, the H/H1
part only -- lines 140-142; the "Dlya W..." part belongs to another agent):
  "H otlichaetsya odnovremenno filtratsiey i 93 priznakami. Iz sushchestvuyushchikh
   OOF sravnit' H s H1 na odnikh i tekh zhe patsiyentakh. Po T2 nablyudaemaya
   raznitsa okolo +0,03493. V pyati testakh etoy pary net. Vydelit' yeye kak
   dopolnitel'niy poiskovyy analiz."

This script does ONLY the H/H1 comparison:
  * per part (split_id = repeat*5+fold) bacc for H and H1 on the SAME patients,
    d_i = bacc_H - bacc_H1 (m = 50, df = 49, q from paired_tests.csv);
  * robustness scheme: merge the 5 parts of a repeat -> all 467 patients ->
    bacc -> 10 values (m = 10, df = 9, same q);
  * descriptive accuracy / macro-F1 and per-class recall for H and H1;
  * class contributions (recall_H - recall_H1)/8 under BOTH schemes with the
    identity check sum(8 contributions) = delta BAcc +/- 1e-9;
  * cross-checks against the read-only itnt_audit metrics.

STATISTICS (pre-registered in vkr_next/configs/h_vs_h1.yaml, written BEFORE
any computation):
  s2    = sample variance of d_i (ddof = 1)
  SE    = sqrt((1/m + q) * s2),  q = 0.25000215050680274 (paired_tests.csv)
  t     = d_mean / SE,  df = m - 1
  p     = 2 * stats.t.sf(|t|, df)
  CI95  = d_mean +/- t(0.975, df) * SE
  delta_pp = d_mean * 100
The pair is EXPLORATORY (a single pre-specified pair): NO Holm correction and
it must NEVER be added to the five-test Holm family post hoc.

RULES: itnt_audit/, normalisation/results_step1/ and the dataset are READ-ONLY.
Everything new goes to
  vkr_next/metrics/h_vs_h1_paired.csv        2 rows (part, repeat)
  vkr_next/metrics/h_vs_h1_folds.csv         50 parts
  vkr_next/metrics/h_vs_h1_contributions.csv 8 classes x 2 schemes
  vkr_next/metrics/h_vs_h1_repeats.csv       10 repeats
  vkr_next/configs/h_vs_h1.yaml              written BEFORE the run (not touched here)
  experiments_log.md                         ONE entry, experiment_id=vkr83_hh1

Predictions: metrics use the released y_pred; the recomputed
argmax(p_NE..p_SCC) with tie -> FIRST class must match y_pred up to exact
ties caused by the 3-decimal rounding of the stored probabilities.

No RNG anywhere. Pure pandas/numpy/scipy, no n_jobs. ASCII-only prints.

Run from normalisation/:
  ..\venv\Scripts\python.exe -u vkr83_hh1.py
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OOF_PATH = os.path.join(ROOT, "itnt_audit", "predictions", "multi_oof.csv")
FOLDS_PATH = os.path.join(ROOT, "itnt_audit", "metrics", "folds.csv")
REPEATS_PATH = os.path.join(ROOT, "itnt_audit", "metrics", "repeats.csv")
PER_CLASS_PATH = os.path.join(ROOT, "itnt_audit", "metrics", "per_class.csv")
PAIRED_PATH = os.path.join(ROOT, "itnt_audit", "metrics", "paired_tests.csv")
T1_PATH = os.path.join(ROOT, "itnt_audit", "release", "T1_cohort.csv")
SPLITS_PATH = os.path.join(ROOT, "normalisation", "results_step1", "splits.json")
OUT_MET = os.path.join(ROOT, "vkr_next", "metrics")

CLASSES = ["NE", "BCC", "SK", "PP", "MM", "HE", "DF", "SCC"]
P_COLS = ["p_" + c for c in CLASSES]
METHODS = ["H", "H1"]
N_CLASSES = 8
N_REPEATS = 10
FOLDS_PER_REPEAT = 5
N_PARTS = 50
SEED = 42

# control numbers (TZ 8.3 / task statement)
CTRL_BACC_H = 0.3343
CTRL_BACC_H1 = 0.2993
CTRL_DELTA = 0.03493
TOL_FOLDS = 1e-12      # expected max|delta| vs folds.csv ~ 1e-16
TOL_IDENTITY = 1e-9    # sum of 8 contributions = delta BAcc

VER = []


def ver(check, expected, observed, status):
    VER.append({"check": check, "expected": expected,
                "observed": observed, "status": status})
    print("[{}] {}".format(status, check))
    print("        expected: {}".format(expected))
    print("        observed: {}".format(observed))


def sign_str(x):
    if x > 0:
        return "+"
    if x < 0:
        return "-"
    return "0"


def recalls(frame, true_col, pred_col):
    """Recall of each fixed class (NaN-free: every class must be present)."""
    out = {}
    for c in CLASSES:
        sub = frame[frame[true_col] == c]
        if len(sub) == 0:
            out[c] = np.nan
        else:
            out[c] = float((sub[pred_col] == c).sum()) / len(sub)
    return out


def acc_f1(frame, true_col, pred_col):
    acc = float((frame[true_col] == frame[pred_col]).mean())
    f1s = []
    for c in CLASSES:
        sub_t = frame[true_col] == c
        sub_p = frame[pred_col] == c
        tp = float((sub_t & sub_p).sum())
        fp = float((~sub_t & sub_p).sum())
        fn = float((sub_t & ~sub_p).sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1s.append(2.0 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0)
    return acc, float(np.mean(f1s))


def paired_test(d_mean, s2, m, q, df):
    se = np.sqrt((1.0 / m + q) * s2)
    t = d_mean / se
    p = 2.0 * stats.t.sf(abs(t), df)
    tcrit = stats.t.ppf(0.975, df)
    return {"m": m, "s2": s2, "se": se, "t": t, "df": df, "p": p,
            "ci_low": d_mean - tcrit * se, "ci_high": d_mean + tcrit * se,
            "delta": d_mean, "delta_pp": d_mean * 100.0}


def main():
    # ---------------------------------------------------------------- 0. inputs
    print("== 8.3 H vs H1 (first half) ==")
    cfg = os.path.join(ROOT, "vkr_next", "configs", "h_vs_h1.yaml")
    ver("config written before the run",
        "vkr_next/configs/h_vs_h1.yaml exists",
        "exists = {}".format(os.path.isfile(cfg)),
        "OK" if os.path.isfile(cfg) else "STOP")

    t1 = pd.read_csv(T1_PATH)
    diag = t1[t1["section"] == "diagnosis"]
    t1_classes = [c for c in diag["item"].tolist() if c in CLASSES]
    ver("class order from T1_cohort.csv section=diagnosis",
        ",".join(CLASSES),
        ",".join(t1_classes),
        "OK" if t1_classes == CLASSES else "STOP")

    paired_ref = pd.read_csv(PAIRED_PATH, float_precision="round_trip")
    q = float(paired_ref["q"].iloc[0])
    ver("q from itnt_audit/metrics/paired_tests.csv",
        "single fixed value 0.25000215050680274",
        "q = {!r}".format(q),
        "OK" if q == 0.25000215050680274 else "DIFF")

    multi = pd.read_csv(OOF_PATH)
    ver("multi_oof rows", "28020 = 6 methods x 467 patients x 10 repeats",
        "rows = {}".format(len(multi)),
        "OK" if len(multi) == 28020 else "STOP")
    ver("multi_oof task", "multiclass only",
        "tasks = {}".format(sorted(multi["task"].unique())),
        "OK" if list(multi["task"].unique()) == ["multiclass"] else "STOP")

    hh = multi[multi["method"].isin(METHODS)].copy()
    ver("H and H1 rows", "4670 each",
        "; ".join("{}={}".format(k, v) for k, v in
                  hh.groupby("method").size().items()),
        "OK" if sorted(hh.groupby("method").size().tolist()) == [4670, 4670]
        else "STOP")

    key = ["task", "repeat", "fold", "patient_key"]
    n_dup = int(hh.duplicated(["method"] + key).sum())
    ver("key (task,method,repeat,fold,patient_key) unique",
        "0 duplicates", "duplicates = {}".format(n_dup),
        "OK" if n_dup == 0 else "STOP")

    # ------------------------------------------------1. identical patients H vs H1
    ha = hh[hh["method"] == "H"][key + ["y_true"]].sort_values(
        ["repeat", "fold", "patient_key"]).reset_index(drop=True)
    hb = hh[hh["method"] == "H1"][key + ["y_true"]].sort_values(
        ["repeat", "fold", "patient_key"]).reset_index(drop=True)
    same = ha.equals(hb)
    ver("H and H1 cover the SAME patients in each part",
        "identical key sets and y_true (9340 rows)",
        "identical = {}".format(same),
        "OK" if same else "STOP")

    # ------------------------------------------------------ 2. argmax / ties check
    pv = hh[P_COLS].to_numpy(dtype=float)
    arg = np.argmax(pv, axis=1)
    pred_arg = np.array(CLASSES, dtype=object)[arg]
    y_pred = hh["y_pred"].to_numpy()
    sel = pred_arg != y_pred
    ycol = np.array([CLASSES.index(v) for v in y_pred])
    p_at_pred = pv[sel][np.arange(int(sel.sum())), ycol[sel]]
    p_at_max = pv[sel].max(axis=1)
    n_tie = int((p_at_pred == p_at_max).sum())
    n_strict = int((p_at_pred < p_at_max).sum())
    ver("y_pred = argmax(p_NE..p_SCC), tie -> first class",
        "no row where y_pred is strictly below the stored maximum "
        "(3-dp ties are resolved on full-precision scores)",
        "argmax != y_pred = {}/{} of which ties = {}, strictly worse = {}".format(
            int(sel.sum()), len(hh), n_tie, n_strict),
        "OK" if n_strict == 0 else "STOP")

    # ------------------------------------------- 3. splits.json structure (read-only)
    import json
    with open(SPLITS_PATH, "r", encoding="utf-8") as fh:
        splits_doc = json.load(fh)
    splits = splits_doc["splits"]
    bad_split = 0
    part_sizes = (hh[hh["method"] == "H"].groupby(["repeat", "fold"])
                  .size().to_dict())
    for bid, (tr, te) in enumerate(splits):
        r, f = divmod(bid, FOLDS_PER_REPEAT)
        if (r, f) not in part_sizes or part_sizes[(r, f)] != len(te):
            bad_split += 1
    ver("splits.json vs OOF part sizes",
        "50 splits, split_id = repeat*5+fold, len(test) = OOF rows per part",
        "splits = {}, mismatched = {}".format(len(splits), bad_split),
        "OK" if len(splits) == N_PARTS and bad_split == 0 else "DIFF")

    # ------------------------------------------------- 4. per-part metrics (50 x 2)
    rows = []
    for (m, r, f), g in hh.groupby(["method", "repeat", "fold"]):
        split_id = int(r) * FOLDS_PER_REPEAT + int(f)
        rec = recalls(g, "y_true", "y_pred")
        acc, f1 = acc_f1(g, "y_true", "y_pred")
        rows.append({
            "method": m, "split": split_id, "repeat": int(r), "fold": int(f),
            "acc": acc, "f1": f1,
            "bacc": float(np.mean([rec[c] for c in CLASSES])),
            **{"r_" + c: rec[c] for c in CLASSES},
        })
    parts = pd.DataFrame(rows)
    ver("parts computed", "100 rows (50 parts x 2 methods)",
        "rows = {}".format(len(parts)),
        "OK" if len(parts) == 2 * N_PARTS else "STOP")

    # cross-check vs read-only folds.csv
    folds = pd.read_csv(FOLDS_PATH).rename(columns={"split_id": "split"})
    mg = parts.merge(folds, on=["method", "split"], suffixes=("", "_ref"))
    d_bacc = float(np.max(np.abs(mg["bacc"] - mg["bacc_ref"])))
    d_acc = float(np.max(np.abs(mg["acc"] - mg["acc_ref"])))
    d_f1 = float(np.max(np.abs(mg["f1"] - mg["f1_ref"])))
    ver("recomputed per-part bacc/acc/f1 vs itnt_audit/metrics/folds.csv",
        "100 rows each, max|delta| ~ 1e-16 (tol {})".format(TOL_FOLDS),
        "rows = {}, max|dbacc| = {:.3e}, max|dacc| = {:.3e}, max|df1| = {:.3e}"
        .format(len(mg), d_bacc, d_acc, d_f1),
        "OK" if max(d_bacc, d_acc, d_f1) < TOL_FOLDS else "DIFF")

    # ------------------------------------------------------- 5. d_i over 50 parts
    ph = parts[parts["method"] == "H"].set_index("split").sort_index()
    p1 = parts[parts["method"] == "H1"].set_index("split").sort_index()
    d_part = ph["bacc"] - p1["bacc"]
    n_pos = int((d_part > 0).sum())
    ver("control numbers over 50 parts",
        "H = 0.3343, H1 = 0.2993, delta ~ +0.03493",
        "H = {:.6f}, H1 = {:.6f}, delta = {:.9f} (delta - 0.03493 = {:+.3e})".format(
            ph["bacc"].mean(), p1["bacc"].mean(), d_part.mean(),
            d_part.mean() - CTRL_DELTA),
        "OK" if (round(float(ph["bacc"].mean()), 4) == CTRL_BACC_H
                 and round(float(p1["bacc"].mean()), 4) == CTRL_BACC_H1
                 and abs(d_part.mean() - CTRL_DELTA) < 5e-6) else "DIFF")

    # ------------------------------------------------------- 6. paired tests
    d_mean_part = float(d_part.mean())
    s2_part = float(d_part.var(ddof=1))
    res_part = paired_test(d_mean_part, s2_part, N_PARTS, q, N_PARTS - 1)

    # repeat scheme: merge 5 parts -> 467 patients -> bacc -> 10 values
    rows_r = []
    for (m, r), g in hh.groupby(["method", "repeat"]):
        rec = recalls(g, "y_true", "y_pred")
        acc, f1 = acc_f1(g, "y_true", "y_pred")
        rows_r.append({
            "method": m, "repeat": int(r), "n": len(g), "acc": acc, "f1": f1,
            "bacc": float(np.mean([rec[c] for c in CLASSES])),
            **{"r_" + c: rec[c] for c in CLASSES},
        })
    reps = pd.DataFrame(rows_r)
    rh = reps[reps["method"] == "H"].set_index("repeat").sort_index()
    r1 = reps[reps["method"] == "H1"].set_index("repeat").sort_index()
    d_rep = rh["bacc"] - r1["bacc"]

    repeats_ref = pd.read_csv(REPEATS_PATH)
    mr = reps.merge(repeats_ref, on=["method", "repeat"], suffixes=("", "_ref"))
    d_rep_ref = float(np.max(np.abs(mr["bacc"] - mr["bacc_ref"])))
    ver("recomputed pooled-repeat bacc/acc/f1 vs itnt_audit/metrics/repeats.csv",
        "20 rows each, max|delta| ~ 1e-16 (tol {})".format(TOL_FOLDS),
        "rows = {}, max|dbacc| = {:.3e}, max|dacc| = {:.3e}, max|df1| = {:.3e}"
        .format(len(mr), d_rep_ref,
                float(np.max(np.abs(mr["acc"] - mr["acc_ref"]))),
                float(np.max(np.abs(mr["f1"] - mr["f1_ref"])))),
        "OK" if d_rep_ref < TOL_FOLDS else "DIFF")

    d_mean_rep = float(d_rep.mean())
    s2_rep = float(d_rep.var(ddof=1))
    res_rep = paired_test(d_mean_rep, s2_rep, N_REPEATS, q, N_REPEATS - 1)

    # ------------------------------------------- 7. descriptive acc / macro-F1
    print("-- descriptive (mean over 50 parts | mean over 10 pooled repeats | "
          "pooled over 4670 OOF rows) --")
    desc = {}
    for m in METHODS:
        sub_p = parts[parts["method"] == m]
        sub_r = reps[reps["method"] == m]
        sub_o = hh[hh["method"] == m]
        acc_o, f1_o = acc_f1(sub_o, "y_true", "y_pred")
        desc[m] = {
            "acc_parts": float(sub_p["acc"].mean()),
            "f1_parts": float(sub_p["f1"].mean()),
            "acc_reps": float(sub_r["acc"].mean()),
            "f1_reps": float(sub_r["f1"].mean()),
            "acc_oof": acc_o, "f1_oof": f1_o,
        }
        print("  {}: acc = {:.6f} | {:.6f} | {:.6f} ; macro-F1 = {:.6f} | "
              "{:.6f} | {:.6f}".format(
                  m, desc[m]["acc_parts"], desc[m]["acc_reps"], desc[m]["acc_oof"],
                  desc[m]["f1_parts"], desc[m]["f1_reps"], desc[m]["f1_oof"]))

    # ------------------------------------------------- 8. per-class recall / contrib
    per_class = pd.read_csv(PER_CLASS_PATH)
    contrib_rows = []
    sum_checks = {}
    for agg, tab_h, tab_1, delta, m in (
            ("part", ph, p1, d_part, N_PARTS),
            ("repeat", rh, r1, d_rep, N_REPEATS)):
        contribs = {}
        for c in CLASSES:
            r_h = float(tab_h["r_" + c].mean())
            r_1 = float(tab_1["r_" + c].mean())
            contribs[c] = float(((tab_h["r_" + c] - tab_1["r_" + c]) / N_CLASSES)
                                .mean())
        s = float(sum(contribs.values()))
        dmean = float(delta.mean())
        sc = abs(s - dmean) <= TOL_IDENTITY
        sum_checks[agg] = (sc, abs(s - dmean))
        for c in CLASSES:
            contrib_rows.append({
                "aggregation": agg, "class": c,
                "recall_H": float(tab_h["r_" + c].mean()),
                "recall_H1": float(tab_1["r_" + c].mean()),
                "contribution": contribs[c],
                "sum_check": "PASS |sum-delta|={:.3e}".format(abs(s - dmean))
                if sc else "FAIL |sum-delta|={:.3e}".format(abs(s - dmean)),
            })
        print("  contributions[{}]: sum = {:.12f}, delta = {:.12f}, "
              "|sum-delta| = {:.3e} -> {}".format(
                  agg, s, dmean, abs(s - dmean), "PASS" if sc else "FAIL"))
        # cross-check repeat-scheme recalls against per_class.csv (mean over repeats)
        if agg == "repeat":
            worst = 0.0
            for c in CLASSES:
                ref = per_class[(per_class["method"] == "H") &
                                (per_class["y_true_class"] == c)]["recall_mean"]
                ref1 = per_class[(per_class["method"] == "H1") &
                                 (per_class["y_true_class"] == c)]["recall_mean"]
                worst = max(worst,
                            abs(float(ref.iloc[0]) - float(tab_h["r_" + c].mean())),
                            abs(float(ref1.iloc[0]) - float(tab_1["r_" + c].mean())))
            ver("repeat-scheme recalls vs itnt_audit/metrics/per_class.csv",
                "8 classes x 2 methods, max|delta| ~ 1e-16",
                "max|delta| = {:.3e}".format(worst),
                "OK" if worst < TOL_FOLDS else "DIFF")

    # ------------------------------------------------- 9. signs over the 10 repeats
    sign_rows = []
    signs = []
    for r in range(N_REPEATS):
        d_r = float(d_part.iloc[r * FOLDS_PER_REPEAT:(r + 1) *
                                FOLDS_PER_REPEAT].mean())
        d_pool = float(d_rep.loc[r])
        signs.append(sign_str(d_r))
        sign_rows.append({
            "repeat": r,
            "bacc_H": float(rh.loc[r, "bacc"]),
            "bacc_H1": float(r1.loc[r, "bacc"]),
            "d_i": d_r, "sign": sign_str(d_r),
            "d_pooled": d_pool, "sign_pooled": sign_str(d_pool),
        })
    print("-- sign of the repeat mean (5 parts each): {} ({} of 10 positive) --"
          .format(" ".join(signs), sum(1 for s in signs if s == "+")))
    n_pos_rep = sum(1 for s in signs if s == "+")
    ver("sign of H-H1 in all 10 repeats",
        "signs reported for every repeat (no selection)",
        "signs = {} ; positive = {}/10 ; negative = {}/10".format(
            " ".join(signs), n_pos_rep, sum(1 for s in signs if s == "-")),
        "OK")

    # ------------------------------------------------------------ 10. write outputs
    paired_out = pd.DataFrame([
        dict({"aggregation": "part"}, **res_part),
        dict({"aggregation": "repeat"}, **res_rep),
    ])[["aggregation", "m", "s2", "se", "t", "df", "p", "ci_low", "ci_high",
        "delta", "delta_pp"]]
    folds_out = pd.DataFrame({
        "split": list(d_part.index),
        "bacc_H": ph["bacc"].to_numpy(),
        "bacc_H1": p1["bacc"].to_numpy(),
        "d_i": d_part.to_numpy(),
        "sign": [sign_str(x) for x in d_part.to_numpy()],
    })
    contrib_out = pd.DataFrame(contrib_rows)[
        ["aggregation", "class", "recall_H", "recall_H1", "contribution",
         "sum_check"]]
    repeats_out = pd.DataFrame(sign_rows)[
        ["repeat", "bacc_H", "bacc_H1", "d_i", "sign", "d_pooled",
         "sign_pooled"]]

    os.makedirs(OUT_MET, exist_ok=True)
    paired_out.to_csv(os.path.join(OUT_MET, "h_vs_h1_paired.csv"), index=False)
    folds_out.to_csv(os.path.join(OUT_MET, "h_vs_h1_folds.csv"), index=False)
    contrib_out.to_csv(os.path.join(OUT_MET, "h_vs_h1_contributions.csv"),
                       index=False)
    repeats_out.to_csv(os.path.join(OUT_MET, "h_vs_h1_repeats.csv"), index=False)
    print("written: h_vs_h1_paired.csv, h_vs_h1_folds.csv, "
          "h_vs_h1_contributions.csv, h_vs_h1_repeats.csv")

    # ----------------------------------------------------------------- 11. report
    print("-- paired test (part scheme, m=50, df=49) --")
    print("  delta = {:.9f} (delta_pp = {:+.6f})".format(
        res_part["delta"], res_part["delta_pp"]))
    print("  s2 = {:.12e}, s = {:.12e}, SE = {:.12e}".format(
        res_part["s2"], np.sqrt(res_part["s2"]), res_part["se"]))
    print("  t = {:.9f}, df = {}, p = {:.12e}".format(
        res_part["t"], res_part["df"], res_part["p"]))
    print("  CI95 = [{:.9f}, {:.9f}]".format(
        res_part["ci_low"], res_part["ci_high"]))
    print("  delta - 0.03493 = {:+.3e} ; rounds to 0.03493 at 5 dp = {}".format(
        res_part["delta"] - CTRL_DELTA,
        round(res_part["delta"], 5) == CTRL_DELTA))
    print("-- paired test (repeat scheme, m=10, df=9) --")
    print("  delta = {:.9f} (delta_pp = {:+.6f})".format(
        res_rep["delta"], res_rep["delta_pp"]))
    print("  s2 = {:.12e}, SE = {:.12e}, t = {:.9f}, df = {}".format(
        res_rep["s2"], res_rep["se"], res_rep["t"], res_rep["df"]))
    print("  p = {:.12e}, CI95 = [{:.9f}, {:.9f}]".format(
        res_rep["p"], res_rep["ci_low"], res_rep["ci_high"]))

    print("-- per-class recall (part scheme / repeat scheme) --")
    for c in CLASSES:
        row_p = [r for r in contrib_rows
                 if r["aggregation"] == "part" and r["class"] == c][0]
        row_r = [r for r in contrib_rows
                 if r["aggregation"] == "repeat" and r["class"] == c][0]
        print("  {:3s} H = {:.4f}/{:.4f}  H1 = {:.4f}/{:.4f}  "
              "contrib = {:+.6f}/{:+.6f}".format(
                  c, row_p["recall_H"], row_r["recall_H"],
                  row_p["recall_H1"], row_r["recall_H1"],
                  row_p["contribution"], row_r["contribution"]))
    losers = [c for c in CLASSES
              if [r for r in contrib_rows
                  if r["aggregation"] == "part" and r["class"] == c][0]
              ["contribution"] < 0]
    winners = [c for c in CLASSES
               if [r for r in contrib_rows
                   if r["aggregation"] == "part" and r["class"] == c][0]
               ["contribution"] > 0]
    print("  recall gainers (H > H1): {}".format(
        ",".join(winners) if winners else "none"))
    print("  recall losers  (H < H1): {}".format(
        ",".join(losers) if losers else "none"))

    # ------------------------------------------------------------- 12. stop summary
    stops = [r for r in VER if r["status"] == "STOP"]
    diffs = [r for r in VER if r["status"] == "DIFF"]
    print("== summary: STOP={} DIFF={} OK={} ==".format(
        len(stops), len(diffs), len(VER) - len(stops) - len(diffs)))
    for r in stops:
        print("    STOP -> {}".format(r["check"]))
    for r in diffs:
        print("    DIFF -> {}".format(r["check"]))
    return 1 if stops else 0


if __name__ == "__main__":
    sys.exit(main())
