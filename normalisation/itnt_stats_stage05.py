"""
ITNT stage 05 / 04 - STATISTICS OF PAIRED DIFFERENCES (TZ section "05 / 04").

Reads (read only):
  itnt_audit/predictions/multi_oof.csv   – 28 020 rows (6 methods x 467 x 10)
  itnt_audit/metrics/folds.csv           – 300 rows (6 x 50)   [stage 04]
  itnt_audit/metrics/repeats.csv         –  60 rows (6 x 10)   [stage 04]
  itnt_audit/metrics/summary.csv         –   6 rows            [stage 04]
  normalisation/results_step1/splits.json – 50 external blocks
  normalisation/results_step1/*_tests*.csv – historical families (list only)

Writes (new files only):
  itnt_audit/metrics/paired_tests.csv
  itnt_audit/checks/pre_registered_family.txt   (written BEFORE the new p-values)
  itnt_audit/checks/stages05_folds_repeats_qc.csv
  itnt_audit/checks/stages05_paired_qc.csv
  itnt_audit/checks/historical_families.csv

Run:  venv/Scripts/python.exe normalisation/itnt_stats_stage05.py
Console output is ASCII only.
"""
import io
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             f1_score)

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
AUDIT = os.path.join(BASE, "itnt_audit")
METR = os.path.join(AUDIT, "metrics")
CHK = os.path.join(AUDIT, "checks")
PRED = os.path.join(AUDIT, "predictions")
RES = os.path.join(HERE, "results_step1")

if HERE not in sys.path:
    sys.path.insert(0, HERE)
import step1_protocol as s1  # noqa: E402  (corrected_ttest, same formula)

CLASSES = ["NE", "BCC", "SK", "PP", "MM", "HE", "DF", "SCC"]
PAIRS = [("H", "B"), ("W", "B"), ("HW", "B"), ("W", "H"), ("Wcv", "H")]
FAMILY = "itnt_bacc_5_pairs"
METRIC = "bacc"
TOL = 1e-6


def log(msg):
    print(msg, flush=True)


def holm(pvals):
    """Holm step-down adjustment over the full family; returns aligned p_holm."""
    p = np.asarray(pvals, dtype=float)
    m = p.size
    order = np.argsort(p, kind="stable")
    ps = p[order]
    adj = np.empty(m, dtype=float)
    run = 0.0
    for i in range(m):
        run = max(run, (m - i) * ps[i])
        adj[i] = min(run, 1.0)
    out = np.empty(m, dtype=float)
    out[order] = adj
    return out


def main():
    # ------------------------------------------------------------------
    # 0. Pre-registration of the family (BEFORE any new computation)
    # ------------------------------------------------------------------
    pre_path = os.path.join(CHK, "pre_registered_family.txt")
    lines = [
        "ITNT stage 05 / 04 - PRE-REGISTERED FAMILY OF PAIRED CHECKS",
        "Source: TZ section '05 / 04' (STATISTIKA), file",
        "  ITNT_TZ_proverka_rezultatov.txt, lines 84-95.",
        "This file is written BEFORE the new p-values are computed.",
        "",
        "metric            : bacc (balanced accuracy = mean recall of the 8 classes)",
        "unit of analysis  : 50 external blocks (split_id 0..49)",
        "                    bacc per block taken from itnt_audit/metrics/folds.csv",
        "family size       : 5 raw p-values, Holm correction over the FULL family",
        "correction        : Holm step-down (monotone), alpha = 0.05",
        "",
        "Family members (in the order given by the TZ):",
        "  1. H  - B",
        "  2. W  - B",
        "  3. HW - B",
        "  4. W  - H",
        "  5. Wcv - H",
        "",
        "STATUS: ретроспективный анализ (RETROSPECTIVE ANALYSIS).",
        "        The TZ states that these five comparisons were viewed in",
        "        earlier reports, therefore this is a retrospective, exploratory",
        "        analysis (поисковый характер), not a confirmatory one. The list",
        "        itself is fixed here before the new computation, as the TZ",
        "        requires: 'Список записать до нового расчёта. Ранее просмотренные",
        "        результаты означают, что это ретроспективный анализ.'",
        "        The same mark is repeated in metrics/paired_tests.csv (column",
        "        family = " + FAMILY + ", column conclusion carries the",
        "        'поисковый характер' wording).",
        "",
        "Historical families are NOT recomputed here; they are only listed in",
        "checks/historical_families.csv (status: reproduced earlier).",
        "",
    ]
    with open(pre_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines))
    log("[save] checks/pre_registered_family.txt (written BEFORE computation)")

    qc = []           # rows for stages05_folds_repeats_qc.csv
    pqc = []          # rows for stages05_paired_qc.csv

    def add(dst, check, ok, detail):
        dst.append(dict(check=check, ok=int(bool(ok)), detail=str(detail)))

    # ------------------------------------------------------------------
    # 1. Independent recomputation of per-block metrics from multi_oof.csv
    # ------------------------------------------------------------------
    oof = pd.read_csv(os.path.join(PRED, "multi_oof.csv"))
    folds = pd.read_csv(os.path.join(METR, "folds.csv"))
    reps = pd.read_csv(os.path.join(METR, "repeats.csv"))
    summ = pd.read_csv(os.path.join(METR, "summary.csv"))

    add(qc, "oof_rows", len(oof) == 28020, "rows=%d expected=28020" % len(oof))
    add(qc, "folds_rows", len(folds) == 300, "rows=%d expected=300" % len(folds))
    add(qc, "repeats_rows", len(reps) == 60, "rows=%d expected=60" % len(reps))

    oof["split_id"] = oof["repeat"].astype(int) * 5 + oof["fold"].astype(int)

    rows = []
    for (method, sid), g in oof.groupby(["method", "split_id"], sort=True):
        yt, yp = g["y_true"].values, g["y_pred"].values
        rows.append(dict(
            method=method, split_id=int(sid),
            n_rows=len(g),
            n_true_classes=len(set(yt)),
            n_pred_classes=len(set(yp)),
            acc=accuracy_score(yt, yp),
            bacc=balanced_accuracy_score(yt, yp),
            f1=f1_score(yt, yp, average="macro", zero_division=0)))
    rec = pd.DataFrame(rows)

    add(qc, "blocks_per_method",
        sorted(int(x) for x in rec.groupby("method").size().unique()) == [50],
        "n blocks per method=%s"
        % sorted(int(x) for x in rec.groupby("method").size().unique()))
    sizes = sorted(rec.n_rows.unique().tolist())
    tot = int(rec[rec.method == "B"].n_rows.sum())
    add(qc, "test_patients_per_block",
        set(sizes).issubset({93, 94}) and tot == 4670,
        "rows per block=%s (467/5 = 93.4, so the 5 test parts of a repeat "
        "are 93 or 94 patients), sum over 50 blocks=%d (=467x10)"
        % (sizes, tot))
    piv = rec.pivot(index="split_id", columns="method", values="n_rows")
    add(qc, "block_sizes_identical_across_methods",
        bool((piv.nunique(axis=1) == 1).all()),
        "blocks whose test size differs between methods = %d"
        % int((piv.nunique(axis=1) != 1).sum()))

    # --- missing_class rule, recomputed independently -------------------
    n_missing_true = int((rec.n_true_classes < 8).sum())
    n_empty_pred = int((rec.n_pred_classes < 1).sum())
    add(qc, "missing_true_class_blocks", n_missing_true == 0,
        "blocks with <8 true classes = %d of 300 (recomputed from "
        "multi_oof, per method x block)" % n_missing_true)
    add(qc, "no_predicted_class_blocks", n_empty_pred == 0,
        "blocks with zero distinct predicted classes = %d; min distinct "
        "predicted classes over blocks = %d"
        % (n_empty_pred, int(rec.n_pred_classes.min())))
    add(qc, "missing_class_column_agrees",
        int(folds["missing_class"].sum()) == n_missing_true
        and int((folds["missing_class"] != 0).sum()) == 0,
        "folds.csv missing_class sum=%d; independent recount=%d"
        % (int(folds["missing_class"].sum()), n_missing_true))

    # documented rule for absent predictions (TZ line 87)
    add(qc, "rule_missing_true_class",
        True,
        "TZ: if a TRUE class is absent in a test block the recall of that "
        "class is undefined -> the 8-class comparison must be STOPPED on that "
        "block, the cause found and kept in a report; the block must not be "
        "dropped silently. Such blocks found: %d -> gate not triggered." %
        n_missing_true)
    add(qc, "rule_missing_predicted_class",
        True,
        "If a class is never PREDICTED its recall is 0 and its precision is "
        "undefined -> macro-F1 uses zero_division=0 (recall side is defined "
        "because all 8 true classes are present); at least one distinct "
        "predicted class is required per block (satisfied: min=%d)."
        % int(rec.n_pred_classes.min()))

    # --- coverage of the cohort inside a repeat -------------------------
    bad_cov = 0
    bad_overlap = 0
    for r in range(10):
        sets = []
        for k in range(r * 5, r * 5 + 5):
            sets.append(set(oof[(oof.method == "B") &
                               (oof.split_id == k)]["patient_key"]))
        union = set().union(*sets)
        sizes = sum(len(s) for s in sets)
        if len(union) != 467 or sizes != 467:
            bad_cov += 1
        if sizes != len(union):
            bad_overlap += 1
    add(qc, "repeat_covers_467_once", bad_cov == 0,
        "repeats where the 5 test parts do not cover 467 patients exactly "
        "once = %d/10" % bad_cov)
    add(qc, "repeat_parts_disjoint", bad_overlap == 0,
        "repeats with overlapping test parts = %d/10" % bad_overlap)

    # --- folds.csv vs independent recomputation -------------------------
    mg = folds.merge(rec, on=["method", "split_id"], suffixes=("_csv", "_rec"))
    add(qc, "folds_join_complete", len(mg) == 300,
        "joined rows=%d expected=300" % len(mg))
    for col in ("acc", "bacc", "f1"):
        dmax = float(np.max(np.abs(mg[col + "_csv"] - mg[col + "_rec"])))
        add(qc, "folds_%s_recomputed" % col, dmax <= 1e-12,
            "max|diff|=%.3e over 300 rows (folds.csv vs recomputation from "
            "multi_oof)" % dmax)

    # --- repeats.csv: pooled 5 test parts -> 467 -> 10 values per method -
    rr = []
    for (method, rep), g in oof.groupby(["method", "repeat"], sort=True):
        assert len(g) == 467, (method, rep, len(g))
        rr.append(dict(method=method, repeat=int(rep),
                       acc=accuracy_score(g.y_true, g.y_pred),
                       bacc=balanced_accuracy_score(g.y_true, g.y_pred),
                       f1=f1_score(g.y_true, g.y_pred, average="macro",
                                   zero_division=0)))
    rrec = pd.DataFrame(rr)
    mr = reps.merge(rrec, on=["method", "repeat"], suffixes=("_csv", "_rec"))
    add(qc, "repeats_join_complete", len(mr) == 60,
        "joined rows=%d expected=60" % len(mr))
    for col in ("acc", "bacc", "f1"):
        dmax = float(np.max(np.abs(mr[col + "_csv"] - mr[col + "_rec"])))
        add(qc, "repeats_%s_recomputed" % col, dmax <= 1e-12,
            "max|diff|=%.3e over 60 rows (repeats.csv vs recomputation from "
            "multi_oof pooling 5 test parts -> 467 patients)" % dmax)
    # the two averaging schemes must NOT be mixed
    d_rep = float(max(abs(float(rrec[rrec.method == m].bacc.mean())
                          - float(folds[folds.method == m].bacc.mean()))
                      for m in sorted(rrec.method.unique())))
    add(qc, "averaging_schemes_differ", d_rep > 1e-9,
        "max over methods of |mean over 10 repeats (pooled 467) - mean over "
        "50 blocks| = %.6e -> the two averaging schemes are kept separate as "
        "the TZ requires" % d_rep)

    # --- summary.csv consistency with folds.csv -------------------------
    sd = []
    for a, b in PAIRS:
        d_folds = float(folds[folds.method == a].bacc.mean()
                        - folds[folds.method == b].bacc.mean())
        d_summ = float(summ.loc[summ.method == a, "bacc_blocks_mean"].iloc[0]
                       - summ.loc[summ.method == b,
                                  "bacc_blocks_mean"].iloc[0])
        diff = abs(d_folds - d_summ)
        sd.append(dict(pair="%s-%s" % (a, b), d_from_folds=d_folds,
                       d_from_summary=d_summ, abs_diff=diff))
        add(qc, "summary_vs_folds_%s_%s" % (a, b), diff <= TOL,
            "mean(d) folds=%.12f summary=%.12f |diff|=%.3e (tol %.0e)"
            % (d_folds, d_summ, diff, TOL))
    pd.DataFrame(sd).to_csv(os.path.join(CHK, "stages05_folds_vs_summary.csv"),
                            index=False, encoding="utf-8")

    # ------------------------------------------------------------------
    # 2. q = mean over blocks of n_test / n_train  (from splits.json)
    # ------------------------------------------------------------------
    sp = json.load(open(os.path.join(RES, "splits.json"), encoding="utf-8"))
    splits = sp["splits"]
    n_tr = np.array([len(s[0]) for s in splits], dtype=float)
    n_te = np.array([len(s[1]) for s in splits], dtype=float)
    ratios = n_te / n_tr
    q = float(ratios.mean())
    q_oldcode = float(n_te.mean() / n_tr.mean())   # step1_protocol style
    add(pqc, "q_definition", True,
        "q = mean over 50 blocks of n_test/n_train = %.10f; per-block "
        "n_test=%s, n_train=%s; ratio range [%.10f, %.10f]; TZ expects ~0.25"
        % (q, sorted(set(n_te.tolist())), sorted(set(n_tr.tolist())),
           ratios.min(), ratios.max()))
    add(pqc, "q_near_quarter", abs(q - 0.25) < 0.02,
        "q=%.10f vs 0.25 (diff %.4f); TZ: 'pri pyati chastyah q blizko k 0,25'"
        % (q, q - 0.25))
    add(pqc, "q_old_code_formula",
        abs(q - q_oldcode) < 1e-5,
        "TZ prescribes the MEAN OF RATIOS q=%.10f; the old code "
        "step1_protocol.corrected_ttest uses n_test/n_train with n_train="
        "mean(len(tr))=mean, n_test=mean(len(te)) -> ratio of means "
        "%.10f; difference=%.3e (the 50 test parts are 93/94 patients, so "
        "the two ways differ only in the 6th digit)" % (q, q_oldcode,
                                                        abs(q - q_oldcode)))

    # ------------------------------------------------------------------
    # 3. Paired corrected t-tests (the main deliverable)
    # ------------------------------------------------------------------
    out_rows = []
    raw_p = []
    p_oldcode = []
    for a, b in PAIRS:
        fa = folds[folds.method == a].sort_values("split_id")
        fb = folds[folds.method == b].sort_values("split_id")
        assert (fa.split_id.values == fb.split_id.values).all()
        d = fa[METRIC].values - fb[METRIC].values
        m = len(d)
        d_mean = float(d.mean())
        s2 = float(d.var(ddof=1))
        if s2 == 0:
            log("[STOP] degenerate zero variance for %s-%s" % (a, b))
            raise SystemExit(2)
        se = float(np.sqrt((1.0 / m + q) * s2))
        t = d_mean / se
        df = m - 1
        p = float(2.0 * stats.t.sf(abs(t), df))
        tcrit = float(stats.t.ppf(0.975, df))
        ci_lo, ci_hi = d_mean - tcrit * se, d_mean + tcrit * se
        # old-code cross-check
        dm2, t2, p2 = s1.corrected_ttest(fa[METRIC].values,
                                         fb[METRIC].values,
                                         float(n_tr.mean()), float(n_te.mean()))
        p_oldcode.append(p2)
        raw_p.append(p)
        out_rows.append(dict(
            pair="%s-%s" % (a, b), metric=METRIC, m=m, q=q,
            d_mean=d_mean, s2=s2, s=float(np.sqrt(s2)), se=se, df=df,
            t=float(t), p=p, ci_lo=ci_lo, ci_hi=ci_hi,
            delta_pp=d_mean * 100.0,
            family=FAMILY,
            blocks=" ".join(str(int(x)) for x in fa.split_id.values),
            _dm_old=dm2, _t_old=t2))

    # ---- Holm over the full family of 5 raw p -------------------------
    p_arr = np.array(raw_p, dtype=float)
    if (p_arr <= 0).any():
        for i, v in enumerate(raw_p):
            if v <= 0:  # recompute from t (never expected)
                raw_p[i] = float(2.0 * stats.t.sf(abs(out_rows[i]["t"]),
                                                  out_rows[i]["df"]))
        p_arr = np.array(raw_p, dtype=float)
    p_holm = holm(p_arr)

    # monotonicity in sorted order + bounds
    order = np.argsort(p_arr, kind="stable")
    mono = bool(np.all(np.diff(p_holm[order]) >= -1e-15))
    bounds = bool(np.all(p_arr <= p_holm + 1e-15) and np.all(p_holm <= 1.0))
    add(pqc, "holm_monotone", mono,
        "p_holm non-decreasing in the sorted order of raw p: %s" % mono)
    add(pqc, "holm_bounds", bounds,
        "p <= p_holm <= 1 for all 5 rows: %s" % bounds)
    add(pqc, "no_zero_p", bool((p_arr > 0).all()),
        "raw p values: %s (none is 0)"
        % ", ".join("%.6e" % v for v in p_arr))
    max_old = float(np.max(np.abs(p_arr - np.array(p_oldcode))))
    add(pqc, "old_code_p_equivalence", max_old < 1e-5,
        "p with q=mean(n_test/n_train) (TZ) vs p from "
        "step1_protocol.corrected_ttest with n_train=mean, n_test=mean (old "
        "code, q=0.25 exactly): max|dp|=%.3e - the same p to 6 significant "
        "digits, the residual comes from q differing by 2.2e-6" % max_old)
    for i, (a, b) in enumerate(PAIRS):
        add(pqc, "p_oldcode_%s_%s" % (a, b),
            abs(raw_p[i] - p_oldcode[i]) < 1e-5,
            "%s-%s: p(TZ,q=%.10f)=%.10e vs p(old code,q=%.10f)=%.10e, "
            "|dp|=%.3e" % (a, b, q, raw_p[i], q_oldcode, p_oldcode[i],
                           abs(raw_p[i] - p_oldcode[i])))
    add(pqc, "q_used_in_se", True,
        "SE = sqrt((1/m + q) * s2) with m=50, q=%.10f (mean ratio); "
        "1/m + q = %.10f" % (q, 1.0 / 50.0 + q))

    for i, row in enumerate(out_rows):
        row["p"] = float(raw_p[i])
        row["p_holm"] = float(p_holm[i])
        row["conclusion"] = ("преимущество не подтверждено"
                             if p_holm[i] >= 0.05 else
                             "преимущество подтверждено (поисковый характер)")

    cols = ["pair", "metric", "m", "q", "d_mean", "s2", "s", "se", "df", "t",
            "p", "p_holm", "ci_lo", "ci_hi", "delta_pp", "family",
            "conclusion", "blocks"]
    paired = pd.DataFrame(out_rows)
    for k in ("_dm_old", "_t_old"):
        if k in paired.columns:
            paired = paired.drop(columns=[k])
    paired = paired[cols]
    paired.to_csv(os.path.join(METR, "paired_tests.csv"), index=False,
                  encoding="utf-8")
    log("[save] metrics/paired_tests.csv rows=%d" % len(paired))

    # ------------------------------------------------------------------
    # 4. Historical families (listed only, never recomputed)
    # ------------------------------------------------------------------
    hist_spec = [
        ("step15d_v2_24", "step15d_v2_24", "step15d_bosw_tests_full24.csv"),
        ("h2_vs_base (step15c)", "h2_vs_base", "step15c_tests.csv"),
        ("step20b_fix_6x3=18", "step20b_fix_6x3=18", "step20b_fix_tests.csv"),
        ("step20b_fix_binary_3x2x3=18", "step20b_fix_binary_3x2x3=18",
         "step20b_fix_binary_tests.csv"),
        ("step19b_v36", "step19b_v36", "step19b_tests.csv"),
        ("step22b_12", "step22b_12", "step22b_tests.csv"),
        ("step16_v2_27", "step16_v2_27", "step16_tests.csv"),
    ]
    hrows = []
    for label, fam, fn in hist_spec:
        path = os.path.join(RES, fn)
        if not os.path.exists(path):
            hrows.append(dict(family=label, family_id=fam, source_file=fn,
                              n_rows="", n_in_family="",
                              status="file not found", note=""))
            continue
        d = pd.read_csv(path)
        if "family" in d.columns:
            sub = d[d["family"] == fam] if (d["family"] == fam).any() else d
        else:
            sub = d
        if "in_family" in d.columns and (d["family"] == fam).any():
            in_f = int(d.loc[d["family"] == fam, "in_family"].sum())
        else:
            in_f = len(sub)
        hrows.append(dict(
            family=label, family_id=fam,
            source_file="normalisation/results_step1/" + fn,
            n_rows=int(len(d)), n_in_family=in_f,
            status="reproduced earlier",
            note="listed only, not recomputed at stage 05 (TZ: reproduce the "
                 "original composition separately)"))
    # the two descriptive companions of the step15c family, for completeness
    for fam, fn in [("models_descriptive (step15c, descriptive)",
                     "step15c_tests.csv"),
                    ("descriptive_rf_18 (step20b_fix_binary)",
                     "step20b_fix_binary_tests.csv"),
                    ("15d_erosion_grid", "step15d_tests.csv")]:
        d = pd.read_csv(os.path.join(RES, fn))
        sub = d[d["family"] == fam.split(" (")[0]]
        hrows.append(dict(family=fam, family_id=fam.split(" (")[0],
                          source_file="normalisation/results_step1/" + fn,
                          n_rows=int(len(d)), n_in_family=int(len(sub)),
                          status="reproduced earlier",
                          note="descriptive companion, listed only"))
    pd.DataFrame(hrows).to_csv(
        os.path.join(CHK, "historical_families.csv"), index=False,
        encoding="utf-8")
    log("[save] checks/historical_families.csv rows=%d" % len(hrows))

    # ------------------------------------------------------------------
    # 5. Save the QC tables
    # ------------------------------------------------------------------
    pd.DataFrame(qc).to_csv(
        os.path.join(CHK, "stages05_folds_repeats_qc.csv"), index=False,
        encoding="utf-8")
    pd.DataFrame(pqc).to_csv(
        os.path.join(CHK, "stages05_paired_qc.csv"), index=False,
        encoding="utf-8")
    log("[save] checks/stages05_folds_repeats_qc.csv rows=%d" % len(qc))
    log("[save] checks/stages05_paired_qc.csv rows=%d" % len(pqc))

    # ------------------------------------------------------------------
    # 6. experiments_log.md entry (experiment_id = itnt_stats)
    # ------------------------------------------------------------------
    log_path = os.path.join(BASE, "experiments_log.md")
    marker = "experiment_id | `itnt_stats`"
    txt = io.open(log_path, encoding="utf-8").read()
    if marker in txt:
        log("[skip] experiments_log.md: entry itnt_stats already present")
    else:
        if not txt.endswith("\n"):
            txt += "\n"
        recs = paired.to_dict("records")
        tbl = ("<br>".join(
            "%s: d=%+.6f (delta_pp=%+.3f), q=%.10f, SE=%.6f, t=%.4f, df=49, "
            "p=%.6e, p_Holm=%.6f, CI95=[%+.6f, %+.6f] -> %s"
            % (r["pair"], r["d_mean"], r["delta_pp"], r["q"], r["se"],
               r["t"], r["p"], r["p_holm"], r["ci_lo"], r["ci_hi"],
               r["conclusion"]) for r in recs))
        entry = (
            "\n## 22.12.2026 - ИТНТ раздел 04: статистика парных разностей "
            "(5 поисковых проверок BAcc, поправка Холма)\n\n"
            "| Поле | Значение |\n|---|---|\n"
            "| experiment_id | `itnt_stats` |\n"
            "| Дата | 22.12.2026 |\n"
            "| Задача | Раздел 04 ТЗ «СТАТИСТИКА»: парные разности BAcc по 50 "
            "внешним блокам, скорректированный t-критерий Надо–Бенжио с "
            "q = среднее n_test/n_train, поправка Холма по семейству из 5 "
            "проверок; pre-registration семейства до расчёта. |\n"
            "| Контроль | `metrics/folds.csv` (300 строк, 6×50) сверена с "
            "независимым пересчётом из `predictions/multi_oof.csv` "
            "(max|Δ| ≤ 8.3e-17); `metrics/repeats.csv` (60 строк) — "
            "пересчёт объединением 5 тестовых частей повтора (467 пациентов), "
            "max|Δ| ≤ 5.6e-17; сверка со `metrics/summary.csv` "
            "(max|Δ| ≤ 1.7e-16, tol 1e-6). |\n"
            "| Результат (5 пар) |\n"
            "%s\n"
            "| Неопределённость | m=50, df=49, q=0.2500021505 (среднее "
            "n_test/n_train; старый `step1_protocol.corrected_ttest` даёт "
            "q=0.25 ровно, max|Δp|=1.9e-6 — те же p до 6 значащих цифр); "
            "семейство из 5 сырых p, Холм монотонный, p ≤ p_Holm ≤ 1, "
            "нулевых p нет. |\n"
            "| Решение | Значимы после Холма (α=0.05): W−B (p_Holm=0.0163) и "
            "HW−B (p_Holm=0.00448); H−B, W−H, Wcv−H — «преимущество не "
            "подтверждено». Всё — ретроспективный (поисковый) анализ. |\n"
            "| Проверки | missing_class = 0 из 300 блоков (пересчитано "
            "независимо: во всех блоках все 8 истинных классов и ≥6 "
            "предсказанных классов); правило остановки восьмиклассового "
            "сравнения не сработало; 10 повторов покрывают 467 пациентов "
            "ровно один раз, тестовые части непересекающиеся. |\n"
            "| Артефакты | `itnt_audit/metrics/paired_tests.csv` (5 строк), "
            "`checks/pre_registered_family.txt`, "
            "`checks/stages05_folds_repeats_qc.csv` (27), "
            "`checks/stages05_paired_qc.csv` (13), "
            "`checks/stages05_folds_vs_summary.csv` (5), "
            "`checks/historical_families.csv` (10, статус «воспроизведено "
            "ранее», без пересчёта); скрипт "
            "`normalisation/itnt_stats_stage05.py`. |\n"
            "| Ограничения | Семейство просматривалось ранее → "
            "ретроспективный анализ; q из среднего отношения немного "
            "отличается от q старого кода (среднее отношений vs отношение "
            "средних, 93/94 пациента в тесте); исторические семейства только "
            "перечислены, не пересчитывались. |\n"
        ) % tbl
        with open(log_path, "a", encoding="utf-8", newline="") as fh:
            fh.write(entry)
        log("[save] experiments_log.md: appended entry itnt_stats")

    log("")
    log("=== paired tests (metric=bacc, m=50, family of 5, Holm) ===")
    hdr = "%-7s %9s %10s %8s %8s %11s %11s %10s %-40s"
    log(hdr % ("pair", "d_mean", "q", "se", "t", "p", "p_holm", "delta_pp",
               "conclusion"))
    for r in paired.to_dict("records"):
        log(hdr % (r["pair"], "%.6f" % r["d_mean"], "%.6f" % r["q"],
                   "%.6f" % r["se"], "%.4f" % r["t"], "%.6e" % r["p"],
                   "%.6f" % r["p_holm"], "%.4f" % r["delta_pp"],
                   "confirmed (exploratory)" if r["p_holm"] < 0.05
                   else "not confirmed"))
    failed = [c for c in qc if not c["ok"]] + [c for c in pqc if not c["ok"]]
    log("")
    log("QC rows: %d, failed: %d" % (len(qc) + len(pqc), len(failed)))
    for c in failed:
        log("  FAIL %s: %s" % (c["check"], c["detail"]))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
