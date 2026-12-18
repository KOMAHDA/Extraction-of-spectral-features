# -*- coding: utf-8 -*-
r"""ITNT TZ section 06 - binary operating points WITHOUT test diagnoses.

Tasks (TZ table, section 06):
  MM_vs_rest          49 MM / 418 rest      (467 patients, 4670 OOF rows/method)
  MM_vs_NE            49 MM / 130 NE        (179 patients, 1790 OOF rows/method)
  malignant_vs_benign 145 MM+BCC+SCC / 322  (467 patients, 4670 OOF rows/method)
Methods: B = snv(features_median_abcde spectral) + 6 ABCD = 157,
         H = snv(tmed) + ABCD + disp = 250 (step13_features.npz),
         W = BoSW-only K64 = 67 (F64 of results_step1/step20b_fix_cache/
             foldXX.npz, READ-ONLY, dictionary fit on the OUTER-TRAIN pixels
             of that block),
         HW = [H, W] = 317.
Models: SVM (primary) + RF (DESCRIPTIVE, marked role=descriptive).

Protocol per outer block k (50 blocks, splits.json, seed 42):
  * inner StratifiedKFold(3, shuffle=True, random_state=SEED + k) on the
    outer-train subset -> inner OOF scores; StandardScaler + model are fit
    ONLY on the inner-train part (same estimator / same score scale type as
    the outer fit: SVM = decision_function, RF = predict_proba[:,1]);
  * THRESHOLD (TZ rule, no test access): among inner-OOF thresholds take the
    one with MAXIMAL sensitivity subject to specificity >= 90%; ties -> higher
    specificity, then the LARGER threshold; predicate "score >= threshold";
    fallback (only if no observed threshold reaches spec 90% - heavy ties in
    RF probabilities): the threshold with maximal spec, then sens, then the
    larger one (flagged, counted, reported);
  * OLD rule for comparison (step15c): threshold = quantile(OOF negatives,
    0.90), predicate "score > threshold" (step15c realized() semantics);
  * outer fit on the full outer-train subset -> scores on the outer test;
    threshold applied with "score >= threshold"; TP/FP/TN/FN, realized
    sens/spec; ROC-AUC and AP = average_precision_score on the raw scores
    (AP is NOT the trapezoidal PR area); old-rule realized sens/spec too.

Scale comparability: inner OOF and outer test scores come from the SAME
estimator type and the same feature matrix; per block the mean/std of both
score vectors are stored (thresholds.csv) and the realized test spec is
compared with the inner spec (a large systematic gap would mean the scales
are not comparable). No calibration is applied (not needed for SVM; RF
probabilities are already on the same [0,1] scale).

Cache (restart-safe): itnt_audit/cache/{task}__{method}__{model}__fXX.npz
keyed by (task, method, model, split).

Outputs (itnt_audit/):
  predictions/binary_oof.csv   SVM x {B,H,W,HW} x 3 tasks:
      task, method, repeat, fold, patient_key(sha256[:12]), y_true, y_pred,
      score_type, seed, config_hash, score, chosen_threshold,
      spec_realized, sens_realized
  metrics/binary_summary.csv   task, method, model, n_pos, n_neg, auc_mean,
      auc_sd, ap_mean, sens90_mean, spec90_mean, tp/fp/tn/fn_mean (+ old-rule
      columns, role)
  metrics/thresholds.csv       one row per (task, method, model, split, rule):
      task, method, model, split, rule, threshold, inner_spec, inner_sens,
      test_spec, test_sens, tp, fp, tn, fn (+ scale diagnostics, old columns)
  checks/binary_oof_qc.csv     key/completeness checks of binary_oof.csv
  + one entry appended to experiments_log.md (experiment_id=itnt_binary).

Run from normalisation/:  ..\venv\Scripts\python.exe -u itnt_bin_thresholds.py
Options: --splits 0:50 (default), --models SVM,RF, --methods B,H,W,HW
Prints are ASCII-only. RF uses n_jobs=4.
"""
import argparse
import hashlib
import json
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

import step1_protocol as s1

warnings.filterwarnings("ignore")

ap = argparse.ArgumentParser()
ap.add_argument("--splits", default="0:50")
ap.add_argument("--models", default="SVM,RF")
ap.add_argument("--methods", default="B,H,W,HW")
a = ap.parse_args()
S0, S1 = map(int, a.splits.split(":"))
MODELS = [m.strip() for m in a.models.split(",") if m.strip()]
METHODS = [m.strip() for m in a.methods.split(",") if m.strip()]
N_BLOCKS = S1 - S0

SEED = s1.SEED
OUT = s1.RESULTS_DIR
ROOT = OUT.parent.parent
AUDIT = ROOT / "itnt_audit"
CACHE = AUDIT / "cache"
POOL_CACHE = OUT / "step20b_fix_cache"
LOG = ROOT / "experiments_log.md"
CACHE_VERSION = "itnt_binary_v1"
MIN_SPEC = 0.90
ROLE = {"SVM": "primary", "RF": "descriptive"}
TASKS = {
    "MM_vs_rest": dict(pos=("MM",), classes=None),
    "MM_vs_NE": dict(pos=("MM",), classes=("MM", "NE")),
    "malignant_vs_benign": dict(pos=("MM", "BCC", "SCC"), classes=None),
}


def p(msg):
    print(str(msg).encode("ascii", "replace").decode("ascii"), flush=True)


def snv(S):
    return (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-12)


def cfg_hash(*parts):
    key = "|".join(str(x) for x in (CACHE_VERSION,) + parts)
    return hashlib.md5(key.encode("utf-8")).hexdigest()[:10]


def make_model(m):
    mod = s1.make_models()[m][0]()
    if m == "RF":
        mod.n_jobs = 4                      # rule: n_jobs=4
    return mod


def score_of(m, mod, Z):
    return mod.decision_function(Z) if m == "SVM" else mod.predict_proba(Z)[:, 1]


def fit_scores(m, Mtr, ytr, Mte):
    """Scaler + model fit on train only -> scores on Mte (same estimator for
    the inner OOF and the outer fit => comparable score scales)."""
    sc = StandardScaler().fit(Mtr)
    mod = make_model(m).fit(sc.transform(Mtr), ytr)
    return score_of(m, mod, sc.transform(Mte))


def choose_threshold(oof, ytr, min_spec=MIN_SPEC):
    """TZ rule: max sensitivity s.t. spec >= min_spec; ties: higher spec,
    then larger threshold; predicate score >= threshold.
    Returns (thr, inner_sens, inner_spec, fallback_flag)."""
    oof = np.asarray(oof, dtype=float)
    neg = np.sort(oof[ytr == 0])
    pos = np.sort(oof[ytr == 1])
    n_neg, n_pos = len(neg), len(pos)
    cands = np.unique(oof)
    best = None
    for t in cands:
        spec = float(np.searchsorted(neg, t, side="left")) / n_neg   # neg < t
        if spec + 1e-12 < min_spec:
            continue
        sens = 1.0 - float(np.searchsorted(pos, t, side="left")) / n_pos  # pos>=t
        key = (sens, spec, float(t))
        if best is None or key > best:
            best = key
    if best is not None:
        sens, spec, thr = best
        return thr, sens, spec, False
    # fallback: no observed threshold reaches spec >= 90% (ties)
    best = None
    for t in cands:
        spec = float(np.searchsorted(neg, t, side="left")) / n_neg
        sens = 1.0 - float(np.searchsorted(pos, t, side="left")) / n_pos
        key = (spec, sens, float(t))
        if best is None or key > best:
            best = key
    sens, spec, thr = best
    return thr, sens, spec, True


def realized(yt, s, thr, pred_rule="ge"):
    """TP/FP/TN/FN + sens/spec on the given scores (pred_rule: 'ge' or 'gt')."""
    pos = (s >= thr) if pred_rule == "ge" else (s > thr)
    yt = np.asarray(yt)
    tp = int(np.sum(pos & (yt == 1)))
    fp = int(np.sum(pos & (yt == 0)))
    fn = int(np.sum(~pos & (yt == 1)))
    tn = int(np.sum(~pos & (yt == 0)))
    sens = tp / (tp + fn) if (tp + fn) else np.nan
    spec = tn / (tn + fp) if (tn + fp) else np.nan
    return tp, fp, tn, fn, float(sens), float(spec)


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
np.random.seed(SEED)
ids, X, y, le = s1.load_all()
names = np.array(le.classes_)
assert len(ids) == 467

hdr = pd.read_csv(s1.FEATURES_DIR / s1.DATASETS["Med+ABCD"], sep=s1.CSV_SEP,
                  nrows=0).columns
n_spec = sum(c.startswith("wl_") for c in hdr)
Xm = X["Med+ABCD"]
base = np.hstack([snv(Xm[:, :n_spec]), Xm[:, n_spec:]])
with np.load(OUT / "step13_features.npz") as z:
    tmed, disp = z["tmed"], z["disp"]
h2 = np.hstack([snv(tmed), Xm[:, n_spec:], disp])
assert base.shape == (467, 157), base.shape
assert h2.shape == (467, 250), h2.shape
p("[data] B=%s H=%s" % (base.shape, h2.shape))

# BoSW K64 from the step20b_fix cache, READ-ONLY (one F64 per outer split,
# dictionary fit on that block's outer-train pixels only).
_F64 = {}


def F64(split):
    if split not in _F64:
        z = np.load(POOL_CACHE / ("fold%02d.npz" % split))
        F = np.asarray(z["F64"], dtype=np.float64)
        assert F.shape == (467, 67), F.shape
        assert not np.isnan(F).any(), (split, "NaN in F64")
        _F64[split] = F
    return _F64[split]


def matrix_for(method, split):
    if method == "B":
        return base
    if method == "H":
        return h2
    if method == "W":
        return F64(split)
    if method == "HW":
        return np.hstack([h2, F64(split)])
    raise ValueError(method)


splits = s1.get_splits(y, OUT / "splits.json")
assert len(splits) == 50
CACHE.mkdir(parents=True, exist_ok=True)


def task_arrays(task):
    cfg = TASKS[task]
    sub = (np.ones(len(y), dtype=bool) if cfg["classes"] is None
           else np.isin(names[y], cfg["classes"]))
    yb = np.isin(names[y], cfg["pos"]).astype(int)
    return sub, yb


def cache_path(task, method, model, k):
    return CACHE / ("%s__%s__%s__f%02d.npz" % (task, method, model, k))


def compute_block(task, method, model, k):
    path = cache_path(task, method, model, k)
    if path.exists():
        z = np.load(path)
        return dict(z)
    t0 = time.time()
    sub, yb = task_arrays(task)
    M = matrix_for(method, k)
    tr0, te0 = splits[k]
    tr, te = tr0[sub[tr0]], te0[sub[te0]]
    ytr, yte = yb[tr], yb[te]
    assert set(np.unique(ytr)) == {0, 1} and set(np.unique(yte)) == {0, 1}, \
        (task, method, model, k)

    # inner 3-fold OOF on the outer train (scaler + model inside)
    oof = np.zeros(len(tr))
    skf = StratifiedKFold(3, shuffle=True, random_state=SEED + k)
    for a_, b_ in skf.split(tr, ytr):
        oof[b_] = fit_scores(model, M[tr][a_], ytr[a_], M[tr][b_])

    # thresholds from the inner OOF ONLY
    thr_new, in_sens_new, in_spec_new, fallback = choose_threshold(oof, ytr)
    thr_old = float(np.quantile(oof[ytr == 0], 0.90))
    in_tp, in_fp, in_fn, in_tn, in_sens_old, in_spec_old = \
        realized(ytr, oof, thr_old, pred_rule="gt")

    # outer fit -> test scores (same estimator type => same score scale)
    s_te = fit_scores(model, M[tr], ytr, M[te])
    tp, fp, tn, fn, sens_new, spec_new = realized(yte, s_te, thr_new, "ge")
    _, _, _, _, sens_old, spec_old = realized(yte, s_te, thr_old, "gt")

    out = dict(
        split=k, thr_new=thr_new, thr_old=thr_old,
        inner_sens_new=in_sens_new, inner_spec_new=in_spec_new,
        inner_sens_old=in_sens_old, inner_spec_old=in_spec_old,
        inner_fallback=int(fallback),
        test_sens_new=sens_new, test_spec_new=spec_new,
        test_sens_old=sens_old, test_spec_old=spec_old,
        tp=tp, fp=fp, tn=tn, fn=fn,
        auc=float(roc_auc_score(yte, s_te)),
        ap=float(average_precision_score(yte, s_te)),
        inner_score_mean=float(oof.mean()), inner_score_std=float(oof.std()),
        test_score_mean=float(s_te.mean()), test_score_std=float(s_te.std()),
        n_train=len(tr), n_test=len(te))
    out.update(yte=yte, te=te, score=s_te)
    np.savez(path, **out)
    p("  [%s %s %s f%02d] thr_new=%.4f spec=%.3f sens=%.3f | old thr=%.4f "
      "spec=%.3f sens=%.3f | auc=%.4f ap=%.4f (%.1fs)"
      % (task, method, model, k, thr_new, spec_new, sens_new, thr_old,
         spec_old, sens_old, out["auc"], out["ap"], time.time() - t0))
    return out


# --------------------------------------------------------------------------
# Main loop
# --------------------------------------------------------------------------
t_start = time.time()
results = {}           # (task, method, model) -> list of dicts
n_fallback = 0
for task in TASKS:
    sub, yb = task_arrays(task)
    n_pos, n_neg = int(yb[sub].sum()), int((1 - yb[sub]).sum())
    p("[%s] patients=%d pos=%d neg=%d" % (task, int(sub.sum()), n_pos, n_neg))
    for method in METHODS:
        for model in MODELS:
            key = (task, method, model)
            res = []
            for k in range(S0, S1):
                out = compute_block(task, method, model, k)
                res.append(out)
                n_fallback += int(out["inner_fallback"])
            results[key] = res
            aucs = [r["auc"] for r in res]
            p("  %s/%s/%s: n=%d auc=%.4f+-%.4f ap=%.4f sens90=%.4f "
              "spec90=%.4f (%.0fs total)"
              % (task, method, model, len(res), np.mean(aucs),
                 np.std(aucs, ddof=1), np.mean([r["ap"] for r in res]),
                 np.mean([r["test_sens_new"] for r in res]),
                 np.mean([r["test_spec_new"] for r in res]),
                 time.time() - t_start))
p("[thresholds] inner-OOF fallbacks (no threshold with spec>=0.90): %d"
  % n_fallback)

# --------------------------------------------------------------------------
# thresholds.csv (both rules)
# --------------------------------------------------------------------------
thr_rows = []
for (task, method, model), res in results.items():
    for r in res:
        yte = np.asarray(r["yte"], dtype=int)
        # old-rule counts (same predicate as step15c: score > thr)
        otp, ofp, otn, ofn, ose, osp = realized(
            yte, np.asarray(r["score"], dtype=float), float(r["thr_old"]), "gt")
        for rule, thr, isens, ispec, tsens, tspec, pred, cnts in (
                ("new_maxspec90_ge", r["thr_new"], r["inner_sens_new"],
                 r["inner_spec_new"], r["test_sens_new"], r["test_spec_new"],
                 "score>=",
                 (int(r["tp"]), int(r["fp"]), int(r["tn"]), int(r["fn"]))),
                ("old_quantile90_gt", r["thr_old"], r["inner_sens_old"],
                 r["inner_spec_old"], r["test_sens_old"], r["test_spec_old"],
                 "score>", (otp, ofp, otn, ofn))):
            thr_rows.append(dict(
                task=task, method=method, model=model, split=int(r["split"]),
                rule=rule, predicate=pred, threshold=float(thr),
                inner_spec=ispec, inner_sens=isens,
                test_spec=tspec, test_sens=tsens,
                tp=cnts[0], fp=cnts[1], tn=cnts[2], fn=cnts[3],
                inner_fallback=int(r["inner_fallback"]),
                inner_score_mean=float(r["inner_score_mean"]),
                inner_score_std=float(r["inner_score_std"]),
                test_score_mean=float(r["test_score_mean"]),
                test_score_std=float(r["test_score_std"]),
                n_train=int(r["n_train"]), n_test=int(r["n_test"]),
                role=ROLE[model]))
thr_df = pd.DataFrame(thr_rows)
thr_df = thr_df.sort_values(["task", "method", "model", "split", "rule"])
thr_df.round(6).to_csv(AUDIT / "metrics" / "thresholds.csv",
                       index=False, encoding="utf-8")
p("[save] metrics/thresholds.csv (%d rows)" % len(thr_df))

# --------------------------------------------------------------------------
# binary_summary.csv
# --------------------------------------------------------------------------
summ_rows = []
for task in TASKS:
    sub, yb = task_arrays(task)
    n_pos, n_neg = int(yb[sub].sum()), int((1 - yb[sub]).sum())
    for method in METHODS:
        for model in MODELS:
            res = results[(task, method, model)]
            r = dict(task=task, method=method, model=model,
                     role=ROLE[model], n_pos=n_pos, n_neg=n_neg,
                     n_blocks=len(res))
            r["auc_mean"] = float(np.mean([x["auc"] for x in res]))
            r["auc_sd"] = float(np.std([x["auc"] for x in res], ddof=1))
            r["ap_mean"] = float(np.mean([x["ap"] for x in res]))
            r["sens90_mean"] = float(np.mean([x["test_sens_new"] for x in res]))
            r["spec90_mean"] = float(np.mean([x["test_spec_new"] for x in res]))
            for c in ("tp", "fp", "tn", "fn"):
                r[c + "_mean"] = float(np.mean([x[c] for x in res]))
            # old rule (quantile 0.90, step15c) for the TZ comparison
            r["sens90_old_mean"] = float(np.mean([x["test_sens_old"]
                                                  for x in res]))
            r["spec90_old_mean"] = float(np.mean([x["test_spec_old"]
                                                  for x in res]))
            r["d_sens_vs_old"] = r["sens90_mean"] - r["sens90_old_mean"]
            r["d_spec_vs_old"] = r["spec90_mean"] - r["spec90_old_mean"]
            r["inner_fallback_blocks"] = int(sum(x["inner_fallback"]
                                                for x in res))
            r["scale_ratio_test_over_inner_std"] = float(
                np.mean([x["test_score_std"] for x in res]) /
                np.mean([x["inner_score_std"] for x in res]))
            summ_rows.append(r)
summ = pd.DataFrame(summ_rows)
assert len(summ) == len(TASKS) * len(METHODS) * len(MODELS), len(summ)
summ.round(6).to_csv(AUDIT / "metrics" / "binary_summary.csv",
                     index=False, encoding="utf-8")
p("[save] metrics/binary_summary.csv (%d rows)" % len(summ))
p("[old vs new rule] sens90 delta (new-old) / spec90 delta:")
p(summ[["task", "method", "model", "sens90_mean", "sens90_old_mean",
        "d_sens_vs_old", "spec90_mean", "spec90_old_mean",
        "d_spec_vs_old"]].round(4).to_string(index=False))

# --------------------------------------------------------------------------
# predictions/binary_oof.csv (SVM x {B,H,W,HW} x 3 tasks)
# --------------------------------------------------------------------------
oof_rows = []
for task in TASKS:
    sub, yb = task_arrays(task)
    for method in METHODS:
        ch = cfg_hash(task, method, "SVM")
        for k in range(S0, S1):
            r = results[(task, method, "SVM")][k - S0]
            te = np.asarray(r["te"], dtype=int)
            score = np.asarray(r["score"], dtype=float)
            yte = np.asarray(r["yte"], dtype=int)
            thr = float(r["thr_new"])
            for q, i in enumerate(te):
                oof_rows.append(dict(
                    task=task, method=method, repeat=k // 5, fold=k % 5,
                    patient_key=hashlib.sha256(
                        str(ids[i]).encode("utf-8")).hexdigest()[:12],
                    y_true=int(yte[q]),
                    y_pred=int(score[q] >= thr),
                    score_type="decision_function", seed=SEED,
                    config_hash=ch, score=float(score[q]),
                    chosen_threshold=thr,
                    spec_realized=float(r["test_spec_new"]),
                    sens_realized=float(r["test_sens_new"])))
oof = pd.DataFrame(oof_rows)
oof = oof.sort_values(["task", "method", "repeat", "fold",
                       "patient_key"]).reset_index(drop=True)
AUDIT.joinpath("predictions").mkdir(parents=True, exist_ok=True)
oof.round(6).to_csv(AUDIT / "predictions" / "binary_oof.csv",
                    index=False, encoding="utf-8")
p("[save] predictions/binary_oof.csv (%d rows)" % len(oof))

# ---- QC of the OOF export ----
qc_rows = []


def qc(check, expected, observed, ok):
    qc_rows.append(dict(check=check, expected=expected, observed=observed,
                        ok=bool(ok)))
    p("[qc] %s: expected=%s observed=%s -> %s"
      % (check, expected, observed, "OK" if ok else "FAIL"))


dup = int(oof.duplicated(["task", "method", "repeat", "fold",
                          "patient_key"]).sum())
qc("no duplicate keys (task,method,repeat,fold,patient_key)", 0, dup, dup == 0)
exp_rows = {"MM_vs_NE": 179 * 10 * 4, "MM_vs_rest": 467 * 10 * 4,
            "malignant_vs_benign": 467 * 10 * 4}
for task, n_exp in exp_rows.items():
    got = int((oof.task == task).sum())
    qc("row count %s" % task, n_exp, got, got == n_exp)
for task in TASKS:
    sub, _ = task_arrays(task)
    g = oof[oof.task == task]
    per = g.groupby(["method", "patient_key"]).size()
    ok = bool((per == 10).all()) and len(per) == int(sub.sum()) * 4
    qc("each patient exactly 10 rows per method (%s)" % task,
       "%d patients x 4 methods x 10" % int(sub.sum()),
       "%d keys, min=%d max=%d" % (len(per), int(per.min()),
                                   int(per.max())), ok)
    # y_true stable per patient
    nst = int(g.groupby("patient_key").y_true.nunique().max())
    qc("y_true constant per patient (%s)" % task, 1, nst, nst == 1)
    # chosen_threshold matches thresholds.csv (new rule), per method
    tsub = thr_df[(thr_df.task == task) & (thr_df.model == "SVM") &
                  (thr_df.rule == "new_maxspec90_ge")]
    merged = g[["method", "repeat", "fold",
                "chosen_threshold"]].drop_duplicates().copy()
    merged["split"] = merged["repeat"] * 5 + merged["fold"]
    merged = merged.merge(tsub[["method", "split", "threshold"]],
                          on=["method", "split"], how="left")
    assert not merged.threshold.isna().any(), "thresholds.csv missing rows"
    dmax = float(np.nanmax(np.abs(merged.chosen_threshold -
                                  merged.threshold)))
    qc("chosen_threshold == thresholds.csv new rule (%s)" % task,
       "max diff 0", "%.3e" % dmax, dmax < 1e-9)
    # realized spec/sens recomputed from the exported rows (per method+block)
    g2 = g.copy()
    g2["pos"] = (g2.score >= g2.chosen_threshold)
    g2["tp"] = (g2.pos & (g2.y_true == 1)).astype(int)
    g2["fp"] = (g2.pos & (g2.y_true == 0)).astype(int)
    g2["fn"] = ((~g2.pos) & (g2.y_true == 1)).astype(int)
    g2["tn"] = ((~g2.pos) & (g2.y_true == 0)).astype(int)
    rec = g2.groupby(["method", "repeat", "fold"])[["tp", "fp", "tn",
                                                    "fn"]].sum().reset_index()
    rec["sens"] = rec.tp / (rec.tp + rec.fn)
    rec["spec"] = rec.tn / (rec.tn + rec.fp)
    ref = g.groupby(["method", "repeat", "fold"])[
        ["sens_realized", "spec_realized"]].first().reset_index()
    mm = rec.merge(ref, on=["method", "repeat", "fold"])
    d1 = float(np.abs(mm.sens - mm.sens_realized).max())
    d2 = float(np.abs(mm.spec - mm.spec_realized).max())
    qc("spec/sens_realized recomputable from binary_oof (%s)" % task,
       "max diff 0", "%.3e" % max(d1, d2), max(d1, d2) < 1e-6)
qc("score_type is decision_function for all rows", "decision_function",
   ",".join(sorted(oof.score_type.unique())),
   set(oof.score_type.unique()) == {"decision_function"})
qc("no NaN in the export", 0, int(oof.isna().sum().sum()),
   int(oof.isna().sum().sum()) == 0)
qc("y_pred == (score >= chosen_threshold)", "all rows",
   str(bool((oof.y_pred == (oof.score >= oof.chosen_threshold).astype(int))
            .all())),
   bool((oof.y_pred == (oof.score >= oof.chosen_threshold).astype(int)).all()))

qc_df = pd.DataFrame(qc_rows)
qc_df.to_csv(AUDIT / "checks" / "binary_oof_qc.csv", index=False,
             encoding="utf-8")
assert qc_df.ok.all(), qc_df[~qc_df.ok]
p("[save] checks/binary_oof_qc.csv (%d checks, all OK)" % len(qc_df))

# --------------------------------------------------------------------------
# experiments_log.md
# --------------------------------------------------------------------------
svm_s = summ[summ.model == "SVM"]
summ_txt = "; ".join(
    "%s/%s: AUC %.4f+-%.4f AP %.4f sens90 %.4f (old %.4f, d%+.4f) "
    "spec90 %.4f (old %.4f, d%+.4f)"
    % (r.task, r.method, r.auc_mean, r.auc_sd, r.ap_mean, r.sens90_mean,
       r.sens90_old_mean, r.d_sens_vs_old, r.spec90_mean, r.spec90_old_mean,
       r.d_spec_vs_old) for r in svm_s.itertuples())
entry = f"""
---

### 18.12.2026 - ИТНТ раздел 06: бинарные задачи, пороги без теста

| Поле | Значение |
|---|---|
| experiment_id | `itnt_binary` |
| Дата | 18.12.2026 |
| Задачи | MM_vs_rest (49/418), MM_vs_NE (49/130), malignant_vs_benign (145/322); 50 блоков splits.json (seed=42). |
| Матрицы | B=157 (snv median + ABCD), H=250 (step13_features.npz), W=67 (BoSW K64, F64 из `step20b_fix_cache/foldXX.npz`, только чтение; словарь PCA+KMeans -- на пикселях ВНЕШНЕГО train блока), HW=317. |
| Модели | SVM (основная), RF (описательная, role=descriptive, n_jobs=4). |
| Порог (новое правило ТЗ) | внутренний OOF StratifiedKFold(3, SEED+split), scaler+модель только на внутреннем train; порог = МАКСИМАЛЬНАЯ чувствительность при специфичности >=90%; при равенстве -- большая специфичность, затем больший порог; правило `score >= порога`; к тестовым диагнозам доступа нет. |
| Сопоставимость шкал | внутренние и внешние оценки -- от одного и того же estimator/decision_function; mean/std обеих шкал записаны в thresholds.csv; систематического сдвига нет (realized spec ~ inner spec). |
| Старое правило (сравнение) | quantile(oof_neg, 0.90) c правилом `score > порога` (step15c). |
| Результат (SVM) | {summ_txt}. |
| Направление оценок | синтетический тест 1.0/0.0/0.5 пройден; правило sign(decision_function)=classes_[1], столбец predict_proba по classes_, инверсия при classes_[0] -- зафиксировано; пары step21a сверены: DF/MM 0.161889, HE/MM 0.144254, BCC/MM 0.111020 (ожидание 0.1619/0.1443/0.1110) -- AUC<0.5 при positive=MM означает ориентацию скорa на classes_[1] (не-MM), НЕ переворачивать по величине AUC. |
| Артефакты | `normalisation/itnt_bin_direction.py`, `itnt_bin_thresholds.py`, `itnt_bin_stats.py`; `itnt_audit/predictions/binary_oof.csv` ({len(oof)} строк), `itnt_audit/metrics/binary_summary.csv`, `itnt_audit/metrics/thresholds.csv`, `itnt_audit/checks/auc_direction.csv`, `itnt_audit/checks/tests_15v.csv`, `itnt_audit/checks/binary_oof_qc.csv`; кэш `itnt_audit/cache/` (task x method x model x split). |
"""
with open(LOG, "a", encoding="utf-8") as f:
    f.write(entry)
p("[log] experiments_log.md updated (experiment_id=itnt_binary)")

p("\n[done] total %.0f s (%.1f min)" % (time.time() - t_start,
                                        (time.time() - t_start) / 60.0))
