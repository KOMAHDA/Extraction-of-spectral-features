r"""
Step 15c (plan 15, item 3): 3 binary tasks x 2 feature sets x 3 models x 50 blocks.

Tasks:
  MM_vs_rest          - MM (positive) vs all other classes, all 467 patients;
  MM_vs_NE            - subset task: ONLY MM and NE patients, MM positive
                        (outer blocks are restricted to this subset, the blocks
                        themselves are not rebuilt);
  malignant_vs_benign - MM/BCC/SCC (positive) vs DF/PP/HE/SK/NE, all 467 patients.

Feature sets (built exactly like run_experiment.py / stepfix_b_sens.py):
  base = snv(151 wl from features_median_abcde.csv) + 6 ABCD = 157 features;
  h2   = snv(tmed) + 6 ABCD + disp  (results_step1\step13_features.npz) = 250;
  row order of both matrices = order of s1.load_all() (checked by shape asserts).

Protocol (copied from stepfix_b_sens.py lines 51-62 - that file is NOT modified):
  - scaler and model are fit on the OUTER train only;
  - inner StratifiedKFold(3, shuffle=True, random_state=SEED + split) on the
    outer train -> inner OOF scores;
  - threshold for sens@90/95 = np.quantile(inner OOF scores of the NEGATIVE
    train patients, spec); the achieved sens and the REALIZED spec are then
    measured on the outer test (no test data is used to pick a threshold);
  - XGBoost scale_pos_weight = (n_train - n_pos) / n_pos computed from the
    outer train only (stepfix_b_sens.py line 27);
  - StandardScaler fit on the outer train only.

Metrics per block: roc_auc, pr_auc (average_precision_score on the test part),
sens90/spec90, sens95/spec95 (thresholds from inner OOF), bacc.

bacc DEFINITION (documented as required): balanced accuracy at the model's
NATIVE decision rule, i.e. model.predict() - SVM = sign(decision_function)
(threshold 0 on the score, equivalent to 0.5 of a Platt probability), RF and
XGBoost = argmax of predict_proba (probability threshold 0.5). The inner-OOF
90/95% thresholds are NOT used for bacc.

score = decision_function (SVM) or predict_proba[:, 1] (RF/XGB) - the column
        the sensitivity thresholds are applied to;
prob  = predict_proba[:, 1] for RF/XGB, NaN for SVM: SVC runs WITHOUT
        probability=True to stay directly comparable with the stepfixB/step5
        protocol of report v9 section 7; decision_function is monotone in the
        Platt probability, so auc / pr_auc / sens / spec are unaffected.
        For calibrated SVM probabilities use run_experiment.py --model SVM;
pred  = model.predict() (native rule, see bacc);
seed  = s1.SEED (protocol seed; the inner OOF seed is SEED + split_id).

Outputs (results_step1\, encoding utf-8):
  step15c_folds.csv    task, feature_set, model, split, auc, pr_auc,
                       sens90, spec90, sens95, spec95, bacc            (900 rows)
  step15c_summary.csv  mean +/- sd over the 50 blocks per task/fs/model
                       (+ mean achieved spec90 / spec95);
  step15c_tests.csv    family="h2_vs_base": 3 tasks x 3 metrics (auc, sens90,
                         pr_auc) = 9 paired corrected t-tests (Nadeau-Benjio);
                         each metric is averaged over the 3 models WITHIN a
                         block, so there is one test per task x metric;
                         p_holm computed over those 9;
                       family="models_descriptive" (auxiliary, NOT part of the
                         main family): 3 model pairs x 3 metrics x 3 tasks = 27
                         tests on H2 only, p_holm over those 27;
  step15c_oof.csv      long-format outer-test predictions:
                       task, feature_set, model, split_id, patient_id,
                       true_binary, score, prob, pred, seed.

Cross-check vs report v9 section 7 (stepfixB, SNV+ABCD, same 50 blocks):
  base AUC reference  MM_vs_rest 0.671/0.689/0.714 (SVM/RF/XGB),
                      malignant_vs_benign 0.751/0.747/0.743;
  a deviation larger than 0.05 in either direction is printed as WARN.

Run from normalisation/:   ..\venv\Scripts\python.exe step15c_binary.py
Smoke test (3 blocks only, writes *_smoke.csv):
                           set STEP15C_SMOKE=1
Prints are ASCII-only.
"""
import os
import time
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             roc_auc_score)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests

import step1_protocol as s1

SEED = s1.SEED
MODELS = ("SVM", "RF", "XGBoost_balanced")
FEATURE_SETS = ("base", "h2")
METRICS = ("auc", "pr_auc", "sens90")
TASKS = {
    "MM_vs_rest": dict(pos=("MM",), classes=None),
    "MM_vs_NE": dict(pos=("MM",), classes=("MM", "NE")),
    "malignant_vs_benign": dict(pos=("MM", "BCC", "SCC"), classes=None),
}
# report v9, section 7 (stepfixB on SNV+ABCD, 50 blocks) - reference AUC
REF_AUC = {
    ("MM_vs_rest", "SVM"): 0.671,
    ("MM_vs_rest", "RF"): 0.689,
    ("MM_vs_rest", "XGBoost_balanced"): 0.714,
    ("malignant_vs_benign", "SVM"): 0.751,
    ("malignant_vs_benign", "RF"): 0.747,
    ("malignant_vs_benign", "XGBoost_balanced"): 0.743,
}
FOLD_COLS = ["task", "feature_set", "model", "split", "auc", "pr_auc",
             "sens90", "spec90", "sens95", "spec95", "bacc"]
OOF_COLS = ["task", "feature_set", "model", "split_id", "patient_id",
            "true_binary", "score", "prob", "pred", "seed"]
TEST_COLS = ["family", "task", "metric", "model", "pair", "a_label", "b_label",
             "a_mean", "b_mean", "delta", "t", "p", "p_holm"]


def p(msg):
    print(str(msg).encode("ascii", "replace").decode("ascii"), flush=True)


def snv(S):
    return (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-12)


def make(m, spw):
    """Model factory; hyper-parameters identical to stepfix_b_sens.py."""
    if m == "SVM":
        return s1.make_models()["SVM"][0]()
    if m == "RF":
        return s1.make_models()["RF"][0]()
    from xgboost import XGBClassifier
    return XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=5,
                         subsample=0.8, colsample_bytree=0.8,
                         scale_pos_weight=spw, eval_metric="logloss",
                         random_state=SEED, n_jobs=4)


def score(m, mod, Z):
    return mod.decision_function(Z) if m == "SVM" else mod.predict_proba(Z)[:, 1]


def fit_scores(m, Xtr, ytr, Xte):
    """Scaler + model on train only -> (scores on Xte, fitted model, scaler)."""
    sc = StandardScaler().fit(Xtr)
    spw = (len(ytr) - ytr.sum()) / ytr.sum()      # train only, stepfix line 27
    mod = make(m, spw).fit(sc.transform(Xtr), ytr)
    return score(m, mod, sc.transform(Xte)), mod, sc


def realized(yt, s, thr):
    pos = s > thr
    return pos[yt == 1].mean(), (~pos)[yt == 0].mean()


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
np.random.seed(SEED)
ids, X, y, le = s1.load_all()
names = np.array(le.classes_)
splits = s1.get_splits(y, s1.RESULTS_DIR / "splits.json")
SMOKE = os.environ.get("STEP15C_SMOKE") == "1"
SUFFIX = "_smoke" if SMOKE else ""
blocks = splits[:3] if SMOKE else splits

hdr = pd.read_csv(s1.FEATURES_DIR / s1.DATASETS["Med+ABCD"], sep=s1.CSV_SEP,
                  nrows=0).columns
n_spec = sum(c.startswith("wl_") for c in hdr)
Xm = X["Med+ABCD"]
base = np.hstack([snv(Xm[:, :n_spec]), Xm[:, n_spec:]])
with np.load(s1.RESULTS_DIR / "step13_features.npz") as z:
    tmed, disp = z["tmed"], z["disp"]
h2 = np.hstack([snv(tmed), Xm[:, n_spec:], disp])
FEATS = {"base": base, "h2": h2}
assert base.shape == (467, 157), base.shape
assert h2.shape == (467, 250), h2.shape
p("base=%s h2=%s blocks=%d%s" % (base.shape, h2.shape, len(blocks),
                                 " (SMOKE)" if SMOKE else ""))


def subset_mask(task):
    """Patient mask of a task (all patients, or only the listed classes)."""
    cls = TASKS[task]["classes"]
    return np.ones(len(y), dtype=bool) if cls is None else np.isin(names[y], cls)


# --------------------------------------------------------------------------
# Main loop
# --------------------------------------------------------------------------
fold_rows, oof_rows = [], []
t0 = time.time()
for task, cfg in TASKS.items():
    sub = subset_mask(task)
    yb = np.isin(names[y], cfg["pos"]).astype(int)
    # per-task mean sizes (for the corrected t-test)
    n_tr = float(np.mean([int(sub[tr].sum()) for tr, _ in blocks]))
    n_te = float(np.mean([int(sub[te].sum()) for _, te in blocks]))
    p("[%s] patients=%d pos=%d neg=%d n_train=%.1f n_test=%.1f"
      % (task, int(sub.sum()), int(yb[sub].sum()),
         int((1 - yb[sub]).sum()), n_tr, n_te))
    for fs in FEATURE_SETS:
        M = FEATS[fs]
        for m in MODELS:
            for k, (tr0, te0) in enumerate(blocks):
                tr = tr0[sub[tr0]]
                te = te0[sub[te0]]
                ytr, yte = yb[tr], yb[te]
                assert set(np.unique(ytr)) == {0, 1}, (task, k, "train classes")
                assert set(np.unique(yte)) == {0, 1}, (task, k, "test classes")

                # --- inner 3-fold OOF on the train part (thresholds) ---
                oof = np.zeros(len(tr))
                skf = StratifiedKFold(3, shuffle=True, random_state=SEED + k)
                for a, b in skf.split(tr, ytr):
                    oof[b] = fit_scores(m, M[tr][a], ytr[a], M[tr][b])[0]

                # --- outer fit: train -> test ---
                s_te, mod, sc = fit_scores(m, M[tr], ytr, M[te])
                pred = mod.predict(sc.transform(M[te]))

                r = dict(task=task, feature_set=fs, model=m, split=k,
                         auc=roc_auc_score(yte, s_te),
                         pr_auc=average_precision_score(yte, s_te),
                         bacc=balanced_accuracy_score(yte, pred))
                for sp in (0.90, 0.95):
                    thr = np.quantile(oof[ytr == 0], sp)
                    se, spc = realized(yte, s_te, thr)
                    r["sens%d" % int(sp * 100)] = se
                    r["spec%d" % int(sp * 100)] = spc
                fold_rows.append(r)

                for q, i in enumerate(te):
                    oof_rows.append(dict(
                        task=task, feature_set=fs, model=m, split_id=k,
                        patient_id=str(ids[i]), true_binary=int(yte[q]),
                        score=float(s_te[q]),
                        prob=(np.nan if m == "SVM" else float(s_te[q])),
                        pred=int(pred[q]), seed=SEED))
            p("  %s / %s / %s: auc=%.4f pr_auc=%.4f sens90=%.4f spec90=%.4f "
              "bacc=%.4f (%.0fs)"
              % (task, fs, m,
                 np.mean([r["auc"] for r in fold_rows if r["task"] == task
                          and r["feature_set"] == fs and r["model"] == m]),
                 np.mean([r["pr_auc"] for r in fold_rows if r["task"] == task
                          and r["feature_set"] == fs and r["model"] == m]),
                 np.mean([r["sens90"] for r in fold_rows if r["task"] == task
                          and r["feature_set"] == fs and r["model"] == m]),
                 np.mean([r["spec90"] for r in fold_rows if r["task"] == task
                          and r["feature_set"] == fs and r["model"] == m]),
                 np.mean([r["bacc"] for r in fold_rows if r["task"] == task
                          and r["feature_set"] == fs and r["model"] == m]),
                 time.time() - t0))

folds = pd.DataFrame(fold_rows, columns=FOLD_COLS)
assert len(folds) == 3 * 2 * 3 * len(blocks), len(folds)
_stage = time.time()


def stage(msg):
    """Elapsed since the end of the model loop + time of the previous stage."""
    global _stage
    now = time.time()
    p("  [loop+%.0fs, stage %.1fs] %s" % (now - t0, now - _stage, msg))
    _stage = now


folds.round(6).to_csv(s1.RESULTS_DIR / ("step15c_folds%s.csv" % SUFFIX),
                      index=False, encoding="utf-8")
stage("folds csv")

oof = pd.DataFrame(oof_rows, columns=OOF_COLS)
oof = oof.sort_values(["task", "feature_set", "model", "split_id",
                       "patient_id"]).reset_index(drop=True)
oof.round(6).to_csv(s1.RESULTS_DIR / ("step15c_oof%s.csv" % SUFFIX),
                    index=False, encoding="utf-8")
p("folds rows=%d oof rows=%d" % (len(folds), len(oof)))
stage("oof csv")

# --------------------------------------------------------------------------
# Summary: mean +/- sd over 50 blocks + mean achieved spec
# --------------------------------------------------------------------------
summ_rows = []
for (task, fs, m), g in folds.groupby(["task", "feature_set", "model"],
                                       sort=False):
    r = dict(task=task, feature_set=fs, model=m, n_blocks=len(g))
    for met in ("auc", "pr_auc", "sens90", "spec90", "sens95", "spec95",
                "bacc"):
        r[met + "_mean"] = g[met].mean()
        r[met + "_std"] = g[met].std(ddof=1)
    summ_rows.append(r)
summ = pd.DataFrame(summ_rows)
summ.round(4).to_csv(s1.RESULTS_DIR / ("step15c_summary%s.csv" % SUFFIX),
                     index=False, encoding="utf-8")
stage("summary csv")

# --------------------------------------------------------------------------
# Paired tests (corrected t-test on the 50 blocks)
# --------------------------------------------------------------------------
# mean per-task train/test sizes of the restricted blocks (corrected t-test)
NTR, NTE = {}, {}
for task in TASKS:
    mask = subset_mask(task)
    NTR[task] = float(np.mean([int(mask[tr].sum()) for tr, _ in blocks]))
    NTE[task] = float(np.mean([int(mask[te].sum()) for _, te in blocks]))


def pair(va, vb, ntr, nte):
    """Paired corrected (Nadeau-Benjio) t-test on the 50 aligned blocks."""
    d, t, pv = s1.corrected_ttest(np.asarray(va), np.asarray(vb), ntr, nte)
    return dict(a_mean=np.mean(va), b_mean=np.mean(vb), delta=d, t=t, p=pv)


test_rows = []
# family 1 (main): H2 vs base, 3 tasks x 3 metrics = 9 tests.
# The metric is averaged over the 3 models WITHIN each block, so there is
# exactly one paired test per (task, metric) and the Holm family is 9.
for task in TASKS:
    gb = folds[folds.task == task]
    for met in METRICS:
        piv = gb.pivot_table(index="split", columns="feature_set", values=met)
        assert list(piv.columns) == ["base", "h2"], piv.columns
        va, vb = piv["h2"].values, piv["base"].values
        assert len(va) == len(blocks)
        test_rows.append(dict(
            family="h2_vs_base", task=task, metric=met,
            model="(mean over 3 models)", pair="",
            a_label="h2", b_label="base",
            **pair(va, vb, NTR[task], NTE[task])))
main = pd.DataFrame(test_rows)
main["p_holm"] = multipletests(main.p, method="holm")[1]
assert len(main) == 9, len(main)

# family 2 (auxiliary, descriptive): model pairs inside H2, 27 tests
test2 = []
for task in TASKS:
    g = folds[(folds.task == task) & (folds.feature_set == "h2")]
    for m1, m2 in combinations(MODELS, 2):
        a = g[g.model == m1].sort_values("split")
        b = g[g.model == m2].sort_values("split")
        assert (a.split.values == b.split.values).all()
        for met in METRICS:
            test2.append(dict(
                family="models_descriptive", task=task, metric=met, model="",
                pair="%s_vs_%s" % (m1, m2), a_label=m1, b_label=m2,
                **pair(a[met].values, b[met].values, NTR[task], NTE[task])))
aux = pd.DataFrame(test2)
aux["p_holm"] = multipletests(aux.p, method="holm")[1]
assert len(aux) == 27, len(aux)

tests = pd.concat([main, aux], ignore_index=True)[TEST_COLS]
tests.round(6).to_csv(s1.RESULTS_DIR / ("step15c_tests%s.csv" % SUFFIX),
                      index=False, encoding="utf-8")
p("tests rows=%d (9 main + 27 descriptive)" % len(tests))
stage("tests csv")
p("main family after Holm:")
p(main.round(4).to_string(index=False))

# --------------------------------------------------------------------------
# Cross-check vs report v9 section 7 (stepfixB, SNV+ABCD)
# --------------------------------------------------------------------------
p("XCHECK base AUC vs report v9 sec.7 (stepfixB):")
for (task, m), ref in sorted(REF_AUC.items()):
    mine = float(folds[(folds.task == task) & (folds.model == m)
                       & (folds.feature_set == "base")]["auc"].mean())
    d = mine - ref
    flag = "OK" if abs(d) <= 0.05 else "WARN outside +/-0.05"
    p("  %-20s %-17s mine=%.4f ref=%.4f delta=%+.4f  %s"
      % (task, m, mine, ref, d, flag))

p("summary (mean over blocks):")
p(summ.round(4).to_string(index=False))
stage("xcheck + prints")
p("DONE step15c: step15c_*%s.csv in %s (%.0fs, %d blocks)"
  % (SUFFIX, str(s1.RESULTS_DIR), time.time() - t0, len(blocks)))
