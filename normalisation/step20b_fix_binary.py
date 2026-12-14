# -*- coding: utf-8 -*-
r"""Step 20b-fix binary: 3 binary tasks on the FIXED (no-padding) BoSW.

PLAN (section 6, "20b-binary - repeat after the fix")
-----------------------------------------------------
1. FIRST reproduce the SVM+H2 references of step15c (same protocol: outer
   blocks restricted to the task subset, StandardScaler fit on the outer
   train only, SVC rbf C=1 gamma=scale class_weight=balanced, scores =
   decision_function):
       MM vs rest : AUC 0.7837, AP 0.3449
       MM vs NE   : AUC 0.8195, AP 0.6458
   Tolerance +/-0.005 on both metrics; if either task fails -> STOP with a
   report (step20b_fix_binary_reproduction.csv) and do not continue.
2. Three tasks x 3 feature sets x 2 models:
       tasks:  MM_vs_rest (MM positive), MM_vs_NE (MM positive),
               malignant_vs_benign (MM/BCC/SCC positive)
       sets:   h2 (250), bosw_only (K+3, FIXED codebook),
               h2_bosw (250+K+3)
       models: SVM (primary, the Holm family) and RF (descriptive family).
   K in {16,32,64} is selected INSIDE the outer train by inner 3-fold CV,
   SEPARATELY FOR EACH TASK (never by the outer test). The dictionary is fit
   only on the task-train patients of the corresponding inner/outer train.
   K selection criterion (pre-declared): the mean inner out-of-fold AUC of
   SVM on h2_bosw (the primary candidate for the article); the same K is used
   for bosw_only and for RF, and the per-K inner AUC of every feature set is
   reported in step20b_fix_binary_k_inner.csv.
3. Metrics per block: oriented ROC AUC (positive class fixed by the task,
   AUC is never flipped), AP = average_precision_score (explicitly NOT the
   trapezoidal PR-AUC), sens90 with the threshold taken from the inner OOF
   scores of the NEGATIVE train patients (np.quantile(..., 0.90)) and the
   REALIZED spec on the outer test, sens95/spec95 and bacc (native decision
   rule) as DESCRIPTIVE.
4. Holm family for SVM = 3 tasks x 2 comparisons vs H2 (bosw_only,
   h2_bosw) x 3 metrics (AUC, AP, sens90) = 18 -> step20b_fix_binary_tests.csv.
   The identical 18 tests for RF are written with
   family="descriptive_rf_18" (separate, marked descriptive).
5. ROC and PR curves are saved as DATA (mean +/- sd over the 50 blocks on a
   fixed grid), plus CI of every paired difference and the per-block values
   in the folds file (paired differences are therefore recoverable).

Fit rules (protocol section 3): scaler, PCA, dictionary, model and the K
choice are fit ONLY inside the corresponding train; inner CV rebuilds the
whole trainable pipeline (PCA + KMeans + scaler + model) inside every inner
fold; patients never cross train/test.

Cache (restart-safe, results_step1/step20b_fix_binary_cache/):
  config.json                    version tag (links to step20b_fix_v1...)
  repro_{task}.csv               stage-1 reproduction of the SVM+H2 refs
  blk_{task}_fXX.npz             inner OOF scores (3 K x 2 fs x 2 models +
                                 h2 x 2 models), final test scores/preds,
                                 chosen K

Run from normalisation/:
  ..\venv\Scripts\python.exe -u step20b_fix_binary.py
  options: --splits 0:50 (default), --no-final,
           --stage repro,main,curves,log (default: all)
Prints are ASCII-only. RF uses n_jobs=4.

Outputs (results_step1/): step20b_fix_binary_reproduction.csv,
  step20b_fix_binary_folds.csv, step20b_fix_binary_summary.csv,
  step20b_fix_binary_k_inner.csv, step20b_fix_binary_tests.csv,
  step20b_fix_binary_oof.csv, step20b_fix_binary_roc.csv,
  step20b_fix_binary_pr.csv + one entry appended to experiments_log.md
  (experiment_id=step20b_fix_binary).
"""
import argparse
import hashlib
import json
import time
import warnings

import numpy as np
import pandas as pd
from scipy import stats as sps
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             precision_recall_curve, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from statsmodels.stats.multitest import multipletests

import step1_protocol as s1

warnings.filterwarnings("ignore")

ap = argparse.ArgumentParser()
ap.add_argument("--splits", default="0:50")
ap.add_argument("--no-final", action="store_true")
ap.add_argument("--stage", default="all")
a = ap.parse_args()
S0, S1 = map(int, a.splits.split(":"))
FULL = (S0, S1) == (0, 50) and not a.no_final
STAGES = [t.strip() for t in a.stage.split(",") if t.strip()]
SUF = "" if FULL else "_smoke"
N_BLOCKS = S1 - S0


def want(name):
    return "all" in STAGES or name in STAGES


OUT = s1.RESULTS_DIR
CACHE = OUT / "step20b_fix_binary_cache"
POOL_CACHE = OUT / "step20b_fix_cache"       # fixed pool from step20b_fix
LOG = OUT.parent.parent / "experiments_log.md"
SEED = s1.SEED
N_COMP = 10
PIX_MAX = 1000
K_LIST = (16, 32, 64)
FS_LIST = ("h2", "bosw_only", "h2_bosw")
MODELS = ("SVM", "RF")
MAIN_METRICS = ("auc", "ap", "sens90")
ALL_METRICS = ("auc", "ap", "sens90", "spec90", "sens95", "spec95", "bacc")
TASKS = {
    "MM_vs_rest": dict(pos=("MM",), classes=None),
    "MM_vs_NE": dict(pos=("MM",), classes=("MM", "NE")),
    "malignant_vs_benign": dict(pos=("MM", "BCC", "SCC"), classes=None),
}
# step15c_summary.csv (SVM + h2) - reproduction targets, tolerance 0.005
REFS = {
    "MM_vs_rest": dict(auc=0.7837, ap=0.3449),
    "MM_vs_NE": dict(auc=0.8195, ap=0.6458),
}
TOL = 0.005
CACHE_VERSION = "step20b_fix_binary_v1_no_padding"


def p(msg):
    print(str(msg).encode("ascii", "replace").decode("ascii"), flush=True)


t_start = time.time()
_stage_t = [t_start]


def stage(msg):
    now = time.time()
    p("[t+%.0fs, stage %.0fs] %s" % (now - t_start, now - _stage_t[0], msg))
    _stage_t[0] = now


def snv(S):
    return (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-12)


def cfg_hash(*parts):
    key = "|".join(str(x) for x in (CACHE_VERSION,) + parts)
    return hashlib.md5(key.encode("utf-8")).hexdigest()[:10]


def make_svm():
    return SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced",
               random_state=SEED)


def make_rf():
    return s1.make_models()["RF"][0]()


def model_score(m, mdl, Z):
    return mdl.decision_function(Z) if m == "SVM" else mdl.predict_proba(Z)[:, 1]


def fit_scores(m, Mtr, ytr, Mte):
    """Scaler + model fit on train only -> scores on Mte."""
    sc = StandardScaler().fit(Mtr)
    mdl = (make_svm() if m == "SVM" else make_rf()).fit(sc.transform(Mtr), ytr)
    return model_score(m, mdl, sc.transform(Mte))


# ------------------------------------------------------------------ data ---
CACHE.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)
cfg_path = CACHE / "config.json"
if cfg_path.exists():
    _c = json.load(open(cfg_path, encoding="utf-8"))
    assert _c.get("cache_version") == CACHE_VERSION, _c.get("cache_version")
    p("[cache] config.json cache_version=%s (unchanged)" % CACHE_VERSION)
else:
    json.dump(dict(cache_version=CACHE_VERSION,
                   script="step20b_fix_binary.py",
                   pool_cache_version="step20b_fix_v1_no_padding",
                   zero_padding=False, k_list=list(K_LIST),
                   feature_sets=list(FS_LIST), models=list(MODELS),
                   k_criterion="inner 3-fold OOF AUC of SVM on h2_bosw, "
                               "separately per task",
                   main_family="3 tasks x 2 vs h2 x 3 metrics = 18 (SVM)",
                   seed=SEED, splits="0:50", tolerance_reproduction=TOL),
              open(cfg_path, "w", encoding="utf-8"), indent=1,
              ensure_ascii=False)

ids, X, y, le = s1.load_all()
names = np.array(le.classes_)
assert len(ids) == 467
pid2idx = {str(v): i for i, v in enumerate(ids)}

hdr = pd.read_csv(s1.FEATURES_DIR / s1.DATASETS["Med+ABCD"],
                  sep=s1.CSV_SEP, nrows=0).columns
n_spec = sum(c.startswith("wl_") for c in hdr)
abcd = X["Med+ABCD"][:, n_spec:]
z13 = np.load(OUT / "step13_features.npz")
tmed, disp = z13["tmed"], z13["disp"]
H2 = np.hstack([snv(tmed), abcd, disp]).astype(np.float64)
assert H2.shape == (467, 250), H2.shape

# the FIXED pixel pool of step20b_fix (real pixels only, no padding)
zpool = np.load(POOL_CACHE / "pixel_pool_fix.npz")
POOL_X, POOL_C, POOL_O = zpool["X"], zpool["counts"], zpool["offsets"]
assert POOL_O[-1] == len(POOL_X) == int(POOL_C.sum())
assert int((np.abs(POOL_X).sum(1) == 0).sum()) == 1, \
    "the only zero row must be the 1 REAL constant spectrum"
p("[data] fixed pool %s (real pixels only) H2=%s" % (POOL_X.shape, H2.shape))

splits = s1.get_splits(y, OUT / "splits.json")
assert len(splits) == 50


def px(i):
    return POOL_X[POOL_O[i]:POOL_O[i + 1]]


def fit_fold(train_idx, Ks, km_seed, need_idx):
    """PCA(10) on REAL pixels of train_idx -> MiniBatchKMeans per K ->
    descriptors for need_idx only (fractions sum == 1, real pixels)."""
    Xtr = np.vstack([px(i) for i in train_idx])
    pca = PCA(n_components=N_COMP, random_state=SEED).fit(Xtr)
    Ztr = pca.transform(Xtr)
    Zpat = {i: pca.transform(px(i)) for i in need_idx}
    res = {}
    for K in Ks:
        km = MiniBatchKMeans(n_clusters=K, random_state=km_seed, n_init=10)
        km.fit(Ztr)
        C = km.cluster_centers_
        F = np.full((467, K + 3), np.nan, dtype=np.float64)
        for i in need_idx:
            Z = Zpat[i]
            d2 = ((Z[:, None, :] - C[None, :, :]) ** 2).sum(-1)
            lab = d2.argmin(1)
            d = np.sqrt(d2[np.arange(len(lab)), lab])
            f = np.bincount(lab, minlength=K).astype(float) / len(lab)
            assert abs(float(f.sum()) - 1.0) < 1e-9, (i, K, f.sum())
            nz = f > 0
            ent = float(-(f[nz] * np.log(f[nz])).sum())
            F[i] = np.concatenate([f, [ent, np.median(d),
                                       np.percentile(d, 90)]])
        res[K] = F
    return res


def task_arrays(task):
    cfg = TASKS[task]
    sub = (np.ones(len(y), dtype=bool) if cfg["classes"] is None
           else np.isin(names[y], cfg["classes"]))
    yb = np.isin(names[y], cfg["pos"]).astype(int)
    return sub, yb


def realized(yt, s, thr):
    pos = s > thr
    return float(pos[yt == 1].mean()), float((~pos)[yt == 0].mean())


# -------------------------------------------------- stage 1: reproduction ---
if want("repro"):
    rows = []
    for task in ("MM_vs_rest", "MM_vs_NE"):
        sub, yb = task_arrays(task)
        fp = CACHE / ("repro_%s.csv" % task)
        if FULL and fp.exists():
            df = pd.read_csv(fp)
            p("[repro] %s loaded from cache (%d blocks)" % (task, len(df)))
        else:
            rr = []
            for k in range(S0, S1):
                tr0, te0 = splits[k]
                tr, te = tr0[sub[tr0]], te0[sub[te0]]
                ytr, yte = yb[tr], yb[te]
                assert set(np.unique(ytr)) == {0, 1} and \
                    set(np.unique(yte)) == {0, 1}, (task, k)
                s_te = fit_scores("SVM", H2[tr], ytr, H2[te])
                rr.append(dict(split=k,
                               auc=roc_auc_score(yte, s_te),
                               ap=average_precision_score(yte, s_te),
                               n_train=len(tr), n_test=len(te)))
            df = pd.DataFrame(rr)
            if FULL:
                df.to_csv(fp, index=False)
        ref = REFS[task]
        d_auc = float(df.auc.mean() - ref["auc"])
        d_ap = float(df.ap.mean() - ref["ap"])
        ok = abs(d_auc) <= TOL and abs(d_ap) <= TOL
        rows.append(dict(task=task, ref_auc=ref["auc"], mine_auc=df.auc.mean(),
                         delta_auc=d_auc, ref_ap=ref["ap"],
                         mine_ap=df.ap.mean(), delta_ap=d_ap,
                         tol=TOL, passed=bool(ok)))
        p("[repro] %s SVM+H2: AUC %.4f (ref %.4f, d=%+.4f) AP %.4f "
          "(ref %.4f, d=%+.4f) -> %s"
          % (task, df.auc.mean(), ref["auc"], d_auc, df.ap.mean(), ref["ap"],
             d_ap, "OK" if ok else "FAIL"))
    rep = pd.DataFrame(rows)
    rep.round(6).to_csv(OUT / ("step20b_fix_binary_reproduction%s.csv" % SUF),
                        index=False)
    if not rep.passed.all() and FULL:
        p("[repro] STOP: SVM+H2 reproduction failed (tolerance +/-%.3f). "
          "See step20b_fix_binary_reproduction.csv." % TOL)
        stage("reproduction FAILED - stopped")
        raise SystemExit(1)
    if not rep.passed.all():
        p("[repro] smoke block range (%d:%d): reproduction NOT enforced, "
          "full 0:50 run must pass the tolerance" % (S0, S1))
    else:
        p("[repro] both references reproduced within +/-%.3f -> continuing"
          % TOL)
    stage("reproduction")

# ---------------------------------------------------------- stage 2: main ---
def matrices(F):
    return {"h2": H2, "bosw_only": F,
            "h2_bosw": np.hstack([H2, F])}


def compute_block(task, k):
    """Inner OOF (3 K x 2 BoSW fs x 2 models + h2 x 2 models) + outer test
    scores of the chosen K. Cache: blk_{task}_fXX.npz."""
    path = CACHE / ("blk_%s_f%02d.npz" % (task, k))
    if path.exists():
        z = np.load(path)
        p("[blk] %s split %02d loaded from cache (K*=%d)"
          % (task, k, int(z["chosen_K"])))
        return dict(z)
    t0 = time.time()
    sub, yb = task_arrays(task)
    tr0, te0 = splits[k]
    tr, te = tr0[sub[tr0]], te0[sub[te0]]
    ytr, yte = yb[tr], yb[te]
    assert set(np.unique(ytr)) == {0, 1} and set(np.unique(yte)) == {0, 1}, \
        (task, k)
    n_tr, n_te = len(tr), len(te)

    # ---- inner 3-fold: whole pipeline refit inside every inner fold ----
    # SVM inner OOF is computed for EVERY K (K-selection criterion);
    # RF inner OOF is computed only for the CHOSED K afterwards (thresholds),
    # which needs the per-fold descriptors -> kept in memory (small).
    oof_h2 = {m: np.zeros(n_tr) for m in MODELS}
    oof_K = {K: {fs: {m: np.zeros(n_tr) for m in MODELS}
                 for fs in FS_LIST if fs != "h2"} for K in K_LIST}
    inner_auc = {K: {fs: np.nan for fs in FS_LIST if fs != "h2"}
                 for K in K_LIST}
    inner_F = {K: [] for K in K_LIST}
    inner_folds = []
    skf = StratifiedKFold(3, shuffle=True, random_state=SEED + k)
    for a_pos, b_pos in skf.split(tr, ytr):
        itrain, ival = tr[a_pos], tr[b_pos]
        yitr, yival = yb[itrain], yb[ival]
        for m in MODELS:                       # h2: no PCA/dictionary
            oof_h2[m][b_pos] = fit_scores(m, H2[itrain], yitr, H2[ival])
        # dictionary/PCA fit ONLY on the inner-train patients of the task
        res = fit_fold(itrain, K_LIST, SEED + k, need_idx=list(tr))
        for K in K_LIST:
            inner_F[K].append(res[K])
            M = np.hstack([H2, res[K]])
            oof_K[K]["h2_bosw"]["SVM"][b_pos] = fit_scores(
                "SVM", M[itrain], yitr, M[ival])
            oof_K[K]["bosw_only"]["SVM"][b_pos] = fit_scores(
                "SVM", res[K][itrain], yitr, res[K][ival])
        inner_folds.append((itrain, ival, yitr, b_pos))
    for K in K_LIST:
        for fs in ("bosw_only", "h2_bosw"):
            inner_auc[K][fs] = roc_auc_score(ytr, oof_K[K][fs]["SVM"])
    # PRE-DECLARED criterion: inner OOF AUC of SVM on h2_bosw
    chosen_K = max(K_LIST, key=lambda K: inner_auc[K]["h2_bosw"])
    p("[blk] %s split %02d inner AUC (SVM, h2_bosw): %s -> K*=%d"
      % (task, k, {K: round(inner_auc[K]["h2_bosw"], 4) for K in K_LIST},
         chosen_K))
    # RF inner OOF (for the sens90/sens95 thresholds) at the chosen K only
    for fi, (itrain, ival, yitr, b_pos) in enumerate(inner_folds):
        for fs, M in (("bosw_only", inner_F[chosen_K][fi]),
                      ("h2_bosw", np.hstack([H2, inner_F[chosen_K][fi]]))):
            oof_K[chosen_K][fs]["RF"][b_pos] = fit_scores(
                "RF", M[itrain], yitr, M[ival])

    # ---- outer fit with the chosen K, all 3 feature sets, both models ----
    sub_idx = np.where(sub)[0]
    res = fit_fold(tr, (chosen_K,), SEED + k, need_idx=list(sub_idx))
    F = res[chosen_K]
    out = dict(chosen_K=chosen_K, n_train=n_tr, n_te=n_te)
    for fs, M in matrices(F).items():
        for m in MODELS:
            oof = oof_h2[m] if fs == "h2" else oof_K[chosen_K][fs][m]
            sc = StandardScaler().fit(M[tr])
            mdl = (make_svm() if m == "SVM" else make_rf()).fit(
                sc.transform(M[tr]), ytr)
            s_te = model_score(m, mdl, sc.transform(M[te]))
            pred = mdl.predict(sc.transform(M[te]))
            out["oof_%s_%s" % (fs, m)] = oof
            out["te_%s_%s" % (fs, m)] = s_te
            out["pred_%s_%s" % (fs, m)] = pred
    out["te_idx"] = te
    out["ytr"] = ytr
    out["yte"] = yte
    for K in K_LIST:                       # inner AUCs (K-selection audit)
        for fs in ("bosw_only", "h2_bosw"):
            out["inner_auc_%d_%s" % (K, fs)] = inner_auc[K][fs]
    np.savez(path, **out)
    p("[blk] %s split %02d done in %.0fs (n_train=%d n_test=%d K*=%d)"
      % (task, k, time.time() - t0, n_tr, n_te, chosen_K))
    return out


FOLD_ROWS, OOF_ROWS, KINNER_ROWS = [], [], []
if want("main"):
    for task in TASKS:
        sub, yb = task_arrays(task)
        n_tr = float(np.mean([int(sub[tr].sum()) for tr, _ in splits]))
        n_te = float(np.mean([int(sub[te].sum()) for _, te in splits]))
        p("[%s] patients=%d pos=%d neg=%d n_train=%.1f n_test=%.1f"
          % (task, int(sub.sum()), int(yb[sub].sum()),
             int((1 - yb[sub]).sum()), n_tr, n_te))
        for k in range(S0, S1):
            out = compute_block(task, k)
            tr0, te0 = splits[k]
            tr, te = tr0[sub[tr0]], te0[sub[te0]]
            ytr, yte = out["ytr"], out["yte"]
            assert len(te) == len(out["te_idx"]) == out["n_te"]
            for fs in FS_LIST:
                for m in MODELS:
                    oof = out["oof_%s_%s" % (fs, m)]
                    s_te = out["te_%s_%s" % (fs, m)]
                    pred = out["pred_%s_%s" % (fs, m)]
                    thr90 = float(np.quantile(oof[ytr == 0], 0.90))
                    thr95 = float(np.quantile(oof[ytr == 0], 0.95))
                    se90, sp90 = realized(yte, s_te, thr90)
                    se95, sp95 = realized(yte, s_te, thr95)
                    FOLD_ROWS.append(dict(
                        task=task, feature_set=fs, model=m, split=k,
                        K=int(out["chosen_K"]), auc=roc_auc_score(yte, s_te),
                        ap=average_precision_score(yte, s_te),
                        sens90=se90, spec90=sp90, sens95=se95, spec95=sp95,
                        bacc=balanced_accuracy_score(yte, pred),
                        n_train=len(tr), n_test=len(te)))
                    chash = cfg_hash(task, fs, m)
                    for q, i in enumerate(out["te_idx"]):
                        OOF_ROWS.append(dict(
                            experiment_id="step20b_fix_binary",
                            dataset_version="features_v1_pixels_no_padding",
                            task=task, feature_set=fs, model=m,
                            split_id=k, patient_id=str(ids[i]),
                            true_binary=int(yte[q]), score=float(s_te[q]),
                            pred=int(pred[q]), K=int(out["chosen_K"]),
                            seed=SEED, config_hash=chash))
        p("  [%s] all %d blocks done (%d fold rows total)"
          % (task, N_BLOCKS, len(FOLD_ROWS)))
        # per-block inner AUC of every K (audit of the K-selection criterion)
        for k in range(S0, S1):
            out = compute_block(task, k)
            for K in K_LIST:
                KINNER_ROWS.append(dict(
                    task=task, split=k, K=K, model="SVM",
                    criterion="inner OOF AUC of h2_bosw",
                    inner_auc_h2_bosw=float(out["inner_auc_%d_h2_bosw" % K]),
                    inner_auc_bosw_only=float(
                        out["inner_auc_%d_bosw_only" % K]),
                    chosen=bool(K == int(out["chosen_K"]))))
    stage("main binary run")

    folds = pd.DataFrame(FOLD_ROWS)
    assert len(folds) == len(TASKS) * len(FS_LIST) * len(MODELS) * N_BLOCKS, \
        len(folds)
    folds.round(6).to_csv(OUT / ("step20b_fix_binary_folds%s.csv" % SUF),
                          index=False)
    p("[save] step20b_fix_binary_folds.csv (%d rows)" % len(folds))

    oof = pd.DataFrame(OOF_ROWS)
    assert not oof.duplicated(["task", "feature_set", "model", "split_id",
                               "patient_id"]).any(), "duplicate OOF keys"
    for task in TASKS:
        sub, _ = task_arrays(task)
        g = oof[oof.task == task]
        sizes = [len(splits[b][1][sub[splits[b][1]]]) for b in range(S0, S1)]
        cov = g.groupby(["feature_set", "model", "split_id"]).patient_id\
            .nunique()
        assert len(cov) == len(FS_LIST) * len(MODELS) * N_BLOCKS
        for (fs_, m_, sid), n in cov.items():
            assert n == sizes[sid - S0], (task, fs_, m_, sid, n)
        if FULL:
            per = g[(g.feature_set == "h2") &
                    (g.model == "SVM")].groupby("patient_id").size()
            assert len(per) == int(sub.sum()) and (per == 10).all(), \
                per.value_counts().to_dict()
    if FULL:
        oof.round(6).to_csv(OUT / "step20b_fix_binary_oof.csv", index=False)
        p("[save] step20b_fix_binary_oof.csv (%d rows, coverage OK)"
          % len(oof))
    else:
        p("[smoke] OOF checks passed (%d rows), not written" % len(oof))

    # ---- summary ----
    summ_rows = []
    for (task, fs, m), g in folds.groupby(["task", "feature_set", "model"],
                                          sort=False):
        row = dict(task=task, feature_set=fs, model=m, n_blocks=len(g),
                   K_mode=int(g.K.mode().iloc[0]),
                   K_mean=round(float(g.K.mean()), 3))
        for met in ALL_METRICS:
            row[met + "_mean"] = g[met].mean()
            row[met + "_std"] = g[met].std(ddof=1)
        piv = folds[folds.task == task].pivot_table(
            index="split", columns=["feature_set", "model"], values=ALL_METRICS)
        for met in ALL_METRICS:
            row["d_%s_vs_h2" % met] = float(
                (piv[met][(fs, m)] - piv[met][("h2", m)]).mean())
        summ_rows.append(row)
    summ = pd.DataFrame(summ_rows)
    summ.round(6).to_csv(OUT / ("step20b_fix_binary_summary%s.csv" % SUF),
                         index=False)
    p("\n[summary] mean over %d blocks" % N_BLOCKS)
    p(summ[["task", "feature_set", "model", "K_mode", "auc_mean", "ap_mean",
            "sens90_mean", "spec90_mean", "bacc_mean", "d_auc_vs_h2",
            "d_ap_vs_h2", "d_sens90_vs_h2"]].round(4).to_string(index=False))

    # ---- Holm families: 3 tasks x 2 comparisons x 3 metrics = 18 ----
    test_rows = []
    for m in MODELS:
        family = ("step20b_fix_binary_3x2x3=18" if m == "SVM"
                  else "descriptive_rf_18")
        for task in TASKS:
            gb = folds[(folds.task == task) & (folds.model == m)]
            n_tr_t = float(gb.groupby("split").n_train.first().mean())
            n_te_t = float(gb.groupby("split").n_test.first().mean())
            piv = gb.pivot_table(index="split", columns="feature_set",
                                 values=list(MAIN_METRICS))
            for fs in ("bosw_only", "h2_bosw"):
                for met in MAIN_METRICS:
                    va = piv[met][fs].values
                    vb = piv[met]["h2"].values
                    assert len(va) == N_BLOCKS, (task, fs, met, len(va))
                    d = va - vb
                    dm, tt, pv = s1.corrected_ttest(va, vb, n_tr_t, n_te_t)
                    se = np.sqrt((1.0 / len(d) + n_te_t / n_tr_t) *
                                 d.var(ddof=1))
                    tcrit = sps.t.ppf(0.975, len(d) - 1)
                    test_rows.append(dict(
                        family=family, model=m, task=task, fs=fs,
                        a_label=fs, b_label="h2", metric=met,
                        a_mean=float(va.mean()), b_mean=float(vb.mean()),
                        delta=dm, t=tt, p=pv,
                        ci95_low=dm - tcrit * se, ci95_high=dm + tcrit * se,
                        n_train=n_tr_t, n_test=n_te_t))
        fam_rows = [r for r in test_rows if r["family"] == family]
        assert len(fam_rows) == 18, (family, len(fam_rows))
        idx = [i for i, r in enumerate(test_rows) if r["family"] == family]
        holm = multipletests([r["p"] for r in fam_rows], method="holm")[1]
        for i, ph in zip(idx, holm):
            test_rows[i]["p_holm"] = ph
    tests = pd.DataFrame(test_rows)
    assert len(tests) == 36, len(tests)
    tests.round(6).to_csv(OUT / ("step20b_fix_binary_tests%s.csv" % SUF),
                          index=False)
    svm_t = tests[tests.family == "step20b_fix_binary_3x2x3=18"]
    n_sig = int((svm_t.p_holm < 0.05).sum())
    p("\n[tests] Holm family 'step20b_fix_binary_3x2x3=18' (SVM): %d/18 "
      "significant (p_holm<0.05); RF = separate descriptive family (18)"
      % n_sig)
    cols = ["task", "fs", "metric", "a_mean", "b_mean", "delta", "t", "p",
            "p_holm", "ci95_low", "ci95_high"]
    p(svm_t.sort_values("p_holm")[cols].round(4).to_string(index=False))
    rf_t = tests[tests.family == "descriptive_rf_18"]
    p("[tests] RF descriptive family: %d/18 significant (p_holm<0.05)"
      % int((rf_t.p_holm < 0.05).sum()))
    p(rf_t.sort_values("p_holm")[cols].round(4).to_string(index=False))

    # ---- inner K selection table (criterion audit) ----
    kin = pd.DataFrame(KINNER_ROWS)
    assert len(kin) == len(TASKS) * N_BLOCKS * len(K_LIST), len(kin)
    kin.round(6).to_csv(OUT / ("step20b_fix_binary_k_inner%s.csv" % SUF),
                        index=False)
    kin_sum = kin.groupby(["task", "K"]).agg(
        inner_auc_h2_bosw_mean=("inner_auc_h2_bosw", "mean"),
        inner_auc_bosw_only_mean=("inner_auc_bosw_only", "mean"),
        n_chosen=("chosen", "sum")).reset_index()
    p("[save] step20b_fix_binary_k_inner.csv (%d rows)" % len(kin))
    p("[inner] per-task inner AUC by K (criterion = h2_bosw) and chosen "
      "counts:")
    p(kin_sum.round(4).to_string(index=False))
    stage("summary + tests + k_inner")

# ---------------------------------------------------- stage 3: curves ------
if want("curves") and FULL:
    oof = pd.read_csv(OUT / "step20b_fix_binary_oof.csv")
    roc_rows, pr_rows = [], []
    grid_fpr = np.linspace(0, 1, 101)
    grid_rec = np.linspace(0, 1, 101)
    for (task, fs, m), g in oof.groupby(["task", "feature_set", "model"]):
        tprs, precs = [], []
        for sid, gb in g.groupby("split_id"):
            yt = gb.true_binary.values
            sc = gb.score.values
            if yt.min() == yt.max():
                continue
            fpr, tpr, _ = roc_curve(yt, sc)
            tprs.append(np.interp(grid_fpr, fpr, tpr))
            rec, prec, _ = precision_recall_curve(yt, sc)
            # precision_recall_curve returns recall descending
            precs.append(np.interp(grid_rec, rec[::-1], prec[::-1]))
        T, P = np.array(tprs), np.array(precs)
        for i, v in enumerate(grid_fpr):
            roc_rows.append(dict(task=task, feature_set=fs, model=m,
                                 fpr=float(v), tpr_mean=float(T[:, i].mean()),
                                 tpr_std=float(T[:, i].std(ddof=1)),
                                 n_blocks=len(T)))
        for i, v in enumerate(grid_rec):
            pr_rows.append(dict(task=task, feature_set=fs, model=m,
                                recall=float(v),
                                precision_mean=float(P[:, i].mean()),
                                precision_std=float(P[:, i].std(ddof=1)),
                                n_blocks=len(P)))
    pd.DataFrame(roc_rows).round(6).to_csv(
        OUT / "step20b_fix_binary_roc.csv", index=False)
    pd.DataFrame(pr_rows).round(6).to_csv(
        OUT / "step20b_fix_binary_pr.csv", index=False)
    p("[save] step20b_fix_binary_roc.csv (%d rows), step20b_fix_binary_pr.csv"
      % len(roc_rows))
    stage("ROC/PR curve data")

# ------------------------------------------------------- stage 4: log ------
if want("log") and FULL:
    summ = pd.read_csv(OUT / "step20b_fix_binary_summary.csv")
    tests = pd.read_csv(OUT / "step20b_fix_binary_tests.csv")
    rep = pd.read_csv(OUT / "step20b_fix_binary_reproduction.csv")
    kin = pd.read_csv(OUT / "step20b_fix_binary_k_inner.csv")
    n_fold_rows = len(pd.read_csv(OUT / "step20b_fix_binary_folds.csv"))
    svm_t = tests[tests.family == "step20b_fix_binary_3x2x3=18"]
    n_sig = int((svm_t.p_holm < 0.05).sum())
    sig_txt = "; ".join("%s %s %s d=%+.4f p_holm=%.3g"
                        % (r.task, r.fs, r.metric, r.delta, r.p_holm)
                        for r in svm_t[svm_t.p_holm < 0.05].itertuples()) \
        or "none"
    rep_txt = "; ".join("%s AUC %.4f (ref %.4f) AP %.4f (ref %.4f)"
                        % (r.task, r.mine_auc, r.ref_auc, r.mine_ap, r.ref_ap)
                        for r in rep.itertuples())
    summ_txt = "; ".join(
        "%s/%s: AUC %.4f (d%+.4f) AP %.4f (d%+.4f) sens90 %.4f (d%+.4f)"
        % (r.task, r.feature_set, r.auc_mean, r.d_auc_vs_h2, r.ap_mean,
           r.d_ap_vs_h2, r.sens90_mean, r.d_sens90_vs_h2)
        for r in summ[summ.model == "SVM"].itertuples())
    ch_txt = "; ".join(
        "%s: %s" % (t, {int(K): int(g.chosen.sum())
                        for K, g in gg.groupby("K")})
        for t, gg in kin.groupby("task"))
    entry = f"""
---

### 14.12.2026 - Шаг 20б-fix (binary): 3 бинарные задачи на исправленном BoSW

| Поле | Значение |
|---|---|
| experiment_id | `step20b_fix_binary` |
| Дата | 14.12.2026 |
| Воспроизведение эталонов | SVM+H2 до основного прогона: {rep_txt}; допуск +/−0.005 -> {'ПРОЙДЕН' if rep.passed.all() else 'НЕ ПРОЙДЕН'}. |
| Данные | 467 пациентов, 50 блоков splits.json (seed=42); словарь/PCA только на train пациентов соответствующей задачи, пул - исправленный (0 искусственных спектров, step20b_fix_cache); scaler только на train; K {16,32,64} подбирался во ВНУТРЕННЕЙ 3-fold CV отдельно для каждой задачи (критерий: inner OOF AUC SVM на h2_bosw), пересборка PCA/KMeans внутри каждого inner fold: {ch_txt}. |
| Метрики | ориентированная ROC AUC (положительный класс MM/MM/malignant, без переворота), AP=average_precision (явно, не трапецеидальная PR-AUC), sens90 с порогом из внутренних OOF и фактической spec; bacc/sens95 - описательно. |
| Результат (SVM) | {summ_txt}. |
| Семейство 18 (SVM) | 3 задачи x 2 сравнения с H2 x 3 метрики (AUC, AP, sens90): значимых {n_sig}/18 (p_holm<0.05): {sig_txt}. RF - отдельное описательное семейство 18 (family=`descriptive_rf_18`). |
| Ограничения | K выбирался на тех же 50 блоках во внутренней CV (внешний тест не участвовал); повторная CV - не независимая валидация; прежний прирост H2+BoSW K64 (+0,0102/+0,0094 AUC) НЕ переносится в статью без подтверждения на исправленных признаках. |
| Артефакты | `normalisation/step20b_fix_binary.py`; `results_step1/step20b_fix_binary_reproduction.csv`, `step20b_fix_binary_folds.csv` ({n_fold_rows} строк), `step20b_fix_binary_summary.csv`, `step20b_fix_binary_k_inner.csv`, `step20b_fix_binary_tests.csv` (36 = 18 + 18), `step20b_fix_binary_oof.csv`, `step20b_fix_binary_roc.csv`, `step20b_fix_binary_pr.csv`; кэш `results_step1/step20b_fix_binary_cache/`; лог `step20b_fix_binary_run.log`. |
"""
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(entry)
    p("[log] experiments_log.md updated (experiment_id=step20b_fix_binary)")
    stage("log")

p("\n[done] total %.0fs (%.1f min)" % (time.time() - t_start,
                                       (time.time() - t_start) / 60))
