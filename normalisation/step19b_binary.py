# -*- coding: utf-8 -*-
r"""Step 19b binary: additional binary check of the step-19 features.

PLAN (section 6, subsection "19b" of the TZ, read verbatim):
  "19b (after ITNT, if needed): H2+SAM raw/SNV and H2+individual PCA in
   MM/NE and MM/rest, SVM/RF; 2 tasks x 3 variants x 2 models x 3 metrics
   = 36 comparisons. With no signal - stop expanding manual features."

1. FIRST reproduce the SVM+H2 references of step15c/step20b (same protocol:
   outer blocks restricted to the task subset, StandardScaler fit on the
   outer train only, SVC rbf C=1 gamma=scale class_weight=balanced,
   scores = decision_function):
       MM vs rest : AUC 0.7837, AP 0.3449
       MM vs NE   : AUC 0.8195, AP 0.6458
   Tolerance +/-0.005 on both metrics; if either task fails -> STOP with a
   report (step19b_reproduction.csv) and do not continue.
2. Two tasks x 4 feature variants x 2 models:
       tasks:   MM_vs_rest (467 patients, MM positive),
                MM_vs_NE (179 patients, MM positive)
       variants: h2 (250, control), h2_braw = H2 + SAM raw (253),
                 h2_bsnv = H2 + SAM snv (253), h2_d = H2 + individual
                 PCA (D, 17 -> 267). "SAM" = spectral angles = B_raw/B_snv,
                 "individual PCA" = D - exactly the TZ wording; features
                 come from results_step1/step19_features.npz (row order =
                 load_all).
       models:  SVM (protocol) and RF (protocol, n_jobs=4).
   Blocks: the50 splits of splits.json restricted to the task subset
   (class composition checked per block -> NA+count if a block lacks a
   class).
3. Metrics per block: oriented ROC AUC (positive class fixed by the task,
   never flipped), AP = average_precision_score (explicitly NOT the
   trapezoidal PR-AUC), sens90 with the threshold taken from the inner
   3-fold OOF scores of the NEGATIVE train patients
   (np.quantile(..., 0.90)) and the REALIZED spec on the outer test;
   sens95/spec95 and bacc (native decision rule) as DESCRIPTIVE.
4. ONE Holm family "step19b_v36" = 2 tasks x 3 comparisons vs H2 (braw,
   bsnv, d) x 2 models x 3 metrics (AUC, AP, sens90) = 36 ->
   step19b_tests.csv with FULL precision p (never rounded).
5. TZ rule (verbatim): "With no signal - stop expanding manual features."
   Fixed in the conclusions: a null result here closes the manual-feature
   expansion line (no further hand-crafted statistics are added).

Fit rules: scaler and model fit ONLY inside the corresponding train;
inner CV rebuilds the whole trainable pipeline (scaler + model) inside
every inner fold; patients never cross train/test.

Cache (restart-safe, results_step1/step19b_binary_cache/):
  config.json          version tag
  repro_{task}.csv     stage-1 reproduction of the SVM+H2 refs
  blk_{task}_fXX.npz   inner OOF scores (4 variants x 2 models), final
                       test scores/preds

Run from normalisation/:
  ..\venv\Scripts\python.exe -u step19b_binary.py
  options: --splits 0:50 (default), --no-final,
           --stage repro,main,log (default: all)
Prints are ASCII-only. RF uses n_jobs=4.

Outputs (results_step1/): step19b_reproduction.csv, step19b_folds.csv,
  step19b_summary.csv, step19b_tests.csv, step19b_oof.csv + one entry
  appended to experiments_log.md (experiment_id=step19b).
"""
import argparse
import hashlib
import json
import time
import warnings

import numpy as np
import pandas as pd
from scipy import stats as sps
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             roc_auc_score)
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
CACHE = OUT / "step19b_binary_cache"
LOG = OUT.parent.parent / "experiments_log.md"
SEED = s1.SEED
MODELS = ("SVM", "RF")
VARIANTS = ("h2", "h2_braw", "h2_bsnv", "h2_d")
COMPARISONS = ("h2_braw", "h2_bsnv", "h2_d")   # each vs h2
MAIN_METRICS = ("auc", "ap", "sens90")
ALL_METRICS = ("auc", "ap", "sens90", "spec90", "sens95", "spec95", "bacc")
TASKS = {
    "MM_vs_rest": dict(pos=("MM",), classes=None, n_pat=467),
    "MM_vs_NE": dict(pos=("MM",), classes=("MM", "NE"), n_pat=179),
}
# step15c/step20b references (SVM + h2) - reproduction targets, tol 0.005
REFS = {
    "MM_vs_rest": dict(auc=0.7837, ap=0.3449),
    "MM_vs_NE": dict(auc=0.8195, ap=0.6458),
}
TOL = 0.005
FAMILY = "step19b_v36"
CACHE_VERSION = "step19b_binary_v1"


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
    # protocol RF (step1_protocol.make_models) with n_jobs pinned to 4
    return RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                  random_state=SEED, n_jobs=4)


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
                   script="step19b_binary.py",
                   features="results_step1/step19_features.npz (A,B_raw,"
                            "B_snv,C,D) + H2 from step13_features.npz",
                   variants=list(VARIANTS), models=list(MODELS),
                   tasks=list(TASKS),
                   main_family="2 tasks x 3 vs h2 x 2 models x 3 metrics "
                               "= 36 (single Holm family step19b_v36)",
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

z19 = np.load(OUT / "step19_features.npz")
B_raw, B_snv, D = z19["B_raw"], z19["B_snv"], z19["D"]
for nm, M in (("B_raw", B_raw), ("B_snv", B_snv), ("D", D)):
    assert M.shape[0] == 467, (nm, M.shape)
    assert np.isfinite(M).all(), nm
MAT = {
    "h2": H2,
    "h2_braw": np.hstack([H2, B_raw]),
    "h2_bsnv": np.hstack([H2, B_snv]),
    "h2_d": np.hstack([H2, D]),
}
p("[data] H2=%s + B_raw%s B_snv%s D%s -> %s"
  % (H2.shape, B_raw.shape, B_snv.shape, D.shape,
     {k: v.shape for k, v in MAT.items()}))

splits = s1.get_splits(y, OUT / "splits.json")
assert len(splits) == 50


def task_arrays(task):
    cfg = TASKS[task]
    sub = (np.ones(len(y), dtype=bool) if cfg["classes"] is None
           else np.isin(names[y], cfg["classes"]))
    yb = np.isin(names[y], cfg["pos"]).astype(int)
    assert int(sub.sum()) == cfg["n_pat"], (task, int(sub.sum()))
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
    rep.round(6).to_csv(OUT / ("step19b_reproduction%s.csv" % SUF),
                        index=False)
    if not rep.passed.all() and FULL:
        p("[repro] STOP: SVM+H2 reproduction failed (tolerance +/-%.3f). "
          "See step19b_reproduction.csv." % TOL)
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
def compute_block(task, k):
    """Inner 3-fold OOF (4 variants x 2 models, for the sens90 threshold)
    + outer test scores/preds. Cache: blk_{task}_fXX.npz."""
    path = CACHE / ("blk_%s_f%02d.npz" % (task, k))
    if path.exists():
        z = np.load(path)
        p("[blk] %s split %02d loaded from cache" % (task, k))
        return dict(z)
    t0 = time.time()
    sub, yb = task_arrays(task)
    tr0, te0 = splits[k]
    tr, te = tr0[sub[tr0]], te0[sub[te0]]
    ytr, yte = yb[tr], yb[te]
    assert set(np.unique(ytr)) == {0, 1} and set(np.unique(yte)) == {0, 1}, \
        (task, k)
    n_tr, n_te = len(tr), len(te)

    oof = {v: {m: np.zeros(n_tr) for m in MODELS} for v in VARIANTS}
    skf = StratifiedKFold(3, shuffle=True, random_state=SEED + k)
    for a_pos, b_pos in skf.split(tr, ytr):
        itrain, ival = tr[a_pos], tr[b_pos]
        yitr = yb[itrain]
        for v in VARIANTS:
            M = MAT[v]
            for m in MODELS:
                oof[v][m][b_pos] = fit_scores(m, M[itrain], yitr, M[ival])

    out = dict(n_train=n_tr, n_te=n_te)
    for v in VARIANTS:
        M = MAT[v]
        sc = StandardScaler().fit(M[tr])
        for m in MODELS:
            mdl = (make_svm() if m == "SVM" else make_rf()).fit(
                sc.transform(M[tr]), ytr)
            Zte = sc.transform(M[te])
            out["oof_%s_%s" % (v, m)] = oof[v][m]
            out["te_%s_%s" % (v, m)] = model_score(m, mdl, Zte)
            out["pred_%s_%s" % (v, m)] = mdl.predict(Zte)
    out["te_idx"] = te
    out["ytr"] = ytr
    out["yte"] = yte
    np.savez(path, **out)
    p("[blk] %s split %02d done in %.0fs (n_train=%d n_test=%d)"
      % (task, k, time.time() - t0, n_tr, n_te))
    return out


FOLD_ROWS, OOF_ROWS = [], []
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
            for v in VARIANTS:
                for m in MODELS:
                    oof = out["oof_%s_%s" % (v, m)]
                    s_te = out["te_%s_%s" % (v, m)]
                    pred = out["pred_%s_%s" % (v, m)]
                    thr90 = float(np.quantile(oof[ytr == 0], 0.90))
                    thr95 = float(np.quantile(oof[ytr == 0], 0.95))
                    se90, sp90 = realized(yte, s_te, thr90)
                    se95, sp95 = realized(yte, s_te, thr95)
                    FOLD_ROWS.append(dict(
                        task=task, variant=v, model=m, split=k,
                        auc=roc_auc_score(yte, s_te),
                        ap=average_precision_score(yte, s_te),
                        sens90=se90, spec90=sp90, sens95=se95, spec95=sp95,
                        bacc=balanced_accuracy_score(yte, pred),
                        n_train=len(tr), n_test=len(te)))
                    chash = cfg_hash(task, v, m)
                    for q, i in enumerate(out["te_idx"]):
                        OOF_ROWS.append(dict(
                            experiment_id="step19b",
                            dataset_version="features_v1_step19",
                            task=task, variant=v, model=m,
                            split_id=k, patient_id=str(ids[i]),
                            true_binary=int(yte[q]), score=float(s_te[q]),
                            pred=int(pred[q]),
                            seed=SEED, config_hash=chash))
        p("  [%s] all %d blocks done (%d fold rows total)"
          % (task, N_BLOCKS, len(FOLD_ROWS)))
    stage("main binary run")

    folds = pd.DataFrame(FOLD_ROWS)
    assert len(folds) == len(TASKS) * len(VARIANTS) * len(MODELS) * N_BLOCKS, \
        len(folds)
    folds.round(6).to_csv(OUT / ("step19b_folds%s.csv" % SUF), index=False)
    p("[save] step19b_folds.csv (%d rows)" % len(folds))

    oof = pd.DataFrame(OOF_ROWS)
    assert not oof.duplicated(["task", "variant", "model", "split_id",
                               "patient_id"]).any(), "duplicate OOF keys"
    for task in TASKS:
        sub, _ = task_arrays(task)
        sizes = [len(splits[b][1][sub[splits[b][1]]]) for b in range(S0, S1)]
        g = oof[oof.task == task]
        cov = g.groupby(["variant", "model", "split_id"]).patient_id\
            .nunique()
        assert len(cov) == len(VARIANTS) * len(MODELS) * N_BLOCKS
        for (v_, m_, sid), n in cov.items():
            assert n == sizes[sid - S0], (task, v_, m_, sid, n)
        per = g.groupby(["variant", "model", "patient_id"]).size()
        if FULL:
            assert (per == 10).all(), per.value_counts().to_dict()
    if FULL:
        oof.round(6).to_csv(OUT / "step19b_oof.csv", index=False)
        p("[save] step19b_oof.csv (%d rows, coverage OK)" % len(oof))
    else:
        p("[smoke] OOF checks passed (%d rows), not written" % len(oof))

    # ---- summary ----
    summ_rows = []
    for (task, v, m), g in folds.groupby(["task", "variant", "model"],
                                          sort=False):
        row = dict(task=task, variant=v, model=m, n_blocks=len(g))
        for met in ALL_METRICS:
            row[met + "_mean"] = g[met].mean()
            row[met + "_std"] = g[met].std(ddof=1)
        piv = folds[folds.task == task].pivot_table(
            index="split", columns=["variant", "model"], values=ALL_METRICS)
        for met in ALL_METRICS:
            row["d_%s_vs_h2" % met] = float(
                (piv[met][(v, m)] - piv[met][("h2", m)]).mean())
        summ_rows.append(row)
    summ = pd.DataFrame(summ_rows)
    summ.round(6).to_csv(OUT / ("step19b_summary%s.csv" % SUF), index=False)
    p("\n[summary] mean over %d blocks" % N_BLOCKS)
    p(summ[["task", "variant", "model", "auc_mean", "ap_mean",
            "sens90_mean", "spec90_mean", "bacc_mean", "d_auc_vs_h2",
            "d_ap_vs_h2", "d_sens90_vs_h2"]].round(4).to_string(index=False))

    # ---- ONE Holm family: 2 tasks x 3 comparisons x 2 models x 3 metrics --
    test_rows = []
    for task in TASKS:
        gb = folds[folds.task == task]
        n_tr_t = float(gb.groupby("split").n_train.first().mean())
        n_te_t = float(gb.groupby("split").n_test.first().mean())
        for m in MODELS:
            gbm = gb[gb.model == m]
            piv = gbm.pivot_table(index="split", columns="variant",
                                  values=list(MAIN_METRICS))
            for v in COMPARISONS:
                for met in MAIN_METRICS:
                    va = piv[met][v].values
                    vb = piv[met]["h2"].values
                    assert len(va) == N_BLOCKS, (task, v, met, len(va))
                    d = va - vb
                    dm, tt, pv = s1.corrected_ttest(va, vb, n_tr_t, n_te_t)
                    se = np.sqrt((1.0 / len(d) + n_te_t / n_tr_t) *
                                 d.var(ddof=1))
                    tcrit = sps.t.ppf(0.975, len(d) - 1)
                    test_rows.append(dict(
                        family=FAMILY, model=m, task=task, fs=v,
                        a_label=v, b_label="h2", metric=met,
                        a_mean=float(va.mean()), b_mean=float(vb.mean()),
                        delta=dm, t=tt, p=pv,
                        ci95_low=dm - tcrit * se, ci95_high=dm + tcrit * se,
                        n_train=n_tr_t, n_test=n_te_t))
    assert len(test_rows) == 36, len(test_rows)
    holm = multipletests([r["p"] for r in test_rows], method="holm")[1]
    for r, ph in zip(test_rows, holm):
        r["p_holm"] = ph
    tests = pd.DataFrame(test_rows)
    assert len(tests) == 36, len(tests)
    # full precision p: NO rounding on write
    tests.to_csv(OUT / ("step19b_tests%s.csv" % SUF), index=False)
    n_sig = int((tests.p_holm < 0.05).sum())
    p("\n[tests] Holm family '%s': %d/36 significant (p_holm<0.05)"
      % (FAMILY, n_sig))
    cols = ["task", "model", "fs", "metric", "a_mean", "b_mean", "delta",
            "t", "p", "p_holm", "ci95_low", "ci95_high"]
    p(tests.sort_values("p_holm")[cols].round(4).to_string(index=False))
    stage("summary + tests")

# ------------------------------------------------------- stage 3: log ------
if want("log") and FULL:
    summ = pd.read_csv(OUT / "step19b_summary.csv")
    tests = pd.read_csv(OUT / "step19b_tests.csv")
    rep = pd.read_csv(OUT / "step19b_reproduction.csv")
    n_fold_rows = len(pd.read_csv(OUT / "step19b_folds.csv"))
    n_sig = int((tests.p_holm < 0.05).sum())
    sig_txt = "; ".join("%s %s %s %s d=%+.4f p_holm=%.3g"
                        % (r.task, r.model, r.fs, r.metric, r.delta,
                           r.p_holm)
                        for r in tests[tests.p_holm < 0.05].itertuples()) \
        or "none"
    rep_txt = "; ".join("%s AUC %.4f (ref %.4f) AP %.4f (ref %.4f)"
                        % (r.task, r.mine_auc, r.ref_auc, r.mine_ap, r.ref_ap)
                        for r in rep.itertuples())
    summ_txt = "; ".join(
        "%s/%s/%s: AUC %.4f (d%+.4f) AP %.4f (d%+.4f) sens90 %.4f (d%+.4f)"
        % (r.task, r.variant, r.model, r.auc_mean, r.d_auc_vs_h2, r.ap_mean,
           r.d_ap_vs_h2, r.sens90_mean, r.d_sens90_vs_h2)
        for r in summ.itertuples())
    entry = f"""
---

### 16.12.2026 - Шаг 19б (binary): SAM raw/SNV и индивидуальная PCA в MM/rest и MM/NE

| Поле | Значение |
|---|---|
| experiment_id | `step19b` |
| Дата | 16.12.2026 |
| Воспроизведение эталонов | SVM+H2 до основного прогона: {rep_txt}; допуск +/−0.005 -> {'ПРОЙДЕН' if rep.passed.all() else 'НЕ ПРОЙДЕН'}. |
| Данные | 467 пациентов (MM/rest) и 179 (MM/NE), 50 блоков splits.json (seed=42) с ремапом подмножеств; состав классов в каждом блоке проверялся (NA+count при отсутствии класса); признаки: H2 (250, контроль), H2+B_raw (SAM raw, 253), H2+B_snv (SAM snv, 253), H2+D (индивидуальная PCA, 17 -> 267) из `step19_features.npz`; scaler только на train. |
| Метрики | ориентированная ROC AUC (положительный класс MM, без переворота), AP=average_precision (явно, не трапецеидальная PR-AUC), sens90 с порогом из внутренних 3-fold OOF (квантиль 0,90 по негативам train) и фактической spec; bacc/sens95 - описательно. |
| Результат | {summ_txt}. |
| Семейство 36 | 2 задачи × 3 сравнения с H2 (B_raw, B_snv, D) × 2 модели × 3 метрики (AUC, AP, sens90), один Holm family=`step19b_v36`: значимых {n_sig}/36 (p_holm<0.05): {sig_txt}. |
| Правило ТЗ | «При отсутствии сигнала прекратить расширять ручные признаки» — если семейство 36 не даёт устойчивого выигрыша, линия ручных статистических признаков закрывается, дальнейшее расширение не производится. |
| Артефакты | `normalisation/step19b_binary.py`; `results_step1/step19b_reproduction.csv`, `step19b_folds.csv` ({n_fold_rows} строк), `step19b_summary.csv`, `step19b_tests.csv` (36), `step19b_oof.csv`; кэш `results_step1/step19b_binary_cache/`; лог `step19b_binary_run.log`. |
"""
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(entry)
    p("[log] experiments_log.md updated (experiment_id=step19b)")
    stage("log")

p("\n[done] total %.0fs (%.1f min)" % (time.time() - t_start,
                                       (time.time() - t_start) / 60))
