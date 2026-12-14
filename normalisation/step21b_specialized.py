r"""
Step 21b (plan section 6, "21b. Specialized multiclass classification").

All models use the SAME protocol features H2 (250 cols, step13_features.npz
-> snv(tmed) + ABCD + disp), the SAME outer splits (splits.json, 50 blocks,
seed=42), StandardScaler fit ONLY on the outer train part (or on the train
subset the model is fit on - never on test), RF n_jobs=4.

Configs (the WHOLE 8-class system is evaluated, not only the branches):
  flat_rf     control = step15a RF+H2 (bacc 0.3343). Per-block metrics and
              OOF predictions are READ from the existing step15a_folds.csv
              / step15a_oof.csv - nothing is refit; this IS the control.
  flat_svm    control = step15a SVM+H2 (bacc 0.3062), same source.
  ovr_rf      8 one-vs-rest binary RFs on the outer train part; native
              predict_proba[:, 1]; P(c|x) renormalized to sum 1; argmax.
  ovr_svm     8 one-vs-rest Platt-calibrated SVMs:
              CalibratedClassifierCV(SVC, method="sigmoid", cv=3) fit
              STRICTLY inside the outer train part (the test part is never
              seen by the calibration); p_c renormalized; argmax.
  ovo_rf      28 pairwise binary RFs on the train subset of the pair
              (scaler fit on that subset, as in step21a).
  ovo_svm     28 pairwise Platt-calibrated SVMs (calibration inside the
              train subset only). CHOSEN over decision_function>0: the
              calibrated probabilities are also required by the tie rule.
  hierarchy   soft hierarchy, structure PREDECLARED (medical, fixed by the
              plan - NOT learned from any confusion matrix; the plan's
              "build the hierarchy from the matrix inside train" is NOT
              done on purpose and is recorded as such):
              level 1: binary RF malignant {MM,BCC,SCC} vs benign
                       {DF,PP,HE,SK,NE} on the outer train part;
              level 2: RF on the malignant train subset (3 classes) and RF
                       on the benign train subset (5 classes), each with
                       its own scaler fit on that train subset;
              P(c|x) = P(g|x) * P(c|g,x); the product is renormalized and
              sum_c P(c|x) = 1 is asserted (< 1e-9).

VOTING RULE for ovo (fixed in advance, implemented as stated):
  - each of the 28 classifiers votes for the class with the HIGHER
    probability for that patient; an exact tie (p = 0.5) is voted to the
    alphabetically smaller class (smaller index; classes are sorted);
  - the prediction is the class with the MAXIMUM number of votes;
  - TIE among classes with the same maximum vote count -> the class with
    the LARGER sum of pairwise probabilities over the 7 pairs containing
    it; residual tie -> alphabetically smaller class;
  - OOF "proba" of ovo = (sum of pairwise probabilities of the class over
    its 7 pairs) / 28; it sums to 1 and is used for reporting and the tie
    rule only, NOT as the decision rule (the decision rule is the vote).

Plan protocol:
  - SCREENING on blocks 0-14 (all 5 new configs + 2 controls): per-block
    acc / bacc / f1-macro / per-class recall. Promising = delta bacc
    >= +0.005 vs flat RF on the SAME 15 blocks (plan threshold).
  - Promising configs (max 3) are then run on ALL 50 blocks.
  - FINAL family (50 blocks): (passing configs, max 3) x 3 metrics
    (acc, bacc, f1) vs flat RF -> s1.corrected_ttest (Nadeau-Benjio),
    Holm correction over the whole family. The 15-block screening is
    DESCRIPTIVE only (fixed in advance; recorded in step21b_tests.csv
    with p = NA).

Outputs (results_step1\, new files only, prefix step21b_):
  step21b_folds.csv        config, split, phase, acc, bacc, f1,
                           recall_<8 classes>, n_test;
  step21b_summary.csv      config, phase, n_blocks, means/std, delta vs
                           flat RF, screen_pass, per-class recall means;
  step21b_oof.csv          experiment_id=step21b, split_id, patient_id,
                           true/pred class, p_<8 classes>, config, phase;
  step21b_tests.csv        final family (corrected t + Holm) + screening
                           rows marked descriptive (p = NA);
  step21b_confusion_<config>.csv  8x8 confusion summed over the 50 blocks
                           for every config with 50-block results;
                           configs stopped at screening get
                           step21b_confusion_<config>_screen15.csv
                           (labelled; only promising configs are run on
                           all 50 blocks);
  step21b_run.log          (captured by the shell).
  Cache: results_step1\step21b_cache\<config>\blockXXX.npz (resumable).

Run from normalisation/:   ..\venv\Scripts\python.exe step21b_specialized.py
Smoke test (2 blocks, *_smoke.csv, cache step21b_cache_smoke\):
                           set STEP21B_SMOKE=1
Prints are ASCII-only.
"""
import os
import time

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, recall_score)
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import step1_protocol as s1

SEED = s1.SEED
OUT = s1.RESULTS_DIR
N_SCREEN = 15                      # screening blocks 0..14 (plan: 15 blocks)
DELTA_PROMISING = 0.005            # plan threshold vs flat RF (bacc)
MAX_PASS = 3                       # plan: max 3 configs to the 50-block run
FINAL_METRICS = ("acc", "bacc", "f1")
NEW_CONFIGS = ("ovr_rf", "ovr_svm", "ovo_rf", "ovo_svm", "hierarchy")
CI_METHOD = "corrected_nadeau_benjio"
MALIGNANT = ("MM", "BCC", "SCC")
BENIGN = ("DF", "PP", "HE", "SK", "NE")

SMOKE = os.environ.get("STEP21B_SMOKE") == "1"
SUFFIX = "_smoke" if SMOKE else ""
CACHE = OUT / ("step21b_cache_smoke" if SMOKE else "step21b_cache")


def p(msg):
    print(str(msg).encode("ascii", "replace").decode("ascii"), flush=True)


def snv(S):
    return (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-12)


def make_rf():
    return RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                 random_state=SEED, n_jobs=4)


def make_svc():
    return SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced",
               random_state=SEED)


def block_metrics(yte, pred, n_classes):
    rec = recall_score(yte, pred, labels=range(n_classes),
                       average=None, zero_division=0)
    return dict(acc=accuracy_score(yte, pred),
                bacc=balanced_accuracy_score(yte, pred),
                f1=f1_score(yte, pred, average="macro", zero_division=0),
                recalls=[float(v) for v in rec])


def calibrate_fit_predict(Xtr, yb, Xte):
    """Platt (sigmoid) calibration STRICTLY inside the train part.

    Returns p(class==1) on Xte. cv = min(3, minority count) folds of the
    TRAIN part only (test never seen). If the minority has < 2 members the
    calibration is impossible and SVC's own internal Platt (probability=
    True, also fit on train only) is used as a documented fallback.
    """
    yb = np.asarray(yb).astype(int)
    n1, n0 = int(yb.sum()), int((yb == 0).sum())
    if n1 == 0:
        return np.zeros(Xte.shape[0])
    if n0 == 0:
        return np.ones(Xte.shape[0])
    cv = int(min(3, n1, n0))
    if cv < 2:
        base = SVC(kernel="rbf", C=1.0, gamma="scale",
                   class_weight="balanced", probability=True,
                   random_state=SEED)
        base.fit(Xtr, yb)
        return base.predict_proba(Xte)[:, list(base.classes_).index(1)]
    cal = CalibratedClassifierCV(make_svc(), method="sigmoid", cv=cv,
                                 n_jobs=1)
    cal.fit(Xtr, yb)
    return cal.predict_proba(Xte)[:, list(cal.classes_).index(1)]


# --------------------------------------------------------------------------
# Configs: each returns (pred, P) for the test part of the fold
# --------------------------------------------------------------------------
def run_ovr(M, y, tr, te, base="rf"):
    """8 one-vs-rest models; scaler fit on the outer train part once."""
    sc = StandardScaler().fit(M[tr])
    Ztr, Zte = sc.transform(M[tr]), sc.transform(M[te])
    P = np.zeros((len(te), 8))
    for c in range(8):
        yb = (y[tr] == c).astype(int)
        if len(np.unique(yb)) == 1:            # degenerate (not expected)
            P[:, c] = float(yb[0])
        elif base == "svm":
            P[:, c] = calibrate_fit_predict(Ztr, yb, Zte)
        else:
            rf = make_rf().fit(Ztr, yb)
            P[:, c] = rf.predict_proba(Zte)[:, 1]
    s = P.sum(1, keepdims=True)
    s[s == 0] = 1.0
    P = P / s
    return P.argmax(1), P


def run_ovo(M, y, tr, te, base="svm"):
    """28 pairwise models on the pair's train subset + majority vote."""
    votes = np.zeros((len(te), 8), dtype=int)
    contrib = np.zeros((len(te), 8))
    pairs = [(i, j) for i in range(8) for j in range(i + 1, 8)]
    for (i, j) in pairs:
        trs = tr[np.isin(y[tr], (i, j))]
        sc = StandardScaler().fit(M[trs])
        Ztr, Zte = sc.transform(M[trs]), sc.transform(M[te])
        yb = (y[trs] == i).astype(int)
        if len(np.unique(yb)) == 1:
            pi = np.full(len(te), float(yb[0]))
        elif base == "svm":
            pi = calibrate_fit_predict(Ztr, yb, Zte)
        else:
            rf = make_rf().fit(Ztr, yb)
            pi = rf.predict_proba(Zte)[:, 1]
        pj = 1.0 - pi
        contrib[:, i] += pi
        contrib[:, j] += pj
        # higher probability wins; EXACT tie -> alphabetically smaller
        # class (smaller index, classes are sorted) - documented rule
        votes[:, i] += (pi > pj).astype(int)
        votes[:, j] += (pi < pj).astype(int)
        votes[:, i] += (pi == pj).astype(int)
    # pred = max votes; tie -> larger sum of pairwise probs; residual -> id
    top = votes.max(1, keepdims=True)
    score = np.where(votes == top, contrib, -np.inf)
    winner = score.argmax(1)
    P = contrib / 28.0              # each pair contributes exactly 1.0
    return winner, P


def run_hierarchy(M, y, tr, te, names):
    """Soft hierarchy with the PREDECLARED medical structure."""
    mal_idx = [int(np.where(names == c)[0][0]) for c in MALIGNANT]
    ben_idx = [int(np.where(names == c)[0][0]) for c in BENIGN]
    sc1 = StandardScaler().fit(M[tr])
    Ztr, Zte = sc1.transform(M[tr]), sc1.transform(M[te])
    g_mal = np.isin(y[tr], mal_idx).astype(int)
    rf1 = make_rf().fit(Ztr, g_mal)
    p_mal = rf1.predict_proba(Zte)[:, list(rf1.classes_).index(1)]

    P = np.zeros((len(te), 8))
    for idx, is_mal in ((mal_idx, True), (ben_idx, False)):
        trs = tr[np.isin(y[tr], idx)]
        sc2 = StandardScaler().fit(M[trs])       # scaler on the train subset
        remap = {c: n for n, c in enumerate(idx)}
        ys = np.array([remap[v] for v in y[trs]])
        rf2 = make_rf().fit(sc2.transform(M[trs]), ys)
        Q = rf2.predict_proba(sc2.transform(M[te]))
        out = np.zeros((len(te), len(idx)))
        for n in range(len(idx)):
            out[:, n] = Q[:, list(rf2.classes_).index(n)]
        g = p_mal if is_mal else (1.0 - p_mal)
        P[:, idx] = out * g[:, None]
    s = P.sum(1, keepdims=True)
    assert np.abs(s - 1.0).max() < 1e-9, float(np.abs(s - 1.0).max())
    P = P / s
    return P.argmax(1), P


RUNNERS = {
    "ovr_rf": lambda M, y, tr, te, names: run_ovr(M, y, tr, te, base="rf"),
    "ovr_svm": lambda M, y, tr, te, names: run_ovr(M, y, tr, te, base="svm"),
    "ovo_rf": lambda M, y, tr, te, names: run_ovo(M, y, tr, te, base="rf"),
    "ovo_svm": lambda M, y, tr, te, names: run_ovo(M, y, tr, te, base="svm"),
    "hierarchy": run_hierarchy,
}


# --------------------------------------------------------------------------
# Cache: one npz per config x block (resumable)
# --------------------------------------------------------------------------
def cache_path(config, k):
    d = CACHE / config
    d.mkdir(parents=True, exist_ok=True)
    return d / ("block%03d.npz" % k)


def get_block(config, M, y, names, splits, k):
    cp = cache_path(config, k)
    if cp.exists():
        z = np.load(cp)
        return z["pred"], z["proba"]
    tr, te = splits[k]
    t0 = time.time()
    pred, P = RUNNERS[config](M, y, tr, te, names)
    assert P.shape == (len(te), 8), P.shape
    np.savez(cp, pred=np.asarray(pred, dtype=np.int8),
             proba=np.asarray(P, dtype=np.float32))
    p("  [block %02d] %s done in %.1fs" % (k, config, time.time() - t0))
    return np.asarray(pred), np.asarray(P)


def holm(pvals):
    pvals = np.asarray(pvals, dtype=float)
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    prev = 0.0
    for rank, i in enumerate(order):
        v = (m - rank) * pvals[i]
        v = max(v, prev)
        prev = v
        adj[i] = min(v, 1.0)
    return adj


def main():
    t_start = time.time()
    ids, X, y, le = s1.load_all()
    names = np.array(le.classes_)
    classes = list(names)
    assert classes == ["BCC", "DF", "HE", "MM", "NE", "PP", "SCC", "SK"], \
        classes
    ci_map = {c: i for i, c in enumerate(classes)}

    hdr = pd.read_csv(s1.FEATURES_DIR / s1.DATASETS["Med+ABCD"],
                      sep=s1.CSV_SEP, nrows=0).columns
    n_spec = sum(c.startswith("wl_") for c in hdr)
    Xm = X["Med+ABCD"]
    with np.load(OUT / "step13_features.npz") as z:
        tmed, disp = z["tmed"], z["disp"]
    M = np.hstack([snv(tmed), Xm[:, n_spec:], disp])
    assert M.shape == (467, 250), M.shape

    splits = s1.get_splits(y, OUT / "splits.json")
    n_blocks = 2 if SMOKE else len(splits)
    screen_blocks = list(range(min(N_SCREEN, n_blocks)))
    all_blocks = list(range(n_blocks))
    ntr_mean = float(np.mean([len(tr) for tr, _ in splits[:n_blocks]]))
    nte_mean = float(np.mean([len(te) for _, te in splits[:n_blocks]]))
    n_test_total = int(sum(len(splits[k][1]) for k in all_blocks))
    p("H2=%s blocks=%d screening=%d ntr=%.1f nte=%.1f%s"
      % (M.shape, n_blocks, len(screen_blocks), ntr_mean, nte_mean,
         " (SMOKE)" if SMOKE else ""))
    p("classes: " + ", ".join("%s=%d" % (c, int((names[y] == c).sum()))
                              for c in names))

    # ---------------- controls from the existing step15a files ----------
    ctl_f = pd.read_csv(OUT / "step15a_folds.csv")
    ctl_o = pd.read_csv(OUT / "step15a_oof.csv")
    controls = {}
    for cfg, mname in (("flat_rf", "RF"), ("flat_svm", "SVM")):
        g = ctl_f[(ctl_f.model == mname) &
                  (ctl_f.variant == "h2")].set_index("split")
        assert len(g) == 50, (cfg, len(g))
        oo = ctl_o[(ctl_o.model == mname) & (ctl_o.feature_set == "h2")]
        controls[cfg] = (g, oo)
    rf50 = controls["flat_rf"][0]["bacc"].mean()
    p("[control] flat RF+H2 bacc over 50 blocks = %.4f (plan 0.3343) -> %s"
      % (rf50, "OK" if abs(rf50 - 0.3343) <= 0.005 else "CHECK"))
    p("[control] flat SVM+H2 bacc over 50 blocks = %.4f (plan 0.3062) -> %s"
      % (controls["flat_svm"][0]["bacc"].mean(),
         "OK" if abs(controls["flat_svm"][0]["bacc"].mean() - 0.3062)
         <= 0.005 else "CHECK"))

    def config_block_row(cfg, k):
        """acc/bacc/f1 + per-class recalls for config at block k."""
        if cfg in controls:
            g = controls[cfg][0]
            oo_k = controls[cfg][1][controls[cfg][1].split_id == k]
            yi = oo_k.true_class.map(ci_map)
            pi = oo_k.pred_class.map(ci_map)
            rec = recall_score(yi, pi, labels=range(8), average=None,
                               zero_division=0)
            r = g.loc[k]
            return dict(acc=float(r.acc), bacc=float(r.bacc),
                        f1=float(r.f1), n_test=len(oo_k),
                        recalls=[float(v) for v in rec])
        pred, _ = get_block(cfg, M, y, names, splits, k)
        tr, te = splits[k]
        return dict(block_metrics(y[te], pred, 8), n_test=len(te))

    # ---------------- screening: blocks 0..14, all new configs ---------
    p("")
    p("=== SCREENING (blocks 0-%d), descriptive only ==="
      % (len(screen_blocks) - 1))
    for cfg in NEW_CONFIGS:
        for k in screen_blocks:
            get_block(cfg, M, y, names, splits, k)

    rf_screen = float(np.mean([config_block_row("flat_rf", k)["bacc"]
                               for k in screen_blocks]))
    p("[screen] flat RF bacc over screening blocks = %.4f" % rf_screen)
    passers = []
    screen_stats = {}
    for cfg in NEW_CONFIGS:
        vals = [config_block_row(cfg, k) for k in screen_blocks]
        b = float(np.mean([v["bacc"] for v in vals]))
        delta = b - rf_screen
        screen_stats[cfg] = (b, delta)
        ok = delta >= DELTA_PROMISING
        if ok:
            passers.append(cfg)
        p("[screen] %-9s acc=%.4f bacc=%.4f f1=%.4f delta=%+.4f -> %s"
          % (cfg, np.mean([v["acc"] for v in vals]), b,
             np.mean([v["f1"] for v in vals]), delta,
             "PROMISING (>= +0.005)" if ok else "not promising"))
    passers = passers[:MAX_PASS]
    p("[screen] promising configs (max %d): %s"
      % (MAX_PASS, ", ".join(passers) if passers else "NONE"))

    # ---------------- full 50 blocks for the promising configs ---------
    if passers:
        p("")
        p("=== FULL RUN (blocks 0-%d) for: %s ==="
          % (n_blocks - 1, ", ".join(passers)))
        for cfg in passers:
            for k in all_blocks:
                get_block(cfg, M, y, names, splits, k)
    else:
        p("[full] no config passed the screening threshold -> only the "
          "controls have 50-block results (plan rule)")

    evaluated = list(controls) + list(passers)   # configs with 50 blocks

    # ---------------- folds csv ----------------------------------------
    fold_rows = []
    for cfg in list(controls) + list(NEW_CONFIGS):
        ks = all_blocks if cfg in evaluated else screen_blocks
        for k in ks:
            m = config_block_row(cfg, k)
            row = dict(config=cfg, split=k,
                       phase="screen" if k in screen_blocks else "full",
                       acc=m["acc"], bacc=m["bacc"], f1=m["f1"],
                       n_test=m["n_test"])
            for c, rc in zip(classes, m["recalls"]):
                row["recall_%s" % c] = rc
            fold_rows.append(row)
    folds = pd.DataFrame(fold_rows)
    folds.round(6).to_csv(OUT / ("step21b_folds%s.csv" % SUFFIX),
                          index=False, encoding="utf-8")
    p("[save] step21b_folds%s.csv (%d rows)" % (SUFFIX, len(folds)))

    # ---------------- summary csv --------------------------------------
    summ_rows = []
    for cfg in list(controls) + list(NEW_CONFIGS):
        for phase, ks in (("screen_15", screen_blocks),
                          ("full_50", all_blocks)):
            if phase == "full_50" and cfg not in evaluated:
                continue
            g = folds[(folds.config == cfg) &
                      (folds.split.isin(ks))]
            if len(g) == 0:
                continue
            ref = folds[(folds.config == "flat_rf") &
                        (folds.split.isin(ks))]
            row = dict(
                config=cfg, phase=phase, n_blocks=len(g),
                acc_mean=float(g.acc.mean()),
                acc_std=float(g.acc.std(ddof=1)),
                bacc_mean=float(g.bacc.mean()),
                bacc_std=float(g.bacc.std(ddof=1)),
                f1_mean=float(g.f1.mean()),
                f1_std=float(g.f1.std(ddof=1)),
                delta_bacc_vs_flat_rf=float(g.bacc.mean() - ref.bacc.mean()),
                screen_pass=(bool(screen_stats[cfg][1] >= DELTA_PROMISING)
                             if cfg in screen_stats else ""),
                note="screening is descriptive (plan); final claims use the "
                     "50-block family with Holm correction")
            for c in classes:
                row["recall_%s_mean" % c] = float(g["recall_%s" % c].mean())
            summ_rows.append(row)
    summ = pd.DataFrame(summ_rows)
    summ.round(6).to_csv(OUT / ("step21b_summary%s.csv" % SUFFIX),
                         index=False, encoding="utf-8")
    p("[save] step21b_summary%s.csv (%d rows)" % (SUFFIX, len(summ)))

    # ---------------- OOF csv ------------------------------------------
    # covers every computed config: 50 blocks for the evaluated ones,
    # screening blocks (0-14) for the configs stopped at screening
    oof_rows = []
    for cfg in list(controls) + list(NEW_CONFIGS):
        ks = all_blocks if cfg in evaluated else screen_blocks
        if cfg in controls:
            oo = controls[cfg][1]
            for _, r in oo.iterrows():
                k = int(r.split_id)
                if k not in ks:
                    continue
                row = dict(experiment_id="step21b", split_id=k,
                           patient_id=r.patient_id, true_class=r.true_class,
                           pred_class=r.pred_class, config=cfg,
                           phase="screen" if k in screen_blocks else "full")
                for c in classes:
                    row["p_%s" % c] = r["p_%s" % c]
                oof_rows.append(row)
        else:
            for k in ks:
                pred, P = get_block(cfg, M, y, names, splits, k)
                for n, i in enumerate(splits[k][1]):
                    row = dict(experiment_id="step21b", split_id=k,
                               patient_id=ids[i], true_class=classes[y[i]],
                               pred_class=classes[pred[n]], config=cfg,
                               phase="screen" if k in screen_blocks
                               else "full")
                    for c in range(8):
                        row["p_%s" % classes[c]] = float(P[n, c])
                    oof_rows.append(row)
    oof = pd.DataFrame(oof_rows)
    oof.round(6).to_csv(OUT / ("step21b_oof%s.csv" % SUFFIX),
                        index=False, encoding="utf-8")
    p("[save] step21b_oof%s.csv (%d rows)" % (SUFFIX, len(oof)))

    # ---------------- confusion matrices --------------------------------
    # configs with 50-block results -> step21b_confusion_<config>.csv;
    # configs stopped at screening -> ..._screen15.csv (labelled; the plan
    # runs only promising configs on all 50 blocks)
    for cfg in list(controls) + list(passers):
        oo = oof[oof.config == cfg]
        exp = int(sum(len(splits[k][1]) for k in all_blocks))
        assert len(oo) == exp, (cfg, len(oo), exp)
        yi = oo.true_class.map(ci_map)
        pi = oo.pred_class.map(ci_map)
        cm = confusion_matrix(yi, pi, labels=range(8))
        dfc = pd.DataFrame(cm, index=classes, columns=classes)
        dfc.to_csv(OUT / ("step21b_confusion_%s%s.csv" % (cfg, SUFFIX)),
                   encoding="utf-8")
        rc = cm.diagonal() / cm.sum(1)
        p("[save] step21b_confusion_%s%s.csv | recall SCC=%.3f DF=%.3f "
          "MM=%.3f (over %d block-predictions)"
          % (cfg, SUFFIX, rc[6], rc[1], rc[3], len(oo)))
    for cfg in [c for c in NEW_CONFIGS if c not in passers]:
        oo = oof[oof.config == cfg]
        exp = int(sum(len(splits[k][1]) for k in screen_blocks))
        assert len(oo) == exp, (cfg, len(oo), exp)
        yi = oo.true_class.map(ci_map)
        pi = oo.pred_class.map(ci_map)
        cm = confusion_matrix(yi, pi, labels=range(8))
        dfc = pd.DataFrame(cm, index=classes, columns=classes)
        dfc.to_csv(OUT / ("step21b_confusion_%s_screen15%s.csv"
                          % (cfg, SUFFIX)), encoding="utf-8")
        rc = cm.diagonal() / cm.sum(1)
        p("[save] step21b_confusion_%s_screen15%s.csv (screening only) | "
          "recall SCC=%.3f DF=%.3f MM=%.3f"
          % (cfg, SUFFIX, rc[6], rc[1], rc[3]))

    # ---------------- tests: screening (descriptive) + final family -----
    test_rows = []
    for cfg in NEW_CONFIGS:
        b, delta = screen_stats[cfg]
        test_rows.append(dict(
            family="screening_descriptive_blocks0-14", family_size=0,
            config=cfg, metric="bacc", n_blocks=len(screen_blocks),
            ntr_mean=ntr_mean, nte_mean=nte_mean,
            new=b, base=rf_screen, delta=delta, t=np.nan, p=np.nan,
            p_holm=np.nan, ci_method=CI_METHOD,
            note="DESCRIPTIVE only (plan): screening is not a test; "
                 "promising = delta bacc >= +0.005 vs flat RF"))
    if passers:
        family = [(cfg, met) for cfg in passers for met in FINAL_METRICS]
        rf_f = controls["flat_rf"][0].loc[all_blocks]
        tmp, pvals = [], []
        for cfg, met in family:
            g = folds[(folds.config == cfg) &
                      (folds.split.isin(all_blocks))].sort_values("split")
            new = g[met].values
            base = rf_f[met].values
            d, t, pv = s1.corrected_ttest(new, base, ntr_mean, nte_mean)
            tmp.append(dict(family="final_passers_vs_flat_rf",
                            family_size=len(family), config=cfg, metric=met,
                            n_blocks=len(all_blocks), ntr_mean=ntr_mean,
                            nte_mean=nte_mean, new=float(new.mean()),
                            base=float(base.mean()), delta=d, t=t, p=pv,
                            p_holm=np.nan, ci_method=CI_METHOD,
                            note="50 blocks, Nadeau-Benjio corrected t-test; "
                                 "Holm over the whole family"))
            pvals.append(pv)
        for row, a in zip(tmp, holm(pvals)):
            row["p_holm"] = float(a)
        test_rows += tmp
    tests = pd.DataFrame(test_rows)
    tests.round(10).to_csv(OUT / ("step21b_tests%s.csv" % SUFFIX),
                           index=False, encoding="utf-8")
    p("[save] step21b_tests%s.csv (%d rows)" % (SUFFIX, len(tests)))

    # ---------------- report --------------------------------------------
    p("")
    p("=== SCREENING (15 blocks, descriptive): who passes +0.005 ===")
    p(summ[summ.phase == "screen_15"][
        ["config", "n_blocks", "acc_mean", "bacc_mean", "f1_mean",
         "delta_bacc_vs_flat_rf", "screen_pass"]].round(4)
      .to_string(index=False))
    if passers:
        p("")
        p("=== FULL 50 BLOCKS: family vs flat RF (corrected t, Holm) ===")
        ft = tests[tests.family == "final_passers_vs_flat_rf"]
        p(ft[["config", "metric", "new", "base", "delta", "t", "p",
              "p_holm"]].round(6).to_string(index=False))
        p("")
        p("=== whole-system metrics, 50 blocks ===")
        p(summ[summ.phase == "full_50"][
            ["config", "acc_mean", "bacc_mean", "f1_mean"]].round(4)
          .to_string(index=False))
        p("")
        p("=== per-class recall, 50 blocks (rare classes: SCC, DF) ===")
        cols = ["config"] + ["recall_%s_mean" % c for c in classes]
        p(summ[summ.phase == "full_50"][cols].round(4).to_string(index=False))
    else:
        p("")
        p("=== NO config passed the screening -> per plan 21b is closed; "
          "only descriptive screening results exist ===")
        p(summ[summ.phase == "screen_15"][
            ["config", "acc_mean", "bacc_mean", "f1_mean"]].round(4)
          .to_string(index=False))
    p("")
    p("DONE step21b in %.0f s (blocks=%d, cache=%s)"
      % (time.time() - t_start, n_blocks, str(CACHE)))


if __name__ == "__main__":
    main()
