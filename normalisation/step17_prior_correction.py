# -*- coding: utf-8 -*-
"""Step 17 (plan): probability correction  argmax P(c|x) / pi_c^alpha.

Run from the `normalisation` folder:
    ..\\venv\\Scripts\\python.exe step17_prior_correction.py [--models rf,xgb] [--blocks 0:50]

Models (H2 features, hyperparameters of step1_protocol.make_models(), n_jobs=4):
    RF       = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=4)
               WITHOUT class_weight (the plain "argmax" baseline of this step);
               rule "balanced" restores class_weight="balanced" and must
               reproduce step15a RF+H2 (bacc 0.3343) exactly.
    XGBoost  = XGBClassifier(n_estimators=300, lr=0.05, depth=5, subsample=0.8,
               colsample_bytree=0.8, multi:softprob, n_jobs=4) - unweighted.

Four rules evaluated on the SAME 50 outer blocks:
    argmax   plain argmax of model probabilities (baseline; alpha = 0)
    balanced class balancing: RF -> class_weight="balanced";
             XGBoost -> sample_weight = n/(K*n_c) (XGB has no class_weight,
             therefore for XGBoost "balanced" and "soft" coincide by
             construction - documented, kept for completeness, delta = 0)
    soft     soft sample weights  w_i = (n_train / (K * n_c_i)) ** 1
             (K = 8; exactly sklearn compute_sample_weight("balanced", y),
             exp = 1)
    alpha    score_c = p_c / pi_c ** alpha, class = argmax score;
             alpha in {0, 0.25, 0.5, 0.75, 1} chosen by balanced accuracy on
             the INNER OOF (3-fold StratifiedKFold, shuffle=True,
             random_state = SEED + split) inside the outer train; ties -> the
             smaller alpha. pi_c = n_c / n taken from the train part that the
             probabilities come from (inner-train for inner OOF scoring,
             full outer train for the test part).

Protocol: scaler / model / pi / alpha are fitted on train only; test is used
for evaluation only. All learned operations stay inside train.

Outputs (results_step1\\):
    step17_folds.csv          model, rule, split, acc, bacc, f1
    step17_per_class.csv      model, rule, split, cls, n_true, recall, precision
    step17_summary.csv        means/std per (model, rule) + delta vs argmax
                              + mean recall of DF/SCC/NE/MM
    step17_alpha_per_fold.csv model, split, chosen alpha, inner bacc for all
                              5 alphas, train class frequencies pi_c
    step17_tests.csv          main families "rf_v2_9" / "xgb_v2_9"
                              (3 controls x 3 metrics = 9 each, corrected
                              t-test + Holm inside family) + auxiliary
                              descriptive families on recall of DF/SCC/MM
                              (family=..._desc, in_family=0, marked)
    step17_oof.csv            long-format OOF, probabilities renormalized so
                              that the score vector sums to 1
    step17_cache\\             per-fold probability cache (resume support)
"""
import argparse
import hashlib
import time
import traceback
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

import step1_protocol as s1
from run_experiment import EXPECTED_CLASSES, build_matrix

warnings.filterwarnings("ignore")

SEED = s1.SEED
OUT = s1.RESULTS_DIR
CLASSES = EXPECTED_CLASSES            # BCC, DF, HE, MM, NE, PP, SCC, SK
N_CLS = len(CLASSES)
ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0]
RULES = ["argmax", "balanced", "soft", "alpha"]
MODELS = {"rf": "RF", "xgb": "XGBoost"}
N_JOBS = 4                            # shared machine: NOT -1
CACHE_DIR = OUT / "step17_cache"
ALPHA_COL = {a: "inner_bacc_a%03d" % int(round(a * 100)) for a in ALPHAS}
RARE = ["DF", "SCC", "MM"]            # auxiliary descriptive family
DESC_METRICS = ["recall_" + c for c in RARE]


# ----------------------------------------------------------------- utilities
def make_model(name):
    """Unweighted model, hyperparameters as in s1.make_models(), n_jobs=4."""
    if name == "RF":
        return RandomForestClassifier(n_estimators=200, random_state=SEED,
                                      n_jobs=N_JOBS)
    if name == "XGBoost":
        return XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=5,
                             subsample=0.8, colsample_bytree=0.8,
                             objective="multi:softprob",
                             eval_metric="mlogloss", random_state=SEED,
                             n_jobs=N_JOBS)
    raise SystemExit("unknown model: " + str(name))


def proba_full(model, Z, n_classes=N_CLS):
    """predict_proba re-aligned to the global label order 0..n_classes-1."""
    P = model.predict_proba(Z)
    out = np.zeros((Z.shape[0], n_classes), dtype=float)
    for j, c in enumerate(model.classes_):
        out[:, int(c)] = P[:, j]
    return out


def freq(yv):
    """pi_c = n_c / n over the given labels (all 8 classes present)."""
    cnt = np.bincount(np.asarray(yv), minlength=N_CLS).astype(float)
    if cnt.sum() == 0 or (cnt == 0).any():
        raise SystemExit("class frequencies: empty class in train part")
    return cnt / cnt.sum()


def holm(p):
    p = np.asarray(p, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i])
        adj[i] = min(run, 1.0)
    return adj


def choose_alpha(inner_p, pi_inner, inner_fold, ytr):
    """Pick alpha by bacc on inner OOF; ties -> smaller alpha (ascending scan,
    update only on a strict improvement)."""
    scores, baccs = {}, {}
    best_a, best_b = ALPHAS[0], -1.0
    pi_for_sample = pi_inner[inner_fold]                     # (n_tr, 8)
    for a in ALPHAS:
        sc = inner_p / (pi_for_sample ** a)
        pred = sc.argmax(axis=1)
        b = balanced_accuracy_score(ytr, pred)
        baccs[a] = float(b)
        scores[a] = pred
        if b > best_b + 1e-12:
            best_b, best_a = float(b), a
    return best_a, best_b, baccs


# --------------------------------------------------------------- fold runner
def run_fold(model_name, k, tr, te, M, y):
    """Compute (or load from cache) all probabilities needed for one block."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / ("%s_fold%d.npz" % (model_name, k))
    if path.exists():
        z = np.load(path)
        return {key: z[key] for key in z.files}

    t0 = time.time()
    ytr = y[tr]

    # ---- inner 3-fold CV on the outer train -> inner OOF probabilities.
    # pi for each inner-val sample is taken from ITS inner-train part.
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED + k)
    inner_p = np.zeros((len(tr), N_CLS))
    inner_fold = np.zeros(len(tr), dtype=int)
    pi_inner = np.zeros((3, N_CLS))
    for j, (itr, iva) in enumerate(skf.split(np.zeros(len(tr)), ytr)):
        sc = StandardScaler().fit(M[tr[itr]])                # train only
        mdl = make_model(model_name).fit(sc.transform(M[tr[itr]]), ytr[itr])
        inner_p[iva] = proba_full(mdl, sc.transform(M[tr[iva]]))
        inner_fold[iva] = j
        pi_inner[j] = freq(ytr[itr])                         # its own train
    assert (inner_p.sum(1) > 0).all() and inner_p.min() >= 0.0

    # ---- refit on the full outer train: three weighted variants + baseline
    pi_outer = freq(ytr)
    sc = StandardScaler().fit(M[tr])
    Ztr, Zte = sc.transform(M[tr]), sc.transform(M[te])
    p_test = {}
    # (1) unweighted baseline (also used by the alpha rule)
    p_test["argmax"] = proba_full(make_model(model_name).fit(Ztr, ytr), Zte)
    # (2) balanced: RF -> class_weight="balanced"; XGB -> sample weights
    if model_name == "RF":
        p_test["balanced"] = proba_full(
            RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                   random_state=SEED, n_jobs=N_JOBS)
            .fit(Ztr, ytr), Zte)
    else:
        w_bal = compute_sample_weight("balanced", ytr)       # n/(K*n_c)
        p_test["balanced"] = proba_full(
            make_model(model_name).fit(Ztr, ytr, sample_weight=w_bal), Zte)
    # (3) soft weights: w_i = (n / (K * n_c_i)) ** 1  (= balanced formula)
    w_soft = (len(ytr) / (N_CLS * np.bincount(ytr, minlength=N_CLS))) ** 1.0
    w_soft = w_soft[ytr]
    if model_name == "RF":
        p_test["soft"] = proba_full(
            make_model(model_name).fit(Ztr, ytr, sample_weight=w_soft), Zte)
    else:
        # XGBoost has no class_weight: both weight rules are the same vector
        # of sample weights -> identical fit by construction.
        p_test["soft"] = p_test["balanced"]

    data = dict(inner_p=inner_p, inner_fold=inner_fold, pi_inner=pi_inner,
                pi_outer=pi_outer, te_idx=np.asarray(te))
    for r in ("argmax", "balanced", "soft"):
        data["p_" + r] = p_test[r]
    np.savez(path, **data)
    print("  [fold] %s split %2d: inner 3-fold + 3 refits done in %.1fs"
          % (model_name, k, time.time() - t0), flush=True)
    return data


# ------------------------------------------------------------------ assembly
def per_class_rows(y_true, pred):
    rec = recall_score(y_true, pred, labels=range(N_CLS), average=None,
                       zero_division=0)
    prec = precision_score(y_true, pred, labels=range(N_CLS), average=None,
                           zero_division=0)
    supp = np.bincount(y_true, minlength=N_CLS)
    return rec, prec, supp


def main():
    ap = argparse.ArgumentParser(description="step 17: prior correction")
    ap.add_argument("--models", default="rf,xgb",
                    help="comma list from {rf,xgb}")
    ap.add_argument("--blocks", default="0:50", help="lo:hi, e.g. 0:50")
    ap.add_argument("--skip-tests", action="store_true")
    a = ap.parse_args()

    model_keys = [m.strip().lower() for m in a.models.split(",") if m.strip()]
    for m in model_keys:
        if m not in MODELS:
            raise SystemExit("--models must be a subset of rf,xgb")
    model_names = [MODELS[m] for m in model_keys]
    try:
        b0, b1 = (int(v) for v in a.blocks.split(":"))
    except Exception:
        raise SystemExit("--blocks must be lo:hi, e.g. 0:50")

    t_start = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    ids, X, y, le = s1.load_all()
    if list(le.classes_) != CLASSES:
        raise SystemExit("unexpected class order: " + str(list(le.classes_)))
    splits = s1.get_splits(y, OUT / "splits.json")
    if not (0 <= b0 < b1 <= len(splits)):
        raise SystemExit("blocks range out of [0, %d]" % len(splits))
    M = build_matrix("h2", ids, X)
    print("[data] %s, %d patients, %d blocks (%d:%d), models %s"
          % (M.shape, len(ids), b1 - b0, b0, b1, ",".join(model_names)),
          flush=True)

    # ---------------------------------------------------------- run stage
    for model_name in model_names:
        for k in range(b0, b1):
            tr, te = splits[k]
            missing = sorted(set(CLASSES) - set(le.classes_[y[tr]]))
            if missing:
                raise SystemExit("block %d: classes missing in train: %s"
                                 % (k, ",".join(missing)))
            run_fold(model_name, k, tr, te, M, y)

    # ------------------------------------------------------- assemble stage
    caches = {}
    for model_name in model_names:
        for k in range(len(splits)):
            p = CACHE_DIR / ("%s_fold%d.npz" % (model_name, k))
            if not p.exists():
                print("[assemble] missing cache %s - block skipped" % p.name,
                      flush=True)
                continue
            caches[(model_name, k)] = dict(np.load(p))

    if not caches:
        print("[assemble] no caches, nothing to write", flush=True)
        return

    n_train = float(np.mean([len(tr) for tr, _ in splits]))
    n_test = float(np.mean([len(te) for _, te in splits]))

    folds_rows, pc_rows, alpha_rows, oof_rows = [], [], [], []
    metrics = {}                                  # (model, rule, k) -> dict
    for (model_name, k), d in sorted(caches.items()):
        tr, te = splits[k]
        ytr, yte = y[tr], y[te]
        inner_p, inner_fold = d["inner_p"], d["inner_fold"]
        pi_inner, pi_outer = d["pi_inner"], d["pi_outer"]
        # sanity: cached probabilities must match the current splits
        assert list(d["te_idx"]) == list(te), (model_name, k, "te_idx mismatch")
        assert inner_p.shape == (len(tr), N_CLS)

        alpha, inner_b, inner_baccs = choose_alpha(inner_p, pi_inner,
                                                   inner_fold, ytr)
        # predictions for all four rules
        preds = {"argmax": d["p_argmax"].argmax(1),
                 "balanced": d["p_balanced"].argmax(1),
                 "soft": d["p_soft"].argmax(1)}
        sc_alpha = d["p_argmax"] / (pi_outer ** alpha)
        preds["alpha"] = sc_alpha.argmax(1)
        probas = {"argmax": d["p_argmax"], "balanced": d["p_balanced"],
                  "soft": d["p_soft"],
                  "alpha": sc_alpha / sc_alpha.sum(1, keepdims=True)}

        alpha_rows.append(dict(
            model=model_name, split=k, n_train=len(tr), alpha=alpha,
            inner_bacc=round(inner_b, 6),
            **{ALPHA_COL[x]: round(inner_baccs[x], 6) for x in ALPHAS},
            **{"pi_" + CLASSES[c]: round(float(pi_outer[c]), 6)
               for c in range(N_CLS)}))

        for rule in RULES:
            pred = preds[rule]
            acc = accuracy_score(yte, pred)
            bacc = balanced_accuracy_score(yte, pred)
            f1m = f1_score(yte, pred, average="macro", zero_division=0)
            metrics[(model_name, rule, k)] = dict(acc=acc, bacc=bacc, f1=f1m)
            folds_rows.append(dict(model=model_name, rule=rule, split=k,
                                   acc=acc, bacc=bacc, f1=f1m))
            rec, prec, supp = per_class_rows(yte, pred)
            for c, name in enumerate(CLASSES):
                pc_rows.append(dict(model=model_name, rule=rule, split=k,
                                    cls=name, n_true=int(supp[c]),
                                    recall=float(rec[c]),
                                    precision=float(prec[c])))
            chash = hashlib.sha1(("h2|%s|%s|%d" % (model_name, rule, SEED))
                                 .encode()).hexdigest()[:12]
            P = probas[rule]
            for q, pidx in enumerate(te):
                row = dict(experiment_id="step17", dataset_version="v467",
                           split_id=k, patient_id=str(ids[pidx]),
                           true_class=str(le.classes_[y[pidx]]),
                           pred_class=CLASSES[int(pred[q])])
                for c, name in enumerate(CLASSES):
                    row["p_" + name] = float(P[q, c])
                row.update(seed=SEED, feature_set="h2", model=model_name,
                           rule=rule, config_hash=chash)
                oof_rows.append(row)

    folds = pd.DataFrame(folds_rows)
    pc = pd.DataFrame(pc_rows)
    alpha_df = pd.DataFrame(alpha_rows)
    oof = pd.DataFrame(oof_rows)
    assert np.allclose(oof[[("p_" + c) for c in CLASSES]].sum(1).values, 1.0,
                       atol=1e-6), "OOF probabilities do not sum to 1"

    complete_models = [m for m in model_names
                       if all((m, k) in caches for k in range(len(splits)))]
    if len(complete_models) != len(model_names):
        print("[assemble] incomplete model(s): %s - partial outputs written, "
              "tests skipped" % ", ".join(
                  m for m in model_names if m not in complete_models),
              flush=True)

    folds.to_csv(OUT / "step17_folds.csv", index=False, float_format="%.6f")
    pc.to_csv(OUT / "step17_per_class.csv", index=False, float_format="%.6f")
    alpha_df.to_csv(OUT / "step17_alpha_per_fold.csv", index=False,
                    float_format="%.6f")

    # ---------------------------------------------------------- summary
    summ_rows = []
    for (mn, rule), g in folds.groupby(["model", "rule"], sort=False):
        g = g.sort_values("split")
        base = folds[(folds.model == mn) & (folds.rule == "argmax")].sort_values("split")
        d_bacc = float(g.bacc.values.mean() - base.bacc.values.mean()) \
            if len(base) else np.nan
        row = dict(model=mn, rule=rule, n_blocks=len(g),
                   acc_mean=g.acc.mean(), acc_std=g.acc.std(ddof=1),
                   bacc_mean=g.bacc.mean(), bacc_std=g.bacc.std(ddof=1),
                   f1_mean=g.f1.mean(), f1_std=g.f1.std(ddof=1),
                   delta_bacc_vs_argmax=d_bacc)
        sub = pc[(pc.model == mn) & (pc.rule == rule)]
        for cls in ("DF", "SCC", "NE", "MM"):
            row["recall_" + cls] = sub[sub.cls == cls].recall.mean()
        summ_rows.append(row)
    summ = pd.DataFrame(summ_rows)
    summ.to_csv(OUT / "step17_summary.csv", index=False, float_format="%.6f")

    # ------------------------------------------------------------- tests
    tests = pd.DataFrame()
    if complete_models and not a.skip_tests:
        fam_rows = []
        for mn in complete_models:
            fam_tag = "rf" if mn == "RF" else "xgb"   # rf_v2_9 / xgb_v2_9
            base = folds[(folds.model == mn) & (folds.rule == "argmax")].sort_values("split")
            assert len(base) == len(splits) and \
                (base.split.values == np.arange(len(splits))).all(), mn
            # main family: 3 controls x 3 metrics = 9
            for rule in ("balanced", "soft", "alpha"):
                g = folds[(folds.model == mn) & (folds.rule == rule)].sort_values("split")
                assert len(g) == len(base), (mn, rule)
                for met in ("acc", "bacc", "f1"):
                    dm, tt, p = s1.corrected_ttest(g[met].values, base[met].values,
                                                   n_train, n_test)
                    fam_rows.append(dict(
                        family=fam_tag + "_v2_9",
                        model=mn, control=rule, vs="argmax", metric=met,
                        a_mean=g[met].mean(), b_mean=base[met].mean(),
                        delta=dm, t=tt, p=p, in_family=1, descriptive=0))
            # auxiliary descriptive family: recall of DF/SCC/MM, 3 x 3 = 9
            for rule in ("balanced", "soft", "alpha"):
                gp = pc[(pc.model == mn) & (pc.rule == rule)].sort_values(["split", "cls"])
                gb = pc[(pc.model == mn) & (pc.rule == "argmax")].sort_values(["split", "cls"])
                for cls in RARE:
                    rv = gp[gp.cls == cls].recall.values
                    rb = gb[gb.cls == cls].recall.values
                    dm, tt, p = s1.corrected_ttest(rv, rb, n_train, n_test)
                    fam_rows.append(dict(
                        family=fam_tag + "_desc",
                        model=mn, control=rule, vs="argmax",
                        metric="recall_" + cls,
                        a_mean=rv.mean(), b_mean=rb.mean(),
                        delta=dm, t=tt, p=p, in_family=0, descriptive=1))
        tests = pd.DataFrame(fam_rows)
        tests["p_holm"] = np.nan
        for fam, g in tests.groupby("family", sort=False):
            tests.loc[g.index, "p_holm"] = holm(g.p.values)
        tests["significant_05"] = np.where(tests.in_family == 1,
                                           tests.p_holm < 0.05, False)
        tests = tests[["family", "model", "control", "vs", "metric",
                       "a_mean", "b_mean", "delta", "t", "p", "p_holm",
                       "in_family", "descriptive", "significant_05"]]
        tests.round(6).to_csv(OUT / "step17_tests.csv", index=False)

    # ---------------------------------------------------------------- OOF
    oof.to_csv(OUT / "step17_oof.csv", index=False, float_format="%.8f")

    # -------------------------------------------------------------- report
    print("\n[summary] %d rows (models: %s)"
          % (len(summ), ",".join(complete_models)), flush=True)
    print(summ.round(4).to_string(index=False), flush=True)
    print("\n[alpha] distribution of selected alpha per model", flush=True)
    for mn in complete_models:
        sub = alpha_df[alpha_df.model == mn]
        dist = {("%g" % a): int((sub.alpha == a).sum()) for a in ALPHAS}
        print("  %s: %s | mean inner bacc (chosen) = %.4f | mean alpha = %.4f"
              % (mn, dist, sub.inner_bacc.mean(), sub.alpha.mean()), flush=True)
    if len(tests):
        print("\n[tests] main families (in_family=1), sorted by p_holm",
              flush=True)
        main_t = tests[tests.in_family == 1].sort_values("p_holm")
        print(main_t[["family", "model", "control", "metric", "a_mean",
                      "b_mean", "delta", "p", "p_holm",
                      "significant_05"]].round(4).to_string(index=False),
              flush=True)
        print("[tests] significant after Holm (p_holm<0.05): %d of %d main; "
              "auxiliary descriptive: %d of %d"
              % (int(main_t.significant_05.sum()), len(main_t),
                 len(tests) - len(main_t), len(tests) - len(main_t)),
              flush=True)
    print("\n[files] step17_folds.csv, step17_per_class.csv, "
          "step17_summary.csv, step17_alpha_per_fold.csv"
          + (", step17_tests.csv" if len(tests) else "")
          + ", step17_oof.csv", flush=True)
    print("[done] total time %.1f min" % ((time.time() - t_start) / 60.0),
          flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise
