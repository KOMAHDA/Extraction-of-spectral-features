# -*- coding: utf-8 -*-
"""Step 15a (plan section "Step 15"): reproduce base results, save OOF
predictions and confusion matrices.

Run from the `normalisation` folder:
    ..\\venv\\Scripts\\python.exe step15a_reproduce.py

New files only (nothing existing is overwritten):
    results_step1\\step15a_folds.csv, step15a_summary.csv, step15a_oof.csv
    results_step1\\step15_repeat_metrics.csv
    results_step1\\step15_confusion_rf_h2.csv, step15_confusion_rf_h2_norm.csv
    results_step1\\step15_confusion_rf_base.csv, step15_confusion_rf_base_norm.csv
    results_step1\\step15_per_class.csv
    results_step1\\step15_mm_pr.csv, step15_mm_roc.csv, step15_mm_prroc.png
    results_step1\\step15_mm_errors.csv
"""
import hashlib
import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, auc, balanced_accuracy_score,
                             confusion_matrix, f1_score,
                             precision_recall_curve, precision_score,
                             recall_score, roc_curve)
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import step1_protocol as s1

warnings.filterwarnings("ignore")

SEED = s1.SEED
N_SPLITS, N_REPEATS = s1.N_SPLITS, s1.N_REPEATS
FOLDS_PER_REPEAT = N_SPLITS
OUT = s1.RESULTS_DIR


def snv(S):
    return (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-12)


def make_models():
    """Same parameters as s1.make_models(); SVM gets probability=True so that
    predict_proba is available (predict() itself is unchanged)."""
    return {
        "SVM": (lambda: SVC(kernel="rbf", C=1.0, gamma="scale",
                            class_weight="balanced", probability=True,
                            random_state=SEED), False),
        "RF": (lambda: RandomForestClassifier(
            n_estimators=200, class_weight="balanced",
            random_state=SEED, n_jobs=-1), False),
        "XGBoost_balanced": (lambda: XGBClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=5,
            subsample=0.8, colsample_bytree=0.8, objective="multi:softprob",
            eval_metric="mlogloss", random_state=SEED, n_jobs=-1), True),
    }


def proba_full(model, Z, n_classes):
    """predict_proba re-aligned to the global label order 0..n_classes-1."""
    P = model.predict_proba(Z)
    out = np.zeros((Z.shape[0], n_classes), dtype=float)
    for j, c in enumerate(model.classes_):
        out[:, int(c)] = P[:, j]
    return out


def main():
    t_start = time.time()
    ids, X, y, le = s1.load_all()
    classes = list(le.classes_)
    n_classes = len(classes)
    assert classes == ["BCC", "DF", "HE", "MM", "NE", "PP", "SCC", "SK"], classes

    # ---------------- feature matrices ----------------
    Xm = X["Med+ABCD"]
    n_spec = sum(c.startswith("wl_") for c in pd.read_csv(
        s1.FEATURES_DIR / s1.DATASETS["Med+ABCD"], sep=s1.CSV_SEP,
        nrows=0).columns)
    abcd = Xm[:, n_spec:]
    base_M = np.hstack([snv(Xm[:, :n_spec]), abcd])

    z = np.load(OUT / "step13_features.npz")
    tmed, disp = z["tmed"], z["disp"]
    assert tmed.shape == (len(ids), n_spec) and disp.shape[0] == len(ids), \
        (tmed.shape, disp.shape)
    # order check: recompute tmed for the first patient from pixels/*.npz
    PIX = OUT.parent / "pixels"
    zz = np.load(PIX / f"{ids[0]}.npz")
    S = zz["spectra"].astype(np.float64)
    b = S.mean(1)
    lo, hi = np.percentile(b, [5, 95])
    T = S[(b >= lo) & (b <= hi)]
    if len(T) < 20:
        T = S
    tmed0 = np.median(T, 0)
    d0 = float(np.abs(tmed0 - tmed[0]).max())
    print(f"[check] npz row order vs load_all: max|diff| ids[0]={d0:.3g} "
          f"({'OK' if d0 < 1e-9 else 'MISMATCH'})", flush=True)
    if d0 >= 1e-9:
        print("[stop] npz rows are not in load_all order", flush=True)
        sys.exit(2)

    h2_M = np.hstack([snv(tmed), abcd, disp])
    variants = {"base": base_M, "h2": h2_M}
    print(f"[features] base {base_M.shape}, h2 {h2_M.shape}", flush=True)

    splits = s1.get_splits(y, OUT / "splits.json")
    assert len(splits) == N_SPLITS * N_REPEATS, len(splits)
    models = make_models()

    # ---------------- 1) folds, OOF ----------------
    # proba buffers for repeat aggregation: config -> (50, n_pat, 8)
    CACHE = OUT / "step15a_probas.npz"
    p_folds, p_summ, p_oof = (OUT / "step15a_folds.csv",
                              OUT / "step15a_summary.csv",
                              OUT / "step15a_oof.csv")

    def ckey(feature_set, model_name):
        return f"{feature_set}__{model_name}"

    def save_cache():
        np.savez(CACHE, **{ckey(k[0], k[1]): v for k, v in proba_buf.items()})

    proba_buf = {}
    if CACHE.exists():
        z = np.load(CACHE)
        for mn in models:
            for fs in variants:
                if ckey(fs, mn) in z.files:
                    proba_buf[(fs, mn)] = z[ckey(fs, mn)]
        print(f"[cache] probas loaded for {len(proba_buf)} configs", flush=True)

    def run_config(feature_set, M, model_name, mk, weighted):
        t0 = time.time()
        chash = hashlib.sha1(
            f"{feature_set}|{model_name}|{SEED}|0:50".encode()).hexdigest()[:12]
        frows, orows = [], []
        Pbuf = np.full((len(splits), len(ids), n_classes), np.nan)
        for k, (tr, te) in enumerate(splits):
            sc = StandardScaler().fit(M[tr])
            kw = {"sample_weight": compute_sample_weight("balanced", y[tr])} \
                if weighted else {}
            model = mk().fit(sc.transform(M[tr]), y[tr], **kw)
            Zte = sc.transform(M[te])
            pred = model.predict(Zte)
            P = proba_full(model, Zte, n_classes)
            Pbuf[k, te] = P
            frows.append(dict(
                model=model_name, variant=feature_set, split=k,
                acc=accuracy_score(y[te], pred),
                bacc=balanced_accuracy_score(y[te], pred),
                f1=f1_score(y[te], pred, average="macro", zero_division=0)))
            for i, pidx in enumerate(te):
                row = dict(experiment_id="step15a", dataset_version="v467",
                           split_id=k, patient_id=ids[pidx],
                           true_class=classes[y[pidx]],
                           pred_class=classes[pred[i]])
                for c, name in enumerate(classes):
                    row[f"p_{name}"] = P[i, c]
                row.update(seed=SEED, feature_set=feature_set,
                           model=model_name, config_hash=chash)
                orows.append(row)
        print(f"[run] {model_name}/{feature_set}: {time.time()-t0:.0f}s",
              flush=True)
        return frows, orows, Pbuf

    if p_folds.exists() and p_summ.exists() and p_oof.exists():
        folds = pd.read_csv(p_folds)
        summ = pd.read_csv(p_summ)
        oof = pd.read_csv(p_oof)
        print(f"[cache] folds/summary/OOF loaded from disk "
              f"({len(folds)}/{len(summ)}/{len(oof)} rows)", flush=True)
    else:
        fold_rows, oof_rows = [], []
        for model_name, (mk, weighted) in models.items():
            for feature_set, M in variants.items():
                fr, orw, Pbuf = run_config(feature_set, M, model_name,
                                           mk, weighted)
                fold_rows += fr
                oof_rows += orw
                proba_buf[(feature_set, model_name)] = Pbuf
                save_cache()
        folds = pd.DataFrame(fold_rows)
        folds.to_csv(p_folds, index=False)
        summ = (folds.groupby(["model", "variant"], sort=False)
                [["acc", "bacc", "f1"]].mean().round(4).reset_index())
        summ.to_csv(p_summ, index=False)
        oof = pd.DataFrame(oof_rows)
        oof.to_csv(p_oof, index=False)
        print(f"[save] step15a_folds.csv ({len(folds)} rows), "
              f"step15a_summary.csv ({len(summ)} rows), "
              f"step15a_oof.csv ({len(oof)} rows)", flush=True)

    # RF probabilities are needed for the repeat aggregation below
    for feature_set, M in variants.items():
        if (feature_set, "RF") not in proba_buf:
            _, _, Pbuf = run_config(feature_set, M, "RF",
                                    models["RF"][0], models["RF"][1])
            proba_buf[(feature_set, "RF")] = Pbuf
            save_cache()

    # ---------------- verification against the report ----------------
    refs = {  # (model, variant) -> {metric: value}
        ("RF", "base"): dict(acc=0.3869, bacc=0.2959, f1=0.2853),
        ("RF", "h2"): dict(acc=0.4087, bacc=0.3343, f1=0.3177),
        ("SVM", "base"): dict(acc=0.3496, bacc=0.2852, f1=0.2754),
        ("XGBoost_balanced", "base"): dict(acc=0.4081, bacc=0.2982, f1=0.2875),
        ("SVM", "h2"): dict(acc=0.3554, bacc=0.3062, f1=0.2917),
        ("XGBoost_balanced", "h2"): dict(acc=0.4210, bacc=0.3201, f1=0.3091),
    }
    ref_delta = {("SVM", "bacc"): 0.0210, ("RF", "bacc"): 0.0383,
                 ("XGBoost_balanced", "bacc"): 0.0219}
    lookup = {(r.model, r.variant): dict(acc=r.acc, bacc=r.bacc, f1=r.f1)
              for r in summ.itertuples()}
    worst, bad = 0.0, []
    print("[verify] fact vs report (tolerance 0.005, stop at >0.01)")
    print(f"{'config':28s} {'metric':6s} {'fact':>8s} {'report':>8s} {'diff':>8s}")
    for key, mets in refs.items():
        for met, val in mets.items():
            fact = float(lookup[key][met])
            d = abs(fact - val)
            worst = max(worst, d)
            flag = "OK" if d <= 0.005 else ("WARN" if d <= 0.01 else "FAIL")
            if d > 0.01:
                bad.append((key, met, fact, val, d))
            print(f"{key[0]+'/'+key[1]:28s} {met:6s} {fact:8.4f} "
                  f"{val:8.4f} {fact-val:+8.4f} {flag}")
    for (mn, met), val in ref_delta.items():
        fact = float(lookup[(mn, "h2")][met] - lookup[(mn, "base")][met])
        d = abs(fact - val)
        worst = max(worst, d)
        flag = "OK" if d <= 0.005 else ("WARN" if d <= 0.01 else "FAIL")
        if d > 0.01:
            bad.append(((mn, "delta"), met, fact, val, d))
        print(f"{mn+'/delta':28s} {met:6s} {fact:8.4f} {val:8.4f} "
              f"{fact-val:+8.4f} {flag}")
    print(f"[verify] worst absolute deviation = {worst:.4f}")
    if bad:
        print("[stop] deviation > 0.01 vs report, downstream artefacts "
              "NOT written:", flush=True)
        for item in bad:
            print("   ", item, flush=True)
        sys.exit(2)
    print("[verify] all reference values reproduced", flush=True)

    # ---------------- 3) repeat aggregation, confusion matrices ----------------
    def repeat_probs(cfg, r):
        """Average each patient's probabilities over its test folds inside the
        repeat (in this protocol a patient is in exactly ONE test fold per
        repeat), return (n_pat, 8) probabilities."""
        buf = proba_buf[cfg]
        acc_p = np.zeros((len(ids), n_classes))
        cnt = np.zeros(len(ids))
        for k in range(r * FOLDS_PER_REPEAT, (r + 1) * FOLDS_PER_REPEAT):
            te = splits[k][1]
            acc_p[te] += buf[k, te]
            cnt[te] += 1
        assert (cnt > 0).all()
        return acc_p / cnt[:, None]

    rep_rows, pc_rows = [], []
    conf_avg = {}
    for feature_set in variants:
        cfg = (feature_set, "RF")
        confs, rep_mets = [], []
        for r in range(N_REPEATS):
            Pr = repeat_probs(cfg, r)
            pred = Pr.argmax(1)
            cm = confusion_matrix(y, pred, labels=range(n_classes))
            confs.append(cm)
            rep_mets.append(dict(
                repeat=r,
                acc=accuracy_score(y, pred),
                bacc=balanced_accuracy_score(y, pred),
                f1=f1_score(y, pred, average="macro", zero_division=0),
                precision_MM=precision_score(
                    y, pred, labels=[3], average=None, zero_division=0)[0],
                recall_MM=recall_score(
                    y, pred, labels=[3], average=None, zero_division=0)[0]))
        cm_avg = np.mean(confs, axis=0)
        conf_avg[feature_set] = cm_avg
        dfc = pd.DataFrame(cm_avg, index=classes, columns=classes)
        dfc.round(3).to_csv(OUT / f"step15_confusion_rf_{feature_set}.csv")
        dfn = dfc.div(dfc.sum(axis=1), axis=0)
        dfn.round(4).to_csv(OUT / f"step15_confusion_rf_{feature_set}_norm.csv")

        dfm = pd.DataFrame(rep_mets)
        for r in range(N_REPEATS):
            for met in ("acc", "bacc", "f1", "precision_MM", "recall_MM"):
                rep_rows.append(dict(model="RF", variant=feature_set, repeat=r,
                                     metric=met,
                                     value=round(float(dfm.loc[r, met]), 4)))
        for met in ("acc", "bacc", "f1", "precision_MM", "recall_MM"):
            rep_rows.append(dict(model="RF", variant=feature_set, repeat="mean",
                                 metric=met,
                                 value=round(float(dfm[met].mean()), 4)))
        # per-class metrics averaged over repeats (uses averaged-prob argmax)
        for c, name in enumerate(classes):
            pr, rc, f1 = [], [], []
            for cm in confs:
                tp = cm[c, c]
                pr.append(tp / cm[:, c].sum() if cm[:, c].sum() else 0.0)
                rc.append(tp / cm[c].sum() if cm[c].sum() else 0.0)
                f1.append(2 * pr[-1] * rc[-1] / (pr[-1] + rc[-1])
                          if (pr[-1] + rc[-1]) else 0.0)
            pc_rows.append(dict(variant=feature_set, cls=name,
                                n=int(np.sum(cm_avg[c, :])),
                                precision=round(float(np.mean(pr)), 4),
                                recall=round(float(np.mean(rc)), 4),
                                f1=round(float(np.mean(f1)), 4)))
        print(f"[confusion] RF/{feature_set}: mean over {N_REPEATS} repeats "
              f"acc={dfm['acc'].mean():.4f} bacc={dfm['bacc'].mean():.4f} "
              f"f1={dfm['f1'].mean():.4f} "
              f"recall_MM={dfm['recall_MM'].mean():.4f} "
              f"precision_MM={dfm['precision_MM'].mean():.4f}", flush=True)

    pd.DataFrame(rep_rows).to_csv(OUT / "step15_repeat_metrics.csv", index=False)
    per_class = pd.DataFrame(pc_rows)
    per_class.to_csv(OUT / "step15_per_class.csv", index=False)
    print(f"[save] step15_confusion_rf_*.csv, step15_repeat_metrics.csv "
          f"({len(rep_rows)} rows), step15_per_class.csv ({len(per_class)} rows)",
          flush=True)

    # ---------------- 4) melanoma PR / ROC / error sources (RF+H2) ----------------
    oo = oof[(oof.feature_set == "h2") & (oof.model == "RF")]
    yb = (oo.true_class == "MM").astype(int).values
    pmm = oo.p_MM.values
    prec, rec, thr = precision_recall_curve(yb, pmm)
    pr_auc = auc(rec, prec)
    fpr, tpr, thr2 = roc_curve(yb, pmm)
    roc_auc = auc(fpr, tpr)
    pd.DataFrame(dict(recall=rec[:-1], precision=prec[:-1],
                      threshold=thr)).to_csv(OUT / "step15_mm_pr.csv", index=False)
    pd.DataFrame(dict(fpr=fpr, tpr=tpr, threshold=thr2)).to_csv(
        OUT / "step15_mm_roc.csv", index=False)

    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
    ax[0].plot(rec, prec, lw=2, label=f"RF+H2 (AUC={pr_auc:.3f})")
    ax[0].set_xlabel("Recall"); ax[0].set_ylabel("Precision")
    ax[0].set_title("PR curve, MM vs rest (50 blocks OOF)")
    ax[0].legend(loc="lower left"); ax[0].grid(alpha=0.3)
    ax[1].plot(fpr, tpr, lw=2, label=f"RF+H2 (AUC={roc_auc:.3f})")
    ax[1].plot([0, 1], [0, 1], "k--", lw=1)
    ax[1].set_xlabel("FPR"); ax[1].set_ylabel("TPR")
    ax[1].set_title("ROC curve, MM vs rest (50 blocks OOF)")
    ax[1].legend(loc="lower right"); ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "step15_mm_prroc.png", dpi=150)
    plt.close(fig)

    # error sources: where true MM go, and who is predicted as MM
    pred_cl = oo.pred_class.values
    true_cl = oo.true_class.values
    err = []
    n_true_mm = int((true_cl == "MM").sum())
    for c in classes:
        n = int(((true_cl == "MM") & (pred_cl == c)).sum())
        err.append(dict(direction="true_MM_predicted_as", true_class="MM",
                        pred_class=c, count=n,
                        share=round(n / n_true_mm, 4) if n_true_mm else np.nan))
    n_pred_mm = int((pred_cl == "MM").sum())
    for c in classes:
        n = int(((pred_cl == "MM") & (true_cl == c)).sum())
        err.append(dict(direction="predicted_MM_from", true_class=c,
                        pred_class="MM", count=n,
                        share=round(n / n_pred_mm, 4) if n_pred_mm else np.nan))
    pd.DataFrame(err).to_csv(OUT / "step15_mm_errors.csv", index=False)
    print(f"[save] step15_mm_pr.csv, step15_mm_roc.csv, step15_mm_prroc.png, "
          f"step15_mm_errors.csv | PR_AUC={pr_auc:.4f} ROC_AUC={roc_auc:.4f} "
          f"rows={len(oo)} true_MM={n_true_mm} pred_MM={n_pred_mm}", flush=True)

    # ---------------- 5) hypothesis: MM recall growth without false alarms ----
    print("[hypothesis] recall/precision MM, RF base vs H2 (mean over 10 repeats)")
    piv = per_class[per_class.cls == "MM"][["variant", "recall", "precision"]]
    print(piv.to_string(index=False))
    r_base = float(piv[piv.variant == "base"].recall.iloc[0])
    r_h2 = float(piv[piv.variant == "h2"].recall.iloc[0])
    p_base = float(piv[piv.variant == "base"].precision.iloc[0])
    p_h2 = float(piv[piv.variant == "h2"].precision.iloc[0])
    print(f"[hypothesis] recall_MM {r_base:.4f} -> {r_h2:.4f} "
          f"(delta {r_h2-r_base:+.4f}); precision_MM {p_base:.4f} -> "
          f"{p_h2:.4f} (delta {p_h2-p_base:+.4f})")
    if r_h2 > r_base and p_h2 >= p_base - 0.01:
        print("[hypothesis] SUPPORTED: recall MM grows without precision loss")
    elif r_h2 > r_base:
        print("[hypothesis] PARTIAL: recall grows but precision drops >0.01")
    else:
        print("[hypothesis] NOT SUPPORTED: recall MM did not grow")
    print(f"[done] total time {time.time()-t_start:.0f}s")


if __name__ == "__main__":
    main()
