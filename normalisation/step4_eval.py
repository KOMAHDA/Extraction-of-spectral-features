import numpy as np, pandas as pd
from itertools import combinations
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests
import step1_protocol as s1

def snv(S): return (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-12)

ids, X, y, le = s1.load_all()
splits = s1.get_splits(y, s1.RESULTS_DIR / "splits.json")
hdr = pd.read_csv(s1.FEATURES_DIR / s1.DATASETS["Med+ABCD"], sep=s1.CSV_SEP, nrows=0).columns
n_spec = sum(c.startswith("wl_") for c in hdr)
Xm = X["Med+ABCD"]
Xs = np.hstack([snv(Xm[:, :n_spec]), Xm[:, n_spec:]])
K = len(le.classes_); names = list(le.classes_)
models = s1.make_models()
per_rep = len(splits) // s1.N_REPEATS

def scores(model, Z):
    return model.predict_proba(Z) if hasattr(model, "predict_proba") and not hasattr(model, "decision_function") \
        else model.decision_function(Z)

cms, aucs, pred_all = {}, [], {}
for m, (mk, w) in models.items():
    print("Считаю", m)
    cm_sum = np.zeros((K, K))
    for r in range(s1.N_REPEATS):
        oof = np.full(len(y), -1)
        for k in range(r * per_rep, (r + 1) * per_rep):
            tr, te = splits[k]
            sc = StandardScaler().fit(Xs[tr])
            mod = mk().fit(sc.transform(Xs[tr]), y[tr])
            Zte = sc.transform(Xs[te])
            oof[te] = mod.predict(Zte)
            S = scores(mod, Zte)
            for c in range(K):
                yt = (y[te] == c).astype(int)
                if 0 < yt.sum() < len(yt):
                    aucs.append(dict(model=m, cls=names[c], fold=k, auc=roc_auc_score(yt, S[:, c])))
        cm_sum += confusion_matrix(y, oof, labels=range(K))
    cms[m] = cm_sum / s1.N_REPEATS
    pd.DataFrame(cms[m], index=names, columns=names).round(2).to_csv(
        s1.RESULTS_DIR / f"step4_confusion_{m}.csv")

rows = []
for m, cm in cms.items():
    for c in range(K):
        tp, sup, pr = cm[c, c], cm[c].sum(), cm[:, c].sum()
        rows.append(dict(model=m, cls=names[c], n=int(sup),
                         recall=tp / sup, precision=tp / pr if pr else np.nan))
pd.DataFrame(rows).round(3).to_csv(s1.RESULTS_DIR / "step4_per_class.csv", index=False)

a = pd.DataFrame(aucs).groupby(["model", "cls"])["auc"].agg(["mean", "std", "count"]).round(3)
a.to_csv(s1.RESULTS_DIR / "step4_auc_ovr.csv")

n_train = np.mean([len(tr) for tr, _ in splits]); n_test = np.mean([len(te) for _, te in splits])
ps = {m: pd.read_csv(s1.RESULTS_DIR / f"per_split_SNV_ABCD_{m}.csv") for m in models}
pr = []
for m1, m2 in combinations(models, 2):
    for k in ("acc", "bacc", "f1macro"):
        d, t, p = s1.corrected_ttest(ps[m1][k], ps[m2][k], n_train, n_test)
        pr.append(dict(pair=f"{m1} vs {m2}", metric=k, delta=d, t=t, p=p))
pr = pd.DataFrame(pr); pr["p_holm"] = multipletests(pr.p, method="holm")[1]
pr.round(4).to_csv(s1.RESULTS_DIR / "step4_model_pairs.csv", index=False)

print(pd.DataFrame(rows).round(3).to_string(index=False)); print(a); print(pr.round(4).to_string(index=False))