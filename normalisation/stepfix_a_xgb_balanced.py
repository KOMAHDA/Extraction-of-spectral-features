import numpy as np, pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from statsmodels.stats.multitest import multipletests
from xgboost import XGBClassifier
import step1_protocol as s1

def snv(S): return (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-12)

ids, X, y, le = s1.load_all()
K = len(le.classes_)
hdr = pd.read_csv(s1.FEATURES_DIR / s1.DATASETS["Med+ABCD"], sep=s1.CSV_SEP, nrows=0).columns
n_spec = sum(c.startswith("wl_") for c in hdr)
Xm = X["Med+ABCD"]
Xs = np.hstack([snv(Xm[:, :n_spec]), Xm[:, n_spec:]])
splits = s1.get_splits(y, s1.RESULTS_DIR / "splits.json")
n_train = np.mean([len(t) for t, _ in splits]); n_test = np.mean([len(e) for _, e in splits])

rows, preds = [], []
for k, (tr, te) in enumerate(splits):
    sc = StandardScaler().fit(Xs[tr])
    m = XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=5, subsample=0.8,
                      colsample_bytree=0.8, objective="multi:softprob", eval_metric="mlogloss",
                      random_state=s1.SEED, n_jobs=-1)
    m.fit(sc.transform(Xs[tr]), y[tr], sample_weight=compute_sample_weight("balanced", y[tr]))
    p = m.predict(sc.transform(Xs[te]))
    rows.append(dict(split=k, acc=accuracy_score(y[te], p), bacc=balanced_accuracy_score(y[te], p),
                     f1macro=f1_score(y[te], p, average="macro", zero_division=0)))
    preds.append(pd.DataFrame({"true": y[te], "pred": p}))
    if k % 10 == 9: print("блок", k + 1, "из", len(splits))
df = pd.DataFrame(rows)
df.to_csv(s1.RESULTS_DIR / "per_split_SNV_ABCD_XGBoost_balanced.csv", index=False)

d = pd.concat(preds)
rec = pd.Series(recall_score(d.true, d.pred, labels=range(K), average=None, zero_division=0),
                index=le.classes_).round(3)
rec.to_csv(s1.RESULTS_DIR / "stepfixA_recall.csv"); print("recall:", rec.to_dict())

refs = {m: pd.read_csv(s1.RESULTS_DIR / f"per_split_SNV_ABCD_{m}.csv").sort_values("split")
        for m in ("XGBoost", "RF", "SVM")}
mets = ("acc", "bacc", "f1macro")
for name, sl in (("все 50", slice(0, 50)), ("15:30", slice(15, 30)), ("30:45", slice(30, 45))):
    print(f"\nсредние, блоки {name}:")
    print(" XGB balanced:", df.iloc[sl][list(mets)].mean().round(4).to_dict())
    for m, r in refs.items(): print(f" {m}:", r.iloc[sl][list(mets)].mean().round(4).to_dict())

res = []
for m, r in refs.items():
    for met in mets:
        dl, t, p = s1.corrected_ttest(df[met].values, r[met].values, n_train, n_test)
        res.append(dict(reference=m, metric=met, balanced=df[met].mean(), ref=r[met].mean(), delta=dl, p=p))
res = pd.DataFrame(res); res["p_holm"] = multipletests(res.p, method="holm")[1]
res.round(4).to_csv(s1.RESULTS_DIR / "stepfixA_tests.csv", index=False)
print("\n(семейство: 3 эталона × 3 метрики = 9 тестов, 50 блоков)")
print(res.round(4).to_string(index=False))