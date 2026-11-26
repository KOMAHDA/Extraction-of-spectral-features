import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             confusion_matrix, recall_score, precision_score)
from statsmodels.stats.multitest import multipletests
import step1_protocol as s1

N_REP = 3
ids, X, y, le = s1.load_all()
hdr = pd.read_csv(s1.FEATURES_DIR / s1.DATASETS["Med+ABCD"], sep=s1.CSV_SEP, nrows=0).columns
n_spec = sum(c.startswith("wl_") for c in hdr)
M = X["Med+ABCD"]
S, A = M[:, :n_spec], M[:, n_spec:]
S = (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-12)
variants = {"ABCD": A, "SNV": S, "SNV+ABCD": np.hstack([S, A])}
splits = s1.get_splits(y, s1.RESULTS_DIR / "splits.json")[: N_REP * s1.N_SPLITS]
n_train = np.mean([len(a) for a, _ in splits]); n_test = np.mean([len(b) for _, b in splits])
K = len(le.classes_)

print("число пациентов по классам:")
print(pd.Series(le.inverse_transform(y)).value_counts().to_string())

rows, preds = [], {v: [] for v in variants}
for k, (tr, te) in enumerate(splits):
    for v, F in variants.items():
        m = RandomForestClassifier(n_estimators=500, class_weight="balanced_subsample",
                                   random_state=s1.SEED, n_jobs=-1).fit(F[tr], y[tr])
        p = m.predict(F[te])
        preds[v].append(pd.DataFrame({"idx": te, "true": y[te], "pred": p}))
        rows.append(dict(variant=v, split=k, acc=accuracy_score(y[te], p),
                         bacc=balanced_accuracy_score(y[te], p),
                         f1macro=f1_score(y[te], p, average="macro", zero_division=0)))
df = pd.DataFrame(rows); df.to_csv(s1.RESULTS_DIR / "step7_folds.csv", index=False)
print(df.groupby("variant")[["acc", "bacc", "f1macro"]].agg(["mean", "std"]).round(4))

res = []
for v in ("ABCD", "SNV"):
    for met in ("acc", "bacc", "f1macro"):
        a = df[df.variant == v].sort_values("split")[met].values
        b = df[df.variant == "SNV+ABCD"].sort_values("split")[met].values
        d, t, p = s1.corrected_ttest(a, b, n_train, n_test)
        res.append(dict(variant=v, vs="SNV+ABCD", metric=met, mean=a.mean(),
                        ref=b.mean(), delta=d, t=t, p=p))
r = pd.DataFrame(res); r["p_holm"] = multipletests(r.p, method="holm")[1]
r.round(4).to_csv(s1.RESULTS_DIR / "step7_variant_tests.csv", index=False)
print(r.round(4).to_string(index=False))

names = list(le.classes_)
for v in variants:
    d = pd.concat(preds[v])
    cm = confusion_matrix(d.true, d.pred, labels=range(K))
    pd.DataFrame(cm, index=names, columns=names).to_csv(s1.RESULTS_DIR / f"step7_confusion_{v}.csv")
    rep = pd.DataFrame({"n_patients": np.bincount(y, minlength=K),
        "recall": recall_score(d.true, d.pred, labels=range(K), average=None, zero_division=0),
        "precision": precision_score(d.true, d.pred, labels=range(K), average=None, zero_division=0)},
        index=names).round(3)
    rep.to_csv(s1.RESULTS_DIR / f"step7_per_class_{v}.csv")
    print(f"\n{v}: recall/precision по классам"); print(rep.to_string())
print("\nматрица ошибок SNV+ABCD (строки = истина):")
print(pd.read_csv(s1.RESULTS_DIR / "step7_confusion_SNV+ABCD.csv", index_col=0).to_string())