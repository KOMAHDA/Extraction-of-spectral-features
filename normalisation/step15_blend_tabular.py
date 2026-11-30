import time
import numpy as np, pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight
from statsmodels.stats.multitest import multipletests
import step1_protocol as s1

def snv(S): return (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-12)

ids, X, y, le = s1.load_all()
hdr = pd.read_csv(s1.FEATURES_DIR / s1.DATASETS["Med+ABCD"], sep=s1.CSV_SEP, nrows=0).columns
n_spec = sum(c.startswith("wl_") for c in hdr)
abcd = X["Med+ABCD"][:, n_spec:]
z13 = np.load(s1.RESULTS_DIR / "step13_features.npz")
H2 = np.hstack([snv(z13["tmed"]), abcd, z13["disp"]])

splits = s1.get_splits(y, s1.RESULTS_DIR / "splits.json")
n_train = np.mean([len(t) for t, _ in splits]); n_test = np.mean([len(e) for _, e in splits])
models = s1.make_models()
mk_rf, mk_xgb = models["RF"][0], models["XGBoost"][0]
mets = ("acc", "bacc", "f1macro")

def metrics(yt, pred):
    return dict(acc=accuracy_score(yt, pred), bacc=balanced_accuracy_score(yt, pred),
                f1macro=f1_score(yt, pred, average="macro", zero_division=0))

rows = {k: [] for k in ("RF", "XGB", "SVM", "B1_rf_xgb", "B2_rf_xgb_svm")}
saved_probs = {}
t0 = time.time()

for k, (tr, te) in enumerate(splits):
    sc = StandardScaler().fit(H2[tr])
    Xtr, Xte = sc.transform(H2[tr]), sc.transform(H2[te])
    w = compute_sample_weight("balanced", y[tr])

    p_rf = mk_rf().fit(Xtr, y[tr]).predict_proba(Xte)
    p_xgb = mk_xgb().fit(Xtr, y[tr], sample_weight=w).predict_proba(Xte)
    svm = SVC(kernel="rbf", class_weight="balanced", probability=True, random_state=s1.SEED)
    p_svm = svm.fit(Xtr, y[tr]).predict_proba(Xte)

    preds = {
        "RF": p_rf.argmax(1),
        "XGB": p_xgb.argmax(1),
        "SVM": p_svm.argmax(1),
        "B1_rf_xgb": (0.5 * p_rf + 0.5 * p_xgb).argmax(1),
        "B2_rf_xgb_svm": ((p_rf + p_xgb + p_svm) / 3.0).argmax(1),
    }
    for name, pr in preds.items():
        rows[name].append(dict(split=k, **metrics(y[te], pr)))
    if 30 <= k < 45:
        saved_probs[f"rf_{k}"] = p_rf; saved_probs[f"xgb_{k}"] = p_xgb; saved_probs[f"svm_{k}"] = p_svm
    if (k + 1) % 10 == 0:
        print(f"блоков: {k+1}/50 ({time.time()-t0:.0f} c)", flush=True)

np.savez(s1.RESULTS_DIR / "step15_tabular_probs_b30-45.npz", **saved_probs)
dfs = {name: pd.DataFrame(r) for name, r in rows.items()}
summ = [dict(model=name, **df[list(mets)].mean().round(4).to_dict()) for name, df in dfs.items()]
print("\nСводка (50 блоков, H2):")
print(pd.DataFrame(summ).to_string(index=False))
pd.DataFrame(summ).to_csv(s1.RESULTS_DIR / "step15_blend_summary.csv", index=False)

res = []
base = dfs["RF"]
for bname in ("B1_rf_xgb", "B2_rf_xgb_svm"):
    df = dfs[bname]
    df.to_csv(s1.RESULTS_DIR / f"step15_{bname}_b0-50.csv", index=False)
    for met in mets:
        dl, t, p = s1.corrected_ttest(df[met].values, base[met].values, n_train, n_test)
        res.append(dict(blend=bname, metric=met, new=df[met].mean(), base=base[met].mean(), delta=dl, p=p))
res = pd.DataFrame(res); res["p_holm"] = multipletests(res.p, method="holm")[1]
res.round(4).to_csv(s1.RESULTS_DIR / "step15_blend_tests.csv", index=False)
print("\n(семейство: 2 бленда × 3 метрики = 6 тестов против RF на H2)")
print(res.round(4).to_string(index=False))