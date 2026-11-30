import numpy as np, pandas as pd
from statsmodels.stats.multitest import multipletests
import step1_protocol as s1

def snv(S): return (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-12)

ids, X, y, le = s1.load_all()
hdr = pd.read_csv(s1.FEATURES_DIR / s1.DATASETS["Med+ABCD"], sep=s1.CSV_SEP, nrows=0).columns
n_spec = sum(c.startswith("wl_") for c in hdr)
Xs = snv(X["Med+ABCD"][:, :n_spec])
splits = s1.get_splits(y, s1.RESULTS_DIR / "splits.json")
n_train = np.mean([len(t) for t, _ in splits]); n_test = np.mean([len(e) for _, e in splits])
models = s1.make_models()
runs = {"SVM": (models["SVM"][0], False), "RF": (models["RF"][0], False),
        "XGBoost": (models["XGBoost"][0], False), "XGBoost_balanced": (models["XGBoost"][0], True)}
ref_file = {"SVM": "SNV_ABCD_SVM", "RF": "SNV_ABCD_RF", "XGBoost": "SNV_ABCD_XGBoost",
            "XGBoost_balanced": "SNV_ABCD_XGBoost_balanced"}
mets = ("acc", "bacc", "f1macro")
res = []
for name, (mk, w) in runs.items():
    print("Считаю", name, flush=True)
    df = s1.run_one(Xs, y, mk, w, splits)
    df.to_csv(s1.RESULTS_DIR / f"per_split_SNV_only_{name}.csv", index=False)
    ref = pd.read_csv(s1.RESULTS_DIR / f"per_split_{ref_file[name]}.csv").sort_values("split")
    for lab, sl in (("все 50", slice(0, 50)), ("15:30", slice(15, 30)), ("30:45", slice(30, 45))):
        print(f"  {name}, блоки {lab}: SNV-only", df.iloc[sl][list(mets)].mean().round(4).to_dict(),
              "| SNV+ABCD", ref.iloc[sl][list(mets)].mean().round(4).to_dict())
    for met in mets:
        dl, t, p = s1.corrected_ttest(df[met].values, ref[met].values, n_train, n_test)
        res.append(dict(model=name, metric=met, snv_only=df[met].mean(), snv_abcd=ref[met].mean(), delta=dl, p=p))
res = pd.DataFrame(res); res["p_holm"] = multipletests(res.p, method="holm")[1]
res.round(4).to_csv(s1.RESULTS_DIR / "stepfixC_tests.csv", index=False)
print("\n(семейство: 4 модели × 3 метрики = 12 тестов, 50 блоков)")
print(res.round(4).to_string(index=False))