import numpy as np, pandas as pd
from statsmodels.stats.multitest import multipletests
import step1_protocol as s1

ids, X, y, le = s1.load_all()
splits = s1.get_splits(y, s1.RESULTS_DIR / "splits.json")
n_train = np.mean([len(t) for t, _ in splits]); n_test = np.mean([len(e) for _, e in splits])
variants = ["H1_trim", "H2_trim+disp", "H3_trim+idx", "H4_pca15"]
base_files = {"SVM": "SNV_ABCD_SVM", "RF": "SNV_ABCD_RF", "XGBoost_balanced": "SNV_ABCD_XGBoost_balanced"}
mets = ("acc", "bacc", "f1macro")
rows = []
for m, bf in base_files.items():
    base = pd.read_csv(s1.RESULTS_DIR / f"per_split_{bf}.csv").set_index("split")
    for v in variants:
        df = pd.concat([pd.read_csv(s1.RESULTS_DIR / f"step13_{v}_{m}_b0-25.csv"),
                        pd.read_csv(s1.RESULTS_DIR / f"step13_{v}_{m}_b25-50.csv")]).sort_values("split")
        b = base.loc[df.split.values]
        for met in mets:
            dl, t, p = s1.corrected_ttest(df[met].values, b[met].values, n_train, n_test)
            rows.append(dict(model=m, variant=v, metric=met, new=df[met].mean(), base=b[met].mean(), delta=dl, p=p))
r = pd.DataFrame(rows); r["p_holm"] = multipletests(r.p, method="holm")[1]
r.round(4).to_csv(s1.RESULTS_DIR / "step13_tests_50blocks.csv", index=False)
print(r[r.variant == "H2_trim+disp"].round(4).to_string(index=False))
print("\nвсе варианты с p_holm < 0.2:"); print(r[r.p_holm < 0.2].round(4).to_string(index=False))