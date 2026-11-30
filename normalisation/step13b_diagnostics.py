import argparse
import numpy as np, pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests
import step1_protocol as s1

ap = argparse.ArgumentParser()
ap.add_argument("--blocks", default="30:45")
ap.add_argument("--mil", default="", help="CSV с поблочными метриками финального MIL (колонки split, acc, bacc, f1macro)")
a = ap.parse_args()
b0, b1 = map(int, a.blocks.split(":"))

def snv(S): return (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-12)

ids, X, y, le = s1.load_all()
hdr = pd.read_csv(s1.FEATURES_DIR / s1.DATASETS["Med+ABCD"], sep=s1.CSV_SEP, nrows=0).columns
n_spec = sum(c.startswith("wl_") for c in hdr)
Xm = X["Med+ABCD"]; abcd = Xm[:, n_spec:]
z = np.load(s1.RESULTS_DIR / "step13_features.npz")
tmed, disp = z["tmed"], z["disp"]
Bspec = snv(tmed)
base_X = np.hstack([snv(Xm[:, :n_spec]), abcd])
h2_X = np.hstack([Bspec, abcd, disp])
splits = s1.get_splits(y, s1.RESULTS_DIR / "splits.json")
n_train = np.mean([len(t) for t, _ in splits]); n_test = np.mean([len(e) for _, e in splits])
mk = s1.make_models()["RF"][0]
classes = list(le.classes_)

def cv(M):
    rows, yt, yp = [], [], []
    for k in range(b0, b1):
        tr, te = splits[k]
        sc = StandardScaler().fit(M[tr])
        p = mk().fit(sc.transform(M[tr]), y[tr]).predict(sc.transform(M[te]))
        rows.append(dict(split=k, acc=accuracy_score(y[te], p), bacc=balanced_accuracy_score(y[te], p),
                         f1macro=f1_score(y[te], p, average="macro", zero_division=0)))
        yt.append(y[te]); yp.append(p)
    cm = confusion_matrix(np.concatenate(yt), np.concatenate(yp), labels=range(len(classes)))
    return pd.DataFrame(rows), cm.diagonal() / cm.sum(1)

d_base, r_base = cv(base_X)
d_h2, r_h2 = cv(h2_X)
rec = pd.DataFrame({"class": classes, "recall_base": r_base, "recall_H2": r_h2})
rec["delta"] = rec.recall_H2 - rec.recall_base
rec["n_patients"] = np.bincount(y, minlength=len(classes))
print(f"\nRecall по классам, блоки {b0}-{b1-1}, RF:")
print(rec.round(3).to_string(index=False))
rec.round(4).to_csv(s1.RESULTS_DIR / f"step13b_recall_b{b0}-{b1}.csv", index=False)

wl = np.load(next((s1.RESULTS_DIR.parent / "pixels").glob("*.npz")))["wl"]
names = [f"spec_{w:.0f}" for w in wl[:n_spec]] + [f"abcd_{i}" for i in range(abcd.shape[1])]
for st in ("p10", "p90", "iqr"):
    names += [f"{st}_{w:.0f}" for w in wl[::5]]
sc = StandardScaler().fit(h2_X)
rf = mk().fit(sc.transform(h2_X), y)
imp = pd.Series(rf.feature_importances_, index=names)
grp = imp.groupby(lambda s: s.split("_")[0]).sum().sort_values(ascending=False)
print("\nСуммарная важность по группам признаков (RF, все пациенты):")
print(grp.round(3).to_string())
print("\nТоп-15 признаков:")
print(imp.sort_values(ascending=False).head(15).round(4).to_string())
imp.sort_values(ascending=False).round(5).to_csv(s1.RESULTS_DIR / "step13b_importance.csv")

if a.mil:
    mil = pd.read_csv(a.mil).sort_values("split").reset_index(drop=True)
    mil = mil[(mil.split >= b0) & (mil.split < b1)] if mil.split.min() < b0 else mil
    out = []
    for met in ("acc", "bacc", "f1macro"):
        dl, t, p = s1.corrected_ttest(d_h2[met].values, mil[met].values, n_train, n_test)
        out.append(dict(metric=met, RF_H2=d_h2[met].mean(), MIL=mil[met].mean(), delta=dl, p=p))
    out = pd.DataFrame(out); out["p_holm"] = multipletests(out.p, method="holm")[1]
    print("\nRF с признаками разброса против финального MIL (блоки", f"{b0}-{b1-1}):")
    print(out.round(4).to_string(index=False))
    out.round(4).to_csv(s1.RESULTS_DIR / f"step13b_vs_mil_b{b0}-{b1}.csv", index=False)
else:
    print("\n--mil не задан: сравнение с MIL пропущено")