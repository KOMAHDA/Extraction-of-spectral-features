import sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
import step1_protocol as s1

NB = int(sys.argv[1]) if len(sys.argv) > 1 else 25
FR = [0.2, 0.4, 0.6, 0.8, 1.0]

def snv(S): return (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-12)

ids, X, y, le = s1.load_all()
hdr = pd.read_csv(s1.FEATURES_DIR / s1.DATASETS["Med+ABCD"], sep=s1.CSV_SEP, nrows=0).columns
n_spec = sum(c.startswith("wl_") for c in hdr)
Xm = X["Med+ABCD"]; Xs = np.hstack([snv(Xm[:, :n_spec]), Xm[:, n_spec:]])
splits = s1.get_splits(y, s1.RESULTS_DIR / "splits.json")[:NB]
models = s1.make_models()
runs = {"RF": (models["RF"][0], False), "XGBoost_balanced": (models["XGBoost"][0], True)}

def subset(tr, frac, k):
    rs = np.random.RandomState(s1.SEED + k)
    out = []
    for c in np.unique(y[tr]):
        ic = rs.permutation(tr[y[tr] == c])
        out.append(ic[:max(1, int(round(frac * len(ic))))])
    return np.concatenate(out)

rows = []
for name, (mk, w) in runs.items():
    print("Считаю", name, flush=True)
    for k, (tr, te) in enumerate(splits):
        for fr in FR:
            sub = tr if fr == 1.0 else subset(tr, fr, k)
            sc = StandardScaler().fit(Xs[sub])
            kw = {"sample_weight": compute_sample_weight("balanced", y[sub])} if w else {}
            pred = mk().fit(sc.transform(Xs[sub]), y[sub], **kw).predict(sc.transform(Xs[te]))
            rows.append(dict(model=name, fold=k, frac=fr, n_train=len(sub),
                             acc=accuracy_score(y[te], pred), bacc=balanced_accuracy_score(y[te], pred),
                             f1macro=f1_score(y[te], pred, average="macro", zero_division=0)))
        if k % 5 == 4: print("  блок", k + 1, "из", len(splits), flush=True)
df = pd.DataFrame(rows); df.to_csv(s1.RESULTS_DIR / "step12_learning_curve_folds.csv", index=False)

g = df.groupby(["model", "frac"]).agg(n_train=("n_train", "mean"),
    acc=("acc", "mean"), bacc=("bacc", "mean"), bacc_sd=("bacc", "std"), f1macro=("f1macro", "mean")).round(4)
g.to_csv(s1.RESULTS_DIR / "step12_learning_curve_summary.csv"); print(g.to_string())

piv = df.pivot_table(index=["model", "fold"], columns="frac", values="bacc")
for m in runs:
    d = (piv.loc[m][1.0] - piv.loc[m][0.8])
    print(f"{m}: bacc(100%) - bacc(80%): среднее {d.mean():+.4f}, SD {d.std():.4f}, блоков {len(d)}")

plt.figure(figsize=(6, 4))
for m in runs:
    s = g.loc[m]
    plt.errorbar(s.n_train, s.bacc, yerr=s.bacc_sd / np.sqrt(len(splits)), marker="o", capsize=3, label=m)
plt.axhline(0.125, color="gray", ls="--", lw=1, label="случайный уровень")
plt.xlabel("Число обучающих пациентов"); plt.ylabel("Balanced accuracy")
plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
plt.savefig(s1.RESULTS_DIR / "step12_learning_curve.png", dpi=200)