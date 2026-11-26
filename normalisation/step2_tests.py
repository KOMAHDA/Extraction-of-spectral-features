import numpy as np, pandas as pd
from statsmodels.stats.multitest import multipletests
import step1_protocol as s1

def snv(S):  return (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-12)
def sumn(S): return S / (S.sum(1, keepdims=True) + 1e-12)
def mm(S):
    lo, hi = S.min(1, keepdims=True), S.max(1, keepdims=True)
    return (S - lo) / (hi - lo + 1e-12)

def build(Xm, n_spec):
    S, A = Xm[:, :n_spec], Xm[:, n_spec:]
    lvl = np.hstack([S.mean(1, keepdims=True), S.std(1, keepdims=True)])
    return {
        "SNV+ABCD": np.hstack([snv(S), A]),
        "SNV+level+ABCD": np.hstack([snv(S), lvl, A]),
        "Sum+ABCD": np.hstack([sumn(S), A]),
        "MinMax+ABCD": np.hstack([mm(S), A]),
    }

ids, X, y, le = s1.load_all()
splits = s1.get_splits(y, s1.RESULTS_DIR / "splits.json")
n_train = np.mean([len(tr) for tr, _ in splits])
n_test = np.mean([len(te) for _, te in splits])

hdr = pd.read_csv(s1.FEATURES_DIR / s1.DATASETS["Med+ABCD"], sep=s1.CSV_SEP, nrows=0).columns
n_spec = sum(c.startswith("wl_") for c in hdr)
feats = build(X["Med+ABCD"], n_spec)
models = s1.make_models()

base = {}
for m in models:
    f = s1.RESULTS_DIR / f"per_split_{'Med+ABCD'.replace('+','_')}_{m}.csv"
    base[m] = pd.read_csv(f)

rows, summ = [], []
for v, Xv in feats.items():
    for m, (mk, w) in models.items():
        print("Считаю", v, m)
        d = s1.run_one(Xv, y, mk, w, splits)
        d.to_csv(s1.RESULTS_DIR / f"per_split_{v.replace('+','_')}_{m}.csv", index=False)
        summ.append({"variant": v, "model": m,
                     **{f"{k}_mean": d[k].mean() for k in ("acc","bacc","f1macro")}})
        for k in ("acc", "bacc", "f1macro"):
            dm, t, p = s1.corrected_ttest(d[k], base[m][k], n_train, n_test)
            rows.append(dict(model=m, metric=k, variant=v, delta=dm, t=t, p=p))

r = pd.DataFrame(rows)
r["p_holm"] = multipletests(r.p, method="holm")[1]
r.round(4).to_csv(s1.RESULTS_DIR / "step2_tests.csv", index=False)
pd.DataFrame(summ).round(4).to_csv(s1.RESULTS_DIR / "step2_summary_check.csv", index=False)
print(pd.DataFrame(summ).round(4).to_string(index=False))
print(r.round(4).to_string(index=False))