import argparse, time
import numpy as np, pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from statsmodels.stats.multitest import multipletests
import step1_protocol as s1

ap = argparse.ArgumentParser()
ap.add_argument("--blocks", default="0:25")
ap.add_argument("--only", default="")
a = ap.parse_args()
b0, b1 = map(int, a.blocks.split(":"))
EPS = 1e-6

def snv(S): return (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-12)

ids, X, y, le = s1.load_all()
hdr = pd.read_csv(s1.FEATURES_DIR / s1.DATASETS["Med+ABCD"], sep=s1.CSV_SEP, nrows=0).columns
n_spec = sum(c.startswith("wl_") for c in hdr)
Xm = X["Med+ABCD"]; abcd = Xm[:, n_spec:]
base_X = np.hstack([snv(Xm[:, :n_spec]), abcd])
PIX = s1.RESULTS_DIR.parent / "pixels"

def idx_feats(R, wl):
    def band(lo, hi):
        m = (wl >= lo) & (wl <= hi); return R[m].mean()
    def at(w): return R[int(np.argmin(np.abs(wl - w)))]
    g = (at(542) + at(576)) / 2
    lg = lambda v: np.log(max(v, EPS))
    return [lg(band(650, 700)) - lg(band(730, 750)), lg(g) - lg(at(650)), lg(g) - lg(at(555))]

cache = s1.RESULTS_DIR / "step13_features.npz"
if cache.exists():
    z = np.load(cache); tmed, disp, idx = z["tmed"], z["disp"], z["idx"]
    print("признаки загружены из кэша")
else:
    tmed, disp, idx = [], [], []
    for i, pid in enumerate(ids):
        z = np.load(PIX / f"{pid}.npz"); S = z["spectra"].astype(np.float64); wl = z["wl"]
        b = S.mean(1); lo, hi = np.percentile(b, [5, 95])
        T = S[(b >= lo) & (b <= hi)]
        if len(T) < 20: T = S
        med = np.median(T, 0); p10, p90 = np.percentile(T, [10, 90], axis=0)
        q25, q75 = np.percentile(T, [25, 75], axis=0)
        m = np.maximum(med, EPS)
        disp.append(np.concatenate([(p10 / m)[::5], (p90 / m)[::5], ((q75 - q25) / m)[::5]]))
        idx.append(idx_feats(med, wl) + idx_feats(p90, wl))
        tmed.append(med)
        if i % 100 == 0: print("признаки:", i, "из", len(ids), flush=True)
    tmed, disp, idx = np.array(tmed), np.array(disp), np.array(idx)
    np.savez(cache, tmed=tmed, disp=disp, idx=idx)
print("форма: tmed", tmed.shape, "disp", disp.shape, "idx", idx.shape)

Bspec = snv(tmed)
variants = {
    "H1_trim": np.hstack([Bspec, abcd]),
    "H2_trim+disp": np.hstack([Bspec, abcd, disp]),
    "H3_trim+idx": np.hstack([Bspec, abcd, idx]),
    "H4_pca15": None,
}
if a.only: variants = {k: v for k, v in variants.items() if k == a.only}
splits = s1.get_splits(y, s1.RESULTS_DIR / "splits.json")
n_train = np.mean([len(t) for t, _ in splits]); n_test = np.mean([len(e) for _, e in splits])
models = s1.make_models()
runs = {"SVM": (models["SVM"][0], False), "RF": (models["RF"][0], False),
        "XGBoost_balanced": (models["XGBoost"][0], True)}
base_files = {"SVM": "SNV_ABCD_SVM", "RF": "SNV_ABCD_RF", "XGBoost_balanced": "SNV_ABCD_XGBoost_balanced"}
mets = ("acc", "bacc", "f1macro")

def run(vname, M, mk, w):
    rows = []
    for k in range(b0, b1):
        tr, te = splits[k]
        if vname == "H4_pca15":
            pca = PCA(15, random_state=s1.SEED).fit(Bspec[tr])
            Ztr = np.hstack([pca.transform(Bspec[tr]), abcd[tr]]); Zte = np.hstack([pca.transform(Bspec[te]), abcd[te]])
        else:
            Ztr, Zte = M[tr], M[te]
        sc = StandardScaler().fit(Ztr)
        kw = {"sample_weight": compute_sample_weight("balanced", y[tr])} if w else {}
        pred = mk().fit(sc.transform(Ztr), y[tr], **kw).predict(sc.transform(Zte))
        rows.append(dict(split=k, acc=accuracy_score(y[te], pred), bacc=balanced_accuracy_score(y[te], pred),
                         f1macro=f1_score(y[te], pred, average="macro", zero_division=0)))
    return pd.DataFrame(rows)

res, summ = [], []
for mname, (mk, w) in runs.items():
    base = pd.read_csv(s1.RESULTS_DIR / f"per_split_{base_files[mname]}.csv").sort_values("split").iloc[b0:b1]
    summ.append(dict(model=mname, variant="BASE_SNV+ABCD", **base[list(mets)].mean().round(4).to_dict()))
    for vname, M in variants.items():
        t0 = time.time()
        df = run(vname, M, mk, w)
        df.to_csv(s1.RESULTS_DIR / f"step13_{vname}_{mname}_b{b0}-{b1}.csv", index=False)
        summ.append(dict(model=mname, variant=vname, **df[list(mets)].mean().round(4).to_dict()))
        for met in mets:
            dl, t, p = s1.corrected_ttest(df[met].values, base[met].values, n_train, n_test)
            res.append(dict(model=mname, variant=vname, metric=met, new=df[met].mean(), base=base[met].mean(), delta=dl, p=p))
        print(f"{mname} / {vname}: {df[list(mets)].mean().round(4).to_dict()} ({time.time()-t0:.0f} c)", flush=True)

pd.DataFrame(summ).to_csv(s1.RESULTS_DIR / f"step13_summary_b{b0}-{b1}.csv", index=False)
print(pd.DataFrame(summ).to_string(index=False))
res = pd.DataFrame(res); res["p_holm"] = multipletests(res.p, method="holm")[1]
res.round(4).to_csv(s1.RESULTS_DIR / f"step13_tests_b{b0}-{b1}.csv", index=False)
print("\n(семейство: 4 варианта × 3 модели × 3 метрики = 36 тестов)")
print(res.round(4).to_string(index=False))