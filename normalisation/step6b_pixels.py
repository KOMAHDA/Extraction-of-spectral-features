import sys, time
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from statsmodels.stats.multitest import multipletests
from xgboost import XGBClassifier
import step1_protocol as s1

GROUP = int(sys.argv[1]) if len(sys.argv) > 1 else 10
N_TRAIN, N_TEST, POOL = 100, 100, 2000
USE_ABCD, N_REP, SEED = True, 3, s1.SEED
PIX = s1.RESULTS_DIR.parent / "pixels"
TAG = f"G{GROUP}" + ("" if USE_ABCD else "_noABCD")

def snv(S): return (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-12)

ids, X, y, le = s1.load_all()
K = len(le.classes_)
hdr = pd.read_csv(s1.FEATURES_DIR / s1.DATASETS["Med+ABCD"], sep=s1.CSV_SEP, nrows=0).columns
n_spec = sum(c.startswith("wl_") for c in hdr)
ABCD = X["Med+ABCD"][:, n_spec:]
splits = s1.get_splits(y, s1.RESULTS_DIR / "splits.json")[: N_REP * s1.N_SPLITS]
n_train = np.mean([len(a) for a, _ in splits]); n_test = np.mean([len(b) for _, b in splits])

pool_rng = np.random.default_rng(SEED)
P = []
for pid in ids:
    s = np.load(PIX / f"{pid}.npz")["spectra"]
    if len(s) > POOL: s = s[pool_rng.choice(len(s), POOL, replace=False)]
    P.append(s)
print("загружено пациентов:", len(P))

def instances(idx, n_inst, rng):
    out = []
    for i in idx:
        pool = P[i]
        if GROUP == 1:
            e = pool[rng.choice(len(pool), n_inst, replace=len(pool) < n_inst)]
        else:
            e = pool[rng.integers(0, len(pool), (n_inst, GROUP))].mean(1)
        f = snv(e)
        if USE_ABCD: f = np.hstack([f, np.repeat(ABCD[i][None], n_inst, 0)])
        out.append(f)
    return np.vstack(out)

def models():
    return {
        "LogReg": lambda: LogisticRegression(C=1.0, class_weight="balanced", max_iter=500),
        "RF": lambda: RandomForestClassifier(n_estimators=200, min_samples_leaf=10,
                    class_weight="balanced_subsample", random_state=SEED, n_jobs=-1),
        "XGBoost": lambda: XGBClassifier(n_estimators=200, learning_rate=0.05, max_depth=4,
                    subsample=0.7, colsample_bytree=0.5, objective="multi:softprob",
                    eval_metric="mlogloss", random_state=SEED, n_jobs=-1),
    }

rows = []
for k, (tr, te) in enumerate(splits):
    t0 = time.time(); rng = np.random.default_rng(SEED + k)
    Xtr, ytr = instances(tr, N_TRAIN, rng), np.repeat(y[tr], N_TRAIN)
    Xte = instances(te, N_TEST, rng)
    sc = StandardScaler().fit(Xtr); Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
    w = compute_sample_weight("balanced", ytr)
    for name, mk in models().items():
        m = mk()
        if name == "XGBoost": m.fit(Xtr, ytr, sample_weight=w)
        else: m.fit(Xtr, ytr)
        pr = m.predict_proba(Xte).reshape(len(te), N_TEST, K).mean(1)
        pred = pr.argmax(1)
        rows.append(dict(model=name, split=k, acc=accuracy_score(y[te], pred),
                         bacc=balanced_accuracy_score(y[te], pred),
                         f1macro=f1_score(y[te], pred, average="macro", zero_division=0)))
    print(f"блок {k + 1}/{len(splits)}: {time.time() - t0:.0f} c")

df = pd.DataFrame(rows); df.to_csv(s1.RESULTS_DIR / f"step6b_{TAG}_folds.csv", index=False)
summ = df.groupby("model")[["acc", "bacc", "f1macro"]].agg(["mean", "std"]).round(4)
summ.to_csv(s1.RESULTS_DIR / f"step6b_{TAG}_summary.csv"); print(summ)

pairs = [("LogReg", "SVM"), ("RF", "RF"), ("XGBoost", "XGBoost")]
res = []
for a, b in pairs:
    base = pd.read_csv(s1.RESULTS_DIR / f"per_split_SNV_ABCD_{b}.csv").sort_values("split").iloc[: len(splits)]
    for met in ("acc", "bacc", "f1macro"):
        va = df[df.model == a].sort_values("split")[met].values
        d, t, p = s1.corrected_ttest(va, base[met].values, n_train, n_test)
        res.append(dict(pixel_model=a, baseline=f"SNV+ABCD/{b}", metric=met,
                        pixel_mean=va.mean(), base_mean=base[met].mean(), delta=d, t=t, p=p))
r = pd.DataFrame(res); r["p_holm"] = multipletests(r.p, method="holm")[1]
r.round(4).to_csv(s1.RESULTS_DIR / f"step6b_{TAG}_vs_baseline.csv", index=False)
print(r.round(4).to_string(index=False))