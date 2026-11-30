import numpy as np, pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier
import step1_protocol as s1

TASKS = {"MM_vs_rest": ["MM"], "malignant_vs_benign": ["MM", "BCC", "SCC"]}
SEED = s1.SEED

def snv(S): return (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-12)

def make(m, spw):
    if m == "SVM": return SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced", random_state=SEED)
    if m == "RF": return RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=SEED, n_jobs=-1)
    return XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=5, subsample=0.8,
                         colsample_bytree=0.8, scale_pos_weight=spw, eval_metric="logloss",
                         random_state=SEED, n_jobs=-1)

def score(m, mod, Z): return mod.decision_function(Z) if m == "SVM" else mod.predict_proba(Z)[:, 1]

def fit_score(m, Xtr, ytr, Xte):
    sc = StandardScaler().fit(Xtr)
    spw = (len(ytr) - ytr.sum()) / ytr.sum()
    mod = make(m, spw).fit(sc.transform(Xtr), ytr)
    return score(m, mod, sc.transform(Xte))

def oracle(yt, s, spec):
    fpr, tpr, _ = roc_curve(yt, s); return tpr[fpr <= 1 - spec].max()

def realized(yt, s, thr):
    pos = s > thr
    return pos[yt == 1].mean(), (~pos)[yt == 0].mean()

ids, X, y, le = s1.load_all()
names = np.array(le.classes_)
splits = s1.get_splits(y, s1.RESULTS_DIR / "splits.json")
hdr = pd.read_csv(s1.FEATURES_DIR / s1.DATASETS["Med+ABCD"], sep=s1.CSV_SEP, nrows=0).columns
n_spec = sum(c.startswith("wl_") for c in hdr)
Xm = X["Med+ABCD"]; Xs = np.hstack([snv(Xm[:, :n_spec]), Xm[:, n_spec:]])
n_train = np.mean([len(t) for t, _ in splits]); n_test = np.mean([len(e) for _, e in splits]); J = len(splits)

rows = []
for task, pos in TASKS.items():
    yb = np.isin(names[y], pos).astype(int)
    for m in ("SVM", "RF", "XGBoost"):
        print("Считаю", task, m, flush=True)
        for k, (tr, te) in enumerate(splits):
            oof = np.zeros(len(tr))
            skf = StratifiedKFold(3, shuffle=True, random_state=SEED + k)
            for a, b in skf.split(tr, yb[tr]):
                oof[b] = fit_score(m, Xs[tr][a], yb[tr][a], Xs[tr][b])
            s = fit_score(m, Xs[tr], yb[tr], Xs[te])
            r = dict(task=task, model=m, fold=k, auc=roc_auc_score(yb[te], s),
                     oracle90=oracle(yb[te], s, 0.90), oracle95=oracle(yb[te], s, 0.95))
            for sp in (0.90, 0.95):
                thr = np.quantile(oof[yb[tr] == 0], sp)
                se, spc = realized(yb[te], s, thr)
                r[f"sens{int(sp*100)}"] = se; r[f"spec{int(sp*100)}"] = spc
            rows.append(r)
df = pd.DataFrame(rows); df.to_csv(s1.RESULTS_DIR / "stepfixB_folds.csv", index=False)

tcrit = stats.t.ppf(0.975, J - 1); corr = 1 / J + n_test / n_train
out = []
for (task, m), g in df.groupby(["task", "model"]):
    r = dict(task=task, model=m)
    for met in ("auc", "oracle90", "sens90", "spec90", "oracle95", "sens95", "spec95"):
        v = g[met].values; half = tcrit * np.sqrt(corr * v.var(ddof=1))
        r[met] = f"{v.mean():.3f} ({v.mean()-half:.3f}-{v.mean()+half:.3f})"
    out.append(r)
out = pd.DataFrame(out); out.to_csv(s1.RESULTS_DIR / "stepfixB_summary.csv", index=False)
print(out.to_string(index=False))