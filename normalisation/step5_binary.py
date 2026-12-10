"""Бинарные задачи, СТАРЫЙ ВАРИАНТ — НЕ ИСПОЛЬДОВАТЬ В ОТЧЁТЕ.

Проблемы (сообщили при проверке отчёта v8):
  - sens@spec выбирается по ROC тестового блока (строка 56) — порог по тесту;
  - scale_pos_weight считается по всей выборке, включая тест (строка 47).
Для отчёта: stepfix_b_sens.py (stepfixB_folds.csv / stepfixB_summary.csv),
парные тесты: fix_report_issues.py -> step5fix_model_pairs.csv.
"""
import numpy as np, pandas as pd
from itertools import combinations
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, roc_curve, balanced_accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from statsmodels.stats.multitest import multipletests
from xgboost import XGBClassifier
import step1_protocol as s1

TASKS = {"MM_vs_rest": ["MM"], "malignant_vs_benign": ["MM", "BCC", "SCC"]}
SEED = s1.SEED

def snv(S): return (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-12)

def make(m, spw):
    if m == "SVM":
        return SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced", random_state=SEED)
    if m == "RF":
        return RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=SEED, n_jobs=-1)
    return XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=5, subsample=0.8,
                         colsample_bytree=0.8, scale_pos_weight=spw, eval_metric="logloss",
                         random_state=SEED, n_jobs=-1)

def score(m, mod, Z):
    return mod.decision_function(Z) if m == "SVM" else mod.predict_proba(Z)[:, 1]

def sens_at_spec(yt, s, spec):
    fpr, tpr, _ = roc_curve(yt, s)
    return tpr[fpr <= 1 - spec].max()

ids, X, y, le = s1.load_all()
names = np.array(le.classes_)
splits = s1.get_splits(y, s1.RESULTS_DIR / "splits.json")
hdr = pd.read_csv(s1.FEATURES_DIR / s1.DATASETS["Med+ABCD"], sep=s1.CSV_SEP, nrows=0).columns
n_spec = sum(c.startswith("wl_") for c in hdr)
Xm = X["Med+ABCD"]
Xs = np.hstack([snv(Xm[:, :n_spec]), Xm[:, n_spec:]])
n_train = np.mean([len(tr) for tr, _ in splits]); n_test = np.mean([len(te) for _, te in splits])
J = len(splits)

rows = []
for task, pos in TASKS.items():
    yb = np.isin(names[y], pos).astype(int)
    print(task, "положительных:", yb.sum(), "из", len(yb))
    spw = (len(yb) - yb.sum()) / yb.sum()
    for m in ("SVM", "RF", "XGBoost"):
        print("Считаю", task, m)
        for k, (tr, te) in enumerate(splits):
            sc = StandardScaler().fit(Xs[tr])
            mod = make(m, spw).fit(sc.transform(Xs[tr]), yb[tr])
            Z = sc.transform(Xs[te]); s = score(m, mod, Z)
            rows.append(dict(task=task, model=m, fold=k,
                auc=roc_auc_score(yb[te], s),
                sens90=sens_at_spec(yb[te], s, 0.90),
                sens95=sens_at_spec(yb[te], s, 0.95),
                bacc=balanced_accuracy_score(yb[te], mod.predict(Z))))
df = pd.DataFrame(rows); df.to_csv(s1.RESULTS_DIR / "step5_folds.csv", index=False)

tcrit = stats.t.ppf(0.975, J - 1); corr = 1 / J + n_test / n_train
sm = []
for (task, m), g in df.groupby(["task", "model"]):
    for met in ("auc", "sens90", "sens95", "bacc"):
        v = g[met].values; half = tcrit * np.sqrt(corr * v.var(ddof=1))
        sm.append(dict(task=task, model=m, metric=met, mean=v.mean(), ci_lo=v.mean() - half, ci_hi=v.mean() + half))
pd.DataFrame(sm).round(3).to_csv(s1.RESULTS_DIR / "step5_summary.csv", index=False)

pr = []
for task in TASKS:
    for m1, m2 in combinations(("SVM", "RF", "XGBoost"), 2):
        a = df[(df.task == task) & (df.model == m1)].sort_values("fold")
        b = df[(df.task == task) & (df.model == m2)].sort_values("fold")
        for met in ("auc", "sens90", "bacc"):
            d, t, p = s1.corrected_ttest(a[met].values, b[met].values, n_train, n_test)
            pr.append(dict(task=task, pair=f"{m1} vs {m2}", metric=met, delta=d, t=t, p=p))
pr = pd.DataFrame(pr); pr["p_holm"] = multipletests(pr.p, method="holm")[1]
pr.round(4).to_csv(s1.RESULTS_DIR / "step5_model_pairs.csv", index=False)
print(pd.DataFrame(sm).round(3).to_string(index=False)); print(pr.round(4).to_string(index=False))