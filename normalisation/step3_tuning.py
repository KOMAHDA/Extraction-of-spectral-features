"""
Шаг 3. Подбор гиперпараметров вложенной кросс-валидацией на SNV+ABCD.
Внешние блоки — первые N_OUTER_REPEATS повторов из splits.json (те же, что в шагах 1-2).
Внутри: 3-кратная стратифицированная CV по сбалансированной точности.
"""
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

import step1_protocol as s1
import step2_normalizations as s2

N_OUTER_REPEATS = 3          # 3 повтора = 15 внешних блоков; увеличьте, если хватит времени
INNER_FOLDS = 3
VARIANT = "SNV+ABCD"
SEED = s1.SEED


def models_and_grids():
    return {
        "SVM": (
            SVC(kernel="rbf", class_weight="balanced", random_state=SEED),
            {"clf__C": [0.3, 1, 3, 10, 30],
             "clf__gamma": ["scale", 0.3 / 157, 3 / 157]},
        ),
        "RF": (
            RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                   random_state=SEED, n_jobs=-1),
            {"clf__max_depth": [None, 10],
             "clf__min_samples_leaf": [1, 3],
             "clf__max_features": ["sqrt", 0.3]},
        ),
        "XGBoost": (
            XGBClassifier(objective="multi:softprob", eval_metric="mlogloss",
                          subsample=0.8, colsample_bytree=0.8,
                          random_state=SEED, n_jobs=-1),
            {"clf__max_depth": [3, 5],
             "clf__learning_rate": [0.05, 0.1],
             "clf__n_estimators": [150, 300]},
        ),
    }


def default_model(name):
    return {"SVM": s1.make_models()["SVM"][0](),
            "RF": s1.make_models()["RF"][0](),
            "XGBoost": s1.make_models()["XGBoost"][0]()}[name]


def metrics(y_true, pred):
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
    return {"acc": accuracy_score(y_true, pred),
            "bacc": balanced_accuracy_score(y_true, pred),
            "f1macro": f1_score(y_true, pred, average="macro", zero_division=0)}


def main():
    out = s1.RESULTS_DIR
    ids, X, y, le = s1.load_all()
    V = s2.add_variants(X)
    Xv = V["Med+ABCD"] if False else None  # заглушка не используется
    X_snv = s2_snv(V) if False else None
    # SNV+ABCD строим напрямую
    n_spec = X[s2.BASE].shape[1] - len(s1.ABCD_COLS)
    S, M = X[s2.BASE][:, :n_spec], X[s2.BASE][:, n_spec:]
    mu = S.mean(axis=1, keepdims=True)
    sd = S.std(axis=1, keepdims=True); sd[sd == 0] = 1.0
    Xs = np.hstack([(S - mu) / sd, M])

    splits = s1.get_splits(y, out / "splits.json")[: 5 * N_OUTER_REPEATS]
    n_train = np.mean([len(a) for a, _ in splits])
    n_test = np.mean([len(b) for _, b in splits])
    print(f"Внешних блоков: {len(splits)}, train ~{n_train:.0f}, test ~{n_test:.0f}")

    rows, chosen = [], []
    for name, (est, grid) in models_and_grids().items():
        for k, (tr, te) in enumerate(splits):
            print(f"{name}: внешний блок {k + 1}/{len(splits)}")
            pipe = Pipeline([("sc", StandardScaler()), ("clf", est)])
            inner = StratifiedKFold(n_splits=INNER_FOLDS, shuffle=True, random_state=SEED + k)
            gs = GridSearchCV(pipe, grid, scoring="balanced_accuracy",
                              cv=inner, n_jobs=1, refit=True, error_score="raise")
            gs.fit(Xs[tr], y[tr])
            tuned = metrics(y[te], gs.predict(Xs[te]))

            base = Pipeline([("sc", StandardScaler()), ("clf", default_model(name))])
            base.fit(Xs[tr], y[tr])
            default = metrics(y[te], base.predict(Xs[te]))

            rows.append({"model": name, "fold": k,
                         **{f"tuned_{m}": v for m, v in tuned.items()},
                         **{f"default_{m}": v for m, v in default.items()}})
            chosen.append({"model": name, "fold": k,
                           "params": json.dumps(gs.best_params_, ensure_ascii=False),
                           "inner_bacc": gs.best_score_})

    df = pd.DataFrame(rows)
    df.to_csv(out / "step3_per_fold.csv", index=False)
    pd.DataFrame(chosen).to_csv(out / "step3_chosen_params.csv", index=False)

    summ, cmp = [], []
    for name, g in df.groupby("model"):
        for tag in ("default", "tuned"):
            summ.append({"model": name, "mode": tag,
                         **{f"{m}_mean": g[f"{tag}_{m}"].mean() for m in ("acc", "bacc", "f1macro")},
                         **{f"{m}_std": g[f"{tag}_{m}"].std(ddof=1) for m in ("acc", "bacc", "f1macro")}})
        for m in ("acc", "bacc", "f1macro"):
            d, t, p = s1.corrected_ttest(g[f"tuned_{m}"], g[f"default_{m}"], n_train, n_test)
            cmp.append({"model": name, "metric": m, "delta_tuned_vs_default": d, "t": t, "p": p})
    summ = pd.DataFrame(summ).round(4)
    cmp = pd.DataFrame(cmp)
    for m in ("acc", "bacc", "f1macro"):
        k = cmp["metric"] == m
        cmp.loc[k, "p_holm"] = s2.holm(cmp.loc[k, "p"].values)
    summ.to_csv(out / "step3_summary.csv", index=False)
    cmp.round(4).to_csv(out / "step3_tuned_vs_default.csv", index=False)

    ch = pd.DataFrame(chosen)
    for name, g in ch.groupby("model"):
        print(f"\n{name}: самые частые наборы параметров")
        print(g["params"].value_counts().head(3).to_string())
    print("\n", summ.to_string(index=False))
    print("\n", cmp.round(3).to_string(index=False))


if __name__ == "__main__":
    main()