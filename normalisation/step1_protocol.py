"""
Шаг 1. Единый протокол оценки: фиксированные разбиения 10x5, три модели,
четыре дескриптора, сводная таблица и скорректированный t-критерий.
Запуск:  python step1_protocol.py
"""
import json
import warnings
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

# ---------- НАСТРОЙКИ (поправьте под свою машину) ----------
FEATURES_DIR = Path(r"D:\Projects\Extraction-of-spectral-features\Extraction-of-spectral-features\features")      # папка с CSV признаков
RESULTS_DIR = Path(r"D:\Projects\Extraction-of-spectral-features\Extraction-of-spectral-features\normalisation\results_step1")  # сюда пишутся результаты
CSV_SEP = ";"

DATASETS = {                                  # имя варианта -> файл
    "Med+ABCD": "features_median_abcde.csv",
    "dMed+ABCD": "features_deriv_abcde.csv",
    "Std+ABCD": "features_std_abcde.csv",
    # Среднее с ABCD, если такой файл есть, раскомментируйте:
    # "Mean+ABCD": "features_mean_abcde.csv",
}
ID_COL, CLASS_COL = "Patient_ID", "class"
ABCD_COLS = ["A_Asymmetry", "B_Border", "C_Color_Std",
             "D_Diameter", "E_Eccentricity", "Area"]
N_SPLITS, N_REPEATS, SEED = 5, 10, 42
MAIN_METRIC = "bacc"                          # главная метрика сравнения
REFERENCE = ("Med+ABCD", "XGBoost")           # с чем сравниваем остальное
# -----------------------------------------------------------


def load_all():
    """Читает все файлы, убирает дубликаты Patient_ID, оставляет общих пациентов."""
    frames = {}
    for name, fname in DATASETS.items():
        path = FEATURES_DIR / fname
        if not path.exists():
            print(f"[!] Нет файла {path}, вариант {name} пропущен")
            continue
        df = pd.read_csv(path, sep=CSV_SEP)
        df[ID_COL] = df[ID_COL].astype(str)
        n0 = len(df)
        df = df.drop_duplicates(subset=ID_COL, keep="first")
        if len(df) != n0:
            print(f"{name}: удалено дубликатов Patient_ID: {n0 - len(df)}")
        frames[name] = df.set_index(ID_COL)
    if not frames:
        raise SystemExit("Не найдено ни одного файла признаков")

    common = sorted(set.intersection(*[set(f.index) for f in frames.values()]))
    print(f"Общих пациентов во всех файлах: {len(common)}")

    ref_name = next(iter(frames))
    y_raw = frames[ref_name].loc[common, CLASS_COL].values
    for name, f in frames.items():
        assert (f.loc[common, CLASS_COL].values == y_raw).all(), \
            f"Метки классов в {name} не совпадают с остальными файлами"

    le = LabelEncoder().fit(y_raw)
    y = le.transform(y_raw)
    X = {}
    for name, f in frames.items():
        spec_cols = [c for c in f.columns if c.startswith("wl_")]
        cols = spec_cols + [c for c in ABCD_COLS if c in f.columns]
        X[name] = f.loc[common, cols].astype(float).values
        print(f"{name}: признаков {X[name].shape[1]}")
    return common, X, y, le


def get_splits(y, path):
    """Строит разбиения один раз и дальше только читает их с диска."""
    if path.exists():
        data = json.load(open(path))
        if data["n"] == len(y):
            return [(np.array(tr), np.array(te)) for tr, te in data["splits"]]
        print("Число пациентов изменилось, разбиения пересчитываются")
    rskf = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS,
                                   random_state=SEED)
    splits = [(tr, te) for tr, te in rskf.split(np.zeros(len(y)), y)]
    json.dump({"n": len(y),
               "splits": [(tr.tolist(), te.tolist()) for tr, te in splits]},
              open(path, "w"))
    return splits


def make_models():
    """Параметры из таблицы 8 отчёта. Значение bool: нужны ли веса объектов."""
    return {
        "SVM": (lambda: SVC(kernel="rbf", C=1.0, gamma="scale",
                            class_weight="balanced", random_state=SEED), False),
        "RF": (lambda: RandomForestClassifier(
            n_estimators=200, class_weight="balanced",
            random_state=SEED, n_jobs=-1), False),
        "XGBoost": (lambda: XGBClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=5,
            subsample=0.8, colsample_bytree=0.8, objective="multi:softprob",
            eval_metric="mlogloss", random_state=SEED, n_jobs=-1), False),
    }


def run_one(X, y, make_model, weighted, splits):
    rows = []
    for k, (tr, te) in enumerate(splits):
        sc = StandardScaler().fit(X[tr])
        kw = {}
        if weighted:
            kw["sample_weight"] = compute_sample_weight("balanced", y[tr])
        model = make_model().fit(sc.transform(X[tr]), y[tr], **kw)
        pred = model.predict(sc.transform(X[te]))
        rows.append({
            "split": k,
            "acc": accuracy_score(y[te], pred),
            "bacc": balanced_accuracy_score(y[te], pred),
            "f1macro": f1_score(y[te], pred, average="macro", zero_division=0),
        })
    return pd.DataFrame(rows)


def corrected_ttest(a, b, n_train, n_test):
    """Скорректированный t-критерий Надо-Бенжио, формула (30) отчёта."""
    d = np.asarray(a) - np.asarray(b)
    j = len(d)
    var = d.var(ddof=1)
    if var == 0:
        return float(d.mean()), np.nan, 1.0
    t = d.mean() / np.sqrt((1 / j + n_test / n_train) * var)
    p = 2 * stats.t.sf(abs(t), df=j - 1)
    return float(d.mean()), float(t), float(p)


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ids, X, y, le = load_all()
    pd.Series(ids).to_csv(RESULTS_DIR / "patient_ids.csv", index=False, header=False)
    json.dump({"classes": list(le.classes_)},
              open(RESULTS_DIR / "classes.json", "w"), ensure_ascii=False)

    splits = get_splits(y, RESULTS_DIR / "splits.json")
    n_train = np.mean([len(tr) for tr, _ in splits])
    n_test = np.mean([len(te) for _, te in splits])
    print(f"Разбиений: {len(splits)}, train ~{n_train:.0f}, test ~{n_test:.0f}")

    models = make_models()
    per_split = {}
    summary = []
    for (ds, Xd), (mname, (mk, w)) in product(X.items(), models.items()):
        key = (ds, mname)
        print(f"Считаю {ds} / {mname} ...")
        df = run_one(Xd, y, mk, w, splits)
        df.to_csv(RESULTS_DIR / f"per_split_{ds}_{mname}.csv".replace("+", "_"),
                  index=False)
        per_split[key] = df
        summary.append({
            "dataset": ds, "model": mname,
            **{f"{m}_mean": df[m].mean() for m in ("acc", "bacc", "f1macro")},
            **{f"{m}_std": df[m].std(ddof=1) for m in ("acc", "bacc", "f1macro")},
        })
    pd.DataFrame(summary).round(4).to_csv(RESULTS_DIR / "summary.csv", index=False)

    ref = REFERENCE if REFERENCE in per_split else next(iter(per_split))
    cmp_rows = []
    for key, df in per_split.items():
        if key == ref:
            continue
        for m in ("acc", "bacc", "f1macro"):
            dm, t, p = corrected_ttest(df[m], per_split[ref][m], n_train, n_test)
            cmp_rows.append({"config": f"{key[0]}/{key[1]}",
                             "vs": f"{ref[0]}/{ref[1]}", "metric": m,
                             "delta": dm, "t": t, "p": p})
    pd.DataFrame(cmp_rows).round(4).to_csv(RESULTS_DIR / "pairwise_vs_ref.csv",
                                           index=False)
    print("\nСводка:")
    print(pd.DataFrame(summary).round(3).to_string(index=False))
    print(f"\nГотово. Результаты в {RESULTS_DIR}")


if __name__ == "__main__":
    main()