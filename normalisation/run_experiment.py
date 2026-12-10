"""
Харнесс OOF-экспериментов ВКР (шаги 15-24, спектральная классификация кожи).

ЗАПУСК (из папки normalisation, python из venv проекта):
    ..\\..\\venv\\Scripts\\python.exe run_experiment.py ^
        --feature-set {base|h2} --model {SVM|RF|XGBoost|XGBoost_balanced} ^
        [--blocks 0:50] --tag <имя_эксперимента> [--oof-out <путь>]
Пример (smoke-test):
    ..\\..\\venv\\Scripts\\python.exe run_experiment.py --feature-set h2 --model RF --blocks 0:2 --tag smoke

ФИЧУРЫ:
    base = snv(151 wl) + 6 ABCD              (157 признаков)
    h2   = snv(tmed) + 6 ABCD + disp         (250 признаков;
           tmed/disp из results_step1\\step13_features.npz, порядок строк
           npz = порядок строк features CSV = порядок s1.load_all())

ВЫХОДЫ (все pandas, encoding="utf-8"):
    results_step1\\oof_<tag>.csv  -- long-format, одна строка = пациент x блок;
        колонки строго:
        experiment_id, dataset_version, split_id, patient_id, true_class, pred_class,
        p_BCC, p_DF, p_HE, p_MM, p_NE, p_PP, p_SCC, p_SK,
        seed, feature_set, model, config_hash
        (8 колонок вероятностей ВСЕГДА в порядке le.classes_ =
         BCC,DF,HE,MM,NE,PP,SCC,SK; pred_class = argmax по ним;
         dataset_version="v467"; config_hash = sha1(f"{feature_set}|
         {model}|{SEED}|{blocks}")[:12])
    results_step1\\metrics_<tag>.csv -- по блокам:
        split_id, n_train, n_test, acc, bacc, macro_f1, runtime_s
    results_step1\\summary_<tag>.csv -- одна строка:
        model, feature_set, n_blocks, acc_mean, acc_std,
        bacc_mean, bacc_std, f1_mean, f1_std

ВАЖНО (протокол, шаг 1): StandardScaler и модель обучаются ТОЛЬКО на train
(train-индексы блока), predict_proba -- только на test. Никакого fit на test.
Порядок блоков: s1.get_splits() -> 50 пар (tr, te) из splits.json (seed=42).
Воспроизводимость: np.random.seed(s1.SEED), random_state=s1.SEED в моделях,
фиксированные splits.json -- torch не используется.
"""
import argparse
import hashlib
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

import step1_protocol as s1

# Фиксированный порядок классов (le.classes_),8 колонок вероятностей.
EXPECTED_CLASSES = ["BCC", "DF", "HE", "MM", "NE", "PP", "SCC", "SK"]
PROB_COLS = ["p_" + c for c in EXPECTED_CLASSES]
OOF_COLS = (["experiment_id", "dataset_version", "split_id", "patient_id",
             "true_class", "pred_class"] + PROB_COLS +
            ["seed", "feature_set", "model", "config_hash"])
METRIC_COLS = ["split_id", "n_train", "n_test", "acc", "bacc", "macro_f1",
               "runtime_s"]
SUMMARY_COLS = ["model", "feature_set", "n_blocks", "acc_mean", "acc_std",
                "bacc_mean", "bacc_std", "f1_mean", "f1_std"]


def snv(S):
    """SNV по строкам (спектрам): (S - mean) / (std + 1e-12)."""
    return (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-12)


def build_matrix(feature_set, ids, X):
    """Собирает матрицу признаков 467 x n (только чтение кэшей/CSV)."""
    Xm = X["Med+ABCD"]
    hdr = pd.read_csv(s1.FEATURES_DIR / s1.DATASETS["Med+ABCD"],
                      sep=s1.CSV_SEP, nrows=0).columns
    n_spec = sum(c.startswith("wl_") for c in hdr)
    abcd = Xm[:, n_spec:]
    if feature_set == "base":
        M = np.hstack([snv(Xm[:, :n_spec]), abcd])
    else:  # h2
        cache = s1.RESULTS_DIR / "step13_features.npz"
        if not cache.exists():
            raise SystemExit("Missing H2 cache: " + str(cache))
        with np.load(cache) as z:
            tmed, disp = z["tmed"], z["disp"]
        if tmed.shape[0] != len(ids) or disp.shape[0] != len(ids):
            raise SystemExit("H2 cache row count != number of patients")
        M = np.hstack([snv(tmed), abcd, disp])
    if M.shape[0] != len(ids):
        raise SystemExit("Feature matrix rows != number of patients")
    return M


def get_factory(model_name):
    """Возвращает (фабрика модели, weighted) из протокола шага 1."""
    models = s1.make_models()
    if model_name == "XGBoost_balanced":
        return models["XGBoost"][0], True
    if model_name in models:
        make, weighted = models[model_name]
        if model_name == "SVM":
            # В протоколе SVC без probability=True -> predict_proba недоступен;
            # включаем только оценку вероятностей (гиперпараметры не меняем).
            def factory():  # noqa: F811 - заменяет фабрику протокола
                m = make()
                m.set_params(probability=True)
                return m
        else:
            factory = make
        return factory, weighted
    raise SystemExit("Unknown model: " + model_name)


def parse_blocks(spec, n_splits):
    try:
        b0, b1 = (int(v) for v in spec.split(":"))
    except Exception:
        raise SystemExit("--blocks must be lo:hi, e.g. 0:50")
    if not (0 <= b0 < b1 <= n_splits):
        raise SystemExit("blocks range out of [0, %d]" % n_splits)
    return b0, b1


def main():
    ap = argparse.ArgumentParser(description="OOF experiment harness (steps 15-24)")
    ap.add_argument("--feature-set", choices=["base", "h2"], required=True)
    ap.add_argument("--model",
                    choices=["SVM", "RF", "XGBoost", "XGBoost_balanced"],
                    required=True)
    ap.add_argument("--blocks", default="0:50", help="lo:hi, e.g. 0:50")
    ap.add_argument("--tag", required=True, help="output filename prefix")
    ap.add_argument("--oof-out", default=None,
                    help="OOF csv path (default results_step1/oof_<tag>.csv)")
    a = ap.parse_args()

    np.random.seed(s1.SEED)
    random.seed(s1.SEED)

    s1.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    oof_path = Path(a.oof_out) if a.oof_out else \
        s1.RESULTS_DIR / ("oof_%s.csv" % a.tag)
    metrics_path = s1.RESULTS_DIR / ("metrics_%s.csv" % a.tag)
    summary_path = s1.RESULTS_DIR / ("summary_%s.csv" % a.tag)

    print("Loading data ...")
    ids, X, y, le = s1.load_all()
    if list(le.classes_) != EXPECTED_CLASSES:
        raise SystemExit("Unexpected class order: " + str(list(le.classes_)))
    splits = s1.get_splits(y, s1.RESULTS_DIR / "splits.json")
    b0, b1 = parse_blocks(a.blocks, len(splits))

    M = build_matrix(a.feature_set, ids, X)
    print("Features: %s, shape %s, model %s, blocks %d:%d, tag %s"
          % (a.feature_set, M.shape, a.model, b0, b1, a.tag))

    config_hash = hashlib.sha1(
        ("%s|%s|%d|%s" % (a.feature_set, a.model, s1.SEED, a.blocks))
        .encode("utf-8")).hexdigest()[:12]

    factory, weighted = get_factory(a.model)

    oof_rows, metric_rows = [], []
    for k in range(b0, b1):
        tr, te = splits[k]
        missing = sorted(set(EXPECTED_CLASSES) - set(le.classes_[y[tr]]))
        if missing:
            raise SystemExit("Block %d: classes missing in train: %s"
                             % (k, ",".join(missing)))
        t0 = time.time()
        sc = StandardScaler().fit(M[tr])          # scaler ONLY on train
        kw = {"sample_weight": compute_sample_weight("balanced", y[tr])} \
            if weighted else {}
        model = factory().fit(sc.transform(M[tr]), y[tr], **kw)  # fit ONLY on train
        proba = model.predict_proba(sc.transform(M[te]))        # test only

        # колонки вероятностей строго по le.classes_ (8 штук)
        p = np.full((len(te), len(EXPECTED_CLASSES)), np.nan)
        for j, cls in enumerate(le.classes_[model.classes_]):
            p[:, list(EXPECTED_CLASSES).index(cls)] = proba[:, j]
        if np.isnan(p).any():
            raise SystemExit("Block %d: probability columns not filled" % k)
        pred = p.argmax(axis=1)
        runtime = time.time() - t0

        acc = accuracy_score(y[te], pred)
        bacc = balanced_accuracy_score(y[te], pred)
        f1m = f1_score(y[te], pred, average="macro", zero_division=0)
        metric_rows.append({"split_id": k, "n_train": len(tr), "n_test": len(te),
                            "acc": acc, "bacc": bacc, "macro_f1": f1m,
                            "runtime_s": runtime})
        print("block %2d: n_train=%d n_test=%d acc=%.4f bacc=%.4f f1=%.4f (%.1fs)"
              % (k, len(tr), len(te), acc, bacc, f1m, runtime), flush=True)

        for q, i in enumerate(te):
            oof_rows.append(dict(
                experiment_id=a.tag, dataset_version="v467", split_id=k,
                patient_id=str(ids[i]), true_class=str(le.classes_[y[i]]),
                pred_class=EXPECTED_CLASSES[int(pred[q])],
                **{PROB_COLS[j]: float(p[q, j]) for j in range(8)},
                seed=s1.SEED, feature_set=a.feature_set, model=a.model,
                config_hash=config_hash))

    oof = pd.DataFrame(oof_rows, columns=OOF_COLS)
    met = pd.DataFrame(metric_rows, columns=METRIC_COLS)
    oof.to_csv(oof_path, index=False, encoding="utf-8")
    met.round(6).to_csv(metrics_path, index=False, encoding="utf-8")

    summ = pd.DataFrame([{
        "model": a.model, "feature_set": a.feature_set,
        "n_blocks": len(met),
        "acc_mean": met["acc"].mean(), "acc_std": met["acc"].std(ddof=1),
        "bacc_mean": met["bacc"].mean(), "bacc_std": met["bacc"].std(ddof=1),
        "f1_mean": met["macro_f1"].mean(), "f1_std": met["macro_f1"].std(ddof=1),
    }], columns=SUMMARY_COLS)
    summ.round(4).to_csv(summary_path, index=False, encoding="utf-8")

    print("OOF rows: %d (blocks %d:%d), prob columns: %d"
          % (len(oof), b0, b1, sum(c.startswith("p_") for c in oof.columns)))
    print("summary: " + " ".join("%s=%.4f" % (c, summ.iloc[0][c])
                                 for c in ["acc_mean", "bacc_mean", "f1_mean"]))
    print("written: " + str(oof_path))
    print("written: " + str(metrics_path))
    print("written: " + str(summary_path))


if __name__ == "__main__":
    main()
