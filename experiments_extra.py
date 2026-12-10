"""Дополнительные эксперименты к НИР.

Запуск (в venv проекта, где есть pandas, scikit-learn, xgboost, opencv):
    py experiments_extra.py

Этапы (результаты каждого этапа кэшируются, повторный запуск пропускает готовое):
  1. Извлечение признаков (μ, Med, σ, ΔMed) одним и тем же кодом из ИСХОДНЫХ и ВЫРОВНЕННЫХ кубов.
  2. Повторённая стратифицированная кросс-валидация 10×5 для всех конфигураций.
  3. Скорректированный t-тест Надо–Бенжио для попарных сравнений.
  4. ROC-кривые бинарной задачи, важность длин волн, замеры времени.

Все результаты сохраняются в папку extra_results рядом со скриптом.

ВНИМАНИЕ (после методологической проверки отчёта v8):
  - порог операционной точки ROC (stage_binary_roc) выбирается по ВСЕМ
    out-of-fold предсказаниям, т.е. фактически по тесту, — оценка
    специфичности оптимистична; для отчёта используйте stepfix_b_sens.py;
  - 66 попарных тестов в significance_tests.csv считаются БЕЗ поправки
    на множественность — их p-значения не использовать в отчёте как
    «значимые» (для отчёта см. семейства Холма в step*_tests.csv).
"""
import argparse, json, os, re, sys, time, warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")

ROOT = Path(r"D:\Projects\Целый датасет (Разложенный)")
RAW_ROOT = ROOT
ALIGNED_DIR = ROOT / "registered_cubes"
MASKS_DIR = ROOT / "FINAL_MASKS_ALL"
FEAT_DIR = Path(r"D:\Projects\Extraction-of-spectral-features\Extraction-of-spectral-features\features")
ABCDE_CSV = FEAT_DIR / "abcde_features_aligned.csv"
REFERENCE_CSV = FEAT_DIR / "features_median_abcde.csv"
OUT = Path(__file__).resolve().parent / "extra_results"

ABCDE = ["A_Asymmetry", "B_Border", "C_Color_Std", "D_Diameter", "E_Eccentricity", "Area"]
MALIGNANT = {"MM", "BCC", "SCC"}
N_CHANNELS = 151
WAVELENGTHS = 450 + 2 * np.arange(N_CHANNELS)
WL_RE = re.compile(r"(\d+\.\d+)_nm")


def log(*a):
    print(*a, flush=True)


def imread(path, flag=cv2.IMREAD_UNCHANGED):
    try:
        return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), flag)
    except Exception:
        return None


def wavelength(name):
    m = WL_RE.search(name)
    return float(m.group(1)) if m else None


def frames_of(folder):
    items = [(wavelength(p.name), p) for p in folder.glob("*.tif")]
    items = [(w, p) for w, p in items if w is not None]
    return sorted(items, key=lambda t: t[0])


def index_raw_folders(raw_root, ids):
    found = {}
    skip = {ALIGNED_DIR.resolve()}
    for dirpath, dirnames, filenames in os.walk(raw_root):
        dp = Path(dirpath)
        if any(s == dp.resolve() or s in dp.resolve().parents for s in skip):
            dirnames[:] = []
            continue
        if dp.name in ids and any(f.lower().endswith(".tif") for f in filenames):
            found.setdefault(dp.name, []).append(dp)
    return found


def find_mask(pid):
    for p in MASKS_DIR.glob(f"{pid}_*"):
        if re.match(rf"^{re.escape(pid)}_", p.name):
            return p
    return None


def extract_one(task):
    pid, raw_dir, mask_path = task
    t0 = time.perf_counter()
    mask = imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return pid, None, "маска не читается"
    _, m = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
    m = m == 255
    if m.sum() == 0:
        return pid, None, "пустая маска"
    result = {}
    for source, folder in (("raw", Path(raw_dir)), ("aligned", ALIGNED_DIR / pid)):
        fr = frames_of(folder)
        if len(fr) != N_CHANNELS:
            return pid, None, f"{source}: {len(fr)} кадров"
        mean, med, std, dtypes = [], [], [], set()
        for _, p in fr:
            img = imread(p)
            if img is None:
                return pid, None, f"{source}: не читается {p.name}"
            if img.ndim == 3:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            if img.shape != m.shape:
                return pid, None, f"{source}: размер кадра {img.shape} ≠ маски {m.shape}"
            dtypes.add(str(img.dtype))
            px = img[m].astype(np.float64)
            mean.append(px.mean()); med.append(np.median(px)); std.append(px.std())
        med = np.array(med)
        result[source] = {"mean": mean, "median": med.tolist(), "std": std,
                          "deriv": np.diff(med, prepend=med[0]).tolist(), "dtype": "/".join(sorted(dtypes))}
    result["seconds"] = time.perf_counter() - t0
    return pid, result, None


def stage_extract(args):
    cache = OUT / "features_cache.json"
    ref = pd.read_csv(REFERENCE_CSV, sep=";")
    ids = sorted(ref["Patient_ID"].astype(str).unique())
    if args.limit:
        ids = ids[:args.limit]
    if cache.exists() and not args.force:
        cached = json.loads(cache.read_text(encoding="utf-8"))
        if cached.get("_ids") == ids:
            log(f"[1] Признаки уже извлечены: {cache.name}")
            return cached["data"]
        log("[1] Кэш признаков относится к другому набору пациентов — пересчитываю всё заново")
        for f in OUT.glob("*.csv"):
            f.unlink()
    log(f"[1] Пациентов в эталонной выборке: {len(ids)}. Ищу исходные кубы в {RAW_ROOT} ...")
    raw_index = index_raw_folders(RAW_ROOT, set(ids))
    tasks, problems = [], {}
    for pid in ids:
        dirs = raw_index.get(pid, [])
        mask = find_mask(pid)
        if not dirs:
            problems[pid] = "не найдена папка исходного куба"
        elif len(dirs) > 1:
            problems[pid] = "несколько папок исходного куба: " + "; ".join(map(str, dirs))
        elif mask is None:
            problems[pid] = "не найдена маска"
        else:
            tasks.append((pid, str(dirs[0]), str(mask)))
    log(f"    к обработке: {len(tasks)}, проблем при поиске: {len(problems)}")
    data, t0 = {}, time.perf_counter()
    workers = max(1, (os.cpu_count() or 2) - 1)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, (pid, res, err) in enumerate(ex.map(extract_one, tasks, chunksize=4), 1):
            if err:
                problems[pid] = err
            else:
                data[pid] = res
            if i % 25 == 0 or i == len(tasks):
                log(f"    {i}/{len(tasks)} ({time.perf_counter() - t0:.0f} с)")
    if problems:
        pd.Series(problems, name="problem").to_csv(OUT / "extract_problems.csv", sep=";", encoding="utf-8-sig")
        log(f"    Проблемных пациентов: {len(problems)} — см. extract_problems.csv")
    cache.write_text(json.dumps({"_ids": ids, "data": data}), encoding="utf-8")
    return data


def build_sets(data):
    ab = pd.read_csv(ABCDE_CSV, sep=";")
    ab["Patient_ID"] = ab["Patient_ID"].astype(str)
    ab = ab.set_index("Patient_ID")
    ids = [p for p in sorted(data) if p in ab.index]
    y = ab.loc[ids, "Disease_Class"].astype(str).values
    morph = ab.loc[ids, ABCDE].values.astype(float)
    sets = {}
    for source in ("raw", "aligned"):
        for desc in ("mean", "median", "std", "deriv"):
            spec = np.array([data[p][source][desc] for p in ids], dtype=float)
            sets[(source, desc)] = np.hstack([spec, morph])
    return ids, y, sets


def make_models(quick):
    from sklearn.svm import SVC
    from sklearn.ensemble import RandomForestClassifier
    from xgboost import XGBClassifier
    n_rf, n_xgb = (30, 30) if quick else (200, 300)
    return {
        "SVM": lambda: SVC(kernel="rbf", class_weight="balanced", random_state=42),
        "RF": lambda: RandomForestClassifier(n_estimators=n_rf, class_weight="balanced", random_state=42, n_jobs=-1),
        "XGBoost": lambda: XGBClassifier(n_estimators=n_xgb, learning_rate=0.05, max_depth=5, subsample=0.8,
                                         colsample_bytree=0.8, eval_metric="mlogloss", random_state=42, n_jobs=-1),
    }


def fit_predict(make, Xtr, ytr, Xte, name):
    from sklearn.preprocessing import StandardScaler
    from sklearn.utils.class_weight import compute_sample_weight
    sc = StandardScaler().fit(Xtr)
    kw = {"sample_weight": compute_sample_weight("balanced", ytr)} if name == "XGBoost" else {}
    model = make().fit(sc.transform(Xtr), ytr, **kw)
    return model, sc


def stage_repeated_cv(ids, y_str, sets, args):
    from sklearn.model_selection import RepeatedStratifiedKFold
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, cohen_kappa_score
    from sklearn.preprocessing import LabelEncoder
    path = OUT / "repeated_cv_folds.csv"
    if path.exists() and not args.force:
        log(f"[2] Повторённая кросс-валидация уже выполнена: {path.name}")
        return pd.read_csv(path, sep=";")
    y = LabelEncoder().fit_transform(y_str)
    models = make_models(args.quick)
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=args.repeats, random_state=42)
    splits = list(cv.split(sets[("aligned", "median")], y))
    rows, timing = [], []
    configs = [(s, d, m) for s in ("aligned", "raw") for d in ("median", "deriv", "mean", "std") for m in models]
    log(f"[2] Повторённая CV: {len(configs)} конфигураций × {len(splits)} фолдов")
    for ci, (source, desc, mname) in enumerate(configs, 1):
        X = sets[(source, desc)]
        t0 = time.perf_counter()
        for fi, (tr, te) in enumerate(splits):
            model, sc = fit_predict(models[mname], X[tr], y[tr], X[te], mname)
            p = model.predict(sc.transform(X[te]))
            rows.append(dict(source=source, descriptor=desc, model=mname, repeat=fi // 5, fold=fi % 5,
                             n_train=len(tr), n_test=len(te),
                             acc=accuracy_score(y[te], p), bal_acc=balanced_accuracy_score(y[te], p),
                             macro_f1=f1_score(y[te], p, average="macro", zero_division=0),
                             kappa=cohen_kappa_score(y[te], p)))
        dt = time.perf_counter() - t0
        timing.append(dict(source=source, descriptor=desc, model=mname, seconds_total=dt,
                           seconds_per_fit=dt / len(splits)))
        last = pd.DataFrame(rows[-len(splits):])
        log(f"    {ci:2d}/{len(configs)} {source:7s} {desc:6s} {mname:7s} "
            f"acc={last.acc.mean():.3f} bal={last.bal_acc.mean():.3f} ({dt:.0f} с)")
    df = pd.DataFrame(rows)
    df.to_csv(path, sep=";", index=False, encoding="utf-8-sig")
    pd.DataFrame(timing).to_csv(OUT / "timing_training.csv", sep=";", index=False, encoding="utf-8-sig")
    return df


def corrected_ttest(a, b, n_train, n_test):
    d = np.asarray(a) - np.asarray(b)
    k = len(d)
    var = d.var(ddof=1)
    if var == 0:
        return d.mean(), np.nan, np.nan
    t = d.mean() / np.sqrt((1 / k + n_test / n_train) * var)
    p = 2 * stats.t.sf(abs(t), df=k - 1)
    return d.mean(), t, p


def stage_distortion(ids, data):
    rows = []
    for p in ids:
        r = np.array(data[p]["raw"]["median"]); a = np.array(data[p]["aligned"]["median"])
        diff = np.abs(r - a)
        rel = diff / np.maximum(a, 1.0)
        rows.append(dict(patient=p, mean_abs_diff=diff.mean(), max_abs_diff=diff.max(),
                         mean_rel_diff=rel.mean(), max_rel_diff=rel.max(),
                         channels_rel_gt_10pct=int((rel > 0.10).sum()),
                         spectral_corr=float(np.corrcoef(r, a)[0, 1]) if r.std() > 0 and a.std() > 0 else np.nan))
    df = pd.DataFrame(rows)
    df.round(4).to_csv(OUT / "spectral_distortion_per_patient.csv", sep=";", index=False, encoding="utf-8-sig")
    q = df.describe(percentiles=[0.5, 0.9]).T[["mean", "50%", "90%", "max"]].round(4)
    q.to_csv(OUT / "spectral_distortion_summary.csv", sep=";", encoding="utf-8-sig")
    per_wl = np.mean([np.abs(np.array(data[p]["raw"]["median"]) - np.array(data[p]["aligned"]["median"]))
                      / np.maximum(np.array(data[p]["aligned"]["median"]), 1.0) for p in ids], axis=0)
    pd.DataFrame({"wavelength_nm": WAVELENGTHS, "mean_rel_diff": per_wl.round(4)}).to_csv(
        OUT / "spectral_distortion_by_wavelength.csv", sep=";", index=False, encoding="utf-8-sig")
    return q


def stage_stats(df):
    summary = (df.groupby(["source", "descriptor", "model"])[["acc", "bal_acc", "macro_f1", "kappa"]]
                 .agg(["mean", "std"]).round(4))
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary.to_csv(OUT / "repeated_cv_summary.csv", sep=";", encoding="utf-8-sig")
    n_train, n_test = df.n_train.iloc[0], df.n_test.iloc[0]

    def get(s, d, m, metric):
        return df[(df.source == s) & (df.descriptor == d) & (df.model == m)].sort_values(["repeat", "fold"])[metric].values

    comps = []
    models = sorted(df.model.unique())
    for d in ("median", "deriv", "mean", "std"):
        for m in models:
            comps.append(("Выровненные vs исходные", d, m, ("aligned", d, m), ("raw", d, m)))
    for m in models:
        comps.append(("Медиана vs производная", "—", m, ("aligned", "median", m), ("aligned", "deriv", m)))
        comps.append(("Медиана vs среднее", "—", m, ("aligned", "median", m), ("aligned", "mean", m)))
    for d in ("median", "deriv"):
        comps.append(("XGBoost vs RF", d, "—", ("aligned", d, "XGBoost"), ("aligned", d, "RF")))
        comps.append(("RF vs SVM", d, "—", ("aligned", d, "RF"), ("aligned", d, "SVM")))
    rows = []
    for name, d, m, A, B in comps:
        for metric in ("acc", "bal_acc", "macro_f1"):
            a, b = get(*A, metric), get(*B, metric)
            if len(a) == 0 or len(a) != len(b):
                continue
            diff, t, p = corrected_ttest(a, b, n_train, n_test)
            rows.append(dict(comparison=name, descriptor=d, model=m, metric=metric,
                             mean_A=a.mean(), mean_B=b.mean(), diff=diff, t=t, p_value=p,
                             significant_005=bool(p < 0.05) if p == p else False))
    res = pd.DataFrame(rows).round(4)
    res.to_csv(OUT / "significance_tests.csv", sep=";", index=False, encoding="utf-8-sig")
    return summary, res


def stage_binary_roc(sets, y_str, args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import roc_curve, roc_auc_score
    y = np.array([1 if c in MALIGNANT else 0 for c in y_str])
    models = make_models(args.quick)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    colors = {"SVM": "#2a78d6", "RF": "#eb6834", "XGBoost": "#1baf7a"}
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.8), dpi=200, sharey=True)
    rows = []
    for ax, source in zip(axes, ("aligned", "raw")):
        X = sets[(source, "median")]
        for mname, make in models.items():
            scores = np.zeros(len(y))
            for tr, te in cv.split(X, y):
                from sklearn.preprocessing import StandardScaler
                from sklearn.utils.class_weight import compute_sample_weight
                sc = StandardScaler().fit(X[tr])
                kw = {"sample_weight": compute_sample_weight("balanced", y[tr])} if mname == "XGBoost" else {}
                mdl = make().fit(sc.transform(X[tr]), y[tr], **kw)
                Xt = sc.transform(X[te])
                scores[te] = mdl.decision_function(Xt) if hasattr(mdl, "decision_function") else mdl.predict_proba(Xt)[:, 1]
            fpr, tpr, thr = roc_curve(y, scores)
            auc = roc_auc_score(y, scores)
            ax.plot(fpr, tpr, color=colors[mname], lw=2.2, label=f"{mname}: AUC = {auc:.3f}".replace(".", ","))
            for target in (0.8, 0.9):
                i = int(np.argmax(tpr >= target))
                rows.append(dict(source=source, model=mname, auc=auc, target_sensitivity=target,
                                 sensitivity=tpr[i], specificity=1 - fpr[i]))
        ax.plot([0, 1], [0, 1], color="#888", ls="--", lw=1.2)
        ax.set_title("Выровненные кубы" if source == "aligned" else "Исходные кубы", fontsize=15)
        ax.set_xlabel("1 − специфичность", fontsize=14)
        ax.legend(loc="lower right", fontsize=12, frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=12)
    axes[0].set_ylabel("Чувствительность", fontsize=14)
    fig.tight_layout()
    fig.savefig(OUT / "roc_binary.png", facecolor="white")
    plt.close(fig)
    pd.DataFrame(rows).round(4).to_csv(OUT / "roc_operating_points.csv", sep=";", index=False, encoding="utf-8-sig")


def stage_importance(sets, y_str, args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import StandardScaler
    X = StandardScaler().fit_transform(sets[("aligned", "median")])
    imps = []
    for seed in range(5 if not args.quick else 2):
        rf = RandomForestClassifier(n_estimators=500 if not args.quick else 30, class_weight="balanced",
                                    random_state=seed, n_jobs=-1).fit(X, y_str)
        imps.append(rf.feature_importances_)
    imp = np.mean(imps, axis=0)
    spec, morph = imp[:N_CHANNELS], imp[N_CHANNELS:]
    df = pd.DataFrame({"feature": [f"{w} нм" for w in WAVELENGTHS] + ABCDE, "importance": imp})
    df.to_csv(OUT / "feature_importance_rf.csv", sep=";", index=False, encoding="utf-8-sig")
    fig, ax = plt.subplots(figsize=(12.8, 5.2), dpi=200)
    ax.plot(WAVELENGTHS, spec, color="#2a78d6", lw=2.2)
    ax.fill_between(WAVELENGTHS, spec, color="#2a78d6", alpha=0.15)
    ax.axhline(1 / len(imp), color="#888", ls="--", lw=1.2)
    ax.set_xlabel("Длина волны, нм", fontsize=14)
    ax.set_ylabel("Важность признака (Джини)", fontsize=14)
    ax.set_xlim(450, 750)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "importance_wavelength.png", facecolor="white")
    plt.close(fig)
    bands = pd.cut(WAVELENGTHS, bins=[449, 500, 550, 600, 650, 700, 751],
                   labels=["450–500", "502–550", "552–600", "602–650", "652–700", "702–750"])
    band_sum = pd.Series(spec).groupby(bands).sum()
    band_sum.loc["Морфология (6)"] = morph.sum()
    band_sum.round(4).to_csv(OUT / "importance_by_band.csv", sep=";", header=["importance"], encoding="utf-8-sig")
    return band_sum


def main():
    global RAW_ROOT
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--quick", action="store_true", help="быстрая проверка: мало деревьев")
    ap.add_argument("--limit", type=int, default=0, help="взять только первых N пациентов")
    ap.add_argument("--force", action="store_true", help="пересчитать всё заново")
    ap.add_argument("--raw-root", type=str, default="")
    args = ap.parse_args()
    if args.raw_root:
        RAW_ROOT = Path(args.raw_root)
    OUT.mkdir(exist_ok=True)
    T0 = time.perf_counter()

    data = stage_extract(args)
    ids, y, sets = build_sets(data)
    secs = [data[p]["seconds"] for p in ids]
    dtypes = {s: sorted({data[p][s]["dtype"] for p in ids}) for s in ("raw", "aligned")}
    log(f"    В анализ вошло пациентов: {len(ids)}; типы кадров: исходные {dtypes['raw']}, выровненные {dtypes['aligned']}")
    log(f"    Время извлечения признаков на пациента (оба куба): {np.mean(secs):.2f} ± {np.std(secs):.2f} с")
    pd.Series(y).value_counts().to_csv(OUT / "class_counts.csv", sep=";", header=["n"], encoding="utf-8-sig")
    log("[1б] Искажение медианного спектра без регистрации (исходный куб против выровненного):")
    log(stage_distortion(ids, data).to_string())

    df = stage_repeated_cv(ids, y, sets, args)
    summary, tests = stage_stats(df)
    log("[3] Средние по повторённой CV (сохранено в repeated_cv_summary.csv):")
    log(summary[["acc_mean", "acc_std", "bal_acc_mean", "macro_f1_mean"]].to_string())
    log("\n    Сравнения (значимые при p < 0,05 отмечены True):")
    show = tests[tests.metric.isin(["acc", "bal_acc"])]
    log(show[["comparison", "descriptor", "model", "metric", "mean_A", "mean_B", "diff", "p_value", "significant_005"]].to_string(index=False))

    log("\n[4] ROC-кривые бинарной задачи ...")
    stage_binary_roc(sets, y, args)
    log("    Важность длин волн ...")
    band = stage_importance(sets, y, args)
    log(band.to_string())
    log(f"\nГотово за {(time.perf_counter() - T0) / 60:.1f} мин. Результаты: {OUT}")
    log("Пришлите папку extra_results целиком (или все .csv и .png из неё).")


if __name__ == "__main__":
    main()
