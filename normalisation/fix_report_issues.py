# -*- coding: utf-8 -*-
"""Исправления по результатам методологической проверки отчёта v8.

1) Поправка Холма приводится к семействам, ЗАЯВЛЕННЫМ в отчёте:
   - шаг 3  -> 9 тестов (3 модели x 3 метрики), в коде было 3x3;
   - шаг 6b -> 18 тестов (GROUP=10 и GROUP=1 вместе), в коде было по 9;
   - шаг 9 (первые запуски) -> 24 теста (GROUP=5 и GROUP=1 вместе),
     в коде было по 12.
   Исходные CSV сохраняются рядом с суффиксом _before_fix.

2) Парные тесты моделей шага 5 пересчитываются на ИСПРАВЛЕННЫХ данных
   (stepfixB_folds.csv: порог по обучающей части, scale_pos_weight
   по train) вместо старого step5_binary.py (порог по тесту).
   Семейство: 18 тестов (2 задачи x 3 пары x 3 метрики), как в отчёте.
   Результат: step5fix_model_pairs.csv.

Запуск:  venv\\Scripts\\python.exe fix_report_issues.py  (из normalisation\\)
"""
import shutil
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

import step1_protocol as s1

RES = s1.RESULTS_DIR


def backup(path: Path):
    bak = path.with_name(path.stem + "_before_fix.csv")
    if path.exists() and not bak.exists():
        shutil.copy2(path, bak)
    return bak


def reholm(path: Path) -> pd.DataFrame:
    """Пересчитать p_holm по всем строкам файла одним семейством."""
    backup(path)
    df = pd.read_csv(path)
    df["p_holm"] = multipletests(df["p"].values, method="holm")[1]
    df.round(6).to_csv(path, index=False)
    print(f"[Холм] {path.name}: семейство {len(df)} тестов -> p_holm обновлены")
    return df


def fix_step3():
    reholm(RES / "step3_tuned_vs_default.csv")


def fix_step6b():
    files = [RES / "step6b_G10_vs_baseline.csv", RES / "step6b_G1_vs_baseline.csv"]
    raw = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    holm = multipletests(raw["p"].values, method="holm")[1]
    # раскладываем обратно по файлам с сохранением порядка строк
    i = 0
    for f in files:
        df = pd.read_csv(f)
        df["p_holm"] = holm[i : i + len(df)]
        i += len(df)
        df.round(6).to_csv(f, index=False)
        print(f"[Холм] {f.name}: семейство 18 (оба GROUP) -> p_holm обновлены")


def fix_step9_first_runs():
    files = [RES / "step9_G5_E30_vs_baselines.csv", RES / "step9_G1_E30_vs_baselines.csv"]
    raw = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    holm = multipletests(raw["p"].values, method="holm")[1]
    i = 0
    for f in files:
        backup(f)
        df = pd.read_csv(f)
        df["p_holm"] = holm[i : i + len(df)]
        i += len(df)
        df.round(6).to_csv(f, index=False)
        print(f"[Холм] {f.name}: семейство 24 (оба GROUP) -> p_holm обновлены")


def fix_step5_tests():
    """Парные тесты шага 5 на исправленных данных stepfixB_folds.csv."""
    src = RES / "stepfixB_folds.csv"
    if not src.exists():
        print("[Шаг 5] stepfixB_folds.csv не найден — пропускаю")
        return
    df = pd.read_csv(src)
    splits = s1.get_splits(
        np.zeros(467), RES / "splits.json"
    )  # только для размеров фолдов
    n_train = np.mean([len(tr) for tr, _ in splits])
    n_test = np.mean([len(te) for _, te in splits])

    TASKS = ("MM_vs_rest", "malignant_vs_benign")
    METRICS = ("auc", "sens90", "sens95")  # bacc в stepfixB не считался
    pr = []
    for task in TASKS:
        for m1, m2 in combinations(("SVM", "RF", "XGBoost"), 2):
            a = df[(df.task == task) & (df.model == m1)].sort_values("fold")
            b = df[(df.task == task) & (df.model == m2)].sort_values("fold")
            for met in METRICS:
                d, t, p = s1.corrected_ttest(a[met].values, b[met].values, n_train, n_test)
                pr.append(dict(task=task, pair=f"{m1} vs {m2}", metric=met,
                               delta=d, t=t, p=p))
    pr = pd.DataFrame(pr)
    pr["p_holm"] = multipletests(pr.p.values, method="holm")[1]
    out = RES / "step5fix_model_pairs.csv"
    pr.round(4).to_csv(out, index=False)
    print(f"[Шаг 5] {out.name}: семейство {len(pr)} тестов")
    print(pr.round(4).to_string(index=False))
    print(f"[Шаг 5] минимальный p до поправки: {pr.p.min():.4f}, "
          f"минимальный p_holm: {pr.p_holm.min():.4f}")


if __name__ == "__main__":
    fix_step3()
    fix_step6b()
    fix_step9_first_runs()
    fix_step5_tests()
    print("Готово.")
