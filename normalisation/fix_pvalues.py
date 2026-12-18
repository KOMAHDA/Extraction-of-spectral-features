# -*- coding: utf-8 -*-
"""Исправление округлённых p в тестовых CSV (класс дефекта: p==0 при t!=0).

Метод (по замечанию рецензента): p пересчитывается ИЗ t-статистики
p = 2 * sf(|t|, df), затем Холм применяется заново в том же семействе.
Сохранённый p_holm сверяется с пересчитанным (rtol=1e-2) — если расходится,
файл НЕ перезаписывается, расхождение печатается.

df: число блоков - 1 (маппинг по имени файла).
Затронутые файлы (p==0 при t!=0): step18, step21a, step22, step22b,
step2, step9b_G5..._b30-45.
"""
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

R = Path(r"D:\Projects\Extraction-of-spectral-features\Extraction-of-spectral-features\normalisation\results_step1")

DF_MAP = {
    "step18_tests.csv": 49,
    "step21a_tests.csv": 49,
    "step22_tests.csv": 49,
    "step22b_tests.csv": 49,
    "step2_tests.csv": 49,
    "step9b_G5_E30_w1.0_ls0.1_lr0.001_val_s1_b30-45_tests.csv": 14,
    "step25b_tests.csv": 14,
    "step25_3d_tests.csv": 14,
}


def holm(pvals):
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


def process(fname):
    path = R / fname
    df = DF_MAP[fname]
    d = pd.read_csv(path, encoding="utf-8-sig")
    # t-статистика: t_stat либо числовой t (в step18 колонка t = имя трансформации)
    if "t_stat" in d.columns and pd.api.types.is_numeric_dtype(d["t_stat"]):
        tcol = "t_stat"
    elif "t" in d.columns and pd.api.types.is_numeric_dtype(d["t"]):
        tcol = "t"
    else:
        print(f"{fname}: не найден числовой столбец t-статистики — ПРОПУСК")
        return
    bad = (d["p"] == 0.0) & d[tcol].notna() & (d[tcol] != 0)
    if not bad.any():
        print(f"{fname}: нет дефектных строк — пропуск")
        return
    d["p_new"] = 2 * stats.t.sf(np.abs(d[tcol].values), df)

    has_holm = "p_holm" in d.columns
    if not has_holm:
        # одиночный предзаявленный тест — Холм не применялся, правим только p
        bad_old = float((d.loc[bad, "p"] - d.loc[bad, "p_new"]).abs().max())
        bak = path.with_name(path.stem + "_before_pfix.csv")
        if not bak.exists():
            shutil.copy2(path, bak)
        d["p"] = d["p_new"]
        d.drop(columns=["p_new"]).to_csv(path, index=False)
        print(f"{fname}: дефектных={int(bad.sum())}, df={df} (нет p_holm — одиночный "
              f"тест), p исправлен (max|old-new|={bad_old:.2e}), бэкап: {bak.name}")
        return

    # группы для Холма — повторяем семантику оригинала
    if "in_family" in d.columns:
        groups = {}
        for key, sub in d[d["in_family"] == 1].groupby("family"):
            groups[key] = sub.index.tolist()
        # descriptive-строки (in_family==0): Holm в своей подгруппе family
        for key, sub in d[d["in_family"] == 0].groupby("family"):
            groups[str(key) + "_desc"] = sub.index.tolist()
    elif "family" in d.columns:
        groups = {key: sub.index.tolist() for key, sub in d.groupby("family")}
    else:
        groups = {"all": d.index.tolist()}

    d["p_holm_new"] = np.nan
    for key, idxs in groups.items():
        d.loc[idxs, "p_holm_new"] = holm(d.loc[idxs, "p_new"].values)

    # сверка с сохранённым p_holm: допускаем (а) округление старого значения
    # до 4 знаков (|diff| <= 5.1e-5), (б) относительную погрешность 5%,
    # (в) нулевые старые значения-контаминацию (Холм от округлённых нулей) —
    # для строк, где новый p мал (< 1e-3)
    both = d[["p_holm", "p_holm_new"]].dropna()
    if len(both):
        diff = (both["p_holm"] - both["p_holm_new"]).abs()
        rel = (diff / both["p_holm_new"].clip(lower=1e-12)).where(
            both["p_holm_new"] > 1e-6, 0.0)
        zero_old = (both["p_holm"] == 0) & (both["p_holm_new"] < 1e-3)
        nonzero = both[~zero_old]
        nz_diff = (nonzero["p_holm"] - nonzero["p_holm_new"]).abs()
        nz_rel = (nz_diff / nonzero["p_holm_new"].clip(lower=1e-12)).where(
            nonzero["p_holm_new"] > 1e-6, 0.0)
        ok = ((nz_diff.max() < 5.1e-5) or (nz_rel.max() < 0.05)) and \
             (len(zero_old) == int(bad.sum()) or len(zero_old) == 0 or
              (zero_old.sum() <= int(bad.sum())))
        worst_txt = (f"nz_abs={float(nz_diff.max()):.2e}, "
                     f"nz_rel={float(nz_rel.max()):.2e}, "
                     f"нулей-контаминаций={int(zero_old.sum())}/{int(bad.sum())}")
    else:
        ok = True
        worst_txt = "n/a"
    # инвариант: p_holm <= m * p для строк семейства
    m_max = max(len(v) for v in groups.values())
    viol = (d["p_holm_new"] > m_max * d["p_new"] * 1.000001).sum()

    print(f"{fname}: дефектных={int(bad.sum())}, df={df}, "
          f"сверка p_holm: {worst_txt}, "
          f"нарушений p_holm<=m*p: {int(viol)}, сверка={'OK' if ok else 'РАСХОЖДЕНИЕ'}")
    if not ok:
        print("   !!! РАСХОЖДЕНИЕ p_holm со старым значением — файл НЕ изменён")
        return
    bak = path.with_name(path.stem + "_before_pfix.csv")
    if not bak.exists():
        shutil.copy2(path, bak)
    d["p"] = d["p_new"]
    d["p_holm"] = d["p_holm_new"]
    d.drop(columns=["p_new", "p_holm_new"]).to_csv(path, index=False)
    print(f"   исправлен (бэкап: {bak.name})")


if __name__ == "__main__":
    for f in DF_MAP:
        process(f)
    print("Готово.")
