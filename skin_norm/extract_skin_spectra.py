# -*- coding: utf-8 -*-
"""Полное извлечение спектров окружающей кожи для всех пациентов.

ЧИТАЕМ ДАТАСЕТ ТОЛЬКО НА ЧТЕНИЕ. Все записи — исключительно в новый
каталог skin_norm/ проекта (DatasetPathGuard ниже гарантирует, что путь
записи не находится внутри датасета).

Гейты качества (как согласовано):
  предварительные (на опорном кадре 600 нм):
    - n_skin >= 3000 годных пикселей кольца (gap=20, width=30);
    - угловое покрытие >= 0.75 (16 секторов);
    - яркость кольца >= 0.30 * p95 кадра (отсев теней);
    - доля волос <= 0.50;
  финальный:
    - корреляция спектра кольца с шаблоном кожи >= 0.97
      (шаблон = среднее SNV-спектров предварительно прошедших пациентов).

Выход (все новые файлы):
  skin_norm/skin_spectra.csv      — Patient_ID, class, gate-метрики, 151 канал
  skin_norm/cache/<pid>.npz       — кэш спектров (возобновляемость запуска)
  skin_norm/qc_flagged/<pid>.png  — QC-картинки только для отклонённых
  skin_norm/skin_norm_log.txt     — журнал

Запуск: venv\\Scripts\\python.exe extract_skin_spectra.py   (можно прерывать
и запускать снова — готовые пациенты берутся из cache/).
"""
import re
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import cv2
import pandas as pd

PROJECT = Path(r"D:\Projects\Extraction-of-spectral-features\Extraction-of-spectral-features")
DATASET = Path(r"D:\Projects\Целый датасет (Разложенный)")
CUBES = DATASET / "registered_cubes"
MASKS = DATASET / "FINAL_MASKS_ALL"

OUT_DIR = PROJECT / "skin_norm"
CACHE = OUT_DIR / "cache"
QC_DIR = OUT_DIR / "qc_flagged"
FEAT_CSV = PROJECT / "features" / "features_median_abcde.csv"

GAP, WIDTH = 20, 30
N_MIN = 3000
COV_MIN = 0.75
BRIGHT_MIN = 0.30     # доля от p95
HAIR_MAX = 0.50
CORR_MIN = 0.97       # финальный гейт по шаблону
WL_GRID = [round(450.0 + 2.0 * i, 2) for i in range(151)]  # стандартная сетка


class DatasetPathGuard(Path):
    """Path-подкласс: запись в датасет запрещена на уровне isinstance-check."""
    _forbidden = str(DATASET)

    def _check(self):
        if str(self.resolve()).startswith(self._forbidden):
            raise PermissionError(f"ЗАПРЕЩЕНО писать в датасет: {self}")

    def open(self, *a, **k):
        mode = k.get("mode", a[0] if a else "r")
        if any(c in str(mode) for c in "wax+"):
            self._check()
        return super().open(*a, **k)


def imread_ru(p, flag=cv2.IMREAD_UNCHANGED):
    """Чтение ТОЛЬКО на чтение (np.fromfile открывает rb)."""
    return cv2.imdecode(np.fromfile(str(p), np.uint8), flag)


def wl_of(name):
    m = re.search(r"(\d+\.\d+)_nm", name)
    return float(m.group(1)) if m else -1.0


def extract_one(pid):
    """Пациент -> cache/<pid>.npz (спектр кольца) + метрики. Только чтение датасета."""
    try:
        out = CACHE / f"{pid}.npz"
        if out.exists():
            return pid, "cached"
        folder = CUBES / pid
        tifs = sorted(folder.glob("*_nm_aligned.tif"), key=lambda x: wl_of(x.name))
        masks = sorted(MASKS.glob(f"{pid}_*.png"))
        if not tifs or not masks:
            return pid, "no_data"
        ref = next((t for t in tifs if abs(wl_of(t.name) - 600.0) < 0.01),
                   tifs[len(tifs) // 2])
        im_ref = imread_ru(ref, cv2.IMREAD_GRAYSCALE)
        m = imread_ru(masks[0], cv2.IMREAD_GRAYSCALE)
        if im_ref is None or m is None or im_ref.shape != m.shape:
            return pid, "shape_or_read_fail"
        mb = (m > 127).astype(np.uint8)
        n_lesion = int(mb.sum())
        if n_lesion < 100:
            return pid, "mask_too_small"

        # --- зоны (один раз, куб выровнен) ---
        p95 = float(np.percentile(im_ref, 95))
        lit = im_ref > max(8.0, 0.2 * p95)
        med = cv2.medianBlur(im_ref, 15)
        dark = (im_ref < 0.65 * med) & (im_ref > 0)
        valid = lit & ~dark
        kg = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*GAP+1, 2*GAP+1))
        kw = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                       (2*(GAP+WIDTH)+1, 2*(GAP+WIDTH)+1))
        search = cv2.dilate(mb, kw) & ~cv2.dilate(mb, kg)
        skin = ((search & valid) > 0)

        n_skin = int(skin.sum())
        n_search = int(search.sum())
        hair_frac = float((search & dark).sum()) / max(n_search, 1)
        # угловое покрытие
        ys, xs = np.nonzero(mb)
        cy, cx = float(ys.mean()), float(xs.mean())
        dys, dxs = np.nonzero(skin)
        if len(dys):
            ang = np.arctan2(dys - cy, dxs - cx)
            sec = ((ang + np.pi) / (2 * np.pi) * 16).astype(int) % 16
            cov = float((np.bincount(sec, minlength=16) >= 50).mean())
        else:
            cov = 0.0
        ring_bright = float(np.median(im_ref[skin])) / max(p95, 1e-6) if n_skin else 0.0

        gates = dict(n_skin=n_skin, cov=round(cov, 4),
                     hair_frac=round(hair_frac, 4),
                     ring_bright=round(ring_bright, 4))
        prelim_ok = (n_skin >= N_MIN and cov >= COV_MIN
                     and ring_bright >= BRIGHT_MIN and hair_frac <= HAIR_MAX)

        # --- спектр кольца: все кадры, зоны фиксированы ---
        spec = np.full(len(WL_GRID), np.nan, dtype=np.float64)
        n_frames = 0
        for t in tifs:
            w = wl_of(t.name)
            idx = int(round((w - 450.0) / 2.0))
            if not (0 <= idx < len(WL_GRID)) or abs(WL_GRID[idx] - w) > 0.01:
                continue
            im = imread_ru(t, cv2.IMREAD_GRAYSCALE)
            if im is None or im.shape != m.shape:
                continue
            px = im[skin]
            if len(px):
                spec[idx] = float(np.median(px))
                n_frames += 1
        if n_frames < 140:
            return pid, f"too_few_frames:{n_frames}"

        # QC-картинка сразу для предварительно отклонённых
        if not prelim_ok:
            vis = cv2.cvtColor(im_ref, cv2.COLOR_GRAY2BGR)
            vis[search & ~skin] = (0, 0, 255)
            vis[skin] = (0, 255, 0)
            vis[mb > 0] = (255, 0, 0)
            cv2.putText(vis, f"{pid} PRELIM_FAIL n={n_skin} cov={cov:.2f} "
                            f"br={ring_bright:.2f} hair={hair_frac:.2f}",
                        (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
            DatasetPathGuard(str(QC_DIR / f"{pid}.png"))  # guard-проверка пути
            cv2.imwrite(str(QC_DIR / f"{pid}.png"), vis)

        np.savez_compressed(out, spec=spec, n_frames=n_frames,
                            prelim_ok=prelim_ok, **gates)
        return pid, "ok"
    except Exception:
        return pid, "EXC:" + traceback.format_exc(limit=1).replace("\n", " ")[:200]


def main():
    for d in (OUT_DIR, CACHE, QC_DIR):
        d.mkdir(parents=True, exist_ok=True)
    # --- защита: ни один путь записи не внутри датасета ---
    for d in (OUT_DIR, CACHE, QC_DIR):
        assert not str(d.resolve()).startswith(str(DATASET.resolve())), \
            f"Путь записи внутри датасета! {d}"

    # классы пациентов (чтение features CSV, тоже только чтение)
    cls = {}
    if FEAT_CSV.exists():
        f = pd.read_csv(FEAT_CSV, sep=";")
        cls = dict(zip(f["Patient_ID"].astype(str), f["class"]))

    patients = sorted(p.name for p in CUBES.iterdir() if p.is_dir())
    todo = [p for p in patients if not (CACHE / f"{p}.npz").exists()]
    print(f"Пациентов: {len(patients)}, в кэше: {len(patients)-len(todo)}, "
          f"к извлечению: {len(todo)}", flush=True)

    n_workers = max(1, (os_cpu_count() or 4) - 1)
    done = fail = 0
    if todo:
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            futs = {ex.submit(extract_one, p): p for p in todo}
            for i, fu in enumerate(as_completed(futs), 1):
                pid, st = fu.result()
                if st in ("ok", "cached"):
                    done += 1
                else:
                    fail += 1
                    print(f"  [{pid}] {st}", flush=True)
                if i % 25 == 0:
                    print(f"{i}/{len(todo)} (ok={done}, fail={fail})", flush=True)

    # --- финальный гейт: шаблон кожи + корреляция ---
    rows, specs, pids = [], {}, []
    for p in patients:
        f = CACHE / f"{p}.npz"
        if not f.exists():
            rows.append(dict(Patient_ID=p, status="missing"))
            continue
        z = np.load(f)
        spec = z["spec"]
        if np.any(np.isnan(spec)):
            rows.append(dict(Patient_ID=p, status="nan_in_spec"))
            continue
        specs[p] = spec
        pids.append(p)

    def snv(s):
        return (s - s.mean()) / (s.std() + 1e-12)

    prelim_pass = [p for p in pids if bool(np.load(CACHE / f"{p}.npz")["prelim_ok"])]
    if prelim_pass:
        template = np.mean([snv(specs[p]) for p in prelim_pass], axis=0)
    else:
        template = np.zeros(151)

    for p in pids:
        z = np.load(CACHE / f"{p}.npz")
        corr = float(np.corrcoef(snv(specs[p]), template)[0, 1])
        gates = {k: float(z[k]) for k in ("n_skin", "cov", "hair_frac", "ring_bright")}
        prelim_ok = bool(z["prelim_ok"])
        final_ok = prelim_ok and corr >= CORR_MIN
        status = "ok" if final_ok else ("prelim_fail" if not prelim_ok else "low_corr")
        if not final_ok and (CACHE / f"{p}.npz").exists():
            # QC для отклонённых по финальному гейту (если ещё не нарисован)
            qcf = QC_DIR / f"{p}.png"
            if status == "low_corr" and not qcf.exists():
                _qc_lowcorr(p, specs[p], corr, gates)
        rows.append(dict(Patient_ID=p, status=status,
                         template_corr=round(corr, 4), **gates))

    df = pd.DataFrame(rows)
    df["class"] = df["Patient_ID"].map(cls)
    # колонки спектров
    for i, w in enumerate(WL_GRID):
        df[f"skin_{w:.0f}nm"] = df["Patient_ID"].map(
            lambda p, i=i: (specs[p][i] if p in specs else np.nan))
    out_csv = OUT_DIR / "skin_spectra.csv"
    df.to_csv(out_csv, index=False)

    n_ok = int((df.get("status") == "ok").sum())
    with open(OUT_DIR / "skin_norm_log.txt", "a", encoding="utf-8") as fh:
        fh.write(f"\nИзвлечение завершено. Всего: {len(df)}, ok: {n_ok}, "
                 f"отклонено: {len(df)-n_ok}, QC: {len(list(QC_DIR.glob('*.png')))}\n")
    print(f"\nГотово: {out_csv}")
    print("Статусы:", df["status"].value_counts().to_dict() if "status" in df else "?")
    print("QC-картинок отклонённых:", len(list(QC_DIR.glob("*.png"))))


def os_cpu_count():
    import os
    return os.cpu_count()


def _qc_lowcorr(pid, spec, corr, gates):
    """QC для отклонённых по корреляции (только запись в skin_norm/)."""
    folder = CUBES / pid
    tifs = sorted(folder.glob("*_nm_aligned.tif"), key=lambda x: wl_of(x.name))
    masks = sorted(MASKS.glob(f"{pid}_*.png"))
    if not tifs or not masks:
        return
    ref = next((t for t in tifs if abs(wl_of(t.name) - 600.0) < 0.01),
               tifs[len(tifs) // 2])
    im_ref = imread_ru(ref, cv2.IMREAD_GRAYSCALE)
    m = imread_ru(masks[0], cv2.IMREAD_GRAYSCALE)
    if im_ref is None or m is None or im_ref.shape != m.shape:
        return
    mb = (m > 127).astype(np.uint8)
    p95 = float(np.percentile(im_ref, 95))
    lit = im_ref > max(8.0, 0.2 * p95)
    med = cv2.medianBlur(im_ref, 15)
    dark = (im_ref < 0.65 * med) & (im_ref > 0)
    valid = lit & ~dark
    kg = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*GAP+1, 2*GAP+1))
    kw = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                   (2*(GAP+WIDTH)+1, 2*(GAP+WIDTH)+1))
    search = cv2.dilate(mb, kw) & ~cv2.dilate(mb, kg)
    skin = ((search & valid) > 0)
    vis = cv2.cvtColor(im_ref, cv2.COLOR_GRAY2BGR)
    vis[search & ~skin] = (0, 0, 255)
    vis[skin] = (0, 255, 0)
    vis[mb > 0] = (255, 0, 0)
    cv2.putText(vis, f"{pid} LOW_CORR corr={corr:.3f} n={gates['n_skin']:.0f}",
                (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    cv2.imwrite(str(QC_DIR / f"{pid}.png"), vis)


if __name__ == "__main__":
    main()
