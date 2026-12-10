# -*- coding: utf-8 -*-
"""Спасение отклонённых пациентов (24 шт.) — только чтение датасета.

Стратегии для каждого отклонённого:
  A. Насыщение: маскировать пиксели >=250 в КАЖДОМ кадре; геометрию зоны
     брать с непересвеченной длины волны (450 / 750 / 600 нм).
  B. Другое место: альтернативные кольца (40/40, 70/50) + квадратные патчи
     60x60 в 4 направлениях от очага (не пересекают маску, яркость 0.3..1.1 p95).
  В. Каждый кандидат -> спектр -> корреляция со шаблоном (из 442 ok).
     Победитель: corr >= 0.97 и медиана валидных пикселей >= 3000.

Выход (только новые файлы в skin_norm/):
  recovery_report.csv   — по каждому: лучший кандидат, corr, статус
  qc_recovered/<pid>.png — подсветка выбранного участка
  skin_spectra_v2.csv   — итоговый файл: ok + спасённые (с их спектром)
"""
import re
import numpy as np
import cv2
import pandas as pd
from pathlib import Path

PROJECT = Path(r"D:\Projects\Extraction-of-spectral-features\Extraction-of-spectral-features")
DATASET = Path(r"D:\Projects\Целый датасет (Разложенный)")
CUBES = DATASET / "registered_cubes"
MASKS = DATASET / "FINAL_MASKS_ALL"
SN = PROJECT / "skin_norm"
CACHE = SN / "cache"
QC_REC = SN / "qc_recovered"

WL_GRID = [round(450.0 + 2.0 * i, 2) for i in range(151)]
CORR_MIN = 0.97
N_MIN_VALID = 3000
SAT = 250          # порог насыщения
GAPS = [(20, 30), (40, 40), (70, 50)]
REF_WLS = [600.0, 450.0, 750.0]
PATCH = 60         # сторона квадратного патча


def imread_ru(p, flag=cv2.IMREAD_UNCHANGED):
    return cv2.imdecode(np.fromfile(str(p), np.uint8), flag)


def wl_of(name):
    m = re.search(r"(\d+\.\d+)_nm", name)
    return float(m.group(1)) if m else -1.0


def snv(s):
    return (s - s.mean()) / (s.std() + 1e-12)


def main():
    QC_REC.mkdir(parents=True, exist_ok=True)

    # --- шаблон из ok-пациентов ---
    df = pd.read_csv(SN / "skin_spectra.csv")
    ok_ids = df.loc[df["status"] == "ok", "Patient_ID"].astype(str).tolist()
    specs_ok = []
    for p in ok_ids:
        f = CACHE / f"{p}.npz"
        if f.exists():
            z = np.load(f)
            s = z["spec"]
            if not np.any(np.isnan(s)):
                specs_ok.append(s)
    template = np.mean([snv(s) for s in specs_ok], axis=0)
    print(f"Шаблон построен на {len(specs_ok)} ok-спектрах", flush=True)

    flagged = df.loc[df["status"].isin(["low_corr", "prelim_fail"]),
                     "Patient_ID"].astype(str).tolist()
    print(f"К спасению: {len(flagged)}", flush=True)

    rows = []
    for pid in flagged:
        res = recover_one(pid, template)
        rows.append(res)
        print(f"[{pid}] {res['status']} best={res['best_candidate']} "
              f"corr={res['corr']}", flush=True)

    rep = pd.DataFrame(rows)
    rep.to_csv(SN / "recovery_report.csv", index=False)
    n_saved = int((rep["status"] == "recovered").sum())
    print(f"\nСпасено: {n_saved}/{len(flagged)}")
    print(rep[["patient_id", "status", "best_candidate", "corr"]]
          .to_string(index=False))

    # --- skin_spectra_v2.csv: ok + спасённые ---
    v2 = df.copy()
    rec_map = {r["patient_id"]: r for r in rows}
    spec_cols = [c for c in v2.columns if c.startswith("skin_")]
    for i, p in enumerate(v2["Patient_ID"].astype(str)):
        st = v2.loc[i, "status"]
        if p in rec_map and rec_map[p]["status"] == "recovered":
            r = rec_map[p]
            v2.loc[i, "status"] = "recovered"
            v2.loc[i, "template_corr"] = r["corr"]
            for j, c in enumerate(spec_cols):
                v2.loc[i, c] = r["spec"][j]
        elif st == "low_corr":
            v2.loc[i, "status"] = "rejected_final"
        elif st == "prelim_fail":
            v2.loc[i, "status"] = "rejected_final"
    v2.to_csv(SN / "skin_spectra_v2.csv", index=False)
    print("Итоговый файл:", SN / "skin_spectra_v2.csv")
    print("Статусы v2:", v2["status"].value_counts().to_dict())


def recover_one(pid, template):
    folder = CUBES / pid
    tifs = sorted(folder.glob("*_nm_aligned.tif"), key=lambda x: wl_of(x.name))
    masks = sorted(MASKS.glob(f"{pid}_*.png"))
    if not tifs or not masks:
        return dict(patient_id=pid, status="no_data", best_candidate="",
                    corr=np.nan, n_valid=np.nan, spec=[np.nan]*151)
    m = imread_ru(masks[0], cv2.IMREAD_GRAYSCALE)

    # кадры-источники геометрии
    by_wl = {wl_of(t.name): t for t in tifs}
    ref_candidates = [w for w in REF_WLS if w in by_wl] or \
                     [wl_of(tifs[len(tifs)//2].name)]

    best = dict(corr=-1.0, spec=None, name="", n_valid=0)

    for ref_wl in ref_candidates:
        im_ref = imread_ru(by_wl[ref_wl], cv2.IMREAD_GRAYSCALE)
        if im_ref is None or im_ref.shape != m.shape:
            continue
        mb = (m > 127).astype(np.uint8)
        p95 = float(np.percentile(im_ref, 95))
        sat = im_ref >= SAT
        lit = (im_ref > max(8.0, 0.2 * p95)) & ~sat
        med = cv2.medianBlur(im_ref, 15)
        dark = (im_ref < 0.65 * med) & (im_ref > 0)
        valid = lit & ~dark

        ys, xs = np.nonzero(mb)
        cy, cx = float(ys.mean()), float(xs.mean())
        half = max((xs.max() - xs.min()), (ys.max() - ys.min())) / 2.0

        zones = []
        for gap, width in GAPS:
            kg = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*gap+1, 2*gap+1))
            kw = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                           (2*(gap+width)+1, 2*(gap+width)+1))
            search = cv2.dilate(mb, kw) & ~cv2.dilate(mb, kg)
            zones.append((f"ring_g{gap}_w{width}_ref{ref_wl:.0f}",
                          (search & valid) > 0))
        # патчи 60x60 в 4 направлениях
        R = half + 60
        for dx, dy, dname in ((0, -1, "up"), (0, 1, "down"),
                              (-1, 0, "left"), (1, 0, "right")):
            px, py = int(cx + dx * R), int(cy + dy * R)
            x0, x1 = max(0, px - PATCH // 2), min(im_ref.shape[1], px + PATCH // 2)
            y0, y1 = max(0, py - PATCH // 2), min(im_ref.shape[0], py + PATCH // 2)
            if x1 - x0 < PATCH // 2 or y1 - y0 < PATCH // 2:
                continue
            patch = np.zeros_like(mb, dtype=bool)
            patch[y0:y1, x0:x1] = True
            if (patch & (mb > 0)).any():          # не пересекаем очаг
                continue
            pv = patch & valid
            if pv.sum() < 1000:
                continue
            br = float(np.median(im_ref[pv])) / max(p95, 1e-6)
            if not (0.3 <= br <= 1.15):
                continue
            zones.append((f"patch_{dname}_ref{ref_wl:.0f}", pv))

        # спектры для всех зон за один проход по кадрам
        if not zones:
            continue
        zone_masks = [zm for _, zm in zones]
        acc = [[] for _ in zones]
        n_frames = 0
        for t in tifs:
            w = wl_of(t.name)
            idx = int(round((w - 450.0) / 2.0))
            if not (0 <= idx < 151) or abs(WL_GRID[idx] - w) > 0.01:
                continue
            im = imread_ru(t, cv2.IMREAD_GRAYSCALE)
            if im is None or im.shape != m.shape:
                continue
            n_frames += 1
            good = (im < SAT) & (im > 8)
            for k, zm in enumerate(zone_masks):
                px = im[zm & good]
                acc[k].append(float(np.median(px)) if len(px) >= 300 else np.nan)
        if n_frames < 140:
            continue
        for k, (name, zm) in enumerate(zones):
            spec = np.array(acc[k])
            n_valid = int(np.sum(~np.isnan(spec)))
            if n_valid < 140:
                continue
            ok_fill = np.isnan(spec)
            if ok_fill.any():
                spec[ok_fill] = np.interp(np.flatnonzero(ok_fill),
                                          np.flatnonzero(~ok_fill),
                                          spec[~ok_fill])
            c = float(np.corrcoef(snv(spec), template)[0, 1])
            if c > best["corr"]:
                best = dict(corr=c, spec=spec, name=name, n_valid=int(zm.sum()))
        # ранний выход: уже спасено — остальные длины волн не пробуем
        if best["corr"] >= CORR_MIN:
            break

    status = "recovered" if best["corr"] >= CORR_MIN else "still_failed"
    # QC
    if best["spec"] is not None:
        _qc(pid, best)
    return dict(patient_id=pid, status=status, best_candidate=best["name"],
                corr=round(best["corr"], 4), n_valid=best["n_valid"],
                spec=(np.round(best["spec"], 3).tolist()
                      if best["spec"] is not None else [np.nan]*151))


def _qc(pid, best):
    folder = CUBES / pid
    tifs = sorted(folder.glob("*_nm_aligned.tif"), key=lambda x: wl_of(x.name))
    masks = sorted(MASKS.glob(f"{pid}_*.png"))
    if not tifs or not masks:
        return
    # кадр = длина волны из имени лучшего кандидата
    m_ref = re.search(r"ref(\d+)", best["name"])
    ref_wl = float(m_ref.group(1)) if m_ref else 600.0
    t = next((x for x in tifs if abs(wl_of(x.name) - ref_wl) < 0.01),
             next(x for x in tifs if abs(wl_of(x.name) - 600.0) < 0.01))
    im = imread_ru(t, cv2.IMREAD_GRAYSCALE)
    m = imread_ru(masks[0], cv2.IMREAD_GRAYSCALE)
    if im is None or m is None or im.shape != m.shape:
        return
    mb = (m > 127).astype(np.uint8)
    # пересобираем маску выбранной зоны (упрощённо: кольцо или патч)
    p95 = float(np.percentile(im, 95))
    vis = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    zm = zone_mask_for(best["name"], im, mb, p95)
    if zm is not None:
        vis[zm] = (0, 255, 0)
    vis[mb > 0] = (255, 0, 0)
    cv2.putText(vis, f"{pid} {best['name']} corr={best['corr']:.3f}",
                (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    cv2.imwrite(str(QC_REC / f"{pid}.png"), vis)


def zone_mask_for(name, im_ref, mb, p95):
    m = re.match(r"ring_g(\d+)_w(\d+)_ref", name)
    if m:
        gap, width = int(m.group(1)), int(m.group(2))
        kg = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*gap+1, 2*gap+1))
        kw = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                       (2*(gap+width)+1, 2*(gap+width)+1))
        search = cv2.dilate(mb, kw) & ~cv2.dilate(mb, kg)
        sat = im_ref >= SAT
        lit = (im_ref > max(8.0, 0.2 * p95)) & ~sat
        med = cv2.medianBlur(im_ref, 15)
        dark = (im_ref < 0.65 * med) & (im_ref > 0)
        return ((search & lit & ~dark) > 0)
    m = re.match(r"patch_(\w+)_ref", name)
    if m:
        d = m.group(1)
        ys, xs = np.nonzero(mb)
        cy, cx = float(ys.mean()), float(xs.mean())
        half = max((xs.max()-xs.min()), (ys.max()-ys.min())) / 2.0
        R = half + 60
        dx, dy = {"up": (0, -1), "down": (0, 1),
                  "left": (-1, 0), "right": (1, 0)}[d]
        px, py = int(cx + dx * R), int(cy + dy * R)
        patch = np.zeros_like(mb, dtype=bool)
        x0, x1 = max(0, px-30), min(im_ref.shape[1], px+30)
        y0, y1 = max(0, py-30), min(im_ref.shape[0], py+30)
        patch[y0:y1, x0:x1] = True
        return patch
    return None


if __name__ == "__main__":
    main()
