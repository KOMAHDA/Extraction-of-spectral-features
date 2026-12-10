# -*- coding: utf-8 -*-
"""Раунд 3: последние пациенты (523472, 674532, 753458).

Исправления после диагноза (пересвет только в550-650 нм, референс750 был шумом):
  1. Референс = кадр БЕЗ пересвета (sat<5%) с нормальной экспозицией
     (p95 ближе к180), а не «минимальный пересвет» (там был почти чёрный750).
  2. Блок отбраковывается, если в спектре >8 нан-каналов (т.е. блок лежит
     в пересвеченной зоне на части волн) — без интерполяции целой полосы.
  3. Сетка мельче (шаг32), больше кандидатов (топ-24), абсолютные пороги
     яркости блока25..246 (не только относительно p95).

Выход: recovery_report3.csv, qc_recovered3/, обновлённый skin_spectra_v2.csv.
Датасет — только чтение.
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
QC3 = SN / "qc_recovered3"

WL_GRID = [round(450.0 + 2.0 * i, 2) for i in range(151)]
CORR_HI, CORR_LO = 0.97, 0.95
BLOCK, STRIDE, TOP_K = 64, 32, 300  # оцениваем до300 ближайших кандидатов:
                                     # ближние к очагу зоны часто имеют дыры
                                     # на части волн, полные спектры — у дальних
SAT, N_MAX_NAN = 250, 8


def imread_ru(p, flag=cv2.IMREAD_UNCHANGED):
    return cv2.imdecode(np.fromfile(str(p), np.uint8), flag)


def wl_of(name):
    m = re.search(r"(\d+\.\d+)_nm", name)
    return float(m.group(1)) if m else -1.0


def snv(s):
    return (s - s.mean()) / (s.std() + 1e-12)


def pick_ref(by_wl):
    """Кадр без пересвета с нормальной экспозицией (p95 ближе к180)."""
    best, best_score = None, 1e9
    for w in (450.0, 500.0, 550.0, 600.0, 650.0, 700.0, 750.0):
        if w not in by_wl:
            continue
        im = imread_ru(by_wl[w], cv2.IMREAD_GRAYSCALE)
        if im is None:
            continue
        sat = float((im >= SAT).mean())
        p95 = float(np.percentile(im, 95))
        if sat >= 0.05 or p95 < 80:
            continue
        score = abs(p95 - 180)          # ближе к идеальной экспозиции
        if score < best_score:
            best, best_score = w, score
    return best


def main():
    QC3.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(SN / "skin_spectra.csv")
    ok_ids = df.loc[df["status"] == "ok", "Patient_ID"].astype(str).tolist()
    specs_ok = []
    for p in ok_ids:
        f = SN / "cache" / f"{p}.npz"
        if f.exists():
            s = np.load(f)["spec"]
            if not np.any(np.isnan(s)):
                specs_ok.append(s)
    template = np.mean([snv(s) for s in specs_ok], axis=0)

    v2 = pd.read_csv(SN / "skin_spectra_v2.csv")
    todo = v2.loc[v2["status"] == "rejected_final", "Patient_ID"].astype(str).tolist()
    print("Раунд 3:", todo, flush=True)

    rows = []
    for pid in todo:
        r = recover(pid, template)
        rows.append(r)
        print(f"[{pid}] {r['status']} {r['best_candidate']} corr={r['corr']}",
              flush=True)
    pd.DataFrame(rows).to_csv(SN / "recovery_report3.csv", index=False)

    spec_cols = [c for c in v2.columns if c.startswith("skin_")]
    rec = {r["patient_id"]: r for r in rows
           if r["status"].startswith("recovered")}
    for i, p in enumerate(v2["Patient_ID"].astype(str)):
        if p in rec:
            r = rec[p]
            v2.loc[i, "status"] = r["status"]
            v2.loc[i, "template_corr"] = r["corr"]
            for j, c in enumerate(spec_cols):
                v2.loc[i, c] = r["spec"][j]
    v2.to_csv(SN / "skin_spectra_v2.csv", index=False)
    print("Статусы v2:", v2["status"].value_counts().to_dict())
    print("Итог rejected:",
          v2.loc[v2["status"] == "rejected_final", "Patient_ID"].tolist())


def recover(pid, template):
    folder = CUBES / pid
    tifs = sorted(folder.glob("*_nm_aligned.tif"), key=lambda x: wl_of(x.name))
    masks = sorted(MASKS.glob(f"{pid}_*.png"))
    nan_spec = [np.nan] * 151
    if not tifs or not masks:
        return dict(patient_id=pid, status="no_data", best_candidate="",
                    corr=np.nan, spec=nan_spec)
    m = imread_ru(masks[0], cv2.IMREAD_GRAYSCALE)
    mb = (m > 127).astype(np.uint8)
    mb_dil = cv2.dilate(mb, cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (121, 121)))

    by_wl = {wl_of(t.name): t for t in tifs}
    ref = pick_ref(by_wl)
    if ref is None:
        return dict(patient_id=pid, status="still_failed",
                    best_candidate="no_ref", corr=-1.0, spec=nan_spec)
    im_ref = imread_ru(by_wl[ref], cv2.IMREAD_GRAYSCALE)
    p95 = float(np.percentile(im_ref, 95))
    sat = im_ref >= SAT
    med = cv2.medianBlur(im_ref, 15)
    dark = (im_ref < 0.65 * med) & (im_ref > 0)
    lit = im_ref > max(4.0, 0.05 * p95)
    valid = lit & ~dark & ~sat

    h, w = im_ref.shape
    ys, xs = np.nonzero(mb)
    cy, cx = float(ys.mean()), float(xs.mean())
    blocks = []
    for y0 in range(0, h - BLOCK + 1, STRIDE):
        for x0 in range(0, w - BLOCK + 1, STRIDE):
            blk = np.zeros_like(mb, dtype=bool)
            blk[y0:y0 + BLOCK, x0:x0 + BLOCK] = True
            if (blk & mb_dil).any():
                continue
            v = blk & valid
            if v.sum() / (BLOCK * BLOCK) < 0.75:
                continue
            vals = im_ref[v]
            med_v = float(np.median(vals))
            br = med_v / max(p95, 1e-6)
            if not (0.25 <= br <= 1.1):
                continue
            if not (25 <= med_v <= 246):      # абсолютные границы
                continue
            u = float(vals.std() / max(vals.mean(), 1e-6))
            if u > 0.40:
                continue
            dist = np.hypot(x0 + BLOCK / 2 - cx, y0 + BLOCK / 2 - cy)
            blocks.append((dist, u, blk))
    if not blocks:
        return dict(patient_id=pid, status="still_failed",
                    best_candidate="no_blocks", corr=-1.0, spec=nan_spec)
    blocks.sort(key=lambda b: (round(b[0] / 100), b[1]))
    # уникальные по позиции (шаг32 даёт перекрытие — оставляем разрежённые)
    chosen, seen = [], set()
    for d, u, blk in blocks:
        by, bx = np.nonzero(blk)
        key = (int(bx.min()), int(by.min()))
        if key in seen:
            continue
        seen.add(key)
        chosen.append((key, blk))
        if len(chosen) >= TOP_K:
            break

    acc = [[] for _ in chosen]
    n_frames = 0
    for t in tifs:
        wlv = wl_of(t.name)
        idx = int(round((wlv - 450.0) / 2.0))
        if not (0 <= idx < 151) or abs(WL_GRID[idx] - wlv) > 0.01:
            continue
        im = imread_ru(t, cv2.IMREAD_GRAYSCALE)
        if im is None or im.shape != mb.shape:
            continue
        n_frames += 1
        good = (im < SAT) & (im > 5)
        for k, (_, blk) in enumerate(chosen):
            px = im[blk & good]
            acc[k].append(float(np.median(px)) if len(px) >= 100 else np.nan)
    if n_frames < 140:
        return dict(patient_id=pid, status="still_failed",
                    best_candidate="few_frames", corr=-1.0, spec=nan_spec)

    best = dict(corr=-1.0, spec=None, name="", rect=None)
    for k, (key, blk) in enumerate(chosen):
        spec = np.array(acc[k])
        n_valid = int(np.sum(~np.isnan(spec)))
        if n_valid < 151 - N_MAX_NAN:        # полный спектр, без интерполяции полосы
            continue
        if np.isnan(spec).any():
            ii = np.flatnonzero(~np.isnan(spec))
            spec[np.isnan(spec)] = np.interp(np.flatnonzero(np.isnan(spec)),
                                              ii, spec[ii])
        c = float(np.corrcoef(snv(spec), template)[0, 1])
        if c > best["corr"]:
            best = dict(corr=c, spec=spec,
                        name=f"block@ref{ref:.0f}", rect=key)

    if best["spec"] is None:
        status = "still_failed"
    elif best["corr"] >= CORR_HI:
        status = "recovered"
    elif best["corr"] >= CORR_LO:
        status = "recovered_lowconf"
    else:
        status = "still_failed"
    if best["spec"] is not None:
        vis = cv2.cvtColor(im_ref, cv2.COLOR_GRAY2BGR)
        if best["rect"]:
            x0, y0 = best["rect"]
            cv2.rectangle(vis, (x0, y0), (x0 + BLOCK, y0 + BLOCK),
                          (0, 255, 0), 3)
        vis[mb > 0] = (255, 0, 0)
        cv2.putText(vis, f"{pid} {best['name']} corr={best['corr']:.3f}",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                    (255, 255, 255), 2)
        cv2.imwrite(str(QC3 / f"{pid}.png"), vis)
    return dict(patient_id=pid, status=status, best_candidate=best["name"],
                corr=round(best["corr"], 4), rect=best.get("rect"),
                spec=(np.round(best["spec"], 3).tolist()
                      if best["spec"] is not None else nan_spec))


if __name__ == "__main__":
    main()
