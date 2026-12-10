# -*- coding: utf-8 -*-
"""Раунд 2: автопоиск кожи по всей картинке для оставшихся16 пациентов.

Идея: если кольцо вокруг очага непригодно (пересвет, губы, волосы, тень) —
найти ЛУЧШИЕ квадратные блоки кожи64x64 по всему кадру:
  - не пересекают очаг (с запасом60 px);
  - валидны на референсном кадре: освещены, не насыщены (>=250), не тёмные;
  - однородные (std/mean < 0.35), яркость 0.25..1.1 p95;
  - ранжируются по близости к очагу; топ-12 блоков -> спектры -> лучший.

Ослабления относительно раунда1: минимум100 px на кадр (вместо300),
порог яркости кадра max(4, 0.05*p95) (вместо8).

Статусы: recovered (>=0.97), recovered_lowconf (0.95..0.97 — используется
с пометкой), still_failed (-> ручной выбор).

Выход: recovery_report2.csv, qc_recovered2/, обновлённый skin_spectra_v2.csv
(только новые файлы; датасет — только чтение).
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
QC2 = SN / "qc_recovered2"

WL_GRID = [round(450.0 + 2.0 * i, 2) for i in range(151)]
CORR_HI, CORR_LO = 0.97, 0.95
BLOCK = 64
TOP_K = 12
SAT = 250


def imread_ru(p, flag=cv2.IMREAD_UNCHANGED):
    return cv2.imdecode(np.fromfile(str(p), np.uint8), flag)


def wl_of(name):
    m = re.search(r"(\d+\.\d+)_nm", name)
    return float(m.group(1)) if m else -1.0


def snv(s):
    return (s - s.mean()) / (s.std() + 1e-12)


def main():
    QC2.mkdir(parents=True, exist_ok=True)

    # шаблон из ok
    df = pd.read_csv(SN / "skin_spectra.csv")
    ok_ids = df.loc[df["status"] == "ok", "Patient_ID"].astype(str).tolist()
    specs_ok = []
    for p in ok_ids:
        f = CACHE / f"{p}.npz"
        if f.exists():
            s = np.load(f)["spec"]
            if not np.any(np.isnan(s)):
                specs_ok.append(s)
    template = np.mean([snv(s) for s in specs_ok], axis=0)
    print(f"Шаблон: {len(specs_ok)} спектров", flush=True)

    # кому раунд1 не помог
    rep1 = pd.read_csv(SN / "recovery_report.csv")
    todo = rep1.loc[rep1["status"] == "still_failed", "patient_id"].astype(str).tolist()
    print(f"Раунд 2: {len(todo)} пациентов", flush=True)

    rows = []
    for pid in todo:
        r = recover_grid(pid, template)
        rows.append(r)
        print(f"[{pid}] {r['status']} block={r['best_candidate']} "
              f"corr={r['corr']}", flush=True)
    rep2 = pd.DataFrame(rows)
    rep2.to_csv(SN / "recovery_report2.csv", index=False)
    print("\nСпасено раундом2:",
          sum(r["status"].startswith("recovered") for r in rows), "/", len(rows))

    # --- обновление skin_spectra_v2.csv ---
    v2 = pd.read_csv(SN / "skin_spectra_v2.csv")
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
    left = v2.loc[v2["status"] == "rejected_final", "Patient_ID"].astype(str).tolist()
    print("Остались отклонёнными:", left)


def recover_grid(pid, template):
    folder = CUBES / pid
    tifs = sorted(folder.glob("*_nm_aligned.tif"), key=lambda x: wl_of(x.name))
    masks = sorted(MASKS.glob(f"{pid}_*.png"))
    if not tifs or not masks:
        return dict(patient_id=pid, status="no_data", best_candidate="",
                    corr=np.nan, spec=[np.nan] * 151)
    m = imread_ru(masks[0], cv2.IMREAD_GRAYSCALE)
    mb = (m > 127).astype(np.uint8)
    mb_dil = cv2.dilate(mb, cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (121, 121)))  # запас 60 px вокруг очага

    # референс: из600/450/750 выбираем кадр с минимальной долей насыщения
    by_wl = {wl_of(t.name): t for t in tifs}
    refs = [w for w in (600.0, 450.0, 750.0) if w in by_wl] or \
           [wl_of(tifs[len(tifs) // 2].name)]
    best_ref, best_sat = None, 1e9
    for w in refs:
        im = imread_ru(by_wl[w], cv2.IMREAD_GRAYSCALE)
        if im is None:
            continue
        s = float((im >= SAT).mean())
        if s < best_sat:
            best_ref, best_sat = w, s
    im_ref = imread_ru(by_wl[best_ref], cv2.IMREAD_GRAYSCALE)
    p95 = float(np.percentile(im_ref, 95))
    sat = im_ref >= SAT
    med = cv2.medianBlur(im_ref, 15)
    dark = (im_ref < 0.65 * med) & (im_ref > 0)
    lit = im_ref > max(4.0, 0.05 * p95)
    valid = lit & ~dark & ~sat

    # --- сетка блоков ---
    h, w = im_ref.shape
    ys, xs = np.nonzero(mb)
    cy, cx = float(ys.mean()), float(xs.mean())
    blocks = []
    for y0 in range(0, h - BLOCK + 1, BLOCK):
        for x0 in range(0, w - BLOCK + 1, BLOCK):
            blk = np.zeros_like(mb, dtype=bool)
            blk[y0:y0 + BLOCK, x0:x0 + BLOCK] = True
            if (blk & mb_dil).any():
                continue
            v = blk & valid
            vf = v.sum() / (BLOCK * BLOCK)
            if vf < 0.8:
                continue
            vals = im_ref[v]
            br = float(np.median(vals)) / max(p95, 1e-6)
            if not (0.25 <= br <= 1.1):
                continue
            u = float(vals.std() / max(vals.mean(), 1e-6))
            if u > 0.35:
                continue
            dist = np.hypot(x0 + BLOCK / 2 - cx, y0 + BLOCK / 2 - cy)
            blocks.append((dist, u, blk))
    if not blocks:
        return dict(patient_id=pid, status="still_failed",
                    best_candidate="no_blocks", corr=-1.0, spec=[np.nan] * 151)
    blocks.sort(key=lambda b: (round(b[0] / 100), b[1]))  # ближе -> однороднее
    chosen = [b[2] for b in blocks[:TOP_K]]

    # --- спектры блоков за один проход ---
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
        good = (im < SAT) & (im > max(4, 0.05 * float(np.percentile(im, 95))))
        for k, blk in enumerate(chosen):
            px = im[blk & good]
            acc[k].append(float(np.median(px)) if len(px) >= 100 else np.nan)
    if n_frames < 140:
        return dict(patient_id=pid, status="still_failed",
                    best_candidate="few_frames", corr=-1.0, spec=[np.nan] * 151)

    best = dict(corr=-1.0, spec=None, name="", rect=None)
    for k, blk in enumerate(chosen):
        spec = np.array(acc[k])
        n_valid = int(np.sum(~np.isnan(spec)))
        if n_valid < 100:
            continue
        if np.isnan(spec).any():
            ii = np.flatnonzero(~np.isnan(spec))
            spec[np.isnan(spec)] = np.interp(np.flatnonzero(np.isnan(spec)),
                                              ii, spec[ii])
        c = float(np.corrcoef(snv(spec), template)[0, 1])
        if c > best["corr"]:
            by, bx = np.nonzero(blk)
            best = dict(corr=c, spec=spec, name=f"block{k}@ref{best_ref:.0f}",
                        rect=(int(bx.min()), int(by.min())))

    if best["spec"] is None:
        status = "still_failed"
    elif best["corr"] >= CORR_HI:
        status = "recovered"
    elif best["corr"] >= CORR_LO:
        status = "recovered_lowconf"
    else:
        status = "still_failed"
    if best["spec"] is not None:
        _qc(pid, best, im_ref, mb)
    return dict(patient_id=pid, status=status, best_candidate=best["name"],
                corr=round(best["corr"], 4), rect=best.get("rect"),
                spec=(np.round(best["spec"], 3).tolist()
                      if best["spec"] is not None else [np.nan] * 151))


def _qc(pid, best, im_ref, mb):
    vis = cv2.cvtColor(im_ref, cv2.COLOR_GRAY2BGR)
    if best.get("rect"):
        x0, y0 = best["rect"]
        cv2.rectangle(vis, (x0, y0), (x0 + BLOCK, y0 + BLOCK),
                      (0, 255, 0), 3)
    vis[mb > 0] = (255, 0, 0)
    cv2.putText(vis, f"{pid} {best['name']} corr={best['corr']:.3f}",
                (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    cv2.imwrite(str(QC2 / f"{pid}.png"), vis)


if __name__ == "__main__":
    main()
