# -*- coding: utf-8 -*-
"""Доработка по замечаниям рецензента + гамма-QC для тёмных кадров.

1) 717982: участок вручную на НОСУ (rect648,672,64x64) вместо зоны у глаза.
2) 675495: повторный поиск с запретом ВОЛОС: доля тёмных линий <1%.
3) 754068: повторный поиск без ТЕНИ: доля пикселей <0.15*p95 <2%,
   медиана блока >=0.4*p95.
   Новый участок принимается только если corr >= 0.97 (иначе — старый).
4) QC для кадров с p95<70 (реально тёмные снимки) рисуются с
   гамма-подсветкой для видимости (в подписи +gamma).

Датасет — только чтение; изменения только в skin_norm/.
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
QC_FINAL = SN / "qc_final"

WL_GRID = [round(450.0 + 2.0 * i, 2) for i in range(151)]
SAT = 250
MANUAL_RECTS = {}                                # ручные участки (пока пусто)
STRICT = {                                      # жёсткие параметры поиска
    "675495": dict(max_dark=0.01, max_black=0.02, min_bright=0.35,
                   max_bright=1.05, max_u=0.30),
    "754068": dict(max_dark=0.03, max_black=0.02, min_bright=0.40,
                   max_bright=1.05, max_u=0.30),
    # у717982 блоки только НИЖЕ очага (y>=600) — уходим от глаза к носу
    "717982": dict(max_dark=0.01, max_black=0.02, min_bright=0.35,
                   max_bright=1.05, max_u=0.30, y0_min=600),
}


def imread_ru(p, f=cv2.IMREAD_GRAYSCALE):
    return cv2.imdecode(np.fromfile(str(p), np.uint8), f)


def wl_of(name):
    m = re.search(r"(\d+\.\d+)_nm", name)
    return float(m.group(1)) if m else -1.0


def snv(s):
    return (s - s.mean()) / (s.std() + 1e-12)


def load_ctx(pid):
    folder = CUBES / pid
    tifs = sorted(folder.glob("*_nm_aligned.tif"), key=lambda x: wl_of(x.name))
    by_wl = {wl_of(t.name): t for t in tifs}
    m = imread_ru(sorted(MASKS.glob(f"{pid}_*.png"))[0])
    return tifs, by_wl, (m > 127).astype(np.uint8)


def spectrum_from_rect(pid, tifs, mb, x0, y0, size=64):
    rect = np.zeros_like(mb, dtype=bool)
    rect[y0:y0 + size, x0:x0 + size] = True
    if (rect & mb).any():
        return None, "rect overlaps lesion"
    acc, n_frames = [], 0
    for t in tifs:
        w = wl_of(t.name)
        idx = int(round((w - 450.0) / 2.0))
        if not (0 <= idx < 151) or abs(WL_GRID[idx] - w) > 0.01:
            continue
        im = imread_ru(t)
        if im is None or im.shape != mb.shape:
            continue
        n_frames += 1
        good = (im < SAT) & (im > 5)
        px = im[rect & good]
        acc.append(float(np.median(px)) if len(px) >= 100 else np.nan)
    if n_frames < 140:
        return None, f"few frames {n_frames}"
    s = np.array(acc)
    nv = int(np.sum(~np.isnan(s)))
    if nv < 143:
        return None, f"n_valid {nv} < 143"
    if np.isnan(s).any():
        ii = np.flatnonzero(~np.isnan(s))
        s[np.isnan(s)] = np.interp(np.flatnonzero(np.isnan(s)), ii, s[ii])
    return s, "ok"


def strict_search(pid, mb, tifs, p):
    """Поиск блока с жёсткими ограничениями (волосы/тень/яркость)."""
    ref = next((w for w in (600.0, 450.0, 550.0, 700.0) if w in {wl_of(t.name) for t in tifs}),
               600.0)
    t_ref = next(t for t in tifs if abs(wl_of(t.name) - ref) < .01)
    im_ref = imread_ru(t_ref)
    p95 = float(np.percentile(im_ref, 95))
    med = cv2.medianBlur(im_ref, 15)
    dark = (im_ref < 0.65 * med) & (im_ref > 0)
    black = im_ref < 0.15 * p95
    lit = im_ref > max(4.0, 0.05 * p95)
    sat = im_ref >= SAT
    mb_dil = cv2.dilate(mb, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (121, 121)))
    h, w = im_ref.shape
    ys, xs = np.nonzero(mb)
    cy, cx = float(ys.mean()), float(xs.mean())
    blocks = []
    for y0 in range(0, h - 64 + 1, 32):
        for x0 in range(0, w - 64 + 1, 32):
            if y0 < p.get("y0_min", 0):
                continue
            blk = np.zeros_like(mb, dtype=bool)
            blk[y0:y0 + 64, x0:x0 + 64] = True
            if (blk & mb_dil).any():
                continue
            n = 4096
            dark_f = float((blk & dark).sum()) / n
            black_f = float((blk & black).sum()) / n
            if dark_f >= p["max_dark"] or black_f >= p["max_black"]:
                continue
            v = blk & lit & ~sat
            if v.sum() / n < 0.75:
                continue
            vals = im_ref[v]
            mv = float(np.median(vals))
            br = mv / max(p95, 1e-6)
            if not (p["min_bright"] <= br <= p["max_bright"]):
                continue
            u = float(vals.std() / max(vals.mean(), 1e-6))
            if u > p["max_u"]:
                continue
            dist = np.hypot(x0 + 32 - cx, y0 + 32 - cy)
            blocks.append((dist, u, (x0, y0), blk))
    blocks.sort(key=lambda b: (round(b[0] / 100), b[1]))
    return blocks, im_ref, p95, ref


def draw_qc(pid, im, mb, zone_rect, label):
    p95 = float(np.percentile(im, 95))
    img = im.astype(np.float32)
    if p95 < 70:                       # тёмный кадр — гамма-подсветка
        p99 = float(np.percentile(im, 99)) or 1.0
        img = np.clip(img / max(p99, 1.0), 0, 1) ** 0.45 * 255.0
        label += " +gamma"
    vis = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_GRAY2BGR)
    if zone_rect is not None:
        x0, y0 = zone_rect
        cv2.rectangle(vis, (x0, y0), (x0 + 64, y0 + 64), (0, 255, 0), 3)
    vis[mb > 0] = (255, 0, 0)
    cv2.putText(vis, label, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                (255, 255, 255), 2)
    cv2.imwrite(str(QC_FINAL / f"{pid}.png"), vis)


def main():
    df = pd.read_csv(SN / "skin_spectra_v2.csv")
    spec_cols = [c for c in df.columns if c.startswith("skin_")]
    ok = df["status"] == "ok"
    M = np.vstack([df.loc[i, spec_cols].astype(float).values for i in df.index[ok]])
    template = np.mean([snv(r) for r in M], axis=0)

    report = []
    for pid, rect in MANUAL_RECTS.items():
        tifs, by_wl, mb = load_ctx(pid)
        s, st = spectrum_from_rect(pid, tifs, mb, *rect)
        if s is None:
            report.append((pid, "FAIL", st, np.nan))
            continue
        c = float(np.corrcoef(snv(s), template)[0, 1])
        row = df.index[df["Patient_ID"].astype(str) == pid][0]
        old = float(df.loc[row, "template_corr"])
        if c >= 0.97:
            for j, cn in enumerate(spec_cols):
                df.loc[row, cn] = s[j]
            df.loc[row, "template_corr"] = round(c, 4)
            df.loc[row, "status"] = "recovered"
            report.append((pid, "REPLACED", f"manual nose rect", round(c, 4)))
        else:
            report.append((pid, "KEPT_OLD", f"new corr {c:.4f} < 0.97", old))
            # всё равно рисуем новый участок для просмотра
        # QC на лучшем кадре
        bw = next((w for w in (600.0, 450.0, 550.0) if w in by_wl), 600.0)
        im = imread_ru(by_wl[bw])
        new_status = "REPLACED" if c >= 0.97 else "variant"
        draw_qc(pid, im, mb, rect,
                f"{pid} NOSE rect corr_new={c:.3f} ({new_status}) frame={bw:.0f}nm")

    for pid, p in STRICT.items():
        tifs, by_wl, mb = load_ctx(pid)
        blocks, im_ref, p95, ref = strict_search(pid, mb, tifs, p)
        if not blocks:
            report.append((pid, "FAIL", "no strict blocks", np.nan))
            continue
        # оцениваем до80 ближайших
        best = (-1, None, None)
        for dist, u, rect, blk in blocks[:80]:
            s, st = spectrum_from_rect(pid, tifs, mb, *rect)
            if s is None:
                continue
            c = float(np.corrcoef(snv(s), template)[0, 1])
            if c > best[0]:
                best = (c, s, rect)
        row = df.index[df["Patient_ID"].astype(str) == pid][0]
        old = float(df.loc[row, "template_corr"])
        if best[1] is not None and best[0] >= 0.97:
            for j, cn in enumerate(spec_cols):
                df.loc[row, cn] = best[1][j]
            df.loc[row, "template_corr"] = round(best[0], 4)
            df.loc[row, "status"] = "recovered"
            report.append((pid, "REPLACED", f"strict rect {best[2]}", round(best[0], 4)))
            draw_qc(pid, im_ref, mb, best[2],
                    f"{pid} STRICT rect corr={best[0]:.3f} frame={ref:.0f}nm")
        else:
            report.append((pid, "KEPT_OLD",
                           f"best strict corr={best[0]:.4f}", old))
            # рисуем лучший строгий как предложение (старые координаты не сохранялись)
            if best[2] is not None:
                draw_qc(pid, im_ref, mb, best[2],
                        f"{pid} STRICT-PROPOSED corr={best[0]:.3f} (old kept {old:.3f})")

    df.to_csv(SN / "skin_spectra_v2.csv", index=False)
    print("\n=== ОТЧЁТ ===")
    for r in report:
        print(r)
    # перерисовать гамма-QC для реально тёмных старых (238426, 340682)
    for pid in ("238426", "340682"):
        tifs, by_wl, mb = load_ctx(pid)
        # координаты: восстановить поиском round2 (детерминированно)
        import recover_round2 as r2
        df2 = pd.read_csv(SN / "skin_spectra_v2.csv")
        ok2 = df2["status"] == "ok"
        M2 = np.vstack([df2.loc[i, spec_cols].astype(float).values
                        for i in df2.index[ok2]])
        tpl2 = np.mean([snv(r) for r in M2], axis=0)
        res = r2.recover_grid(pid, tpl2)
        rect = res.get("rect")
        bw = next((w for w in (600.0, 450.0, 550.0, 650.0) if w in by_wl), 600.0)
        im = imread_ru(by_wl[bw])
        draw_qc(pid, im, mb, rect,
                f"{pid} {res['best_candidate']} corr={res['corr']:.3f} frame={bw:.0f}nm")
        print(pid, "QC gamma:", res["best_candidate"], res["corr"])


if __name__ == "__main__":
    main()
