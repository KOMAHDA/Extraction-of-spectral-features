# -*- coding: utf-8 -*-
"""Перерисовка QC спасённых на хорошо экспонированных кадрах.

Проблема: часть QC рисовалась на референсном кадре с минимальным пересветом
(часто750 нм, p95~17 — почти чёрный кадр), из-за чего картинки выглядят
тёмными, хотя спектр нормальный.

Решение: для каждого спасённого пациента
  1) восстановить координаты участка (детерминированный повтор поиска
     с верификацией: пересчитанная corr == сохранённой в skin_spectra_v2);
  2) выбрать ЛУЧШЕ экспонированный кадр (p95 ближе к170, без пересвета);
  3) нарисовать участок на нём -> qc_final/<pid>.png.

Датасет — только чтение. Выход только в skin_norm/qc_final/.
"""
import re
import sys
import numpy as np
import cv2
import pandas as pd
from pathlib import Path

SN = Path(r"D:\Projects\Extraction-of-spectral-features\Extraction-of-spectral-features\skin_norm")
sys.path.insert(0, str(SN))
import recover_flagged as r1
import recover_round2 as r2
import recover_round3 as r3

QC_FINAL = SN / "qc_final"
WL_CANDS = [450.0, 500.0, 550.0, 600.0, 650.0, 700.0, 750.0]


def snv(s):
    return (s - s.mean()) / (s.std() + 1e-12)


def load_template(df, spec_cols):
    ok = df["status"] == "ok"
    M = np.vstack([df.loc[i, spec_cols].astype(float).values
                   for i in df.index[ok]])
    return np.mean([snv(r) for r in M], axis=0)


def bright_frame(tifs, by_wl):
    """Кадр с нормальной экспозицией: p95 в [80,240], ближе к170, мало пересвета."""
    best, best_score = None, 1e9
    for w in WL_CANDS:
        if w not in by_wl:
            continue
        im = r1.imread_ru(by_wl[w], cv2.IMREAD_GRAYSCALE)
        if im is None:
            continue
        p95 = float(np.percentile(im, 95))
        if p95 < 40:
            continue
        sat = float((im >= 250).mean())
        score = abs(p95 - 170) / 100.0 + 3.0 * sat
        if score < best_score:
            best, best_score = w, score
    return best if best is not None else 600.0


def zone_for_round1(pid, name, tifs, by_wl, mb):
    """Геометрия участка из раунда1 считается на кадре ref из имени."""
    m = re.search(r"ref(\d+)", name)
    ref = float(m.group(1)) if m else 600.0
    t = by_wl.get(ref) or next(x for x in tifs if abs(r1.wl_of(x.name) - 600.0) < .01)
    im_ref = r1.imread_ru(t, cv2.IMREAD_GRAYSCALE)
    p95 = float(np.percentile(im_ref, 95))
    return r1.zone_mask_for(name, im_ref, mb, p95)


def block_for_724478(tifs, by_wl, mb):
    """Повтор блочного поиска724478 (параметры inline-скрипта:80 блоков)."""
    mb_dil = cv2.dilate(mb, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (121, 121)))
    t = next(x for x in tifs if abs(r1.wl_of(x.name) - 600.0) < .01)
    im_ref = r1.imread_ru(t, cv2.IMREAD_GRAYSCALE)
    p95 = float(np.percentile(im_ref, 95))
    sat = im_ref >= 250
    med = cv2.medianBlur(im_ref, 15)
    dark = (im_ref < 0.65 * med) & (im_ref > 0)
    lit = im_ref > max(4.0, 0.05 * p95)
    valid = lit & ~dark & ~sat
    h, w = im_ref.shape
    ys, xs = np.nonzero(mb)
    cy, cx = float(ys.mean()), float(xs.mean())
    blocks = []
    for y0 in range(0, h - 64 + 1, 32):
        for x0 in range(0, w - 64 + 1, 32):
            blk = np.zeros_like(mb, dtype=bool)
            blk[y0:y0 + 64, x0:x0 + 64] = True
            if (blk & mb_dil).any():
                continue
            v = blk & valid
            if v.sum() / 4096 < 0.75:
                continue
            vals = im_ref[v]
            mv = float(np.median(vals))
            br = mv / max(p95, 1e-6)
            if not (0.25 <= br <= 1.1 and 25 <= mv <= 246):
                continue
            u = float(vals.std() / max(vals.mean(), 1e-6))
            if u > 0.40:
                continue
            dist = np.hypot(x0 + 32 - cx, y0 + 32 - cy)
            blocks.append((dist, u, blk, (x0, y0)))
    blocks.sort(key=lambda b: (round(b[0] / 100), b[1]))
    return blocks[0][3] if blocks else None  # ближайший (как в inline-скрипте:80 -> топ)


def main():
    QC_FINAL.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(SN / "skin_spectra_v2.csv")
    spec_cols = [c for c in df.columns if c.startswith("skin_")]
    template = load_template(df, spec_cols)

    # отчёты раундов: pid -> (name, corr)
    info = {}
    for f in ("recovery_report.csv", "recovery_report2.csv", "recovery_report3.csv"):
        p = SN / f
        if p.exists():
            d = pd.read_csv(p)
            for _, r in d.iterrows():
                if str(r["status"]).startswith("recovered"):
                    info[str(r["patient_id"])] = (str(r["best_candidate"]),
                                                  float(r["corr"]))

    todo = df[df["status"].isin(["recovered", "recovered_lowconf"])]
    print("К перерисовке:", len(todo), flush=True)
    problems = []
    for _, row in todo.iterrows():
        pid = str(row["Patient_ID"])
        if (QC_FINAL / f"{pid}.png").exists():
            continue   # уже перерисован
        stored = float(row["template_corr"]) if pd.notna(row["template_corr"]) else -1
        name = info.get(pid, ("", stored))[0]
        try:
            zone = None
            if pid == "467492":
                zone_kind = "ring"
            elif pid == "724478":
                rect = block_for_724478(*_tifs_mb(pid))
                zone_kind, zone = ("rect", rect)
            elif name.startswith("ring") or name.startswith("patch"):
                zone_kind, zone = ("round1", name)
            elif pid == "523472":
                r3.TOP_K = 80          # параметры, с которыми он был спасён
                try:
                    res = r3.recover(pid, template)
                finally:
                    r3.TOP_K = 300     # вернуть дефолт для остальных!
                zone_kind, zone = ("rect", res.get("rect"))
                if abs(res["corr"] - stored) > 0.005:
                    problems.append(f"{pid}: corr {res['corr']} != {stored}")
            elif name.startswith("block") and (SN / "recovery_report2.csv").exists() \
                    and pid in _pids_of(SN / "recovery_report2.csv"):
                res = r2.recover_grid(pid, template)
                zone_kind, zone = ("rect", res.get("rect"))
                if abs(res["corr"] - stored) > 0.005:
                    problems.append(f"{pid}: corr {res['corr']} != {stored}")
            elif pid in ("674532", "753458"):
                res = r3.recover(pid, template)
                zone_kind, zone = ("rect", res.get("rect"))
                if abs(res["corr"] - stored) > 0.005:
                    problems.append(f"{pid}: corr {res['corr']} != {stored}")
            else:
                zone_kind, zone = ("rect", None)

            # кадр для отрисовки
            tifs, by_wl, mb = _tifs_mb(pid)
            bw = bright_frame(tifs, by_wl)
            im = r1.imread_ru(by_wl[bw], cv2.IMREAD_GRAYSCALE)
            if im is None or im.shape != mb.shape:
                im = r1.imread_ru(by_wl[600.0] if 600.0 in by_wl else tifs[0],
                                   cv2.IMREAD_GRAYSCALE)
                bw = 600.0
            p95 = float(np.percentile(im, 95))

            if zone_kind == "round1":
                zm = zone_for_round1(pid, name, tifs, by_wl, mb)
            elif zone_kind == "ring":
                kg = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41))
                kw = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (101, 101))
                lit = im > max(8.0, 0.2 * p95)
                med = cv2.medianBlur(im, 15)
                dark = (im < 0.65 * med) & (im > 0)
                zm = ((cv2.dilate(mb, kw) & ~cv2.dilate(mb, kg)) & lit & ~dark) > 0
            else:
                zm = None

            vis = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
            if zm is not None:
                vis[zm] = (0, 255, 0)
            elif zone is not None:
                x0, y0 = zone
                cv2.rectangle(vis, (x0, y0), (x0 + 64, y0 + 64), (0, 255, 0), 3)
            else:
                cv2.putText(vis, "REGION?", (20, 80), cv2.FONT_HERSHEY_SIMPLEX,
                            1.0, (0, 0, 255), 2)
            vis[mb > 0] = (255, 0, 0)
            cv2.putText(vis, f"{pid} {name} corr={stored:.3f} frame={bw:.0f}nm",
                        (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                        (255, 255, 255), 2)
            cv2.imwrite(str(QC_FINAL / f"{pid}.png"), vis)
            print(f"[{pid}] ok frame={bw:.0f} zone={zone_kind}", flush=True)
        except Exception as e:
            problems.append(f"{pid}: EXC {e}")
            print(f"[{pid}] EXC {e}", flush=True)
    print("\nПроблемы верификации:", problems if problems else "нет")


def _pids_of(path):
    d = pd.read_csv(path)
    return set(d.loc[d["status"].str.startswith("recovered"), "patient_id"].astype(str))


def _tifs_mb(pid):
    folder = r1.CUBES / pid
    tifs = sorted(folder.glob("*_nm_aligned.tif"), key=lambda x: r1.wl_of(x.name))
    if pid == "724478":  # куб в bad_ids
        tifs = sorted((r1.DATASET / "bad_ids" / pid).glob("*_aligned.tif"),
                      key=lambda x: r1.wl_of(x.name))
    by_wl = {r1.wl_of(t.name): t for t in tifs}
    masks = sorted(r1.MASKS.glob(f"{pid}_*.png"))
    m = r1.imread_ru(masks[0], cv2.IMREAD_GRAYSCALE)
    return tifs, by_wl, (m > 127).astype(np.uint8)


if __name__ == "__main__":
    main()
