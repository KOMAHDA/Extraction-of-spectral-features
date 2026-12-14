# -*- coding: utf-8 -*-
"""Step 25a (plan section "6. Steps 22b and 25a", sub-item 25a):
shared ROI cache of the hypercubes + quality control.

Run from the `normalisation` folder:
    ..\\venv\\Scripts\\python.exe step25a_roi_cache.py

FIXED choices (declared a priori in the task, nothing is tuned)
--------------------------------------------------------------
* margin    : 20% of the lesion (mask bounding-box) size on every side,
              clipped to the frame borders -- FIXED before any QC estimate.
* geometry  : aspect ratio preserved, resize to fit into 64x64, then
              CENTERED zero padding to exactly 64x64.
* transform : the very same crop/resize/padding for all 151 channels AND
              the mask; channels = INTER_AREA, mask = INTER_NEAREST.
* sources   : registered_cubes\\<pid>\\<pid>_<wl>_nm_aligned.tif, and the
              alternative pattern <pid>_1_<wl>_nm.tif (patient 724478);
              masks FINAL_MASKS_ALL\\<pid>_*.png (first of sorted when a
              patient has two). Dataset is READ-ONLY.
* exclusion flags are computed from STRUCTURAL checks only (missing cube /
  missing or empty mask / channel count / wavelength order / mask-vs-channel
  shape) and are fixed in the manifest BEFORE any quality metric is read.
* 31-channel variant: NOT stored separately; rule recorded in the manifest
  (wls = 450 + 10*i, i = 0..30, i.e. every 5th of the 151 channels),
  derivable on the fly.

Outputs (results_step1):
    step25a_roi\\<pid>.npz        roi float16 151x64x64 + mask uint8 64x64
                                 + meta (JSON string) -- per patient, cached,
                                 rerunning skips existing files
    step25a_roi_manifest.csv     id, class, bbox, scale, padding, QC columns
    step25a_qc_report.csv        QC summary: anomalies, saturation stats
    step25a_roi_examples.png     4 patients per class, ROI @600 nm + mask
and appends experiment_id=step25a to experiments_log.md.
"""
import json
import re
import time
import warnings
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import step1_protocol as s1

warnings.filterwarnings("ignore")

SEED = s1.SEED
OUT = s1.RESULTS_DIR
DATA = Path(r"D:\Projects\Целый датасет (Разложенный)")
CUBES = DATA / "registered_cubes"
MASKS = DATA / "FINAL_MASKS_ALL"
ROI_DIR = OUT / "step25a_roi"
AUDIT = OUT / "patient_audit.csv"

MARGIN = 0.20          # 20% of the lesion size (fixed in advance)
SIZE = 64              # ROI side after resize + centered padding
N_WL = 151
WL0, WL_STEP = 450.0, 2.0
EXAMPLE_WL = 600.0     # channel shown in the visual control
SAT_LEVEL = 250        # saturation threshold (>= 250)
RULE_31CH = ("wls = 450 + 10*i, i = 0..30 (every 5th of the 151 channels); "
             "NOT stored, derivable on the fly")
TIF_RE = re.compile(r"^\d+(?:_\d+)?_([0-9.]+)_nm(?:_aligned)?\.tif$")
EXPECTED_WLS = [round(WL0 + WL_STEP * i, 2) for i in range(N_WL)]
CLASSES = ["BCC", "DF", "HE", "MM", "NE", "PP", "SCC", "SK"]
N_EXAMPLES = 4         # patients per class in the visual control


def log(*a):
    print(*a, flush=True)


# ------------------------------------------------------------------- sources
def list_channels(pid):
    """{wavelength: Path} for one patient + structural flag (or None)."""
    d = CUBES / pid
    if not d.is_dir():
        return {}, "missing_cube"
    avail = {}
    for f in d.iterdir():
        m = TIF_RE.match(f.name)
        if m:
            avail[float(m.group(1))] = f
    if len(avail) != N_WL:
        return avail, f"n_channels={len(avail)}"
    wls = sorted(avail)
    if [round(w, 2) for w in wls] != EXPECTED_WLS:
        return avail, "wl_order_mismatch"
    return avail, None


def get_mask(pid):
    """First mask of sorted(<pid>_*.png); (path, image, structural flag)."""
    ms = sorted(MASKS.glob(f"{pid}_*.png"))
    if not ms:
        return None, None, "missing_mask"
    img = cv2.imdecode(np.fromfile(str(ms[0]), dtype=np.uint8),
                       cv2.IMREAD_GRAYSCALE)
    if img is None:
        return ms[0], None, "mask_undecodable"
    return ms[0], img, None


def geometry(mask_shape, mask):
    """Bounding box + 20% margin (clipped) + fit/padding to 64x64."""
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return None, "empty_mask"
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    mh = int(round((y1 - y0) * MARGIN))
    mw = int(round((x1 - x0) * MARGIN))
    Y0, Y1 = max(0, y0 - mh), min(mask_shape[0], y1 + mh)
    X0, X1 = max(0, x0 - mw), min(mask_shape[1], x1 + mw)
    bw, bh = X1 - X0, Y1 - Y0
    scale = min(SIZE / bw, SIZE / bh)
    nw = max(1, min(SIZE, int(round(bw * scale))))
    nh = max(1, min(SIZE, int(round(bh * scale))))
    pl, pt = (SIZE - nw) // 2, (SIZE - nh) // 2
    return dict(bbox_x=x0, bbox_y=y0, bbox_w=x1 - x0, bbox_h=y1 - y0,
                crop_x=X0, crop_y=Y0, crop_w=bw, crop_h=bh,
                scale=float(scale), new_w=nw, new_h=nh,
                pad_left=pl, pad_top=pt), None


# --------------------------------------------------------------- per patient
def build_roi(pid, mask_img, avail):
    """Crop/resize/pad every channel and the mask with ONE transformation."""
    g, err = geometry(mask_img.shape, mask_img)
    if err:
        return None, err, {}
    X0, Y0, bw, bh = g["crop_x"], g["crop_y"], g["crop_w"], g["crop_h"]
    nw, nh, pl, pt = g["new_w"], g["new_h"], g["pad_left"], g["pad_top"]

    stack = np.zeros((N_WL, SIZE, SIZE), dtype=np.uint8)
    n_sat, n_px, gmin, gmax, n_shape = 0, 0, 255, 0, 0
    wls = sorted(avail)
    for i, wl in enumerate(wls):
        img = cv2.imdecode(np.fromfile(str(avail[wl]), dtype=np.uint8),
                           cv2.IMREAD_GRAYSCALE)
        if img is None:
            return None, f"undecodable_tif_{wl}", {}
        if img.shape != mask_img.shape:
            n_shape += 1
            continue
        reg = img[Y0:Y0 + bh, X0:X0 + bw]
        n_sat += int(np.count_nonzero(reg >= SAT_LEVEL))
        n_px += reg.size
        lo, hi = int(img.min()), int(img.max())
        gmin, gmax = min(gmin, lo), max(gmax, hi)
        r = cv2.resize(reg, (nw, nh), interpolation=cv2.INTER_AREA)
        stack[i, pt:pt + nh, pl:pl + nw] = r
    if n_shape:
        return None, f"shape_mismatch_channels={n_shape}", g

    mreg = mask_img[Y0:Y0 + bh, X0:X0 + bw]
    m = cv2.resize(mreg, (nw, nh), interpolation=cv2.INTER_NEAREST)
    mask64 = np.zeros((SIZE, SIZE), dtype=np.uint8)
    mask64[pt:pt + nh, pl:pl + nw] = (m > 0).astype(np.uint8)

    roi = stack.astype(np.float16)
    qc = dict(roi_min=int(stack.min()), roi_max=int(stack.max()),
              nan_frac=0.0,
              sat_frac_bbox=round(n_sat / max(n_px, 1), 6),
              sat_frac_roi64=round(float(np.mean(stack >= SAT_LEVEL)), 6),
              frame_min=int(gmin), frame_max=int(gmax),
              mask_px64=int(mask64.sum()))
    meta = dict(g)
    meta.update(dict(wl_first=round(min(wls), 2),
                     wl_last=round(max(wls), 2), n_channels=len(wls),
                     wl_order_ok=True, dtype="uint8", margin=MARGIN,
                     roi_size=SIZE, mask_encoding="0/1",
                     mask_shape_ok=True, qc=qc))
    return (roi, mask64, meta, qc), None, g


def process_one(pid, cls, audit_row):
    """Structural flags first (fixed before QC), then ROI + QC."""
    row = {"patient_id": pid, "class": cls, "rule_31ch": RULE_31CH}
    avail, cube_flag = list_channels(pid)
    mpath, mask_img, mask_flag = get_mask(pid)
    flags = [f for f in (cube_flag, mask_flag) if f]
    n_masks = len(sorted(MASKS.glob(f"{pid}_*.png")))
    row["n_masks"] = n_masks
    row["mask_file"] = mpath.name if mpath else ""
    row["exclude_flag"] = int(bool(flags))
    row["exclude_reason"] = "|".join(flags)     # fixed BEFORE QC quality eval
    row["ncc_aligned"] = (float(audit_row.ncc_aligned)
                          if audit_row is not None
                          and pd.notna(audit_row.ncc_aligned) else np.nan)

    if flags:
        row.update(dict(qc_status="excluded_structural"))
        return row, None

    # resume: the per-patient npz already holds meta + qc (no TIFF re-read)
    npz_p = ROI_DIR / f"{pid}.npz"
    if npz_p.exists():
        meta = load_meta(npz_p)
        row.update({k: meta[k] for k in
                    ("bbox_x", "bbox_y", "bbox_w", "bbox_h", "crop_x",
                     "crop_y", "crop_w", "crop_h", "scale", "new_w", "new_h",
                     "pad_left", "pad_top", "n_channels", "wl_first",
                     "wl_last", "dtype") if k in meta})
        row.update(meta.get("qc", {}))
        row["qc_status"] = "ok_cached"
        return row, meta

    out, err, _ = build_roi(pid, mask_img, avail)
    if err:
        row["exclude_flag"] = 1
        row["exclude_reason"] = err
        row["qc_status"] = "excluded_structural"
        return row, None

    roi, mask64, meta, qc = out
    meta["n_masks"] = n_masks
    meta["ncc_aligned"] = (float(audit_row.ncc_aligned)
                           if audit_row is not None
                           and pd.notna(audit_row.ncc_aligned)
                           else np.nan)
    meta["exclude_flag"] = 0
    meta["exclude_reason"] = ""
    meta["rule_31ch"] = RULE_31CH
    meta["class"] = cls
    ROI_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(ROI_DIR / f"{pid}.npz", roi=roi, mask=mask64,
                        meta=np.array(json.dumps(meta, ensure_ascii=False)))
    row.update(qc)
    row.update({k: meta[k] for k in
                ("bbox_x", "bbox_y", "bbox_w", "bbox_h", "crop_x", "crop_y",
                 "crop_w", "crop_h", "scale", "new_w", "new_h",
                 "pad_left", "pad_top", "n_channels", "wl_first", "wl_last",
                 "dtype")})
    row["qc_status"] = "ok"
    return row, meta


def load_meta(npz_p):
    z = np.load(npz_p)
    m = z["meta"]
    s = m.item() if m.ndim == 0 else str(m)
    return json.loads(s)


# --------------------------------------------------------------------- main
def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    ids, X, y, le = s1.load_all()
    assert list(le.classes_) == CLASSES, list(le.classes_)
    cls_of = dict(zip(ids, le.inverse_transform(y)))
    audit = pd.read_csv(AUDIT)
    audit["patient_id"] = audit["patient_id"].astype(str)
    audit_idx = {r.patient_id: r for r in audit.itertuples()}
    log(f"[start] {len(ids)} patients; margin={MARGIN:.0%}, "
        f"target {SIZE}x{SIZE}, sources read-only")

    rows, metas = [], {}
    for i, pid in enumerate(ids):
        row, meta = process_one(pid, cls_of[pid], audit_idx.get(pid))
        rows.append(row)
        if meta:
            metas[pid] = meta
        if (i + 1) % 25 == 0:
            log(f"[roi] {i+1}/{len(ids)} ({time.time()-t0:.0f}s)")
    manifest = pd.DataFrame(rows)

    # ---- real TIFF range (needed for step 22b: is /255 justified?) ----
    frame_min = int(manifest.frame_min.min()) if "frame_min" in manifest else -1
    frame_max = int(manifest.frame_max.max()) if "frame_max" in manifest else -1
    log(f"[range] real TIFF range across all read channels: "
        f"{frame_min}..{frame_max} (uint8 frame -> /255 justified: "
        f"{frame_min >= 0 and frame_max <= 255})")
    manifest["tiff_range"] = f"{frame_min}..{frame_max}"

    manifest.to_csv(OUT / "step25a_roi_manifest.csv", index=False)
    log(f"[save] step25a_roi_manifest.csv ({len(manifest)} rows)")

    # ------------------------------ QC report ------------------------------
    ok = manifest[manifest.qc_status.isin(["ok", "ok_cached"])]
    exc = manifest[manifest.exclude_flag == 1]
    sat = ok.sat_frac_bbox.astype(float)
    ncc = pd.to_numeric(manifest.ncc_aligned, errors="coerce")
    rep_rows = [
        dict(metric="n_patients_total", value=len(manifest), note=""),
        dict(metric="n_roi_cached", value=len(ok), note="npz written"),
        dict(metric="n_excluded_structural", value=len(exc),
             note="; ".join(f"{k}:{v}" for k, v in
                            exc.exclude_reason.value_counts().items())
             or "none"),
        dict(metric="n_ncc_missing", value=int(ncc.isna().sum()), note=""),
        dict(metric="n_ncc_lt_0.5", value=int((ncc < 0.5).sum()),
             note="low registration quality (patient_audit.csv, read-only)"),
        dict(metric="ncc_min", value=round(float(ncc.min()), 4), note=""),
        dict(metric="ncc_median", value=round(float(ncc.median()), 4),
             note=""),
        dict(metric="ncc_max", value=round(float(ncc.max()), 4), note=""),
        dict(metric="sat_frac_bbox_min", value=round(float(sat.min()), 6),
             note=f"pixels >= {SAT_LEVEL} in the bbox, all 151 channels"),
        dict(metric="sat_frac_bbox_p25",
             value=round(float(sat.quantile(0.25)), 6), note=""),
        dict(metric="sat_frac_bbox_median",
             value=round(float(sat.median()), 6), note=""),
        dict(metric="sat_frac_bbox_p75",
             value=round(float(sat.quantile(0.75)), 6), note=""),
        dict(metric="sat_frac_bbox_max", value=round(float(sat.max()), 6),
             note=""),
        dict(metric="n_sat_frac_gt_0.05",
             value=int((sat > 0.05).sum()), note="patients with >5% saturated"),
        dict(metric="n_nan_total", value=int(ok.nan_frac.fillna(0).sum()),
             note="uint8 sources -> NaN impossible, verified 0"),
        dict(metric="n_wl_order_bad",
             value=int((manifest.n_channels.fillna(0) != N_WL).sum()),
             note=f"expected {N_WL} channels 450..750 step 2"),
        dict(metric="n_mask_channels_shape_mismatch",
             value=int(manifest.exclude_reason.fillna("").str.contains(
                 "shape_mismatch").sum()), note="BEFORE transform"),
        dict(metric="tiff_range", value=f"{frame_min}..{frame_max}",
             note="real uint8 range of the TIFF files"),
        dict(metric="rule_31ch", value=RULE_31CH,
             note="recorded in the manifest, not stored separately"),
        dict(metric="margin_fixed", value=MARGIN,
             note="20% of the lesion size, clipped to the frame"),
        dict(metric="roi_float16_bytes_per_patient",
             value=int(N_WL * SIZE * SIZE * 2 + SIZE * SIZE),
             note="roi 151x64x64 float16 + mask 64x64 uint8"),
    ]
    if len(exc):
        for pid in exc.patient_id:
            rep_rows.append(dict(metric="excluded_patient", value=pid,
                                 note=exc.loc[exc.patient_id == pid,
                                              "exclude_reason"].iloc[0]))
    qc = pd.DataFrame(rep_rows)
    qc.to_csv(OUT / "step25a_qc_report.csv", index=False)
    log("[qc]")
    log(qc.to_string(index=False))

    # --------------------------- visual control ---------------------------
    fig, axes = plt.subplots(len(CLASSES), 2 * N_EXAMPLES,
                             figsize=(2.4 * 2 * N_EXAMPLES, 2.4 * len(CLASSES)))
    i_ex = EXPECTED_WLS.index(round(EXAMPLE_WL, 2))
    for r, c in enumerate(CLASSES):
        cand = ok[ok["class"] == c].head(N_EXAMPLES).patient_id.tolist()
        for j in range(2 * N_EXAMPLES):
            ax = axes[r, j]
            ax.axis("off")
            if j // 2 < len(cand):
                pid = cand[j // 2]
                z = np.load(ROI_DIR / f"{pid}.npz")
                roi = z["roi"].astype(np.float32)
                m = z["mask"]
                if j % 2 == 0:
                    ax.imshow(roi[i_ex], cmap="gray", vmin=0, vmax=255)
                    ax.set_title(f"{pid} ROI {EXAMPLE_WL:.0f}nm", fontsize=7)
                else:
                    ax.imshow(m, cmap="gray", vmin=0, vmax=1)
                    ax.set_title("mask", fontsize=7)
            if j == 0:
                ax.text(-0.4, 0.5, c, transform=ax.transAxes, fontsize=11,
                        rotation=90, va="center", fontweight="bold")
    fig.suptitle("Step 25a ROI cache: 64x64 ROI (20% margin) + mask, "
                 f"{N_EXAMPLES} patients per class", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.985])
    fig.savefig(OUT / "step25a_roi_examples.png", dpi=110)
    plt.close(fig)
    log(f"[save] step25a_roi_examples.png "
        f"({OUT/'step25a_roi_examples.png'})")

    n_files = len(list(ROI_DIR.glob("*.npz")))
    size_b = sum(f.stat().st_size for f in ROI_DIR.glob("*.npz"))
    log(f"[cache] {n_files} npz files, total {size_b/1e9:.3f} GB "
        f"({size_b/max(n_files, 1)/1e6:.2f} MB/patient)")

    # ------------------------ experiments_log.md --------------------------
    lines = [
        "", "---", "",
        "### 2026-12-14 - Шаг 25а: Общий кэш ROI гиперкубов + QC",
        "",
        "| Поле | Значение |",
        "|---|---|",
        "| experiment_id | `step25a` |",
        "| дата | 14.12.2026 |",
        "| цель | Детерминированный общий кэш ROI для 467 пациентов: "
        "bounding box маски с отступом 20% (зафиксировано заранее), "
        "сохранение пропорций, resize + центрированный padding до 64x64, "
        "ОДИНАКОВАЯ трансформация для всех 151 каналов и маски "
        "(маска - nearest). |",
        f"| источники | registered_cubes (оба паттерна имён, включая "
        "724478) + FINAL_MASKS_ALL, только чтение; "
        f"{len(manifest)} пациентов, из них кэшировано {len(ok)}, "
        f"исключено структурно {len(exc)}. |",
        f"| QC | TIFF реальный диапазон {frame_min}..{frame_max}; "
        f"NaN = 0 (uint8); насыщение (>=250) в bbox: медиана "
        f"{float(sat.median()):.4f}, макс {float(sat.max()):.4f}; "
        f"NCC: медиана {float(ncc.median()):.3f}, <0.5 - "
        f"{int((ncc < 0.5).sum())}; флаги исключений зафиксированы ДО "
        "оценки качества. |",
        "| правило 31 канала | wls = 450 + 10*i, i=0..30 (каждый пятый), "
        "отдельно НЕ сохраняется, фиксируется в манифесте (derivable on "
        "the fly). |",
        f"| сохранено | `step25a_roi/<pid>.npz` ({size_b/1e9:.3f} ГБ), "
        "`step25a_roi_manifest.csv`, `step25a_qc_report.csv`, "
        "`step25a_roi_examples.png` |",
        "",
    ]
    with open(Path(s1.RESULTS_DIR).parent.parent / "experiments_log.md",
              "a", encoding="utf-8") as f:
        f.write("\n".join(lines))
    log("[log] appended step25a entry to experiments_log.md")
    log(f"[done] total {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
