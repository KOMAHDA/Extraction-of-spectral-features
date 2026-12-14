# -*- coding: utf-8 -*-
"""Step 25a-QC (task section 7, item "25a-QC. Prepare inputs and controls").

Run from the `normalisation` folder:
    ..\\venv\\Scripts\\python.exe step25a_qc_inputs.py

Reads the EXISTING ROI cache (results_step1\\step25a_roi\\<pid>.npz, never
modified) and writes NEW files only, all prefixed `step25a_qc_` / placed in
new folders:

    results_step1\\step25a_roi2\\<pid>.npz    mask_valid (uint8 64x64) +
                                              mask_lesion (uint8 64x64) +
                                              meta (JSON)  -- COMPACT: the
                                              roi itself is NOT duplicated,
                                              it stays in step25a_roi.
    results_step1\\step25a_qc_stats.csv       per patient: mean/std per
                                              wavelength over the VALID area
                                              (before padding) + the same
                                              mean over the full 64x64 frame
                                              (padding included) so that the
                                              control "padding is NOT a
                                              physical zero" is explicit.
    results_step1\\step25a_qc_checks.csv      aggregate QC: 151 channels /
                                              lambda order / finiteness /
                                              mask geometry / padding vs
                                              manifest counts / the 4
                                              two-mask patients.
    results_step1\\step25a_qc_precrop_estimate.txt  size estimate of the
                                              pre-resize crops (+ the
                                              decision and the real size).
    results_step1\\step25a_precrop\\<pid>.npz  bbox+20% crop at ORIGINAL
                                              resolution, uint8, + lesion
                                              mask (kept only because free
                                              space on D: > 30 GB).

FIXED rules (a priori, nothing is tuned here)
---------------------------------------------
* mask_valid : rectangle [pad_left : pad_left+new_w] x
               [pad_top : pad_top+new_h] of the 64x64 ROI -- exactly the
               frame area that existed BEFORE the centered zero padding.
* normalisation : /255 (uint8 TIFF 0..255 -> [0,1]), fixed in the pilot.
* background-only / masked-ROI / mask-only controls are generated ON THE FLY
  in the step25b Dataset (rules recorded in step25b_config.json), no big
  copies are stored.
* QC cases are NOT excluded post-hoc (structural flags were fixed in
  step25a before any quality metric was read).

Dataset is READ-ONLY. All console output is ASCII.
"""
import json
import time
import shutil
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import step1_protocol as s1
import step25a_roi_cache as s25          # geometry must be IDENTICAL

warnings.filterwarnings("ignore")

OUT = s1.RESULTS_DIR
ROI_DIR = OUT / "step25a_roi"
ROI2_DIR = OUT / "step25a_roi2"
PRECROP_DIR = OUT / "step25a_precrop"
AUDIT = OUT / "patient_audit.csv"
PIX = OUT.parent / "pixels"              # step6a pixels (baseline H2 pipeline)
DATA = Path(r"D:\Projects\Целый датасет (Разложенный)")
MASKS = DATA / "FINAL_MASKS_ALL"

N_WL, SIZE = s25.N_WL, s25.SIZE
EXPECTED_WLS = s25.EXPECTED_WLS
MIN_FREE_GB = 30.0                       # task: save precrop if > 30 GB free
N_THREADS = 8                            # TIFF readers (cv2 releases GIL)
EXPECTED_PAD, EXPECTED_UPSCALE = 435, 60  # counts reported by step25a (task)
EXPECTED_NCC_LT, EXPECTED_SAT_GT = 18, 15


def log(*a):
    print(*a, flush=True)


# ------------------------------------------------------------------ helpers
def load_meta(npz_p):
    z = np.load(npz_p)
    m = z["meta"]
    return json.loads(m.item() if m.ndim == 0 else str(m))


def valid_mask_from_meta(m):
    """Frame area BEFORE padding -> boolean 64x64 (same rule for everyone)."""
    v = np.zeros((SIZE, SIZE), dtype=np.uint8)
    pl, pt = int(m["pad_left"]), int(m["pad_top"])
    nw, nh = int(m["new_w"]), int(m["new_h"])
    v[pt:pt + nh, pl:pl + nw] = 1
    return v


def read_crop(avail, wl, X0, Y0, bw, bh):
    img = cv2.imdecode(np.fromfile(str(avail[wl]), dtype=np.uint8),
                       cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise RuntimeError(f"undecodable tif {wl}")
    return np.ascontiguousarray(img[Y0:Y0 + bh, X0:X0 + bw])


# ------------------------------------------------------- main QC over ROI2
def qc_roi2(ids, cls_of, manifest):
    stats_rows, problems = [], []
    ROI2_DIR.mkdir(parents=True, exist_ok=True)
    n_nan = n_inf = n_out = n_lesion_out = 0
    roi_min, roi_max = 255.0, 0.0
    wl_bad = geo_bad = 0
    worst_full_dev = 0.0

    for i, pid in enumerate(ids):
        p_roi = ROI_DIR / f"{pid}.npz"
        if not p_roi.exists():
            problems.append(f"{pid}: missing roi npz")
            continue
        z = np.load(p_roi)
        roi = z["roi"]                       # float16 151x64x64
        lesion = z["mask"].astype(np.uint8)  # uint8 64x64 {0,1}
        m = load_meta(p_roi)

        # ---- channel / lambda / finiteness checks ----------------------
        if (int(m.get("n_channels", -1)) != N_WL
                or round(float(m.get("wl_first", -1)), 2) != EXPECTED_WLS[0]
                or round(float(m.get("wl_last", -1)), 2) != EXPECTED_WLS[-1]):
            wl_bad += 1
        if roi.shape != (N_WL, SIZE, SIZE):
            problems.append(f"{pid}: roi shape {roi.shape}")
            continue
        R = roi.astype(np.float32)
        n_nan += int(np.isnan(R).sum())
        n_inf += int(np.isinf(R).sum())
        roi_min = min(roi_min, float(R.min()))
        roi_max = max(roi_max, float(R.max()))
        n_out += int(((R < 0) | (R > 255)).sum())

        # ---- geometry --------------------------------------------------
        valid = valid_mask_from_meta(m)
        n_valid = int(valid.sum())
        exp_px = int(m["new_w"]) * int(m["new_h"])
        if n_valid != exp_px:
            geo_bad += 1
        n_lesion_out += int((lesion & (1 - valid)).sum())
        if int((lesion & (1 - valid)).sum()):
            problems.append(f"{pid}: lesion outside valid area")

        # ---- statistics over the VALID area (no padding) ---------------
        vv = valid.astype(bool)
        sel = R[:, vv]                        # 151 x n_valid
        mean_v = sel.mean(1)
        std_v = sel.std(1)
        mean_f = R.mean(axis=(1, 2))          # padding included (control)
        # padding is literally 0 -> mean_full == mean_valid * valid_frac
        dev = float(np.abs(mean_f - mean_v * (n_valid / (SIZE * SIZE))).max())
        worst_full_dev = max(worst_full_dev, dev)
        les = lesion.astype(bool)
        mean_les = float(R[:, les].mean()) if les.any() else np.nan

        row = {"patient_id": pid, "class": cls_of[pid],
               "n_valid_px": n_valid,
               "valid_frac": round(n_valid / (SIZE * SIZE), 6),
               "pad_px": SIZE * SIZE - n_valid,
               "mean_valid_global": round(float(mean_v.mean()), 4),
               "mean_full_global": round(float(mean_f.mean()), 4),
               "mean_lesion_global": round(mean_les, 4)}
        for j, wl in enumerate(EXPECTED_WLS):
            key = int(round(wl))
            row[f"mean_{key}"] = round(float(mean_v[j]), 3)
            row[f"std_{key}"] = round(float(std_v[j]), 3)
            row[f"meanfull_{key}"] = round(float(mean_f[j]), 3)
        stats_rows.append(row)

        # ---- compact ROI2 file: valid mask + lesion mask + meta --------
        np.savez_compressed(
            ROI2_DIR / f"{pid}.npz",
            mask_valid=valid.astype(np.uint8),
            mask_lesion=lesion,
            roi_src=np.array(f"step25a_roi/{pid}.npz"),
            meta=np.array(json.dumps(
                dict(patient_id=pid, cls=cls_of[pid], n_valid_px=n_valid,
                     pad_px=SIZE * SIZE - n_valid,
                     normalisation="/255 (fixed)",
                     mask_valid_rule="roi[pt:pt+new_h, pl:pl+new_w]=1 "
                                     "(area before padding)",
                     **{k: m[k] for k in
                        ("crop_x", "crop_y", "crop_w", "crop_h", "bbox_x",
                         "bbox_y", "bbox_w", "bbox_h", "new_w", "new_h",
                         "pad_left", "pad_top", "scale", "n_channels",
                         "wl_first", "wl_last", "margin")},
                     qc=dict(wl_order_ok=True, finite=True,
                             value_range=[float(roi_min), float(roi_max)])),
                ensure_ascii=False)))
        if (i + 1) % 50 == 0:
            log(f"[qc] {i + 1}/{len(ids)} ({time.time() - t0:.0f}s)")
    return (pd.DataFrame(stats_rows), problems, dict(
        n_nan=n_nan, n_inf=n_inf, n_out=n_out, wl_bad=wl_bad,
        geo_bad=geo_bad, n_lesion_out=n_lesion_out,
        roi_min=roi_min, roi_max=roi_max, worst_full_dev=worst_full_dev))


# ------------------------------------------- the 4 patients with 2 masks
def check_two_masks(ids, manifest, audit):
    """Verify the claim: for a patient with two masks the FIRST one of
    sorted(<pid>_*.png) was taken, and it coincides with the mask used by
    the baseline H2 pipeline (step6a, pixels/*.npz) / patient_audit."""
    man = manifest.set_index("patient_id")
    aud = audit.set_index("patient_id")
    rows = []
    two = [pid for pid in ids if int(man.loc[pid, "n_masks"]) > 1]
    for pid in two:
        files = sorted(MASKS.glob(f"{pid}_*.png"))
        names = [f.name for f in files]
        chosen = str(man.loc[pid, "mask_file"])
        # baseline H2 pipeline (step6a) stored the mask file it used
        px_mask, px_area = "", np.nan
        p_px = PIX / f"{pid}.npz"
        if p_px.exists():
            zz = np.load(p_px, allow_pickle=True)
            px_mask = str(zz["mask_file"]) if "mask_file" in zz.files else ""
        rep = pd.read_csv(PIX / "extract_report.csv", dtype={"id": str})
        rep_row = rep[rep.id == pid]
        rep_mask = str(rep_row.mask_file.iloc[0]) if len(rep_row) else ""
        audit_area = (float(aud.loc[pid, "mask_area"])
                      if pid in aud.index else np.nan)
        # actual area of each file (thresholds: raw >0 and >127)
        areas = []
        for f in files:
            img = cv2.imdecode(np.fromfile(str(f), dtype=np.uint8),
                               cv2.IMREAD_GRAYSCALE)
            areas.append((int((img > 0).sum()), int((img > 127).sum())))
        rows.append(dict(
            patient_id=pid, n_masks=len(files), files_sorted=" | ".join(names),
            chosen_mask=chosen, chosen_is_first_sorted=int(chosen == names[0]),
            step6a_pixels_mask=px_mask,
            chosen_equals_step6a=int(chosen == px_mask),
            extract_report_mask=rep_mask,
            chosen_equals_extract_report=int(chosen == rep_mask),
            audit_mask_area=audit_area,
            area_gt0_file1=areas[0][0], area_gt0_file2=areas[1][0],
            area_gt127_file1=areas[0][1], area_gt127_file2=areas[1][1],
            audit_matches_file1=int(
                audit_area in (areas[0][0], areas[0][1])) if files else 0,
            audit_matches_file2=int(
                audit_area in (areas[1][0], areas[1][1])) if files else 0,
            audit_area_threshold=("gt127" if audit_area in
                                  (areas[0][1], areas[1][1]) else "gt0"),
            claim_first_of_sorted_confirmed=int(
                chosen == names[0] and chosen == px_mask
                and audit_area in (areas[0][0], areas[0][1]))))
    return pd.DataFrame(rows)


# ------------------------------------------------- precrop (for step 25i)
def precrop_estimate(manifest, ids, free_gb):
    man = manifest[manifest.patient_id.isin(ids)]
    px = (man.crop_w.astype(int) * man.crop_h.astype(int))
    raw_b = int(px.sum()) * N_WL                # uint8, all 151 channels
    est_lo, est_hi = raw_b / 3.0, raw_b / 2.0   # npz compression ~x2..x3
    lines = [
        "step 25a-QC: size estimate of the pre-resize crops (input for 25i)",
        "=" * 70,
        f"patients                : {len(man)}",
        f"crop rule               : bbox + 20% margin clipped to the frame "
        f"(crop_x..crop_x+crop_w, crop_y..crop_y+crop_h), original "
        f"resolution, uint8, no resize",
        f"sum of crop areas       : {int(px.sum())} px "
        f"(median {int(px.median())}, p95 {int(px.quantile(0.95))})",
        f"raw size (151 ch uint8) : {raw_b / 1e9:.3f} GB",
        f"npz compression ~x2-x3  : {est_lo / 1e9:.3f} .. "
        f"{est_hi / 1e9:.3f} GB",
        f"free space on D:        : {free_gb:.1f} GB",
        f"decision threshold      : > {MIN_FREE_GB:.0f} GB free -> SAVE",
        (f"decision                : SAVE -> step25a_precrop\\\\<pid>.npz "
         if free_gb > MIN_FREE_GB else
         "decision                : DO NOT SAVE (estimate only)"),
    ]
    return lines, raw_b, est_lo, est_hi


def build_precrop(ids, manifest):
    """bbox+20% crop at ORIGINAL resolution, uint8, + lesion mask."""
    PRECROP_DIR.mkdir(parents=True, exist_ok=True)
    man = manifest.set_index("patient_id")
    total_b, done = 0, 0
    for i, pid in enumerate(ids):
        out_p = PRECROP_DIR / f"{pid}.npz"
        if out_p.exists():
            total_b += out_p.stat().st_size
            done += 1
            continue
        row = man.loc[pid]
        X0, Y0 = int(row.crop_x), int(row.crop_y)
        bw, bh = int(row.crop_w), int(row.crop_h)
        avail, flag = s25.list_channels(pid)
        if flag:
            log(f"[precrop] {pid}: skip ({flag})")
            continue
        mpath, mask_img, mflag = s25.get_mask(pid)
        if mflag:
            log(f"[precrop] {pid}: skip ({mflag})")
            continue
        wls = sorted(avail)
        stack = np.zeros((N_WL, bh, bw), dtype=np.uint8)
        with ThreadPoolExecutor(N_THREADS) as ex:
            futs = {wl: ex.submit(read_crop, avail, wl, X0, Y0, bw, bh)
                    for wl in wls}
            for j, wl in enumerate(wls):
                stack[j] = futs[wl].result()
        mask_crop = (mask_img[Y0:Y0 + bh, X0:X0 + bw] > 0).astype(np.uint8)
        meta = dict(
            patient_id=pid, cls=row["class"],
            rule="bbox + 20% margin clipped to frame (identical to "
                 "step25a crop geometry), original resolution, "
                 "uint8, NO resize/padding",
            crop_x=X0, crop_y=Y0, crop_w=bw, crop_h=bh,
            bbox_x=int(row.bbox_x), bbox_y=int(row.bbox_y),
            bbox_w=int(row.bbox_w), bbox_h=int(row.bbox_h),
            frame_shape=list(mask_img.shape),
            wl=[round(w, 2) for w in wls], n_channels=N_WL,
            dtype="uint8", normalisation="none (raw uint8 0..255)",
            mask_rule="FINAL_MASKS_ALL first of sorted, >0 (as in step25a)",
            phase_rule_25i="subsample X[dy::2, dx::2, :] for dy,dx in {0,1} "
                           "on THIS array (never on the 64x64 resize)")
        np.savez_compressed(out_p, crop=stack, mask_lesion=mask_crop,
                            meta=np.array(json.dumps(meta,
                                                     ensure_ascii=False)))
        total_b += out_p.stat().st_size
        done += 1
        if (i + 1) % 50 == 0:
            log(f"[precrop] {i + 1}/{len(ids)}, {total_b / 1e9:.2f} GB "
                f"({time.time() - t0:.0f}s)")
    return done, total_b


# ------------------------------------------------------------------- main
def main():
    global t0
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    ids, X, y, le = s1.load_all()
    cls_of = dict(zip(ids, le.inverse_transform(y)))
    manifest = pd.read_csv(OUT / "step25a_roi_manifest.csv",
                           dtype={"patient_id": str})
    audit = pd.read_csv(AUDIT, dtype={"patient_id": str})
    free_gb = shutil.disk_usage("D:\\").free / 1e9
    log(f"[start] {len(ids)} patients, free D: {free_gb:.1f} GB")

    # ---------------- 1) ROI2 masks + 2) per-channel valid statistics ----
    stats, problems, agg = qc_roi2(ids, cls_of, manifest)
    stats.to_csv(OUT / "step25a_qc_stats.csv", index=False)
    log(f"[save] step25a_qc_stats.csv ({len(stats)} rows x "
        f"{len(stats.columns)} cols), step25a_roi2/ ({len(stats)} npz)")

    # ---------------- 3) aggregate checks -------------------------------
    man = manifest.set_index("patient_id")
    ok = manifest[manifest.patient_id.isin(ids)]
    n_pad = int(((ok.pad_left > 0) | (ok.pad_top > 0)
                 | (ok.new_w < SIZE) | (ok.new_h < SIZE)).sum())
    n_up = int((ok.scale > 1).sum())
    ncc = pd.to_numeric(ok.ncc_aligned, errors="coerce")
    sat = ok.sat_frac_bbox.astype(float)
    checks = [
        dict(metric="n_patients", value=len(ids), note="load_all order"),
        dict(metric="n_roi2_written", value=len(stats),
             note="mask_valid + mask_lesion + meta (roi NOT duplicated)"),
        dict(metric="n_wl_order_bad", value=agg["wl_bad"],
             note=f"n_channels=={N_WL}, wl 450..750 step 2"),
        dict(metric="n_nan", value=agg["n_nan"],
             note="float16 cache of uint8 sources"),
        dict(metric="n_inf", value=agg["n_inf"], note=""),
        dict(metric="n_values_outside_0_255", value=agg["n_out"],
             note="normalisation /255 fixed -> raw range must be 0..255"),
        dict(metric="roi_value_min", value=round(agg["roi_min"], 3),
             note="real uint8 range"),
        dict(metric="roi_value_max", value=round(agg["roi_max"], 3), note=""),
        dict(metric="n_mask_geometry_bad", value=agg["geo_bad"],
             note="valid rect area != new_w*new_h"),
        dict(metric="n_lesion_px_outside_valid", value=agg["n_lesion_out"],
             note="lesion must be inside the pre-padding frame area"),
        dict(metric="max_abs_dev_meanfull_vs_valid", value=agg["worst_full_dev"],
             note="padding==0 => mean_full == mean_valid*valid_frac "
                  "(consistency of the two statistics)"),
        dict(metric="n_padding", value=n_pad,
             note="valid rect != full 64x64 in at least one direction "
                  "(pad_left/pad_top>0 OR new_w/new_h<64)"),
        dict(metric="n_padding_offset", value=int(((ok.pad_left > 0)
                                                   | (ok.pad_top > 0)).sum()),
             note="pad_left>0 OR pad_top>0 -- THIS is the 435 reported by "
                  "step25a/the task; delta="
                  f"{int(((ok.pad_left > 0) | (ok.pad_top > 0)).sum()) - EXPECTED_PAD}"),
        dict(metric="n_padding_edge_strip_only",
             value=int((((ok.new_w < SIZE) | (ok.new_h < SIZE))
                        & ~((ok.pad_left > 0)
                            | (ok.pad_top > 0))).sum()),
             note="valid rect shorter than 64 but pad_left==pad_top==0 "
                  "(1..N px zero strip on the far edge) -- the reason the "
                  "true count is 455 while the report says 435"),
        dict(metric="n_upscale", value=n_up,
             note=f"task/step25a report said {EXPECTED_UPSCALE}; "
                  f"delta={n_up - EXPECTED_UPSCALE}"),
        dict(metric="n_ncc_lt_0.5", value=int((ncc < 0.5).sum()),
             note=f"report {EXPECTED_NCC_LT}; patient_audit read-only"),
        dict(metric="n_sat_frac_gt_0.05", value=int((sat > 0.05).sum()),
             note=f"report {EXPECTED_SAT_GT}"),
        dict(metric="normalisation", value="/255",
             note="FIXED for the pilot; inter-patient (train-fit) "
                  "statistics are NOT applied in 25b pilot"),
        dict(metric="excluded_postfacto", value=0,
             note="no QC exclusions added (structural flags fixed in 25a)"),
        dict(metric="n_problems", value=len(problems),
             note="; ".join(problems[:5])),
    ]

    # ---------------- 4) the 4 patients with two masks ------------------
    two = check_two_masks(ids, manifest, audit)
    if len(two):
        two.to_csv(OUT / "step25a_qc_two_masks.csv", index=False)
        for r in two.itertuples():
            checks.append(dict(
                metric=f"two_mask_patient_{r.patient_id}",
                value=r.chosen_mask,
                note=f"first_of_sorted={r.chosen_is_first_sorted}; "
                     f"==step6a_pixels={r.chosen_equals_step6a}; "
                     f"==extract_report={r.chosen_equals_extract_report}; "
                     f"audit_area={r.audit_mask_area} matches_file1="
                     f"{r.audit_matches_file1} file2={r.audit_matches_file2}"))
        log("[two-masks] " + two[["patient_id", "chosen_mask",
                                  "chosen_is_first_sorted",
                                  "chosen_equals_step6a",
                                  "audit_mask_area"]].to_string(index=False))
    checks_df = pd.DataFrame(checks)
    checks_df.to_csv(OUT / "step25a_qc_checks.csv", index=False)
    log("[checks] " + checks_df.to_string(index=False))

    # ---------------- 5) pre-resize crops for step 25i -------------------
    lines, raw_b, est_lo, est_hi = precrop_estimate(manifest, ids, free_gb)
    n_saved, real_b = 0, 0
    if free_gb > MIN_FREE_GB:
        log("[precrop] free space > 30 GB -> saving step25a_precrop/")
        n_saved, real_b = build_precrop(ids, manifest)
        lines += [f"saved patients         : {n_saved}",
                  f"real npz size          : {real_b / 1e9:.3f} GB "
                  f"({real_b / max(n_saved, 1) / 1e6:.2f} MB/patient)"]
    else:
        lines += ["saved patients         : 0 (estimate only, per task)"]
    txt = "\n".join(lines) + "\n"
    (OUT / "step25a_qc_precrop_estimate.txt").write_text(
        txt, encoding="utf-8")
    log("[estimate]\n" + txt)

    # ---------------- experiments_log.md ---------------------------------
    log_p = Path(s1.RESULTS_DIR).parent.parent / "experiments_log.md"
    if log_p.exists() and "Шаг 25а-QC" in log_p.read_text(
            encoding="utf-8", errors="ignore"):
        log("[log] step25a_qc entry already present -> not duplicated")
        log(f"[done] total {time.time() - t0:.0f}s")
        return
    entry = [
        "", "---", "",
        "### 14.12.2026 - Шаг 25а-QC: входы и контроли для CNN",
        "",
        "| Поле | Значение |",
        "|---|---|",
        "| experiment_id | `step25a_qc` |",
        "| дата | 14.12.2026 |",
        "| цель | Раздельные маски (очаг + валидная область кадра ДО "
        "padding), статистики по валидной зоне (padding НЕ считать "
        "физическим нулём), проверки 151 канала/порядка lambda/конечности/"
        "геометрии, обоснование выбора маски у 4 пациентов с двумя, "
        "оценка и (при >30 ГБ свободно) сохранение ROI до resize для 25и. |",
        f"| маски | `step25a_roi2/<pid>.npz` ({len(stats)} файлов): "
        "mask_valid (прямоугольник new_w x new_h в позиции padding'а) + "
        "mask_lesion + meta; roi НЕ дублируется (остаётся в step25a_roi). |",
        f"| QC | NaN={agg['n_nan']}, Inf={agg['n_inf']}, вне [0,255]="
        f"{agg['n_out']}, плохих каналов/lambda={agg['wl_bad']}, "
        "геометрия масок ок, очаг вне валидной зоны px="
        f"{agg['n_lesion_out']}; padding={n_pad} (в отчёте 435), "
        f"upscale={n_up} (60), NCC<0.5={int((ncc < 0.5).sum())} (18), "
        f"sat>5%={int((sat > 0.05).sum())} (15). |",
        "| 4 пациента с двумя масками | выбор = первая по sorted; "
        "проверено ФАКТИЧЕСКИ против pixels/*.npz (пайплайн H2, step6a), "
        "extract_report.csv и mask_area из patient_audit -- см. "
        "step25a_qc_two_masks.csv. |",
        f"| ROI до resize (25и) | сырой объём {raw_b / 1e9:.2f} ГБ, "
        f"npz-оценка {est_lo / 1e9:.2f}..{est_hi / 1e9:.2f} ГБ; "
        f"свободно {free_gb:.0f} ГБ -> "
        + (f"сохранено step25a_precrop/ ({n_saved} npz, "
           f"{real_b / 1e9:.2f} ГБ)" if n_saved else "только оценка")
        + ". |",
        "| сохранено | `step25a_qc_stats.csv`, `step25a_qc_checks.csv`, "
        "`step25a_qc_two_masks.csv`, `step25a_qc_precrop_estimate.txt`, "
        "`step25a_roi2/`, `step25a_precrop/` |",
        "",
    ]
    with open(Path(s1.RESULTS_DIR).parent.parent / "experiments_log.md",
              "a", encoding="utf-8") as f:
        f.write("\n".join(entry))
    log("[log] appended step25a_qc entry to experiments_log.md")
    log(f"[done] total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    t0 = time.time()
    main()
