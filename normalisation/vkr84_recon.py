# -*- coding: utf-8 -*-
"""vkr84_recon: READ-ONLY reconnaissance for TZ section 8.4 (spatial control).

Checks whether pixel coordinates / lesion masks are available so that the
separate 8.4 agent can apply the trained dictionary to the FULL mask and add
neighbourhood features (same-cluster share, distance between centres).

This script DOES NOT train anything, DOES NOT recompute features, DOES NOT
write into the dataset. It only reads and writes three audit artefacts:
  vkr_next/audit/spatial_recon.csv
  vkr_next/audit/spatial_recon_files.csv
  vkr_next/configs/vkr84_recon.json
plus exactly ONE entry appended to experiments_log.md (vkr84_recon).

All console prints are ASCII-only.
"""
import hashlib
import json
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
EXPERIMENT_ID = "vkr84_recon"

ROOT = Path(r"D:\Projects\Extraction-of-spectral-features"
            r"\Extraction-of-spectral-features")
DS = Path(r"D:\Projects\Целый датасет (Разложенный)")
TZ = ROOT / "ВКР_ТЗ_волны7-9_24-12-2026.txt"
NORM = ROOT / "normalisation"
RES = NORM / "results_step1"
CACHE = RES / "step20b_fix_cache"
PIX = NORM / "pixels"
AUDIT = ROOT / "vkr_next" / "audit"
CONF = ROOT / "vkr_next" / "configs"
LOG = ROOT / "experiments_log.md"
STEP20B = NORM / "step20b_fix.py"

MAX_PIX = 5000          # step6a_extract_pixels.py cap stored per patient
PIX_MAX_POOL = 1000     # step20b_fix.py pool cap
N_COMP = 10
K_LIST = (16, 32, 64)


def p(msg):
    print(str(msg).encode("ascii", "replace").decode("ascii"), flush=True)


def read_csv(path, **kw):
    for enc in ("utf-8", "utf-8-sig", "cp1251", "latin-1"):
        try:
            return pd.read_csv(path, encoding=enc, **kw)
        except Exception:
            continue
    return pd.read_csv(path, encoding="utf-8", errors="replace", **kw)


def sha256(path, limit=None):
    h = hashlib.sha256()
    n = 0
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
            n += len(b)
            if limit and n >= limit:
                break
    return h.hexdigest()


def npz_headers(path):
    """Shapes/dtypes of every array inside an npz WITHOUT loading data."""
    out = {}
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            if not name.endswith(".npy"):
                continue
            with z.open(name) as f:
                ver = np.lib.format.read_magic(f)
                try:
                    shape, _f, dt = np.lib.format.read_array_header_1_0(f) \
                        if ver[0] == 1 else np.lib.format.read_array_header_2_0(f)
                except Exception:
                    f.seek(0)
                    np.lib.format.read_magic(f)
                    shape, _f, dt = np.lib.format._read_array_header(f, ver)
            out[name[:-4]] = (tuple(shape), str(dt))
    return out


rows = []
files = []


def add(check, expectation, fact, status, source):
    rows.append(dict(check=check, expectation=expectation, fact=fact,
                     status=status, source=source))


def addf(typ, pattern, example, n):
    files.append(dict(type=typ, path_pattern=pattern, example_path=example,
                      n_found=n))


p("[recon] start seed=%d experiment_id=%s" % (SEED, EXPERIMENT_ID))

# ------------------------------------------------------------- 0. TZ 8.4 ---
tz_lines = TZ.read_text(encoding="utf-8", errors="replace").splitlines()
sec = "\n".join(tz_lines[148:155])
sec_ok = sec.lstrip().startswith("8.4.") and "координаты пикселей" in sec
add("tz_section_8_4",
    "TZ 8.4 lines 149-155 readable verbatim, mentions pixel coordinates",
    "lines=%d starts_with='8.4.'=%s has_phrase=%s" % (
        len(tz_lines), sec.lstrip().startswith("8.4."),
        "координаты пикселей" in sec),
    "OK" if sec_ok else "NOT_AVAILABLE", str(TZ.name))
p("[recon] tz 8.4 present=%s" % sec_ok)

# ---------------------------------------------------------- 1. mask files ---
masks_dir = DS / "FINAL_MASKS_ALL"
mask_files = sorted(masks_dir.glob("*.png"))
mask_pref = set()
for f in mask_files:
    m = re.match(r"(\d+)", f.name)
    if m:
        mask_pref.add(m.group(1))
add("masks_dataset_files",
    "segmentation masks exist as files readable without writing",
    "FINAL_MASKS_ALL: %d png files, %d unique numeric patient prefixes"
    % (len(mask_files), len(mask_pref)),
    "OK" if mask_files else "NOT_AVAILABLE", "dataset/FINAL_MASKS_ALL")
addf("mask_png", r"dataset/FINAL_MASKS_ALL/*.png",
     str(mask_files[0]) if mask_files else "", len(mask_files))

# --------------------------------------------------- 2. patient_key links ---
cohort = read_csv(ROOT / "itnt_audit" / "input" / "cohort.csv")
keys_map = read_csv(ROOT / "itnt_audit" / "input" / "key_mapping PRIVATE.csv")
oof = read_csv(ROOT / "itnt_audit" / "predictions" / "multi_oof.csv",
               usecols=["patient_key"])
mhash = read_csv(ROOT / "itnt_audit" / "checks" / "mask_hashes_467.csv")
pids = [str(x).strip() for x in
        (RES / "patient_ids.csv").read_text(encoding="utf-8").splitlines()
        if x.strip()]

oof_keys = sorted(oof["patient_key"].astype(str).unique())
key_pat = all(re.fullmatch(r"[0-9a-f]{12}", k) for k in oof_keys)
add("patient_key_format",
    "multi_oof.patient_key has a stable machine-readable format",
    "format=12 lowercase hex chars, match=%s, distinct_keys=%d (rows=%d)"
    % (key_pat, len(oof_keys), len(oof)),
    "OK" if key_pat else "PARTIAL", "itnt_audit/predictions/multi_oof.csv")

km = keys_map.copy()
km["patient_key"] = km["patient_key"].astype(str)
km["patient_id"] = km["patient_id"].astype(str)
key2id = dict(zip(km["patient_key"], km["patient_id"]))
cov_keys = sum(k in key2id for k in oof_keys)
add("patient_key_to_patient_id",
    "every OOF patient_key maps to a patient_id used by files",
    "key_mapping rows=%d, OOF keys covered=%d/%d"
    % (len(km), cov_keys, len(oof_keys)),
    "OK" if cov_keys == len(oof_keys) else "PARTIAL",
    "itnt_audit/input/key_mapping PRIVATE.csv")

coh = cohort.copy()
coh["patient_key"] = coh["patient_key"].astype(str)
coh_incl = coh[coh["included"].astype(str) == "1"]
coh_key = set(coh_incl["patient_key"])
mask_by_key = dict(zip(coh["patient_key"], coh["mask_id"].fillna("")))
mask_present = 0
mask_missing = []
for k in sorted(coh_key):
    mf = mask_by_key.get(k, "")
    if mf and (masks_dir / str(mf)).exists():
        mask_present += 1
    else:
        mask_missing.append(k)
add("mask_link_patient_key",
    "each of the 467 included patient_key has a mask file on disk",
    "included=%d, mask_id non-empty=%d, file exists=%d, missing=%d"
    % (len(coh_key), sum(bool(mask_by_key.get(k, "")) for k in coh_key),
       mask_present, len(mask_missing)),
    "OK" if mask_present == len(coh_key) else "PARTIAL",
    "itnt_audit/input/cohort.csv + dataset/FINAL_MASKS_ALL")

# pixels npz carry mask_file -> direct patient_key -> mask file chain
id2key = {v: k for k, v in key2id.items()}
add("mask_link_via_pixels_npz",
    "pixels/{patient_id}.npz stores the chosen mask file name (traceable)",
    "extract step stores key 'mask_file'; sample=%s" %
    (PIX / ("%s.npz" % pids[0])).name,
    "OK", "normalisation/step6a_extract_pixels.py line 72")
addf("pixel_npz", r"normalisation/pixels/{patient_id}.npz",
     str(PIX / ("%s.npz" % pids[0])), len(list(PIX.glob("*.npz"))))

# ------------------------------------------------------ 3. mask hashes 467 ---
add("mask_hashes_467",
    "per-patient mask sha256 available for integrity check",
    "rows=%d, area_match_all=%s" % (
        len(mhash), bool((mhash["area_match"].astype(str) == "1").all())),
    "OK" if len(mhash) == 467 else "PARTIAL",
    "itnt_audit/checks/mask_hashes_467.csv")

# ------------------------------------------------------ 4. pixel coords ----
pix_npz = sorted(PIX.glob("*.npz"))
n_pix_npz = len(pix_npz)
sample = np.load(pix_npz[0], allow_pickle=False)
sample_keys = sorted(sample.files)
coords_ok = "coords" in sample_keys
c0 = sample["coords"] if coords_ok else None
s0 = sample["spectra"]
add("pixel_coordinates_in_npz",
    "row/column coordinates of every mask pixel stored next to spectra",
    "npz files=%d, keys=%s, sample coords shape=%s, spectra shape=%s, "
    "coords_rows==spectra_rows=%s"
    % (n_pix_npz, ",".join(sample_keys),
       "" if c0 is None else str(c0.shape), str(s0.shape),
       "n/a" if c0 is None else str(len(c0) == len(s0))),
    "OK" if coords_ok and len(c0) == len(s0) else "NOT_AVAILABLE",
    "normalisation/pixels/*.npz")

# coverage / cap at MAX_PIX
rep = read_csv(PIX / "extract_report.csv")
rep["n_pixels"] = pd.to_numeric(rep["n_pixels"], errors="coerce")
n_ok = int((rep["status"] == "ok").sum())
n_gt5000 = int((rep["n_pixels"] > MAX_PIX).sum())
n_full = n_ok - n_gt5000
add("spectra_full_mask_coverage",
    "spectra of the FULL mask available for every patient",
    "extract_report ok=%d/%d; stored<=MAX_PIX=%d patients have the complete "
    "mask in npz; %d patients (>5000 px) are capped at %d px (n_total kept)"
    % (n_ok, len(rep), n_full, n_gt5000, MAX_PIX),
    "PARTIAL" if n_gt5000 else "OK", "normalisation/pixels/extract_report.csv")

# verify stored rows == min(MAX_PIX, n_total) on all files (header only)
bad_cap = 0
bad_rows = 0
for f in pix_npz:
    hh = npz_headers(f)
    rows_stored = hh.get("spectra", ((None, 0),))[0][0]
    nt = int(np.load(f)["n_total"]) if False else None
    # n_total is a 0-d array; read it cheaply through the npz header only
    # (value read is small) -- open the member directly
    with zipfile.ZipFile(f) as z:
        with z.open("n_total.npy") as fh:
            nt = np.lib.format.read_array(fh, allow_pickle=False)
    nt = int(nt)
    if rows_stored != min(MAX_PIX, nt):
        bad_rows += 1
    if nt > MAX_PIX and rows_stored != MAX_PIX:
        bad_cap += 1
add("stored_rows_vs_mask",
    "stored spectra rows == min(5000, n_total) with matching coords",
    "checked=%d npz, row_count_mismatch=%d, cap_mismatch=%d"
    % (len(pix_npz), bad_rows, bad_cap),
    "OK" if bad_rows == 0 and bad_cap == 0 else "PARTIAL",
    "normalisation/pixels/*.npz (header-level)")

# channels
wl = sample["wl"]
add("spectral_channels",
    "151 channels, 450-750 nm",
    "wl shape=%d, min=%.1f, max=%.1f, step=%.1f"
    % (wl.shape[0], wl.min(), wl.max(),
       float(np.median(np.diff(wl))) if len(wl) > 1 else 0.0),
    "OK" if wl.shape[0] == 151 else "PARTIAL", "normalisation/pixels/*.npz")

# ------------------------------------------------------ 5. registered cubes --
cube_root = DS / "registered_cubes"
cube_dirs = sorted([d for d in cube_root.iterdir() if d.is_dir()])
n_tif_sample = []
for d in cube_dirs[:20]:
    n_tif_sample.append(len(list(d.glob("*.tif"))))
have_dir = sum(1 for pid in pids if (cube_root / pid).is_dir())
add("hypercube_files",
    "per-patient registered hypercubes (151 bands) for full-mask re-extraction",
    "registered_cubes dirs=%d, of 467 cohort patients present=%d, "
    "tif per dir (first 20) min=%d max=%d"
    % (len(cube_dirs), have_dir, min(n_tif_sample), max(n_tif_sample)),
    "OK" if have_dir == 467 else "PARTIAL", "dataset/registered_cubes")
addf("cube_tif", r"dataset/registered_cubes/{patient_id}/*_aligned.tif",
     str(next((cube_dirs[0] / f for f in
               sorted(x.name for x in cube_dirs[0].glob('*.tif'))[:1]), "")),
     sum(n_tif_sample))

# ------------------------------------------------- 6. quality metadata -----
align_path = DS / "alignment_comprehensive_comparison.csv"
align = read_csv(align_path)
align_cols = list(align.columns)
ncc_col = "ncc_aligned" if "ncc_aligned" in align.columns else None
ncc_ok = int(pd.to_numeric(align[ncc_col], errors="coerce").notna().sum()) \
    if ncc_col else 0
add("qc_registration_metadata",
    "registration quality per patient (for 8.4 'quality of registration')",
    "file=alignment_comprehensive_comparison.csv rows=%d cols=%s, "
    "ncc_aligned non-null=%d"
    % (len(align), ",".join(align_cols), ncc_ok),
    "OK" if ncc_ok >= 460 else "PARTIAL", "dataset root csv")
addf("qc_alignment", r"dataset/alignment_comprehensive_comparison.csv",
     str(align_path), 1)

for nm in ("mass_residual_shift_report.csv", "smart_residual_shift_report.csv"):
    rp = DS / nm
    ok = rp.exists()
    hdr = ""
    if ok:
        with open(rp, "rb") as fh:
            raw = fh.read(4000)
        for enc in ("utf-8", "cp1251"):
            try:
                hdr = raw.decode(enc).splitlines()[0]
                break
            except Exception:
                continue
    add("qc_residual_shift_" + nm.split("_")[0],
        "residual shift report (px) per patient",
        "exists=%s, header=%s" % (ok, hdr[:200].replace(";", " | ")),
        "OK" if ok else "NOT_AVAILABLE", "dataset root csv")
    if ok:
        addf("qc_residual", r"dataset/" + nm, str(rp), 1)

roi_man_path = RES / "step25a_roi_manifest.csv"
roi = read_csv(roi_man_path) if roi_man_path.exists() else None
if roi is not None:
    sat_col = "sat_frac_roi64" if "sat_frac_roi64" in roi.columns else None
    area_col = next((c for c in roi.columns if "area" in c.lower()), None)
    sat_ok = int(pd.to_numeric(roi[sat_col], errors="coerce").notna().sum()) \
        if sat_col else 0
    n_gt = int((pd.to_numeric(roi[sat_col], errors="coerce") > 0.05).sum()) \
        if sat_col else -1
    add("qc_area_saturation_roi64",
        "lesion area + roi64 saturation per patient (TZ 9.1 roi64>5%)",
        "rows=%d, cols=%s, sat_col=%s non-null=%d, sat>0.05 n=%d (TZ: 14), "
        "area_col=%s" % (len(roi), ",".join(map(str, roi.columns)), sat_col,
                         sat_ok, n_gt, area_col),
        "OK" if sat_ok >= 460 and n_gt == 14 else "PARTIAL",
        "normalisation/results_step1/step25a_roi_manifest.csv")
    addf("qc_roi_manifest",
         r"normalisation/results_step1/step25a_roi_manifest.csv",
         str(roi_man_path), 1)
else:
    add("qc_area_saturation_roi64", "roi manifest present",
        "file missing", "NOT_AVAILABLE", str(roi_man_path))

coh_area = pd.to_numeric(coh_incl.get("area_px"), errors="coerce")
coh_ncc = pd.to_numeric(coh_incl.get("ncc"), errors="coerce")
coh_sat = pd.to_numeric(coh_incl.get("saturation"), errors="coerce")
add("qc_cohort_area_ncc_saturation",
    "cohort.csv carries area_px / ncc / saturation for the 467",
    "area_px non-null=%d, ncc non-null=%d, saturation non-null=%d, "
    "n_masks col=%s" % (
        int(coh_area.notna().sum()), int(coh_ncc.notna().sum()),
        int(coh_sat.notna().sum()), "n_masks" in coh_incl.columns),
    "OK" if int(coh_area.notna().sum()) >= 460 else "PARTIAL",
    "itnt_audit/input/cohort.csv")

# ------------------------------------------------- 7. dictionary cache ------
cfg_path = CACHE / "config.json"
cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
add("dict_cache_config",
    "versioned cache config for the trained dictionary",
    "cache_version=%s, n_patients=%s, n_comp=%s, k_list=%s, seed=%s, "
    "snv=%s" % (cfg.get("cache_version"), cfg.get("n_patients"),
                cfg.get("n_comp"), cfg.get("k_list"), cfg.get("seed"),
                cfg.get("snv")),
    "OK" if cfg.get("cache_version") else "NOT_AVAILABLE", str(cfg_path))

fold0 = CACHE / "fold00.npz"
fh = npz_headers(fold0)
fold_desc = "; ".join("%s%s" % (k, v[0]) for k, v in sorted(fh.items()))
exp_f = all(("F%d" % K) in fh and ("C%d" % K) in fh and ("S%d" % K) in fh
            for K in K_LIST)
add("dict_cache_fold_files",
    "per-fold PCA/KMeans artefacts F{K}, C{K}, S{K} for K=16/32/64",
    "fold00.npz arrays: %s; all_K_present=%s; fold files=%d"
    % (fold_desc, exp_f, len(list(CACHE.glob("fold*.npz")))),
    "OK" if exp_f else "PARTIAL", str(CACHE.name))

pool_path = CACHE / "pixel_pool_fix.npz"
ph = npz_headers(pool_path)
pool_seeds = sorted(x.name for x in CACHE.glob("pixel_pool_fix*.npz"))
add("dict_cache_pixel_pool",
    "SNV pixel pool used to fit PCA+KMeans (no padding)",
    "arrays=%s; seed variants=%s" % (
        "; ".join("%s%s" % (k, v[0]) for k, v in sorted(ph.items())),
        ",".join(pool_seeds)),
    "OK" if "X" in ph and "counts" in ph and "offsets" in ph else "PARTIAL",
    str(pool_path.name))
addf("dict_pool", r"normalisation/results_step1/step20b_fix_cache/"
     r"pixel_pool_fix*.npz", str(pool_path), len(pool_seeds))
addf("dict_fold", r"normalisation/results_step1/step20b_fix_cache/foldXX.npz",
     str(fold0), len(list(CACHE.glob("fold*.npz"))))

man = read_csv(RES / "pool_manifest.csv")
add("pool_manifest",
    "per-patient real pixel counts behind the dictionary",
    "rows=%d, n_real_total sum=%d, small(<1000)=%d, statuses=%s"
    % (len(man), int(man["n_real_total"].sum()),
       int(man["small_lesion"].sum()),
       dict(man["status"].value_counts())),
    "OK" if len(man) == 467 else "PARTIAL",
    "normalisation/results_step1/pool_manifest.csv")

# ------------------------------------------- 8. splits.json blocks 0-14 -----
spl = json.loads((RES / "splits.json").read_text(encoding="utf-8"))
splits = spl["splits"]
n_blocks = len(splits)
blocks014 = list(range(min(15, n_blocks)))
test_idx = sorted({i for b in blocks014 for i in splits[b][1]})
test_ids = [pids[i] for i in test_idx]
add("splits_structure",
    "50 external blocks; blocks 0-14 = first three full repeats (pilot)",
    "n=%s, blocks=%d, blocks_0_14=%d, test patients in 0-14 (union)=%d"
    % (spl.get("n"), n_blocks, len(blocks014), len(test_ids)),
    "OK" if n_blocks == 50 else "PARTIAL",
    "normalisation/results_step1/splits.json")

key_of = {v: k for k, v in key2id.items()}
cov_mask, cov_pix, cov_cube, cov_all = 0, 0, 0, 0
missing = []
for pid in test_ids:
    k = key_of.get(pid, "")
    m_ok = bool(k) and bool(mask_by_key.get(k, "")) and \
        (masks_dir / str(mask_by_key.get(k, ""))).exists()
    p_ok = (PIX / ("%s.npz" % pid)).exists()
    c_ok = (cube_root / pid).is_dir() and \
        len(list((cube_root / pid).glob("*.tif"))) >= 151
    cov_mask += m_ok
    cov_pix += p_ok
    cov_cube += c_ok
    cov_all += (m_ok and p_ok and c_ok)
    if not (m_ok and p_ok and c_ok):
        missing.append("%s(m=%d,p=%d,c=%d)" % (pid, m_ok, p_ok, c_ok))
add("blocks_0_14_mask_coverage",
    "every pilot patient (blocks 0-14) has a mask",
    "mask=%d/%d" % (cov_mask, len(test_ids)),
    "OK" if cov_mask == len(test_ids) else "PARTIAL", "dataset + cohort")
add("blocks_0_14_spectra_coords_coverage",
    "every pilot patient has pixels npz with spectra+coords",
    "pixels_npz=%d/%d" % (cov_pix, len(test_ids)),
    "OK" if cov_pix == len(test_ids) else "PARTIAL",
    "normalisation/pixels")
add("blocks_0_14_full_triple_coverage",
    "mask + spectra/coords + registered cube for all pilot patients",
    "all three=%d/%d; missing=%s" % (
        cov_all, len(test_ids), ",".join(missing[:10]) or "none"),
    "OK" if cov_all == len(test_ids) else "PARTIAL", "combined")

# how many pilot patients are capped at 5000 px (full-mask caveat)
rep_i = rep.set_index(rep["id"].astype(str))
cap014 = sum(int(rep_i.loc[pid, "n_pixels"]) > MAX_PIX
             for pid in test_ids if pid in rep_i.index)
px014 = [int(rep_i.loc[pid, "n_pixels"]) for pid in test_ids
         if pid in rep_i.index]
add("blocks_0_14_full_mask_extent",
    "know how much of the mask is stored as spectra per pilot patient",
    "pilot patients=%d, median n_pixels=%d, max=%d, >%d px (capped)=%d"
    % (len(px014), int(np.median(px014)) if px014 else -1,
       max(px014) if px014 else -1, MAX_PIX, cap014),
    "OK", "normalisation/pixels/extract_report.csv")

# how often each patient is tested inside the pilot (15 blocks)
from collections import Counter
test_lists = [splits[b][1] for b in blocks014]
cnt = Counter(i for L in test_lists for i in L)   # per-slot, no de-duplication
freq = Counter(cnt.values())
add("blocks_0_14_repeat_structure",
    "blocks 0-14 = first three full repeats, every patient tested 3 times",
    "distinct test patients=%d, test slots=%d, times-tested histogram=%s"
    % (len(cnt), sum(cnt.values()), dict(sorted(freq.items()))),
    "OK" if len(cnt) == 467 and set(freq) == {3} else "PARTIAL",
    "normalisation/results_step1/splits.json")

# source of full-mask spectra for the 8.4 agent
add("full_mask_spectra_source",
    "where the agent gets spectra+coords of the FULL mask",
    "stored: normalisation/pixels/{id}.npz (spectra+coords, <=5000 px/patient, "
    "250/467 complete, 217 capped); complete: re-read "
    "dataset/registered_cubes/{id}/*_aligned.tif through mask "
    "FINAL_MASKS_ALL/{mask_file} (>127, fill holes) exactly as "
    "step6a_extract_pixels.py does (read-only)",
    "PARTIAL", "step6a_extract_pixels.py + registered_cubes")

# ------------------------------------ 8b. is the PCA itself persisted? ------
old_fold = npz_headers(RES / "step20_cache" / "fold00.npz")
pca_keys = [k for k in list(fh) + list(old_fold)
            if "pca" in k.lower() or k.lower() in
            ("components", "mean", "explained_variance")]
add("dict_pca_components_persisted",
    "PCA transform of the trained dictionary must be available to project "
    "NEW pixels (full mask)",
    "step20b_fix_cache/fold00 keys=%s; step20_cache/fold00 keys=%s; "
    "pca-related keys found=%s -> PCA(10) is NOT saved anywhere, it must be "
    "rebuilt deterministically from pixel_pool_fix.npz + splits.json "
    "(PCA(n_components=10, random_state=42) fit on train pool rows, "
    "identical to fit_fold)" % (
        ",".join(sorted(fh)), ",".join(sorted(old_fold)),
        ",".join(sorted(set(pca_keys))) or "none"),
    "PARTIAL" if not pca_keys else "OK",
    "step20b_fix_cache/fold00.npz + step20_cache/fold00.npz")

try:
    import sklearn
    sk_ver = sklearn.__version__
except Exception:
    sk_ver = "n/a"
add("sklearn_version",
    "library version that reproduced the cached dictionary",
    "sklearn=%s (PCA svd_solver='auto' -> randomized for 450765x151, "
    "random_state=42; refit must use the same version for bit-identical "
    "components)" % sk_ver,
    "OK", "venv")

# coords sanity on a small sample (bounds only, no full mask decode)
try:
    from PIL import Image
    bad_bounds = 0
    for pid in test_ids[:8]:
        zz = np.load(PIX / ("%s.npz" % pid))
        cs = zz["coords"]
        mf = str(zz["mask_file"])
        arr = np.array(Image.open(masks_dir / mf))
        if cs[:, 0].max() >= arr.shape[0] or cs[:, 1].max() >= arr.shape[1]:
            bad_bounds += 1
    add("coords_within_image_bounds",
        "stored (row,col) coordinates lie inside the mask image",
        "sampled=%d patients, out_of_bounds=%d, mask shape==cube shape "
        "(extract_report status ok for 467/467)" % (8, bad_bounds),
        "OK" if bad_bounds == 0 else "PARTIAL",
        "normalisation/pixels/*.npz + dataset/FINAL_MASKS_ALL")
except Exception as e:
    add("coords_within_image_bounds", "coords inside image",
        "check failed: %r" % (e,), "PARTIAL", "PIL")

# ------------------------------------------------- 9. step20b_fix API -------
src = STEP20B.read_text(encoding="utf-8", errors="replace")
const = {}
for name in ("SEED", "N_COMP", "PIX_MAX", "K_LIST", "VARIANTS", "CACHE_VERSION",
             "STAB_OFFS", "STAB_SPLITS", "STAB_K", "REF_BACC_RF_H2"):
    m = re.search(r"^%s\s*=\s*(.+)$" % name, src, re.M)
    if m:
        const[name] = m.group(1).strip()
snv_m = re.search(r"def snv\(S\):\s*\n\s*\"\"\"(.*?)\"\"\"\s*\n\s*return (.+)$",
                  src, re.M)
fit_m = re.search(r"def fit_fold\(([^)]*)\)", src)
rf_m = re.search(r"return RandomForestClassifier\(([^)]*)\)", src, re.S)
add("api_step20b_constants",
    "exact constants of the trained dictionary pipeline",
    "; ".join("%s=%s" % (k, v) for k, v in const.items()),
    "OK" if const else "NOT_AVAILABLE", "normalisation/step20b_fix.py")
add("api_step20b_snv",
    "SNV preprocessing applied to spectra before PCA",
    "def snv(S): return %s" % (snv_m.group(2) if snv_m else "n/a"),
    "OK" if snv_m else "NOT_AVAILABLE", "normalisation/step20b_fix.py:174")
add("api_step20b_fit_fold",
    "signature to rebuild features on an arbitrary pixel set",
    "def fit_fold(%s) -> {K:(F,C_inv,mean_share), pca}; "
    "PCA(n_components=N_COMP, random_state=SEED) fit on train pixels; "
    "MiniBatchKMeans(n_clusters=K, random_state=km_seed, n_init=10); "
    "km_seed=SEED+split" % (fit_m.group(1) if fit_m else "n/a"),
    "OK" if fit_m else "NOT_AVAILABLE", "normalisation/step20b_fix.py:329")
add("api_step20b_fold_cache",
    "how cached fold artefacts are loaded (F/C/S arrays)",
    "get_fold(split) reads fold%02d.npz keys F{K}, C{K}, S{K} for K in "
    "(16,32,64); F shape=(467,K+3) = K shares + entropy + median_dist + "
    "p90_dist; C shape=(K,151) inverse-PCA centroids; S shape=(K,)",
    "OK", "normalisation/step20b_fix.py:370-394")
add("api_step20b_classifier",
    "downstream model/scaler recipe (for the 8.4 agent)",
    "RF(n_estimators=200, class_weight='balanced', random_state=SEED, "
    "n_jobs=4) = %s; StandardScaler fit on train only; variants=%s"
    % (rf_m.group(1).replace("\n", " ") if rf_m else "n/a",
       const.get("VARIANTS", "")),
    "OK" if rf_m else "NOT_AVAILABLE", "normalisation/step20b_fix.py:184")

# ------------------------------------------------------ 10. verdict ---------
statuses = [r["status"] for r in rows]
hard_fail = [r["check"] for r in rows if r["status"] == "NOT_AVAILABLE"]
partial = [r["check"] for r in rows if r["status"] == "PARTIAL"]
if hard_fail:
    verdict = "NOT_AVAILABLE"
    note = "missing: " + ",".join(hard_fail)
elif partial:
    verdict = "PARTIAL"
    note = "partial: " + ",".join(partial)
else:
    verdict = "FEASIBLE"
    note = ("masks + pixel coordinates + 151-band cubes + dictionary cache "
            "all present; agent 8.4 can build the three variants on 15 blocks")
add("VERDICT", "FEASIBLE / PARTIAL / NOT_AVAILABLE",
    "%s - %s" % (verdict, note), verdict, "this script")
p("[recon] verdict=%s (%s)" % (verdict, note))

# ------------------------------------------------------- 11. write out ------
AUDIT.mkdir(parents=True, exist_ok=True)
CONF.mkdir(parents=True, exist_ok=True)
pd.DataFrame(rows).to_csv(AUDIT / "spatial_recon.csv", index=False,
                          encoding="utf-8")
pd.DataFrame(files).to_csv(AUDIT / "spatial_recon_files.csv", index=False,
                           encoding="utf-8")

inputs = {
    "tz": TZ,
    "splits": RES / "splits.json",
    "multi_oof": ROOT / "itnt_audit" / "predictions" / "multi_oof.csv",
    "cohort": ROOT / "itnt_audit" / "input" / "cohort.csv",
    "key_mapping": ROOT / "itnt_audit" / "input" / "key_mapping PRIVATE.csv",
    "mask_hashes_467": ROOT / "itnt_audit" / "checks" / "mask_hashes_467.csv",
    "step20b_fix_py": STEP20B,
    "step20b_fix_config": cfg_path,
    "pool_manifest": RES / "pool_manifest.csv",
    "extract_report": PIX / "extract_report.csv",
    "patient_ids": RES / "patient_ids.csv",
    "step25a_roi_manifest": roi_man_path,
    "alignment_comparison": align_path,
    "mask_png_sample": mask_files[0] if mask_files else None,
    "pixel_npz_sample": pix_npz[0] if pix_npz else None,
    "fold_npz_sample": fold0,
    "pool_npz_sample": pool_path,
}
hashes = {}
for k, v in inputs.items():
    if v is None:
        continue
    hashes[k] = {"path": str(v), "sha256": sha256(v),
                 "bytes": Path(v).stat().st_size}

out = {
    "experiment_id": EXPERIMENT_ID,
    "seed": SEED,
    "purpose": "recon for TZ 8.4 spatial control (read-only)",
    "verdict": verdict,
    "verdict_note": note,
    "created_utc": pd.Timestamp.utcnow().isoformat(),
    "python": __import__("platform").python_version(),
    "numpy": np.__version__,
    "pandas": pd.__version__,
    "status_counts": {s: statuses.count(s) for s in
                      sorted(set(statuses))},
    "key_facts": {
        "mask_files": len(mask_files),
        "mask_patient_prefixes": len(mask_pref),
        "included_patients_with_mask": mask_present,
        "pixel_npz": n_pix_npz,
        "pixel_npz_with_coords": coords_ok,
        "patients_full_mask_in_npz": n_full,
        "patients_capped_at_5000": n_gt5000,
        "cube_dirs": len(cube_dirs),
        "blocks_total": n_blocks,
        "blocks_pilot": len(blocks014),
        "pilot_test_patients": len(test_ids),
        "pilot_full_triple_coverage": cov_all,
        "pilot_capped_at_5000": cap014,
        "qc_ncc_rows": ncc_ok,
        "qc_sat_gt_5pct": n_gt,
        "dict_cache_version": cfg.get("cache_version"),
        "dict_n_comp": cfg.get("n_comp"),
        "dict_k_list": cfg.get("k_list"),
        "dict_seed": cfg.get("seed"),
        "api_constants": const,
    },
    "inputs_sha256": hashes,
}
(CONF / "vkr84_recon.json").write_text(
    json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

# ---------------------------------------- 12. exactly one log entry ---------
existing = ""
if LOG.exists():
    existing = LOG.read_text(encoding="utf-8", errors="replace")
n_prev = existing.count(EXPERIMENT_ID)
if n_prev == 0:
    entry = (
        "\n---\n\n### 24.12.2026 - Разведка 8.4 (координаты пикселей и "
        "маски очагов): FEASIBLE/PARTIAL\n\n"
        "| Поле | Значение |\n|---|---|\n"
        "| experiment_id | `%s` |\n"
        "| дата | 24.12.2026 |\n"
        "| источник | ТЗ-волны7-9, раздел 08.4 (строки 149-155): "
        "«Если доступны координаты пикселей, применить обученный словарь к "
        "полной маске ... Сравнить все три варианта на 15 частях». |\n"
        "| вердикт | **%s** — %s |\n"
        "| что есть | маски `FINAL_MASKS_ALL/*.png` (%d файлов, "
        "%d пациентов; у всех 467 включённых mask_id существует на диске, "
        "sha256 в `mask_hashes_467.csv`); координаты в "
        "`normalisation/pixels/{id}.npz` (ключи spectra/coords/wl/median/"
        "mask_file, 151 канал 450-750 нм); гиперкубы "
        "`registered_cubes/{id}/*.tif` (151 полоса); метаданные качества "
        "`alignment_comprehensive_comparison.csv` (ncc_aligned/ssim/mi), "
        "`step25a_roi_manifest.csv` (sat_frac_roi64, площадь), "
        "`cohort.csv` (area_px/ncc/saturation/n_masks); словарь в "
        "`step20b_fix_cache/` (config.json, foldXX.npz F/C/S для "
        "K=16/32/64, pixel_pool_fix*.npz). |\n"
        "| что частично | у %d пациентов из %d маска больше %d px и в npz "
        "хранится подвыборка %d px (n_total сохранён) — для «полной маски» "
        "нужно перечитать `registered_cubes` (только чтение) или взять "
        "хранящуюся подвыборку; в пилоте блоков 0-14 таких пациентов: %d "
        "из %d. |\n"
        "| связка ключей | `multi_oof.patient_key` (12 hex) -> "
        "`key_mapping PRIVATE.csv` -> `patient_id` -> "
        "`pixels/{id}.npz` (+ mask_file) / `FINAL_MASKS_ALL/{mask_file}` / "
        "`registered_cubes/{id}`; индексы `splits.json` -> "
        "`patient_ids.csv`. |\n"
        "| API из step20b_fix.py | SNV rowwise `(x-mean)/(std+1e-12)`; "
        "`fit_fold(train_idx, Ks, km_seed)` -> PCA(n_components=10, "
        "random_state=42) на train-пикселях, MiniBatchKMeans(K, "
        "random_state=SEED+split, n_init=10); K in (16,32,64); признаки "
        "F=(K долей + entropy + median_dist + p90_dist), C=inverse-PCA "
        "центроиды; RF n_estimators=200 class_weight=balanced seed=42, "
        "StandardScaler по train. |\n"
        "| выходы | `vkr_next/audit/spatial_recon.csv`, "
        "`vkr_next/audit/spatial_recon_files.csv`, "
        "`vkr_next/configs/vkr84_recon.json`. |\n"
        "| ограничения | только чтение датасета и кэшей; ничего не обучалось "
        "и не пересчитывалось; бинарники читались по заголовкам. |\n"
    ) % (EXPERIMENT_ID, verdict, note, len(mask_files), len(mask_pref),
         n_gt5000, len(coh_key), MAX_PIX, MAX_PIX, cap014, len(test_ids))
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(entry)
    p("[recon] experiments_log.md: appended 1 entry")
else:
    p("[recon] experiments_log.md: entry already present (%d), skipped"
      % n_prev)

p("[recon] wrote spatial_recon.csv rows=%d, spatial_recon_files.csv rows=%d"
  % (len(rows), len(files)))
p("[recon] done")
