# -*- coding: utf-8 -*-
r"""VKR stage 8.4: spatial control - arrangement of spectra (plan 8.4).

Plan text (VKR_TZ_volny7-9_24-12-2026.txt, section 8.4, lines 149-155):
  "Dopolnitel'no -- proverit' raspolozhenie spektrov. Esli dostupny
   koordinaty pikselej, primenit' obuchennyj slovar' k polnoj maske. K
   chastotam po polnoj maske dobavit' dolju sosedej s odinakovym klasterom i
   rasstojanie mezhdu ikh centrami v srednem po gorizontal'nym i
   vertikal'nym param. Kontroli -- te zhe chastoty bez dobavok i
   peremeshivanie metok klasterov vnutri maski do rascheta sosedstva.
   Sokhranit' kontur i chastoty. Sravnit' vse tri varianta na 15 chastyakh.
   Prodolzhit' na 50, esli real'nye koordinaty luchshe oboikh kontrolej
   khotya by na 0,005 BAcc. Proverit' vliyanie razmera ochaga i kachestva
   registracii."

THREE EQUAL-RIGHT VARIANTS (pre-registered in vkr_next/configs/spatial.yaml
BEFORE any computation):
  A_full_mask  64 frequencies of the FULL mask (control 1, no additions)
  B_spatial    A + same_frac + center_dist on the REAL coordinates (tested)
  C_shuffled   A + the same 2 features computed on cluster labels SHUFFLED
               inside the mask before the neighbourhood computation (control 2)

Per block (splits.json): PCA(10) rebuilt exactly as fit_fold of
step20b_fix.py on the TRAIN pool rows (PCA is NOT persisted in the cache),
then MiniBatchKMeans(K=64, random_state=42+block, n_init=10) refit on the
same Ztr - this recovers the TRAINED centroids bit-exactly (verified against
the cached C64: max|inverse_transform(C) - C64| <= 1e-6; a plain
transform(C64) roundtrip perturbs them by 4.4e-6 and flips near-tie pixels) ->
every full-mask pixel gets argmin_k ||pc(snv(s)) - pc_C_k||^2 -> patient-level
features (same_frac, center_dist; both averaged over the horizontal and
vertical neighbour pairs of the mask).
Control per block: the SAME assignment applied to the step20b pixel pool must
reproduce F64[:, 0:64] of the read-only cache (max abs diff <= 1e-4,
observed 0.0).

Full-mask spectra/coords: normalisation/pixels/{id}.npz when n_total<=5000
(250 patients), otherwise re-read dataset/registered_cubes/{id}/*_aligned.tif
(151 bands) through the same mask (>127 + binary_fill_holes, mask_file taken
from the npz) - dataset READ-ONLY; recon = vkr_next/audit/spatial_recon.csv.

RULES: dataset/, itnt_audit/, results_step1/step20b_fix_cache/ and
normalisation/pixels/ are READ-ONLY. New files: results_step1/vkr84_cache/
(own restart-safe cache) and vkr_next/{metrics,figures,configs}.
experiments_log.md gets exactly ONE entry (experiment_id=vkr84_spatial).
Prints are ASCII-only; RF uses n_jobs=4; never pick a "best" variant
post-hoc - the gate is fixed in advance.

GATE (spatial_gate.md, written after the 15-part pilot, BEFORE any 50-part
run): mean_bacc(B) - max(mean_bacc(A), mean_bacc(C)) >= 0.005 -> continue to
all 50 blocks with the formal Holm family of 2 (m=50, q=0.25000215050680274,
df=49, full-precision p); otherwise the pilot is reported descriptively.

Run from normalisation/:
  ..\venv\Scripts\python.exe -u vkr84_spatial.py --splits 0:15 --stage cache,features,pilot
  ..\venv\Scripts\python.exe -u vkr84_spatial.py --splits 0:50 --stage features,full,log
  options: --stage cache,features,pilot,full,log (default: all),
           --splits 0:15 (default)
"""
import argparse
import json
import re
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import stats as sps
from scipy.ndimage import binary_fill_holes
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             f1_score)
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests
import tifffile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import step1_protocol as s1

warnings.filterwarnings("ignore")

ap = argparse.ArgumentParser()
ap.add_argument("--stage", default="cache,features,pilot,full,log")
ap.add_argument("--splits", default="0:15")
a = ap.parse_args()
STAGES = [t.strip() for t in a.stage.split(",") if t.strip()]
S0, S1 = map(int, a.splits.split(":"))


def want(name):
    return "all" in STAGES or name in STAGES


# ------------------------------------------------------------------ paths ---
ROOT = Path(r"D:\Projects\Целый датасет (Разложенный)")   # READ-ONLY
CUBES, MASKS = ROOT / "registered_cubes", ROOT / "FINAL_MASKS_ALL"
OUT = s1.RESULTS_DIR                       # normalisation/results_step1
SRC_CACHE = OUT / "step20b_fix_cache"      # ORIGINAL run cache: READ-ONLY
PIX = OUT.parent / "pixels"                # READ-ONLY
CACHE = OUT / "vkr84_cache"                # NEW own cache (restart-safe)
PROJ = OUT.parent.parent                   # project root
VKR = PROJ / "vkr_next"
MET, CFG, FIG = VKR / "metrics", VKR / "configs", VKR / "figures"
ITNT = PROJ / "itnt_audit"
LOGBOOK = PROJ / "experiments_log.md"

# --------------------------------------------------------------- constants --
SEED = 42
N_COMP = 10
K = 64
PILOT_N = 15                               # blocks 0-14
N_BLOCKS = 50
GATE_MIN = 0.005
Q = 0.25000215050680274                    # paired_tests.csv (mean n_test/n_train)
Q_TZ = 0.2500021505
FAMILY = "vkr84_spatial_2pairs"
EXPERIMENT_ID = "vkr84_spatial"
CACHE_VERSION = "vkr84_fullmask_v1"
VARIANTS = ("A_full_mask", "B_spatial", "C_shuffled")
PAIRS = (("B_spatial", "A_full_mask"), ("B_spatial", "C_shuffled"))
T1_ORDER = ["NE", "BCC", "SK", "PP", "MM", "HE", "DF", "SCC"]
T1_COUNTS = {"NE": 130, "BCC": 87, "SK": 86, "PP": 52,
             "MM": 49, "HE": 34, "DF": 20, "SCC": 9}
AREA_MED = 4245.0                          # pre-registered subgroup threshold
NCC_MED = 0.8294                           # pre-registered subgroup threshold
SAT_TZ = 0.05                              # TZ 9.1 mark (14 patients, 7 classes)
REF_W_BACC = 0.3606                        # W (pool frequencies, 50 parts)
TOL_POOL_CTRL = 1e-4
WL_RE = re.compile(r"(\d+(?:\.\d+)?)_nm")


def p(msg):
    print(str(msg).encode("ascii", "replace").decode("ascii"), flush=True)


t_start = time.time()
_stage_t = [t_start]


def stage(msg):
    now = time.time()
    p("[t+%.0fs, stage %.0fs] %s" % (now - t_start, now - _stage_t[0], msg))
    _stage_t[0] = now


def make_rf():
    return RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                  random_state=SEED, n_jobs=4)


def snv(S):
    """Row-wise SNV, bit-identical to step20b_fix.snv (float32 in, float32 out)."""
    mu = S.mean(1, keepdims=True)
    sd = S.std(1, keepdims=True)
    S -= mu
    S /= (sd + 1e-12)
    return S


for d in (MET, CFG, FIG, CACHE):
    d.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------- config gate --------
CFG_PATH = CFG / "spatial.yaml"
assert CFG_PATH.exists(), "spatial.yaml must exist BEFORE the run"
cfg_txt = CFG_PATH.read_text(encoding="utf-8")
for token in ("A_full_mask", "B_spatial", "C_shuffled", "0.005",
              "0.25000215050680274", "4245.0", "0.8294", "Holm",
              "permutation", "patient-level"):
    assert token in cfg_txt, "config misses pre-registered token: %s" % token
p("[config] vkr_next/configs/spatial.yaml verified (written before run)")

# ------------------------------------------------------------------ data ---
ids, X, y, le = s1.load_all()
assert len(ids) == 467 and len(set(ids)) == 467, len(ids)
classes = list(le.classes_)
assert len(classes) == 8, classes
c2i = {c: j for j, c in enumerate(classes)}
cnt_y = pd.Series(np.array(classes)[y]).value_counts()
assert {c: int(cnt_y[c]) for c in T1_ORDER} == T1_COUNTS, \
    {c: int(cnt_y[c]) for c in T1_ORDER}
p("[data] T1 class order/count check OK")
splits = s1.get_splits(y, OUT / "splits.json")
assert len(splits) == N_BLOCKS, len(splits)
p("[data] ids=%d classes=%s (T1 order/counts OK), 50 splits loaded"
  % (len(ids), ",".join(classes)))

# patient_key mapping (12 hex) via key_mapping PRIVATE.csv
km = pd.read_csv(ITNT / "input" / "key_mapping PRIVATE.csv",
                 dtype={"patient_key": str, "patient_id": str})
km = km[km.included == 1]
pid2key = dict(zip(km.patient_id.str.strip(), km.patient_key.str.strip()))
assert all(i in pid2key for i in ids), "patient_id -> patient_key missing"
pkey = [pid2key[i] for i in ids]
assert len(set(pkey)) == 467, "patient_key not unique"
p2i = {v: j for j, v in enumerate(pkey)}

# subgroup metadata (label-free; thresholds pre-registered in spatial.yaml)
man = pd.read_csv(OUT / "step25a_roi_manifest.csv",
                  dtype={"patient_id": str})
man = man.set_index("patient_id")
coh = pd.read_csv(ITNT / "input" / "cohort.csv")
coh = coh[coh.included == 1].drop_duplicates("patient_key")
assert len(coh) == 467, len(coh)
coh2 = coh.merge(km[["patient_key", "patient_id"]], on="patient_key",
                 how="left")
area = dict(zip(coh2.patient_id.str.strip(), coh2.area_px))
meta = pd.DataFrame({
    "patient_id": ids,
    "area_px": [area.get(i, np.nan) for i in ids],
    "ncc_aligned": [man.loc[i, "ncc_aligned"] for i in ids],
    "sat_frac_roi64": [man.loc[i, "sat_frac_roi64"] for i in ids],
    "mask_px64": [man.loc[i, "mask_px64"] for i in ids],
})
assert meta.area_px.notna().all() and meta.ncc_aligned.notna().all() \
    and meta.sat_frac_roi64.notna().all(), "subgroup metadata incomplete"
assert abs(float(meta.area_px.median()) - AREA_MED) < 1e-6, \
    meta.area_px.median()
assert abs(float(meta.ncc_aligned.median()) - NCC_MED) < 1e-9, \
    meta.ncc_aligned.median()
AREA = meta.area_px.values.astype(float)
NCC = meta.ncc_aligned.values.astype(float)
SAT = meta.sat_frac_roi64.values.astype(float)
GROUPS = [
    ("area_px", "le_median", AREA <= AREA_MED),
    ("area_px", "gt_median", AREA > AREA_MED),
    ("ncc_aligned", "le_median", NCC <= NCC_MED),
    ("ncc_aligned", "gt_median", NCC > NCC_MED),
    ("sat_frac_roi64", "eq0", SAT == 0),
    ("sat_frac_roi64", "le5pct", (SAT > 0) & (SAT <= SAT_TZ)),
    ("sat_frac_roi64", "gt5pct", SAT > SAT_TZ),
]
assert all(int(g.sum()) > 0 for _, _, g in GROUPS)
assert int(GROUPS[-1][2].sum()) == 14, int(GROUPS[-1][2].sum())
assert len(np.unique(y[GROUPS[-1][2]])) == 7, \
    len(np.unique(y[GROUPS[-1][2]]))
p("[meta] subgroup thresholds match spatial.yaml (area<=%.0f, ncc<=%.4f, "
  "sat>5%% = %d patients / %d classes)"
  % (AREA_MED, NCC_MED, int(GROUPS[-1][2].sum()),
     len(np.unique(y[GROUPS[-1][2]]))))

WL = np.load(PIX / ("%s.npz" % ids[0]))["wl"].astype(float)
assert WL.shape == (151,), WL.shape

MISS = set()          # patients the dictionary cannot be applied to (paired)


# =========================================================== stage: cache ===
def band_files(folder):
    if not folder.exists():
        return []
    fs = [f for f in folder.iterdir()
          if f.suffix.lower() in (".tif", ".tiff") and WL_RE.search(f.name)]
    return sorted(fs, key=lambda f: float(WL_RE.search(f.name).group(1)))


def load_mask(path_png):
    m0 = np.array(Image.open(path_png).convert("L")) > 127
    return binary_fill_holes(m0)          # step6a refine (fill | m0 == fill)


def cache_stage():
    """Full-mask contour + spectra of all 467 patients (dataset READ-ONLY).

    Per-patient npz checkpoints (restart-safe) + one consolidated memmap set
    (fullmask_X/coords/offsets/shapes .npy + meta.json).
    """
    fdir = CACHE / "fullmask"
    fdir.mkdir(parents=True, exist_ok=True)
    done, miss = [], []
    for n, pid in enumerate(ids):
        zp_path = PIX / ("%s.npz" % pid)
        out_path = fdir / ("%s.npz" % pid)
        if out_path.exists():
            try:
                zc = np.load(out_path)
                if int(zc["n_total"]) == int(np.load(zp_path)["n_total"]) \
                        and zc["X"].shape[0] == int(zc["n_total"]):
                    done.append(pid)
                    continue
            except Exception:  # noqa: BLE001  corrupt checkpoint -> rebuild
                pass
        if not zp_path.exists():
            miss.append((pid, "no pixels npz"))
            continue
        zp = np.load(zp_path)
        mask_file = str(zp["mask_file"])
        n_total = int(zp["n_total"])
        wl_p = zp["wl"].astype(float)
        mp = MASKS / mask_file
        if not mp.exists():
            miss.append((pid, "no mask file %s" % mask_file))
            continue
        mask = load_mask(mp)
        if int(mask.sum()) != n_total:
            miss.append((pid, "mask px %d != n_total %d"
                         % (int(mask.sum()), n_total)))
            continue
        ys, xs = np.nonzero(mask)
        coords = np.stack([ys, xs], 1).astype(np.int32)
        stored = int(zp["spectra"].shape[0])
        if stored == n_total:                       # complete mask in npz
            sp = zp["spectra"]
            assert (coords[:, 0] == zp["coords"][:, 0]).all() and \
                   (coords[:, 1] == zp["coords"][:, 1]).all(), pid
            if not (np.all(sp >= 0) and np.all(sp <= 255) and
                    np.all(sp == np.rint(sp))):
                miss.append((pid, "npz spectra not uint8-range"))
                continue
            X8 = np.rint(sp).astype(np.uint8)
            source = "npz"
        else:                                       # re-read the cube
            files = band_files(CUBES / pid)
            if len(files) != len(wl_p):
                miss.append((pid, "n_tif %d != wl %d"
                             % (len(files), len(wl_p))))
                continue
            wl_t = np.array([float(WL_RE.search(f.name).group(1))
                             for f in files])
            if not np.allclose(wl_t, wl_p):
                miss.append((pid, "tif wl mismatch"))
                continue
            try:
                with ThreadPoolExecutor(8) as ex:
                    bands = list(ex.map(tifffile.imread,
                                        [str(f) for f in files]))
            except Exception as e:  # noqa: BLE001
                miss.append((pid, "tif read: %s" % type(e).__name__))
                continue
            if bands[0].shape != mask.shape:
                miss.append((pid, "tif shape %s != mask %s"
                             % (bands[0].shape, mask.shape)))
                continue
            if not all(b.dtype == np.uint8 for b in bands):
                miss.append((pid, "tif dtype %s" % bands[0].dtype))
                continue
            X8 = np.stack([b[ys, xs] for b in bands], axis=1).astype(np.uint8)
            source = "tif"
        assert X8.shape == (n_total, 151), (pid, X8.shape)
        np.savez(out_path, X=X8, coords=coords,
                 shape=np.array(mask.shape, dtype=np.int32),
                 n_total=np.int64(n_total), mask_file=mask_file,
                 source=source)
        done.append(pid)
        if n % 25 == 0:
            p("[cache] %d/%d %s source=%s px=%d"
              % (n, len(ids), pid, source, n_total))
    MISS.update(pid for pid, _ in miss)
    for pid, why in miss:
        p("[cache][MISS] %s: %s" % (pid, why))
    p("[cache] checkpoints done=%d missing=%d (missing are excluded from ALL "
      "three variants, paired)" % (len(done), len(miss)))

    # ---- consolidated memmaps ----
    need = [CACHE / ("fullmask_%s.npy" % t)
            for t in ("X", "coords", "offsets", "shapes")]
    if all(f.exists() for f in need) and (CACHE / "fullmask_meta.json").exists():
        meta_j = json.loads((CACHE / "fullmask_meta.json").read_text(
            encoding="utf-8"))
        if meta_j.get("cache_version") == CACHE_VERSION and \
                meta_j.get("n_patients") == 467 and \
                not meta_j.get("missing"):
            p("[cache] consolidated memmaps already present (%s)"
              % CACHE_VERSION)
            stage("cache")
            return
    xs_l, co_l, sh_l, src, mf = [], [], [], {}, {}
    for pid in ids:
        fp = fdir / ("%s.npz" % pid)
        if fp.exists():
            zc = np.load(fp)
            xs_l.append(zc["X"])
            co_l.append(zc["coords"])
            sh_l.append(zc["shape"])
            src[pid] = str(zc["source"])
            mf[pid] = str(zc["mask_file"])
        else:                                   # MISS: empty placeholder row
            xs_l.append(np.zeros((0, 151), dtype=np.uint8))
            co_l.append(np.zeros((0, 2), dtype=np.int32))
            sh_l.append(np.zeros(2, dtype=np.int32))
            src[pid] = "MISSING"
            mf[pid] = ""
    Xall = np.concatenate(xs_l, 0)
    coall = np.concatenate(co_l, 0)
    off = np.zeros(len(ids) + 1, dtype=np.int64)
    off[1:] = np.cumsum([x.shape[0] for x in xs_l])
    shapes = np.stack(sh_l, 0).astype(np.int32)
    assert Xall.shape == (int(off[-1]), 151), Xall.shape
    assert coall.shape == (int(off[-1]), 2), coall.shape
    np.save(CACHE / "fullmask_X.npy", Xall)
    np.save(CACHE / "fullmask_coords.npy", coall)
    np.save(CACHE / "fullmask_offsets.npy", off)
    np.save(CACHE / "fullmask_shapes.npy", shapes)
    (CACHE / "fullmask_meta.json").write_text(json.dumps(dict(
        cache_version=CACHE_VERSION, n_patients=len(ids),
        wl=[float(v) for v in WL], n_pixels=int(off[-1]),
        sources={k: v for k, v in src.items()},
        mask_files=mf, missing={pid: why for pid, why in miss},
    ), ensure_ascii=False, indent=1), encoding="utf-8")
    p("[cache] consolidated: X=%s coords=%s offsets=%s shapes=%s (%.0f MB)"
      % (Xall.shape, coall.shape, off.shape, shapes.shape,
         (Xall.nbytes + coall.nbytes) / 1e6))
    stage("cache")


# ====================================================== stage: features =====
def load_features(k):
    """Cached per-block features (freqs + 2 spatial features x2 controls)."""
    path = CACHE / "features" / ("fold%02d.npz" % k)
    if path.exists():
        z = np.load(path)
        if "freqs" in z and z["freqs"].shape == (len(ids), K):
            return {key: z[key] for key in z.files}
    return None


def neighbor_feats(lab, coords, shape, D64):
    """(same_frac, center_dist, n_pairs) over H+V neighbour pairs of a mask."""
    H, W = int(shape[0]), int(shape[1])
    G = np.full((H, W), -1, dtype=np.int32)
    G[coords[:, 0], coords[:, 1]] = lab
    a = np.concatenate([G[:, :-1].ravel(), G[:-1, :].ravel()])
    b = np.concatenate([G[:, 1:].ravel(), G[1:, :].ravel()])
    m = (a >= 0) & (b >= 0)
    a, b = a[m], b[m]
    n = int(len(a))
    if n == 0:
        return np.nan, np.nan, 0
    return float((a == b).mean()), float(D64[a, b].mean()), n


def compute_block_features(k):
    """Rebuild PCA(10) on the train pool (= fit_fold), assign every full-mask
    pixel to the 64 cached centroids, compute the 64 frequencies and the two
    spatial features (real + shuffled labels). Restart-safe per block."""
    fdir = CACHE / "features"
    fdir.mkdir(parents=True, exist_ok=True)
    path = fdir / ("fold%02d.npz" % k)
    t0 = time.time()
    zfold = np.load(SRC_CACHE / ("fold%02d.npz" % k))     # READ-ONLY
    C_inv, F_ref = zfold["C64"], zfold["F64"][:, :K]
    assert C_inv.shape == (K, 151) and F_ref.shape == (len(ids), K)
    tr, _ = splits[k]
    Xtr = np.vstack([P_X[P_O[i]:P_O[i + 1]] for i in tr])
    pca = PCA(n_components=N_COMP, random_state=SEED).fit(Xtr)
    # Exact recovery of the TRAINED dictionary: refit MiniBatchKMeans exactly
    # as fit_fold of step20b_fix.py (deterministic: same Ztr, same seed
    # SEED+k, same sklearn). pca.inverse_transform(C) must reproduce the
    # cached C64 (verified below); using C directly avoids the fp tie flips
    # of the inverse roundtrip (measured: roundtrip error 4.4e-6 flipped one
    # near-tie pool pixel in fold 01 -> pool control 0.001).
    Ztr = pca.transform(Xtr)
    km = MiniBatchKMeans(n_clusters=K, random_state=SEED + k,
                         n_init=10).fit(Ztr)
    pc_C = km.cluster_centers_                    # (K, 10) exact centers
    C_max = float(np.abs(pca.inverse_transform(pc_C) - C_inv).max())
    assert C_max <= 1e-6, (k, C_max)
    # CONTROL: the same assignment on the step20b pool reproduces F64
    pf = np.zeros((len(ids), K))
    for i in range(len(ids)):
        Z = pca.transform(P_X[P_O[i]:P_O[i + 1]])
        d2 = ((Z[:, None, :] - pc_C[None, :, :]) ** 2).sum(-1)
        pf[i] = np.bincount(d2.argmin(1), minlength=K) / len(Z)
    ctrl = float(np.abs(pf - F_ref).max())
    assert ctrl <= TOL_POOL_CTRL, (k, ctrl)
    D64 = np.sqrt(((pc_C[:, None, :] - pc_C[None, :, :]) ** 2).sum(-1))
    sqC = (pc_C ** 2).sum(1)

    freqs = np.full((len(ids), K), np.nan)
    same = np.full(len(ids), np.nan)
    dist = np.full(len(ids), np.nan)
    same_s = np.full(len(ids), np.nan)
    dist_s = np.full(len(ids), np.nan)
    npairs = np.zeros(len(ids), dtype=np.int64)
    for i in range(len(ids)):
        pid = ids[i]
        if pid in MISS:
            continue
        sl = slice(int(FO[i]), int(FO[i + 1]))
        N = int(FO[i + 1] - FO[i])
        assert N > 0, pid
        S = np.asarray(FX[sl], dtype=np.float32)
        assert S.shape == (N, 151), (pid, S.shape)
        S = snv(S)
        Z = pca.transform(S)
        d2 = (Z ** 2).sum(1)[:, None] + sqC[None, :] - 2.0 * Z @ pc_C.T
        lab = d2.argmin(1).astype(np.int32)
        freqs[i] = np.bincount(lab, minlength=K) / N
        assert abs(float(freqs[i].sum()) - 1.0) < 1e-9, pid
        coords, shape = FC[sl], FS[i]
        f1, d1, n1 = neighbor_feats(lab, coords, shape, D64)
        # control 2: FRESH rng(42) per mask, permutation of the per-pixel
        # labels (preserves cluster counts -> frequencies stay identical)
        lab_s = np.random.default_rng(SEED).permutation(lab).astype(np.int32)
        assert np.array_equal(np.bincount(lab_s, minlength=K),
                              np.bincount(lab, minlength=K)), pid
        f2, d2s, n2 = neighbor_feats(lab_s, coords, shape, D64)
        assert n1 == n2 and n1 > 0, (pid, n1, n2)
        same[i], dist[i], npairs[i] = f1, d1, n1
        same_s[i], dist_s[i] = f2, d2s
    bad = np.isnan(freqs).any(1) & ~np.array(
        [ids[i] in MISS for i in range(len(ids))])
    assert not bad.any(), [ids[i] for i in np.where(bad)[0]]
    np.savez(path, freqs=freqs, same=same, dist=dist, same_s=same_s,
             dist_s=dist_s, n_pairs=npairs, pool_ctrl_maxdiff=np.float64(ctrl),
             km_C_maxdiff=np.float64(C_max))
    p("[feat] fold %02d: pool_ctrl_maxdiff=%.2e km_C_maxdiff=%.2e, "
      "same_frac mean=%.4f (shuf %.4f), center_dist mean=%.4f (shuf %.4f), "
      "n_pairs min=%d, %.0fs"
      % (k, ctrl, C_max, np.nanmean(same), np.nanmean(same_s),
         np.nanmean(dist), np.nanmean(dist_s), int(npairs.min()),
         time.time() - t0))
    return load_features(k)


def write_fullmask_npz(blocks):
    """TZ 'Sokhranit' kontur i chastoty': contour (int32 coords) + the
    per-block 64 frequencies, keys by patient_key."""
    keep = [i for i in range(len(ids)) if ids[i] not in MISS]
    arrays = {"wl": WL, "patient_keys": np.array([pkey[i] for i in keep]),
              "patient_ids": np.array([ids[i] for i in keep]),
              "blocks": np.array(list(blocks), dtype=np.int32),
              "note": np.array("contour = full-mask (row,col) pixels of "
                               "FINAL_MASKS_ALL after >127 + fill holes; "
                               "freqs[block, k] = share of full-mask pixels "
                               "assigned to centroid k of that block")}
    FB = [load_features(k) for k in blocks]
    for i in keep:
        sl = slice(int(FO[i]), int(FO[i + 1]))
        arrays["contour_%s" % pkey[i]] = np.asarray(FC[sl], dtype=np.int32)
        arrays["freqs_%s" % pkey[i]] = np.stack(
            [fb["freqs"][i] for fb in FB], 0)
    path = MET / "spatial_fullmask_freqs.npz"
    np.savez_compressed(path, **arrays)
    p("[save] vkr_next/metrics/spatial_fullmask_freqs.npz: %d patients, "
      "contour dtype=int32, freqs %dx%d (%.1f MB)"
      % (len(keep), len(blocks), K, path.stat().st_size / 1e6))


def features_stage():
    global FX, FC, FO, FS
    FX = np.load(CACHE / "fullmask_X.npy", mmap_mode="r")
    FC = np.load(CACHE / "fullmask_coords.npy", mmap_mode="r")
    FO = np.load(CACHE / "fullmask_offsets.npy")
    FS = np.load(CACHE / "fullmask_shapes.npy")
    meta_j = json.loads((CACHE / "fullmask_meta.json").read_text(
        encoding="utf-8"))
    MISS.update(meta_j.get("missing", {}).keys())
    assert FX.shape == (int(FO[-1]), 151) and FC.shape == (int(FO[-1]), 2)
    p("[feat] consolidated full mask: %d patients, %d px, missing=%d"
      % (len(ids), int(FO[-1]), len(MISS)))
    for k in range(S0, S1):
        if load_features(k) is None:
            compute_block_features(k)
        else:
            p("[feat] fold %02d loaded from cache" % k)
    write_fullmask_npz(range(S0, S1))
    stage("features")
    return FX, FC, FO, FS


# ====================================================== stage: pilot/full ===
def matrix_of(variant, fb):
    freqs = fb["freqs"]
    keep = np.array([i for i in range(len(ids)) if ids[i] not in MISS])
    if variant == "A_full_mask":
        Mx = freqs
    elif variant == "B_spatial":
        Mx = np.hstack([freqs, np.stack([fb["same"], fb["dist"]], 1)])
    else:
        assert variant == "C_shuffled", variant
        Mx = np.hstack([freqs, np.stack([fb["same_s"], fb["dist_s"]], 1)])
    assert Mx.shape == (len(ids), K if variant == "A_full_mask" else K + 2), \
        (variant, Mx.shape)
    assert np.isfinite(Mx[keep]).all(), variant   # MISS rows may be NaN
    return Mx


def run_blocks(blocks):
    """RF + StandardScaler (step20b_fix recipe) for the three variants over
    the given blocks. Returns {variant: (rows, preds)} with preds[k]=(te, pred)."""
    out = {}
    for v in VARIANTS:
        rows, preds = [], {}
        t0 = time.time()
        for k in blocks:
            fb = load_features(k)
            assert fb is not None, "features of block %d missing" % k
            Mx = matrix_of(v, fb)
            tr, te = splits[k]
            tr = np.array([i for i in tr if ids[i] not in MISS])
            te = np.array([i for i in te if ids[i] not in MISS])
            assert len(tr) > 0 and len(te) > 0, k
            sc = StandardScaler().fit(Mx[tr])              # train only
            mdl = make_rf().fit(sc.transform(Mx[tr]), y[tr])
            pred = mdl.predict(sc.transform(Mx[te]))
            rows.append(dict(split=k,
                             acc=accuracy_score(y[te], pred),
                             bacc=balanced_accuracy_score(y[te], pred),
                             f1=f1_score(y[te], pred, average="macro",
                                         zero_division=0)))
            preds[k] = (te, pred)
        p("[clf] %s: %d blocks bacc=%.4f f1=%.4f (%.0fs)"
          % (v, len(rows), np.mean([r["bacc"] for r in rows]),
             np.mean([r["f1"] for r in rows]), time.time() - t0))
        out[v] = (rows, preds)
    return out


def patient_correctness(preds, blocks):
    """Patient-level mean correctness over the blocks of the scope
    (every patient is tested in every block of the scope)."""
    corr = np.zeros(len(ids))
    cnt = np.zeros(len(ids))
    for k in blocks:
        te, pr = preds[k]
        corr[te] += (pr == y[te]).astype(float)
        cnt[te] += 1.0
    assert (cnt > 0).all(), int((cnt == 0).sum())
    return corr / cnt, cnt


def per_class_rows(preds, blocks, scope):
    """Pooled (patient-level) recall + mean per-part recall, T1 order."""
    corr, _ = patient_correctness(preds, blocks)
    rows = []
    for c in T1_ORDER:
        sel = y == c2i[c]
        part_rec = []
        for k in blocks:
            te, pr = preds[k]
            m = y[te] == c2i[c]
            if m.any():
                part_rec.append(float((pr[m] == c2i[c]).mean()))
        rows.append(dict(scope=scope, variant=None, class_=c,
                         n_patients=int(sel.sum()),
                         recall_pooled=float(corr[sel].mean()),
                         recall_part_mean=float(np.mean(part_rec))))
    return rows


def subgroup_rows(preds, blocks, scope):
    """B Acc / accuracy per pre-registered subgroup + Spearman correlations."""
    rows = []
    for v in VARIANTS:
        corr, _ = patient_correctness(preds[v][1], blocks)
        for variable, group, sel in GROUPS:
            s = np.asarray(sel)
            n = int(s.sum())
            ys_ = y[s]
            present = sorted(set(ys_.tolist()))
            rec = [float(corr[s & (y == c)].mean()) for c in present]
            note = ""
            if variable == "sat_frac_roi64" and group == "gt5pct":
                note = ("TZ9.1: 14 patients, 7 classes - NOT directly "
                        "comparable with the 8-class BAcc")
            rows.append(dict(scope=scope, variant=v, stat="subgroup",
                             variable=variable, group=group, n_patients=n,
                             n_classes=len(present),
                             acc=float(corr[s].mean()),
                             bacc=float(np.mean(rec)),
                             spearman_r=np.nan, spearman_p=np.nan,
                             note=note))
        for variable, vals in (("area_px", AREA), ("ncc_aligned", NCC),
                               ("sat_frac_roi64", SAT)):
            r, pv = sps.spearmanr(corr, vals)
            rows.append(dict(scope=scope, variant=v, stat="spearman",
                             variable=variable, group="ALL",
                             n_patients=len(ids), n_classes=8,
                             acc=np.nan, bacc=np.nan,
                             spearman_r=float(r), spearman_p=float(pv),
                             note="patient-level correctness vs "
                                  "pre-registered quality/size variable"))
    return rows


def append_csv(path, df, key_cols):
    """Rewrite a metrics csv keeping only rows of other scopes (idempotent)."""
    if path.exists():
        old = pd.read_csv(path)
        keep = old[~old[key_cols[0]].isin(df[key_cols[0]].unique())] \
            if key_cols[0] in old.columns else old.iloc[0:0]
        df = pd.concat([keep, df], ignore_index=True)
    df.to_csv(path, index=False)
    return df


def write_features_csv(blocks):
    rows = []
    cols = ["freq_%02d" % j for j in range(K)] + ["same_frac", "center_dist"]
    for k in blocks:
        fb = load_features(k)
        for v in VARIANTS:
            Mx = matrix_of(v, fb)
            keep = [i for i in range(len(ids)) if ids[i] not in MISS]
            d = pd.DataFrame(Mx[keep], columns=cols[:Mx.shape[1]])
            if Mx.shape[1] == K:                # A: no spatial additions
                d["same_frac"] = np.nan
                d["center_dist"] = np.nan
            d.insert(0, "variant", v)
            d.insert(1, "split", k)
            d.insert(0, "patient_key", [pkey[i] for i in keep])
            rows.append(d)
    df = pd.concat(rows, ignore_index=True)
    df[cols] = df[cols].round(6)
    df = df[["patient_key", "split", "variant"] + cols]
    df.to_csv(MET / "spatial_features.csv", index=False)
    p("[save] vkr_next/metrics/spatial_features.csv (%d rows, %d cols, "
      "blocks %d-%d)" % (len(df), df.shape[1], min(blocks), max(blocks)))


def summary_rows(df, rec_by_variant, scope, gate=None):
    rows = []
    for v in VARIANTS:
        g = df[df.variant == v].sort_values("split")
        assert len(g) > 0, v
        row = dict(scope=scope, variant=v, n_blocks=len(g),
                   acc_mean=float(g.acc.mean()), acc_std=float(g.acc.std(ddof=1)),
                   bacc_mean=float(g.bacc.mean()), bacc_std=float(g.bacc.std(ddof=1)),
                   f1_mean=float(g.f1.mean()), f1_std=float(g.f1.std(ddof=1)),
                   gate_bacc_diff=np.nan, gate_threshold=np.nan,
                   gate_pass=np.nan)
        for c in T1_ORDER:
            row["recall_%s" % c] = rec_by_variant[v][c]
        if gate is not None:
            row["gate_bacc_diff"], row["gate_threshold"], row["gate_pass"] = gate
        rows.append(row)
    return rows


def signs_by_repeat(d, n_blocks):
    """Sign of the mean delta inside each repeat (5 parts each)."""
    d = np.asarray(d)
    out = []
    for r in range(n_blocks // 5):
        m = float(d[r * 5:(r + 1) * 5].mean())
        out.append("+" if m > 0 else ("-" if m < 0 else "0"))
    return " ".join(out)


def make_figure(df_pilot, rec, sub):
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5))
    colors = {"A_full_mask": "tab:gray", "B_spatial": "tab:blue",
              "C_shuffled": "tab:orange"}
    # (1) mean BAcc of the three variants (pilot 15)
    ax = axes[0, 0]
    xs = np.arange(len(VARIANTS))
    means = [float(df_pilot[df_pilot.variant == v].bacc.mean())
             for v in VARIANTS]
    stds = [float(df_pilot[df_pilot.variant == v].bacc.std(ddof=1))
            for v in VARIANTS]
    ax.bar(xs, means, yerr=stds, capsize=5,
           color=[colors[v] for v in VARIANTS], alpha=0.85)
    for x, m in zip(xs, means):
        ax.text(x, m + 0.012, "%.4f" % m, ha="center", fontsize=9)
    ax.axhline(REF_W_BACC, ls="--", c="k", lw=1,
               label="W ref (pool freqs, 50 parts) 0.3606")
    diff = means[1] - max(means[0], means[2])
    ax.set_xticks(xs, ["A control 1\n(freqs only)", "B real coords\n(+2 spatial)",
                       "C control 2\n(shuffled labels)"], fontsize=8)
    ax.set_ylabel("mean BAcc (15 parts)")
    ax.set_title("8.4 spatial control: gate diff B-max(A,C) = %+.4f "
                 "(need >= 0.005)" % diff, fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    # (2) paired per-part deltas
    ax = axes[0, 1]
    wide = df_pilot.pivot(index="split", columns="variant",
                          values="bacc").sort_index()
    for va, vb, col in (("B_spatial", "A_full_mask", "tab:blue"),
                        ("B_spatial", "C_shuffled", "tab:orange")):
        d = (wide[va] - wide[vb]).values
        ax.plot(range(len(d)), d, "o-", color=col, ms=4,
                label="%s - %s (mean %+.4f)" % (va[:8], vb[:8], d.mean()))
    ax.axhline(0, c="k", lw=1)
    ax.axhline(GATE_MIN, ls=":", c="r", lw=1, label="gate +0.005")
    ax.set_xlabel("external part (0-14)")
    ax.set_ylabel("delta BAcc")
    ax.set_title("paired per-part deltas (descriptive on the pilot)", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    # (3) per-class recall, T1 order
    ax = axes[1, 0]
    w = 0.26
    for j, v in enumerate(VARIANTS):
        vals = [rec[v][c] for c in T1_ORDER]
        ax.bar(np.arange(8) + (j - 1) * w, vals, width=w,
               color=colors[v], label=v)
    ax.set_xticks(np.arange(8), T1_ORDER)
    ax.set_ylabel("pooled recall (15 parts)")
    ax.set_title("per-class recall, T1 order NE BCC SK PP MM HE DF SCC",
                 fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    # (4) subgroup BAcc
    ax = axes[1, 1]
    sub = sub[sub.stat == "subgroup"]
    labels = ["%s\n%s" % (r.variable.replace("_", " "), r.group)
              for r in sub[sub.variant == "B_spatial"].itertuples()]
    xs = np.arange(len(labels))
    for j, v in enumerate(VARIANTS):
        g = sub[sub.variant == v].reset_index(drop=True)
        ax.bar(xs + (j - 1) * w, g.bacc, width=w, color=colors[v], label=v)
    ax.set_xticks(xs, labels, fontsize=6.5, rotation=25, ha="right")
    ax.set_ylabel("BAcc (pooled, group)")
    ax.set_title("lesion size / registration quality subgroups "
                 "(pre-registered thresholds)", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    fig.suptitle("VKR 8.4: arrangement of spectra - full-mask frequencies "
                 "+2 spatial features vs two controls (pilot, 15 parts)",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG / "spatial_pilot.png", dpi=150)
    plt.close(fig)
    p("[save] vkr_next/figures/spatial_pilot.png")


def pilot_stage():
    blocks = list(range(PILOT_N))
    res = run_blocks(blocks)
    # ---- per-block metrics ----
    df = pd.DataFrame([dict(variant=v, **r) for v in VARIANTS
                       for r in res[v][0]])
    assert len(df) == len(VARIANTS) * PILOT_N, len(df)
    assert not df.duplicated(["variant", "split"]).any()
    df.round(6).to_csv(MET / "spatial_pilot15.csv", index=False)
    p("[save] vkr_next/metrics/spatial_pilot15.csv (%d rows)" % len(df))
    # ---- features csv ----
    write_features_csv(blocks)
    # ---- per-class + subgroup + summary ----
    rec = {}
    per_cls = []
    for v in VARIANTS:
        rows = per_class_rows(res[v][1], blocks, "pilot15")
        for r in rows:
            r["variant"] = v
        per_cls += rows
        rec[v] = {r["class_"]: r["recall_pooled"] for r in rows}
    sub = subgroup_rows(res, blocks, "pilot15")
    # ---- GATE (fixed criterion, written BEFORE any 50-part run) ----
    means = {v: float(df[df.variant == v].bacc.mean()) for v in VARIANTS}
    stds = {v: float(df[df.variant == v].bacc.std(ddof=1)) for v in VARIANTS}
    diff = means["B_spatial"] - max(means["A_full_mask"],
                                    means["C_shuffled"])
    passed = bool(diff >= GATE_MIN)
    wide = df.pivot(index="split", columns="variant", values="bacc")
    d_ba = (wide["B_spatial"] - wide["A_full_mask"]).values
    d_bc = (wide["B_spatial"] - wide["C_shuffled"]).values
    gate = (diff, GATE_MIN, passed)
    summ = summary_rows(df, rec, "pilot15", gate=gate)
    append_csv(MET / "spatial_summary.csv",
               pd.DataFrame(summ), ["scope"])
    append_csv(MET / "spatial_per_class.csv",
               pd.DataFrame(per_cls), ["scope"])
    append_csv(MET / "spatial_by_subgroup.csv",
               pd.DataFrame(sub), ["scope"])
    p("[save] spatial_summary/spatial_per_class/spatial_by_subgroup "
      "(scope=pilot15)")
    gate_txt = "\n".join([
        "# vkr84_spatial - GATE decision (TZ 8.4)",
        "",
        "Written AFTER the 15-part pilot (blocks 0-14) and BEFORE any",
        "50-part run. Criterion fixed in vkr_next/configs/spatial.yaml:",
        "mean_bacc(B_spatial) - max(mean_bacc(A_full_mask),",
        "mean_bacc(C_shuffled)) >= 0.005.",
        "",
        "| variant | role | mean BAcc (15 parts) | std |",
        "|---|---|---|---|",
        "| A_full_mask | control 1 (freqs only) | %.6f | %.6f |"
        % (means["A_full_mask"], stds["A_full_mask"]),
        "| B_spatial | tested (real coordinates) | %.6f | %.6f |"
        % (means["B_spatial"], stds["B_spatial"]),
        "| C_shuffled | control 2 (shuffled labels) | %.6f | %.6f |"
        % (means["C_shuffled"], stds["C_shuffled"]),
        "",
        "gate value = mean(B) - max(mean(A), mean(C)) = **%+.6f** "
        "(threshold 0.005)" % diff,
        "",
        "decision: **%s**" % ("CONTINUE_TO_50" if passed
                              else "STOP_AFTER_PILOT (descriptive only)"),
        "",
        "Descriptive only on the pilot (no p-values, per spatial.yaml): "
        "paired mean deltas B-A = %+.6f (repeat signs %s), "
        "B-C = %+.6f (repeat signs %s)."
        % (float(d_ba.mean()), signs_by_repeat(d_ba, PILOT_N),
           float(d_bc.mean()), signs_by_repeat(d_bc, PILOT_N)),
        "",
        "Macro-F1 (15 parts): " + "; ".join(
            "%s=%.4f" % (v, float(df[df.variant == v].f1.mean()))
            for v in VARIANTS),
        "",
        "Formal Holm tests (family of 2, m=50, q=0.25000215050680274, "
        "df=49, full-precision p) are applied ONLY if the gate passes.",
        "",
        "written: %s" % time.strftime("%Y-%m-%d %H:%M:%S"),
    ])
    (MET / "spatial_gate.md").write_text(gate_txt, encoding="utf-8")
    p("[save] vkr_next/metrics/spatial_gate.md: diff=%+.6f -> %s"
      % (diff, "CONTINUE_TO_50" if passed else "STOP_AFTER_PILOT"))
    # ---- fullmask contour + frequencies ----
    write_fullmask_npz(blocks)
    # ---- figure ----
    make_figure(df, rec, pd.DataFrame(sub))
    stage("pilot")
    return df, rec, sub


def full_stage():
    gate_txt = (MET / "spatial_gate.md").read_text(encoding="utf-8")
    assert "CONTINUE_TO_50" in gate_txt, \
        "gate did not pass - the 50-part run must NOT be started"
    blocks = list(range(N_BLOCKS))
    res = run_blocks(blocks)
    df = pd.DataFrame([dict(variant=v, **r) for v in VARIANTS
                       for r in res[v][0]])
    assert len(df) == len(VARIANTS) * N_BLOCKS, len(df)
    df.round(6).to_csv(MET / "spatial_full50.csv", index=False)
    p("[save] vkr_next/metrics/spatial_full50.csv (%d rows)" % len(df))
    write_features_csv(blocks)
    rec = {}
    per_cls = []
    for v in VARIANTS:
        rows = per_class_rows(res[v][1], blocks, "full50")
        for r in rows:
            r["variant"] = v
        per_cls += rows
        rec[v] = {r["class_"]: r["recall_pooled"] for r in rows}
    sub = subgroup_rows(res, blocks, "full50")
    summ = summary_rows(df, rec, "full50")
    append_csv(MET / "spatial_summary.csv", pd.DataFrame(summ), ["scope"])
    append_csv(MET / "spatial_per_class.csv", pd.DataFrame(per_cls),
               ["scope"])
    append_csv(MET / "spatial_by_subgroup.csv", pd.DataFrame(sub),
               ["scope"])
    # ---- formal tests: family of 2, Holm inside, FULL precision ----
    wide = df.pivot(index="split", columns="variant",
                    values="bacc").sort_index()
    assert wide.shape == (N_BLOCKS, len(VARIANTS)), wide.shape
    rows = []
    for va, vb in PAIRS:
        d = wide[va].values - wide[vb].values
        assert len(d) == N_BLOCKS, len(d)
        s2 = float(d.var(ddof=1))
        se = float(np.sqrt((1.0 / N_BLOCKS + Q) * s2))
        dm = float(d.mean())
        t = dm / se
        pv = float(2 * sps.t.sf(abs(t), N_BLOCKS - 1))
        tc = float(sps.t.ppf(0.975, N_BLOCKS - 1))
        rows.append(dict(pair="%s-%s" % (va, vb), m=N_BLOCKS, s2=s2, se=se,
                         t=t, df=N_BLOCKS - 1, p=pv,
                         ci_low=dm - tc * se, ci_high=dm + tc * se,
                         delta=dm, delta_pp=100.0 * dm,
                         signs_10repeats=signs_by_repeat(d, N_BLOCKS)))
    tst = pd.DataFrame(rows)
    tst["p_holm"] = multipletests(tst.p.values, method="holm")[1]
    tst = tst[["pair", "m", "s2", "se", "t", "df", "p", "p_holm",
               "ci_low", "ci_high", "delta", "delta_pp", "signs_10repeats"]]
    assert len(tst) == 2, len(tst)
    assert (tst.p_holm + 1e-15 >= tst.p).all() and (tst.p_holm <= 1).all()
    tst.to_csv(MET / "spatial_tests.csv", index=False)   # FULL precision
    p("[save] vkr_next/metrics/spatial_tests.csv (2 rows, family=%s, "
      "Holm inside 2 tests)" % FAMILY)
    for r in tst.itertuples():
        p("[test] %s: delta=%+.6f (%+.3f pp) SE=%.6f t=%.4f p=%.10e "
          "p_holm=%.10e CI95=[%+.6f, %+.6f] signs: %s"
          % (r.pair, r.delta, r.delta_pp, r.se, r.t, r.p, r.p_holm,
             r.ci_low, r.ci_high, r.signs_10repeats))
    write_fullmask_npz(blocks)
    stage("full")
    return df, tst


# ================================================================ log =======
def log_stage():
    if EXPERIMENT_ID in LOGBOOK.read_text(encoding="utf-8"):
        p("[log] experiment_id=%s already in experiments_log.md - "
          "NOT appending a duplicate" % EXPERIMENT_ID)
        return
    summ = pd.read_csv(MET / "spatial_summary.csv")
    pil = summ[summ.scope == "pilot15"].set_index("variant")
    var_txt = "; ".join(
        "%s bacc=%.4f+-%.4f f1=%.4f recNE=%.3f recMM=%.3f"
        % (v, pil.loc[v, "bacc_mean"], pil.loc[v, "bacc_std"],
           pil.loc[v, "f1_mean"], pil.loc[v, "recall_NE"],
           pil.loc[v, "recall_MM"]) for v in VARIANTS)
    gate_diff = float(pil.iloc[0].gate_bacc_diff)
    gate_pass = str(pil.iloc[0].gate_pass) in ("True", "true", "1")
    gate_txt = ("srabotal (CONTINUE_TO_50), smysl=%+.6f" % gate_diff) \
        if gate_pass else ("ne srabotal (STOP_AFTER_PILOT), smysl=%+.6f" % gate_diff)
    tests_path = MET / "spatial_tests.csv"
    if tests_path.exists():
        tst = pd.read_csv(tests_path)
        test_txt = "; ".join(
            "%s d=%+.6f (%+.3f pp) SE=%.6f t=%.4f p=%.6e p_Holm=%.6e "
            "CI95=[%+.6f, %+.6f] signs %s"
            % (r.pair, r.delta, r.delta_pp, r.se, r.t, r.p, r.p_holm,
               r.ci_low, r.ci_high, r.signs_10repeats)
            for r in tst.itertuples())
        n_blocks = 50
    else:
        test_txt = "net (pilot 15 = descriptive only, gate not passed)"
        n_blocks = 15
    # feature contributions: what each of the two additions gives
    fb0 = load_features(0)
    feat_txt = ("same_frac: mean %.4f (min %.4f max %.4f); center_dist: "
                "mean %.4f (min %.4f max %.4f); shuffled control: same_frac "
                "mean %.4f, center_dist mean %.4f; pairs per mask: min %d "
                "median %d"
                % (np.nanmean(fb0["same"]), np.nanmin(fb0["same"]),
                   np.nanmax(fb0["same"]), np.nanmean(fb0["dist"]),
                   np.nanmin(fb0["dist"]), np.nanmax(fb0["dist"]),
                   np.nanmean(fb0["same_s"]), np.nanmean(fb0["dist_s"]),
                   int(fb0["n_pairs"].min()),
                   int(np.median(fb0["n_pairs"]))))
    # per-class deltas B-A and B-C (pooled recall)
    pc = pd.read_csv(MET / "spatial_per_class.csv")
    pc = pc[pc.scope == ("full50" if n_blocks == 50 else "pilot15")]
    cls_txt = []
    for va, vb in PAIRS:
        ra = pc[pc.variant == va].set_index("class_").recall_pooled
        rb = pc[pc.variant == vb].set_index("class_").recall_pooled
        d = (ra - rb).reindex(T1_ORDER)
        cls_txt.append("%s-%s: %s" % (
            va[:8], vb[:8],
            ", ".join("%s %+.3f" % (c, d[c]) for c in T1_ORDER)))
    cls_joined = " || ".join(cls_txt)
    sub = pd.read_csv(MET / "spatial_by_subgroup.csv")
    sub = sub[(sub.scope == ("full50" if n_blocks == 50 else "pilot15")) &
              (sub.stat == "subgroup") & (sub.variant == "B_spatial")]
    sub_txt = "; ".join("%s/%s n=%d bacc=%.3f%s"
                        % (r.variable, r.group, r.n_patients, r.bacc,
                           " (TZ9.1: 14 pat / 7 classes, not comparable "
                           "with 8-class)"
                           if isinstance(r.note, str) and r.note else "")
                        for r in sub.itertuples())
    sp = pd.read_csv(MET / "spatial_by_subgroup.csv")
    sp = sp[(sp.scope == ("full50" if n_blocks == 50 else "pilot15")) &
            (sp.stat == "spearman")]
    sp_txt = "; ".join("%s %s r=%+.3f p=%.3g"
                       % (r.variant[:8], r.variable, r.spearman_r,
                          r.spearman_p) for r in sp.itertuples())
    entry = f"""
---

### 24.12.2026 - Шаг 8.4: пространственный контроль (расположение спектров)

| Поле | Значение |
|---|---|
| experiment_id | `{EXPERIMENT_ID}` |
| Дата | 24.12.2026 |
| ТЗ | ВКР_ТЗ_волны7-9, раздел 8.4 (строки 149-155): «Дополнительно — проверить расположение спектров…» |
| Скрипт | `normalisation/vkr84_spatial.py` |
| Конфигурация ДО расчётов | `vkr_next/configs/spatial.yaml` (3 равноправных варианта A=частоты полной маски / B=+2 пространственных признака с реальными координатами / C=то же, но метки кластеров перемешаны внутри маски до расчёта соседства, rng seed=42 на маску; оба признака — на уровне пациента, среднее по всем горизонтальным и вертикальным парам; расстояние центров в PC(10)-пространстве; гейт ≥0.005 BAcc; на пилоте 15 частей — описательно, Холм только на 50) |
| Данные (read-only) | маски `FINAL_MASKS_ALL/{{mask_file}}` из npz (>127 + fill holes); координаты/спектры `pixels/{{id}}.npz` при n_total≤5000 (250 пациентов), иначе перечитан `registered_cubes/{{id}}/*_aligned.tif` (151 полоса, uint8) через ту же маску (217 пациентов); словарь `step20b_fix_cache/foldXX.npz` (C64/F64) + `pixel_pool_fix.npz`; PCA(10) пересобрана детерминированно (`PCA(n_components=10, random_state=42)` на train-пикселях пула = fit_fold), центры восстановлены точным рефитом MiniBatchKMeans (обратный проход transform(C64) давал ошибку 4.4e-6 и flip одного near-tie пикселя пула — исправлено ДО результатов пилота) |
| Контроль словаря | на каждой части назначение кластеров по пулу воспроизводит F64[:, :64]: max\\|Δ\\| = {max(float(np.load(CACHE / 'features' / ('fold%02d.npz' % k))['pool_ctrl_maxdiff']) for k in range(PILOT_N)):.2e} (допуск 1e-4) |
| Варианты (mean BAcc ± std, 15 частей) | {var_txt} |
| Гейт ТЗ (ДО запуска 50) | {gate_txt}; критерий: mean(B) − max(mean(A), mean(C)) ≥ 0.005 |
| Парные тесты (bacc, {n_blocks} частей, семейство из 2, Холм внутри, полная точность p) | {test_txt} |
| Что дал каждый из двух признаков | {feat_txt} |
| По классам (T1-порядок, d recall) | {cls_joined} |
| Подгруппы (размер очага / качество регистрации, пороги из YAML) | {sub_txt} |
| Корреляции (Spearman, пациент-level correctness) | {sp_txt} |
| Кэш (возобновляемый, НОВЫЙ каталог) | `results_step1/vkr84_cache/`: `fullmask/*.npz` (контуры+спектры 467), `fullmask_{{X,coords,offsets,shapes}}.npy`, `features/foldXX.npz` (частоты+2 признака×2 на часть) |
| Выходы | `vkr_next/metrics/spatial_{{features,pilot15,summary,tests,by_subgroup,per_class,gate.md,fullmask_freqs.npz}}`, `vkr_next/figures/spatial_pilot.png`, `vkr_next/configs/spatial.yaml` |
| Ограничения | датасет, `itnt_audit/`, `step20b_fix_cache/` — только чтение; лучший вариант постфактум НЕ выбирается — все три равноправны, гейт зафиксирован заранее; группа sat_frac_roi64>5% (14 пациентов, 7 классов) — только пометка, сравнение с 8-классовым напрямую нельзя (для 9.1) |
"""
    with open(LOGBOOK, "a", encoding="utf-8") as f:
        f.write(entry)
    p("[save] experiments_log.md: experiment_id=%s appended (exactly one)"
      % EXPERIMENT_ID)


# ------------------------------------------------------------------ main ----
P_X = P_O = None
if want("cache"):
    cache_stage()
if want("features") or want("pilot") or want("full"):
    zp = np.load(SRC_CACHE / "pixel_pool_fix.npz")     # READ-ONLY
    P_X, P_O = zp["X"], zp["offsets"]
    assert P_X.shape == (450765, 151), P_X.shape
    features_stage()
if want("pilot"):
    pilot_stage()
if want("full"):
    full_stage()
if want("log"):
    log_stage()

p("\n[done] total %.0fs" % (time.time() - t_start))
