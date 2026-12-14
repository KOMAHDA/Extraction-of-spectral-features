# -*- coding: utf-8 -*-
"""Step 20b: Bag of Spectral Words - dictionary size K and reproducibility.

Question (plan step 20b): how does the BoSW patient-level descriptor depend on
the dictionary size K in {16,24,32,48,64}, and is the step20 result reproducible
under different seeds of the pixel subsample and of MiniBatchKMeans?

FIXED DECISIONS (plan "20b. Размер словаря и воспроизводимость"):
  * SAME pipeline logic as step20 (uniformity requirement): deterministic
    <=1000 px/patient subsample (rng seed = 42+pid) + row-wise SNV (the pixel
    pool is REUSED from step20_cache/pixel_pool.npz), PCA(10) fit on the pooled
    TRAIN pixels of the block (random_state=42), MiniBatchKMeans (n_init=10,
    random_state=42+split) fit on train pixels, codebook shared between train
    and test, StandardScaler fit on the outer train only. NOTE: like step20,
    patients with <1000 px contribute zero-padded rows (52/467 patients); this
    is reproduced ON PURPOSE for comparability with step20 and is QUANTIFIED
    in the centroid QC (r of cluster share vs padding deficit) as a limitation.
  * K sweep = {16,24,32,48,64}; two representations: cluster_only (K+3) and
    h2_cluster (250+K+3). RF first on ALL 50 blocks; SVM / XGBoost_balanced
    only for the 3 best K of the RF sweep (descriptive, selected after RF).
  * K=16 is recomputed in the same logic and cross-checked (a) against
    step20_cache/foldXX.npz (features, expected max|diff| = 0) and (b) against
    step20_cache/res_*_K16_*.csv (50-fold RF bacc, expected delta = 0).
  * Recall of MM / DF / SCC recorded per fold for the K-curve.
  * Holm family (confirmatory) = 15 tests: h2_cluster vs H2 control, RF only,
    5 K x 3 metrics -> step20b_tests.csv; cluster_only vs control (15 more)
    is in the same file with family="descriptive_cluster_only".
  * Stability: K=16 and the best K; splits 0..9 (pre-selected full repeats 0
    and 1 of the 5x10 scheme); 3 seed offsets {1000,2000,3000} applied
    SEPARATELY to (a) the pixel-pool subsample seed (42+pid -> 42+off+pid) and
    (b) the KMeans seed (42+split -> 42+off+split); codebooks aligned with the
    Hungarian algorithm before comparing shares; per-column Pearson r of the
    467 patient descriptors + delta bacc (RF) -> step20b_stability.csv.
  * Centroid QC: inverse-PCA projection of the split-0 codebook of EVERY K;
    per-cluster mean share, fraction of patients with f_k~0 and f_k~1,
    prominence / spectral std / r(wl), correlation of the share with the
    zero-padding deficit (1000-count)/1000 (padding-artifact detector), plus
    per-K dead/flat/dominant counts and patient-level "constant spectra"
    (low std of the mean SNV spectrum) -> step20b_centroid_qc.csv + .png.
  * K-curves: bacc, macro-F1, recall MM/DF/SCC (RF), time and RAM vs K
    -> step20b_k_curve.png (+ time / RAM columns in step20b_summary.csv).
  * Binary tasks (step15c protocol: blocks restricted to the task subset,
    scaler AND codebook fit on the restricted train only): best K of the RF
    sweep, SVM, feature sets h2 / bosw / h2_bosw, metrics AUC, AP (pr_auc),
    bacc -> step20b_binary_folds.csv, step20b_binary_summary.csv.
  * Stop rule (plan): if quality stabilises or falls as K grows, the sweep is
    stopped (no K>64, no PCA/pool extension grid); verdict computed from the
    RF K-curve, printed and written into experiments_log.md.

Cache (restart-safe):
  results_step1/step20_cache/pixel_pool*.npz  REUSED read-only (never rebuilt)
  results_step1/step20b_cache/foldXX.npz      F/C/S for K in K_LIST (split XX)
  results_step1/step20b_cache/fres_*.csv      50-fold metrics per configuration
  results_step1/step20b_cache/stab_*.npz      stability features per condition
  results_step1/step20b_cache/binres_*.csv    binary per (task, feature_set)
  results_step1/step20b_cache/bin_MM_vs_NE_fXX.npz  subset codebook descriptors

Run from normalisation/:
  ..\\venv\\Scripts\\python.exe -u step20b_k_sweep.py [--splits 0:50] [--no-final]
Prints are ASCII-only.

Outputs (results_step1/): step20b_folds.csv, step20b_summary.csv,
step20b_tests.csv, step20b_stability.csv, step20b_centroid_qc.csv,
step20b_centroid_qc.png, step20b_k_curve.png, step20b_binary_folds.csv,
step20b_binary_summary.csv + one entry appended to experiments_log.md
(experiment_id=step20b).
"""
import argparse
import ctypes
import gc
import time
import warnings
from ctypes import wintypes

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, average_precision_score,
                             balanced_accuracy_score, f1_score,
                             roc_auc_score)
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight
from statsmodels.stats.multitest import multipletests
from xgboost import XGBClassifier

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import step1_protocol as s1

warnings.filterwarnings("ignore")

ap = argparse.ArgumentParser()
ap.add_argument("--splits", default="0:50")
ap.add_argument("--no-final", action="store_true")
a = ap.parse_args()
S0, S1 = map(int, a.splits.split(":"))
FULL = (S0, S1) == (0, 50) and not a.no_final

OUT = s1.RESULTS_DIR
POOL_DIR = OUT / "step20_cache"          # step20 pixel pools: REUSED read-only
CACHE = OUT / "step20b_cache"            # new cache of this step
LOG = OUT.parent.parent / "experiments_log.md"
SEED = s1.SEED
N_COMP = 10                              # PCA components (fixed, plan)
PIX_MAX = 1000                           # pixels per patient (fixed, plan)
K_LIST = (16, 24, 32, 48, 64)
METRICS = ("acc", "bacc", "f1")
RECALL_CLASSES = ("MM", "DF", "SCC")
STAB_OFFS = (1000, 2000, 3000)           # 3 seeds for each of pool / KMeans
STAB_SPLITS = tuple(range(10))           # repeats 0 and 1 (blocks 0-4, 5-9)
REF_BACC_RF_H2 = 0.3343                  # step15a_folds.csv reference
TOP_N_K = 3                              # K kept for SVM / XGBoost


def p(msg):
    print(str(msg).encode("ascii", "replace").decode("ascii"), flush=True)


# ------------------------------------------------------------- RAM probe ----
class _PMC(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t)]


_k32 = ctypes.windll.kernel32
_psapi = ctypes.windll.psapi
_psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE,
                                        ctypes.POINTER(_PMC), wintypes.DWORD]
_psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
_k32.GetCurrentProcess.argtypes = []
_k32.GetCurrentProcess.restype = wintypes.HANDLE


def mem_mb():
    """(working set MB, peak working set MB) of this process, Windows."""
    c = _PMC()
    c.cb = ctypes.sizeof(_PMC)
    if not _psapi.GetProcessMemoryInfo(_k32.GetCurrentProcess(),
                                       ctypes.byref(c), c.cb):
        return float("nan"), float("nan")
    return c.WorkingSetSize / 1e6, c.PeakWorkingSetSize / 1e6


def snv(S):
    return (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-12)


def make_models():
    """Protocol models of step20 with n_jobs=4 (perf rule of step 15+)."""
    return {
        "SVM": (lambda: SVC(kernel="rbf", C=1.0, gamma="scale",
                            class_weight="balanced", random_state=SEED), False),
        "RF": (lambda: RandomForestClassifier(
            n_estimators=200, class_weight="balanced",
            random_state=SEED, n_jobs=4), False),
        "XGBoost_balanced": (lambda: XGBClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=5,
            subsample=0.8, colsample_bytree=0.8, objective="multi:softprob",
            eval_metric="mlogloss", random_state=SEED, n_jobs=4), True),
    }


# ---------------------------------------------------------------- data ------
t_start = time.time()
_t_stage = [t_start]


def stage(msg):
    now = time.time()
    p("[t+%.0fs, stage %.0fs] %s" % (now - t_start, now - _t_stage[0], msg))
    _t_stage[0] = now


CACHE.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)

ids, X, y, le = s1.load_all()
assert len(ids) == 467 and len(set(ids)) == 467, len(ids)
classes = list(le.classes_)
CLS_IDX = {c: i for i, c in enumerate(classes)}
assert all(c in CLS_IDX for c in RECALL_CLASSES), classes

hdr = pd.read_csv(s1.FEATURES_DIR / s1.DATASETS["Med+ABCD"],
                  sep=s1.CSV_SEP, nrows=0).columns
n_spec = sum(c.startswith("wl_") for c in hdr)
abcd = X["Med+ABCD"][:, n_spec:]
z13 = np.load(OUT / "step13_features.npz")
tmed, disp = z13["tmed"], z13["disp"]
H2 = np.hstack([snv(tmed), abcd, disp]).astype(np.float64)
assert H2.shape == (467, 250), H2.shape
p("[data] ids=%d H2=%s classes=%s" % (len(ids), H2.shape, classes))

PIX = OUT.parent / "pixels"
z0 = np.load(PIX / ("%s.npz" % ids[0]))
WL = z0["wl"].astype(float)
assert WL.shape == (151,), WL.shape
p("[data] wavelength grid %.0f..%.0f nm step %.0f"
  % (WL[0], WL[-1], WL[1] - WL[0]))

splits = s1.get_splits(y, OUT / "splits.json")
assert len(splits) == 50
n_train = float(np.mean([len(tr) for tr, _ in splits]))
n_test = float(np.mean([len(te) for _, te in splits]))
p("[data] 50 splits, mean train=%.1f test=%.1f" % (n_train, n_test))

# --------------------------------------------------------- pixel pool -------
def build_pool(seed_base, cache_name):
    """Deterministic <=1000 px/patient subsample, row-wise SNV, float32.
    Identical to step20.build_pool; pools live in step20_cache (REUSED)."""
    path = POOL_DIR / cache_name
    if path.exists():
        z = np.load(path)
        p("[pool] loaded %s %s (%.0f MB)"
          % (path.name, z["X"].shape, z["X"].nbytes / 1e6))
        return z["X"], z["counts"]
    Xp = np.zeros((len(ids), PIX_MAX, n_spec), dtype=np.float32)
    counts_arr = np.zeros(len(ids), dtype=np.int32)
    for i, pid in enumerate(ids):
        zz = np.load(PIX / ("%s.npz" % pid))
        S = zz["spectra"]
        assert S.ndim == 2 and S.shape[1] == n_spec, (pid, S.shape)
        n = S.shape[0]
        assert n > 0, pid
        if n <= PIX_MAX:
            idx = np.arange(n)
        else:
            rng = np.random.default_rng(seed_base + int(pid))
            idx = np.sort(rng.choice(n, PIX_MAX, replace=False))
        Sp = snv(S[idx].astype(np.float32))
        Xp[i, :len(idx)] = Sp
        counts_arr[i] = len(idx)
        if i % 100 == 0:
            p("[pool] %d/%d seed_base=%d" % (i, len(ids), seed_base))
    np.savez(path, X=Xp, counts=counts_arr)
    p("[pool] saved %s: mean px/patient=%.0f min=%d max=%d"
      % (path.name, counts_arr.mean(), counts_arr.min(), counts_arr.max()))
    return Xp, counts_arr


pool, counts = build_pool(SEED, "pixel_pool.npz")
n_pad_pat = int((counts < PIX_MAX).sum())
p("[pool] zero-padding affects %d/%d patients (mean deficit %.0f px)"
  % (n_pad_pat, len(ids),
     float(np.mean(PIX_MAX - counts[counts < PIX_MAX])) if n_pad_pat else 0.0))


# ------------------------------------------------ per-fold BoSW features ----
def fit_fold(train_idx, pool_arr, cnt_arr, Ks, km_seed):
    """step20 logic exactly: PCA(10) on pooled train pixels (zero-padded rows
    included, for comparability with step20), MiniBatchKMeans per K,
    patient descriptors (fractions + entropy + median + p90 distances).
    Returns {K: (F 467x(K+3), C_inv Kx151, mean_share K)}."""
    Xtr = np.vstack([pool_arr[i] for i in train_idx])
    pca = PCA(n_components=N_COMP, random_state=SEED).fit(Xtr)
    Ztr = pca.transform(Xtr)
    Zpat = [pca.transform(pool_arr[i]) for i in range(len(pool_arr))]
    res = {}
    for K in Ks:
        km = MiniBatchKMeans(n_clusters=K, random_state=km_seed, n_init=10)
        km.fit(Ztr)
        C = km.cluster_centers_
        C_inv = pca.inverse_transform(C)
        F = np.empty((len(pool_arr), K + 3), dtype=np.float64)
        share = np.zeros(K, dtype=np.float64)
        for i, Z in enumerate(Zpat):
            d2 = ((Z[:, None, :] - C[None, :, :]) ** 2).sum(-1)
            lab = d2.argmin(1)
            d = np.sqrt(d2[np.arange(len(lab)), lab])
            f = np.bincount(lab, minlength=K).astype(float) / len(lab)
            nz = f > 0
            ent = float(-(f[nz] * np.log(f[nz])).sum())   # 0*ln0 = 0
            F[i] = np.concatenate([f, [ent, np.median(d),
                                       np.percentile(d, 90)]])
            share += f
        res[K] = (F, C_inv, share / len(pool_arr))
    return res


FOLD_CACHE = {}
K16_VERIFY = {"max_diff": 0.0, "n_checked": 0}


def get_fold(split):
    """Patient features + inverse centroids of a split (cache step20b_cache).
    On first computation K=16 is verified against step20_cache/foldXX.npz."""
    if split in FOLD_CACHE:
        return FOLD_CACHE[split]
    path = CACHE / ("fold%02d.npz" % split)
    if path.exists():
        z = np.load(path)
        res = {K: (z["F%d" % K], z["C%d" % K], z["S%d" % K]) for K in K_LIST}
        p("[fold %02d] features loaded from cache" % split)
    else:
        t0 = time.time()
        tr, _ = splits[split]
        res = fit_fold(tr, pool, counts, K_LIST, SEED + split)
        np.savez(path,
                 **{"F%d" % K: res[K][0] for K in K_LIST},
                 **{"C%d" % K: res[K][1] for K in K_LIST},
                 **{"S%d" % K: res[K][2] for K in K_LIST})
        p("[fold %02d] PCA+KMeans K=%s done in %.0fs"
          % (split, ",".join(str(k) for k in K_LIST), time.time() - t0))
        # cross-check vs step20 (reproducibility requirement)
        old = POOL_DIR / ("fold%02d.npz" % split)
        if old.exists():
            zo = np.load(old)
            d_ = max(float(np.abs(res[16][0] - zo["F16"]).max()),
                     float(np.abs(res[16][1] - zo["C16"]).max()),
                     float(np.abs(res[16][2] - zo["S16"]).max()))
            K16_VERIFY["max_diff"] = max(K16_VERIFY["max_diff"], d_)
            K16_VERIFY["n_checked"] += 1
            p("[verify] split %02d K16 features vs step20: max|diff|=%.3g"
              % (split, d_))
    FOLD_CACHE[split] = res
    return res


def matrix_for(variant, K, split):
    if variant == "control":
        return H2
    F = get_fold(split)[K][0]
    return F if variant == "cluster_only" else np.hstack([H2, F])


# ------------------------------------------------------ classification -----
def run_config(variant, K, model):
    """Requested block range of one configuration (scaler + model, train only)."""
    mk, weighted = make_models()[model]
    rows = []
    ws0, _ = mem_mb()
    for k in range(S0, S1):
        M = matrix_for(variant, K, k)
        tr, te = splits[k]
        t0 = time.perf_counter()
        sc = StandardScaler().fit(M[tr])            # scaler fit on train only
        kw = {"sample_weight": compute_sample_weight("balanced", y[tr])} \
            if weighted else {}
        pred = mk().fit(sc.transform(M[tr]), y[tr], **kw).predict(
            sc.transform(M[te]))
        dt = time.perf_counter() - t0
        r = dict(split=k,
                 acc=accuracy_score(y[te], pred),
                 bacc=balanced_accuracy_score(y[te], pred),
                 f1=f1_score(y[te], pred, average="macro", zero_division=0),
                 fit_time_s=dt)
        for c in RECALL_CLASSES:
            idx = CLS_IDX[c]
            m = y[te] == idx
            r["recall_" + c] = float((pred[m] == idx).mean()) if m.any() \
                else np.nan
        rows.append(r)
    ws1, pk = mem_mb()
    return rows, max(ws0, ws1), pk


def fres_file(variant, K, model):
    tag = "control" if variant == "control" else "%s_K%d" % (variant, K)
    return CACHE / ("fres_%s_%s.csv" % (tag, model))


def get_config(variant, K, model):
    """Cached 50-fold metrics of one configuration (+ RAM counters)."""
    fp = fres_file(variant, K, model)
    if FULL and fp.exists():
        df = pd.read_csv(fp)
        if len(df) == S1 - S0:
            ws, pk = mem_mb()
            p("[clf] cached %s/K%d/%s: %d folds" % (variant, K, model, len(df)))
            return df, ws, pk
    t0 = time.time()
    rows, ws, pk = run_config(variant, K, model)
    df = pd.DataFrame(rows)
    if FULL:
        df.to_csv(fp, index=False)
    p("[clf] %s/K%d/%s: bacc=%.4f f1=%.4f (%.0fs, ws=%.0f MB)"
      % (variant, K, model, df.bacc.mean(), df.f1.mean(),
         time.time() - t0, ws))
    return df, ws, pk


# ==================================================================== main ==
models = make_models()
RAM = {}          # (variant, K, model) -> (ws_mb, peak_mb)

# ---- stage A: control + RF sweep over all K (both representations) --------
cfg_rf = [("control", 0)] + [(v, K) for v in ("cluster_only", "h2_cluster")
                             for K in K_LIST]
fold_rows = []
for variant, K in cfg_rf:
    df, ws, pk = get_config(variant, K, "RF")
    RAM[(variant, K, "RF")] = (ws, pk)
    fold_rows += [dict(variant=variant, K=K, model="RF", **r)
                  for r in df.to_dict("records")]
stage("RF sweep: control + %d configs x %d blocks"
      % (len(cfg_rf) - 1, S1 - S0))

rf = pd.DataFrame(fold_rows)
rf_h2 = rf[rf.variant == "h2_cluster"].groupby("K").bacc.mean()
TOP_K = [int(k) for k in rf_h2.sort_values(ascending=False).index[:TOP_N_K]]
BEST_K = int(rf_h2.idxmax())
p("[select] RF h2_cluster bacc by K: %s"
  % {int(k): round(float(v), 4) for k, v in rf_h2.sort_index().items()})
p("[select] best K=%d, top-%d for SVM/XGB: %s" % (BEST_K, TOP_N_K, TOP_K))

# cross-check K=16 vs step20 results (reproducibility requirement)
k16_ver = []
for variant in ("cluster_only", "h2_cluster"):
    old = POOL_DIR / ("res_%s_K16_RF.csv" % variant)
    if old.exists():
        ref = pd.read_csv(old).bacc.mean()
        mine = rf[(rf.variant == variant) & (rf.K == 16)].bacc.mean()
        k16_ver.append("%s %+.4f" % (variant, mine - ref))
        p("[verify] K16 RF %s: step20b=%.4f step20=%.4f delta=%+.4f"
          % (variant, mine, ref, mine - ref))
K16_DELTA_TXT = "; ".join(k16_ver) if k16_ver else "step20 files not found"

# ---- stage B: SVM / XGBoost for the top-K only (descriptive) --------------
cfg_other = [("control", 0)] + [(v, K) for v in ("cluster_only", "h2_cluster")
                                for K in TOP_K]
for variant, K in cfg_other:
    for model in ("SVM", "XGBoost_balanced"):
        df, ws, pk = get_config(variant, K, model)
        RAM[(variant, K, model)] = (ws, pk)
        fold_rows += [dict(variant=variant, K=K, model=model, **r)
                      for r in df.to_dict("records")]
stage("SVM/XGBoost for top-%d K: %d configs" % (TOP_N_K, len(cfg_other) * 2))

folds = pd.DataFrame(fold_rows)
n_expect = (len(cfg_rf) + len(cfg_other) * 2) * (S1 - S0)
assert len(folds) == n_expect, (len(folds), n_expect)
p("[clf] total %d fold rows" % len(folds))

ctrl_rf = folds[(folds.variant == "control") & (folds.model == "RF")]
if len(ctrl_rf) == 50:
    p("[check] control RF+H2 bacc=%.4f (reference %.4f, delta %+.4f)"
      % (ctrl_rf.bacc.mean(), REF_BACC_RF_H2,
         ctrl_rf.bacc.mean() - REF_BACC_RF_H2))

if not FULL:
    p("[smoke] splits %d:%d done, no result files written (%.0fs)"
      % (S0, S1, time.time() - t_start))
    raise SystemExit(0)

FOLD_COLS = ["variant", "K", "model", "split", "acc", "bacc", "f1",
             "recall_MM", "recall_DF", "recall_SCC", "fit_time_s"]
folds[FOLD_COLS].round(6).to_csv(OUT / "step20b_folds.csv", index=False)
p("[save] step20b_folds.csv (%d rows)" % len(folds))
stage("folds csv")

# ---------------------------------------------------------- summary ---------
ctrl = folds[folds.variant == "control"].groupby("model")[list(METRICS)].mean()
summ_rows = []
for (variant, K, model), g in folds.groupby(["variant", "K", "model"],
                                             sort=False):
    row = dict(variant=variant, K=int(K), model=model, n_blocks=len(g))
    for met in list(METRICS) + ["recall_MM", "recall_DF", "recall_SCC"]:
        row[met + "_mean"] = g[met].mean()
        row[met + "_std"] = g[met].std(ddof=1)
    row["d_bacc_vs_control"] = g.bacc.mean() - ctrl.loc[model, "bacc"]
    row["time_total_s"] = float(g.fit_time_s.sum())
    row["time_per_block_s"] = float(g.fit_time_s.mean())
    if variant == "control":
        ncols = 250
    elif variant == "cluster_only":
        ncols = K + 3
    else:
        ncols = 250 + K + 3
    row["feat_mb"] = round(467 * ncols * 8 / 1e6, 3)
    ws, pk = RAM.get((variant, K, model), (np.nan, np.nan))
    row["ram_ws_mb"] = ws
    row["ram_peak_mb"] = pk
    summ_rows.append(row)
summ = pd.DataFrame(summ_rows)
summ.round(4).to_csv(OUT / "step20b_summary.csv", index=False)
p("\n[summary] mean over %d blocks" % (S1 - S0))
p(summ.round(4).to_string(index=False))
stage("summary csv")

# ------------------------------------------------------------ tests ---------
def make_tests(variant, family):
    rows = []
    gc_ = folds[(folds.variant == "control") &
                (folds.model == "RF")].sort_values("split")
    assert len(gc_) == S1 - S0, len(gc_)
    for K in K_LIST:
        gv = folds[(folds.variant == variant) & (folds.K == K) &
                   (folds.model == "RF")].sort_values("split")
        assert len(gv) == S1 - S0, (variant, K, len(gv))
        assert (gv.split.values == gc_.split.values).all()
        for met in METRICS:
            dm, tt, pv = s1.corrected_ttest(gv[met].values, gc_[met].values,
                                            n_train, n_test)
            rows.append(dict(variant=variant, K=int(K), model="RF", metric=met,
                             delta=dm, t_stat=tt, p=pv, family=family))
    df = pd.DataFrame(rows)
    df["p_holm"] = multipletests(df.p, method="holm")[1]
    return df


tests_main = make_tests("h2_cluster", "step20b_h2cluster_vs_h2_15")
tests_desc = make_tests("cluster_only", "descriptive_cluster_only")
tests = pd.concat([tests_main, tests_desc], ignore_index=True)
assert len(tests_main) == 15 and len(tests_desc) == 15, len(tests)
tests.round(6).to_csv(OUT / "step20b_tests.csv", index=False)
n_sig = int((tests_main.p_holm < 0.05).sum())
p("\n[tests] Holm family 'step20b_h2cluster_vs_h2_15': %d/15 significant "
  "(p_holm<0.05); cluster_only = separate descriptive family (15)" % n_sig)
cols = ["variant", "K", "model", "metric", "delta", "t_stat", "p", "p_holm",
        "family"]
p(tests.sort_values("p_holm")[cols].round(4).to_string(index=False))
stage("tests csv")

# --------------------------------------------------------- stability --------
STAB_KS = tuple(sorted({16, BEST_K}))
p("\n[stability] K=%s, splits %s (repeats 0 and 1), seeds %s, "
  "pool and KMeans varied separately"
  % (STAB_KS, STAB_SPLITS, STAB_OFFS))


def stab_features(split, cond, off, pool_arr, cnt_arr):
    """Descriptors of one (condition, seed, split); cached, restart-safe."""
    path = CACHE / ("stab_%s_s%d_f%02d.npz" % (cond, SEED + off, split))
    if path.exists():
        z = np.load(path)
        if all(("F%d" % K) in z and ("C%d" % K) in z for K in STAB_KS):
            p("[stab] %s s%d split %02d loaded from cache"
              % (cond, SEED + off, split))
            return {K: (z["F%d" % K], z["C%d" % K]) for K in STAB_KS}
    t0 = time.time()
    km_seed = SEED + split if cond == "pool" else SEED + off + split
    res = fit_fold(splits[split][0], pool_arr, cnt_arr, STAB_KS, km_seed)
    out = {}
    for K in STAB_KS:
        F, C_inv, _ = res[K]
        out["F%d" % K] = F
        out["C%d" % K] = C_inv
    np.savez(path, **out)
    p("[stab] %s s%d split %02d fit in %.0fs"
      % (cond, SEED + off, split, time.time() - t0))
    del res
    gc.collect()
    return {K: (out["F%d" % K], out["C%d" % K]) for K in STAB_KS}


stab_rows = []
for cond in ("pool", "km"):
    for off in STAB_OFFS:
        if cond == "pool":
            pool_alt, cnt_alt = build_pool(SEED + off,
                                           "pixel_pool_s%d.npz" % (SEED + off))
            pa, ca = pool_alt, cnt_alt
        else:
            pa, ca = pool, counts
        for split in STAB_SPLITS:
            FB = stab_features(split, cond, off, pa, ca)
            FA = get_fold(split)
            for K in STAB_KS:
                F_A, C_A, _ = FA[K]
                F_B, C_B = FB[K]
                # Hungarian alignment of codebook B to codebook A
                cost = np.linalg.norm(C_A[:, None, :] - C_B[None, :, :],
                                      axis=2)
                row_i, col_i = linear_sum_assignment(cost)
                assert (row_i == np.arange(K)).all(), row_i
                F_B_ord = F_B.copy()
                F_B_ord[:, :K] = F_B[:, col_i]
                rs = [float(np.corrcoef(F_A[:, c], F_B_ord[:, c])[0, 1])
                      for c in range(K + 3)]
                for variant in ("cluster_only", "h2_cluster"):
                    bacc = {}
                    for tag, F in (("A", F_A), ("B", F_B_ord)):
                        M = F if variant == "cluster_only" \
                            else np.hstack([H2, F])
                        tr, te = splits[split]
                        sc = StandardScaler().fit(M[tr])
                        pred = models["RF"][0]().fit(
                            sc.transform(M[tr]), y[tr]).predict(
                            sc.transform(M[te]))
                        bacc[tag] = (accuracy_score(y[te], pred),
                                     balanced_accuracy_score(y[te], pred),
                                     f1_score(y[te], pred, average="macro",
                                              zero_division=0))
                    stab_rows.append(dict(
                        condition=cond, seed_offset=off, split=split, K=K,
                        variant=variant, model="RF",
                        pool_seed_A=SEED,
                        pool_seed_B=(SEED + off if cond == "pool" else SEED),
                        km_seed_A=SEED + split,
                        km_seed_B=(SEED + off + split if cond == "km"
                                   else SEED + split),
                        acc_A=bacc["A"][0], acc_B=bacc["B"][0],
                        bacc_A=bacc["A"][1], bacc_B=bacc["B"][1],
                        delta_bacc=bacc["B"][1] - bacc["A"][1],
                        f1_A=bacc["A"][2], f1_B=bacc["B"][2],
                        feat_r_mean=float(np.mean(rs)),
                        feat_r_median=float(np.median(rs)),
                        feat_r_min=float(np.min(rs)),
                        centroid_match_dist_mean=float(
                            cost[row_i, col_i].mean())))
        p("[stab] condition=%s seed offset %d done (%d rows so far)"
          % (cond, off, len(stab_rows)))
        if cond == "pool":
            del pool_alt, cnt_alt, pa, ca
            gc.collect()

stab = pd.DataFrame(stab_rows)
assert len(stab) == 2 * len(STAB_OFFS) * len(STAB_SPLITS) * len(STAB_KS) * 2, \
    len(stab)
stab.round(6).to_csv(OUT / "step20b_stability.csv", index=False)
p("\n[stability] %d rows -> step20b_stability.csv" % len(stab))
agg = stab.groupby(["condition", "seed_offset", "K", "variant"]).agg(
    delta_bacc_mean=("delta_bacc", "mean"),
    delta_bacc_std=("delta_bacc", "std"),
    feat_r_mean=("feat_r_mean", "mean"),
    feat_r_min=("feat_r_min", "min")).round(4)
p(agg.to_string())
STAB_POOL_TXT = ", ".join(
    "K%d=%+.4f" % (k, v) for k, v in
    stab[stab.condition == "pool"].groupby("K").delta_bacc.mean().items())
STAB_KM_TXT = ", ".join(
    "K%d=%+.4f" % (k, v) for k, v in
    stab[stab.condition == "km"].groupby("K").delta_bacc.mean().items())
stage("stability")

# ------------------------------------------------- centroid QC -------------
def centroid_flags(c, prom_ref):
    prom = float(c.max() - c.min())
    std = float(c.std())
    r = float(np.corrcoef(WL, c)[0, 1])
    imax, imin = int(c.argmax()), int(c.argmin())
    flat = bool(prom < 0.2 or std < 0.1)          # near-constant spectrum
    if r > 0.6:
        shape = "slope_up"
    elif r < -0.6:
        shape = "slope_down"
    elif 0 < imax < len(c) - 1 and prom >= 1.0 and \
            (c[imax] - max(c[0], c[-1])) >= 0.4 * prom:
        shape = "peak_%dnm" % int(WL[imax])
    else:
        shape = "plateau"
    return dict(prominence=prom, prom_ratio=prom / max(prom_ref, 1e-12),
                centroid_std=std, r_vs_wl=r, argmax_nm=int(WL[imax]),
                argmin_nm=int(WL[imin]), shape=shape, flat=flat)


pad_deficit = (PIX_MAX - counts).astype(float) / PIX_MAX   # 0 for full masks
qc_rows = []
qc_k_rows = []
for K in K_LIST:
    F, C_inv, S = get_fold(0)[K]
    prom_ref = float(np.ptp(C_inv, axis=1).max())
    n_dead = n_flat = n_dom = 0
    for j in range(K):
        f = F[:, j]
        fl = centroid_flags(C_inv[j], prom_ref)
        dead = bool(S[j] < 0.0005 or (f < 0.001).mean() > 0.99)
        dom = bool(S[j] > 0.90 or (f > 0.99).mean() > 0.50)
        r_pad = float(np.corrcoef(f, pad_deficit)[0, 1]) \
            if pad_deficit.std() > 0 else np.nan
        n_dead += int(dead)
        n_flat += int(fl["flat"])
        n_dom += int(dom)
        qc_rows.append(dict(
            scope="cluster", K=K, cluster=j, share_mean=round(float(S[j]), 4),
            frac_patients_zero=round(float((f < 0.001).mean()), 4),
            frac_patients_one=round(float((f > 0.99).mean()), 4),
            prominence=round(fl["prominence"], 3),
            prom_ratio=round(fl["prom_ratio"], 3),
            centroid_std=round(fl["centroid_std"], 3),
            r_vs_wl=round(fl["r_vs_wl"], 3), argmax_nm=fl["argmax_nm"],
            shape=fl["shape"], dead=dead, flat=fl["flat"], dominant=dom,
            r_share_vs_paddeficit=round(r_pad, 3) if r_pad == r_pad else np.nan,
            patients_single_cluster=np.nan, note=""))
    # per-K aggregates
    single = float((F[:, :K].max(axis=1) > 0.95).mean())
    pad_rs = [r["r_share_vs_paddeficit"] for r in qc_rows
              if r["scope"] == "cluster" and r["K"] == K]
    qc_k_rows.append(dict(
        scope="k_summary", K=K, cluster=np.nan, share_mean=np.nan,
        frac_patients_zero=np.nan, frac_patients_one=np.nan,
        prominence=np.nan, prom_ratio=np.nan, centroid_std=np.nan,
        r_vs_wl=np.nan, argmax_nm=np.nan, shape="", dead=n_dead, flat=n_flat,
        dominant=n_dom, r_share_vs_paddeficit=np.nan,
        patients_single_cluster=round(single, 4),
        note="n_dead=%d n_flat=%d n_dominant=%d max_pad_r=%.3f"
             % (n_dead, n_flat, n_dom,
                float(np.nanmax(np.asarray(pad_rs, dtype=float))))))

# patient-level "constant spectra" QC (mean SNV spectrum over real pixels)
mstd = np.array([pool[i, :counts[i]].mean(0).std() for i in range(len(ids))])
qc_rows.append(dict(
    scope="patient", K=np.nan, cluster=np.nan, share_mean=np.nan,
    frac_patients_zero=np.nan, frac_patients_one=np.nan, prominence=np.nan,
    prom_ratio=np.nan, centroid_std=np.nan, r_vs_wl=np.nan, argmax_nm=np.nan,
    shape="", dead=False, flat=False, dominant=False,
    r_share_vs_paddeficit=np.nan, patients_single_cluster=np.nan,
    note="mean-spectrum std across wl: p01=%.3f p05=%.3f median=%.3f; "
         "frac(std<0.1)=%.4f frac(std<0.3)=%.4f; padded patients=%d/%d"
         % (float(np.percentile(mstd, 1)), float(np.percentile(mstd, 5)),
            float(np.median(mstd)), float((mstd < 0.1).mean()),
            float((mstd < 0.3).mean()), n_pad_pat, len(ids))))

qc = pd.DataFrame(qc_rows + qc_k_rows)
qc.round(6).to_csv(OUT / "step20b_centroid_qc.csv", index=False)
p("\n[qc] step20b_centroid_qc.csv: %d cluster rows + %d k_summary + 1 patient"
  % (len(qc_rows) - 1, len(qc_k_rows)))
p(qc[qc.scope == "k_summary"][
    ["K", "dead", "flat", "dominant", "patients_single_cluster",
     "note"]].to_string(index=False))
p("[qc] patient: " + str(qc[qc.scope == "patient"].note.iloc[0]))
QC_TXT = "; ".join("K%d: dead=%d flat=%d dom=%d single=%.2f"
                   % (r["K"], r["dead"], r["flat"], r["dominant"],
                      r["patients_single_cluster"]) for r in qc_k_rows)
QC_PAD_TXT = "%.3f" % float(np.nanmax(np.asarray(
    [r["r_share_vs_paddeficit"] for r in qc_rows
     if r["scope"] == "cluster"], dtype=float)))

# QC figure: inverse-PCA centroids per K (split 0), degenerate in red
fig, axes = plt.subplots(3, 2, figsize=(12, 12))
axes = axes.ravel()
for ax_i, K in enumerate(K_LIST):
    ax = axes[ax_i]
    F, C_inv, S = get_fold(0)[K]
    prom_ref = float(np.ptp(C_inv, axis=1).max())
    n_bad = 0
    for j in range(K):
        fl = centroid_flags(C_inv[j], prom_ref)
        bad = fl["flat"] or S[j] < 0.0005
        n_bad += int(bad)
        ax.plot(WL, C_inv[j], lw=2.4 if bad else 1.3,
                color="red" if bad else "steelblue",
                alpha=1.0 if bad else 0.55,
                ls="--" if bad else "-")
    ax.set_title("K=%d (split 0): flat/dead=%d" % (K, n_bad), fontsize=10)
    ax.set_xlabel("wavelength, nm")
    ax.grid(alpha=0.3)
# sixth panel: degenerate counts per K
ax = axes[5]
ks = [str(r["K"]) for r in qc_k_rows]
ax.bar(ks, [r["dead"] for r in qc_k_rows], color="red", alpha=0.7,
       label="dead (share~0)")
ax.bar(ks, [r["flat"] for r in qc_k_rows],
       bottom=[r["dead"] for r in qc_k_rows], color="orange", alpha=0.7,
       label="flat/constant centroid")
ax.bar(ks, [r["dominant"] for r in qc_k_rows],
       bottom=[r["dead"] + r["flat"] for r in qc_k_rows], color="gray",
       alpha=0.7, label="dominant (share~1)")
ax.set_xlabel("K")
ax.set_ylabel("number of clusters")
ax.set_title("degenerate centroids by K", fontsize=10)
ax.legend(fontsize=8)
ax.grid(alpha=0.3, axis="y")
fig.suptitle("Step 20b: centroid QC, inverse-PCA (SNV space), split 0",
             fontsize=12)
fig.tight_layout()
fig.savefig(OUT / "step20b_centroid_qc.png", dpi=150)
plt.close(fig)
p("[save] step20b_centroid_qc.png")
stage("centroid qc")

# ------------------------------------------------------ K-curve figure ------
rf_sum = summ[(summ.variant.isin(["cluster_only", "h2_cluster"])) &
              (summ.model == "RF")]
ctrl_row = summ[(summ.variant == "control") & (summ.model == "RF")].iloc[0]
fig, axes = plt.subplots(2, 2, figsize=(11, 8))
ax = axes[0, 0]
for v, col in (("h2_cluster", "tab:blue"), ("cluster_only", "tab:green")):
    g = rf_sum[rf_sum.variant == v].sort_values("K")
    ax.errorbar(g.K, g.bacc_mean, yerr=g.bacc_std, marker="o", color=col,
                capsize=3, label=v)
ax.axhline(ctrl_row.bacc_mean, color="gray", ls="--",
           label="H2 control RF=%.4f" % ctrl_row.bacc_mean)
ax.set_xlabel("K")
ax.set_ylabel("bacc (mean over 50 blocks, +/- sd)")
ax.set_title("RF: balanced accuracy vs K", fontsize=10)
ax.grid(alpha=0.3)
ax.legend(fontsize=8)

ax = axes[0, 1]
for v, col in (("h2_cluster", "tab:blue"), ("cluster_only", "tab:green")):
    g = rf_sum[rf_sum.variant == v].sort_values("K")
    ax.errorbar(g.K, g.f1_mean, yerr=g.f1_std, marker="s", color=col,
                capsize=3, label=v)
ax.axhline(ctrl_row.f1_mean, color="gray", ls="--",
           label="H2 control RF=%.4f" % ctrl_row.f1_mean)
ax.set_xlabel("K")
ax.set_ylabel("macro-F1 (mean +/- sd)")
ax.set_title("RF: macro-F1 vs K", fontsize=10)
ax.grid(alpha=0.3)
ax.legend(fontsize=8)

ax = axes[1, 0]
g = rf_sum[rf_sum.variant == "h2_cluster"].sort_values("K")
g2 = rf_sum[rf_sum.variant == "cluster_only"].sort_values("K")
for c, col in (("MM", "tab:red"), ("DF", "tab:orange"), ("SCC", "tab:purple")):
    ax.plot(g.K, g["recall_%s_mean" % c], marker="o", color=col,
            label="H2+BoSW %s" % c)
    ax.plot(g2.K, g2["recall_%s_mean" % c], marker="x", ls="--", color=col,
            alpha=0.6, label="BoSW %s" % c)
ax.set_xlabel("K")
ax.set_ylabel("recall (mean over 50 blocks)")
ax.set_title("RF: recall of MM / DF / SCC vs K", fontsize=10)
ax.grid(alpha=0.3)
ax.legend(fontsize=7, ncol=2)

ax = axes[1, 1]
g = rf_sum[rf_sum.variant == "h2_cluster"].sort_values("K")
ax.plot(g.K, g.time_total_s, marker="o", color="tab:blue",
        label="fit+infer time, s (50 blocks)")
ax.set_xlabel("K")
ax.set_ylabel("time, s", color="tab:blue")
ax2 = ax.twinx()
ax2.plot(g.K, g.feat_mb, marker="s", color="tab:orange",
         label="H2+BoSW matrix, MB")
ax2.plot(g.K, g.ram_ws_mb / 100.0, marker="^", color="tab:green",
         label="process working set / 100, MB")
ax2.set_ylabel("feature matrix MB / RAM MB", color="tab:orange")
ax.set_title("cost vs K (RF, H2+BoSW)", fontsize=10)
ax.grid(alpha=0.3)
lines = ax.get_lines() + ax2.get_lines()
ax.legend(lines, [l.get_label() for l in lines], fontsize=7, loc="upper left")
fig.suptitle("Step 20b: K-curves (RF, 50 blocks, step20b logic)", fontsize=12)
fig.tight_layout()
fig.savefig(OUT / "step20b_k_curve.png", dpi=150)
plt.close(fig)
p("[save] step20b_k_curve.png")
stage("k-curve figure")

# ------------------------------------------------- stop rule (plan 20б) -----
hv = rf_h2.sort_index()
best_val = float(hv.max())
last_val = float(hv.iloc[-1])
first_val = float(hv.loc[16]) if 16 in hv.index else float(hv.iloc[0])
rise_16_64 = last_val - first_val
rise_last_step = last_val - float(hv.iloc[-2])      # K=48 -> 64 gain
declining = last_val < best_val - 0.005
if declining:
    stop_verdict = ("TRIGGERED: quality declines at large K (best K=%d "
                    "bacc=%.4f, K=64 bacc=%.4f, rise K16->K64=%+.4f). Per "
                    "the plan: no K>64, no PCA/pool extension grid."
                    % (BEST_K, best_val, last_val, rise_16_64))
elif BEST_K < K_LIST[-1]:
    stop_verdict = ("TRIGGERED: best K=%d < 64 (bacc=%.4f), no gain from "
                    "larger dictionaries (rise K16->K64=%+.4f). Per the "
                    "plan: sweep stopped, no PCA/pool extension grid."
                    % (BEST_K, best_val, rise_16_64))
elif rise_last_step <= 0.005:
    stop_verdict = ("TRIGGERED: plateau at the top (best K=64 bacc=%.4f, "
                    "gain K48->64=%+.4f <= 0.005). Per the plan: no K>64, "
                    "no PCA/pool extension grid." % (best_val,
                                                     rise_last_step))
else:
    stop_verdict = ("NOT triggered: bacc still rises at K=64 (best K=%d "
                    "bacc=%.4f, gain K48->64=%+.4f, rise K16->K64=%+.4f). "
                    "Extension grid (PCA 5/10/20, pool 500/1000/2000) is a "
                    "candidate for a later step, not run here."
                    % (BEST_K, best_val, rise_last_step, rise_16_64))
p("\n[stop-rule] " + stop_verdict)

# ------------------------------------------------------ binary tasks --------
BIN_TASKS = {"MM_vs_rest": dict(pos="MM", classes=None),
             "MM_vs_NE": dict(pos="MM", classes=("MM", "NE"))}
names = np.array(classes)


def subset_codebook(split, tr_sub):
    """Codebook + descriptors fit on the RESTRICTED train of a subset task
    (step15c protocol: codebook only on this task's train patients)."""
    path = CACHE / ("bin_MM_vs_NE_f%02d.npz" % split)
    key = "F%d" % BEST_K
    if path.exists():
        z = np.load(path)
        if key in z:
            p("[binary] subset codebook split %02d loaded from cache" % split)
            return z[key]
    t0 = time.time()
    res = fit_fold(tr_sub, pool, counts, (BEST_K,), SEED + split)
    F = res[BEST_K][0]
    np.savez(path, **{key: F})
    p("[binary] subset codebook split %02d fit in %.0fs"
      % (split, time.time() - t0))
    return F


bin_fold_rows = []
for task, cfg in BIN_TASKS.items():
    if cfg["classes"] is None:
        sub = np.ones(len(y), dtype=bool)
    else:
        sub = np.isin(names[y], cfg["classes"])
    yb = np.isin(names[y], cfg["pos"]).astype(int)
    n_tr = float(np.mean([int(sub[tr].sum()) for tr, _ in splits]))
    n_te = float(np.mean([int(sub[te].sum()) for _, te in splits]))
    p("[binary] %s: patients=%d pos=%d neg=%d n_train=%.1f n_test=%.1f"
      % (task, int(sub.sum()), int(yb[sub].sum()),
         int((1 - yb[sub]).sum()), n_tr, n_te))
    for fs in ("h2", "bosw", "h2_bosw"):
        fp = CACHE / ("binres_%s_%s.csv" % (task, fs))
        if fp.exists():
            dfb = pd.read_csv(fp)
            if len(dfb) == 50:
                p("[binary] cached %s/%s" % (task, fs))
                bin_fold_rows += [dict(task=task, feature_set=fs, **r)
                                  for r in dfb.to_dict("records")]
                continue
        t0 = time.time()
        rows_b = []
        for k, (tr0, te0) in enumerate(splits):
            tr = tr0[sub[tr0]]
            te = te0[sub[te0]]
            ytr, yte = yb[tr], yb[te]
            assert set(np.unique(ytr)) == {0, 1}, (task, k, "train")
            assert set(np.unique(yte)) == {0, 1}, (task, k, "test")
            if fs == "h2":
                M = H2
            else:
                if cfg["classes"] is None:
                    F = get_fold(k)[BEST_K][0]   # same train -> same codebook
                else:
                    F = subset_codebook(k, tr)
                M = F if fs == "bosw" else np.hstack([H2, F])
            sc = StandardScaler().fit(M[tr])
            mdl = models["SVM"][0]().fit(sc.transform(M[tr]), ytr)
            s_te = mdl.decision_function(sc.transform(M[te]))
            pred = mdl.predict(sc.transform(M[te]))
            rows_b.append(dict(
                split=k, auc=roc_auc_score(yte, s_te),
                pr_auc=average_precision_score(yte, s_te),
                bacc=balanced_accuracy_score(yte, pred),
                n_train=len(tr), n_test=len(te)))
        dfb = pd.DataFrame(rows_b)
        dfb.round(6).to_csv(fp, index=False)
        p("[binary] %s/%s: auc=%.4f pr_auc=%.4f bacc=%.4f (%.0fs)"
          % (task, fs, dfb.auc.mean(), dfb.pr_auc.mean(), dfb.bacc.mean(),
             time.time() - t0))
        bin_fold_rows += [dict(task=task, feature_set=fs, **r)
                          for r in dfb.to_dict("records")]

bin_folds = pd.DataFrame(bin_fold_rows)
assert len(bin_folds) == 2 * 3 * 50, len(bin_folds)
bin_folds.round(6).to_csv(OUT / "step20b_binary_folds.csv", index=False)
p("[save] step20b_binary_folds.csv (%d rows)" % len(bin_folds))

bin_summ_rows = []
for (task, fs), g in bin_folds.groupby(["task", "feature_set"], sort=False):
    row = dict(task=task, feature_set=fs, model="SVM", K=BEST_K,
               n_blocks=len(g))
    piv = bin_folds[bin_folds.task == task].pivot_table(
        index="split", columns="feature_set", values=["auc", "pr_auc", "bacc"])
    for met in ("auc", "pr_auc", "bacc"):
        row[met + "_mean"] = g[met].mean()
        row[met + "_std"] = g[met].std(ddof=1)
        row["d_%s_vs_h2" % met] = float((piv[met][fs]
                                         - piv[met]["h2"]).mean())
    bin_summ_rows.append(row)
bin_summ = pd.DataFrame(bin_summ_rows)
bin_summ.round(4).to_csv(OUT / "step20b_binary_summary.csv", index=False)
p("\n[binary] summary (best K=%d, SVM, 50 blocks):" % BEST_K)
p(bin_summ.round(4).to_string(index=False))
BIN_TXT = "; ".join(
    "%s: AUC h2=%.3f h2+BoSW=%+.3f BoSW=%+.3f; bacc h2=%.3f h2+BoSW=%+.3f"
    % (t,
       bin_summ[(bin_summ.task == t) &
                (bin_summ.feature_set == "h2")].auc_mean.iloc[0],
       bin_summ[(bin_summ.task == t) &
                (bin_summ.feature_set == "h2_bosw")].d_auc_vs_h2.iloc[0],
       bin_summ[(bin_summ.task == t) &
                (bin_summ.feature_set == "bosw")].d_auc_vs_h2.iloc[0],
       bin_summ[(bin_summ.task == t) &
                (bin_summ.feature_set == "h2")].bacc_mean.iloc[0],
       bin_summ[(bin_summ.task == t) &
                (bin_summ.feature_set == "h2_bosw")].d_bacc_vs_h2.iloc[0])
    for t in BIN_TASKS)
stage("binary tasks")

# ------------------------------------------------- experiments_log.md ------
best_row = summ[(summ.variant == "h2_cluster") & (summ.model == "RF") &
                (summ.K == BEST_K)].iloc[0]
cl_best = float(summ[(summ.variant == "cluster_only") &
                     (summ.model == "RF")].bacc_mean.max())
svm_best = float(summ[(summ.variant == "h2_cluster") &
                      (summ.model == "SVM")].bacc_mean.max())
xgb_best = float(summ[(summ.variant == "h2_cluster") &
                      (summ.model == "XGBoost_balanced")].bacc_mean.max())
try:
    entry = f"""
---

### 14.12.2026 - Шаг 20б: размер словаря BoSW (K=16..64) и воспроизводимость

| Поле | Значение |
|---|---|
| experiment_id | `step20b` |
| Дата | 14.12.2026 |
| Гипотеза | Качество patient-дескриптора BoSW (доли/энтропия/расстояния) зависит от размера словаря K и стабилизируется на больших K; результат воспроизводим при других seed пула пикселей и KMeans. |
| Данные | 467 пациентов, 50 блоков `splits.json` (seed=42); пул <=1000 px/пациенту + SNV ПЕРЕИСПОЛЬЗОВАН из `step20_cache/pixel_pool.npz` (не перестраивался); PCA(10) и MiniBatchKMeans (random_state=42+split, n_init=10) fit только на train-пикселях, словарь общий для train/test, scaler только на train. Логика ПОЛНОСТЬЮ повторена с шага 20, включая zero-padding 52 пациентов с <1000 px - для сопоставимости; артефакт квантифицирован в QC (корреляция доли кластера с дефицитом padding'а до {QC_PAD_TXT}). |
| K-свип RF | {{16,24,32,48,64}} x {{cluster_only, h2_cluster}} x 50 блоков: лучший K={BEST_K}, h2_cluster bacc={best_row.bacc_mean:.4f} (±{best_row.bacc_std:.4f}), Δ vs control RF+H2=0.3343: {best_row.d_bacc_vs_control:+.4f}; cluster_only лучший bacc={cl_best:.4f}. Воспроизведение K=16 vs step20: {K16_DELTA_TXT}; сверка фич K=16 с `step20_cache/foldXX.npz`: max|diff|={K16_VERIFY['max_diff']:.3g} по {K16_VERIFY['n_checked']} фолдам. |
| SVM/XGBoost | Только top-{TOP_N_K} K по RF ({TOP_K}), descriptive: SVM h2_cluster лучший bacc={svm_best:.4f}, XGB {xgb_best:.4f}. |
| Значимость | Семейство Холма 15 (h2_cluster vs H2, RF, 5K x 3 метрики): значимых {n_sig}/15 (p_holm<0.05); cluster_only - отдельное descriptive-семейство 15 в том же файле (`step20b_tests.csv`). |
| Стабильность | K={{16,{BEST_K}}}, блоки 0-9 (повторы 0 и 1), 3 seed (offsets 1000/2000/3000) ОТДЕЛЬНО для пула и KMeans, венгерское сопоставление центроидов: средний Δbacc pool: {STAB_POOL_TXT}; km: {STAB_KM_TXT}; средняя корреляция дескрипторов r={stab.feat_r_mean.mean():.3f} (мин {stab.feat_r_min.min():.3f}). |
| QC центроидов | {QC_TXT}; пациентов с постоянными спектрами (std<0.1) - см. patient-строку `step20b_centroid_qc.csv`; график `step20b_centroid_qc.png`. |
| Бинарные (K={BEST_K}) | SVM, протокол step15c: {BIN_TXT}. |
| Условие остановки (план 20б) | {stop_verdict} |
| Ограничения | K выбирался по RF-свипу на тех же 50 блоках (SVM/XGB - descriptive, не подтверждение); семейство cluster_only - только описательное; padding нулевых строк в PCA/дескрипторах повторён из шага 20 и подлежит отдельному исправлению (не в этом шаге); 467 пациентов участвовали в поиске. |
| Артефакты | `normalisation/step20b_k_sweep.py`; `results_step1/step20b_folds.csv` ({len(folds)} строк), `step20b_summary.csv`, `step20b_tests.csv` (30 = 15 + 15), `step20b_stability.csv` ({len(stab)}), `step20b_centroid_qc.csv/.png`, `step20b_k_curve.png`, `step20b_binary_folds.csv`, `step20b_binary_summary.csv`; кэш `results_step1/step20b_cache/` (фолд-кодовые книги по K, метрики по конфигурациям, стабильность, бинарные); пулы пикселей в `step20_cache/` - локально, в git не добавлять; лог `step20b_run.log`. |
"""
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(entry)
    p("[log] experiments_log.md updated (experiment_id=step20b)")
except Exception as exc:  # noqa: BLE001
    p("[log] FAILED to append: %r" % (exc,))

p("\n[done] total %.0fs (%.1f min)" % (time.time() - t_start,
                                       (time.time() - t_start) / 60))
