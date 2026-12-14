# -*- coding: utf-8 -*-
r"""Step 20b-fix: BoSW WITHOUT zero-padding (plan section 4, "20b-fix").

DIAGNOSIS - WHERE THE ARTIFICIAL ZEROS COME FROM
-------------------------------------------------
Both old builders (step20_bag_of_words.build_pool, lines 167-185, and
step20b_k_sweep.build_pool, lines 229-250) allocate a FIXED rectangular pool

    Xp = np.zeros((467, 1000, 151), dtype=np.float32)

and fill only the first len(idx) = min(1000, N) rows of every patient.
52/467 patients have N < 1000 real mask pixels (mean deficit 312 px), so the
remaining rows stay EXACT ZEROS (verified on the source: pixels/*.npz contain
0 all-zero rows and only 1 real constant spectrum over the whole cohort).

Those padded rows are never filtered anywhere afterwards:
  * PCA(10) is fit on vstack([pool[i] for i in train]) -> padded rows take
    part in the fit (step20 line 210, step20b line 266);
  * every padded patient is transformed pca.transform(pool[i]) -> the
    (1000 - N) identical zero spectra map to ONE point of PC space;
  * SNV of a zero row is a zero row (mean 0, std 0), so padding is a perfectly
    constant "spectrum" exactly at the origin of SNV space;
  * KMeans receives a huge artificial point mass at that location -> it
    becomes the flat/degenerate centroid (prominence < 0.2 or std < 0.1),
    found for EVERY K in split 0 of step20b_centroid_qc.csv;
  * padded patients' fractions/entropy/distances are computed over the padded
    rows as well: their fractions collapse onto that one cluster (step20b QC:
    max correlation of a cluster share with the padding deficit = 1.000), i.e.
    the descriptor partly encodes the padding deficit, not the lesion spectrum;
  * PC1 explained-variance ratio of the fold-0 train pool: 0.367 with padding
    vs 0.529 without it (wave-4 report probe; recomputed in the QC stage).

WHAT THIS SCRIPT CHANGES (plan 4, items 1-6)
---------------------------------------------
1. Pool = ONLY real mask pixels, n = min(1000, N) per patient, no padding.
   Validity is EXPLICIT: real pixel counts per patient go to pool_manifest.csv
   (n_real_total, n_sampled, n_discarded_subsample, n_const_real, status).
   Real-but-constant spectra (std < 1e-9; 1 in the whole cohort) are REAL
   data - kept and flagged, never confused with artificial padding; SNV uses
   std + 1e-12 so they map to a zero row that is COUNTED AS REAL. Real
   spectra discarded by the <=1000 subsample (N > 1000) are counted per
   patient and in total. Balanced resampling / per-patient weighting is NOT
   done here (plan 4 item 2 keeps it as a separate later check).
2. New cache only: results_step1/step20b_fix_cache/ with an explicit
   cache_version tag in config.json; step20_cache / step20b_cache are
   READ-ONLY (needed for the old->fixed comparison) and are never written
   or mixed with the new descriptors.
3. Per outer fold: PCA(10) fit on the REAL pixels of the TRAIN patients ->
   MiniBatchKMeans K in {16,32,64} (one codebook shared by train/test of the
   fold) -> K+3 patient features: fractions (assert sum == 1 over REAL pixels
   only), entropy, median and p90 distances to the nearest centroid.
   Variants: bosw_only (K+3), h2_bosw (250+K+3); control = H2 (250, must
   reproduce bacc 0.3343).
4. Main run: RF, all 50 blocks, 3 K x 2 variants + control = 7 configs.
   Holm family = 6 fixed variants vs H2 x 3 metrics (acc, bacc, f1) = 18
   -> step20b_fix_tests.csv; folds / summary / OOF (long format).
5. old -> fixed on the same blocks (step20b_fix_old_vs_fixed.csv) plus a
   DESCRIPTIVE (no tests) breakdown of the 52 small lesions (< 1000 px) vs
   the rest: label-free descriptors and test accuracy, old vs fixed
   -> step20b_fix_small_lesions.csv.
6. QC: step20b_fix_qc.csv + step20b_fix_centroids.png (inverse-PCA centroids,
   flat/dead counts old vs fixed, PC1 old vs fixed) and pool_manifest.csv.
   NOTE: the disappearance of the flat centroid is NOT treated as proof of
   correctness - the acceptance criterion is zero artificial spectra in every
   fit/transform plus correct patient coverage.
7. Stability (plan 4 item 6): 3 pool seeds x 3 KMeans seeds, ONE factor at a
   time, blocks 0-14, K=32, the chosen variant -> step20b_fix_stability.csv.
8. K selection for the final method by INNER CV (inner 3-fold on the outer
   train, PCA+KMeans rebuilt inside every inner fold), K=16/32/64 on all 50
   blocks for RF h2_bosw -> step20b_fix_k_inner.csv; the external grid stays
   DESCRIPTIVE.

Cache (restart-safe, results_step1/step20b_fix_cache/):
  pixel_pool_fix.npz            X (total x 151 float32, SNV, real pixels
                                only), counts (467), offsets (468)
  pixel_pool_fix_s{seed}.npz    alternative pool seeds (stability)
  foldXX.npz                    F{K} (467 x K+3), C{K} (K x 151 inverse-PCA),
                                S{K} (mean share) for split XX
  res_{tag}_RF.csv              50-fold metrics of one configuration
  oof_{tag}.npz                 per-block test indices + probabilities
  oldpred_{tag}.npz             old (padded) RF test predictions (compare)
  innerk_fXX.npz                inner-CV bacc per K for split XX
  stab_{cond}_s{seed}_fXX.npz   stability descriptors

Run from normalisation/:
  ..\venv\Scripts\python.exe -u step20b_fix.py
  options: --splits 0:50 (default), --no-final,
           --stage pool,main,qc,compare,stability,inner,log (default: all)
Prints are ASCII-only. RF uses n_jobs=4.

Outputs (results_step1/): step20b_fix_folds.csv, step20b_fix_summary.csv,
  step20b_fix_tests.csv (18), step20b_fix_oof.csv, step20b_fix_qc.csv,
  step20b_fix_centroids.png, step20b_fix_old_vs_fixed.csv,
  step20b_fix_small_lesions.csv, step20b_fix_stability.csv,
  step20b_fix_k_inner.csv, step20b_fix_k_inner_summary.csv, pool_manifest.csv,
  config.json + one entry appended to experiments_log.md
  (experiment_id=step20b_fix).
"""
import argparse
import gc
import hashlib
import json
import time
import warnings

import numpy as np
import pandas as pd
from scipy import stats as sps
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import step1_protocol as s1

warnings.filterwarnings("ignore")

ap = argparse.ArgumentParser()
ap.add_argument("--splits", default="0:50")
ap.add_argument("--no-final", action="store_true")
ap.add_argument("--stage", default="all")
a = ap.parse_args()
S0, S1 = map(int, a.splits.split(":"))
FULL = (S0, S1) == (0, 50) and not a.no_final
STAGES = [t.strip() for t in a.stage.split(",") if t.strip()]
SUF = "" if FULL else "_smoke"


def want(name):
    return "all" in STAGES or name in STAGES


OUT = s1.RESULTS_DIR
CACHE = OUT / "step20b_fix_cache"           # NEW cache, version-tagged
OLD_CACHE = OUT / "step20b_cache"           # old (padded) cache: READ-ONLY
OLD_POOL = OUT / "step20_cache"             # old padded pool: READ-ONLY
LOG = OUT.parent.parent / "experiments_log.md"
SEED = s1.SEED
N_COMP = 10
PIX_MAX = 1000
K_LIST = (16, 32, 64)
METRICS = ("acc", "bacc", "f1")
VARIANTS = ("bosw_only", "h2_bosw")
REF_BACC_RF_H2 = 0.3343
CACHE_VERSION = "step20b_fix_v1_no_padding"
STAB_OFFS = (1000, 2000, 3000)
STAB_SPLITS = tuple(range(min(15, S1)))     # blocks 0-14 for the full run
STAB_K = 32
N_BLOCKS = S1 - S0


def p(msg):
    print(str(msg).encode("ascii", "replace").decode("ascii"), flush=True)


t_start = time.time()
_stage_t = [t_start]


def stage(msg):
    now = time.time()
    p("[t+%.0fs, stage %.0fs] %s" % (now - t_start, now - _stage_t[0], msg))
    _stage_t[0] = now


def snv(S):
    """Row-wise SNV with protection against zero variance (std + 1e-12)."""
    return (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-12)


def cfg_hash(*parts):
    key = "|".join(str(x) for x in (CACHE_VERSION,) + parts)
    return hashlib.md5(key.encode("utf-8")).hexdigest()[:10]


def make_rf():
    return RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                  random_state=SEED, n_jobs=4)


# ------------------------------------------------------------------ data ---
CACHE.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)

ids, X, y, le = s1.load_all()
assert len(ids) == 467 and len(set(ids)) == 467, len(ids)
classes = list(le.classes_)
pid2idx = {str(v): i for i, v in enumerate(ids)}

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

splits = s1.get_splits(y, OUT / "splits.json")
assert len(splits) == 50
n_train = float(np.mean([len(tr) for tr, _ in splits]))
n_test = float(np.mean([len(te) for _, te in splits]))
p("[data] 50 splits, mean train=%.1f test=%.1f" % (n_train, n_test))

# ------------------------------------------------------------- pool --------
def build_pool(seed_base, cache_name):
    """n = min(1000, N) REAL mask pixels per patient, row-wise SNV, float32.

    Returns (X (total x 151), counts (467), offsets (468), manifest rows).
    NO zero-padding: the row count equals the number of real spectra used.
    """
    path = CACHE / cache_name
    if path.exists():
        z = np.load(path)
        Xa, cnt, off = z["X"], z["counts"], z["offsets"]
        p("[pool] loaded %s %s (%.0f MB)" % (path.name, Xa.shape,
                                            Xa.nbytes / 1e6))
    else:
        chunks, cnt_l = [], []
        n_disc_total = 0
        for i, pid in enumerate(ids):
            zz = np.load(PIX / ("%s.npz" % pid))
            S = zz["spectra"]
            assert S.ndim == 2 and S.shape[1] == n_spec, (pid, S.shape)
            N = S.shape[0]
            assert N > 0, pid
            if N <= PIX_MAX:
                idx = np.arange(N)
            else:
                rng = np.random.default_rng(seed_base + int(pid))
                idx = np.sort(rng.choice(N, PIX_MAX, replace=False))
            n_disc_total += int(N - len(idx))
            Sp = snv(S[idx].astype(np.float32))
            assert Sp.shape == (len(idx), n_spec), Sp.shape
            chunks.append(Sp)
            cnt_l.append(len(idx))
            if i % 100 == 0:
                p("[pool] %d/%d seed_base=%d" % (i, len(ids), seed_base))
        Xa = np.vstack(chunks)
        cnt = np.asarray(cnt_l, dtype=np.int32)
        off = np.zeros(len(ids) + 1, dtype=np.int64)
        off[1:] = np.cumsum(cnt)
        assert Xa.shape == (int(cnt.sum()), n_spec), Xa.shape
        np.savez(path, X=Xa, counts=cnt, offsets=off)
        p("[pool] saved %s: rows=%d (real spectra only), mean px/patient=%.0f "
          "min=%d max=%d, discarded_by_subsample=%d"
          % (path.name, Xa.shape[0], cnt.mean(), cnt.min(), cnt.max(),
             n_disc_total))
    # manifest / validity (explicit, per patient)
    rows = []
    for i, pid in enumerate(ids):
        zz = np.load(PIX / ("%s.npz" % pid))
        N = int(zz["spectra"].shape[0])
        n_const = int((zz["spectra"].astype(np.float64).std(1) < 1e-9).sum())
        n_s = int(cnt[i])
        assert n_s == min(PIX_MAX, N), (pid, n_s, N)
        rows.append(dict(
            patient_id=str(pid), n_real_total=N, n_sampled=n_s,
            n_discarded_subsample=max(0, N - PIX_MAX), n_const_real=n_const,
            small_lesion=bool(N < PIX_MAX),
            status=("small_full" if N < PIX_MAX else
                    ("full" if N == PIX_MAX else "subsampled"))))
    assert int(off[-1]) == len(Xa) == int(cnt.sum())
    return Xa, cnt, off, rows


POOL_X, POOL_C, POOL_O, MANIFEST = build_pool(SEED, "pixel_pool_fix.npz")
man = pd.DataFrame(MANIFEST)
SMALL = man.small_lesion.values
n_disc = int(man.n_discarded_subsample.sum())
n_const_src = int(man.n_const_real.sum())
n_small = int(SMALL.sum())

# explicit validity: the ONLY zero rows in the pool must be REAL constant
# spectra of the source data - never artificial padding (acceptance item).
n_zero_rows = int((np.abs(POOL_X).sum(1) == 0).sum())
assert n_zero_rows == n_const_src, (n_zero_rows, n_const_src)
assert len(POOL_X) == int(POOL_C.sum())
man.round(6).to_csv(OUT / "pool_manifest.csv", index=False)
p("[pool] patients=%d small(<%d px)=%d real rows=%d zero-rows(REAL constant "
  "spectra)=%d discarded_real_spectra=%d"
  % (len(ids), PIX_MAX, n_small, len(POOL_X), n_zero_rows, n_disc))
p("[pool] status counts: %s" % man.status.value_counts().to_dict())

cfg = dict(cache_version=CACHE_VERSION, script="step20b_fix.py",
           dataset_version="features_v1_pixels_no_padding",
           zero_padding=False, pix_max=PIX_MAX, n_patients=len(ids),
           n_real_rows=int(len(POOL_X)),
           n_real_total=int(man.n_real_total.sum()),
           n_discarded_subsample=n_disc, n_small_lesion_patients=n_small,
           n_const_real_spectra_kept=n_const_src,
           snv="rowwise (std+1e-12)", n_comp=N_COMP, k_list=list(K_LIST),
           variants=list(VARIANTS), seed=SEED, splits="0:50",
           balanced_resampling=False,
           old_caches_read_only=["step20_cache", "step20b_cache"])
cfg_path = CACHE / "config.json"
if cfg_path.exists():
    old_cfg = json.load(open(cfg_path, encoding="utf-8"))
    assert old_cfg.get("cache_version") == CACHE_VERSION, \
        "cache version mismatch: %r" % old_cfg.get("cache_version")
    p("[pool] config.json cache_version=%s (unchanged)" % CACHE_VERSION)
else:
    json.dump(cfg, open(cfg_path, "w", encoding="utf-8"), indent=1,
              ensure_ascii=False)
    p("[pool] config.json written (cache_version=%s)" % CACHE_VERSION)
stage("pool + manifest + config")


def px(i):
    """Real (unpadded) SNV spectra of patient i."""
    return POOL_X[POOL_O[i]:POOL_O[i + 1]]


# ------------------------------------------------- per-fold BoSW features ---
def fit_fold(train_idx, Ks, km_seed, need_idx=None, pool_x=None,
             pool_off=None):
    """PCA(10) on REAL train pixels -> MiniBatchKMeans per K -> descriptors.

    Fractions are computed over REAL pixels only; their sum is asserted to be
    1 for every patient. Returns ({K: (F, C_inv, mean_share)}, pca).
    """
    pxf = (lambda i: pool_x[pool_off[i]:pool_off[i + 1]]) \
        if pool_x is not None else px
    Xtr = np.vstack([pxf(i) for i in train_idx])
    pca = PCA(n_components=N_COMP, random_state=SEED).fit(Xtr)
    Ztr = pca.transform(Xtr)
    need = list(range(len(ids))) if need_idx is None else list(need_idx)
    Zpat = {i: pca.transform(pxf(i)) for i in need}
    res = {}
    for K in Ks:
        km = MiniBatchKMeans(n_clusters=K, random_state=km_seed, n_init=10)
        km.fit(Ztr)
        C = km.cluster_centers_
        C_inv = pca.inverse_transform(C)
        F = np.full((len(ids), K + 3), np.nan, dtype=np.float64)
        share = np.zeros(K, dtype=np.float64)
        for i in need:
            Z = Zpat[i]
            d2 = ((Z[:, None, :] - C[None, :, :]) ** 2).sum(-1)
            lab = d2.argmin(1)
            d = np.sqrt(d2[np.arange(len(lab)), lab])
            f = np.bincount(lab, minlength=K).astype(float) / len(lab)
            assert abs(float(f.sum()) - 1.0) < 1e-9, (i, K, f.sum())
            nz = f > 0
            ent = float(-(f[nz] * np.log(f[nz])).sum())   # 0*ln0 = 0
            F[i] = np.concatenate([f, [ent, np.median(d),
                                       np.percentile(d, 90)]])
            share += f
        res[K] = (F, C_inv, share / len(need))
    return res, pca


FOLD_CACHE = {}


def get_fold(split):
    """Patient features + inverse centroids of a split (cache step20b_fix)."""
    if split in FOLD_CACHE:
        return FOLD_CACHE[split]
    path = CACHE / ("fold%02d.npz" % split)
    if path.exists():
        z = np.load(path)
        if all(("F%d" % K) in z for K in K_LIST):
            res = {K: (z["F%d" % K], z["C%d" % K], z["S%d" % K])
                   for K in K_LIST}
            p("[fold %02d] features loaded from cache" % split)
            FOLD_CACHE[split] = res
            return res
    t0 = time.time()
    tr, _ = splits[split]
    res, _pca = fit_fold(tr, K_LIST, SEED + split)
    np.savez(path,
             **{"F%d" % K: res[K][0] for K in K_LIST},
             **{"C%d" % K: res[K][1] for K in K_LIST},
             **{"S%d" % K: res[K][2] for K in K_LIST})
    p("[fold %02d] PCA+KMeans K=%s done in %.0fs (real train px=%d)"
      % (split, ",".join(str(k) for k in K_LIST), time.time() - t0,
         int(POOL_C[tr].sum())))
    FOLD_CACHE[split] = res
    return res


def matrix_for(variant, K, split):
    if variant == "control":
        return H2
    F = get_fold(split)[K][0]
    assert not np.isnan(F).any(), (variant, K, split)
    return F if variant == "bosw_only" else np.hstack([H2, F])


def res_tag(variant, K):
    return "control" if variant == "control" else "%s_K%d" % (variant, K)


def run_config(variant, K):
    """RF over the requested blocks; returns (rows, test idx, proba, offsets)."""
    rows, te_all, pr_all, off = [], [], [], [0]
    for k in range(S0, S1):
        M = matrix_for(variant, K, k)
        tr, te = splits[k]
        sc = StandardScaler().fit(M[tr])            # scaler fit on train only
        mdl = make_rf().fit(sc.transform(M[tr]), y[tr])
        proba = mdl.predict_proba(sc.transform(M[te]))
        pred = proba.argmax(1)
        rows.append(dict(split=k,
                         acc=accuracy_score(y[te], pred),
                         bacc=balanced_accuracy_score(y[te], pred),
                         f1=f1_score(y[te], pred, average="macro",
                                     zero_division=0)))
        te_all.append(te)
        pr_all.append(proba.astype(np.float32))
        off.append(off[-1] + len(te))
    return rows, np.concatenate(te_all), np.concatenate(pr_all, 0), \
        np.asarray(off, dtype=np.int64)


def get_config(variant, K):
    tag = res_tag(variant, K)
    fp = CACHE / ("res_%s_RF.csv" % tag)
    op = CACHE / ("oof_%s.npz" % tag)
    if FULL and fp.exists() and op.exists():
        df = pd.read_csv(fp)
        if len(df) == N_BLOCKS:
            z = np.load(op)
            p("[clf] cached %s: %d folds" % (tag, len(df)))
            return df, z["te"], z["proba"], z["off"]
    t0 = time.time()
    rows, te, proba, off = run_config(variant, K)
    df = pd.DataFrame(rows)
    if FULL:
        df.to_csv(fp, index=False)
        np.savez(op, te=te, proba=proba, off=off)
    p("[clf] %s: bacc=%.4f f1=%.4f (%.0fs)"
      % (tag, df.bacc.mean(), df.f1.mean(), time.time() - t0))
    return df, te, proba, off


CONFIGS = [("control", 0)] + [(v, K) for v in VARIANTS for K in K_LIST]
OOF_CACHE = {}


def get_oof(variant, K):
    """(test idx, proba, offsets) of one config; memory first, then CSV."""
    key = (variant, K)
    if key in OOF_CACHE:
        return OOF_CACHE[key]
    df = pd.read_csv(OUT / ("step20b_fix_oof%s.csv" % SUF))
    df = df[df.config == res_tag(variant, K)].sort_values(
        ["split_id", "patient_id"])
    # rebuild per-block arrays in split order
    te_l, pr_l, off = [], [], [0]
    for bi in range(S0, S1):
        g = df[df.split_id == bi]
        idx = np.array([pid2idx[v] for v in g.patient_id], dtype=np.int64)
        pr = g[["p_%d" % c for c in range(len(classes))]].values.astype(
            np.float32)
        te_l.append(idx)
        pr_l.append(pr)
        off.append(off[-1] + len(g))
    res = (np.concatenate(te_l), np.concatenate(pr_l, 0),
           np.asarray(off, dtype=np.int64))
    OOF_CACHE[key] = res
    return res


# ------------------------------------------------------- stage: main run ----
if want("main"):
    fold_rows = []
    for variant, K in CONFIGS:
        df, te, proba, off = get_config(variant, K)
        OOF_CACHE[(variant, K)] = (te, proba, off)
        fold_rows += [dict(variant=variant, K=K, model="RF", **r)
                      for r in df.to_dict("records")]
    folds = pd.DataFrame(fold_rows)
    assert len(folds) == len(CONFIGS) * N_BLOCKS, (len(folds), N_BLOCKS)
    p("[clf] total %d fold rows" % len(folds))

    ctrl = folds[folds.variant == "control"]
    assert len(ctrl) == N_BLOCKS, len(ctrl)
    old_ctrl = pd.read_csv(OUT / "step20b_summary.csv")
    old_ctrl = float(old_ctrl[old_ctrl.variant == "control"].bacc_mean.iloc[0])
    p("[check] control RF+H2 bacc=%.4f (reference %.4f, delta %+.4f; old "
      "control %.4f, delta %+.6f)"
      % (ctrl.bacc.mean(), REF_BACC_RF_H2, ctrl.bacc.mean() - REF_BACC_RF_H2,
         old_ctrl, ctrl.bacc.mean() - old_ctrl))
    if FULL:
        assert abs(ctrl.bacc.mean() - REF_BACC_RF_H2) < 5e-4, ctrl.bacc.mean()
        assert abs(ctrl.bacc.mean() - old_ctrl) < 1e-4, \
            (ctrl.bacc.mean(), old_ctrl)

    if FULL:
        folds.round(6).to_csv(OUT / ("step20b_fix_folds%s.csv" % SUF),
                              index=False)
        p("[save] step20b_fix_folds.csv (%d rows)" % len(folds))

    summ_rows = []
    for (variant, K, model), g in folds.groupby(["variant", "K", "model"],
                                                sort=False):
        row = dict(variant=variant, K=int(K), model=model, n_blocks=len(g))
        for met in METRICS:
            row[met + "_mean"] = g[met].mean()
            row[met + "_std"] = g[met].std(ddof=1)
        row["d_bacc_vs_control"] = g.bacc.mean() - ctrl.bacc.mean()
        row["d_f1_vs_control"] = g.f1.mean() - ctrl.f1.mean()
        row["d_acc_vs_control"] = g.acc.mean() - ctrl.acc.mean()
        summ_rows.append(row)
    summ = pd.DataFrame(summ_rows)
    summ.round(6).to_csv(OUT / ("step20b_fix_summary%s.csv" % SUF),
                         index=False)
    p("\n[summary] mean over %d blocks" % N_BLOCKS)
    p(summ.round(4).to_string(index=False))

    # ---- Holm family = 6 fixed variants vs H2 x 3 metrics = 18 ----
    gc_ = folds[folds.variant == "control"].sort_values("split")
    test_rows = []
    for variant in VARIANTS:
        for K in K_LIST:
            gv = folds[(folds.variant == variant) &
                       (folds.K == K)].sort_values("split")
            assert len(gv) == len(gc_) == N_BLOCKS, (variant, K, len(gv))
            assert (gv.split.values == gc_.split.values).all()
            for met in METRICS:
                dm, tt, pv = s1.corrected_ttest(gv[met].values, gc_[met].values,
                                                n_train, n_test)
                d = gv[met].values - gc_[met].values
                se = np.sqrt((1.0 / len(d) + n_test / n_train) *
                             d.var(ddof=1))
                tcrit = sps.t.ppf(0.975, len(d) - 1)
                test_rows.append(dict(
                    variant=variant, K=int(K), model="RF", metric=met,
                    delta=dm, t_stat=tt, p=pv, ci95_low=dm - tcrit * se,
                    ci95_high=dm + tcrit * se,
                    family="step20b_fix_6x3=18"))
    tests = pd.DataFrame(test_rows)
    tests["p_holm"] = multipletests(tests.p, method="holm")[1]
    assert len(tests) == 18, len(tests)
    tests.round(6).to_csv(OUT / ("step20b_fix_tests%s.csv" % SUF),
                          index=False)
    n_sig = int((tests.p_holm < 0.05).sum())
    p("\n[tests] Holm family 'step20b_fix_6x3=18': %d/%d significant "
      "(p_holm<0.05)" % (n_sig, len(tests)))
    cols = ["variant", "K", "metric", "delta", "t_stat", "p", "p_holm",
            "ci95_low", "ci95_high"]
    p(tests.sort_values("p_holm")[cols].round(4).to_string(index=False))

    # ---- OOF long-format (plan 3, item 3) ----
    oof_rows = []
    for variant, K in CONFIGS:
        te, proba, off = OOF_CACHE[(variant, K)]
        tag = res_tag(variant, K)
        chash = cfg_hash("multiclass", variant, K, "RF")
        for bi in range(N_BLOCKS):
            sl = slice(off[bi], off[bi + 1])
            idx, pr = te[sl], proba[sl]
            assert pr.shape[1] == len(classes), pr.shape
            assert np.allclose(pr.sum(1), 1.0, atol=1e-4), pr.sum(1).max()
            assert len(set(idx.tolist())) == len(idx)
            pred = np.array(classes)[pr.argmax(1)]
            for q, i in enumerate(idx):
                oof_rows.append(dict(
                    experiment_id="step20b_fix", config=tag,
                    dataset_version="features_v1_pixels_no_padding",
                    split_id=bi + S0, patient_id=str(ids[i]),
                    true_class=str(classes[y[i]]), pred_class=str(pred[q]),
                    **{"p_%d" % c: float(pr[q, c])
                       for c in range(len(classes))},
                    seed=SEED, config_hash=chash))
    oof = pd.DataFrame(oof_rows)
    assert not oof.duplicated(["config", "split_id", "patient_id"]).any(), \
        "duplicate OOF keys"
    te_sizes = [len(splits[bi + S0][1]) for bi in range(N_BLOCKS)]
    assert len(oof) == len(CONFIGS) * sum(te_sizes), \
        (len(oof), len(CONFIGS) * sum(te_sizes))
    # one prediction per patient per block, full test coverage of every block
    cov = oof.groupby(["config", "split_id"]).patient_id.nunique()
    for (cfg_, sid), n in cov.items():
        assert n == te_sizes[sid - S0], (cfg_, sid, n)
    assert len(cov) == len(CONFIGS) * N_BLOCKS, len(cov)
    if FULL:
        # each patient is predicted exactly once per repeat (10 times / 50)
        per_pat = oof[oof.config == oof.config.iloc[0]].groupby(
            "patient_id").size()
        assert len(per_pat) == 467 and (per_pat == 10).all(), \
            per_pat.value_counts().to_dict()
    if FULL:
        oof.round(6).to_csv(OUT / "step20b_fix_oof.csv", index=False)
        p("[save] step20b_fix_oof.csv (%d rows, coverage OK, prob sums OK)"
          % len(oof))
    else:
        p("[smoke] OOF checks passed (%d rows), not written" % len(oof))
    stage("main run + summary + tests + oof")

# ------------------------------------------------------------- QC ----------
if want("qc"):
    old_qc = pd.read_csv(OUT / "step20b_centroid_qc.csv")
    old_k = old_qc[old_qc.scope == "k_summary"].set_index("K")
    old_cl = old_qc[old_qc.scope == "cluster"]
    old_pad_r = {int(K): float(g.r_share_vs_paddeficit.max())
                 for K, g in old_cl.groupby("K")}

    def centroid_flags(c, prom_ref):
        prom = float(c.max() - c.min())
        std = float(c.std())
        r = float(np.corrcoef(WL, c)[0, 1])
        imax, imin = int(c.argmax()), int(c.argmin())
        flat = bool(prom < 0.2 or std < 0.1)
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

    small_flag = (POOL_C < PIX_MAX).astype(float)     # 1 for 52 small lesions
    qc_rows, qc_k = [], []
    for K in K_LIST:
        F, C_inv, S = get_fold(0)[K]
        prom_ref = float(np.ptp(C_inv, axis=1).max())
        n_dead = n_flat = n_dom = 0
        for j in range(K):
            f = F[:, j]
            fl = centroid_flags(C_inv[j], prom_ref)
            dead = bool(S[j] < 0.0005 or (f < 0.001).mean() > 0.99)
            dom = bool(S[j] > 0.90 or (f > 0.99).mean() > 0.50)
            r_small = float(np.corrcoef(f, small_flag)[0, 1]) \
                if small_flag.std() > 0 else np.nan
            n_dead += int(dead)
            n_flat += int(fl["flat"])
            n_dom += int(dom)
            qc_rows.append(dict(
                scope="cluster", K=K, cluster=j,
                share_mean=round(float(S[j]), 4),
                frac_patients_zero=round(float((f < 0.001).mean()), 4),
                frac_patients_one=round(float((f > 0.99).mean()), 4),
                prominence=round(fl["prominence"], 3),
                prom_ratio=round(fl["prom_ratio"], 3),
                centroid_std=round(fl["centroid_std"], 3),
                r_vs_wl=round(fl["r_vs_wl"], 3), argmax_nm=fl["argmax_nm"],
                shape=fl["shape"], dead=dead, flat=fl["flat"], dominant=dom,
                r_share_vs_small_lesion=round(r_small, 3)
                if r_small == r_small else np.nan,
                old_flat=int(old_k.loc[K, "flat"]),
                old_dead=int(old_k.loc[K, "dead"]),
                old_max_pad_r=old_pad_r.get(K, np.nan),
                patients_single_cluster=np.nan, note=""))
        single = float((F[:, :K].max(axis=1) > 0.95).mean())
        qc_k.append(dict(
            scope="k_summary", K=K, cluster=np.nan, share_mean=np.nan,
            frac_patients_zero=np.nan, frac_patients_one=np.nan,
            prominence=np.nan, prom_ratio=np.nan, centroid_std=np.nan,
            r_vs_wl=np.nan, argmax_nm=np.nan, shape="", dead=n_dead,
            flat=n_flat, dominant=n_dom, r_share_vs_small_lesion=np.nan,
            old_flat=int(old_k.loc[K, "flat"]),
            old_dead=int(old_k.loc[K, "dead"]),
            old_max_pad_r=old_pad_r.get(K, np.nan),
            patients_single_cluster=round(single, 4),
            note="fixed: n_dead=%d n_flat=%d n_dominant=%d | old(padded): "
                 "flat=%d dead=%d max_pad_r=%.3f"
                 % (n_dead, n_flat, n_dom, int(old_k.loc[K, "flat"]),
                    int(old_k.loc[K, "dead"]), old_pad_r.get(K, np.nan))))
    # PC1 explained variance: old padded pool vs fixed pool (fold-0 train)
    tr0, _ = splits[0]
    zold = np.load(OLD_POOL / "pixel_pool.npz")
    Xold = zold["X"][tr0].reshape(-1, n_spec)           # padded rows included
    Xnew = np.vstack([px(i) for i in tr0])               # real pixels only
    pc1_old = float(PCA(n_components=N_COMP, random_state=SEED)
                    .fit(Xold).explained_variance_ratio_[0])
    pc1_new = float(PCA(n_components=N_COMP, random_state=SEED)
                    .fit(Xnew).explained_variance_ratio_[0])
    qc_k.append(dict(
        scope="pc1", K=np.nan, cluster=np.nan, share_mean=np.nan,
        frac_patients_zero=np.nan, frac_patients_one=np.nan,
        prominence=np.nan, prom_ratio=np.nan, centroid_std=np.nan,
        r_vs_wl=np.nan, argmax_nm=np.nan, shape="", dead=np.nan, flat=np.nan,
        dominant=np.nan, r_share_vs_small_lesion=np.nan, old_flat=np.nan,
        old_dead=np.nan, old_max_pad_r=np.nan, patients_single_cluster=np.nan,
        note="PC1 explained variance ratio, split-0 train pixels: "
             "old(padded)=%.4f fixed=%.4f (wave-4 probe 0.367 -> 0.529); "
             "zero-rows in fixed pool = %d REAL constant spectra"
             % (pc1_old, pc1_new, n_zero_rows)))
    qc = pd.DataFrame(qc_rows + qc_k)
    qc.round(6).to_csv(OUT / ("step20b_fix_qc%s.csv" % SUF), index=False)
    p("\n[qc] step20b_fix_qc.csv: %d cluster rows + %d summaries"
      % (len(qc_rows), len(qc_k)))
    p(qc[qc.scope == "k_summary"][
        ["K", "dead", "flat", "dominant", "patients_single_cluster",
         "note"]].to_string(index=False))
    p("[qc] PC1 old(padded)=%.4f fixed=%.4f" % (pc1_old, pc1_new))

    # ---- figure: inverse-PCA centroids (fixed) + old/fixed comparison ----
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
    for ax_i, K in enumerate(K_LIST):
        ax = axes.ravel()[ax_i]
        F, C_inv, S = get_fold(0)[K]
        prom_ref = float(np.ptp(C_inv, axis=1).max())
        n_bad = 0
        for j in range(K):
            fl = centroid_flags(C_inv[j], prom_ref)
            bad = fl["flat"] or S[j] < 0.0005
            n_bad += int(bad)
            ax.plot(WL, C_inv[j], lw=2.4 if bad else 1.3,
                    color="red" if bad else "steelblue",
                    alpha=1.0 if bad else 0.55, ls="--" if bad else "-")
        ax.set_title("FIXED K=%d (split 0): flat/dead=%d (old: flat=%d)"
                     % (K, n_bad, int(old_k.loc[K, "flat"])), fontsize=10)
        ax.set_xlabel("wavelength, nm")
        ax.grid(alpha=0.3)
    ax = axes.ravel()[3]
    ks = [str(int(k)) for k in K_LIST]
    x = np.arange(len(ks))
    ax.bar(x - 0.2, [int(old_k.loc[K, "flat"]) for K in K_LIST], width=0.4,
           color="red", alpha=0.7, label="flat centroids OLD (padded)")
    ax.bar(x + 0.2,
           [int(qc[(qc.scope == "k_summary") & (qc.K == K)].flat.iloc[0])
            for K in K_LIST], width=0.4, color="tab:blue", alpha=0.8,
           label="flat centroids FIXED")
    ax.set_xticks(x, ks)
    ax.set_xlabel("K")
    ax.set_ylabel("number of flat centroids")
    ax.set_title("PC1 ratio: old %.4f -> fixed %.4f. Disappearance of the "
                 "flat centroid is NOT by itself proof of correctness"
                 % (pc1_old, pc1_new), fontsize=9)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    fig.suptitle("Step 20b-fix: inverse-PCA centroids (SNV space), split 0, "
                 "real pixels only", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / ("step20b_fix_centroids%s.png" % SUF), dpi=150)
    plt.close(fig)
    p("[save] step20b_fix_centroids%s.png" % SUF)
    stage("qc")

# ------------------------------------------- stage: old vs fixed -----------
if want("compare"):
    old_summ = pd.read_csv(OUT / "step20b_summary.csv")
    new_summ = pd.read_csv(OUT / ("step20b_fix_summary%s.csv" % SUF))
    old_map = {"cluster_only": "bosw_only", "h2_cluster": "h2_bosw"}
    rows = []
    for ok, nk in old_map.items():
        for K in K_LIST:
            go = old_summ[(old_summ.variant == ok) & (old_summ.K == K) &
                          (old_summ.model == "RF")]
            gn = new_summ[(new_summ.variant == nk) & (new_summ.K == K)]
            assert len(go) == len(gn) == 1, (ok, K, len(go), len(gn))
            for met in METRICS:
                rows.append(dict(
                    variant_old=ok, variant_fixed=nk, K=K, metric=met,
                    old_mean=float(go["%s_mean" % met].iloc[0]),
                    old_std=float(go["%s_std" % met].iloc[0]),
                    fixed_mean=float(gn["%s_mean" % met].iloc[0]),
                    fixed_std=float(gn["%s_std" % met].iloc[0]),
                    delta=float(gn["%s_mean" % met].iloc[0]
                                - go["%s_mean" % met].iloc[0]),
                    old_d_vs_control=float(go["d_bacc_vs_control"].iloc[0])
                    if met == "bacc" else np.nan,
                    fixed_d_vs_control=float(gn["d_bacc_vs_control"].iloc[0])
                    if met == "bacc" else np.nan))
    goc = old_summ[old_summ.variant == "control"]
    gnc = new_summ[new_summ.variant == "control"]
    for met in METRICS:
        rows.append(dict(
            variant_old="control", variant_fixed="control", K=0, metric=met,
            old_mean=float(goc["%s_mean" % met].iloc[0]),
            old_std=float(goc["%s_std" % met].iloc[0]),
            fixed_mean=float(gnc["%s_mean" % met].iloc[0]),
            fixed_std=float(gnc["%s_std" % met].iloc[0]),
            delta=float(gnc["%s_mean" % met].iloc[0]
                        - goc["%s_mean" % met].iloc[0]),
            old_d_vs_control=0.0 if met == "bacc" else np.nan,
            fixed_d_vs_control=0.0 if met == "bacc" else np.nan))
    cmp_df = pd.DataFrame(rows)
    cmp_df.round(6).to_csv(OUT / ("step20b_fix_old_vs_fixed%s.csv" % SUF),
                           index=False)
    p("\n[compare] step20b_fix_old_vs_fixed.csv (%d rows)" % len(cmp_df))
    p(cmp_df.pivot_table(index=["variant_fixed", "K"], columns="metric",
                         values=["old_mean", "fixed_mean", "delta"])
      .round(4).to_string())

    # ---- DESCRIPTIVE breakdown: 52 small lesions vs the rest (no tests) ---
    # label-free descriptors (invariant to cluster labelling): entropy,
    # median distance, p90 distance, max fraction (dominance).
    small_groups = {"small_lt1000": SMALL, "large_ge1000": ~SMALL}
    desc_rows = []
    for K in K_LIST:
        for gname, gmask in small_groups.items():
            acc = {d: {"old": [], "fixed": []} for d in
                   ("entropy", "median_dist", "p90_dist", "max_frac")}
            for sp in range(S0, S1):
                Fo = np.load(OLD_CACHE / ("fold%02d.npz" % sp))["F%d" % K]
                Fn = get_fold(sp)[K][0]
                for src, F in (("old", Fo), ("fixed", Fn)):
                    acc["entropy"][src].append(F[gmask, -3])
                    acc["median_dist"][src].append(F[gmask, -2])
                    acc["p90_dist"][src].append(F[gmask, -1])
                    acc["max_frac"][src].append(F[gmask, :K].max(1))
            for d in ("entropy", "median_dist", "p90_dist", "max_frac"):
                o = np.concatenate(acc[d]["old"])
                f = np.concatenate(acc[d]["fixed"])
                desc_rows.append(dict(
                    record_type="descriptor", group=gname, K=K,
                    variant="pooled over the same blocks", name=d,
                    n_patients=int(gmask.sum()), old_mean=float(o.mean()),
                    fixed_mean=float(f.mean()),
                    delta=float(f.mean() - o.mean()),
                    r_old_fixed=float(np.corrcoef(o, f)[0, 1])))

    def old_pred(variant, K):
        """Old (padded) RF test predictions of one config, requested blocks."""
        tag = res_tag(variant, K)
        if FULL:
            path = CACHE / ("oldpred_%s.npz" % tag)
            if path.exists():
                z = np.load(path)
                return z["te"], z["correct"], z["off"]
        te_all, ok_all, off = [], [], [0]
        for k in range(S0, S1):
            if variant == "control":
                M = H2
            else:
                F = np.load(OLD_CACHE / ("fold%02d.npz" % k))["F%d" % K]
                M = F if variant == "bosw_only" else np.hstack([H2, F])
            tr, te = splits[k]
            sc = StandardScaler().fit(M[tr])
            pred = make_rf().fit(sc.transform(M[tr]), y[tr]).predict(
                sc.transform(M[te]))
            te_all.append(te)
            ok_all.append((pred == y[te]).astype(np.uint8))
            off.append(off[-1] + len(te))
        te, ok = np.concatenate(te_all), np.concatenate(ok_all)
        off = np.asarray(off, dtype=np.int64)
        if FULL:
            np.savez(CACHE / ("oldpred_%s.npz" % tag), te=te, correct=ok,
                     off=off)
        return te, ok, off

    acc_rows = []
    for variant, K in CONFIGS:
        tag = res_tag(variant, K)
        te_n, pr_n, off_n = get_oof(variant, K)
        te_o, ok_o, off_o = old_pred(variant, K)
        assert len(off_n) == len(off_o) == N_BLOCKS + 1, (tag, len(off_n))
        for gname, gmask in small_groups.items():
            vals_o, vals_n = [], []
            for bi in range(N_BLOCKS):
                sln = slice(off_n[bi], off_n[bi + 1])
                idx_n, pr_n_b = te_n[sln], pr_n[sln]
                pred_n = pr_n_b.argmax(1)
                m_n = gmask[idx_n]
                if m_n.any():
                    vals_n.append(float((pred_n[m_n] ==
                                         y[idx_n][m_n]).mean()))
                slo = slice(off_o[bi], off_o[bi + 1])
                idx_o = te_o[slo]
                m_o = gmask[idx_o]
                if m_o.any():
                    vals_o.append(float(ok_o[slo][m_o].mean()))
            acc_rows.append(dict(
                record_type="test_accuracy", group=gname, K=int(K),
                variant=tag, name="accuracy_on_test_patients",
                n_patients=int(gmask.sum()),
                old_mean=float(np.mean(vals_o)),
                fixed_mean=float(np.mean(vals_n)),
                delta=float(np.mean(vals_n) - np.mean(vals_o)),
                r_old_fixed=np.nan))
    small_df = pd.DataFrame(desc_rows + acc_rows)
    small_df.round(6).to_csv(OUT / ("step20b_fix_small_lesions%s.csv" % SUF),
                             index=False)
    p("[save] step20b_fix_small_lesions.csv (%d rows, descriptive only, "
      "small=%d large=%d)" % (len(small_df), int(SMALL.sum()),
                              int((~SMALL).sum())))
    p(small_df[small_df.record_type == "test_accuracy"].round(4)
      .to_string(index=False))
    stage("old vs fixed + small-lesion breakdown")

# ------------------------------------------------------ stage: stability ----
if want("stability"):
    summ_path = OUT / ("step20b_fix_summary%s.csv" % SUF)
    s_ = pd.read_csv(summ_path)
    s_ = s_[s_.variant.isin(VARIANTS)]
    best_variant = str(s_.loc[s_.bacc_mean.idxmax(), "variant"])
    p("\n[stability] K=%d, variant=%s (best 50-block bacc), splits %s, pool "
      "and KMeans seeds varied separately"
      % (STAB_K, best_variant, "%d-%d" % (STAB_SPLITS[0], STAB_SPLITS[-1])))

    def stab_features(split, cond, off):
        path = CACHE / ("stab_%s_s%d_f%02d.npz"
                        % (cond, SEED + off, split))
        if path.exists():
            z = np.load(path)
            if "F%d" % STAB_K in z:
                p("[stab] %s s%d split %02d loaded from cache"
                  % (cond, SEED + off, split))
                return z["F%d" % STAB_K], z["C%d" % STAB_K]
        t0 = time.time()
        if cond == "pool":
            pa, _cnt, oa, _m = build_pool(SEED + off,
                                          "pixel_pool_fix_s%d.npz"
                                          % (SEED + off))
            km_seed = SEED + split
        else:
            pa, oa = POOL_X, POOL_O
            km_seed = SEED + off + split
        tr, _ = splits[split]
        res, _pca = fit_fold(tr, (STAB_K,), km_seed, pool_x=pa, pool_off=oa)
        F, C_inv, _ = res[STAB_K]
        np.savez(path, **{"F%d" % STAB_K: F, "C%d" % STAB_K: C_inv})
        p("[stab] %s s%d split %02d fit in %.0fs"
          % (cond, SEED + off, split, time.time() - t0))
        if cond == "pool":
            del pa, oa, res
            gc.collect()
        return F, C_inv

    stab_rows = []
    for cond in ("pool", "km"):
        for off in STAB_OFFS:
            for split in STAB_SPLITS:
                FB, CB = stab_features(split, cond, off)
                FA, CA, _ = get_fold(split)[STAB_K]
                cost = np.linalg.norm(CA[:, None, :] - CB[None, :, :], axis=2)
                ri, ci = linear_sum_assignment(cost)
                assert (ri == np.arange(STAB_K)).all(), ri
                FB_ord = FB.copy()
                FB_ord[:, :STAB_K] = FB[:, ci]
                rs = [float(np.corrcoef(FA[:, c], FB_ord[:, c])[0, 1])
                      for c in range(STAB_K + 3)]
                bacc = {}
                for tag_, F in (("A", FA), ("B", FB_ord)):
                    M = F if best_variant == "bosw_only" \
                        else np.hstack([H2, F])
                    tr, te = splits[split]
                    sc = StandardScaler().fit(M[tr])
                    pred = make_rf().fit(sc.transform(M[tr]), y[tr]).predict(
                        sc.transform(M[te]))
                    bacc[tag_] = (accuracy_score(y[te], pred),
                                  balanced_accuracy_score(y[te], pred),
                                  f1_score(y[te], pred, average="macro",
                                           zero_division=0))
                stab_rows.append(dict(
                    condition=cond, seed_offset=off, split=split, K=STAB_K,
                    variant=best_variant, model="RF",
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
                    centroid_match_dist_mean=float(cost[ri, ci].mean())))
            p("[stab] condition=%s seed offset %d done (%d rows)"
              % (cond, off, len(stab_rows)))
    stab = pd.DataFrame(stab_rows)
    assert len(stab) == 2 * len(STAB_OFFS) * len(STAB_SPLITS), len(stab)
    stab.round(6).to_csv(OUT / ("step20b_fix_stability%s.csv" % SUF),
                         index=False)
    p("\n[stability] %d rows -> step20b_fix_stability.csv" % len(stab))
    p(stab.groupby(["condition", "seed_offset"]).agg(
        delta_bacc_mean=("delta_bacc", "mean"),
        delta_bacc_std=("delta_bacc", "std"),
        feat_r_mean=("feat_r_mean", "mean"),
        feat_r_min=("feat_r_min", "min")).round(4).to_string())
    p(stab.groupby("condition").agg(
        delta_bacc_mean=("delta_bacc", "mean"),
        feat_r_mean=("feat_r_mean", "mean"),
        feat_r_min=("feat_r_min", "min")).round(4).to_string())
    stage("stability")

# ------------------------------------------- stage: inner-CV K selection ----
if want("inner"):
    p("\n[inner] K selection by inner 3-fold CV (PCA+KMeans refit inside "
      "every inner fold), RF + h2_bosw, blocks %d:%d" % (S0, S1))
    rows = []
    for k in range(S0, S1):
        path = CACHE / ("innerk_f%02d.npz" % k)
        if path.exists():
            z = np.load(path)
            inner = {K: z["bacc_%d" % K] for K in K_LIST}
            p("[inner] split %02d loaded from cache" % k)
        else:
            t0 = time.time()
            tr0, _ = splits[k]
            ytr = y[tr0]
            skf = StratifiedKFold(3, shuffle=True, random_state=SEED + k)
            inner = {K: [] for K in K_LIST}
            for a_idx, b_idx in skf.split(tr0, ytr):
                itrain, ival = tr0[a_idx], tr0[b_idx]
                # pipeline refit ONLY on the inner-train patients' pixels
                res, _pca = fit_fold(itrain, K_LIST, SEED + k,
                                     need_idx=list(tr0))
                for K in K_LIST:
                    M = np.hstack([H2, res[K][0]])       # 467 rows, patient idx
                    sc = StandardScaler().fit(M[itrain])
                    pred = make_rf().fit(sc.transform(M[itrain]),
                                         y[itrain]).predict(
                        sc.transform(M[ival]))
                    inner[K].append(balanced_accuracy_score(y[ival], pred))
            inner = {K: np.asarray(v) for K, v in inner.items()}
            np.savez(path, **{"bacc_%d" % K: inner[K] for K in K_LIST})
            p("[inner] split %02d inner CV done in %.0fs"
              % (k, time.time() - t0))
        best_K = max(K_LIST, key=lambda K: float(inner[K].mean()))
        for K in K_LIST:
            rows.append(dict(split=k, K=K, model="RF", variant="h2_bosw",
                             inner_bacc_mean=float(inner[K].mean()),
                             inner_bacc_std=float(inner[K].std(ddof=1)),
                             chosen=bool(K == best_K)))
    inner_df = pd.DataFrame(rows)
    inner_df.round(6).to_csv(OUT / ("step20b_fix_k_inner%s.csv" % SUF),
                             index=False)
    p("[save] step20b_fix_k_inner.csv (%d rows)" % len(inner_df))
    summ = inner_df.groupby("K").agg(
        inner_bacc_mean=("inner_bacc_mean", "mean"),
        inner_bacc_std=("inner_bacc_mean", "std"),
        n_chosen=("chosen", "sum")).reset_index()
    chosen_K = int(summ.loc[summ.inner_bacc_mean.idxmax(), "K"])
    summ["selected"] = summ.K == chosen_K
    summ.round(6).to_csv(OUT / ("step20b_fix_k_inner_summary%s.csv" % SUF),
                         index=False)
    p("[inner] summary (mean inner CV bacc over %d blocks):" % N_BLOCKS)
    p(summ.round(4).to_string(index=False))
    p("[inner] SELECTED K by inner CV = %d" % chosen_K)
    ext = pd.read_csv(OUT / ("step20b_fix_summary%s.csv" % SUF))
    ext = ext[(ext.variant == "h2_bosw") & (ext.model == "RF")]
    p("[inner] external grid (DESCRIPTIVE only, same blocks): %s"
      % {int(r.K): round(float(r.bacc_mean), 4) for r in ext.itertuples()})
    stage("inner CV K selection")

# --------------------------------------------------- stage: log entry ------
if want("log") and FULL:
    summ = pd.read_csv(OUT / "step20b_fix_summary.csv")
    tests = pd.read_csv(OUT / "step20b_fix_tests.csv")
    cmp_df = pd.read_csv(OUT / "step20b_fix_old_vs_fixed.csv")
    qc_pc = pd.read_csv(OUT / "step20b_fix_qc.csv")
    qc_pc = qc_pc[qc_pc.scope == "pc1"]
    try:
        pc1_old = float(qc_pc.note.str.extract(r"old\(padded\)="
                                               r"([0-9.]+)")[0].iloc[0])
        pc1_new = float(qc_pc.note.str.extract(r"fixed=([0-9.]+)")[0].iloc[0])
    except Exception:  # noqa: BLE001
        pc1_old = pc1_new = float("nan")
    ctrl_bacc = float(summ[summ.variant == "control"].bacc_mean.iloc[0])
    best = summ[summ.variant.isin(VARIANTS)].sort_values(
        "d_bacc_vs_control", ascending=False).iloc[0]
    n_sig = int((tests.p_holm < 0.05).sum())
    sig = tests[tests.p_holm < 0.05]
    sig_txt = "; ".join("%s K%d %s d=%+.4f p_holm=%.3g"
                        % (r.variant, r.K, r.metric, r.delta, r.p_holm)
                        for r in sig.itertuples()) or "none"
    cmp_b = cmp_df[cmp_df.metric == "bacc"]
    cmp_txt = "; ".join("K%d %s old=%.4f fixed=%.4f (%+.4f)"
                        % (r.K, r.variant_fixed, r.old_mean, r.fixed_mean,
                           r.delta) for r in cmp_b.itertuples())
    try:
        stab = pd.read_csv(OUT / "step20b_fix_stability.csv")
        stab_txt = "; ".join(
            "%s: d_bacc=%+.4f r=%.3f (min %.3f)"
            % (c, g.delta_bacc.mean(), g.feat_r_mean.mean(),
               g.feat_r_min.min()) for c, g in stab.groupby("condition"))
    except Exception:  # noqa: BLE001
        stab_txt = "n/a"
    try:
        inner_s = pd.read_csv(OUT / "step20b_fix_k_inner_summary.csv")
        inner_txt = "; ".join(
            "K%d=%.4f%s" % (int(r.K), r.inner_bacc_mean,
                            " (SELECTED)" if r.selected else "")
            for r in inner_s.itertuples())
    except Exception:  # noqa: BLE001
        inner_txt = "n/a"
    entry = f"""
---

### 14.12.2026 - Шаг 20б-fix: исправление BoSW (без zero-padding)

| Поле | Значение |
|---|---|
| experiment_id | `step20b_fix` |
| Дата | 14.12.2026 |
| Источник артефакта | Пул пикселей строился как `np.zeros((467,1000,151))` с заполнением первых min(1000,N) строк: 52 пациента с N<1000 px оставляли нулевые строки, участвовавшие в SNV/PCA/KMeans/долях/расстояниях (1 плоский центроид, корреляция доли кластера с дефицитом padding до 1.000; PC1 {pc1_old:.3f} с padding -> {pc1_new:.3f} без). |
| Исправление | Пул только из РЕАЛЬНЫХ пикселей маски, n=min(1000,N), без дополнения; валидность явно в `pool_manifest.csv` (n_real_total/n_sampled/n_discarded/n_const_real/status); SNV std+1e-12; отброшено реальных спектров (N>1000) - {int(man.n_discarded_subsample.sum())}; равновесная выборка/веса НЕ применялись (отдельный пункт ТЗ). |
| Кэш | НОВЫЙ `results_step1/step20b_fix_cache/`, тег версии `{CACHE_VERSION}` в config.json; `step20_cache`/`step20b_cache` только чтение. |
| Контроль | RF+H2 (control) bacc={ctrl_bacc:.4f} (эталон 0.3343, дельта {ctrl_bacc-0.3343:+.4f}); доли кластеров: assert суммы = 1 по реальным пикселям. |
| Результат (50 блоков) | Лучший исправленный вариант {best.variant} K={int(best.K)}: bacc={best.bacc_mean:.4f} (+-{best.bacc_std:.4f}), delta vs H2 {best.d_bacc_vs_control:+.4f}; сравнение old->fixed: {cmp_txt}. |
| Семейство 18 | Холм 18 (6 исправленных вариантов vs H2 x 3 метрики): значимых {n_sig}/18 (p_holm<0.05): {sig_txt}. |
| Стабильность | K=32, блоки 0-14, вариант по лучшему bacc; 3 seed пула и 3 seed KMeans отдельно: {stab_txt}. |
| Выбор K (inner CV) | Внутренняя 3-fold на train с пересборкой PCA/KMeans, RF h2_bosw, 50 блоков: {inner_txt}; внешняя сетка - описательная. |
| Приёмка | 0 искусственных спектров во всех fit/transform (assert: число нулевых строк пула = числу РЕАЛЬНЫХ постоянных спектров, всего {int(man.n_const_real.sum())}); покрытие OOF 467 пациентов x 50 блоков x 7 конфигураций; исчезновение плоского центроида НЕ считается доказательством корректности само по себе. |
| Ограничения | 467 пациентов участвовали в поиске K (внешняя сетка описательна); K>64 не проверялся; равновесная выборка/взвешивание не тестировались; повторная CV - не независимая валидация. |
| Артефакты | `normalisation/step20b_fix.py`; `results_step1/step20b_fix_folds.csv`, `step20b_fix_summary.csv`, `step20b_fix_tests.csv` (18), `step20b_fix_oof.csv`, `step20b_fix_qc.csv`, `step20b_fix_centroids.png`, `step20b_fix_old_vs_fixed.csv`, `step20b_fix_small_lesions.csv`, `step20b_fix_stability.csv`, `step20b_fix_k_inner.csv`, `step20b_fix_k_inner_summary.csv`, `pool_manifest.csv`, `config.json`; кэш `results_step1/step20b_fix_cache/`; лог `step20b_fix_run.log`. |
"""
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(entry)
    p("[log] experiments_log.md updated (experiment_id=step20b_fix)")
    stage("log")

p("\n[done] total %.0fs (%.1f min)" % (time.time() - t_start,
                                       (time.time() - t_start) / 60))
