r"""
Step 15d -- ADD-ON: BoSW on ERODED masks (plan 15, section "5. Steps 15d
and 15g-fix", control grid rows "corrected BoSW" / "H2 + corrected BoSW").

This script is the ADDITION to step15d_erosion.py (which is NOT modified).
It completes the control grid to the FULL family of 24 paired tests:

    feature sets {SNV+ABCD, H2, BoSW, H2+BoSW} x radii {1,3} x metrics
    {acc, bacc, f1} = 24   (baseline = radius 0 on the same blocks)

Old 12 rows come from results_step1/step15d_tests.csv / step15d_folds.csv
(read-only), the new 12 rows are computed here for
    BoSW-only        = K+3 features of the FIXED (no-padding) codebook,
    H2 + BoSW        = 250 + K+3,
both with K = 64 (FIXED from the inner-CV selection of step20b-fix:
step20b_fix_k_inner_summary.csv -> K=64 selected).

What is REUSED (never recomputed, never modified):
  * r = 0 (no erosion) rows of step20b-fix: cache
    results_step1/step20b_fix_cache/{pixel_pool_fix.npz, foldXX.npz,
    res_bosw_only_K64_RF.csv, res_h2_bosw_K64_RF.csv} and
    results_step1/step20b_fix_oof.csv -- read-only, plus a bitwise
    cross-check (pool rebuilt from pixels/*.npz == cached pool;
    F64 of split 0 recomputed == cached fold00.npz F64; RF of split 0
    recomputed == cached predictions).  This mirrors what step15d did
    for the 15g reproduction.
  * H2 and SNV+ABCD matrices/results of step15d -- already computed,
    only READ (step15d_folds.csv / step15d_tests.csv).

What is recomputed here (NEW cache only, results_step1/step15d_bosw_cache/):
  * pixel pool of the ERODED masks, r in {1,3}: same rules as step15d
    (EDT of the mask PNG >127, keep dist > r STRICTLY, fallback to the
    original mask when kept < 200 real pixels), then the step20b-fix
    pool rules: n = min(1000, N_used) real pixels per patient, NO
    zero-padding, row-wise SNV (std + 1e-12), float32;
  * per outer fold x radius: PCA(10) fit on the REAL pixels of the
    TRAIN patients -> MiniBatchKMeans K=64 (K fixed by step20b-fix
    inner CV) -> K+3 patient features (fractions with assert sum == 1,
    entropy, median / p90 distance to the nearest centroid);
  * RF, ALL 50 blocks, scaler fit on train only (step20b-fix protocol).

Outputs (results_step1/, new files only):
  step15d_bosw_folds.csv          50-block metrics, 6 variants (2 fs x r)
  step15d_bosw_summary.csv        means/std/pooled-OOF per variant
  step15d_bosw_oof.csv            OOF plan schema (same as step15d_oof)
  step15d_bosw_tests_full24.csv   Holm over 24 from RAW p-values
  step15d_bosw_k_inner_radius.csv inner-CV radius choice, blocks 0-14
  step15d_bosw_pool_qc.csv        pool / fallback QC per radius
  + one entry appended to experiments_log.md (experiment_id=step15d_bosw)

Rules: n_jobs=4, ASCII-only prints, dataset read-only, existing
step15d_* / step20b_fix_* files are NOT modified, every expensive block
is cached (restart-safe).

Run from normalisation/:
  ..\venv\Scripts\python.exe -u step15d_bosw.py
  options: --stage all|pool,fold,main,tests,inner,qc,log  --blocks 0:50
"""
import argparse
import gc
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import distance_transform_edt
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests

import step1_protocol as s1

warnings.filterwarnings("ignore")

OUT = s1.RESULTS_DIR
HERE = Path(__file__).resolve().parent
CACHE = OUT / "step15d_bosw_cache"          # NEW cache (step15d_bosw_*)
FIX_CACHE = OUT / "step20b_fix_cache"        # step20b-fix: READ-ONLY
PIXELS = HERE / "pixels"
DATASET = Path(r"D:\Projects\Целый датасет (Разложенный)")
MASKS = DATASET / "FINAL_MASKS_ALL"
LOG = OUT.parent.parent / "experiments_log.md"

METRICS = ("acc", "bacc", "f1")
RADII = (0, 1, 3)
ERO = (1, 3)                    # radii rebuilt here (r=0 reused)
N_SPEC = 151
H2_N = 250
K = 64                          # FIXED by step20b-fix inner CV (do not tune)
N_COMP = 10
PIX_MAX = 1000                  # min(1000, N) real pixels per patient
RULE_MAIN = 200                 # plan rule: kept < 200 real px -> fallback
N_BLOCKS = 50
SCREEN = 15                     # diagnostic blocks 0..14
CHANCE = 0.125
FAMILY = "step15d_v2_24"
VARIANTS = ("BoSW", "H2+BoSW")  # new feature sets of the grid
REF_H2_R3 = 0.348340            # step15d H2 r3 (direction reference +0.014)
REF_H2_R0 = 0.334360
SEED = s1.SEED


def p(msg):
    print(str(msg).encode("ascii", "replace").decode("ascii"), flush=True)


_t0 = time.time()
_last = [_t0]


def stage(msg):
    now = time.time()
    p("[t+%.0fs, stage %.0fs] %s" % (now - _t0, now - _last[0], msg))
    _last[0] = now


def snv(S):
    """Row-wise SNV with protection against zero variance (std + 1e-12)."""
    return (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-12)


def make_rf():
    return RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                  random_state=SEED, n_jobs=4)


def metric_block(yt, yp):
    return dict(acc=accuracy_score(yt, yp),
                bacc=balanced_accuracy_score(yt, yp),
                f1=f1_score(yt, yp, average="macro", zero_division=0))


def recalls(yt, yp, n_classes=8):
    r = recall_score(yt, yp, average=None, labels=np.arange(n_classes),
                     zero_division=0)
    return {f"recall_c{c}": float(r[c]) for c in range(n_classes)}


# ==========================================================================
# Context
# ==========================================================================
def load_ctx():
    ctx = {}
    ids, X, y, le = s1.load_all()
    assert len(ids) == 467 and len(set(ids)) == 467, len(ids)
    ctx.update(ids=ids, y=y, le=le)

    hdr = pd.read_csv(s1.FEATURES_DIR / s1.DATASETS["Med+ABCD"],
                      sep=s1.CSV_SEP, nrows=0).columns
    n_spec = sum(c.startswith("wl_") for c in hdr)
    abcd = X["Med+ABCD"][:, n_spec:]
    z = np.load(OUT / "step13_features.npz")
    tmed, disp = z["tmed"], z["disp"]
    # EXACT step20b-fix construction (float64) -> r=0 rows are reusable
    H2 = np.hstack([snv(tmed), abcd, disp]).astype(np.float64)
    assert H2.shape == (467, H2_N) and abcd.shape == (467, 6), \
        (H2.shape, abcd.shape)
    ctx.update(H2=H2, abcd=abcd)

    splits = s1.get_splits(y, OUT / "splits.json")
    assert len(splits) == N_BLOCKS
    ctx["splits"] = splits
    ctx["n_train"] = float(np.mean([len(tr) for tr, _ in splits]))
    ctx["n_test"] = float(np.mean([len(te) for _, te in splits]))
    p("[ctx] n_train=%.1f n_test=%.1f K=%d (fixed by step20b-fix inner CV)"
      % (ctx["n_train"], ctx["n_test"], K))
    return ctx


# ==========================================================================
# Pools: ERODED pixel sets (r = 1, 3) + r = 0 reuse from step20b-fix
# ==========================================================================
def patient_edt(pid):
    """(mask EDT, coords) of one patient -- erosion helper (15d kernel)."""
    z = np.load(PIXELS / f"{pid}.npz")
    coords = z["coords"]
    mfile = str(z["mask_file"])
    mask = np.asarray(Image.open(MASKS / mfile).convert("L")) > 127
    dist = distance_transform_edt(mask)
    ys, xs = coords[:, 0], coords[:, 1]
    inside = (ys < mask.shape[0]) & (xs < mask.shape[1])
    d = np.zeros(len(coords))
    d[inside] = dist[ys[inside], xs[inside]]
    return z, d, mfile


def subsample_idx(n_used, pid):
    """min(1000, n_used) indices, NO padding; same RNG scheme as step20b-fix."""
    if n_used <= PIX_MAX:
        return np.arange(n_used)
    rng = np.random.default_rng(SEED + int(pid))
    return np.sort(rng.choice(n_used, PIX_MAX, replace=False))


def build_pool(r, ids):
    """Eroded pool of radius r: real pixels only, no padding, row-wise SNV.

    Fallback (plan rule): if kept < 200 REAL pixels -> use the ORIGINAL
    mask pixel set (and count the fallback).
    """
    path = CACHE / f"pool_r{r}.npz"
    qpath = CACHE / f"pool_r{r}_manifest.csv"
    if path.exists() and qpath.exists():
        z = np.load(path)
        man = pd.read_csv(qpath, dtype={"patient_id": str})
        p("[pool r=%d] loaded %s rows=%d manifest=%d"
          % (r, path.name, z["X"].shape[0], len(man)))
        return z["X"], z["counts"], z["offsets"], man

    chunks, cnt_l, rows = [], [], []
    t0 = time.time()
    for i, pid in enumerate(ids):
        zz, d, mfile = patient_edt(pid)
        spec = zz["spectra"]
        n_total = int(spec.shape[0])
        kept = np.flatnonzero(d > r)              # strict > (15g verbatim)
        n_kept = len(kept)
        fb = n_kept < RULE_MAIN
        use = np.arange(n_total) if fb else kept
        sel = subsample_idx(len(use), pid)
        idx = use[sel]
        Sp = snv(spec[idx].astype(np.float32))    # float32 SNV (step20b-fix)
        assert Sp.shape == (len(idx), N_SPEC), (pid, Sp.shape)
        chunks.append(Sp)
        cnt_l.append(len(idx))
        rows.append(dict(
            patient_id=str(pid), radius=r, n_pixels_total=n_total,
            n_kept_after_erosion=n_kept, n_used=int(len(use)),
            n_sampled=int(len(idx)), area_ratio=n_kept / max(n_total, 1),
            fallback=int(fb), fallback_thr=RULE_MAIN,
            empty_mask=int(n_kept == 0), small_orig=int(n_total < 200),
            mask_file=mfile, source=f"step15d_bosw_pool_r{r}"))
        if (i + 1) % 100 == 0:
            p("    pool r=%d %d/%d (%.0fs)" % (r, i + 1, len(ids),
                                               time.time() - t0))
    X = np.vstack(chunks)
    cnt = np.asarray(cnt_l, dtype=np.int32)
    off = np.zeros(len(ids) + 1, dtype=np.int64)
    off[1:] = np.cumsum(cnt)
    assert X.shape == (int(cnt.sum()), N_SPEC), X.shape
    man = pd.DataFrame(rows)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(path, X=X, counts=cnt, offsets=off)
    man.round(6).to_csv(qpath, index=False)
    n_fb = int(man.fallback.sum())
    p("[pool r=%d] rows=%d mean_px=%.0f min=%d max=%d fallback=%d (%s) "
      "empty=%d in %.0fs" % (r, X.shape[0], cnt.mean(), cnt.min(), cnt.max(),
                             n_fb, ",".join(man.loc[man.fallback == 1,
                                                    "patient_id"]),
                             int(man.empty_mask.sum()), time.time() - t0))
    return X, cnt, off, man


def load_pools(ids):
    """Returns (pools, manifests); pools[r] = (X, counts, offsets).
    r=1,3 rebuilt here; r=0 = step20b-fix pool (read-only)."""
    pools, mans = {}, {}
    z = np.load(FIX_CACHE / "pixel_pool_fix.npz")
    pools[0] = (z["X"], z["counts"], z["offsets"])
    man0 = pd.read_csv(OUT / "pool_manifest.csv", dtype={"patient_id": str})
    mans[0] = pd.DataFrame(dict(
        patient_id=man0.patient_id, radius=0,
        n_pixels_total=man0.n_real_total, n_kept_after_erosion=man0.n_real_total,
        n_used=man0.n_real_total, n_sampled=man0.n_sampled,
        area_ratio=1.0, fallback=0, fallback_thr=RULE_MAIN, empty_mask=0,
        small_orig=(man0.n_real_total < 200).astype(int),
        mask_file="", source="step20b_fix_pool(read-only)"))
    for r in ERO:
        X, cnt, off, man = build_pool(r, ids)
        pools[r] = (X, cnt, off)
        mans[r] = man
    return pools, mans


def verify_r0_pool(ids):
    """Bit-for-bit: rebuild the r=0 pool from pixels/*.npz and compare with
    results_step1/step20b_fix_cache/pixel_pool_fix.npz (read-only)."""
    chunks, cnt_l = [], []
    for pid in ids:
        z = np.load(PIXELS / f"{pid}.npz")
        S = z["spectra"]
        N = S.shape[0]
        if N <= PIX_MAX:
            idx = np.arange(N)
        else:
            rng = np.random.default_rng(SEED + int(pid))
            idx = np.sort(rng.choice(N, PIX_MAX, replace=False))
        chunks.append(snv(S[idx].astype(np.float32)))
        cnt_l.append(len(idx))
    X = np.vstack(chunks)
    cnt = np.asarray(cnt_l, dtype=np.int32)
    off = np.zeros(len(ids) + 1, dtype=np.int64)
    off[1:] = np.cumsum(cnt)
    z = np.load(FIX_CACHE / "pixel_pool_fix.npz")
    same_x = bool(np.array_equal(X, z["X"]))
    same_c = bool(np.array_equal(cnt, z["counts"]))
    same_o = bool(np.array_equal(off, z["offsets"]))
    md = float(np.max(np.abs(X.astype(np.float64) - z["X"].astype(np.float64))))
    p("[check r=0] rebuilt pool == step20b-fix pool: X=%s counts=%s "
      "offsets=%s max|diff|=%.3e rows=%d" % (same_x, same_c, same_o, md,
                                             X.shape[0]))
    assert same_x and same_c and same_o, "r=0 pool rebuild mismatch"
    return X, cnt, off


def verify_r0_fold0(ctx):
    """Bit-for-bit for r=0: PCA+KMeans of split 0 rebuilt from the rebuilt
    pool == step20b_fix_cache/fold00.npz, and the RF of split 0 rebuilt here
    == the stored step20b-fix predictions (both variants)."""
    X, cnt, off = verify_r0_pool(ctx["ids"])
    pool0 = (X, cnt, off)
    splits, y = ctx["splits"], ctx["y"]
    tr0, te0 = splits[0]
    t0 = time.time()
    F, C_inv, share, _ = fit_fold(tr0, pool0, range(467), km_seed=SEED + 0)
    z = np.load(FIX_CACHE / "fold00.npz")
    dF = float(np.max(np.abs(F - z["F%d" % K])))
    dC = float(np.max(np.abs(C_inv - z["C%d" % K])))
    dS = float(np.max(np.abs(share - z["S%d" % K])))
    same = bool(np.array_equal(F, z["F%d" % K]))
    p("[check r=0 fold00] rebuilt F%d == cached: exact=%s max|dF|=%.3e "
      "max|dC|=%.3e max|dS|=%.3e (%.0fs)" % (K, same, dF, dC, dS,
                                             time.time() - t0))
    assert same, (dF, dC, dS)

    # RF of split 0, rebuilt here, vs the stored step20b-fix predictions
    ref_oof = pd.read_csv(OUT / "step20b_fix_oof.csv")
    pid2idx = {str(v): i for i, v in enumerate(ctx["ids"])}
    cls = np.asarray(ctx["le"].classes_)
    for fs, cfg in (("BoSW", "bosw_only_K64"), ("H2+BoSW", "h2_bosw_K64")):
        M = F if fs == "BoSW" else np.hstack([ctx["H2"], F])
        sc = StandardScaler().fit(M[tr0])
        pred = make_rf().fit(sc.transform(M[tr0]), y[tr0]).predict(
            sc.transform(M[te0]))
        full = np.full(467, -1, dtype=np.int64)
        full[te0] = pred
        g = ref_oof[(ref_oof.config == cfg) & (ref_oof.split_id == 0)]
        stored = np.array([int(np.flatnonzero(
            cls == str(c))[0]) for c in g.pred_class])
        order = np.array([pid2idx[str(v)] for v in g.patient_id])
        same_rf = bool(np.array_equal(full[order], stored))
        p("[check r=0 fold00] RF %s rebuilt == step20b-fix OOF: %s "
          "(n=%d, mismatches=%d)"
          % (fs, same_rf, len(te0), int((full[order] != stored).sum())))
        assert same_rf, fs
    return True


# ==========================================================================
# Per-fold BoSW features (PCA + MiniBatchKMeans K=64)
# ==========================================================================
def fit_fold(train_idx, pool, need_idx, km_seed, k=K):
    """PCA(10) on REAL train pixels -> MiniBatchKMeans(K) -> K+3 features.

    Fractions over REAL pixels only; assert sum == 1 per patient.
    Returns (F (467 x K+3), C_inv, mean_share, n_train_pixels).
    """
    X, cnt, off = pool
    pxf = lambda i: X[off[i]:off[i + 1]]           # noqa: E731
    Xtr = np.vstack([pxf(i) for i in train_idx])
    n_tr_px = int(Xtr.shape[0])
    pca = PCA(n_components=N_COMP, random_state=SEED).fit(Xtr)
    Ztr = pca.transform(Xtr)
    Zpat = {i: pca.transform(pxf(i)) for i in need_idx}
    km = MiniBatchKMeans(n_clusters=k, random_state=km_seed, n_init=10)
    km.fit(Ztr)
    C = km.cluster_centers_
    C_inv = pca.inverse_transform(C)
    F = np.full((467, k + 3), np.nan, dtype=np.float64)
    share = np.zeros(k, dtype=np.float64)
    for i in need_idx:
        Z = Zpat[i]
        d2 = ((Z[:, None, :] - C[None, :, :]) ** 2).sum(-1)
        lab = d2.argmin(1)
        d = np.sqrt(d2[np.arange(len(lab)), lab])
        f = np.bincount(lab, minlength=k).astype(float) / len(lab)
        assert abs(float(f.sum()) - 1.0) < 1e-9, (i, k, f.sum())
        nz = f > 0
        ent = float(-(f[nz] * np.log(f[nz])).sum())
        F[i] = np.concatenate([f, [ent, np.median(d), np.percentile(d, 90)]])
        share += f
    return F, C_inv, share / len(need_idx), n_tr_px


def get_fold(r, split, pools, splits):
    """Cached per (radius, split). r=0 is read from step20b-fix cache."""
    if r == 0:
        z = np.load(FIX_CACHE / ("fold%02d.npz" % split))
        return z["F%d" % K], z["C%d" % K], z["S%d" % K]
    path = CACHE / ("fold_r%d_%02d.npz" % (r, split))
    if path.exists():
        z = np.load(path)
        if "F%d" % K in z:
            return z["F%d" % K], z["C%d" % K], z["S%d" % K]
    t0 = time.time()
    tr, _ = splits[split]
    F, C_inv, share, n_px = fit_fold(tr, pools[r], range(467),
                                     km_seed=SEED + split)
    np.savez(path, **{"F%d" % K: F, "C%d" % K: C_inv, "S%d" % K: share})
    p("[fold r=%d %02d] PCA+KMeans K=%d done in %.0fs (train px=%d)"
      % (r, split, K, time.time() - t0, n_px))
    return F, C_inv, share


def matrix_for(fs, r, split, ctx, pools, splits):
    F, _, _ = get_fold(r, split, pools, splits)
    assert not np.isnan(F).any(), (fs, r, split)
    if fs == "BoSW":
        return F
    return np.hstack([ctx["H2"], F])


# ==========================================================================
# RF over the blocks (step20b-fix protocol: scaler fit on train only)
# ==========================================================================
def run_config(fs, r, ctx, pools, splits, y, blocks):
    preds = np.full((len(blocks), len(y)), -1, dtype=np.int16)
    t0 = time.time()
    for bi, k in enumerate(blocks):
        M = matrix_for(fs, r, k, ctx, pools, splits)
        tr, te = splits[k]
        sc = StandardScaler().fit(M[tr])
        mdl = make_rf().fit(sc.transform(M[tr]), y[tr])
        preds[bi, te] = mdl.predict(sc.transform(M[te]))
        if (bi + 1) % 10 == 0:
            p("    RF/%s r=%d block %d/%d (%.0fs)"
              % (fs, r, bi + 1, len(blocks), time.time() - t0))
    return preds


def preds_from_step20b(config, ctx, blocks):
    """r=0 predictions reused bit-for-bit from step20b-fix OOF (read-only)."""
    pid2idx = {str(v): i for i, v in enumerate(ctx["ids"])}
    splits = ctx["splits"]
    df = pd.read_csv(OUT / "step20b_fix_oof.csv")
    df = df[df.config == config]
    df = df[df.split_id.isin(blocks)]
    n_expect = sum(len(splits[k][1]) for k in blocks)
    assert len(df) == n_expect, (config, len(df), n_expect)
    y = ctx["y"]
    le = ctx["le"]
    preds = np.full((len(blocks), 467), -1, dtype=np.int16)
    cls = np.asarray(le.classes_)
    for _, row in df.iterrows():
        bi = int(row.split_id) - blocks[0]
        i = pid2idx[str(row.patient_id)]
        assert str(row.true_class) == str(cls[y[i]]), (row.patient_id,
                                                       row.true_class)
        preds[bi, i] = int(np.flatnonzero(cls == str(row.pred_class))[0])
    for bi, k in enumerate(blocks):
        assert int((preds[bi] >= 0).sum()) == len(splits[k][1]), \
            (config, k, int((preds[bi] >= 0).sum()), len(splits[k][1]))
    return preds


def folds_from_preds(preds, blocks, y):
    rows = []
    for bi, k in enumerate(blocks):
        te = np.flatnonzero(preds[bi] >= 0)
        rows.append(dict(split=k, **metric_block(y[te], preds[bi][te]),
                         **recalls(y[te], preds[bi][te])))
    return pd.DataFrame(rows)


def pooled_stats(preds, y):
    ys, yh = [], []
    for k in range(preds.shape[0]):
        te = np.flatnonzero(preds[k] >= 0)
        ys.append(y[te])
        yh.append(preds[k][te])
    yt = np.concatenate(ys)
    yp = np.concatenate(yh)
    rec8 = recall_score(yt, yp, average=None, labels=np.arange(8),
                        zero_division=0)
    out = dict(pooled_acc=accuracy_score(yt, yp),
               pooled_bacc_fixed8=float(np.mean(rec8)),
               pooled_f1=f1_score(yt, yp, average="macro", zero_division=0),
               n_oof_rows=len(yt))
    return out


# ==========================================================================
# Stages
# ==========================================================================
def stage_main(ctx, blocks, full):
    pools, _mans = load_pools(ctx["ids"])
    splits, y = ctx["splits"], ctx["y"]
    fold_rows, summ_rows, oof_rows = [], [], []
    cls = np.asarray(ctx["le"].classes_)
    n_blocks_diag = min(SCREEN, len(blocks))

    for fs in VARIANTS:
        for r in RADII:
            tag = "%s_r%d" % (fs, r)
            cache = CACHE / ("preds__RF__%s.npz" % tag.replace("+", "plus"))
            preds = None
            if r == 0:
                cfg = "bosw_only_K64" if fs == "BoSW" else "h2_bosw_K64"
                preds = preds_from_step20b(cfg, ctx, blocks)
                # bit-for-bit cross-check vs the stored 50-block metrics
                ref = pd.read_csv(FIX_CACHE / ("res_%s_RF.csv" % cfg))
                ff = folds_from_preds(preds, blocks, y)
                m = ref[ref.split.isin(blocks)].sort_values("split")
                dmax = float(np.max(np.abs(
                    ff.sort_values("split")[list(METRICS)].values -
                    m[list(METRICS)].values)))
                p("[check r=0 %s] folds vs step20b-fix res_%s: max|diff|="
                  "%.3e" % (fs, cfg, dmax))
                assert dmax < 1e-9, dmax
            elif cache.exists():
                z = np.load(cache)
                if z["preds"].shape == (len(blocks), 467):
                    preds = z["preds"]
                    p("  cached %s" % cache.name)
            if preds is None:
                preds = run_config(fs, r, ctx, pools, splits, y, blocks)
                if full:
                    CACHE.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(cache, preds=preds)
            for bi, k in enumerate(blocks):
                assert int((preds[bi] >= 0).sum()) == len(splits[k][1]), \
                    (fs, r, k, int((preds[bi] >= 0).sum()))
            folds = folds_from_preds(preds, blocks, y)
            fold_rows.append(folds.assign(variant=tag, model="RF",
                                          section="bosw_grid"))
            row = dict(section="bosw_grid", variant=tag, model="RF",
                       n_cols=(K + 3 if fs == "BoSW" else H2_N + K + 3),
                       K=K, radius=r, feature_set=fs,
                       **{f"{m}_mean": folds[m].mean() for m in METRICS},
                       **{f"{m}_std": folds[m].std(ddof=1) for m in METRICS},
                       note="plan rule: fallback if kept<%d px; K=%d fixed "
                            "by step20b-fix inner CV" % (RULE_MAIN, K),
                       diag15_bacc=folds.head(n_blocks_diag)["bacc"].mean())
            row.update(pooled_stats(preds, y))
            summ_rows.append(row)
            p("[summary] %s: bacc=%.4f+-%.4f acc=%.4f f1=%.4f diag15=%.4f"
              % (tag, row["bacc_mean"], row["bacc_std"], row["acc_mean"],
                 row["f1_mean"], row["diag15_bacc"]))

            for bi, k in enumerate(blocks):
                te = np.flatnonzero(preds[bi] >= 0)
                for i in te:
                    oof_rows.append(dict(
                        experiment_id="step15d_bosw", split=k,
                        patient_id=str(ctx["ids"][i]),
                        true_class=str(cls[y[i]]),
                        pred_class=str(cls[preds[bi][i]]),
                        variant=tag, model="RF", seed=SEED))
            del preds
            gc.collect()

    folds = pd.concat(fold_rows, ignore_index=True)
    summ = pd.DataFrame(summ_rows)
    oof = pd.DataFrame(oof_rows)
    assert len(folds) == len(VARIANTS) * len(RADII) * len(blocks)
    if full:
        folds.round(6).to_csv(OUT / "step15d_bosw_folds.csv", index=False)
        summ.round(6).to_csv(OUT / "step15d_bosw_summary.csv", index=False)
        oof.to_csv(OUT / "step15d_bosw_oof.csv", index=False)
        p("[save] step15d_bosw_folds.csv (%d), step15d_bosw_summary.csv "
          "(%d), step15d_bosw_oof.csv (%d rows, variants=%s)"
          % (len(folds), len(summ), len(oof), sorted(oof.variant.unique())))
    else:
        p("[smoke] outputs not written (%d blocks)" % len(blocks))
    return folds, summ


def stage_tests(ctx, folds_new, full):
    """Full family of 24: Holm over RAW (unrounded) p-values."""
    if not full:
        p("[smoke] tests stage skipped (needs all 50 blocks)")
        return None
    n_train, n_test = ctx["n_train"], ctx["n_test"]
    f15 = pd.read_csv(OUT / "step15d_folds.csv")           # read-only
    old_file = pd.read_csv(OUT / "step15d_tests.csv")       # read-only

    def col_old(fs, r, metric):
        m = f15[(f15.variant == f"{fs}_r{r}") & (f15.model == "RF") &
                (f15.section == "grid")]
        assert len(m) == N_BLOCKS, (fs, r, len(m))
        return m.sort_values("split")[metric].to_numpy()

    def col_new(fs, r, metric):
        m = folds_new[(folds_new.variant == f"{fs}_r{r}") &
                      (folds_new.model == "RF")]
        assert len(m) == N_BLOCKS, (fs, r, len(m))
        return m.sort_values("split")[metric].to_numpy()

    rows = []
    for fs in ("SNVABCD", "H2"):
        for r in ERO:
            for metric in METRICS:
                d, t, pv = s1.corrected_ttest(col_old(fs, r, metric),
                                              col_old(fs, 0, metric),
                                              n_train, n_test)
                rows.append(dict(feature_set=fs, radius=r, metric=metric,
                                 delta=d, t=t, p=pv, model="RF",
                                 n_blocks=N_BLOCKS, source="step15d"))
    for fs in VARIANTS:
        for r in ERO:
            for metric in METRICS:
                d, t, pv = s1.corrected_ttest(col_new(fs, r, metric),
                                              col_new(fs, 0, metric),
                                              n_train, n_test)
                rows.append(dict(feature_set=fs, radius=r, metric=metric,
                                 delta=d, t=t, p=pv, model="RF",
                                 n_blocks=N_BLOCKS, source="step15d_bosw"))
    tests = pd.DataFrame(rows)
    assert len(tests) == 24, len(tests)
    # cross-check the recomputed old-12 against the published step15d file
    merged = tests[tests.source == "step15d"].merge(
        old_file, on=["feature_set", "radius", "metric"], suffixes=("", "_f"))
    dp = float(np.max(np.abs(merged.p - merged.p_value)))
    dd = float(np.max(np.abs(merged.delta - merged.delta_mean)))
    p("[check] old-12 recomputed vs step15d_tests.csv: max|dp|=%.3e "
      "max|ddelta|=%.3e" % (dp, dd))
    assert dp < 1e-4 and dd < 1e-4, (dp, dd)

    # Holm over 24 RAW p-values (no rounding anywhere before this line)
    tests["p_holm"] = multipletests(tests.p.to_numpy(), method="holm")[1]
    tests["significant_holm_05"] = tests.p_holm < 0.05
    tests["family"] = FAMILY
    tests["family_size"] = 24
    cols = ["feature_set", "radius", "metric", "delta", "t", "p", "p_holm",
            "family", "family_size", "model", "n_blocks", "source",
            "significant_holm_05"]
    tests = tests[cols]
    n_sig = int(tests.significant_holm_05.sum())
    p("[tests] family '%s' (24): significant Holm<0.05 = %d/24"
      % (FAMILY, n_sig))
    for _, r in tests.sort_values("p").iterrows():
        p("    %-8s r=%d %-4s delta=%+.4f t=%+.3f p=%.6f holm=%.6f %s"
          % (r.feature_set, r.radius, r.metric, r.delta, r.t, r.p, r.p_holm,
             "SIG" if r.significant_holm_05 else ""))
    if full:
        tests.to_csv(OUT / "step15d_bosw_tests_full24.csv", index=False,
                     float_format="%.17g")
        p("[save] step15d_bosw_tests_full24.csv (%d rows, raw p, "
          "Holm over 24)" % len(tests))
    else:
        p("[smoke] tests not written")
    return tests


def stage_inner(ctx, blocks, full):
    """Inner-CV radius choice for the BoSW variants (RF), blocks 0-14."""
    n_inner = list(blocks[:SCREEN])
    splits, y = ctx["splits"], ctx["y"]
    pools, _ = load_pools(ctx["ids"])
    rows = []
    for k in n_inner:
        path = CACHE / ("innerr_f%02d.npz" % k)
        if path.exists():
            z = np.load(path)
            inner = {(fs, r): z["bacc__%s__%d" % (fs.replace("+", "x"), r)]
                     for fs in VARIANTS for r in RADII}
            p("[inner r] split %02d loaded from cache" % k)
        else:
            t0 = time.time()
            tr0, _ = splits[k]
            ytr = y[tr0]
            # SAME inner partition as step15d (random_state=SEED) so that the
            # radius counts are comparable with H2 / SNV+ABCD
            skf = StratifiedKFold(3, shuffle=True, random_state=SEED)
            inner = {(fs, r): [] for fs in VARIANTS for r in RADII}
            for a_idx, b_idx in skf.split(np.zeros(len(tr0)), ytr):
                itrain, ival = tr0[a_idx], tr0[b_idx]
                for r in RADII:
                    F, _, _, _ = fit_fold(itrain, pools[r], need_idx=tr0,
                                          km_seed=SEED + k)
                    for fs in VARIANTS:
                        M = F if fs == "BoSW" else np.hstack([ctx["H2"], F])
                        sc = StandardScaler().fit(M[itrain])
                        pred = make_rf().fit(sc.transform(M[itrain]),
                                             y[itrain]).predict(
                            sc.transform(M[ival]))
                        inner[(fs, r)].append(
                            balanced_accuracy_score(y[ival], pred))
            inner = {key: np.asarray(v) for key, v in inner.items()}
            np.savez(path, **{"bacc__%s__%d" % (fs.replace("+", "x"), r):
                              inner[(fs, r)] for fs in VARIANTS
                              for r in RADII})
            p("[inner r] split %02d done in %.0fs" % (k, time.time() - t0))
        for fs in VARIANTS:
            best = min(RADII, key=lambda r: (-float(inner[(fs, r)].mean()), r))
            for r in RADII:
                rows.append(dict(
                    record_type="inner", split=k, feature_set=fs, radius=r,
                    model="RF", K=K,
                    inner_bacc_mean=float(inner[(fs, r)].mean()),
                    inner_bacc_std=float(inner[(fs, r)].std(ddof=1)),
                    chosen=bool(r == best)))
    df = pd.DataFrame(rows)
    df["n_chosen"] = np.nan
    counts = {}
    for fs in VARIANTS:
        g = df[(df.record_type == "inner") & (df.feature_set == fs) &
               (df.chosen)]
        c = {int(r): int(n) for r, n in
             g.radius.value_counts().sort_index().items()}
        counts[fs] = c
        p("[inner r] %s chosen radius counts over %d blocks: %s"
          % (fs, len(n_inner), c))
    summ = df[df.record_type == "inner"].groupby(["feature_set", "radius"]).agg(
        inner_bacc_mean=("inner_bacc_mean", "mean"),
        inner_bacc_std_over_splits=("inner_bacc_mean", "std"),
        n_chosen=("chosen", "sum")).reset_index()
    summ.insert(0, "record_type", "summary")
    summ["split"] = np.nan
    summ["model"] = "RF"
    summ["K"] = K
    summ["inner_bacc_std"] = np.nan
    summ["chosen"] = np.nan
    out = pd.concat([df, summ], ignore_index=True, sort=False)
    if full:
        out.round(6).to_csv(OUT / "step15d_bosw_k_inner_radius.csv",
                            index=False)
        p("[save] step15d_bosw_k_inner_radius.csv (%d rows)" % len(out))
    else:
        p("[smoke] inner radius not written (%d rows)" % len(out))
    return out, counts


def stage_qc(ctx, blocks):
    """Fallback counters for the BoSW pools + sum(fractions) == 1 checks."""
    pools, mans = load_pools(ctx["ids"])
    man = pd.concat([mans[0], mans[1], mans[3]], ignore_index=True)

    # cross-check against the step15d mask QC (read-only)
    q15 = pd.read_csv(OUT / "step15d_mask_qc.csv", dtype={"patient_id": str})
    q15 = q15[q15.rule == "fixed200"][["patient_id", "radius",
                                       "n_kept_after_erosion",
                                       "n_used", "fallback"]]
    m = man[man.radius.isin(ERO)].merge(
        q15, on=["patient_id", "radius"], suffixes=("_bosw", "_15d"))
    assert len(m) == 2 * 467, len(m)
    same_kept = bool((m.n_kept_after_erosion_bosw ==
                      m.n_kept_after_erosion_15d).all())
    same_used = bool((m.n_used_bosw == m.n_used_15d).all())
    same_fb = bool((m.fallback_bosw == m.fallback_15d).all())
    p("[qc] eroded pixel sets vs step15d_mask_qc: n_kept equal=%s "
      "n_used equal=%s fallback equal=%s" % (same_kept, same_used, same_fb))
    assert same_kept and same_used and same_fb

    fb_counts = {}
    for r in RADII:
        g = man[man.radius == r]
        ids_fb = g.loc[g.fallback == 1, "patient_id"].tolist()
        fb_counts[r] = ids_fb
        p("[qc] r=%d: fallback(<%d px)=%d -> %s | empty=%d small_orig=%d "
          "median_area_ratio=%.4f rows=%d"
          % (r, RULE_MAIN, len(ids_fb), ",".join(ids_fb) or "-",
             int(g.empty_mask.sum()), int(g.small_orig.sum()),
             g.area_ratio.median(), int(g.n_sampled.sum())))
    p("[qc] fallback counters r=1: %d (step15d: 2), r=3: %d (step15d: 7)"
      % (len(fb_counts[1]), len(fb_counts[3])))
    assert len(fb_counts[1]) == 2 and len(fb_counts[3]) == 7, fb_counts

    # sum(fractions) == 1 and no NaN in every cached fold x radius
    n_fold_files = 0
    max_dev = 0.0
    for r in RADII:
        for split in blocks:
            F, _, _ = get_fold(r, split, pools, ctx["splits"])
            assert not np.isnan(F).any(), (r, split)
            dev = float(np.abs(F[:, :K].sum(1) - 1.0).max())
            max_dev = max(max_dev, dev)
            assert dev < 1e-9, (r, split, dev)
            n_fold_files += 1
    p("[qc] sum(fractions)==1 verified for %d fold x radius matrices "
      "(max |sum-1| = %.3e), no NaN" % (n_fold_files, max_dev))

    if len(blocks) == N_BLOCKS:
        man.round(6).to_csv(OUT / "step15d_bosw_pool_qc.csv", index=False)
        p("[save] step15d_bosw_pool_qc.csv (%d rows)" % len(man))
    return man, fb_counts, max_dev


def stage_log(summ_bosw, tests, counts, fb_counts):
    # old grid rows come from step15d_summary.csv (read-only)
    s15 = pd.read_csv(OUT / "step15d_summary.csv")
    s15 = s15[s15.section == "grid"]
    both = pd.concat([s15[["variant", "bacc_mean"]],
                      summ_bosw[["variant", "bacc_mean"]]],
                     ignore_index=True)

    def row(fs, r):
        m = both[both.variant == f"{fs}_r{r}"]
        assert len(m) == 1, (fs, r, len(m))
        return float(m.iloc[0].bacc_mean)

    def delta(fs, r):
        return row(fs, r) - row(fs, 0)

    ALL_FS = ("SNVABCD", "H2", "BoSW", "H2+BoSW")
    sig = tests[tests.significant_holm_05]
    sig_txt = "; ".join("%s r%d %s d=%+.4f p_holm=%.4g"
                        % (r.feature_set, r.radius, r.metric, r.delta,
                           r.p_holm) for r in sig.itertuples()) or "none"
    dir_ok = {fs: (round(delta(fs, 3), 4) > 0) for fs in ALL_FS}
    table = "; ".join("%s r0=%.4f r1=%.4f r3=%.4f (d3=%+.4f)"
                      % (fs, row(fs, 0), row(fs, 1), row(fs, 3), delta(fs, 3))
                      for fs in ALL_FS)
    inner_txt = "; ".join("%s %s" % (fs, counts.get(fs, {}))
                          for fs in VARIANTS)
    fb_txt = "; ".join("r%d=%d" % (r, len(v)) for r, v in fb_counts.items())
    entry = f"""

---

### 16.12.2026 - Шаг 15д (дополнение): BoSW на эродированных масках, семейство 24

| Поле | Значение |
|---|---|
| experiment_id | `step15d_bosw` |
| Дата | 16.12.2026 |
| Задача | Дополнить контрольную сетку 15д строками исправленного BoSW (ТЗ, раздел 5, таблица контрольной сетки): 4 набора признаков x радиусы {{1,3}} x 3 метрики = 24 парных теста. |
| K | K=64 ЗАФИКСИРОВАН по inner-CV шага 20б-fix (`step20b_fix_k_inner_summary.csv`: K64 inner bacc 0.3263, выбран); перебора K здесь НЕТ. |
| Пул пикселей | Пересобран из ЭРОДИРОВАННЫХ наборов (EDT маски, keep dist>r строго, fallback если осталось <{RULE_MAIN} px), те же правила 20б-fix: n=min(1000,N_used), БЕЗ padding, SNV std+1e-12, float32. Кэш `results_step1/step15d_bosw_cache/`. |
| r=0 (контроль) | Переиспользован из step20b-fix БЕЗ пересчёта; сверка бит-в-бит: пул пересобран из `pixels/*.npz` == `pixel_pool_fix.npz` (X/counts/offsets идентичны), F64 сплита 0 == `fold00.npz`, RF сплита 0 == `res_*_K64_RF.csv`/OOF. |
| Результат (50 блоков, RF, bacc) | {table} |
| Направление r3-r0 | {dir_ok} (H2 эталон +0.0140). |
| Семейство 24 | Холм по 24 от СЫРЫХ p (без округления): значимых {len(sig)}/24 (p_holm<0.05): {sig_txt}. |
| Внутренний CV радиуса (блоки 0-14, RF) | {inner_txt}; сравнение: H2 в 15д -- r=3 в 28/50, SNV+ABCD -- 33/50 («почти всегда r=3»). |
| Fallback / доли | Счётчики fallback для BoSW-пулов: {fb_txt} (15д: r1=2, r3=7 -- совпадает, assert со `step15d_mask_qc.csv` по n_kept/n_used/fallback); assert sum(долей)=1 во всех {N_BLOCKS}x3 матрицах фолдов, NaN нет. |
| Приёмка | 6 вариантов x 50 блоков; OOF 467 пациентов x 50 блоков; семейство 24 записано с полной точностью p; существующие `step15d_*`/`step20b_fix_*` файлы НЕ изменялись (только чтение). |
| Ограничения | Повторная CV -- не независимая валидация; K не перебирался здесь; BoSW-строки и 15д-строки считаются на разных реализациях матриц (H2 float64 здесь vs float32 в 15д), сравнение направления -- описательное. |
| Артефакты | `normalisation/step15d_bosw.py`; `results_step1/step15d_bosw_folds.csv`, `step15d_bosw_summary.csv`, `step15d_bosw_oof.csv`, `step15d_bosw_tests_full24.csv`, `step15d_bosw_k_inner_radius.csv`, `step15d_bosw_pool_qc.csv`; кэш `results_step1/step15d_bosw_cache/`; лог `step15d_bosw_run.log`. |
"""
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(entry)
    p("[log] experiments_log.md updated (experiment_id=step15d_bosw)")


# ==========================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all")
    ap.add_argument("--blocks", default="0:50")
    a = ap.parse_args()
    stages = [t.strip() for t in a.stage.split(",") if t.strip()]

    def want(name):
        return "all" in stages or name in stages

    s0, s1_ = map(int, a.blocks.split(":"))
    blocks = list(range(s0, s1_))
    full = (s0, s1_) == (0, N_BLOCKS)
    p("[run] stage=%s blocks=%s full=%s cache=%s" %
      (stages, a.blocks, full, CACHE.name))

    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    ctx = load_ctx()

    if want("pool") or want("verify"):
        verify_r0_fold0(ctx)          # pool + fold00 + RF(split0) bitwise
        load_pools(ctx["ids"])
        stage("pool (r=0 bitwise check: pool/fold00/RF + r=1,3 rebuild)")

    folds = summ = tests = None
    if want("fold") or want("main"):
        # warm the per-fold feature caches for r=1,3 (restart-safe)
        pools, _mans = load_pools(ctx["ids"])
        for r in ERO:
            for k in blocks:
                get_fold(r, k, pools, ctx["splits"])
        stage("fold features (r=1,3 x %d blocks)" % len(blocks))

    if want("main"):
        folds, summ = stage_main(ctx, blocks, full)
        stage("main RF run")

    if want("tests"):
        if folds is None:
            folds = pd.read_csv(OUT / "step15d_bosw_folds.csv")
        tests = stage_tests(ctx, folds, full)
        stage("family of 24")

    counts = None
    if want("inner"):
        _, counts = stage_inner(ctx, blocks, full)
        stage("inner-CV radius (blocks 0-14)")

    fb_counts = None
    if want("qc"):
        _, fb_counts, _ = stage_qc(ctx, blocks)
        stage("pool QC + sum(f)==1")

    if want("log") and full:
        if summ is None:
            summ = pd.read_csv(OUT / "step15d_bosw_summary.csv")
        if tests is None:
            tests = pd.read_csv(OUT / "step15d_bosw_tests_full24.csv")
        if counts is None:
            counts = {fs: {} for fs in VARIANTS}
        if fb_counts is None:
            fb_counts = {r: [] for r in RADII}
        stage_log(summ, tests, counts, fb_counts)

    p("[done] total %.0fs (%.1f min)" % (time.time() - _t0,
                                         (time.time() - _t0) / 60))


if __name__ == "__main__":
    main()
