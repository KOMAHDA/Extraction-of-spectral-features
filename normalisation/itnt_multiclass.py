# -*- coding: utf-8 -*-
r"""ITNT audit, section 03 -- MAIN MULTICLASS EXPERIMENT (5+1 variants).

Task text: ..\ИТНТ_ТЗ_проверка_результатов.txt, section "03 MULTICLASS
TASK" (rows ~57-83).

Variants (one cohort of 467, the SAME 50 external blocks of splits.json,
the SAME protocol RF: scaler fit on train, RF n_estimators=200,
class_weight=balanced, random_state=42, n_jobs=4):
    B    157  snv(non-trimmed CSV median) + ABCD          (canonical B)
    H    250  snv(tmed) + ABCD + 93 dispersion            (canonical H)
    W     67  corrected BoSW only, K=64 fixed (step20b_fix cache)
    HW   317  hstack(H, W) joined by patient key / fold
    Wcv  19/35/67  BoSW only with K chosen per external block by INNER CV
    H1   157  snv(tmed) + ABCD (same filtering/median/ABCD as H, no
              dispersion) - control for the contribution of dispersion

Wcv inner selection (task, literal):
    for every external train -> stratified 3-way split by patients
    (fixed seed = 42 + split_id); for every inner train PCA(10) and
    MiniBatchKMeans are rebuilt from scratch for K in {16,32,64} on the
    REAL pixels of the inner-train patients (pool step20b_fix,
    version step20b_fix_v1_no_padding, no padding); metric = mean inner
    BAcc (RF) over the 3 parts; an exact tie selects the smaller K;
    class presence is checked in every part (missing -> NA); all
    candidate scores are stored. Then the chosen K's features of the
    FULL external train (step20b_fix cache, protocol identity verified)
    are used to fit RF once and to predict the external test once.

Outputs (new files only, itnt_audit/):
    metrics/folds.csv        method, split_id, acc, bacc, f1, missing_class
    metrics/repeats.csv      method, repeat, acc, bacc, f1   (5 parts pooled
                             on 467 patients -> 10 values per method)
    metrics/h_h1_deltas.csv  descriptive per-block deltas H - H1 (no tests)
    predictions/multi_oof.csv  6 x 467 x 10 = 28020 rows (task fields)
    checks/k_selection.csv   inner scores of K=16/32/64 + chosen K,
                             compared with results_step1/
                             step20b_fix_k_inner.csv (h2_bosw)
    checks/oof_validation.csv, checks/h1_vs_b_columns.csv,
    checks/protocol_identity.csv
    cache/                   per (variant, split) RF + inner-CV caches

Two ways of averaging are NEVER mixed: (a) mean over the 50 blocks,
(b) mean +- sd of the 10 repeat-level values computed on 467 patients.

Run from normalisation/:
    ..\venv\Scripts\python.exe -u itnt_multiclass.py [--stage inner,rf,
        assemble] [--smoke N]
Prints ASCII-only.  The raw dataset, results_step1/ and the step20b_fix
cache are READ-ONLY.
"""
import argparse
import hashlib
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

import step1_protocol as s1

warnings.filterwarnings("ignore")

ap = argparse.ArgumentParser()
ap.add_argument("--stage", default="inner,rf,assemble")
ap.add_argument("--smoke", type=int, default=0,
                help="blocks limit and separate cache (0 = full run)")
a = ap.parse_args()
STAGES = [t.strip() for t in a.stage.split(",") if t.strip()]
SMOKE = int(a.smoke)


def want(name):
    return "all" in STAGES or name in STAGES


HERE = Path(__file__).resolve().parent
OUT = s1.RESULTS_DIR
AUDIT = HERE.parent / "itnt_audit"
CACHE = AUDIT / "cache" / ("itnt_multiclass_smoke" if SMOKE
                           else "itnt_multiclass")
METR = AUDIT / "metrics"
PRED = AUDIT / "predictions"
CHK = AUDIT / "checks"
INP = AUDIT / "input"
FIXCACHE = OUT / "step20b_fix_cache"
PIX = HERE / "pixels"

SEED = s1.SEED
N_SPEC = 151
N_COMP = 10
PIX_MAX = 1000
K_LIST = (16, 32, 64)
CACHE_VERSION = "step20b_fix_v1_no_padding"
METHODS = ("B", "H", "W", "HW", "Wcv", "H1")
PROB_ORDER = ("NE", "BCC", "SK", "PP", "MM", "HE", "DF", "SCC")
N_CLASSES = 8
EXPECTED_OOF_ROWS = 467 * 10 * 6
TIE_RULE = "max mean inner bacc; exact tie -> smaller K"


def p(msg):
    print(str(msg).encode("ascii", "replace").decode("ascii"), flush=True)


def snv(S):
    S = np.asarray(S, dtype=float)
    return (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-12)


def make_rf():
    return RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                  random_state=SEED, n_jobs=4)


def sha12(pid):
    return hashlib.sha256(str(pid).encode("utf-8")).hexdigest()[:12]


def cfg_hash(method):
    key = "itnt_multiclass|%s|RF|seed%d|blocks0:50" % (method, SEED)
    return hashlib.md5(key.encode("utf-8")).hexdigest()[:12]


# --------------------------------------------------------------------------
# context
# --------------------------------------------------------------------------
def load_ctx():
    ids, X, y, le = s1.load_all()
    assert len(ids) == 467 and len(set(ids)) == 467
    classes = list(le.classes_)
    assert classes == ["BCC", "DF", "HE", "MM", "NE", "PP", "SCC", "SK"], \
        classes
    hdr = pd.read_csv(s1.FEATURES_DIR / s1.DATASETS["Med+ABCD"],
                      sep=s1.CSV_SEP, nrows=0).columns
    n_spec = sum(c.startswith("wl_") for c in hdr)
    assert n_spec == N_SPEC
    abcd = X["Med+ABCD"][:, n_spec:]
    med_csv = X["Med+ABCD"][:, :n_spec]
    z13 = np.load(OUT / "step13_features.npz")
    tmed, disp = z13["tmed"], z13["disp"]
    assert tmed.shape == (467, N_SPEC) and disp.shape == (467, 93)

    B = np.hstack([snv(med_csv), abcd])
    H = np.hstack([snv(tmed), abcd, disp])
    H1 = np.hstack([snv(tmed), abcd])
    assert B.shape == (467, 157) and H.shape == (467, 250) \
        and H1.shape == (467, 157), (B.shape, H.shape, H1.shape)
    for name, M in (("B", B), ("H", H), ("H1", H1)):
        assert not np.isnan(M).any(), name

    splits = s1.get_splits(y, OUT / "splits.json")
    assert len(splits) == 50

    # corrected BoSW pool (READ-ONLY), used for the inner CV rebuilds
    zp = np.load(FIXCACHE / "pixel_pool_fix.npz")
    pool_x, pool_c, pool_o = zp["X"], zp["counts"], zp["offsets"]
    assert len(pool_x) == 450765, len(pool_x)          # task: 450765 rows
    cfg = json.load(open(FIXCACHE / "config.json", encoding="utf-8"))
    assert cfg.get("cache_version") == CACHE_VERSION, cfg.get("cache_version")

    return dict(ids=ids, y=y, le=le, classes=classes, B=B, H=H, H1=H1,
                splits=splits, pool_x=pool_x, pool_c=pool_c, pool_o=pool_o,
                med_csv=med_csv, tmed=tmed, abcd=abcd)


# --------------------------------------------------------------------------
# BoSW descriptors: copy of step20b_fix.py::fit_fold (identical protocol)
# --------------------------------------------------------------------------
def fit_fold(ctx, train_idx, Ks, km_seed, need_idx=None):
    """PCA(10) on REAL train pixels -> MiniBatchKMeans per K -> descriptors.

    Fractions are computed over REAL pixels only; sum == 1 is asserted for
    every patient.  Returns ({K: (F, C_inv, mean_share)}, pca).
    """
    pool_x, pool_o = ctx["pool_x"], ctx["pool_o"]
    ids = ctx["ids"]

    def px(i):
        return pool_x[pool_o[i]:pool_o[i + 1]]

    Xtr = np.vstack([px(i) for i in train_idx])
    pca = PCA(n_components=N_COMP, random_state=SEED).fit(Xtr)
    Ztr = pca.transform(Xtr)
    need = list(range(len(ids))) if need_idx is None else list(need_idx)
    Zpat = {i: pca.transform(px(i)) for i in need}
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
            ent = float(-(f[nz] * np.log(f[nz])).sum())
            F[i] = np.concatenate([f, [ent, np.median(d),
                                       np.percentile(d, 90)]])
            share += f
        res[K] = (F, C_inv, share / len(need))
    return res, pca


def check_protocol_identity(ctx):
    """Recompute the step20b_fix fold-0 features and compare bit-level."""
    fp = CHK / "protocol_identity.csv"
    if fp.exists():
        return
    z = np.load(FIXCACHE / "fold00.npz")
    t0 = time.time()
    res, _ = fit_fold(ctx, ctx["splits"][0][0], K_LIST, SEED + 0)
    rows = []
    for K in K_LIST:
        F_new, C_new = res[K][0], res[K][1]
        F_old, C_old = z["F%d" % K], z["C%d" % K]
        assert F_new.shape == F_old.shape == (467, K + 3)
        dF = float(np.nanmax(np.abs(F_new - F_old)))
        dC = float(np.nanmax(np.abs(C_new - C_old)))
        rows.append(dict(split=0, K=K, max_abs_diff_F=dF,
                         max_abs_diff_centroids=dC,
                         bitwise_identical=bool(dF == 0.0 and dC == 0.0),
                         pool_rows=int(len(ctx["pool_x"])),
                         cache_version=CACHE_VERSION,
                         note="recomputed PCA(10)+MiniBatchKMeans with "
                              "seed 42+0 on the REAL train pixels"))
        p("[identity] fold00 K=%d max|dF|=%.3g max|dC|=%.3g"
          % (K, dF, dC))
    pd.DataFrame(rows).to_csv(fp, index=False, encoding="utf-8")
    p("[identity] checks/protocol_identity.csv (%.0fs)" % (time.time() - t0))


# --------------------------------------------------------------------------
# stage: inner CV of K for Wcv
# --------------------------------------------------------------------------
def inner_cv(ctx):
    splits, y = ctx["splits"], ctx["y"]
    n_blocks = len(splits) if not SMOKE else min(SMOKE, len(splits))
    rows = []
    chosen = {}
    t_start = time.time()
    for k in range(n_blocks):
        fp = CACHE / ("innerk__bosw_only__f%02d.npz" % k)
        if fp.exists():
            z = np.load(fp)
            bacc = {K: z["bacc_%d" % K] for K in K_LIST}
            ntr = z["ncls_train"]
            nv = z["ncls_val"]
            p("[inner] block %02d loaded from cache" % k)
        else:
            t0 = time.time()
            tr0, _ = splits[k]
            ytr = y[tr0]
            skf = StratifiedKFold(3, shuffle=True, random_state=SEED + k)
            bacc = {K: [] for K in K_LIST}
            ntr, nv = [], []
            for a_idx, b_idx in skf.split(np.zeros(len(tr0)), ytr):
                itrain, ival = tr0[a_idx], tr0[b_idx]
                ntr.append(int(len(np.unique(y[itrain]))))
                nv.append(int(len(np.unique(y[ival]))))
                # pipeline refit ONLY on the inner-train patients' pixels
                res, _pca = fit_fold(ctx, itrain, K_LIST, SEED + k,
                                     need_idx=list(tr0))
                for K in K_LIST:
                    F = res[K][0]
                    M = F                                    # bosw_only
                    assert not np.isnan(M[itrain]).any()
                    assert not np.isnan(M[ival]).any()
                    sc = StandardScaler().fit(M[itrain])
                    pred = make_rf().fit(sc.transform(M[itrain]),
                                         y[itrain]).predict(
                        sc.transform(M[ival]))
                    bacc[K].append(balanced_accuracy_score(y[ival], pred))
            bacc = {K: np.asarray(v, dtype=float) for K, v in bacc.items()}
            ntr, nv = np.asarray(ntr), np.asarray(nv)
            np.savez(fp, **{"bacc_%d" % K: bacc[K] for K in K_LIST},
                     ncls_train=ntr, ncls_val=nv)
            p("[inner] block %02d done in %.0fs (classes train=%s val=%s)"
              % (k, time.time() - t0, "-".join(map(str, ntr)),
                 "-".join(map(str, nv))))
        # class presence: missing class -> NA for that candidate
        means = {}
        for K in K_LIST:
            if (ntr < N_CLASSES).any() or (nv < N_CLASSES).any():
                means[K] = np.nan
            else:
                means[K] = float(bacc[K].mean())
        best_K, best_m = None, np.nan
        for K in K_LIST:                    # ascending: tie -> smaller K
            m = means[K]
            if np.isnan(m):
                continue
            if best_K is None or m > best_m:
                best_K, best_m = K, m
        chosen[k] = best_K
        for K in K_LIST:
            rows.append(dict(
                split=k, K=K, model="RF", variant="bosw_only",
                inner_bacc_mean=means[K],
                inner_bacc_std=(float(bacc[K].std(ddof=1))
                                if not np.isnan(means[K]) else np.nan),
                inner_bacc_p0=float(bacc[K][0]), inner_bacc_p1=float(
                    bacc[K][1]), inner_bacc_p2=float(bacc[K][2]),
                n_classes_inner_train=";".join(map(str, ntr.tolist())),
                n_classes_inner_val=";".join(map(str, nv.tolist())),
                chosen=bool(best_K == K),
                tie_rule=TIE_RULE,
                n_inner_parts=3, seed_rule="42 + split_id"))
    df = pd.DataFrame(rows)
    if not SMOKE:
        # comparison with the existing h2_bosw inner-CV file
        ref_path = OUT / "step20b_fix_k_inner.csv"
        if ref_path.exists():
            ref = pd.read_csv(ref_path)
            ref = ref[ref.variant == "h2_bosw"]
            df["ref_variant"] = "h2_bosw"
            df["ref_inner_bacc_mean"] = [
                float(ref[(ref.split == r.split) &
                          (ref.K == r.K)].inner_bacc_mean.iloc[0])
                if len(ref[(ref.split == r.split) & (ref.K == r.K)])
                else np.nan for r in df.itertuples()]
            df["ref_chosen"] = [
                bool(ref[(ref.split == r.split) &
                         (ref.K == r.K)].chosen.iloc[0])
                if len(ref[(ref.split == r.split) & (ref.K == r.K)])
                else None for r in df.itertuples()]
            df["diff_vs_ref"] = df.inner_bacc_mean - df.ref_inner_bacc_mean
        df.to_csv(CHK / "k_selection.csv", index=False, encoding="utf-8")
        p("[save] checks/k_selection.csv rows=%d" % len(df))
        cnt = pd.Series([chosen[k] for k in sorted(chosen)]).value_counts()
        p("[inner] chosen K distribution: %s"
          % {int(k): int(v) for k, v in cnt.items()})
        # comparison of the distributions with the reference file
        if ref_path.exists():
            refc = pd.read_csv(ref_path)
            refc = refc[(refc.variant == "h2_bosw") & (refc.chosen == True)]
            rc = refc.K.value_counts().to_dict()
            p("[inner] reference h2_bosw chosen K: %s"
              % {int(k): int(v) for k, v in rc.items()})
    else:
        df.to_csv(CACHE / "k_selection_smoke.csv", index=False)
    p("[inner] done (%.0fs)" % (time.time() - t_start))
    return chosen


def load_chosen(n_blocks):
    chosen = {}
    for k in range(n_blocks):
        fp = CACHE / ("innerk__bosw_only__f%02d.npz" % k)
        assert fp.exists(), fp
        z = np.load(fp)
        bacc = {K: z["bacc_%d" % K].mean() for K in K_LIST}
        best_K, best_m = None, np.nan
        for K in K_LIST:
            if np.isnan(bacc[K]):
                continue
            if best_K is None or bacc[K] > best_m:
                best_K, best_m = K, bacc[K]
        assert best_K is not None, "all inner candidates NA for block %d" % k
        chosen[k] = int(best_K)
    return chosen


# --------------------------------------------------------------------------
# stage: RF for the 6 variants (cached per variant x split)
# --------------------------------------------------------------------------
def matrix_for(ctx, method, k, chosen):
    if method == "B":
        return ctx["B"]
    if method == "H":
        return ctx["H"]
    if method == "H1":
        return ctx["H1"]
    z = np.load(FIXCACHE / ("fold%02d.npz" % k))
    if method == "W":
        return z["F64"]
    if method == "HW":
        F = z["F64"]
        assert F.shape == (467, 67)
        return np.hstack([ctx["H"], F])
    if method == "Wcv":
        K = chosen[k]
        return z["F%d" % K]
    raise ValueError(method)


def run_rf(ctx, chosen):
    splits, y = ctx["splits"], ctx["y"]
    n_blocks = len(splits) if not SMOKE else min(SMOKE, len(splits))
    for method in METHODS:
        t0 = time.time()
        for k in range(n_blocks):
            fp = CACHE / ("rf__%s__f%02d.npz" % (method, k))
            if fp.exists():
                continue
            M = matrix_for(ctx, method, k, chosen)
            assert M.shape[0] == 467, M.shape
            assert not np.isnan(M).any(), (method, k)
            tr, te = splits[k]
            sc = StandardScaler().fit(M[tr])
            mdl = make_rf().fit(sc.transform(M[tr]), y[tr])
            proba = mdl.predict_proba(sc.transform(M[te]))
            P = np.zeros((len(te), N_CLASSES), dtype=np.float64)
            P[:, mdl.classes_.astype(int)] = proba
            pred = P.argmax(1)
            missing = int(len(np.unique(y[te])) < N_CLASSES)
            np.savez(
                fp, te=np.asarray(te), proba=P,
                acc=accuracy_score(y[te], pred),
                bacc=balanced_accuracy_score(y[te], pred),
                f1=f1_score(y[te], pred, average="macro", zero_division=0),
                missing_class=np.int64(missing),
                chosen_K=np.int64(chosen.get(k, 0) if method == "Wcv"
                                  else 0))
        p("[rf] %s: %d blocks cached (%.0fs)"
          % (method, n_blocks, time.time() - t0))


def load_probas(ctx, method, n_blocks):
    splits, y = ctx["splits"], ctx["y"]
    buf = np.full((50, 467, N_CLASSES), np.nan)
    rows = []
    for k in range(n_blocks):
        fp = CACHE / ("rf__%s__f%02d.npz" % (method, k))
        assert fp.exists(), fp
        z = np.load(fp)
        te = z["te"]
        buf[k, te] = z["proba"]
        rows.append(dict(method=method, split_id=k, acc=float(z["acc"]),
                         bacc=float(z["bacc"]), f1=float(z["f1"]),
                         missing_class=int(z["missing_class"]),
                         chosen_K=(int(z["chosen_K"])
                                   if method == "Wcv" else "")))
    return buf, pd.DataFrame(rows)


# --------------------------------------------------------------------------
# stage: assemble the deliverables
# --------------------------------------------------------------------------
def assemble(ctx, chosen):
    splits, y = ctx["splits"], ctx["y"]
    classes = ctx["classes"]
    ids = ctx["ids"]
    n_blocks = len(splits) if not SMOKE else min(SMOKE, len(splits))
    col_of = {name: classes.index(name) for name in PROB_ORDER}

    buf, fold_frames, oof_frames = {}, [], []
    missing_report = []
    for method in METHODS:
        b, folds_df = load_probas(ctx, method, n_blocks)
        buf[method] = b
        fold_frames.append(folds_df)
        n_missing = int(folds_df.missing_class.sum())
        missing_report.append((method, n_missing,
                               folds_df[folds_df.missing_class == 1]
                               .split_id.tolist()))
        p("[folds] %s: bacc mean=%.4f missing_class blocks=%d"
          % (method, folds_df.bacc.mean(), n_missing))

    folds = pd.concat(fold_frames, ignore_index=True)
    folds = folds[["method", "split_id", "acc", "bacc", "f1",
                   "missing_class", "chosen_K"]]
    if not SMOKE:
        folds.to_csv(METR / "folds.csv", index=False, encoding="utf-8")
        p("[save] metrics/folds.csv rows=%d" % len(folds))

    # ---- repeats: pool the 5 test parts of a repeat -> 467 patients ----
    rep_rows = []
    for method in METHODS:
        for r in range(10 if not SMOKE else n_blocks // 5):
            pred = np.full(467, -1, dtype=int)
            for k in range(r * 5, r * 5 + 5):
                te = splits[k][1]
                pred[te] = buf[method][k, te].argmax(1)
            assert (pred >= 0).all()
            rep_rows.append(dict(
                method=method, repeat=r,
                acc=accuracy_score(y, pred),
                bacc=balanced_accuracy_score(y, pred),
                f1=f1_score(y, pred, average="macro", zero_division=0)))
    repeats = pd.DataFrame(rep_rows,
                           columns=["method", "repeat", "acc", "bacc", "f1"])
    if not SMOKE:
        repeats.to_csv(METR / "repeats.csv", index=False, encoding="utf-8")
        p("[save] metrics/repeats.csv rows=%d" % len(repeats))

    # ---- missing-class gate (task: stop the eight-class comparison) ----
    total_missing = sum(m for _, m, _ in missing_report)
    if total_missing:
        p("[STOP] missing true class in %d external test parts:" %
          total_missing)
        for m_, n_, lst in missing_report:
            if n_:
                p("  %s: blocks %s" % (m_, lst))
        p("[STOP] eight-class comparison halted on these blocks "
          "(task section 04).")
        folds.to_csv(METR / "folds_missing_class_report.csv", index=False,
                     encoding="utf-8")
        return 2
    p("[check] missing_class blocks: 0 for all 6 methods")

    # ---- H1 vs B column check ------------------------------------------
    h1b = []
    d = np.abs(ctx["B"][:, :N_SPEC] - ctx["H1"][:, :N_SPEC])
    h1b.append(dict(check="snv_columns_B_vs_H1",
                    n_differing_patients=int((d.max(1) > 1e-12).sum()),
                    n_differing_cells=int((d > 1e-12).sum()),
                    n_cells_total=int(d.size),
                    max_abs_diff=float(d.max()),
                    note="B uses the non-trimmed CSV median, H1 uses tmed "
                         "with 5% trimming"))
    d2 = np.abs(ctx["B"][:, N_SPEC:] - ctx["H1"][:, N_SPEC:])
    h1b.append(dict(check="abcd_columns_B_vs_H1",
                    n_differing_patients=int((d2.max(1) > 0).sum()),
                    n_differing_cells=int((d2 > 0).sum()),
                    n_cells_total=int(d2.size),
                    max_abs_diff=float(d2.max()),
                    note="same six ABCD columns of features CSV"))
    pd.DataFrame(h1b).to_csv(CHK / "h1_vs_b_columns.csv", index=False,
                             encoding="utf-8")
    p("[save] checks/h1_vs_b_columns.csv")

    # ---- descriptive H - H1 per block (no tests, task section 03) ------
    gh = folds[folds.method == "H"].sort_values("split_id")
    g1 = folds[folds.method == "H1"].sort_values("split_id")
    delta = pd.DataFrame(dict(
        split_id=gh.split_id.values,
        d_acc=gh.acc.values - g1.acc.values,
        d_bacc=gh.bacc.values - g1.bacc.values,
        d_f1=gh.f1.values - g1.f1.values))
    summary = pd.DataFrame([dict(
        split_id="mean", d_acc=delta.d_acc.mean(),
        d_bacc=delta.d_bacc.mean(), d_f1=delta.d_f1.mean()),
        dict(split_id="sd", d_acc=delta.d_acc.std(ddof=1),
             d_bacc=delta.d_bacc.std(ddof=1),
             d_f1=delta.d_f1.std(ddof=1))])
    if not SMOKE:
        pd.concat([delta, summary], ignore_index=True).to_csv(
            METR / "h_h1_deltas.csv", index=False, encoding="utf-8")
        p("[save] metrics/h_h1_deltas.csv  H-H1 d_bacc mean=%+.4f "
          "+-%.4f (descriptive only)" % (delta.d_bacc.mean(),
                                         delta.d_bacc.std(ddof=1)))

    # ---- multi_oof.csv --------------------------------------------------
    key_map = ensure_key_map(ctx)
    oof_rows = []
    for method in METHODS:
        chash = cfg_hash(method)
        for k in range(n_blocks):
            te = splits[k][1]
            P = buf[method][k, te]
            assert not np.isnan(P).any(), (method, k)
            yh = P.argmax(1)
            for q, i in enumerate(te):
                row = dict(
                    task="multiclass", method=method,
                    repeat=k // 5, fold=k % 5,
                    patient_key=key_map[str(ids[i])],
                    y_true=classes[y[i]], y_pred=classes[yh[q]],
                    score_type="proba", seed=SEED, config_hash=chash)
                for name in PROB_ORDER:
                    row["p_" + name] = P[q, col_of[name]]
                row["chosen_K"] = (int(chosen[k]) if method == "Wcv" else "")
                oof_rows.append(row)
    oof = pd.DataFrame(oof_rows)
    checks = validate_oof(oof, ctx, chosen, n_blocks)
    if not SMOKE:
        oof.to_csv(PRED / "multi_oof.csv", index=False, encoding="utf-8")
        checks.to_csv(CHK / "oof_validation.csv", index=False,
                      encoding="utf-8")
        p("[save] predictions/multi_oof.csv rows=%d; "
          "checks/oof_validation.csv" % len(oof))

    # ---- final summary table --------------------------------------------
    summ = []
    for method in METHODS:
        gf = folds[folds.method == method]
        gr = repeats[repeats.method == method]
        summ.append(dict(
            method=method, n_features=np.nan,
            bacc_blocks_mean=gf.bacc.mean(), bacc_blocks_sd=gf.bacc.std(ddof=1),
            f1_blocks_mean=gf.f1.mean(), f1_blocks_sd=gf.f1.std(ddof=1),
            acc_blocks_mean=gf.acc.mean(), acc_blocks_sd=gf.acc.std(ddof=1),
            bacc_repeats_mean=gr.bacc.mean(), bacc_repeats_sd=gr.bacc.std(ddof=1),
            f1_repeats_mean=gr.f1.mean(), f1_repeats_sd=gr.f1.std(ddof=1),
            acc_repeats_mean=gr.acc.mean(), acc_repeats_sd=gr.acc.std(ddof=1)))
    summ = pd.DataFrame(summ)
    dims = {"B": 157, "H": 250, "W": 67, "HW": 317, "Wcv": None, "H1": 157}
    if not SMOKE:
        wcv_dims = sorted({int(chosen[k]) + 3 for k in range(50)})
        dims["Wcv"] = "/".join(str(v) for v in wcv_dims)
        summ["n_features"] = summ.method.map(dims)
        summ.to_csv(METR / "summary.csv", index=False, encoding="utf-8")
        p("[save] metrics/summary.csv")
    p("\n[summary] mean over 50 blocks / mean over 10 repeats")
    p(summ.round(4).to_string(index=False))
    return 0


def validate_oof(oof, ctx, chosen, n_blocks):
    classes = ctx["classes"]
    rows = []
    full = (n_blocks == 50)

    def add(name, ok, detail=""):
        rows.append(dict(check=name, ok=int(bool(ok)), detail=str(detail)))
        p("[oof-check] %s: %s %s" % (name, "OK" if ok else "FAIL", detail))

    expected = sum(len(ctx["splits"][k][1]) for k in range(n_blocks)) * 6
    add("rows_expected", len(oof) == expected,
        "got=%d expected=%d" % (len(oof), expected))
    dup = int(oof.duplicated(["method", "repeat", "patient_key"]).sum())
    add("unique_method_repeat_patient", dup == 0, "duplicates=%d" % dup)
    req = ["task", "method", "repeat", "fold", "patient_key", "y_true",
           "y_pred", "score_type", "seed", "config_hash"]
    nmiss = int(oof[req].isna().sum().sum())
    add("no_missing_required_fields", nmiss == 0, "missing=%d" % nmiss)
    # y_true unchanged: one label per patient, equal to the source label
    g = oof.groupby("patient_key").y_true.nunique()
    add("y_true_constant_per_patient", bool((g == 1).all()),
        "patients with >1 label=%d" % int((g != 1).sum()))
    src = {sha12(str(pid)): classes[c] for pid, c in
           zip(ctx["ids"], ctx["y"])}
    bad = int(sum(1 for kp, yt in zip(oof.patient_key, oof.y_true)
                  if src[kp] != yt))
    add("y_true_matches_source_labels", bad == 0, "mismatch=%d" % bad)
    pcols = ["p_" + n for n in PROB_ORDER]
    add("prob_columns_present_in_task_order",
        all(c in oof.columns for c in pcols),
        "order=" + ",".join(n[2:] for n in pcols))
    Pv = oof[pcols].to_numpy(dtype=float)
    add("probas_in_0_1", bool((Pv >= 0).all() and (Pv <= 1).all()),
        "min=%.3g max=%.3g" % (Pv.min(), Pv.max()))
    s = Pv.sum(1)
    add("probas_sum_1_tol_1e-6", bool(np.abs(s - 1).max() <= 1e-6),
        "max|sum-1|=%.3g" % np.abs(s - 1).max())
    cnt = oof.groupby(["method", "patient_key"]).size()
    if full:
        add("each_patient_10x_per_method", bool((cnt == 10).all()),
            "min=%d max=%d" % (cnt.min(), cnt.max()))
    add("n_methods_6", oof.method.nunique() == 6,
        ",".join(sorted(oof.method.unique())))
    nonw = oof[oof.method != "Wcv"].chosen_K
    add("chosen_K_empty_except_Wcv", bool((nonw.astype(str) == "").all()),
        "non-empty=%d" % int((nonw.astype(str) != "").sum()))
    wcv = oof[oof.method == "Wcv"].copy()
    wcv["split_id"] = wcv.repeat * 5 + wcv.fold
    wv = wcv.chosen_K.astype(int)
    add("chosen_K_in_16_32_64", bool(set(wv.unique()) <= set(K_LIST)),
        "values=%s (feature dims = K+3 = %s)"
        % (sorted(wv.unique()), sorted({k + 3 for k in wv.unique()})))
    mism = sum(1 for sid, k in zip(wcv.split_id, wv)
               if int(k) != int(chosen[int(sid)]))
    add("chosen_K_consistent_with_inner_cv", mism == 0,
        "mismatch=%d" % mism)
    return pd.DataFrame(rows)


def ensure_key_map(ctx):
    """patient_id -> patient_key mapping, PRIVATE and stored in input/."""
    fp = INP / "key_mapping_PRIVATE.csv"
    if fp.exists():
        df = pd.read_csv(fp, dtype=str)
        assert {"patient_id", "patient_key"} <= set(df.columns), df.columns
        m = dict(zip(df.patient_id, df.patient_key))
        missing = [str(pid) for pid in ctx["ids"] if str(pid) not in m]
        assert not missing, "key mapping misses %d patients" % len(missing)
        p("[keys] using existing input/key_mapping_PRIVATE.csv "
          "(%d rows, status=%s)" % (len(df),
                                    df.get("status", pd.Series(["?"])).iloc[0]))
        return m
    m = {str(pid): sha12(pid) for pid in ctx["ids"]}
    assert len(set(m.values())) == 467, "sha256[:12] collision"
    df = pd.DataFrame(dict(patient_id=list(m), patient_key=list(m.values())))
    df["key_algo"] = "sha256_hexdigest[:12] of the patient_id string"
    df["status"] = "TEMP-created-by-itnt-agent-2026-12-18-" \
                   "replace-when-the-official-mapping-appears"
    df.to_csv(fp, index=False, encoding="utf-8")
    p("[keys] TEMPORARY input/key_mapping_PRIVATE.csv created "
      "(467 rows) - marked in the status column")
    return m


# --------------------------------------------------------------------------
def main():
    t0 = time.time()
    for d in (METR, PRED, CHK, INP, CACHE):
        d.mkdir(parents=True, exist_ok=True)
    ctx = load_ctx()
    n_blocks = len(ctx["splits"]) if not SMOKE else min(SMOKE, 50)
    p("[ctx] 467 patients, classes=%s, blocks=%d, pool rows=%d, cache=%s"
      % (",".join(ctx["classes"]), n_blocks, len(ctx["pool_x"]),
         CACHE.name))

    chosen = {}
    if want("inner"):
        if SMOKE:
            p("[smoke] inner CV on %d blocks" % n_blocks)
        chosen = inner_cv(ctx)
    if want("rf"):
        chosen = load_chosen(n_blocks) if not chosen else chosen
        if SMOKE and not chosen:
            chosen = load_chosen(n_blocks)
        if not SMOKE:
            check_protocol_identity(ctx)
        run_rf(ctx, chosen)
    if want("assemble"):
        chosen = load_chosen(n_blocks)
        rc = assemble(ctx, chosen)
        if rc:
            return rc
    p("[done] total %.0fs" % (time.time() - t0))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
