# -*- coding: utf-8 -*-
"""Step 20: Bag of Spectral Words (per-fold pixel codebook, plan step 20).

Question: do patient-level features built from a codebook of spectral words
(MiniBatchKMeans centroids over SNV-normalised lesion pixels) add information
on top of H2 (250 features)?

FIXED DECISIONS (plan step 20 + task instructions):
  * Cohort = all 467 patients (the same as H2 / splits.json / RF+H2=0.3343).
  * Pixels: per patient a deterministic subsample of <= 1000 pixels WITHOUT
    replacement, rng seed = 42 + int(pid); row-wise SNV applied afterwards
    (SNV is the normalisation; NO StandardScaler in the PCA/KMeans pipeline -
    fixed decision). Small masks contribute all their pixels.
  * PCA: n_components=10, fit ONLY on the pooled pixels of the TRAIN patients
    of the fold. Equal patient contribution is guaranteed by the <=1000/patient
    subsample (fixed decision: no per-patient weighting). random_state=42.
  * Codebook: MiniBatchKMeans K in {4,8,16}, fit on train pixels in PCA space,
    random_state = 42 + split, n_init=10 (other params = sklearn defaults).
    The codebook is COMMON for train and test patients of the fold; test
    patients never participate in fitting PCA or KMeans.
  * Patient features per K: fractions f_k (K), entropy -sum f*ln f (0*ln0=0),
    median distance to the nearest centroid, p90 distance -> K + 3 features.
  * Patient-level classifier: StandardScaler fit on train (protocol), models:
    RF (protocol params, n_jobs=4) - primary; SVM (protocol) and
    XGBoost_balanced (protocol params, n_jobs=4, sample_weight=balanced).
    ALL 7 configurations are run for ALL 3 models (nothing is RF-only).
  * Configurations: control = H2(250); cluster_only(K); h2_cluster(K),
    K in {4,8,16} -> 7 configs x 3 models x 50 folds.
  * K is NOT selected on the external test - all three K are reported.
  * Holm family (confirmatory) = 27 tests: h2_cluster vs control,
    3 K x 3 models x 3 metrics -> step20_tests.csv (family column =
    "step20_h2cluster_vs_h2_27"). cluster_only vs control (27 more) is in the
    same file with family="descriptive_cluster_only" - DESCRIPTIVE ONLY.
  * Reproducibility (plan): split=0, K=8, RF; second pixel subsample
    (seed base 42+1000) and second KMeans random_state (42+1000) ->
    delta bacc + descriptor stability (Pearson r of the 11 patient features
    after Hungarian alignment of the two codebooks) -> step20_stability.csv.
  * Centroid plot: inverse PCA projection of the K=16 centroids of split 0
    back into the 151-channel SNV space -> results_step1/step20_centroids.png.

Cache: normalisation/step20_cache/ (restart-safe)
  pixel_pool.npz           SNV float32, padded 467x1000x151 + counts (~281 MB)
  pixel_pool_s1042.npz     the same pool built with seed base 42+1000 (stability)
  foldXX.npz               F4/F8/F16 (467 x K+3 patient features),
                           C4/C8/C16 (K x 151 inverse-PCA centroids),
                           S4/S8/S16 (mean patient shares) for split XX
                           = the plan's fold_codebooks/ + step20_features_by_fold/
  res_<variant>[_K<K>]_<model>.csv  50 fold metrics per configuration
                           (only written/read for the full 0:50 run)

Run from normalisation/:  ..\\venv\\Scripts\\python.exe -u step20_bag_of_words.py
  options: --splits 0:50 (default), --no-final (skip summary/tests/stability/
  plot/log - for smoke tests; result caches are only used for a full 0:50 run)

Outputs: results_step1/step20_folds.csv, step20_summary.csv,
         step20_tests.csv, step20_stability.csv, step20_centroids.png,
         + one entry appended to experiments_log.md (experiment_id=step20).
"""
import argparse
import time
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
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
CACHE = OUT / "step20_cache"
LOG = OUT.parent.parent / "experiments_log.md"
SEED = s1.SEED
SEED_ALT = SEED + 1000                 # stability: pool + KMeans seed
N_COMP = 10                            # PCA components (fixed)
K_LIST = (4, 8, 16)
PIX_MAX = 1000                         # pixels per patient (fixed)
METRICS = ("acc", "bacc", "f1")
MODELS = ("SVM", "RF", "XGBoost_balanced")
REF_BACC_RF_H2 = 0.3343                # step15a_folds.csv reference


def snv(S):
    return (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-12)


def make_models():
    """Protocol models (s1.make_models) with n_jobs=4 (perf rule of step 15+)."""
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


# ---------------------------------------------------------------- data ----
t_start = time.time()
CACHE.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)

ids, X, y, le = s1.load_all()
assert len(ids) == 467 and len(set(ids)) == 467, len(ids)
classes = list(le.classes_)

hdr = pd.read_csv(s1.FEATURES_DIR / s1.DATASETS["Med+ABCD"],
                  sep=s1.CSV_SEP, nrows=0).columns
n_spec = sum(c.startswith("wl_") for c in hdr)
abcd = X["Med+ABCD"][:, n_spec:]
z13 = np.load(OUT / "step13_features.npz")
tmed, disp = z13["tmed"], z13["disp"]
H2 = np.hstack([snv(tmed), abcd, disp]).astype(np.float64)
assert H2.shape == (467, 250), H2.shape
print(f"[data] ids={len(ids)} H2={H2.shape} classes={classes}", flush=True)

PIX = OUT.parent / "pixels"
z0 = np.load(PIX / f"{ids[0]}.npz")
WL = z0["wl"].astype(float)
assert WL.shape == (151,), WL.shape
print(f"[data] wavelength grid {WL[0]:.0f}..{WL[-1]:.0f} nm "
      f"step {WL[1]-WL[0]:.0f}", flush=True)

splits = s1.get_splits(y, OUT / "splits.json")
assert len(splits) == 50
n_train = float(np.mean([len(tr) for tr, _ in splits]))
n_test = float(np.mean([len(te) for _, te in splits]))
print(f"[data] 50 splits, mean train={n_train:.1f} test={n_test:.1f}",
      flush=True)


# ------------------------------------------------------- pixel pool -------
def build_pool(seed_base, cache_name):
    """Deterministic <=1000 px/patient subsample, row-wise SNV, float32.
    Returns (padded array 467x1000x151, counts 467)."""
    path = CACHE / cache_name
    if path.exists():
        z = np.load(path)
        print(f"[pool] loaded {path.name} {z['X'].shape} "
              f"({z['X'].nbytes/1e6:.0f} MB)", flush=True)
        return z["X"], z["counts"]
    Xp = np.zeros((len(ids), PIX_MAX, n_spec), dtype=np.float32)
    counts = np.zeros(len(ids), dtype=np.int32)
    for i, pid in enumerate(ids):
        zz = np.load(PIX / f"{pid}.npz")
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
        counts[i] = len(idx)
        if i % 100 == 0:
            print(f"[pool] {i}/{len(ids)} seed_base={seed_base}", flush=True)
    np.savez(path, X=Xp, counts=counts)
    print(f"[pool] saved {path.name}: mean px/patient={counts.mean():.0f} "
          f"min={counts.min()} max={counts.max()}", flush=True)
    return Xp, counts


pool, counts = build_pool(SEED, "pixel_pool.npz")


# ------------------------------------------------- per-fold features ------
FOLD_CACHE = {}


def get_fold(split):
    """Patient features + inverse centroids of a split (from cache or fit)."""
    if split in FOLD_CACHE:
        return FOLD_CACHE[split]
    path = CACHE / f"fold{split:02d}.npz"
    if path.exists():
        z = np.load(path)
        res = {K: (z[f"F{K}"], z[f"C{K}"], z[f"S{K}"]) for K in K_LIST}
        print(f"[fold {split:02d}] features loaded from cache", flush=True)
    else:
        t0 = time.time()
        tr, _ = splits[split]
        Xtr = np.vstack([pool[i] for i in tr])
        pca = PCA(n_components=N_COMP, random_state=SEED).fit(Xtr)
        Ztr = pca.transform(Xtr)
        Zpat = [pca.transform(pool[i]) for i in range(len(pool))]
        res = {}
        for K in K_LIST:
            km = MiniBatchKMeans(n_clusters=K, random_state=SEED + split,
                                 n_init=10)
            km.fit(Ztr)
            C = km.cluster_centers_
            C_inv = pca.inverse_transform(C)
            F = np.empty((len(pool), K + 3), dtype=np.float64)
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
            res[K] = (F, C_inv, share / len(pool))
        np.savez(path,
                 **{f"F{K}": res[K][0] for K in K_LIST},
                 **{f"C{K}": res[K][1] for K in K_LIST},
                 **{f"S{K}": res[K][2] for K in K_LIST})
        print(f"[fold {split:02d}] PCA+KMeans done in {time.time()-t0:.0f}s "
              f"(train px={len(Xtr)})", flush=True)
    FOLD_CACHE[split] = res
    return res


def matrix_for(variant, K, split):
    if variant == "control":
        return H2
    F = get_fold(split)[K][0]
    return F if variant == "cluster_only" else np.hstack([H2, F])


def run_variant(variant, K, mk, weighted):
    rows = []
    for k in range(S0, S1):
        M = matrix_for(variant, K, k)
        tr, te = splits[k]
        sc = StandardScaler().fit(M[tr])          # scaler fit on train only
        kw = {"sample_weight": compute_sample_weight("balanced", y[tr])} \
            if weighted else {}
        pred = mk().fit(sc.transform(M[tr]), y[tr], **kw).predict(
            sc.transform(M[te]))
        rows.append(dict(split=k,
                         acc=accuracy_score(y[te], pred),
                         bacc=balanced_accuracy_score(y[te], pred),
                         f1=f1_score(y[te], pred, average="macro",
                                     zero_division=0)))
    return rows


def res_file(variant, K, model):
    tag = "control" if variant == "control" else f"{variant}_K{K}"
    return CACHE / f"res_{tag}_{model}.csv"


# ------------------------------------------------------ classification ----
models = make_models()
configs = [("control", 0)] + [(v, K) for v in ("cluster_only", "h2_cluster")
                              for K in K_LIST]
fold_rows = []
for mname, (mk, weighted) in models.items():
    for variant, K in configs:
        fp = res_file(variant, K, mname)
        if FULL and fp.exists():
            df = pd.read_csv(fp)
            print(f"[clf] cached {variant}/K{K}/{mname}: {len(df)} folds",
                  flush=True)
        else:
            t0 = time.time()
            rows = run_variant(variant, K, mk, weighted)
            df = pd.DataFrame(rows)
            if FULL:
                df.to_csv(fp, index=False)
            print(f"[clf] {variant}/K{K}/{mname}: bacc={df.bacc.mean():.4f} "
                  f"({time.time()-t0:.0f}s)", flush=True)
        fold_rows += [dict(variant=variant, K=K, model=mname, **r)
                      for r in df.to_dict("records")]

folds = pd.DataFrame(fold_rows)
n_expect = len(models) * len(configs) * (S1 - S0)
assert len(folds) == n_expect, (len(folds), n_expect)
print(f"[clf] total {len(folds)} fold rows", flush=True)

# sanity: control RF+H2 must reproduce the 0.3343 reference
ctrl_rf = folds[(folds.variant == "control") & (folds.model == "RF")]
if len(ctrl_rf) == 50:
    print(f"[check] control RF+H2 bacc={ctrl_rf.bacc.mean():.4f} "
          f"(reference {REF_BACC_RF_H2}, "
          f"delta {ctrl_rf.bacc.mean()-REF_BACC_RF_H2:+.4f})", flush=True)

if not FULL:
    print(f"[smoke] splits {S0}:{S1} done, no result files written "
          f"({time.time()-t_start:.0f}s)", flush=True)
    raise SystemExit(0)

folds.to_csv(OUT / "step20_folds.csv", index=False)
print(f"[save] step20_folds.csv ({len(folds)} rows)", flush=True)

# ---------------------------------------------------------- summary -------
ctrl = folds[folds.variant == "control"].groupby("model")[list(METRICS)].mean()
summ_rows = []
for (variant, K, model), g in folds.groupby(["variant", "K", "model"],
                                             sort=False):
    row = dict(variant=variant, K=int(K), model=model)
    for met in METRICS:
        row[f"{met}_mean"] = g[met].mean()
        row[f"{met}_std"] = g[met].std(ddof=1)
    row["d_bacc_vs_control"] = g.bacc.mean() - ctrl.loc[model, "bacc"]
    summ_rows.append(row)
summ = pd.DataFrame(summ_rows)
summ.round(4).to_csv(OUT / "step20_summary.csv", index=False)
print("\n[summary] mean over 50 folds", flush=True)
print(summ.round(4).to_string(index=False), flush=True)

# ------------------------------------------------------------ tests -------
def make_tests(keys, family):
    rows = []
    for variant, K, model in keys:
        gv = folds[(folds.variant == variant) & (folds.K == K) &
                   (folds.model == model)].sort_values("split")
        gc = folds[(folds.variant == "control") &
                   (folds.model == model)].sort_values("split")
        assert len(gv) == len(gc) == 50, (variant, K, model, len(gv), len(gc))
        for met in METRICS:
            dm, tt, p = s1.corrected_ttest(gv[met].values, gc[met].values,
                                           n_train, n_test)
            rows.append(dict(variant=variant, K=int(K), model=model,
                             metric=met, delta=dm, t_stat=tt, p=p,
                             family=family))
    df = pd.DataFrame(rows)
    df["p_holm"] = multipletests(df.p, method="holm")[1]
    return df


tests_main = make_tests([("h2_cluster", K, m) for K in K_LIST for m in MODELS],
                        "step20_h2cluster_vs_h2_27")
tests_desc = make_tests([("cluster_only", K, m) for K in K_LIST for m in MODELS],
                        "descriptive_cluster_only")
tests = pd.concat([tests_main, tests_desc], ignore_index=True)
assert len(tests_main) == 27 and len(tests_desc) == 27, len(tests)
tests.round(6).to_csv(OUT / "step20_tests.csv", index=False)
n_sig = int((tests_main.p_holm < 0.05).sum())
print(f"\n[tests] Holm family 'step20_h2cluster_vs_h2_27': {n_sig}/27 "
      f"significant (p_holm<0.05); descriptive family 27 marked separately",
      flush=True)
cols = ["variant", "K", "model", "metric", "delta", "t_stat", "p", "p_holm",
        "family"]
print(tests.sort_values("p_holm")[cols].round(4).to_string(index=False),
      flush=True)

# --------------------------------------------------------- stability ------
def alt_features():
    """split=0, K=8 with a different pixel subsample seed AND KMeans seed."""
    pool_b, _ = build_pool(SEED_ALT, "pixel_pool_s1042.npz")
    tr, _ = splits[0]
    Xtr = np.vstack([pool_b[i] for i in tr])
    pca = PCA(n_components=N_COMP, random_state=SEED).fit(Xtr)
    Ztr = pca.transform(Xtr)
    km = MiniBatchKMeans(n_clusters=8, random_state=SEED_ALT, n_init=10)
    km.fit(Ztr)
    C_inv = pca.inverse_transform(km.cluster_centers_)
    C = km.cluster_centers_
    F = np.empty((len(pool_b), 11), dtype=np.float64)
    for i in range(len(pool_b)):
        Z = pca.transform(pool_b[i])
        d2 = ((Z[:, None, :] - C[None, :, :]) ** 2).sum(-1)
        lab = d2.argmin(1)
        d = np.sqrt(d2[np.arange(len(lab)), lab])
        f = np.bincount(lab, minlength=8).astype(float) / len(lab)
        nz = f > 0
        ent = float(-(f[nz] * np.log(f[nz])).sum())
        F[i] = np.concatenate([f, [ent, np.median(d), np.percentile(d, 90)]])
    return F, C_inv


def stability_one(variant, K, mk, weighted):
    FA, CA = get_fold(0)[K][0], get_fold(0)[K][1]
    FB, CB = alt_features()
    # Hungarian alignment of codebook B to codebook A (label switching)
    cost = np.linalg.norm(CA[:, None, :] - CB[None, :, :], axis=2)
    row, col = linear_sum_assignment(cost)
    assert (row == np.arange(K)).all(), row
    FB_ord = FB.copy()
    FB_ord[:, :K] = FB[:, col]
    match_d = cost[row, col]
    # descriptor stability: Pearson r per feature column over 467 patients
    rs = [float(np.corrcoef(FA[:, c], FB_ord[:, c])[0, 1])
          for c in range(K + 3)]
    # delta bacc on split 0
    bacc = {}
    for tag, F in (("A", FA), ("B", FB_ord)):
        M = H2 if variant == "control" else (
            F if variant == "cluster_only" else np.hstack([H2, F]))
        tr, te = splits[0]
        sc = StandardScaler().fit(M[tr])
        kw = {"sample_weight": compute_sample_weight("balanced", y[tr])} \
            if weighted else {}
        pred = mk().fit(sc.transform(M[tr]), y[tr], **kw).predict(
            sc.transform(M[te]))
        bacc[tag] = (accuracy_score(y[te], pred),
                     balanced_accuracy_score(y[te], pred),
                     f1_score(y[te], pred, average="macro", zero_division=0))
    return dict(split=0, K=K, model="RF", variant=variant,
                pool_seed_A=SEED, pool_seed_B=SEED_ALT,
                km_seed_A=SEED + 0, km_seed_B=SEED_ALT,
                acc_A=bacc["A"][0], acc_B=bacc["B"][0],
                bacc_A=bacc["A"][1], bacc_B=bacc["B"][1],
                delta_bacc=bacc["B"][1] - bacc["A"][1],
                f1_A=bacc["A"][2], f1_B=bacc["B"][2],
                feat_r_mean=float(np.mean(rs)),
                feat_r_median=float(np.median(rs)),
                feat_r_min=float(np.min(rs)),
                centroid_match_dist_mean=float(match_d.mean()))


mk_rf, w_rf = models["RF"]
stab_rows = [stability_one(v, 8, mk_rf, w_rf)
             for v in ("cluster_only", "h2_cluster")]
stab = pd.DataFrame(stab_rows)
stab.round(6).to_csv(OUT / "step20_stability.csv", index=False)
print("\n[stability] split=0, K=8, RF: seed 42 -> seed 1042", flush=True)
print(stab.round(4).to_string(index=False), flush=True)

# ------------------------------------------------------ centroid plot -----
F16, C16, S16 = get_fold(0)[16]
fig, ax = plt.subplots(figsize=(9.5, 5.2))
for j in range(16):
    ax.plot(WL, C16[j], lw=1.6, label=f"c{j} share={S16[j]:.2f}")
ax.set_xlabel("wavelength, nm")
ax.set_ylabel("SNV (inverse-PCA centroid)")
ax.set_title("Step 20: spectral words K=16 (split 0 codebook, 467 patients)")
ax.grid(alpha=0.3)
ax.legend(fontsize=7, ncol=2, loc="best")
fig.tight_layout()
fig.savefig(OUT / "step20_centroids.png", dpi=150)
plt.close(fig)
print(f"[save] step20_centroids.png (K=16, split 0)", flush=True)


def centroid_table(C, share):
    rows = []
    for j, c in enumerate(C):
        r = float(np.corrcoef(WL, c)[0, 1])
        imax, imin = int(c.argmax()), int(c.argmin())
        prom = float(c.max() - c.min())
        if r > 0.6:
            shape = "slope_up"
        elif r < -0.6:
            shape = "slope_down"
        elif 0 < imax < len(c) - 1 and prom >= 1.0 and \
                (c[imax] - max(c[0], c[-1])) >= 0.4 * prom:
            shape = f"peak_{int(WL[imax])}nm"
        else:
            shape = "plateau"
        rows.append(dict(cluster=j, share=round(float(share[j]), 3),
                         argmax_nm=int(WL[imax]), argmin_nm=int(WL[imin]),
                         r_vs_wl=round(r, 3), prominence=round(prom, 3),
                         shape=shape))
    return pd.DataFrame(rows)


print("\n[centroids] split 0, inverse-PCA (SNV space), mean patient share",
      flush=True)
for K in K_LIST:
    F_K, C_K, S_K = get_fold(0)[K]
    print(f"-- K={K}", flush=True)
    print(centroid_table(C_K, S_K).to_string(index=False), flush=True)

# --------------------------------------------------- experiments_log.md ---
best = summ[summ.variant == "h2_cluster"].sort_values("d_bacc_vs_control",
                                                       ascending=False).iloc[0]
try:
    entry = f"""
---

### 10.12.2026 — Шаг 20: Bag of Spectral Words (кластеризация пикселей)

| Поле | Значение |
|---|---|
| experiment_id | `step20` |
| Дата | 10.12.2026 |
| Гипотеза | Кодовая книга спектральных «слов» (MiniBatchKMeans по пикселям очага в PCA(10)-пространстве, обучающаяся внутри каждого внешнего train) даёт patient-признаки (доли f_k, энтропия, медиана/p90 расстояний до центроидов), дополняющие H2. |
| Данные | 467 пациентов, 50 внешних блоков `splits.json` (seed=42); подвыборка <=1000 пикселей/пациенту (seed=42+pid, без повторов) + SNV построчно; без StandardScaler перед PCA (SNV уже нормировал); PCA(10) и словарь K in {{4,8,16}} (MiniBatchKMeans, random_state=42+split, n_init=10) fit ТОЛЬКО на пикселях train-пациентов блока, словарь общий для train/test. |
| Результат | control RF+H2 bacc={ctrl_rf.bacc.mean():.4f} (эталон 0.3343); лучшая конфигурация H2+cluster: K={int(best.K)}/{best.model}, Δbacc vs control {best.d_bacc_vs_control:+.4f}; значимых после Холма (семейство 27) — {n_sig}. |
| Стабильность | split=0, K=8, RF, другой seed подвыборки и KMeans (1042): Δbacc={stab.delta_bacc.iloc[1]:+.4f} (h2_cluster), средняя корреляция дескрипторов r={stab.feat_r_mean.iloc[1]:.3f}. |
| Ограничения | K не выбирался по внешнему тесту (все три K в отчёте); семейство cluster-only — только описательное (family=`descriptive_cluster_only`); 467 пациентов участвовали в поиске гипотез. |
| Артефакты | `normalisation/step20_bag_of_words.py`; `results_step1/step20_folds.csv` (1050 строк), `step20_summary.csv`, `step20_tests.csv` (54 = 27 + 27), `step20_stability.csv`, `step20_centroids.png`; кэш `normalisation/step20_cache/` (пул пикселей, фолд-кодовые книги + patient-признаки, метрики по конфигурациям). |
"""
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(entry)
    print("[log] experiments_log.md updated (experiment_id=step20)", flush=True)
except Exception as exc:  # noqa: BLE001
    print(f"[log] FAILED to append: {exc}", flush=True)

print(f"\n[done] total {time.time()-t_start:.0f}s", flush=True)
