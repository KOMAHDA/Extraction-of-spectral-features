# -*- coding: utf-8 -*-
"""Step 19 (plan "Step 19. Extension of H2"): per-patient feature groups
A/B/C/D on top of H2, CV on the 50 fixed blocks, Holm family.

Part 1 -- features (per patient only, NO cross-patient fit -> no leakage).
Pixel data: normalisation/pixels/<pid>.npz (spectra N x 151, wl 450..750
step 2, row order = ids from s1.load_all(), verified below against
step13_features.npz tmed for ids[0]).
5% brightness trimming exactly as in step13: b = S.mean(1),
lo, hi = percentile(b, [5, 95]), T = S[(b >= lo) & (b <= hi)];
if len(T) < 20: T = S.

Group A (93 = 31 ch x 3), order [mad_31, p05_31, p95_31]:
  MAD = median(|x - median(x)|) per channel, p05, p95 per channel,
  every 5th channel (channels 0,5,...,150 -> 31). Asymmetry/kurtosis NOT
  computed (plan: "separately after outlier control", out of scope).

Group B (3 per version), order [theta_median, theta_p90, theta_iqr]:
  theta_j = arccos(clip(<x_j, m> / (||x_j|| * ||m||), -1, 1)) for every
  trimmed pixel x_j against the patient's median spectrum m; statistics
  over pixels: median, p90, IQR = p75 - p25.
  TWO versions, kept as SEPARATE variants (never summed):
    B_raw  -- raw spectra, m = median(T, 0);
    B_snv  -- per-pixel SNV (row-wise, step13 snv), m = SNV(median(T, 0)).

Group C (62 = 31 ch x 2), order [dmedian_31, diqr_31]:
  Savitzky-Golay (scipy.signal.savgol_filter, window 11, polyorder 2,
  deriv=1, delta=2.0) along the wavelength axis of every trimmed pixel ->
  first derivative per nm; median and IQR (p75-p25) over pixels at every
  5th channel -> 2 x 31 = 62.

Group D (17), exact set:
  1) evr1..evr5   -- explained_variance_ratio_ of PCA(5) fitted on THIS
                     patient's trimmed pixels (patient-level transform,
                     no cross-patient fit)                         (5)
  2) cum1..cum3   -- cumulative share of the first 1/2/3 components
                     (cum1 == evr1 by construction; kept to match the
                     plan's "share of variance of the first 3")     (3)
  3) pc{k}_med, pc{k}_iqr for k = 1..3 -- median and IQR of the projected
                     pixels on the first 3 principal components     (6)
  4) eig1..eig3   -- top-3 eigenvalues of the pixel covariance
                     np.cov(T.T) (raw, scale-bearing; PCA components use
                     sklearn's deterministic svd_flip)             (3)
  total 5 + 3 + 6 + 3 = 17 (the plan's "~14 + ~3").

Output: results_step1/step19_features.npz (keys A, B_raw, B_snv, C, D, wl)
        results_step1/step19_feature_dictionary.csv
  -- cached: a rerun loads them instead of recomputing.

Part 2 -- CV on the same 50 blocks (results_step1/splits.json, 467
patients, seed=42), StandardScaler fit on train only. 6 configs x 3 models
x 50 folds = 900:
    H2 (control, recomputed = reference, 250 feats), H2+A, H2+B_raw,
    H2+B_snv, H2+C, H2+D
models: SVM, RF (n_jobs=4), XGBoost_balanced (n_jobs=4,
sample_weight="balanced" from y[tr]). All other hyperparameters are the
protocol ones (step1_protocol.make_models); only n_jobs is pinned to 4
(plan note after wave 1-2). Each config+model is cached as
results_step1/step19_cache/<variant>__<model>.csv (50 rows), so restarts
resume from cache.
Outputs: results_step1/step19_folds.csv, step19_summary.csv

Part 3 -- tests: 5 new variants x 3 models x 3 metrics = 45 corrected
t-tests (Nadeau-Bengio, s1.corrected_ttest) vs the H2 control.
Holm families (plan section 2.3 said 4 groups x 3 x 3 = 36; group B has
TWO variants here -> 45 tests actually performed, correction over 45 is
the stricter/valid one):
  p_holm        -- Holm over all 45 (family "step19_45");
  p_holm_plan36 -- Holm over the plan's 36 (A, B_raw, C, D; B_snv flagged
                   in_plan36=0), for comparability with the plan's number.
Selection rule (plan): a variant is "perspective" if delta bacc >= 0.01
in at least 2 of 3 models (group B passes if either of its variants
passes). If >= 2 perspective groups: build ONE post-hoc combo
H2 + best variant of each perspective group (best = largest mean delta
bacc across the 3 models) and evaluate it; combo test rows are marked
family="combo_posthoc" (Holm over their own 9) and are NOT part of the
main family.

Run from normalisation/:
    ..\\venv\\Scripts\\python.exe -u step19_extend_h2.py [--smoke]
Outputs: results_step1/step19_features.npz, step19_feature_dictionary.csv,
         step19_folds.csv, step19_summary.csv, step19_tests.csv,
         results_step1/step19_cache/*.csv
"""
import argparse
import time
import warnings

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight
from statsmodels.stats.multitest import multipletests
from xgboost import XGBClassifier

import step1_protocol as s1

warnings.filterwarnings("ignore")

OUT = s1.RESULTS_DIR
PIX = OUT.parent / "pixels"
WL = 450 + 2 * np.arange(151)          # 450..750 nm, step 2
N_SPEC = 151
METRICS = ("acc", "bacc", "f1")
EPS = 1e-12
NEW_VARIANTS = ("H2+A", "H2+B_raw", "H2+B_snv", "H2+C", "H2+D")
GROUP_OF = {"H2": "control", "H2+A": "A", "H2+B_raw": "B", "H2+B_snv": "B",
            "H2+C": "C", "H2+D": "D", "H2+combo": "combo"}
BLOCK_OF = {"H2+A": "A", "H2+B_raw": "B_raw", "H2+B_snv": "B_snv",
            "H2+C": "C", "H2+D": "D"}
# reference values (step15a_summary.csv / report v9)
REF_BACC = {"SVM": 0.3062, "RF": 0.3343, "XGBoost_balanced": 0.3201}


def snv(S):
    """Row-wise SNV, identical to step13_features.snv."""
    return (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-12)


def trim5(S):
    """5% brightness trimming exactly as in step13_features.py."""
    b = S.mean(1)
    lo, hi = np.percentile(b, [5, 95])
    T = S[(b >= lo) & (b <= hi)]
    if len(T) < 20:
        T = S
    return T


def angle_stats(X, m):
    """[median, p90, IQR] of spectral angles theta of rows of X to m."""
    den = np.linalg.norm(X, axis=1) * max(float(np.linalg.norm(m)), EPS)
    den = np.maximum(den, EPS)
    th = np.arccos(np.clip((X @ m) / den, -1.0, 1.0))
    q25, q75, q90 = np.percentile(th, [25, 75, 90])
    return np.array([np.median(th), q90, q75 - q25])


def pca_stats(T):
    """Group D, 17 features (see docstring)."""
    pca = PCA(n_components=5, random_state=s1.SEED).fit(T)
    evr = pca.explained_variance_ratio_
    cum = np.cumsum(evr)[:3]
    Z = pca.transform(T)[:, :3]
    pc = []
    for k in range(3):
        q25, q75 = np.percentile(Z[:, k], [25, 75])
        pc += [float(np.median(Z[:, k])), float(q75 - q25)]
    eig = np.linalg.eigvalsh(np.cov(T.T))[::-1][:3]
    return np.concatenate([evr, cum, np.asarray(pc, dtype=float), eig])


def feature_names():
    """Names matching the exact block order of every group."""
    w5 = WL[::5]
    names = ([(f"A_mad_{int(w)}nm") for w in w5]
             + [(f"A_p05_{int(w)}nm") for w in w5]
             + [(f"A_p95_{int(w)}nm") for w in w5])
    names += ["Braw_theta_median", "Braw_theta_p90", "Braw_theta_iqr"]
    names += ["Bsnv_theta_median", "Bsnv_theta_p90", "Bsnv_theta_iqr"]
    names += ([f"C_dmed_{int(w)}nm" for w in w5]
              + [f"C_diqr_{int(w)}nm" for w in w5])
    names += ([f"D_evr{k}" for k in range(1, 6)]
              + [f"D_cum{k}" for k in range(1, 4)]
              + [f"D_pc{k}_{s}" for k in (1, 2, 3) for s in ("med", "iqr")]
              + [f"D_eig{k}" for k in range(1, 4)])
    return names


def build_features(ids, n):
    """Load cached step19_features.npz or compute groups for all patients."""
    cache = OUT / "step19_features.npz"
    expected = dict(A=(n, 93), B_raw=(n, 3), B_snv=(n, 3),
                    C=(n, 62), D=(n, 17), wl=(N_SPEC,))
    if cache.exists():
        z = np.load(cache)
        ok = all(k in z.files and z[k].shape == expected[k]
                 for k in expected)
        if ok:
            print(f"[feat] loaded from cache {cache.name}: "
                  + ", ".join(f"{k}{z[k].shape}" for k in expected), flush=True)
            return (z["A"], z["B_raw"], z["B_snv"], z["C"], z["D"], z["wl"])
        print("[feat] cache shape mismatch -> rebuilding", flush=True)

    A, B_raw, B_snv, C, D = [], [], [], [], []
    wl_ref = None
    t0 = time.time()
    for i, pid in enumerate(ids):
        z = np.load(PIX / f"{pid}.npz")
        S = z["spectra"].astype(np.float64)
        wl = z["wl"]
        if wl_ref is None:
            wl_ref = wl
            assert np.allclose(wl, WL), f"wl grid mismatch: {wl[:3]}..{wl[-1]}"
        T = trim5(S)
        med = np.median(T, 0)

        # --- A: MAD, p05, p95 per channel, every 5th channel
        mad = np.median(np.abs(T - med), 0)
        p05, p95 = np.percentile(T, [5, 95], axis=0)
        A.append(np.concatenate([mad[::5], p05[::5], p95[::5]]))

        # --- B: spectral angles to the median spectrum, raw and SNV
        B_raw.append(angle_stats(T, med))
        B_snv.append(angle_stats(snv(T), snv(med[None, :])[0]))

        # --- C: Savitzky-Golay 1st derivative -> median/IQR, every 5th ch
        d1 = savgol_filter(T, window_length=11, polyorder=2,
                           deriv=1, axis=1, delta=2.0)
        q25, q75 = np.percentile(d1, [25, 75], axis=0)
        C.append(np.concatenate([np.median(d1, 0)[::5], (q75 - q25)[::5]]))

        # --- D: patient-level PCA(5) + covariance eigenvalues
        D.append(pca_stats(T))

        if i % 50 == 0:
            print(f"[feat] {i}/{len(ids)} ({time.time()-t0:.0f}s)", flush=True)

    out = dict(A=np.array(A), B_raw=np.array(B_raw), B_snv=np.array(B_snv),
               C=np.array(C), D=np.array(D), wl=wl_ref)
    for k, sh in expected.items():
        assert out[k].shape == sh, (k, out[k].shape, sh)
        assert np.isfinite(out[k]).all(), f"non-finite values in {k}"
    np.savez(cache, **out)
    print(f"[feat] saved {cache.name} in {time.time()-t0:.0f}s: "
          + ", ".join(f"{k}{out[k].shape}" for k in expected), flush=True)
    return out["A"], out["B_raw"], out["B_snv"], out["C"], out["D"], out["wl"]


def make_runs():
    """Protocol hyperparameters; RF/XGB pinned to n_jobs=4 (plan note)."""
    return {
        "SVM": (lambda: SVC(kernel="rbf", C=1.0, gamma="scale",
                            class_weight="balanced", random_state=s1.SEED),
                False),
        "RF": (lambda: RandomForestClassifier(
            n_estimators=200, class_weight="balanced",
            random_state=s1.SEED, n_jobs=4), False),
        "XGBoost_balanced": (lambda: XGBClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=5,
            subsample=0.8, colsample_bytree=0.8, objective="multi:softprob",
            eval_metric="mlogloss", random_state=s1.SEED, n_jobs=4), True),
    }


def run_variant(M, mk, weighted, splits, y):
    rows = []
    for k, (tr, te) in enumerate(splits):
        sc = StandardScaler().fit(M[tr])           # scaler fit on train only
        kw = {"sample_weight": compute_sample_weight("balanced", y[tr])} \
            if weighted else {}
        pred = mk().fit(sc.transform(M[tr]), y[tr], **kw).predict(
            sc.transform(M[te]))
        rows.append({"split": k,
                     "acc": accuracy_score(y[te], pred),
                     "bacc": balanced_accuracy_score(y[te], pred),
                     "f1": f1_score(y[te], pred, average="macro",
                                    zero_division=0)})
    return pd.DataFrame(rows)


def get_folds(vname, mname, M, mk, weighted, splits, y, cdir):
    """Run one config, cached per (variant, model); restart resumes."""
    cdir.mkdir(parents=True, exist_ok=True)
    f = cdir / f"{vname.replace('+', '_')}__{mname}.csv"
    if f.exists():
        df = pd.read_csv(f)
        if len(df) == len(splits) and set(df["split"]) == set(range(len(splits))):
            return df.sort_values("split").reset_index(drop=True), True
    df = run_variant(M, mk, weighted, splits, y)
    df.to_csv(f, index=False)
    return df, False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true",
                    help="features + 2 blocks only, separate cache dir")
    a = ap.parse_args()
    t_start = time.time()
    OUT.mkdir(parents=True, exist_ok=True)

    # ---------------- data ----------------
    ids, X, y, le = s1.load_all()
    n = len(ids)
    assert n == 467 and len(set(ids)) == 467, (n, len(set(ids)))
    hdr = pd.read_csv(s1.FEATURES_DIR / s1.DATASETS["Med+ABCD"],
                      sep=s1.CSV_SEP, nrows=0).columns
    n_spec = sum(c.startswith("wl_") for c in hdr)
    assert n_spec == N_SPEC, n_spec
    abcd = X["Med+ABCD"][:, n_spec:]
    assert abcd.shape == (n, 6), abcd.shape

    z13 = np.load(OUT / "step13_features.npz")
    tmed, disp = z13["tmed"], z13["disp"]
    assert tmed.shape == (n, N_SPEC) and disp.shape == (n, 93), \
        (tmed.shape, disp.shape)

    # row-order check: recompute the trimmed median of ids[0] from pixels
    zp = np.load(PIX / f"{ids[0]}.npz")
    assert np.allclose(zp["wl"], WL), "wl grid in pixels != 450..750 step2"
    T0 = trim5(zp["spectra"].astype(np.float64))
    d0 = float(np.abs(np.median(T0, 0) - tmed[0]).max())
    print(f"[check] pixels order vs step13 tmed (ids[0]={ids[0]}): "
          f"max|diff|={d0:.3g} ({'OK' if d0 < 1e-6 else 'MISMATCH'})", flush=True)
    if d0 >= 1e-6:
        print("[stop] pixels/*.npz rows are not in load_all order", flush=True)
        raise SystemExit(2)

    H2 = np.hstack([snv(tmed), abcd, disp])
    assert H2.shape == (n, 250), H2.shape
    print(f"[feat] H2 control: {H2.shape} = snv(tmed)151 + abcd6 + disp93",
          flush=True)

    # ---------------- part 1: feature groups ----------------
    A, B_raw, B_snv, C, D, wl = build_features(ids, n)
    blocks = {"A": A, "B_raw": B_raw, "B_snv": B_snv, "C": C, "D": D}
    print("[feat] ranges (min / mean / max):")
    for k, M in blocks.items():
        print(f"  {k:6s} shape={str(M.shape):12s} "
              f"min={M.min():12.5g} mean={np.mean(M):12.5g} "
              f"max={M.max():12.5g} nan={int(np.isnan(M).sum())} "
              f"inf={int(np.isinf(M).sum())}", flush=True)

    names = feature_names()
    assert len(names) == 93 + 3 + 3 + 62 + 17, len(names)
    dic = pd.DataFrame({
        "group": (["A"] * 93 + ["B_raw"] * 3 + ["B_snv"] * 3
                  + ["C"] * 62 + ["D"] * 17),
        "index": list(range(len(names))), "name": names})
    dic.to_csv(OUT / "step19_feature_dictionary.csv", index=False)
    print(f"[save] step19_feature_dictionary.csv ({len(dic)} rows)", flush=True)

    variants = {"H2": H2}
    for v, g in BLOCK_OF.items():
        variants[v] = np.hstack([H2, blocks[g]])
        assert np.isfinite(variants[v]).all(), v
        print(f"[var] {v:11s} {variants[v].shape}", flush=True)

    splits = s1.get_splits(y, OUT / "splits.json")
    assert len(splits) == 50, len(splits)
    n_train = float(np.mean([len(tr) for tr, _ in splits]))
    n_test = float(np.mean([len(te) for _, te in splits]))
    runs = make_runs()

    if a.smoke:
        print("[smoke] blocks 0:2, cache dir step19_cache_smoke", flush=True)
        for mname, (mk, w) in runs.items():
            for vname, M in variants.items():
                t0 = time.time()
                df, cached = get_folds(vname, mname, M, mk, w, splits[:2], y,
                                       OUT / "step19_cache_smoke")
                print(f"[smoke] {vname:11s} {mname:17s} "
                      f"bacc={df.bacc.mean():.4f} "
                      f"({time.time()-t0:.1f}s, {'cache' if cached else 'fit'})",
                      flush=True)
        print(f"[smoke] done in {time.time()-t_start:.0f}s", flush=True)
        return

    # ---------------- part 2: CV, 6 configs x 3 models x 50 blocks --------
    fold_rows = []
    for mname, (mk, w) in runs.items():
        for vname, M in variants.items():
            t0 = time.time()
            df, cached = get_folds(vname, mname, M, mk, w, splits, y,
                                   OUT / "step19_cache")
            fold_rows += [dict(variant=vname, model=mname, **r)
                          for r in df.to_dict("records")]
            print(f"[cv] {vname:11s} {mname:17s} acc={df.acc.mean():.4f} "
                  f"bacc={df.bacc.mean():.4f} f1={df.f1.mean():.4f} "
                  f"({time.time()-t0:.0f}s, {'cache' if cached else 'fit'})",
                  flush=True)
    folds = pd.DataFrame(fold_rows)
    n_base = 6 * 3 * 50
    assert len(folds) == n_base, len(folds)

    ctrl = (folds[folds.variant == "H2"].groupby("model")[list(METRICS)]
            .mean())
    print("[control] H2 recomputed vs reference (step15a):", flush=True)
    for mname in runs:
        b = float(ctrl.loc[mname, "bacc"])
        print(f"  {mname:17s} bacc={b:.4f} ref={REF_BACC[mname]:.4f} "
              f"diff={b - REF_BACC[mname]:+.4f}", flush=True)

    def make_summary(fr):
        cf = fr[fr.variant == "H2"].groupby("model")[list(METRICS)].mean()
        rows = []
        for (v, m), g in fr.groupby(["variant", "model"], sort=False):
            row = dict(variant=v, group=GROUP_OF[v], model=m,
                       n_folds=len(g), n_features=int(variants[v].shape[1]))
            for met in METRICS:
                row[f"{met}_mean"] = g[met].mean()
                row[f"{met}_std"] = g[met].std(ddof=1)
            row["d_bacc_vs_H2"] = g["bacc"].mean() - cf.loc[m, "bacc"]
            rows.append(row)
        return pd.DataFrame(rows)

    summ = make_summary(folds)
    summ.round(4).to_csv(OUT / "step19_summary.csv", index=False)
    print("\n[summary] (50 blocks, mean over splits)", flush=True)
    print(summ.round(4).to_string(index=False), flush=True)

    # ---------------- part 3: tests (45) + selection rule ----------------
    def one_test(gv, gc, v, m, met, family, in_plan36):
        dm, tt, p = s1.corrected_ttest(gv[met].to_numpy(),
                                       gc[met].to_numpy(), n_train, n_test)
        return dict(variant=v, group=GROUP_OF[v], model=m, metric=met,
                    new_mean=gv[met].mean(), ctrl_mean=gc[met].mean(),
                    delta=dm, t=tt, p=p, family=family,
                    in_plan36=int(in_plan36))

    test_rows = []
    for v in NEW_VARIANTS:
        for m in runs:
            gv = folds[(folds.variant == v) & (folds.model == m)].sort_values(
                "split")
            gc = folds[(folds.variant == "H2") & (folds.model == m)].sort_values(
                "split")
            assert len(gv) == len(gc) == 50, (v, m, len(gv), len(gc))
            for met in METRICS:
                test_rows.append(one_test(gv, gc, v, m, met, "step19_45",
                                          v != "H2+B_snv"))
    tests = pd.DataFrame(test_rows)
    assert len(tests) == 45, len(tests)
    tests["p_holm"] = multipletests(tests.p, method="holm")[1]
    tests["p_holm_plan36"] = np.nan
    m36 = tests.in_plan36 == 1
    assert int(m36.sum()) == 36, int(m36.sum())
    tests.loc[m36, "p_holm_plan36"] = multipletests(
        tests.loc[m36, "p"], method="holm")[1]

    # selection rule: delta bacc >= 0.01 in >= 2 of 3 models
    piv = (summ[summ.variant.isin(NEW_VARIANTS)]
           .pivot(index="variant", columns="model", values="d_bacc_vs_H2"))
    n_pass = (piv >= 0.01).sum(axis=1)
    persp_variants = [v for v in NEW_VARIANTS if n_pass.get(v, 0) >= 2]
    persp_groups = sorted({GROUP_OF[v] for v in persp_variants})
    print("\n[rule] delta bacc vs H2 (need >= 0.01 in >= 2 of 3 models):",
          flush=True)
    print(piv.round(4).to_string(), flush=True)
    for v in NEW_VARIANTS:
        print(f"  {v:11s} pass_models={int(n_pass.get(v, 0))}/3 -> "
              f"{'PERSPECTIVE' if v in persp_variants else 'no'}", flush=True)
    print(f"[rule] perspective groups ({len(persp_groups)}): "
          f"{persp_groups or 'none'}", flush=True)

    # ---------------- post-hoc combo (if >= 2 perspective groups) --------
    if len(persp_groups) >= 2:
        best = {}
        for g in persp_groups:
            cands = [v for v in persp_variants if GROUP_OF[v] == g]
            best[g] = max(cands, key=lambda v: float(piv.loc[v].mean()))
        combo_parts = [blocks[BLOCK_OF[best[g]]] for g in sorted(best)]
        combo_M = np.hstack([H2] + combo_parts)
        comp = " + ".join(sorted(best.values()))
        print(f"\n[combo] H2 + {comp} -> {combo_M.shape} "
              f"(family=combo_posthoc)", flush=True)
        for mname, (mk, w) in runs.items():
            t0 = time.time()
            df, cached = get_folds("H2+combo", mname, combo_M, mk, w,
                                   splits, y, OUT / "step19_cache")
            fold_rows += [dict(variant="H2+combo", model=mname, **r)
                          for r in df.to_dict("records")]
            print(f"[cv] {'H2+combo':11s} {mname:17s} "
                  f"acc={df.acc.mean():.4f} bacc={df.bacc.mean():.4f} "
                  f"f1={df.f1.mean():.4f} "
                  f"({time.time()-t0:.0f}s, {'cache' if cached else 'fit'})",
                  flush=True)
            gv = df.sort_values("split")
            gc = folds[(folds.variant == "H2") & (folds.model == mname)]
            gc = gc.sort_values("split")
            assert len(gc) == 50
            for met in METRICS:
                test_rows.append(one_test(gv, gc, "H2+combo", mname, met,
                                          "combo_posthoc", False))
        tests = pd.DataFrame(test_rows)
        # Holm within the combo family (its own 9), main 45 unchanged
        mc = tests.family == "combo_posthoc"
        assert int(mc.sum()) == 9, int(mc.sum())
        tests.loc[mc, "p_holm"] = multipletests(
            tests.loc[mc, "p"], method="holm")[1]
        tests.loc[mc, "p_holm_plan36"] = np.nan
        tests.loc[mc, "in_plan36"] = 0

    folds = pd.DataFrame(fold_rows)
    folds.to_csv(OUT / "step19_folds.csv", index=False)
    summ = make_summary(folds)
    summ.round(4).to_csv(OUT / "step19_summary.csv", index=False)
    tests.round(6).to_csv(OUT / "step19_tests.csv", index=False)

    print("\n[summary] final (incl. combo if any)", flush=True)
    print(summ.round(4).to_string(index=False), flush=True)
    cols = ["variant", "group", "model", "metric", "delta", "p",
            "p_holm", "p_holm_plan36", "family"]
    print("\n[tests] sorted by p_holm (family step19_45 + combo_posthoc):",
          flush=True)
    print(tests.sort_values("p_holm")[cols].round(4).to_string(index=False),
          flush=True)
    main45 = tests[tests.family == "step19_45"]
    print(f"\n[tests] Holm over 45: significant p_holm<0.05 = "
          f"{int((main45.p_holm < 0.05).sum())}/45; plan-36 significant "
          f"p_holm_plan36<0.05 = "
          f"{int((main45.p_holm_plan36 < 0.05).sum())}/36; "
          f"raw p<0.05 = {int((main45.p < 0.05).sum())}/45", flush=True)
    combo_rows = tests[tests.family == "combo_posthoc"]
    if len(combo_rows):
        print(f"[tests] combo (post-hoc, own Holm over 9): significant = "
              f"{int((combo_rows.p_holm < 0.05).sum())}/9", flush=True)
    print(f"\n[saved] step19_folds.csv ({len(folds)} rows), "
          f"step19_summary.csv ({len(summ)} rows), "
          f"step19_tests.csv ({len(tests)} rows)", flush=True)
    print(f"[done] total {time.time()-t_start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
