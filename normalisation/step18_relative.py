# -*- coding: utf-8 -*-
"""
Step 18: relative features "lesion vs healthy skin" + CV experiment.

Part 1 -- 4 transforms for every patient of the 466-patient cohort
(L = raw lesion median spectrum from load_all(), H = raw skin spectrum
from skin_norm/skin_spectra_v2.csv, both on the 8-bit scale):

    t1_diff  = L - H
    t2_ratio = L / (H + eps)
    t3_log   = ln((H + eps) / (L + eps))
    t4_nd    = (L - H) / (L + H + eps)

eps = 1.0 fixed (8-bit measurement scale).  No SNV on the transforms:
the scale is handled by StandardScaler fitted inside each CV fold.
L and H are joined BY Patient_ID (the two tables have different order);
the wavelength grids are matched by name: skin_<w>nm <-> wl_1..wl_151
with w = 450 + 2*i (i = 0..150), verified against pixels/<id>.npz "wl".

Output 1: skin_norm/relative_features.csv
    columns: Patient_ID, then 4 blocks x 151 columns:
    t1_450nm .. t1_750nm, t2_450nm .. t2_750nm, t3_*, t4_*
    (prefix t1..t4 = transform, suffix = wavelength in nm).

Part 2 -- CV on the same 50 fixed blocks (results_step1/splits.json,
467 rows) with patient 675495 (rejected_final, NE) removed and indices
remapped -> 466 patients; every train/test block must contain all 8
classes (checked).  Variants x models:
    control      = H2 (250 features, refitted on the same 466)
    H2 + T_k     = H2(250) + transform(151) = 401
    T_only       = transform (151)
    models: SVM, RF, XGBoost_balanced (sample_weight="balanced" on train)
Control is computed ONCE per model and reused for all transforms.
Holm family = 18 tests per transform (2 variants x 3 models x 3 metrics).

Part 3 -- sensitivity: control vs H2+T_k on RF only, cohort without the
recovered_lowconf patients (family marked in the "family" column,
Holm by 4 within each metric).

Run from normalisation/:  ..\\venv\\Scripts\\python.exe -u step18_relative.py
Outputs: skin_norm/relative_features.csv,
         results_step1/step18_folds.csv, step18_summary.csv,
         step18_tests.csv, step18_coverage.csv, step18_qc.csv,
         results_step1/step18_folds_no_lowconf.csv,
         results_step1/step18_tests_no_lowconf.csv
"""
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from statsmodels.stats.multitest import multipletests

import step1_protocol as s1

warnings.filterwarnings("ignore")

ROOT = s1.RESULTS_DIR.parent.parent          # .../Extraction-of-spectral-features
SKIN_CSV = ROOT / "skin_norm" / "skin_spectra_v2.csv"
REL_CSV = ROOT / "skin_norm" / "relative_features.csv"
OUT = s1.RESULTS_DIR

EPS = 1.0                                   # fixed, 8-bit scale
GOOD_STATUS = ("ok", "recovered", "recovered_lowconf")
EXCL_ID = "675495"                          # rejected_final (NE, scalp with hair)
WL = 450 + 2 * np.arange(151)               # 450..750 nm, step 2
N_SPEC = 151
METRICS = ("acc", "bacc", "f1")
TRANSFORMS = ("t1_diff", "t2_ratio", "t3_log", "t4_nd")
TPREFIX = {"t1_diff": "t1", "t2_ratio": "t2", "t3_log": "t3", "t4_nd": "t4"}


def snv(S):
    return (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-12)


def remap_splits(splits, drop, n_total):
    """Remove patients (old indices) from every block and reindex."""
    drop = set(drop)
    mp, new = {}, 0
    for old in range(n_total):
        if old in drop:
            continue
        mp[old] = new
        new += 1
    out = []
    for tr, te in splits:
        tr2 = np.array([mp[j] for j in tr if j not in drop])
        te2 = np.array([mp[j] for j in te if j not in drop])
        out.append((tr2, te2))
    return out


def check_classes(splits, yv, tag):
    bad = 0
    for k, (tr, te) in enumerate(splits):
        ntr, nte = len(np.unique(yv[tr])), len(np.unique(yv[te]))
        if ntr != 8 or nte != 8:
            bad += 1
            print(f"  [!] {tag} split {k}: classes train={ntr} test={nte}")
    print(f"[check] {tag}: {len(splits)} splits, blocks without all 8 classes: {bad}")
    return bad


def run_variant(M, mk, weighted, splits, yv):
    rows = []
    for k, (tr, te) in enumerate(splits):
        sc = StandardScaler().fit(M[tr])            # scaler fit on train only
        kw = {"sample_weight": compute_sample_weight("balanced", yv[tr])} if weighted else {}
        pred = mk().fit(sc.transform(M[tr]), yv[tr], **kw).predict(sc.transform(M[te]))
        rows.append({"split": k,
                     "acc": accuracy_score(yv[te], pred),
                     "bacc": balanced_accuracy_score(yv[te], pred),
                     "f1": f1_score(yv[te], pred, average="macro", zero_division=0)})
    return pd.DataFrame(rows)


def make_tests(folds, keys, n_train, n_test, family_fn):
    """corrected t-test variant vs control; Holm inside each family."""
    fam = {}
    for t, v, m in keys:
        gv = folds[(folds.t == t) & (folds.variant == v) & (folds.model == m)].sort_values("split")
        gc = folds[(folds.t == "control") & (folds.model == m)].sort_values("split")
        assert len(gv) == len(gc) and len(gv) > 0, (t, v, m, len(gv), len(gc))
        for met in METRICS:
            dm, tt, p = s1.corrected_ttest(gv[met].values, gc[met].values, n_train, n_test)
            fam.setdefault(family_fn(t, v, m, met), []).append(
                dict(t=t, variant=v, model=m, metric=met, delta=dm, t_stat=tt, p=p,
                     family=family_fn(t, v, m, met)))
    rows = []
    for _, rs in fam.items():
        adj = multipletests([r["p"] for r in rs], method="holm")[1]
        for r, a in zip(rs, adj):
            r["p_holm"] = a
        rows.extend(rs)
    return pd.DataFrame(rows)


def main():
    t_start = time.time()
    OUT.mkdir(parents=True, exist_ok=True)

    # ---------------- data ----------------
    ids, X, y, le = s1.load_all()
    assert len(ids) == 467 and len(set(ids)) == 467

    sk = pd.read_csv(SKIN_CSV)
    sk["Patient_ID"] = sk["Patient_ID"].astype(str)
    assert sk["Patient_ID"].is_unique, "duplicate Patient_ID in skin file"
    skin_cols = [f"skin_{w}nm" for w in WL]
    assert all(c in sk.columns for c in skin_cols), "skin wavelength grid mismatch"
    sk_i = sk.set_index("Patient_ID")

    missing = [i for i in ids if i not in sk_i.index]
    assert not missing, f"ids without skin row: {missing}"
    extra = sorted(set(sk_i.index) - set(ids))
    print(f"[join] features ids={len(ids)}, skin rows={len(sk)}, "
          f"ids not in skin={len(missing)}, skin not in features={extra}")

    # class labels must agree (join-by-id sanity check)
    cls_feat = le.inverse_transform(y)
    mism = [i for i, c in zip(ids, cls_feat) if str(sk_i.loc[i, "class"]) != str(c)]
    assert not mism, f"class mismatch skin vs features: {mism}"
    print("[join] class labels agree for all 467 ids")

    assert sk_i.loc[EXCL_ID, "status"] == "rejected_final", "EXCL_ID is not rejected_final"
    status = sk_i["status"].reindex(ids)
    keep_mask = np.array([i != EXCL_ID for i in ids])
    assert set(status[keep_mask]) <= set(GOOD_STATUS), \
        f"unexpected statuses: {sorted(set(status[keep_mask]) - set(GOOD_STATUS))}"
    idx_keep = np.flatnonzero(keep_mask)                   # 467 -> 466
    ids466 = [ids[i] for i in idx_keep]
    y466 = y[idx_keep]
    print(f"[cohort] 466 = 467 - {EXCL_ID}; status counts:\n"
          f"{status[keep_mask].value_counts().to_string()}")

    # ---------------- part 1: transforms ----------------
    L_full = X["Med+ABCD"][:, :N_SPEC].astype(float)       # lesion medians, raw
    H_full = sk_i.loc[ids, skin_cols].to_numpy(dtype=float)
    assert L_full.shape == H_full.shape == (467, N_SPEC)
    print(f"[raw] L: min={L_full.min():.1f} max={L_full.max():.1f} "
          f"nonpositive={int((L_full <= 0).sum())} nan={int(np.isnan(L_full).sum())}")
    print(f"[raw] H: min={H_full.min():.1f} max={H_full.max():.1f} "
          f"nonpositive={int((H_full <= 0).sum())} nan={int(np.isnan(H_full).sum())} "
          f"(patients with any H<=0: {int((H_full <= 0).any(axis=1).sum())}) -> eps={EPS} fixed")

    L, H = L_full[idx_keep], H_full[idx_keep]
    T = {
        "t1_diff": L - H,
        "t2_ratio": L / (H + EPS),
        "t3_log": np.log((H + EPS) / (L + EPS)),
        "t4_nd": (L - H) / (L + H + EPS),
    }
    for k, v in T.items():
        assert v.shape == (466, N_SPEC) and np.isfinite(v).all(), k

    qc_rows = []
    print("\n[part1] transform ranges (466 x 151 values each):")
    for t in TRANSFORMS:
        v = T[t]
        q1, q3 = np.percentile(v, [25, 75])
        iqr = q3 - q1
        lo, hi = q1 - 3 * iqr, q3 + 3 * iqr          # extreme Tukey fence
        out_mask = (v < lo) | (v > hi)
        flat = int(np.argmax(np.abs(v)))
        pi, wi = np.unravel_index(flat, v.shape)
        qs = np.percentile(v, [0, 1, 50, 99, 100])
        qc_rows.append(dict(transform=t, min=qs[0], p01=qs[1], p50=qs[2], p99=qs[3],
                            max=qs[4], mean=v.mean(), std=v.std(ddof=1),
                            fence_lo=lo, fence_hi=hi, n_outliers=int(out_mask.sum()),
                            outlier_share=float(out_mask.mean()),
                            patients_with_outlier=int(out_mask.any(axis=1).sum()),
                            max_abs_value=float(np.abs(v[pi, wi])),
                            max_abs_patient=ids466[pi], max_abs_wl=int(WL[wi])))
        print(f"  {t:8s} min={qs[0]:9.3f} p01={qs[1]:8.3f} p50={qs[2]:8.3f} "
              f"p99={qs[3]:8.3f} max={qs[4]:8.3f} | outliers(3*IQR)="
              f"{int(out_mask.sum()):4d} ({out_mask.mean()*100:.2f}%), "
              f"max|v|={np.abs(v[pi, wi]):.3f} at {ids466[pi]}/{WL[wi]}nm")
    qc = pd.DataFrame(qc_rows)
    qc.round(6).to_csv(OUT / "step18_qc.csv", index=False)

    # save relative features (documented scheme: t{1..4}_{wl}nm)
    out_df = pd.DataFrame({"Patient_ID": ids466})
    for t in TRANSFORMS:
        p = TPREFIX[t]
        for j, w in enumerate(WL):
            out_df[f"{p}_{w}nm"] = T[t][:, j]
    out_df.to_csv(REL_CSV, index=False)
    print(f"[save] {REL_CSV} -> {out_df.shape[0]} rows x {out_df.shape[1]} cols "
          f"(1 + 4 x 151), scheme: t{{1..4}}_{{450..750 step 2}}nm")

    # ---------------- H2 control features ----------------
    z = np.load(OUT / "step13_features.npz")
    tmed, disp = z["tmed"], z["disp"]
    abcd = X["Med+ABCD"][:, N_SPEC:]
    assert tmed.shape == (467, N_SPEC) and disp.shape == (467, 93) and abcd.shape == (467, 6)
    H2_full = np.hstack([snv(tmed), abcd, disp])            # 250 features, order = ids
    assert H2_full.shape == (467, 250)
    # row-order sanity: tmed must correlate with the features-CSV median spectrum
    corrs = [np.corrcoef(tmed[i], L_full[i])[0, 1] for i in range(467)]
    print(f"[H2] tmed vs features wl columns: mean r={np.mean(corrs):.4f} "
          f"min r={np.min(corrs):.4f} (row order check)")
    assert np.mean(corrs) > 0.9, "tmed row order does not match ids"
    H2 = H2_full[idx_keep]

    # ---------------- part 2: CV on 466 ----------------
    splits0 = s1.get_splits(y, OUT / "splits.json")
    assert len(splits0) == 50
    i_excl = ids.index(EXCL_ID)
    splits = remap_splits(splits0, [i_excl], 467)
    n_train = float(np.mean([len(tr) for tr, _ in splits]))
    n_test = float(np.mean([len(te) for _, te in splits]))
    print(f"\n[part2] 50 splits remapped to 466: mean train={n_train:.1f} test={n_test:.1f}")
    bad = check_classes(splits, y466, "cohort466")
    assert bad == 0, "some 466-blocks miss classes"

    models = s1.make_models()
    runs = {"SVM": (models["SVM"][0], False),
            "RF": (models["RF"][0], False),
            "XGBoost_balanced": (models["XGBoost"][0], True)}

    fold_rows = []
    for mname, (mk, w) in runs.items():
        t0 = time.time()
        base = run_variant(H2, mk, w, splits, y466)        # control computed ONCE
        fold_rows += [dict(t="control", variant="control", model=mname, **r)
                      for r in base.to_dict("records")]
        print(f"[part2] {mname}: control (H2, 250) done in {time.time()-t0:.0f}s", flush=True)
        for t in TRANSFORMS:
            t0 = time.time()
            Tk = T[t]
            means = {}
            for vname, M in (("H2+T", np.hstack([H2, Tk])), ("T_only", Tk)):
                df = run_variant(M, mk, w, splits, y466)
                means[vname] = df["bacc"].mean()
                fold_rows += [dict(t=t, variant=vname, model=mname, **r)
                              for r in df.to_dict("records")]
            print(f"[part2] {mname} / {t}: bacc H2+T={means['H2+T']:.4f} "
                  f"T_only={means['T_only']:.4f} ({time.time()-t0:.0f}s)", flush=True)

    folds = pd.DataFrame(fold_rows)
    assert len(folds) == 3 * (1 + 4 * 2) * 50 == 1350, len(folds)
    folds.to_csv(OUT / "step18_folds.csv", index=False)

    # summary
    ctrl = folds[folds.variant == "control"].groupby("model")[list(METRICS)].mean()
    summ_rows = []
    for (t, v, m), g in folds.groupby(["t", "variant", "model"], sort=False):
        row = dict(t=t, variant=v, model=m)
        for met in METRICS:
            row[f"{met}_mean"] = g[met].mean()
            row[f"{met}_std"] = g[met].std(ddof=1)
        row["d_bacc_vs_control"] = g["bacc"].mean() - ctrl.loc[m, "bacc"]
        summ_rows.append(row)
    summ = pd.DataFrame(summ_rows)
    summ.round(4).to_csv(OUT / "step18_summary.csv", index=False)

    # tests: 4 transforms x 2 variants x 3 models x 3 metrics = 72,
    # Holm family = 18 per transform
    keys = [(t, v, m) for t in TRANSFORMS for v in ("H2+T", "T_only") for m in runs]
    tests = make_tests(folds, keys, n_train, n_test, family_fn=lambda t, v, m, met: t)
    assert len(tests) == 72 and (tests.groupby("t").size() == 18).all()
    tests.round(6).to_csv(OUT / "step18_tests.csv", index=False)

    # ---------------- coverage ----------------
    lowconf466 = [i for i in ids466 if sk_i.loc[i, "status"] == "recovered_lowconf"]
    keep460 = [i for i in ids466 if i not in set(lowconf466)]
    cls_names = sorted(le.classes_)
    cov = pd.DataFrame({"class": cls_names})
    cov["full_467"] = [int((cls_feat == c).sum()) for c in cls_names]
    cls466 = le.inverse_transform(y466)
    cov["subset_466"] = [int((cls466 == c).sum()) for c in cls_names]
    cls460 = np.array([sk_i.loc[i, "class"] for i in keep460])
    cov["subset_460_no_lowconf"] = [int((cls460 == c).sum()) for c in cls_names]
    cov.loc[len(cov)] = ["TOTAL", int(cov["full_467"].sum()), int(cov["subset_466"].sum()),
                         int(cov["subset_460_no_lowconf"].sum())]
    cov.to_csv(OUT / "step18_coverage.csv", index=False)
    print("\n[coverage]\n" + cov.to_string(index=False))
    print(f"[cohort] recovered_lowconf inside the 466: {len(lowconf466)} -> "
          f"{lowconf466}; sensitivity subset = {len(keep460)} patients")

    # ---------------- part 3: sensitivity (RF, no lowconf) ----------------
    pos460 = np.array([i for i, pid in enumerate(ids466) if pid in set(keep460)])
    ids460 = [ids466[i] for i in pos460]
    assert ids460 == keep460, "sensitivity subset order mismatch"
    y460 = y466[pos460]
    H2_60 = H2[pos460]
    T60 = {t: T[t][pos460] for t in TRANSFORMS}
    low_pos = [i for i, pid in enumerate(ids466) if pid in set(lowconf466)]
    splits60 = remap_splits(splits, low_pos, 466)
    n_train60 = float(np.mean([len(tr) for tr, _ in splits60]))
    n_test60 = float(np.mean([len(te) for _, te in splits60]))
    print(f"\n[part3] sensitivity: {len(ids460)} patients, mean train={n_train60:.1f} "
          f"test={n_test60:.1f}")
    check_classes(splits60, y460, "cohort460")

    mk_rf, w_rf = runs["RF"]
    fold_rows60 = []
    t0 = time.time()
    base60 = run_variant(H2_60, mk_rf, w_rf, splits60, y460)
    fold_rows60 += [dict(t="control", variant="control", model="RF", **r)
                    for r in base60.to_dict("records")]
    for t in TRANSFORMS:
        df = run_variant(np.hstack([H2_60, T60[t]]), mk_rf, w_rf, splits60, y460)
        fold_rows60 += [dict(t=t, variant="H2+T", model="RF", **r) for r in df.to_dict("records")]
    print(f"[part3] RF control + 4 x H2+T in {time.time()-t0:.0f}s", flush=True)
    folds60 = pd.DataFrame(fold_rows60)
    folds60.to_csv(OUT / "step18_folds_no_lowconf.csv", index=False)

    keys60 = [(t, "H2+T", "RF") for t in TRANSFORMS]
    tests60 = make_tests(folds60, keys60, n_train60, n_test60,
                         family_fn=lambda t, v, m, met: f"no_lowconf:{met}")
    assert len(tests60) == 12 and (tests60.groupby("family").size() == 4).all()
    tests60.round(6).to_csv(OUT / "step18_tests_no_lowconf.csv", index=False)

    # ---------------- report ----------------
    print("\n[summary] (466 patients, 50 splits, mean over splits)")
    print(summ.round(4).to_string(index=False))
    print("\n[tests] Holm family = transform (18 tests each); sorted by p_holm")
    cols = ["t", "variant", "model", "metric", "delta", "t_stat", "p", "p_holm", "family"]
    print(tests.sort_values("p_holm")[cols].round(4).to_string(index=False))
    n_sig = int((tests.p_holm < 0.05).sum())
    print(f"[tests] significant after Holm (p_holm<0.05): {n_sig} of {len(tests)}")
    print("\n[tests_no_lowconf] RF, H2+T vs control, Holm by 4 within each metric")
    print(tests60[cols].round(4).to_string(index=False))
    print(f"\n[done] total {time.time()-t_start:.0f}s")


if __name__ == "__main__":
    main()
