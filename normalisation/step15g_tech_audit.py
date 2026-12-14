r"""
Step 15g -- EXTENDED TECHNICAL AUDIT (plan 15, section "3. Step 15g").

Hypothesis: technical properties of the shots may be tied to the diagnosis
and may partly explain the quality of H2 / BoSW / CNN.

Parts (select with --parts, default "abcdef"):
  a  Groups of technical features: RF on mask area, NCC, skin QC, frames /
     misc, on ALL 12 technical features and on the etalon tech-clf
     (step15b = 0.1769) -- all on the same 50 fixed blocks. Per-class
     recall + per-class distributions (quantiles) of every technical
     feature, incl. alignment columns.
       -> step15g_group_folds.csv, step15g_group_summary.csv,
          step15g_group_distributions.csv
  b  PERMUTATION NULL: 199 patient-level label permutations (class counts
     preserved, seed = 42 + i), RF on ALL technical features, SCREENING
     blocks 0-14 only; the observed statistic is computed on the same
     blocks 0-14 for comparability. empirical p = (1 + #{perm >= obs}) /
     (1 + 199). Resumable cache.
       -> step15g_permutation.csv
  c  Healthy-skin control on the 466 cohort (patient 675495 rejected_final
     removed, splits remapped): RF + SNV of the 151 skin spectra vs chance
     0.125 and vs the H2 control on the same 466 (corrected paired t-test,
     Holm family = 1).
       -> step15g_skin_only.csv
  d  Mask sensitivity: (a) equal number of pixels = 200-pixel subsamples x
     3 seeds, (b) mask erosion by 1 and 3 px (coords exist in
     pixels/<pid>.npz, mask PNG read-only). Features for every variant =
     SNV(median raw spectrum) + ABCD (157 cols); base = the same features
     built from the full pixel median.
       -> step15g_mask_sensitivity.csv
  e  Registration / NCC: descriptive H2/RF quality on the pre-fixed QC
     subsets NCC >= 0.8 vs NCC < 0.8 (threshold fixed in advance 0.8;
     class compositions differ -- descriptive only, no strong claims).
     NCC distributions per class are written by part a.
       -> step15g_ncc_subsets.csv
  f  Composition of the base (602 -> 480 -> 467, 13 candidates, masks,
     statuses) collected with references.
       -> step15g_composition.csv

Rules: n_jobs=4 for RF, ASCII-only prints, read-only towards the raw
dataset, new files only with the step15g_ prefix, existing files are not
modified, caches make every part resumable.
Run from normalisation/:  ..\venv\Scripts\python.exe -u step15g_tech_audit.py
"""
import argparse
import os
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import distance_transform_edt
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             f1_score, recall_score)
from sklearn.preprocessing import StandardScaler

import step1_protocol as s1

warnings.filterwarnings("ignore")

OUT = s1.RESULTS_DIR
ROOT = s1.RESULTS_DIR.parent.parent              # .../Extraction-of-spectral-features
HERE = Path(__file__).resolve().parent
PARTIAL = OUT / "step15g_partial"
PIXELS = HERE / "pixels"
SKIN_CSV = ROOT / "skin_norm" / "skin_spectra_v2.csv"
DATASET = Path(r"D:\Projects\Целый датасет (Разложенный)")
ALIGN_CSV = DATASET / "alignment_comprehensive_comparison.csv"
MASKS = DATASET / "FINAL_MASKS_ALL"

METRICS = ("acc", "bacc", "f1")
CHANCE = 0.125                      # 8 classes
N_SPEC = 151
WL = 450 + 2 * np.arange(N_SPEC)    # 450..750 nm
EXCL_ID = "675495"                  # rejected_final (NE)
SCREEN_BLOCKS = 15                  # screening blocks 0..14
N_PERM = 199
PERM_SEED0 = 42
N_SUBPIX = 200
SUBPIX_SEEDS = (0, 1, 2)
ERO_PX = (1, 3)
NCC_THR = 0.8                       # fixed in advance

TECH_COLS = ["mask_area", "n_masks", "n_skin", "cov", "ring_bright",
             "hair_frac", "template_corr", "skin_status_code", "n_frames",
             "has_registered_cube", "ncc_aligned", "inspection_code"]
# Groups are fixed in advance (before looking at any result).
GROUPS = {
    "G1_mask_area": ["mask_area", "n_masks"],
    "G2_ncc": ["ncc_aligned"],
    "G3_skin_qc": ["skin_status_code", "template_corr", "n_skin", "cov",
                   "hair_frac", "ring_bright"],
    # G4 brightness/background: patient_audit has NO dedicated brightness or
    # background columns. The only brightness-like column (ring_bright, the
    # ring-brightness QC of the skin step) is already inside G3; cov (skin
    # coverage) is also in G3. Hence G4 = empty and is reported as NA.
    "G4_brightness": [],
    "G5_frames_misc": ["n_frames", "has_registered_cube", "inspection_code"],
}
AUDIT_NUM = ["mask_area", "n_masks", "n_skin", "cov", "ring_bright",
             "hair_frac", "template_corr", "n_frames", "has_registered_cube",
             "ncc_aligned"]
ALIGN_NUM = ["ncc_aligned", "ncc_unaligned", "ssim_aligned", "ssim_unaligned",
             "mi_aligned", "mi_unaligned"]


def p(msg):
    print(str(msg).encode("ascii", "replace").decode("ascii"), flush=True)


def snv(S):
    S = np.asarray(S, dtype=float)
    return (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-12)


def metric_block(y_true, y_pred):
    return dict(
        acc=accuracy_score(y_true, y_pred),
        bacc=balanced_accuracy_score(y_true, y_pred),
        f1=f1_score(y_true, y_pred, average="macro", zero_division=0),
    )


def recalls(y_true, y_pred, n_classes=8):
    r = recall_score(y_true, y_pred, average=None,
                     labels=np.arange(n_classes), zero_division=0)
    return {f"recall_c{c}": float(r[c]) for c in range(n_classes)}


def rf_mk():
    # n_jobs=4 by project rule (make_models() uses n_jobs=-1).
    return RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                  random_state=s1.SEED, n_jobs=4)


def remap_splits(splits, drop, n_total):
    drop = set(drop)
    mp, new = {}, 0
    for old in range(n_total):
        if old in drop:
            continue
        mp[old] = new
        new += 1
    return [(np.array([mp[j] for j in tr if j not in drop]),
             np.array([mp[j] for j in te if j not in drop]))
            for tr, te in splits]


def check_classes(splits, yv, tag):
    bad = 0
    for tr, te in splits:
        if len(np.unique(yv[tr])) != 8 or len(np.unique(yv[te])) != 8:
            bad += 1
    p(f"[check] {tag}: {len(splits)} blocks, blocks without all 8 classes: {bad}")
    return bad


def run_rf(M, splits, yv, cache, labels_fit=None, labels_eval=None):
    """Imputer(median) -> StandardScaler (fit on train) -> RF, per block.
    Cached as a CSV in PARTIAL; resumable."""
    cache = Path(cache)
    if cache.exists():
        df = pd.read_csv(cache)
        if len(df) == len(splits) and "split" in df.columns:
            p(f"  cached {cache.name}: rows={len(df)}")
            return df
    yf = yv if labels_fit is None else labels_fit
    ye = yv if labels_eval is None else labels_eval
    rows = []
    for k, (tr, te) in enumerate(splits):
        imp = SimpleImputer(strategy="median").fit(M[tr])
        sc = StandardScaler().fit(imp.transform(M[tr]))
        pred = rf_mk().fit(sc.transform(imp.transform(M[tr])), yf[tr]) \
                      .predict(sc.transform(imp.transform(M[te])))
        rows.append(dict(split=k, **metric_block(ye[te], pred),
                         **recalls(ye[te], pred)))
        if k % 10 == 0:
            p(f"    block {k}/{len(splits)} ({cache.name})")
    df = pd.DataFrame(rows)
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.round(6).to_csv(cache, index=False)
    return df


def summary_rows(df, key_col, key_val=None):
    row = {key_col: key_val} if key_val is not None else {}
    for m in METRICS:
        row[f"{m}_mean"] = df[m].mean()
        row[f"{m}_std"] = df[m].std(ddof=1)
    for c in [c for c in df.columns if c.startswith("recall_c")]:
        row[c + "_mean"] = df[c].mean()
    return row


# ==========================================================================
# Context (loaded once)
# ==========================================================================
def load_ctx():
    ctx = {}
    ids, X, y, le = s1.load_all()
    assert len(ids) == 467
    ctx.update(ids=ids, X=X, y=y, le=le)

    hdr = pd.read_csv(s1.FEATURES_DIR / s1.DATASETS["Med+ABCD"], sep=s1.CSV_SEP,
                      nrows=0).columns
    n_spec = sum(c.startswith("wl_") for c in hdr)
    abcd = X["Med+ABCD"][:, n_spec:]
    z = np.load(OUT / "step13_features.npz")
    tmed, disp = z["tmed"], z["disp"]
    H2 = np.hstack([snv(tmed), abcd, disp])
    assert H2.shape == (467, 250) and abcd.shape == (467, 6)
    ctx.update(abcd=abcd, tmed=tmed, disp=disp, H2=H2)

    audit = pd.read_csv(OUT / "patient_audit.csv", dtype={"patient_id": str})
    assert audit.patient_id.tolist() == ids, "patient_audit order mismatch"
    ctx["audit"] = audit

    skin = pd.read_csv(SKIN_CSV, dtype={"Patient_ID": str})
    align = pd.read_csv(ALIGN_CSV, dtype={"patient_id": str})
    assert align["patient_id"].is_unique, "duplicate patient_id in align csv"
    ctx.update(skin=skin, align=align)

    # status / inspection codes exactly as in step15b part3b (etalon)
    status_map = {s: i for i, s in enumerate(sorted(skin["status"].dropna().unique()))}
    insp_map = {s: i for i, s in enumerate(sorted(align["inspection_status"].dropna().unique()))}
    tech = audit.copy()
    tech["skin_status_code"] = tech["skin_status"].map(lambda v: status_map.get(v, np.nan))
    tech["inspection_code"] = tech["inspection_status"].map(lambda v: insp_map.get(v, np.nan))
    T = tech[TECH_COLS].astype(float).values
    assert np.isnan(T).mean() < 0.05, "too many NaNs in tech matrix"
    ctx.update(tech=T, tech_names=TECH_COLS)

    splits = s1.get_splits(y, OUT / "splits.json")
    assert len(splits) == 50
    ctx["splits"] = splits
    ctx["n_train"] = float(np.mean([len(tr) for tr, _ in splits]))
    ctx["n_test"] = float(np.mean([len(te) for _, te in splits]))
    p(f"[ctx] n_train={ctx['n_train']:.1f} n_test={ctx['n_test']:.1f} "
      f"tech NaN share={np.isnan(T).mean():.3f}")
    return ctx


# ==========================================================================
# PART a -- groups of technical features + distributions
# ==========================================================================
def part_a(ctx):
    PARTIAL.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    variants = dict(GROUPS)
    variants["ALL_tech"] = TECH_COLS                       # == etalon 12 cols
    variants["tech_etalon_step15b"] = TECH_COLS            # independent recompute

    fold_rows, summ_rows = [], []
    for gname, cols in variants.items():
        M = ctx["tech"][:, [TECH_COLS.index(c) for c in cols]] if cols else None
        if M is None:
            summ_rows.append(dict(group=gname, n_cols=0, note=(
                "no dedicated brightness/background columns in patient_audit; "
                "ring_bright and cov live in G3"), **{f"{m}_mean": np.nan for m in METRICS},
                **{f"{m}_std": np.nan for m in METRICS}))
            p(f"{gname}: NA (no columns available)")
            continue
        p(f"{gname}: {M.shape[1]} cols")
        df = run_rf(M, ctx["splits"], ctx["y"],
                    PARTIAL / f"groups__{gname}.csv")
        fold_rows.append(df.assign(group=gname))
        summ_rows.append(dict(group=gname, n_cols=M.shape[1], note="",
                              **summary_rows(df, "group")))
        p(f"  {gname}: bacc={df.bacc.mean():.4f}+-{df.bacc.std(ddof=1):.4f} "
          f"acc={df.acc.mean():.4f} f1={df.f1.mean():.4f} "
          f"({time.time()-t0:.0f}s)")

    folds = pd.concat(fold_rows, ignore_index=True)
    cols = ["group", "split"] + [c for c in folds.columns if c not in ("group", "split")]
    folds[cols].round(4).to_csv(OUT / "step15g_group_folds.csv", index=False)

    summ = pd.DataFrame(summ_rows)
    # cross-check the etalon tech-clf (step15b = 0.1769)
    et = summ[summ.group == "tech_etalon_step15b"]
    p(f"[etalon] recomputed tech-clf bacc={et.bacc_mean.iloc[0]:.4f} "
      f"(step15b reference 0.1769)")
    ref = pd.read_csv(OUT / "step15b_tech_clf.csv")
    ref_bacc = float(ref[ref["split"] == "mean"]["bacc"].iloc[0])
    summ["etalon_ref_step15b"] = np.nan
    summ.loc[summ.group == "ALL_tech", "etalon_ref_step15b"] = ref_bacc
    summ.round(4).to_csv(OUT / "step15g_group_summary.csv", index=False)
    p("[summary]\n" + summ.round(4).to_string(index=False))

    # ---------------- distributions (quantiles per class) ----------------
    audit = ctx["audit"]
    classes = sorted(audit["class"].unique())
    rows = []
    for feat in AUDIT_NUM:
        for c in classes:
            v = audit.loc[audit["class"] == c, feat].dropna().to_numpy(float)
            if len(v) == 0:
                continue
            q = np.percentile(v, [10, 25, 50, 75, 90])
            rows.append(dict(source="patient_audit", feature=feat, **{"class": c},
                             n=len(v), p10=q[0], p25=q[1], p50=q[2], p75=q[3], p90=q[4]))
    # alignment CSV (read-only) joined to the 467 sample
    al = ctx["align"].set_index("patient_id")
    cls_by_id = dict(zip(audit.patient_id, audit["class"]))
    for feat in ALIGN_NUM:
        if feat not in al.columns:
            continue
        s = pd.Series({pid: al.loc[pid, feat] for pid in audit.patient_id
                       if pid in al.index}, dtype=float)
        for c in classes:
            ids_c = [pid for pid, cc in cls_by_id.items() if cc == c and pid in s.index]
            v = s.reindex(ids_c).dropna().to_numpy(float)
            if len(v) == 0:
                continue
            q = np.percentile(v, [10, 25, 50, 75, 90])
            rows.append(dict(source="alignment_csv", feature=feat, **{"class": c},
                             n=len(v), p10=q[0], p25=q[1], p50=q[2], p75=q[3], p90=q[4]))
    dist = pd.DataFrame(rows)
    dist.round(4).to_csv(OUT / "step15g_group_distributions.csv", index=False)
    p(f"[distributions] rows={len(dist)} -> step15g_group_distributions.csv")
    ncc = dist[(dist.source == "alignment_csv") & (dist.feature == "ncc_aligned")]
    p("[ncc per class] " + " ".join(
        f"{r['class']}={r.p50:.3f}(n={r.n})" for _, r in ncc.iterrows()))
    return summ


# ==========================================================================
# PART b -- permutation null (199 label permutations, blocks 0-14)
# ==========================================================================
def part_b(ctx):
    PARTIAL.mkdir(parents=True, exist_ok=True)
    path = OUT / "step15g_permutation.csv"
    blocks = ctx["splits"][:SCREEN_BLOCKS]
    M = ctx["tech"]
    y = ctx["y"]

    # observed statistic on the SAME screening blocks
    obs_cache = PARTIAL / "perm_observed.csv"
    obs_df = run_rf(M, blocks, y, obs_cache)
    obs = float(obs_df.bacc.mean())
    p(f"[perm] observed (blocks 0-{SCREEN_BLOCKS-1}, true labels): "
      f"bacc={obs:.4f}")

    done = {}
    if path.exists():
        old = pd.read_csv(path)
        for _, r in old[old.kind == "perm"].iterrows():
            done[int(r["perm"])] = float(r["bacc"])
        p(f"[perm] resuming: {len(done)} permutations already computed")

    t0 = time.time()
    rows = []
    for i in range(1, N_PERM + 1):
        if i not in done:
            rng = np.random.default_rng(PERM_SEED0 + i)
            yp = rng.permutation(y)                 # class composition preserved
            df = run_rf(M, blocks, y, PARTIAL / f"perm_{i:03d}.csv",
                        labels_fit=yp, labels_eval=yp)
            done[i] = float(df.bacc.mean())
            if i % 10 == 0:
                p(f"[perm] {i}/{N_PERM} bacc={done[i]:.4f} "
                  f"({time.time()-t0:.0f}s)")
        rows.append(dict(perm=i, seed=PERM_SEED0 + i, bacc=done[i], kind="perm",
                         empirical_p=np.nan))
        if i % 20 == 0:
            _write_perm(path, rows, obs)

    ge = sum(1 for i in range(1, N_PERM + 1) if done[i] >= obs)
    p_val = (1 + ge) / (1 + N_PERM)
    _write_perm(path, rows, obs, p_val=p_val, ge=ge)
    p(f"[perm] empirical p = (1 + {ge})/(1 + {N_PERM}) = {p_val:.4f} "
      f"({N_PERM} permutations, obs={obs:.4f})")
    # clean per-permutation caches to keep the folder small
    return obs, p_val


def _write_perm(path, rows, obs, p_val=None, ge=None):
    df = pd.DataFrame(rows)
    obs_row = dict(perm=0, seed=-1, bacc=obs, kind="obs",
                   empirical_p=np.nan if p_val is None else p_val)
    if ge is not None:
        obs_row["n_perm_ge_obs"] = ge
    out = pd.concat([pd.DataFrame([obs_row]), df], ignore_index=True)
    if "n_perm_ge_obs" not in out.columns:
        out["n_perm_ge_obs"] = np.nan
    out.round(6).to_csv(path, index=False)


# ==========================================================================
# PART c -- healthy-skin control on the 466 cohort
# ==========================================================================
def part_c(ctx):
    PARTIAL.mkdir(parents=True, exist_ok=True)
    ids, y, skin = ctx["ids"], ctx["y"], ctx["skin"]
    i_excl = ids.index(EXCL_ID)
    keep = [i for i in range(len(ids)) if i != i_excl]
    ids466 = [ids[i] for i in keep]
    y466 = y[keep]
    splits466 = remap_splits(ctx["splits"], [i_excl], 467)
    n_train = float(np.mean([len(tr) for tr, _ in splits466]))
    n_test = float(np.mean([len(te) for _, te in splits466]))
    bad = check_classes(splits466, y466, "cohort466")
    assert bad == 0, "some 466-blocks miss classes"
    p(f"[skin] cohort 466, mean train={n_train:.1f} test={n_test:.1f}")

    sk_i = skin.set_index("Patient_ID")
    skin_cols = [f"skin_{w}nm" for w in WL]
    assert all(c in sk_i.columns for c in skin_cols), "skin grid mismatch"
    Hs = sk_i.loc[ids466, skin_cols].to_numpy(dtype=float)
    assert Hs.shape == (466, N_SPEC)
    S_snv = snv(Hs)                                    # row-wise SNV
    H2_466 = ctx["H2"][keep]
    assert H2_466.shape == (466, 250)

    folds = {}
    for vname, M in (("skin_snv", S_snv), ("H2_control", H2_466)):
        folds[vname] = run_rf(M, splits466, y466,
                              PARTIAL / f"skin__{vname}.csv")
        d = folds[vname]
        p(f"[skin] {vname}: bacc={d.bacc.mean():.4f}+-{d.bacc.std(ddof=1):.4f} "
          f"acc={d.acc.mean():.4f} f1={d.f1.mean():.4f}")

    # cross-check with step18 control (RF, 466) = 0.3319
    s18 = pd.read_csv(OUT / "step18_summary.csv")
    ref = s18[(s18.t == "control") & (s18.model == "RF")]
    ref_bacc = float(ref["bacc_mean"].iloc[0])
    p(f"[skin] H2 control here={folds['H2_control'].bacc.mean():.4f} vs "
      f"step18_summary control RF={ref_bacc:.4f}")

    delta, t_stat, p_val = s1.corrected_ttest(
        folds["skin_snv"]["bacc"].values, folds["H2_control"]["bacc"].values,
        n_train, n_test)
    p(f"[skin] corrected t skin vs H2: delta={delta:+.4f} t={t_stat:.3f} "
      f"p={p_val:.4f} (family=1, no Holm needed); chance={CHANCE}")

    rows = []
    for vname, d in folds.items():
        rows.append(d.assign(variant=vname, delta_vs_H2=np.nan,
                             t_stat=np.nan, p_value=np.nan, note=""))
        rows.append(pd.DataFrame([dict(variant=vname, split="mean",
                                       **summary_rows(d, "variant"),
                                       delta_vs_H2=np.nan, t_stat=np.nan,
                                       p_value=np.nan,
                                       note="mean over 50 blocks")]))
        rows.append(pd.DataFrame([dict(variant=vname, split="std",
                                       **{f"{m}_mean": d[m].std(ddof=1)
                                          for m in METRICS},
                                       **{f"{m}_std": np.nan for m in METRICS},
                                       delta_vs_H2=np.nan, t_stat=np.nan,
                                       p_value=np.nan,
                                       note="sd over 50 blocks")]))
    rows.append(pd.DataFrame([dict(
        variant="skin_vs_H2_corrected_t", split="test",
        **{f"{m}_mean": np.nan for m in METRICS},
        **{f"{m}_std": np.nan for m in METRICS},
        delta_vs_H2=delta, t_stat=t_stat, p_value=p_val,
        note="paired corrected t (Nadeau-Bengio), Holm family=1, "
             "466 patients, 50 blocks; skin_snv vs H2_control")]))
    out = pd.concat(rows, ignore_index=True)
    out.round(6).to_csv(OUT / "step15g_skin_only.csv", index=False)
    p("[skin] saved step15g_skin_only.csv")
    return dict(skin_bacc=folds["skin_snv"].bacc.mean(),
                h2_bacc=folds["H2_control"].bacc.mean(),
                delta=delta, t=t_stat, p=p_val, ref18=ref_bacc)


# ==========================================================================
# PART d -- mask sensitivity (200 px x 3 seeds; erosion 1 and 3 px)
# ==========================================================================
def _pix_matrix(ctx, mode, seed=0):
    """467 x 157 = SNV(median raw spectrum) + ABCD."""
    cache = PARTIAL / f"pixmatrix_{mode}.npy"
    if cache.exists():
        p(f"  cached {cache.name}")
        return np.load(cache), None
    ids, abcd = ctx["ids"], ctx["abcd"]
    M = np.zeros((len(ids), N_SPEC + abcd.shape[1]), dtype=np.float32)
    rng = np.random.default_rng(s1.SEED + seed)
    n_kept = []
    for i, pid in enumerate(ids):
        z = np.load(PIXELS / f"{pid}.npz")
        spec = z["spectra"].astype(float)
        coords = z["coords"]
        if mode.startswith("sub"):
            k = min(N_SUBPIX, len(spec))
            sel = rng.choice(len(spec), size=k, replace=False)
            keep = sel
        elif mode.startswith("ero"):
            px = int(mode[3])
            mfile = MASKS / str(z["mask_file"])
            mask = np.asarray(Image.open(mfile).convert("L")) > 127
            dist = distance_transform_edt(mask)
            ys, xs = coords[:, 0], coords[:, 1]
            inside = (ys < mask.shape[0]) & (xs < mask.shape[1])
            d = np.zeros(len(coords))
            d[inside] = dist[ys[inside], xs[inside]]
            keep = np.flatnonzero(d > px)
            if len(keep) < 50:            # degenerate mask: fall back + flag
                keep = np.arange(len(spec))
        else:
            raise ValueError(mode)
        n_kept.append(len(keep))
        med = np.median(spec[keep], axis=0)
        M[i, :N_SPEC] = snv(med[None, :])[0]
        M[i, N_SPEC:] = abcd[i]
    M = np.asarray(M)
    np.save(cache, M)
    p(f"  built {cache.name}: kept px median={np.median(n_kept):.0f} "
      f"min={min(n_kept)} max={max(n_kept)}")
    return M, n_kept


def part_d(ctx):
    PARTIAL.mkdir(parents=True, exist_ok=True)
    # base: full pixel median (== step13 tmed) + abcd, i.e. H1-like 157 cols
    base = np.hstack([snv(ctx["tmed"]), ctx["abcd"]])
    assert base.shape == (467, 157)

    variants = {"base_full_median": base}
    for s in SUBPIX_SEEDS:
        M, _ = _pix_matrix(ctx, f"sub{s}", seed=s)
        variants[f"sub200_seed{s}"] = M
    for px in ERO_PX:
        M, kept = _pix_matrix(ctx, f"ero{px}")
        variants[f"ero{px}px"] = M

    fold_rows, summ_rows = [], []
    t0 = time.time()
    for vname, M in variants.items():
        df = run_rf(M, ctx["splits"], ctx["y"], PARTIAL / f"mask__{vname}.csv")
        fold_rows.append(df.assign(variant=vname))
        summ_rows.append(dict(variant=vname, n_cols=M.shape[1],
                              **summary_rows(df, "variant")))
        p(f"[mask] {vname}: bacc={df.bacc.mean():.4f}+-{df.bacc.std(ddof=1):.4f} "
          f"({time.time()-t0:.0f}s)")

    base_bacc = summ_rows[0]["bacc_mean"]
    for r in summ_rows:
        r["delta_vs_base"] = r["bacc_mean"] - base_bacc
    summ = pd.DataFrame(summ_rows)
    p("[mask summary]\n" + summ.round(4).to_string(index=False))
    summ.round(4).to_csv(OUT / "step15g_mask_sensitivity.csv", index=False)
    folds = pd.concat(fold_rows, ignore_index=True)
    folds.round(4).to_csv(OUT / "step15g_mask_sensitivity_folds.csv",
                          index=False)
    return summ


# ==========================================================================
# PART e -- NCC subsets (descriptive, threshold fixed at 0.8)
# ==========================================================================
def part_e(ctx):
    PARTIAL.mkdir(parents=True, exist_ok=True)
    audit = ctx["audit"]
    ncc = audit["ncc_aligned"].to_numpy(float)
    y = ctx["y"]
    rows, summ_rows = [], []
    for tag, mask in (("ncc_ge_0.8", ncc >= NCC_THR),
                      ("ncc_lt_0.8", ncc < NCC_THR)):
        drop = np.flatnonzero(~mask)
        keep = np.flatnonzero(mask)
        splits_s = remap_splits(ctx["splits"], drop.tolist(), 467)
        ys = y[keep]
        bad = check_classes(splits_s, ys, tag)
        cls_counts = pd.Series(audit["class"].to_numpy()[keep]).value_counts()
        p(f"[ncc] {tag}: n={len(keep)} classes={len(cls_counts)} "
          f"blocks_missing_class={bad}")
        p("  class counts: " + ", ".join(f"{c}={n}" for c, n in cls_counts.items()))
        df = run_rf(ctx["H2"][keep], splits_s, ys, PARTIAL / f"ncc__{tag}.csv")
        rows.append(df.assign(subset=tag))
        summ_rows.append(dict(subset=tag, n_patients=int(len(keep)),
                              n_classes=int(len(cls_counts)),
                              blocks_missing_class=int(bad),
                              note="descriptive only: class compositions "
                                   "differ between subsets, no formal test",
                              **summary_rows(df, "subset")))
        p(f"[ncc] {tag}: H2/RF bacc={df.bacc.mean():.4f}"
          f"+-{df.bacc.std(ddof=1):.4f}")
    folds = pd.concat(rows, ignore_index=True)
    folds.round(4).to_csv(OUT / "step15g_ncc_subsets_folds.csv", index=False)
    summ = pd.DataFrame(summ_rows)
    summ.round(4).to_csv(OUT / "step15g_ncc_subsets.csv", index=False)
    return summ


# ==========================================================================
# PART f -- composition of the base
# ==========================================================================
def part_f(ctx, extras=None):
    extras = extras or {}
    audit = ctx["audit"]
    rows = []

    def add(section, metric, value, source):
        rows.append(dict(section=section, metric=metric, value=value,
                         source=source))

    # 602 -> 480 -> 467
    add("cohort", "initial_patients_plan_602", 602,
        "plan step 15/16 (602 files before QC); not re-derivable here")
    raw_ds = DATASET / "Изначальный датасет"
    n_dirs = 0
    if raw_ds.is_dir():
        for cname in sorted(os.listdir(raw_ds)):
            cpath = raw_ds / cname
            if cpath.is_dir():
                n_dirs += sum(1 for d in os.listdir(cpath)
                              if (cpath / d).is_dir() and d != "FINAL_MASKS")
    add("cohort", "patient_folders_after_qc_480", n_dirs,
        "raw dataset class folders (read-only count)")
    add("cohort", "in_sample_467", len(audit), "patient_audit.csv / load_all")
    cand_path = OUT / "step15b_candidates.csv"
    if cand_path.exists():
        cand = pd.read_csv(cand_path)
        n_cand = int(cand[cand.patient_id != "SUMMARY"].shape[0])
        add("cohort", "candidates_for_return_13", n_cand,
            "step15b_candidates.csv (checked, not returned)")
        summ_row = cand[cand.patient_id == "SUMMARY"]
        if len(summ_row):
            add("cohort", "candidates_summary_row",
                str(summ_row["class"].iloc[0]), "step15b_candidates.csv")
    add("cohort", "excluded_rejected_final", EXCL_ID,
        "skin_spectra_v2.csv status=rejected_final (NE, scalp)")

    # skin statuses
    for st, n in ctx["skin"]["status"].value_counts().items():
        add("skin", f"status_{st}", int(n), "skin_norm/skin_spectra_v2.csv")

    # masks
    add("masks", "patients_with_1_mask", int((audit.n_masks == 1).sum()),
        "patient_audit.csv")
    add("masks", "patients_with_2_masks", int((audit.n_masks == 2).sum()),
        "patient_audit.csv")
    add("masks", "patients_without_mask", int((audit.n_masks == 0).sum()),
        "patient_audit.csv")
    add("masks", "mask_area_min_median_max",
        f"{audit.mask_area.min():.0f}/{audit.mask_area.median():.0f}/"
        f"{audit.mask_area.max():.0f}", "patient_audit.csv")
    add("masks", "plan_note_29_filled_masks",
        "not reproducible from patient_audit: mask_area is present for all "
        "467 patients (0 NaN); the count of manually filled masks must be "
        "taken from the mask-generation log", "plan step 15, item 'sostav'")

    # frames / registration
    add("frames", "n_frames_values",
        ",".join(str(int(v)) for v in sorted(audit.n_frames.unique())),
        "patient_audit.csv (count of registered cube files)")
    add("frames", "patients_without_registered_cube",
        int((audit.has_registered_cube == 0).sum()), "patient_audit.csv")
    add("registration", "alignment_rows_total", len(ctx["align"]),
        "alignment_comprehensive_comparison.csv (read-only)")
    add("registration", "alignment_joined_467",
        int(audit.inspection_status.notna().sum()), "patient_audit.csv")
    add("registration", "ncc_ge_0.8", int((audit.ncc_aligned >= NCC_THR).sum()),
        f"patient_audit.csv, threshold {NCC_THR} fixed in advance")
    add("registration", "ncc_lt_0.8", int((audit.ncc_aligned < NCC_THR).sum()),
        f"patient_audit.csv, threshold {NCC_THR} fixed in advance")
    for k in ("G1_mask_area", "G2_ncc", "G3_skin_qc", "G4_brightness",
              "G5_frames_misc"):
        add("tech_groups", f"group_{k}", "+".join(GROUPS[k]) or "EMPTY",
            "fixed before analysis (step15g plan)")
    add("tech_groups", "group_ALL_tech", "+".join(TECH_COLS),
        "all 12 technical columns (= step15b tech-clf)")

    for k, v in extras.items():
        add("step15g_results", k, v, "step15g run")

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "step15g_composition.csv", index=False, encoding="utf-8")
    p(f"[composition] rows={len(df)} -> step15g_composition.csv")
    return df


# ==========================================================================
def main():
    global N_PERM
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default="abcdef",
                    help="subset of a(groups) b(permutation) c(skin) "
                         "d(masks) e(ncc) f(composition)")
    ap.add_argument("--nperm", type=int, default=N_PERM,
                    help="number of permutations (smoke tests only)")
    a = ap.parse_args()
    parts = set(a.parts.strip().lower())
    N_PERM = int(a.nperm)
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    PARTIAL.mkdir(parents=True, exist_ok=True)
    ctx = load_ctx()
    extras = {}

    if "a" in parts:
        p("=== PART a: groups of technical features ===")
        part_a(ctx)
    if "b" in parts:
        p("=== PART b: permutation null (199 x blocks 0-14) ===")
        obs, pv = part_b(ctx)
        extras["perm_observed_bacc_screen15"] = f"{obs:.4f}"
        extras["perm_empirical_p_199"] = f"{pv:.4f}"
    if "c" in parts:
        p("=== PART c: healthy-skin control (466) ===")
        r = part_c(ctx)
        extras["skin_snv_bacc_466"] = f"{r['skin_bacc']:.4f}"
        extras["H2_control_bacc_466"] = f"{r['h2_bacc']:.4f}"
        extras["skin_vs_H2_delta_p"] = f"{r['delta']:+.4f}/{r['p']:.4f}"
    if "d" in parts:
        p("=== PART d: mask sensitivity ===")
        m = part_d(ctx)
        for _, r in m.iterrows():
            extras[f"mask_{r['variant']}_bacc"] = f"{r['bacc_mean']:.4f}"
    if "e" in parts:
        p("=== PART e: NCC subsets (descriptive) ===")
        n = part_e(ctx)
        for _, r in n.iterrows():
            extras[f"{r['subset']}_H2_bacc"] = f"{r['bacc_mean']:.4f}"
    if "f" in parts:
        p("=== PART f: composition ===")
        part_f(ctx, extras)

    p(f"[done] parts={sorted(parts)} total {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
