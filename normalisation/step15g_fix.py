r"""
Step 15g-fix -- REFINED TECHNICAL AUDIT (plan 15, section "5. Steps 15d
and 15g-fix", part "15g-fix").

Fixes the incomplete permutation protocol of step15g (there the splits
stayed stratified by the TRUE labels while the labels were permuted).

Parts (--parts, default "abcd"):
  a  NEW permutation null, 199 iterations. Per iteration i:
       seed = 42 + i; GLOBAL patient-level label permutation yp;
       then REPRODUCE the stratified splitting procedure ON THE PERMUTED
       labels (same RepeatedStratifiedKFold 5x10, seed=42, first repeat
       = blocks 0-4, each patient in exactly one test fold); RF on the 12
       technical features; statistic = bacc pooled over the OOF of the
       FULL REPEAT with the FIXED 8 classes.
     The observed statistic uses the same scheme with the TRUE labels and
     the OWN splits (blocks 0-4 of splits.json). p = (1 + #{null >= obs}) /
     (199 + 1). The old p=0.015 is compared but NOT transferred to H2.
       -> step15g_fix_permutation.csv
  b  skin-only control on the common 466 cohort: mean/std over 50 blocks
     (same scheme as step15g), verify bacc 0.1738 and delta_vs_H2
     -0.1581, plus pooled-OOF values.
       -> step15g_fix_skin_summary.csv
  c  QC groups on the same 466 cohort, groups fixed in advance:
       NCC:  <0.8 / >=0.8           (patient_audit, threshold 0.8)
       saturation: >5% / <=5%       (step25a_roi_manifest sat_frac_roi64,
                                     read-only, column fixed in advance)
       mask area: lower / upper half by the 466 median
     Models: H2 (RF+H2 = the step18 "control", 250 cols) and the 12-col
     tech-clf. Class compositions + metrics, descriptive, no causality.
       -> step15g_fix_qc_groups.csv
  d  composition clarifications: patients with several masks (4), the
     hole-filling log of step6a (pixels/extract_report.csv), and the
     602->480->467 transition (key rows copied from the existing
     step15g_composition.csv, read-only).
       -> step15g_fix_qc_composition.csv

Rules: n_jobs=4, ASCII-only prints, read-only towards the raw dataset and
existing result files, new files only with the step15g_fix_ prefix,
caches make every part resumable.
Run from normalisation/:  ..\venv\Scripts\python.exe -u step15g_fix.py
"""
import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             f1_score, recall_score)
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler

import step1_protocol as s1

warnings.filterwarnings("ignore")

OUT = s1.RESULTS_DIR
HERE = Path(__file__).resolve().parent
CACHE = OUT / "step15g_fix_partial"
PIXELS = HERE / "pixels"
SKIN_CSV = HERE.parent / "skin_norm" / "skin_spectra_v2.csv"
MANIFEST = OUT / "step25a_roi_manifest.csv"
COMPOSITION_15G = OUT / "step15g_composition.csv"

METRICS = ("acc", "bacc", "f1")
DATASET = Path(r"D:\Projects\Целый датасет (Разложенный)")
DATASET_ALIGN = DATASET / "alignment_comprehensive_comparison.csv"
CHANCE = 0.125
N_SPEC = 151
WL = 450 + 2 * np.arange(N_SPEC)
EXCL_ID = "675495"
N_PERM = 199
PERM_SEED0 = 42
RSKF_SEED = 42                # same splitting seed as splits.json
N_REPEATS = 10                # plan procedure 5x10; first repeat = 5 folds
SCREEN_FOLDS = 5              # one full repeat per statistic
NCC_THR = 0.8
SAT_THR = 0.05                # 5% fixed in advance
REF_SKIN = 0.173751           # step15g_skin_only.csv (rounded 0.1738)
REF_DELTA = -0.158111         # step15g_skin_only.csv (rounded -0.1581)
REF_H2_466 = 0.331862         # step18 control RF on 466
REF_PERM_P_15G = 0.015        # old (incomplete) protocol

TECH_COLS = ["mask_area", "n_masks", "n_skin", "cov", "ring_bright",
             "hair_frac", "template_corr", "skin_status_code", "n_frames",
             "has_registered_cube", "ncc_aligned", "inspection_code"]
CLASSES8 = None               # set in load_ctx (encoded 0..7)


def p(msg):
    print(str(msg).encode("ascii", "replace").decode("ascii"), flush=True)


def snv(S):
    S = np.asarray(S, dtype=float)
    return (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-12)


def rf_mk():
    return RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                  random_state=s1.SEED, n_jobs=4)


def metric_block(y_true, y_pred):
    return dict(
        acc=accuracy_score(y_true, y_pred),
        bacc=balanced_accuracy_score(y_true, y_pred),
        f1=f1_score(y_true, y_pred, average="macro", zero_division=0),
    )


def bacc_fixed8(y_true, y_pred, n_classes=8):
    """Mean recall over the FIXED class set; absent class -> 0 (flagged
    separately by the caller when needed)."""
    r = recall_score(y_true, y_pred, average=None,
                     labels=np.arange(n_classes), zero_division=0)
    return float(np.mean(r))


def remap_splits(splits, drop, n_total):
    drop = set(drop)
    mp, new = {}, 0
    for old in range(n_total):
        if old in drop:
            continue
        mp[old] = new
        new += 1
    # dtype=int is essential: a fold whose test patients are ALL dropped
    # would otherwise become np.array([]) -> float64 and break indexing
    return [(np.array([mp[j] for j in tr if j not in drop], dtype=int),
             np.array([mp[j] for j in te if j not in drop], dtype=int))
            for tr, te in splits]


def check_classes(splits, yv, tag):
    bad = 0
    for tr, te in splits:
        if len(np.unique(yv[tr])) != 8 or len(np.unique(yv[te])) != 8:
            bad += 1
    p(f"[check] {tag}: {len(splits)} blocks, blocks without all 8 classes: "
      f"{bad}")
    return bad


def fit_predict(M, tr, te, y):
    imp = SimpleImputer(strategy="median").fit(M[tr])
    sc = StandardScaler().fit(imp.transform(M[tr]))
    clf = rf_mk().fit(sc.transform(imp.transform(M[tr])), y[tr])
    return clf.predict(sc.transform(imp.transform(M[te])))


def run_rf_cached(M, splits, yv, cache):
    """50-block RF with a CSV+NPZ cache (resumable). The NPZ holds the OOF
    predictions needed for pooled statistics; a CSV-only cache (older run)
    is recomputed once so that preds can be returned."""
    cache = Path(cache)
    pcach = cache.with_suffix(".npz")
    if cache.exists() and pcach.exists():
        df = pd.read_csv(cache)
        pr = np.load(pcach)["preds"]
        if (len(df) == len(splits) and "split" in df.columns
                and pr.shape == (len(splits), len(yv))):
            p(f"  cached {cache.name}: rows={len(df)}")
            return df, pr
    preds = np.full((len(splits), len(yv)), -1, dtype=np.int16)
    rows = []
    t0 = time.time()
    for k, (tr, te) in enumerate(splits):
        if len(te) == 0:
            # all test patients of this fold were dropped by the subset
            # remap (small groups): record NaN, pandas means skip it
            rows.append(dict(split=k, acc=np.nan, bacc=np.nan, f1=np.nan,
                             **{f"recall_c{c}": np.nan for c in range(8)}))
            continue
        preds[k, te] = fit_predict(M, tr, te, yv)
        ye, yh = yv[te], preds[k, te]
        rows.append(dict(split=k, **metric_block(ye, yh),
                         **{f"recall_c{c}": v for c, v in enumerate(
                             recall_score(ye, yh, average=None,
                                         labels=np.arange(8),
                                         zero_division=0))}))
        if (k + 1) % 10 == 0:
            p(f"    block {k+1}/{len(splits)} ({cache.name}, "
              f"{time.time()-t0:.0f}s)")
    df = pd.DataFrame(rows)
    if len(splits) >= 50:                 # never poison the cache on smoke
        cache.parent.mkdir(parents=True, exist_ok=True)
        df.round(6).to_csv(cache, index=False)
        np.savez_compressed(pcach, preds=preds)
    return df, preds


def summary_rows(df, key_col, key_val=None):
    row = {key_col: key_val} if key_val is not None else {}
    for m in METRICS:
        row[f"{m}_mean"] = df[m].mean()
        row[f"{m}_std"] = df[m].std(ddof=1)
    return row


def pooled_from_preds(preds, yv):
    ys, yh = [], []
    for k in range(preds.shape[0]):
        te = np.flatnonzero(preds[k] >= 0)
        ys.append(yv[te])
        yh.append(preds[k][te])
    yt, yp = np.concatenate(ys), np.concatenate(yh)
    rec = recall_score(yt, yp, average=None, labels=np.arange(8),
                       zero_division=0)
    return dict(pooled_bacc_fixed8=float(np.mean(rec)),
                pooled_acc=float(accuracy_score(yt, yp)),
                pooled_f1=float(f1_score(yt, yp, average="macro",
                                         zero_division=0)),
                n_oof_rows=int(len(yt)))


# ==========================================================================
def load_ctx():
    global CLASSES8
    ctx = {}
    ids, X, y, le = s1.load_all()
    assert len(ids) == 467
    CLASSES8 = len(le.classes_)
    assert CLASSES8 == 8
    ctx.update(ids=ids, X=X, y=y, le=le)

    hdr = pd.read_csv(s1.FEATURES_DIR / s1.DATASETS["Med+ABCD"],
                      sep=s1.CSV_SEP, nrows=0).columns
    n_spec = sum(c.startswith("wl_") for c in hdr)
    abcd = X["Med+ABCD"][:, n_spec:]
    z = np.load(OUT / "step13_features.npz")
    tmed, disp = z["tmed"], z["disp"]
    H2 = np.hstack([snv(tmed), abcd, disp])
    assert H2.shape == (467, 250)
    ctx["H2"] = H2

    audit = pd.read_csv(OUT / "patient_audit.csv", dtype={"patient_id": str})
    assert audit.patient_id.tolist() == ids
    ctx["audit"] = audit

    skin = pd.read_csv(SKIN_CSV, dtype={"Patient_ID": str})
    align = pd.read_csv(DATASET_ALIGN, dtype={"patient_id": str})
    assert align["patient_id"].is_unique
    ctx.update(skin=skin, align=align)

    status_map = {s: i for i, s in enumerate(
        sorted(skin["status"].dropna().unique()))}
    insp_map = {s: i for i, s in enumerate(
        sorted(align["inspection_status"].dropna().unique()))}
    tech = audit.copy()
    tech["skin_status_code"] = tech["skin_status"].map(
        lambda v: status_map.get(v, np.nan))
    tech["inspection_code"] = tech["inspection_status"].map(
        lambda v: insp_map.get(v, np.nan))
    T = tech[TECH_COLS].astype(float).values
    assert np.isnan(T).mean() < 0.05
    ctx["tech"] = T

    splits = s1.get_splits(y, OUT / "splits.json")
    assert len(splits) == 50
    ctx["splits"] = splits
    ctx["n_train"] = float(np.mean([len(tr) for tr, _ in splits]))
    ctx["n_test"] = float(np.mean([len(te) for _, te in splits]))
    p(f"[ctx] n_train={ctx['n_train']:.1f} n_test={ctx['n_test']:.1f}")
    return ctx


# ==========================================================================
# PART a -- new permutation null (global label shuffle + stratified
#           re-splitting on the PERMUTED labels, pooled OOF of 1 repeat)
# ==========================================================================
def perm_statistic(M, splits5, yv, y_fit=None, repeats=1):
    """RF on M; statistic = bacc pooled over the folds of `repeats`
    full repeats (each patient exactly `repeats` times) with the FIXED 8
    classes. Returns (bacc, n_folds_missing_class)."""
    yf = yv if y_fit is None else y_fit
    preds = np.full((len(splits5), len(yv)), -1, dtype=np.int16)
    bad = 0
    for k, (tr, te) in enumerate(splits5):
        if (len(np.unique(yf[tr])) != 8 or len(np.unique(yf[te])) != 8):
            bad += 1
        preds[k, te] = fit_predict(M, tr, te, yf)
    # pooled over the full repeat(s): every patient exactly `repeats` times
    yt = np.concatenate([yv[te] for _, te in splits5])
    yp = np.concatenate([preds[k][te] for k, (_, te) in enumerate(splits5)])
    assert len(yt) == len(yv) * repeats, "repeat coverage mismatch"
    return bacc_fixed8(yt, yp), bad


def part_a(ctx, n_perm=N_PERM, repeats=1, smoke=0):
    CACHE.mkdir(parents=True, exist_ok=True)
    M = ctx["tech"]
    y = ctx["y"]
    splits = ctx["splits"]
    path = OUT / ("step15g_fix_permutation.csv" if repeats == 1
                  else f"step15g_fix_permutation_r{repeats}.csv")
    if smoke:
        path = CACHE / "smoke_permutation.csv"   # never touch final output

    # observed: TRUE labels, OWN splits, first full repeat (blocks 0-4)
    obs_cache = CACHE / "perm_observed_repeats1.csv"
    if obs_cache.exists() and not smoke:
        obs = float(pd.read_csv(obs_cache).bacc.iloc[0])
        p(f"[perm] observed cached: pooled bacc={obs:.4f}")
    else:
        obs, bad_obs = perm_statistic(M, splits[:5 * repeats], y,
                                      repeats=repeats)
        pd.DataFrame([dict(bacc=obs,
                           n_folds_missing_class=bad_obs)]
                     ).to_csv(obs_cache, index=False)
        p(f"[perm] observed (true labels, own splits, {repeats} repeat(s) "
          f"= blocks 0-{5 * repeats - 1}): pooled bacc={obs:.4f}, folds "
          f"missing class={bad_obs}")

    done = {}
    if path.exists():
        old = pd.read_csv(path)
        for _, r in old[old.kind == "perm"].iterrows():
            done[int(r["perm"])] = (float(r["bacc"]),
                                    int(r.get("n_folds_missing_class", 0)))
        p(f"[perm] resuming: {len(done)} permutations already computed")

    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=N_REPEATS,
                                   random_state=RSKF_SEED)
    t0 = time.time()
    rows = []
    for i in range(1, n_perm + 1):
        if i not in done:
            rng = np.random.default_rng(PERM_SEED0 + i)
            yp = rng.permutation(y)              # global shuffle of labels
            # reproduce the stratified splitting procedure ON yp
            all_splits = [(tr, te) for tr, te in
                          rskf.split(np.zeros(len(y)), yp)]
            splits5 = all_splits[:5 * repeats]   # full repeats only
            b, bad = perm_statistic(M, splits5, y, y_fit=yp,
                                    repeats=repeats)
            done[i] = (b, bad)
            if i % 10 == 0:
                p(f"[perm] {i}/{n_perm} pooled bacc={b:.4f} "
                  f"({time.time()-t0:.0f}s)")
            if not smoke:
                CACHE.mkdir(parents=True, exist_ok=True)
                pd.DataFrame([dict(perm=i, bacc=b,
                                   n_folds_missing_class=bad)]
                             ).to_csv(CACHE / f"permfix_{i:03d}.csv",
                                      index=False)
        rows.append(dict(perm=i, seed=PERM_SEED0 + i, bacc=done[i][0],
                         kind="perm", empirical_p=np.nan,
                         n_folds_missing_class=done[i][1]))
        if i % 20 == 0:
            _write_perm(path, rows, obs)

    ge = sum(1 for i in range(1, n_perm + 1) if done[i][0] >= obs)
    p_val = (1 + ge) / (1 + n_perm)
    _write_perm(path, rows, obs, p_val=p_val, ge=ge)
    null = np.array([done[i][0] for i in range(1, n_perm + 1)])
    p(f"[perm] empirical p = (1 + {ge})/(1 + {n_perm}) = {p_val:.4f}")
    p(f"[perm] null mean={null.mean():.4f} std={null.std(ddof=1):.4f} "
      f"q95={np.percentile(null, 95):.4f} max={null.max():.4f} "
      f"(old incomplete protocol: obs=0.1733, p={REF_PERM_P_15G})")
    n_bad = sum(1 for i in range(1, n_perm + 1) if done[i][1] > 0)
    p(f"[perm] permutations with a fold missing a class: {n_bad}/{n_perm}")
    return dict(obs=obs, p=p_val, ge=ge, null_mean=null.mean(),
                null_std=null.std(ddof=1), n_bad=n_bad)


def _write_perm(path, rows, obs, p_val=None, ge=None):
    df = pd.DataFrame(rows)
    obs_row = dict(perm=0, seed=-1, bacc=obs, kind="obs",
                   empirical_p=np.nan if p_val is None else p_val,
                   n_folds_missing_class=np.nan)
    if ge is not None:
        obs_row["n_perm_ge_obs"] = ge
    out = pd.concat([pd.DataFrame([obs_row]), df], ignore_index=True)
    if "n_perm_ge_obs" not in out.columns:
        out["n_perm_ge_obs"] = np.nan
    out["protocol"] = ("new: global label shuffle seed=42+i, then "
                       "stratified re-split ON permuted labels, full "
                       "repeat(s) of 5 folds, pooled OOF, fixed 8 classes")
    out.round(6).to_csv(path, index=False)


# ==========================================================================
# PART b -- skin-only control on the 466 cohort
# ==========================================================================
def part_b(ctx, smoke=0):
    CACHE.mkdir(parents=True, exist_ok=True)
    ids, y, skin = ctx["ids"], ctx["y"], ctx["skin"]
    i_excl = ids.index(EXCL_ID)
    keep = [i for i in range(len(ids)) if i != i_excl]
    ids466 = [ids[i] for i in keep]
    y466 = y[keep]
    splits466 = remap_splits(ctx["splits"], [i_excl], 467)
    assert check_classes(splits466, y466, "cohort466") == 0

    sk_i = skin.set_index("Patient_ID")
    skin_cols = [f"skin_{w}nm" for w in WL]
    assert all(c in sk_i.columns for c in skin_cols)
    Hs = sk_i.loc[ids466, skin_cols].to_numpy(dtype=float)
    S_snv = snv(Hs)
    H2_466 = ctx["H2"][keep]
    n_train = float(np.mean([len(tr) for tr, _ in splits466]))
    n_test = float(np.mean([len(te) for _, te in splits466]))

    folds, preds_store = {}, {}
    sb = splits466[:smoke] if smoke else splits466
    for vname, M in (("skin_snv", S_snv), ("H2_control", H2_466)):
        folds[vname], preds_store[vname] = run_rf_cached(
            M, sb, y466, CACHE / f"skinfix__{vname}.csv")

    delta, t_stat, p_val = s1.corrected_ttest(
        folds["skin_snv"]["bacc"].values, folds["H2_control"]["bacc"].values,
        n_train, n_test)

    skin_mean = float(folds["skin_snv"].bacc.mean())
    h2_mean = float(folds["H2_control"].bacc.mean())
    p(f"[skin] skin_snv bacc={skin_mean:.4f} (ref {REF_SKIN:.4f}, "
      f"diff={skin_mean - REF_SKIN:+.6f})")
    p(f"[skin] H2_control bacc={h2_mean:.4f} (ref {REF_H2_466:.4f}, "
      f"diff={h2_mean - REF_H2_466:+.6f})")
    p(f"[skin] delta vs H2={delta:+.4f} (ref {REF_DELTA:+.4f}, "
      f"diff={delta - REF_DELTA:+.6f}) t={t_stat:.3f} p={p_val:.6f}")

    rows = []
    for vname, d in folds.items():
        pooled = pooled_from_preds(preds_store[vname], y466)
        rows.append(dict(kind="mean", variant=vname,
                         **summary_rows(d, "variant"),
                         pooled_bacc=pooled["pooled_bacc_fixed8"],
                         pooled_acc=pooled["pooled_acc"],
                         pooled_f1=pooled["pooled_f1"],
                         delta_vs_H2=np.nan, t_stat=np.nan, p_value=np.nan,
                         ref_value=np.nan, diff_vs_ref=np.nan,
                         note="mean over 50 blocks, 466 cohort"))
        rows.append(dict(kind="std", variant=vname,
                         **{f"{m}_mean": d[m].std(ddof=1) for m in METRICS},
                         **{f"{m}_std": np.nan for m in METRICS},
                         pooled_bacc=np.nan, pooled_acc=np.nan,
                         pooled_f1=np.nan, delta_vs_H2=np.nan,
                         t_stat=np.nan, p_value=np.nan, ref_value=np.nan,
                         diff_vs_ref=np.nan, note="sd over 50 blocks"))
        ref = REF_SKIN if vname == "skin_snv" else REF_H2_466
        rows.append(dict(kind="verify", variant=vname,
                         **{f"{m}_mean": np.nan for m in METRICS},
                         **{f"{m}_std": np.nan for m in METRICS},
                         pooled_bacc=np.nan, pooled_acc=np.nan,
                         pooled_f1=np.nan, delta_vs_H2=np.nan,
                         t_stat=np.nan, p_value=np.nan, ref_value=ref,
                         diff_vs_ref=d.bacc.mean() - ref,
                         note="vs step15g_skin_only.csv / step18"))
    rows.append(dict(kind="test", variant="skin_vs_H2_corrected_t",
                     **{f"{m}_mean": np.nan for m in METRICS},
                     **{f"{m}_std": np.nan for m in METRICS},
                     pooled_bacc=np.nan, pooled_acc=np.nan, pooled_f1=np.nan,
                     delta_vs_H2=delta, t_stat=t_stat, p_value=p_val,
                     ref_value=REF_DELTA, diff_vs_ref=delta - REF_DELTA,
                     note="paired corrected t (Nadeau-Bengio), family=1, "
                          "466 patients, 50 blocks"))
    out = pd.DataFrame(rows)
    if not smoke:
        out.round(6).to_csv(OUT / "step15g_fix_skin_summary.csv",
                            index=False)
        p("[skin] saved step15g_fix_skin_summary.csv")
    return dict(skin=skin_mean, h2=h2_mean, delta=delta, t=t_stat, p=p_val)


# ==========================================================================
# PART c -- QC groups on the 466 cohort (fixed in advance)
# ==========================================================================
def part_c(ctx, smoke=0):
    CACHE.mkdir(parents=True, exist_ok=True)
    ids, y, audit = ctx["ids"], ctx["y"], ctx["audit"]
    i_excl = ids.index(EXCL_ID)
    keep = [i for i in range(len(ids)) if i != i_excl]
    ids466 = [ids[i] for i in keep]
    y466 = y[keep]
    splits466 = remap_splits(ctx["splits"], [i_excl], 467)
    ncc = audit["ncc_aligned"].to_numpy(float)[keep]
    area = audit["mask_area"].to_numpy(float)[keep]
    area_med = float(np.median(area))

    man = pd.read_csv(MANIFEST, dtype={"patient_id": str})
    sat = man.set_index("patient_id")["sat_frac_roi64"].reindex(
        ids466).to_numpy(float)
    assert not np.isnan(sat).any(), "saturation join failed"

    groups = {
        ("ncc", "ncc_ge_0.8"): ncc >= NCC_THR,
        ("ncc", "ncc_lt_0.8"): ncc < NCC_THR,
        ("saturation", "sat_roi64_gt_5pct"): sat > SAT_THR,
        ("saturation", "sat_roi64_le_5pct"): sat <= SAT_THR,
        ("mask_area", "area_lo_median"): area <= area_med,
        ("mask_area", "area_hi_median"): area > area_med,
    }
    models = {"H2_RF_control": ctx["H2"][keep],       # RF+H2 = step18 control
              "tech_RF_12col": ctx["tech"][keep]}
    cls_names = ctx["le"].classes_

    rows = []
    t0 = time.time()
    for (gtype, gname), mask in groups.items():
        keep_idx = np.flatnonzero(mask)
        drop_idx = np.flatnonzero(~mask)
        ys = y466[keep_idx]
        splits_s = remap_splits(splits466, drop_idx.tolist(), len(y466))
        if smoke:
            splits_s = splits_s[:smoke]
        bad = check_classes(splits_s, ys, gname)
        counts = np.bincount(ys, minlength=8)
        for mname, M in models.items():
            cache = CACHE / f"qcfix__{gname}__{mname}.csv"
            folds, _ = run_rf_cached(M[keep_idx], splits_s, ys, cache)
            row = dict(group_type=gtype, group=gname, model=mname,
                       n_patients=int(len(keep_idx)), n_classes=int(
                           (counts > 0).sum()),
                       blocks_missing_class=bad,
                       **{f"n_{cls_names[c]}": int(counts[c])
                          for c in range(8)},
                       **summary_rows(folds, "group"),
                       note="descriptive only: class compositions differ "
                            "between groups, no causality claimed")
            rows.append(row)
            p(f"[qc] {gname}/{mname}: n={len(keep_idx)} "
              f"bacc={row['bacc_mean']:.4f}+-{row['bacc_std']:.4f} "
              f"classes={row['n_classes']} ({time.time()-t0:.0f}s)")
    out = pd.DataFrame(rows)
    if not smoke:
        out.round(6).to_csv(OUT / "step15g_fix_qc_groups.csv", index=False)
        p(f"[qc] saved step15g_fix_qc_groups.csv rows={len(out)}")
    return out


# ==========================================================================
# PART d -- composition clarifications (references, no re-estimation)
# ==========================================================================
def part_d(ctx, smoke=0):
    audit = ctx["audit"]
    rows = []

    def add(section, metric, value, source):
        rows.append(dict(section=section, metric=metric, value=value,
                         source=source))

    # patients with several masks (4)
    multi = audit[audit.n_masks > 1]
    add("multi_mask", "patients_with_several_masks", int(len(multi)),
        "patient_audit.csv (read-only)")
    for _, r in multi.iterrows():
        add("multi_mask", f"patient_{r.patient_id}",
            f"n_masks={int(r.n_masks)};class={r['class']};"
            f"mask_area={int(r.mask_area)}", "patient_audit.csv")
    add("multi_mask", "mask_file_rule",
        "pixels/<pid>.npz keeps ONE mask_file: first by alphabet "
        "(step6a_extract_pixels.py)", "step6a_extract_pixels.py")

    # hole-filling log from step6a
    rep_path = PIXELS / "extract_report.csv"
    if rep_path.exists():
        rep = pd.read_csv(rep_path, dtype={"id": str})
        filled = rep[rep.n_added > 0]
        add("hole_filling", "patients_with_filled_holes", int(len(filled)),
            "pixels/extract_report.csv (step6a, read-only)")
        add("hole_filling", "total_pixels_added", int(rep.n_added.sum()),
            "pixels/extract_report.csv")
        add("hole_filling", "max_frac_added", f"{rep.frac_added.max():.4f}",
            "pixels/extract_report.csv")
        add("hole_filling", "patients_frac_added_gt_1pct",
            int((rep.frac_added > 0.01).sum()),
            "pixels/extract_report.csv")
        if len(filled):
            top = filled.sort_values("frac_added", ascending=False).head(10)
            add("hole_filling", "top10_frac_added",
                ";".join(f"{r.id}={r.frac_added:.3f}" for _, r in
                         top.iterrows()), "pixels/extract_report.csv")
        add("hole_filling", "filling_method",
            "binary_fill_holes on the >127 mask before pixel extraction "
            "(step6a)", "step6a_extract_pixels.py")
    else:
        add("hole_filling", "extract_report", "not found", str(rep_path))

    # 602 -> 480 -> 467: copy the key rows of the existing file
    if COMPOSITION_15G.exists():
        comp = pd.read_csv(COMPOSITION_15G)
        key = comp[(comp.section == "cohort") |
                   (comp.metric.isin(["patients_with_2_masks",
                                      "mask_area_min_median_max",
                                      "excluded_rejected_final"]))]
        for _, r in key.iterrows():
            add(r.section, r.metric, r.value,
                "COPIED from step15g_composition.csv: " + str(r.source))
        add("transition", "602_480_467_note",
            "602 = files before QC (plan, not re-derivable); 480 = raw "
            "class folders after QC; 467 = in-sample; 13 candidates "
            "checked and NOT returned",
            "step15g_composition.csv (read-only)")
    # brightness: no dedicated column (step15g G4 was empty)
    add("brightness", "dedicated_column",
        "none in patient_audit (step15g group G4 = EMPTY); ring_bright "
        "and cov live in the G3 skin-QC group; area is covered by "
        "mask_area (median split above)", "patient_audit.csv")

    out = pd.DataFrame(rows)
    if not smoke:
        out.to_csv(OUT / "step15g_fix_qc_composition.csv", index=False,
                   encoding="utf-8")
        p(f"[composition] rows={len(out)} -> step15g_fix_qc_composition.csv")
    return out


# ==========================================================================
def main():
    global N_PERM
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default="abcd")
    ap.add_argument("--nperm", type=int, default=N_PERM)
    ap.add_argument("--repeats", type=int, default=1,
                    help="repeats per statistic (plan: 1 full repeat)")
    ap.add_argument("--smoke", type=int, default=0,
                    help="limits for smoke tests (0 = full)")
    a = ap.parse_args()
    parts = set(a.parts.strip().lower())
    N_PERM = int(a.nperm)
    smoke = int(a.smoke)
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    ctx = load_ctx()

    if "a" in parts:
        p("=== PART a: new permutation null (global shuffle + re-split) ===")
        r = part_a(ctx, n_perm=smoke or N_PERM, repeats=a.repeats,
                   smoke=smoke)
        p(f"[perm] done: obs={r['obs']:.4f} p={r['p']:.4f} "
          f"(old protocol p={REF_PERM_P_15G})")
    if "b" in parts:
        p("=== PART b: skin-only on the 466 cohort ===")
        part_b(ctx, smoke=smoke)
    if "c" in parts:
        p("=== PART c: QC groups (fixed in advance) ===")
        part_c(ctx, smoke=smoke)
    if "d" in parts:
        p("=== PART d: composition clarifications ===")
        part_d(ctx, smoke=smoke)
    p(f"[done] parts={sorted(parts)} smoke={smoke} "
      f"total {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
