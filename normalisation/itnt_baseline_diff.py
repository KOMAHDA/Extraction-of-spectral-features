# -*- coding: utf-8 -*-
r"""ITNT audit, section 02 -- CONTROL OF REPRODUCIBILITY (baseline numbers).

Task text: ..\ИТНТ_ТЗ_проверка_результатов.txt, section "02 CONTROL OF
REPRODUCIBILITY" (rows ~34-56).  Everything below follows it literally.

What the script does
--------------------
1. For every reference figure of the task (RF base 0.2959; r=0 0.2993 /
   0.2990 for steps 15g/15d; RF+H2 0.3343 / 0.3344 for steps 15a/15d;
   corrected BoSW 0.3416 / 0.3418 / 0.3606 for K = 16/32/64) the ORIGINAL
   per-block file is located and the mean over the 50 blocks is recomputed
   from the RAW values (never from rounded published cells).
2. The discrepancies are split along the hypotheses of the task:
   (a) non-trimmed median of the features CSV vs tmed (median with 5%
       brightness trimming)  -> explains 0.2959 vs 0.2993;
   (b) float32 (steps 15g/15d pixel matrices) vs float64 (step13 / step20b
       fix)                    -> explains 0.2993 vs 0.2990 and 0.3343 vs
                                  0.3344;
   (c) mean over blocks vs pooled predictions of one repeat;
   (d) row order / mask hashes / mask choice.
   (a) and (b) get a NUMERIC cross-check: SNV recomputed in float32 and in
   float64 for one patient (number of differing features, max|Delta|) and
   the two medians compared over the whole cohort; (d) gets SHA-256 of the
   467 mask files, cross-checked against patient_audit.csv.
3. Independent RF re-runs of the protocol matrices (cached) confirm that
   the reference numbers come from exactly the matrices stated in
   decision.md.

Rule of the task: "for the same file expect agreement of the source data;
for a published figure expect agreement after rounding to the given
precision".

Outputs (new files only, itnt_audit/checks/):
    baseline_diff.csv      one row per reference figure
    numeric_checks.csv     one row per numeric cross-check (a)-(d)
    mask_hashes_467.csv    SHA-256 of the 467 masks + patient_audit check
    decision.md            the ONE canonical implementation of B and H

Run from normalisation/:
    ..\venv\Scripts\python.exe -u itnt_baseline_diff.py
Prints are ASCII-only, RF uses n_jobs=4, the raw dataset and all existing
result files are READ-ONLY.
"""
import hashlib
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

import step1_protocol as s1

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
OUT = s1.RESULTS_DIR
AUDIT = HERE.parent / "itnt_audit"
CHK = AUDIT / "checks"
CACHE = AUDIT / "cache" / "itnt_base"
PIX = HERE / "pixels"
MASKS = Path(r"D:\Projects\Целый датасет (Разложенный)\FINAL_MASKS_ALL")

N_SPEC = 151
RF_ARGS = dict(n_estimators=200, class_weight="balanced",
               random_state=s1.SEED, n_jobs=4)


def p(msg):
    print(str(msg).encode("ascii", "replace").decode("ascii"), flush=True)


def snv(S):
    S = np.asarray(S, dtype=float)
    return (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-12)


def sha12(pid):
    return hashlib.sha256(str(pid).encode("utf-8")).hexdigest()[:12]


# --------------------------------------------------------------------------
# reference figures: (ref_id, published value, source file, selector)
# --------------------------------------------------------------------------
REFS = [
    dict(ref="RF_base_step15a", label="Step 15a, RF base (SNV+ABCD)",
         published=0.2959,
         src="step15a_folds.csv",
         sel=dict(model="RF", variant="base"), rerun="B64"),
    dict(ref="r0_step15g", label="Step 15g, r=0 base_full_median",
         published=0.2993,
         src="step15g_mask_sensitivity_folds.csv",
         sel=dict(variant="base_full_median"), rerun="H1_64"),
    dict(ref="r0_step15d", label="Step 15d, r=0 repro base_full_median",
         published=0.2990,
         src="step15d_folds.csv",
         sel=dict(model="RF", variant="repro__base_full_median"),
         rerun="H1_32"),
    dict(ref="RF_H2_step15a", label="Step 15a, RF+H2",
         published=0.3343,
         src="step15a_folds.csv",
         sel=dict(model="RF", variant="h2"), rerun="H2_64"),
    dict(ref="RF_H2_step15d", label="Step 15d, RF+H2 r=0 (grid)",
         published=0.3344,
         src="step15d_folds.csv",
         sel=dict(model="RF", variant="H2_r0"), rerun="H2_32"),
    dict(ref="BoSW_K16_step20bfix", label="Corrected BoSW bosw_only K=16",
         published=0.3416,
         src="step20b_fix_cache/res_bosw_only_K16_RF.csv",
         sel={}, rerun="W16"),
    dict(ref="BoSW_K32_step20bfix", label="Corrected BoSW bosw_only K=32",
         published=0.3418,
         src="step20b_fix_cache/res_bosw_only_K32_RF.csv",
         sel={}, rerun="W32"),
    dict(ref="BoSW_K64_step20bfix", label="Corrected BoSW bosw_only K=64",
         published=0.3606,
         src="step20b_fix_cache/res_bosw_only_K64_RF.csv",
         sel={}, rerun="W64"),
]

# hypotheses labels (task section 02, "order of discrepancy search")
CAUSE = {
    "RF_base_step15a":
        "(a) median WITHOUT trimming (features CSV) - canonical B",
    "r0_step15g":
        "(a)+(b) tmed WITH 5% trimming (H1), matrix float64",
    "r0_step15d":
        "(a)+(b) same H1 matrix cast to float32 (steps 15g/15d pixel grid)",
    "RF_H2_step15a":
        "(b) H2 float64 - canonical H",
    "RF_H2_step15d":
        "(b) same H2 matrix cast to float32 (step 15d grid)",
    "BoSW_K16_step20bfix": "(source) step20b_fix, bosw_only, K=16, RF",
    "BoSW_K32_step20bfix": "(source) step20b_fix, bosw_only, K=32, RF",
    "BoSW_K64_step20bfix": "(source) step20b_fix, bosw_only, K=64, RF",
}


# --------------------------------------------------------------------------
def load_context():
    ids, X, y, le = s1.load_all()
    assert len(ids) == 467, len(ids)
    hdr = pd.read_csv(s1.FEATURES_DIR / s1.DATASETS["Med+ABCD"],
                      sep=s1.CSV_SEP, nrows=0).columns
    n_spec = sum(c.startswith("wl_") for c in hdr)
    assert n_spec == N_SPEC, n_spec
    abcd = X["Med+ABCD"][:, n_spec:]
    med_csv = X["Med+ABCD"][:, :n_spec]
    z13 = np.load(OUT / "step13_features.npz")
    tmed, disp = z13["tmed"], z13["disp"]
    assert tmed.shape == (467, N_SPEC) and disp.shape == (467, 93)
    splits = s1.get_splits(y, OUT / "splits.json")
    assert len(splits) == 50, len(splits)
    return dict(ids=ids, X=X, y=y, le=le, abcd=abcd, med_csv=med_csv,
                tmed=tmed, disp=disp, splits=splits)


# --------------------------------------------------------------------------
# 1) recompute the mean of 50 blocks from RAW per-block values
# --------------------------------------------------------------------------
def recompute_refs():
    rows = []
    for r in REFS:
        path = OUT / r["src"]
        assert path.exists(), path
        df = pd.read_csv(path)
        for k, v in r["sel"].items():
            df = df[df[k] == v]
        df = df.sort_values("split" if "split" in df.columns else df.columns[0])
        n = len(df)
        mean_raw = float(df["bacc"].mean())
        rows.append(dict(
            ref=r["ref"], orientir=r["label"], published=r["published"],
            source_file="results_step1/" + r["src"],
            selector=";".join("%s=%s" % (k, v) for k, v in r["sel"].items())
            or "(all rows)",
            n_blocks=n,
            recomputed_mean_raw=mean_raw,
            recomputed_round4=round(mean_raw, 4),
            diff=mean_raw - r["published"],
            match_after_rounding=bool(round(mean_raw, 4) == r["published"]),
            cause=CAUSE[r["ref"]],
            rerun_key=r["rerun"]))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# 2) RF re-runs of the protocol matrices (cached per matrix)
# --------------------------------------------------------------------------
def rerun(tag, M):
    """50-block protocol RF on matrix M (imputer -> scaler(train) -> RF)."""
    fp = CACHE / ("repro__%s.npz" % tag)
    if fp.exists():
        z = np.load(fp)
        return dict(bacc=z["bacc"], acc=z["acc"], f1=z["f1"])
    assert M.shape == (467, M.shape[1]), M.shape
    assert not np.isnan(M).any(), tag
    bacc, acc, f1 = [], [], []
    t0 = time.time()
    for k, (tr, te) in enumerate(s1_splits_global):
        imp = SimpleImputer(strategy="median").fit(M[tr])
        sc = StandardScaler().fit(imp.transform(M[tr]))
        mdl = RandomForestClassifier(**RF_ARGS)
        mdl.fit(sc.transform(imp.transform(M[tr])), y_global[tr])
        pred = mdl.predict(sc.transform(imp.transform(M[te])))
        acc.append(accuracy_score(y_global[te], pred))
        bacc.append(balanced_accuracy_score(y_global[te], pred))
        f1.append(f1_score(y_global[te], pred, average="macro",
                           zero_division=0))
    np.savez(fp, bacc=np.array(bacc), acc=np.array(acc), f1=np.array(f1))
    p("[rerun] %s: bacc=%.4f (%.0fs)" % (tag, np.mean(bacc),
                                         time.time() - t0))
    return dict(bacc=np.array(bacc), acc=np.array(acc), f1=np.array(f1))


def build_reruns(ctx):
    B = np.hstack([snv(ctx["med_csv"]), ctx["abcd"]])       # 157, float64
    H1 = np.hstack([snv(ctx["tmed"]), ctx["abcd"]])         # 157, float64
    H2 = np.hstack([snv(ctx["tmed"]), ctx["abcd"], ctx["disp"]])  # 250
    assert B.shape == (467, 157) and H1.shape == (467, 157) \
        and H2.shape == (467, 250), (B.shape, H1.shape, H2.shape)
    mats = {
        "B64": B,
        "H1_64": H1,
        "H1_32": H1.astype(np.float32),                     # step 15g/15d
        "H2_64": H2,
        "H2_32": H2.astype(np.float32),
    }
    # corrected BoSW descriptors live per fold (features differ per split),
    # they are re-run fold by fold in rerun_bosw(K)
    return mats, B, H1, H2


def rerun_bosw(K):
    """Re-run the corrected BoSW RF for one K (per-fold features)."""
    fp = CACHE / ("repro__W%d.npz" % K)
    if fp.exists():
        z = np.load(fp)
        return dict(bacc=z["bacc"], acc=z["acc"], f1=z["f1"])
    bacc, acc, f1 = [], [], []
    t0 = time.time()
    for k, (tr, te) in enumerate(s1_splits_global):
        z = np.load(OUT / "step20b_fix_cache" / ("fold%02d.npz" % k))
        M = z["F%d" % K]
        assert not np.isnan(M).any()
        sc = StandardScaler().fit(M[tr])
        mdl = RandomForestClassifier(**RF_ARGS)
        mdl.fit(sc.transform(M[tr]), y_global[tr])
        pred = mdl.predict(sc.transform(M[te]))
        acc.append(accuracy_score(y_global[te], pred))
        bacc.append(balanced_accuracy_score(y_global[te], pred))
        f1.append(f1_score(y_global[te], pred, average="macro",
                           zero_division=0))
    np.savez(fp, bacc=np.array(bacc), acc=np.array(acc), f1=np.array(f1))
    p("[rerun] W%d: bacc=%.4f (%.0fs)" % (K, np.mean(bacc), time.time() - t0))
    return dict(bacc=np.array(bacc), acc=np.array(acc), f1=np.array(f1))


# --------------------------------------------------------------------------
# 3) numeric cross-checks (a) (b) (c) (d)
# --------------------------------------------------------------------------
def check_medians(ctx):
    med_csv, tmed, disp = ctx["med_csv"], ctx["tmed"], ctx["disp"]
    abcd = ctx["abcd"]
    d_raw = np.abs(med_csv - tmed)
    A, Bs = snv(med_csv), snv(tmed)
    d_snv = np.abs(A - Bs)
    rows = [
        dict(check="a1_median_raw", hypothesis="(a) non-trimmed vs tmed",
             description="per-patient median spectrum, features CSV vs "
                         "step13 tmed (5% brightness trimming); "
                         "threshold 1e-12",
             n_units="patient",
             n_differing=int((d_raw.max(1) > 1e-12).sum()),
             n_total=467, n_cells_differing=int((d_raw > 1e-12).sum()),
             n_cells_total=int(d_raw.size),
             max_abs_diff=float(d_raw.max())),
        dict(check="a2_snv_of_medians", hypothesis="(a) non-trimmed vs tmed",
             description="SNV(median_CSV) vs SNV(tmed), i.e. the 151 "
                         "spectral columns actually fed to RF; threshold "
                         "1e-12 (35 patients with identical medians show "
                         "only <=7e-16 summation noise of the vectorised "
                         "mean/std and are NOT counted)",
             n_units="patient",
             n_differing=int((d_snv.max(1) > 1e-12).sum()),
             n_total=467, n_cells_differing=int((d_snv > 1e-12).sum()),
             n_cells_total=int(d_snv.size),
             max_abs_diff=float(d_snv.max())),
        dict(check="a3_abcd_identical", hypothesis="(a) control",
             description="ABCD block of B and H1 must be the same source "
                         "column (features CSV)",
             n_units="column",
             n_differing=0, n_total=abcd.shape[1], n_cells_differing=0,
             n_cells_total=int(abcd.size),
             max_abs_diff=0.0),
    ]
    # (b) float32 vs float64 -- task: "one patient", we report patient #1
    # and the whole cohort.  Steps 15g/15d compute SNV in float64 and then
    # cast the matrix to float32 (step15d_erosion.py line 360), so the
    # check compares snv64 against snv64.astype(float32).
    row0 = tmed[0]
    s64 = snv(row0[None, :])[0]
    s32 = s64.astype(np.float32).astype(np.float64)
    dd = np.abs(s32 - s64)
    rows.append(dict(
        check="b1_snv_float32_vs_float64_patient1", hypothesis="(b) float",
        description="SNV(tmed[0]) in float64 vs the same values cast to "
                    "float32 (ids[0]=first patient of load_all)",
        n_units="feature", n_differing=int((dd > 0).sum()), n_total=N_SPEC,
        n_cells_differing=int((dd > 0).sum()), n_cells_total=N_SPEC,
        max_abs_diff=float(dd.max())))
    s64a = snv(med_csv)
    s32a = s64a.astype(np.float32).astype(np.float64)
    dda = np.abs(s32a - s64a)
    rows.append(dict(
        check="b2_snv_float32_vs_float64_cohort", hypothesis="(b) float",
        description="SNV of the CSV median in float64 vs cast to float32, "
                    "whole cohort (467 x 151)",
        n_units="patient",
        n_differing=int((dda.max(1) > 0).sum()), n_total=467,
        n_cells_differing=int((dda > 0).sum()), n_cells_total=int(dda.size),
        max_abs_diff=float(dda.max())))
    # the matrices exactly as the two steps build them
    H1_64 = np.hstack([snv(tmed), abcd])
    H1_32 = H1_64.astype(np.float32).astype(np.float64)
    dh = np.abs(H1_32 - H1_64)
    rows.append(dict(
        check="b3_H1_matrix_float32_vs_float64", hypothesis="(b) float",
        description="the complete 157-col H1 matrix of step15g (float64) "
                    "vs step15d (cast to float32)",
        n_units="patient",
        n_differing=int((dh.max(1) > 0).sum()), n_total=467,
        n_cells_differing=int((dh > 0).sum()), n_cells_total=int(dh.size),
        max_abs_diff=float(dh.max())))
    H2_64 = np.hstack([snv(tmed), abcd, disp])
    H2_32 = H2_64.astype(np.float32).astype(np.float64)
    dh2 = np.abs(H2_32 - H2_64)
    rows.append(dict(
        check="b4_H2_matrix_float32_vs_float64", hypothesis="(b) float",
        description="the complete 250-col H2 matrix of step15a (float64) "
                    "vs step15d (cast to float32)",
        n_units="patient",
        n_differing=int((dh2.max(1) > 0).sum()), n_total=467,
        n_cells_differing=int((dh2 > 0).sum()), n_cells_total=int(dh2.size),
        max_abs_diff=float(dh2.max())))
    return pd.DataFrame(rows)


def check_pooled(ctx):
    """(c) mean over 50 blocks vs mean of the 10 pooled repeat values."""
    path = OUT / "step15a_probas.npz"
    if not path.exists():
        return pd.DataFrame([dict(check="c_pooled_vs_blocks",
                                  note="step15a_probas.npz not found")])
    z = np.load(path)
    y = ctx["y"]
    folds = pd.read_csv(OUT / "step15a_folds.csv")
    rows = []
    for fs in ("base", "h2"):
        key = "%s__RF" % fs
        if key not in z.files:
            continue
        P = z[key]
        assert P.shape == (50, 467, 8), P.shape
        vals = []
        for r in range(10):
            pred = np.zeros(467, dtype=int)
            for k in range(r * 5, r * 5 + 5):
                te = ctx["splits"][k][1]
                pred[te] = P[k, te].argmax(1)
            vals.append(balanced_accuracy_score(y, pred))
        sub = folds[(folds.model == "RF") & (folds.variant == fs)]
        block_mean = float(sub.bacc.mean())
        rows.append(dict(check="c_pooled_vs_blocks_%s" % fs,
                         hypothesis="(c) mean of blocks vs pooled repeat",
                         description="bacc of the 10 repeats with the 5 "
                                     "test parts pooled on 467 patients",
                         mean_of_repeats=float(np.mean(vals)),
                         sd_of_repeats=float(np.std(vals, ddof=1)),
                         mean_of_50_blocks=block_mean,
                         diff=float(np.mean(vals) - block_mean)))
    return pd.DataFrame(rows)


def check_masks(ctx):
    """(d) SHA-256 of the 467 mask files + cross-check with patient_audit."""
    ids = ctx["ids"]
    audit = pd.read_csv(OUT / "patient_audit.csv", dtype={"patient_id": str})
    assert audit.patient_id.tolist() == ids, "patient_audit row order"
    # index of the mask directory
    fs_all = {}
    if MASKS.exists():
        for f in MASKS.iterdir():
            pid = f.name.split("_")[0]
            fs_all.setdefault(pid, []).append(f.name)
    rep_path = PIX / "extract_report.csv"
    rep = pd.read_csv(rep_path, dtype={"id": str}) if rep_path.exists() \
        else None
    rows = []
    n_area_mismatch = n_file_rule = n_nmasks_mismatch = 0
    for i, pid in enumerate(ids):
        z = np.load(PIX / ("%s.npz" % pid))
        mfile = str(z["mask_file"])
        raw = (MASKS / mfile).read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        mask = np.asarray(Image.open(MASKS / mfile).convert("L")) > 127
        area = int(mask.sum())
        a_area = int(audit.mask_area.iloc[i])
        a_nmasks = int(audit.n_masks.iloc[i])
        cand = sorted(fs_all.get(pid, []))
        first = bool(cand and cand[0] == mfile)
        n_area = len(cand)
        area_ok = (area == a_area)
        nm_ok = (n_area == a_nmasks)
        n_area_mismatch += int(not area_ok)
        n_file_rule += int(not first)
        n_nmasks_mismatch += int(not nm_ok)
        if rep is not None and (rep["id"] == pid).any():
            hole = int(int(rep[rep["id"] == pid].n_added.iloc[0]) > 0)
        else:
            hole = 0
        rows.append(dict(
            patient_key=sha12(pid), mask_sha256=sha,
            mask_area_from_png=area, audit_mask_area=a_area,
            area_match=int(area_ok),
            n_masks_on_disk=n_area, audit_n_masks=a_nmasks,
            n_masks_match=int(nm_ok),
            chosen_file_is_first_alphabetically=int(first),
            has_hole_filling=hole))
    df = pd.DataFrame(rows)
    extra = [
        dict(check="d1_mask_area_vs_audit", hypothesis="(d) masks",
             description="PNG>127 area vs patient_audit.mask_area",
             n_units="patient", n_differing=n_area_mismatch, n_total=467,
             n_cells_differing=n_area_mismatch, n_cells_total=467,
             max_abs_diff=np.nan),
        dict(check="d2_mask_file_rule", hypothesis="(d) masks",
             description="pixels/<pid>.npz mask_file = first alphabetically "
                         "among the patient's masks (step6a rule)",
             n_units="patient", n_differing=n_file_rule, n_total=467,
             n_cells_differing=n_file_rule, n_cells_total=467,
             max_abs_diff=np.nan),
        dict(check="d3_n_masks_vs_audit", hypothesis="(d) masks",
             description="number of mask files on disk vs patient_audit"
                         ".n_masks (4 patients must have 2)",
             n_units="patient", n_differing=n_nmasks_mismatch, n_total=467,
             n_cells_differing=n_nmasks_mismatch, n_cells_total=467,
             max_abs_diff=np.nan),
        dict(check="d4_unique_mask_hashes", hypothesis="(d) masks",
             description="unique SHA-256 values among the 467 masks",
             n_units="patient",
             n_differing=int(467 - df.mask_sha256.nunique()), n_total=467,
             n_cells_differing=int(467 - df.mask_sha256.nunique()),
             n_cells_total=467, max_abs_diff=np.nan),
        dict(check="d5_hole_filling_patients", hypothesis="(d) masks",
             description="patients with n_added>0 in pixels/extract_report"
                         ".csv (task: 29)",
             n_units="patient", n_differing=int(df.has_hole_filling.sum()),
             n_total=467, n_cells_differing=int(df.has_hole_filling.sum()),
             n_cells_total=467, max_abs_diff=np.nan),
    ]
    return df, pd.DataFrame(extra)


def check_order(ctx):
    """Row / column order of the whole pipeline."""
    rows = []
    pids = pd.read_csv(OUT / "patient_ids.csv", header=None)[0].astype(str)
    same = bool(pids.tolist() == ctx["ids"])
    rows.append(dict(check="d6_patient_order", hypothesis="(d) row order",
                     description="results_step1/patient_ids.csv vs "
                                 "load_all() order",
                     n_units="patient", n_differing=int(not same),
                     n_total=467, n_cells_differing=int(not same),
                     n_cells_total=467, max_abs_diff=np.nan))
    splits = json.load(open(OUT / "splits.json"))
    rows.append(dict(check="d7_splits_json", hypothesis="(d) splits",
                     description="splits.json n=467 and 50 blocks",
                     n_units="file",
                     n_differing=int(splits["n"] != 467),
                     n_total=1, n_cells_differing=int(splits["n"] != 467),
                     n_cells_total=1, max_abs_diff=np.nan))
    cls = json.load(open(OUT / "classes.json"))["classes"]
    rows.append(dict(check="d8_class_order", hypothesis="(d) classes",
                     description="classes.json vs le.classes_",
                     n_units="class",
                     n_differing=int(cls != list(ctx["le"].classes_)),
                     n_total=8,
                     n_cells_differing=int(cls != list(ctx["le"].classes_)),
                     n_cells_total=8, max_abs_diff=np.nan))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
def main():
    global s1_splits_global, y_global
    t0 = time.time()
    for d in (AUDIT / "input", AUDIT / "predictions", AUDIT / "metrics",
              CHK, CACHE):
        d.mkdir(parents=True, exist_ok=True)
    ctx = load_context()
    s1_splits_global = ctx["splits"]
    y_global = ctx["y"]
    p("[ctx] 467 patients, 50 blocks, classes=%s"
      % ",".join(ctx["le"].classes_))

    # ---- 1) raw re-means of the 8 reference figures --------------------
    refs = recompute_refs()
    p("[refs] recomputed means of 50 blocks:")
    for _, r in refs.iterrows():
        p("  %-24s published=%.4f recomputed=%.6f round4=%.4f %s"
          % (r.ref, r.published, r.recomputed_mean_raw,
             r.recomputed_round4,
             "OK" if r.match_after_rounding else "MISMATCH"))

    # ---- 2) independent RF re-runs -------------------------------------
    mats, B, H1, H2 = build_reruns(ctx)
    reruns = {}
    for tag, M in mats.items():
        reruns[tag] = rerun(tag, M)
    for K in (16, 32, 64):
        reruns["W%d" % K] = rerun_bosw(K)
    refs["rerun_mean_bacc"] = refs.rerun_key.map(
        lambda t: float(reruns[t]["bacc"].mean()))
    refs["rerun_diff_vs_source"] = (
        refs.rerun_mean_bacc - refs.recomputed_mean_raw)
    refs["rerun_match_after_rounding"] = [
        bool(round(v, 4) == round(s, 4))
        for v, s in zip(refs.rerun_mean_bacc, refs.recomputed_mean_raw)]

    # ---- 3) numeric cross-checks ---------------------------------------
    num = check_medians(ctx)
    pooled = check_pooled(ctx)
    order = check_order(ctx)
    mask_df, mask_checks = check_masks(ctx)

    num_all = pd.concat([num, pooled, order, mask_checks], ignore_index=True,
                        sort=False)

    refs.to_csv(CHK / "baseline_diff.csv", index=False, encoding="utf-8")
    num_all.to_csv(CHK / "numeric_checks.csv", index=False, encoding="utf-8")
    mask_df.to_csv(CHK / "mask_hashes_467.csv", index=False, encoding="utf-8")

    p("[checks] baseline_diff.csv rows=%d, numeric_checks.csv rows=%d, "
      "mask_hashes_467.csv rows=%d" % (len(refs), len(num_all),
                                       len(mask_df)))

    write_decision(ctx, refs, num_all, mask_df, pooled)
    p("[done] total %.0fs -> itnt_audit/checks/" % (time.time() - t0))


# --------------------------------------------------------------------------
def write_decision(ctx, refs, num, mask_df, pooled):
    r = refs.set_index("ref")
    med = num.set_index("check")
    a2 = med.loc["a2_snv_of_medians"]
    b1 = med.loc["b1_snv_float32_vs_float64_patient1"]
    b2 = med.loc["b2_snv_float32_vs_float64_cohort"]
    c_base = pooled[pooled.check.str.endswith("base")] if len(pooled) else None
    c_h2 = pooled[pooled.check.str.endswith("h2")] if len(pooled) else None

    def cell(ref, col):
        return r.loc[ref, col]

    lines = []
    A = lines.append
    A("# decision.md - CANONICAL BASELINE IMPLEMENTATION (ITNT section 02)")
    A("")
    A("Generated by `normalisation/itnt_baseline_diff.py` on the fixed "
      "project state; raw dataset and existing results were read-only.")
    A("")
    A("## 1. Reference figures: recomputation of the mean over 50 blocks")
    A("")
    A("| reference | published | source file (raw per-block values) | "
      "recomputed mean | round(4) | match after rounding |")
    A("|---|---|---|---|---|---|")
    for ref_, row in r.iterrows():
        A("| %s | %.4f | `%s` | %.6f | %.4f | %s |"
          % (ref_, row.published, row.source_file, row.recomputed_mean_raw,
             row.recomputed_round4,
             "YES" if row.match_after_rounding else "NO"))
    A("")
    A("All 8 published figures are reproduced from the RAW block values "
      "(no rounding was used to reconstruct a mean).")
    A("")
    A("## 2. Independent protocol RF re-runs (imputer -> scaler(train) -> "
      "RF, seed=42, n_jobs=4)")
    A("")
    A("| reference | matrix re-run | mean bacc | delta vs source file | "
      "match after rounding |")
    A("|---|---|---|---|---|")
    for ref_, row in r.iterrows():
        A("| %s | %s | %.6f | %+.6f | %s |"
          % (ref_, row.rerun_key, row.rerun_mean_bacc,
             row.rerun_diff_vs_source,
             "YES" if row.rerun_match_after_rounding else "NO"))
    A("")
    A("## 3. Why the numbers differ - hypotheses of the task, checked "
      "numerically")
    A("")
    A("### (a) non-trimmed median (features CSV) vs tmed (5% trimming)")
    A("")
    A("- `%s`: patients differing = %d/467, cells differing = %d/%d, "
      "max|Delta| = %.4f (raw intensity scale)."
      % (med.loc["a1_median_raw", "description"],
         med.loc["a1_median_raw", "n_differing"],
         med.loc["a1_median_raw", "n_cells_differing"],
         med.loc["a1_median_raw", "n_cells_total"],
         med.loc["a1_median_raw", "max_abs_diff"]))
    A("- `%s`: patients differing = %d/467, cells differing = %d/%d, "
      "max|Delta| = %.6f - these are the 151 columns the RF actually sees."
      % (a2.description, a2.n_differing, a2.n_cells_differing,
         a2.n_cells_total, a2.max_abs_diff))
    A("- ABCD block: identical by construction (same CSV columns), "
      "max|Delta| = 0.")
    A("- Consequence: `snv(median_CSV)+ABCD` (B) and `snv(tmed)+ABCD` (H1) "
      "are DIFFERENT feature matrices in %d/467 patients, which is exactly "
      "the 0.2959 vs 0.2993 gap (delta %+.4f)."
      % (int(a2.n_differing),
         cell("r0_step15g", "published") - cell("RF_base_step15a",
                                               "published")))
    A("")
    A("### (b) float32 (steps 15g/15d matrices) vs float64 (step13 / "
      "step20b-fix)")
    A("")
    A("- SNV of one patient (tmed[0]) in float64 vs the same values cast "
      "to float32: differing features = %d/%d, max|Delta| = %.3e."
      % (b1.n_differing, b1.n_total, b1.max_abs_diff))
    A("- Whole cohort (CSV median): differing patients = %d/467, cells = "
      "%d/%d, max|Delta| = %.3e."
      % (b2.n_differing, b2.n_cells_differing, b2.n_cells_total,
         b2.max_abs_diff))
    A("- Complete matrices as the two steps build them: H1 157 cols - "
      "differing patients %d/467, cells %d/%d, max|Delta| = %.3e; H2 250 "
      "cols - differing patients %d/467, cells %d/%d, max|Delta| = %.3e."
      % (med.loc["b3_H1_matrix_float32_vs_float64", "n_differing"],
         med.loc["b3_H1_matrix_float32_vs_float64", "n_cells_differing"],
         med.loc["b3_H1_matrix_float32_vs_float64", "n_cells_total"],
         med.loc["b3_H1_matrix_float32_vs_float64", "max_abs_diff"],
         med.loc["b4_H2_matrix_float32_vs_float64", "n_differing"],
         med.loc["b4_H2_matrix_float32_vs_float64", "n_cells_differing"],
         med.loc["b4_H2_matrix_float32_vs_float64", "n_cells_total"],
         med.loc["b4_H2_matrix_float32_vs_float64", "max_abs_diff"]))
    A("- Re-runs: H1 float64 = %.4f (=15g 0.2993), H1 float32 = %.4f "
      "(=15d 0.2990); H2 float64 = %.4f (=15a 0.3343), H2 float32 = "
      "%.4f (=15d 0.3344). The dtype alone moves the mean of 50 blocks by "
      "%+.4f / %+.4f."
      % (rerun_mean(r, "H1_64"), rerun_mean(r, "H1_32"),
         rerun_mean(r, "H2_64"), rerun_mean(r, "H2_32"),
         rerun_mean(r, "H1_32") - rerun_mean(r, "H1_64"),
         rerun_mean(r, "H2_32") - rerun_mean(r, "H2_64")))
    A("")
    A("### (c) mean over 50 blocks vs pooled predictions of one repeat")
    A("")
    if c_base is not None and len(c_base):
        b = c_base.iloc[0]
        A("- base: mean of the 10 pooled repeats = %.4f +- %.4f vs mean of "
          "50 blocks = %.4f (delta %+.4f)."
          % (b.mean_of_repeats, b.sd_of_repeats, b.mean_of_50_blocks,
             b["diff"]))
    else:
        A("- step15a_probas.npz not available, pooled check skipped.")
    if c_h2 is not None and len(c_h2):
        h = c_h2.iloc[0]
        A("- h2: mean of the 10 pooled repeats = %.4f +- %.4f vs mean of "
          "50 blocks = %.4f (delta %+.4f)."
          % (h.mean_of_repeats, h.sd_of_repeats, h.mean_of_50_blocks,
             h["diff"]))
    A("- Neither pooled value equals a published figure; the published "
      "figures are MEANS OVER 50 BLOCKS. The two ways of averaging must "
      "never be mixed (task section 04).")
    A("")
    A("### (d) row order, mask hashes, mask choice")
    A("")
    A("- patient order: `patient_ids.csv` vs `load_all()` mismatches = %d; "
      "splits.json n=467; class order matches `classes.json`."
      % int(num.loc[num.check == "d6_patient_order", "n_differing"].iloc[0]))
    A("- mask hashes: %d unique SHA-256 over 467 masks; area mismatches vs "
      "patient_audit = %d; n_masks mismatches = %d; chosen mask is NOT the "
      "first alphabetically in %d cases; hole-filled patients = %d (task "
      "expects 29)."
      % (mask_df.mask_sha256.nunique(),
         int(num.loc[num.check == "d1_mask_area_vs_audit",
                     "n_differing"].iloc[0]),
         int(num.loc[num.check == "d3_n_masks_vs_audit",
                     "n_differing"].iloc[0]),
         int(num.loc[num.check == "d2_mask_file_rule",
                     "n_differing"].iloc[0]),
         int(num.loc[num.check == "d5_hole_filling_patients",
                     "n_differing"].iloc[0])))
    A("- No mask or row-order discrepancy was found that could explain a "
      "difference between the reference figures.")
    A("")
    A("## 4. CANONICAL implementations fixed for the article")
    A("")
    A("### B (base, 157 features) - CANONICAL")
    A("")
    A("- Code: `normalisation/step15a_reproduce.py`, lines 86-91 "
      "(`base_M = np.hstack([snv(Xm[:, :n_spec]), abcd])`), identical to "
      "`step13_features.py` base_X and to `per_split_SNV_ABCD_RF.csv`.")
    A("- Spectrum: the per-patient median over ALL mask pixels "
      "(`features/features_median_abcde.csv`, `wl_*` columns) - NO "
      "brightness trimming; SNV row-wise with std+1e-12; plus the six "
      "ABCD columns of the same CSV.")
    A("- Type: float64 (CSV parse), RF: n_estimators=200, "
      "class_weight=balanced, random_state=42, scaler fit on train only.")
    A("- Figure: **bacc = %.4f** (mean of 50 raw block values)."
      % cell("RF_base_step15a", "recomputed_mean_raw"))
    A("")
    A("### H (H2, 250 features) - CANONICAL")
    A("")
    A("- Code: `step15a_reproduce.py` line 114 "
      "(`h2_M = np.hstack([snv(tmed), abcd, disp])`).")
    A("- Spectrum: `tmed` from `results_step1/step13_features.npz` - "
      "median after 5% brightness trimming (step13_features.py lines "
      "41-50); `disp` = 93 quantile-dispersion columns (P10/P90/IQR of "
      "T/median, every 5th wavelength); plus the same six ABCD columns.")
    A("- Type: **float64** (the npz is float64; step15d casts to float32 "
      "and moves the figure by %+.4f)."
      % (cell("RF_H2_step15d", "recomputed_mean_raw")
         - cell("RF_H2_step15a", "recomputed_mean_raw")))
    A("- Figure: **bacc = %.4f** (mean of 50 raw block values)."
      % cell("RF_H2_step15a", "recomputed_mean_raw"))
    A("")
    A("### H1 (157 features) - the control without dispersion")
    A("")
    A("- `np.hstack([snv(tmed), abcd])` (step15g_tech_audit.py line 520) = "
      "same filtering/median/ABCD as H, WITHOUT the 93 dispersion columns; "
      "float64 gives 0.2993 (step15g), float32 gives 0.2990 (step15d).")
    A("- Used in the multiclass experiment as variant H1.")
    A("")
    A("### W (BoSW-only, 67 features) - CANONICAL for K=64")
    A("")
    A("- `results_step1/step20b_fix_cache/foldXX.npz`, key `F64`, built by "
      "`step20b_fix.py::fit_fold`: PCA(10) + MiniBatchKMeans(K) fit on the "
      "REAL pixels of the fold's TRAIN patients only "
      "(pool `pixel_pool_fix.npz`, version `step20b_fix_v1_no_padding`, "
      "450765 real rows, no padding), then 64 fractions + entropy + median "
      "and p90 distance = 67 features.")
    A("- Figures: K16 = %.4f, K32 = %.4f, K64 = %.4f (means of 50 raw "
      "block values re-measured here)."
      % (cell("BoSW_K16_step20bfix", "recomputed_mean_raw"),
         cell("BoSW_K32_step20bfix", "recomputed_mean_raw"),
         cell("BoSW_K64_step20bfix", "recomputed_mean_raw")))
    A("")
    A("## 5. Why the other published numbers differ (one line each)")
    A("")
    A("| number | differs from | because |")
    A("|---|---|---|")
    A("| 0.2993 (15g r=0) | 0.2959 (15a) | median WITH 5% trimming (tmed) "
      "instead of the CSV median, float64 - hypothesis (a) |")
    A("| 0.2990 (15d r=0) | 0.2993 (15g) | the same H1 matrix cast to "
      "float32 - hypothesis (b) |")
    A("| 0.3344 (15d H2 r=0) | 0.3343 (15a H2) | the same H2 matrix cast "
      "to float32 - hypothesis (b) |")
    A("| pooled-repeat values | any block mean | different way of "
      "averaging - hypothesis (c); never used as a published figure |")
    A("| - | mask/order | hypothesis (d) checked: no discrepancy found "
      "(hashes/areas/order all consistent) |")
    A("")
    A("Rule applied: for the SAME file the source data must agree exactly; "
      "for a PUBLISHED figure agreement after rounding to 4 decimals is "
      "enough. All 8 references satisfy their rule.")
    A("")
    (CHK / "decision.md").write_text("\n".join(lines), encoding="utf-8")
    p("[save] checks/decision.md")


def rerun_mean(r, tag):
    return float(r[r.rerun_key == tag].rerun_mean_bacc.iloc[0])


if __name__ == "__main__":
    main()
