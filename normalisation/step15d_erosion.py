r"""
Step 15d -- MASK EROSION CONTROL GRID (plan 15, section "5. Steps 15d
and 15g-fix", part "15d – control grid").

Hypothesis: dropping border spectra may reduce segmentation/registration
noise. Earlier +0.0249 was obtained on SNV-median+ABCD, NOT on H2.

Kernel / radius definition (restored verbatim from step15g_tech_audit.py
part d, `_pix_matrix` mode "ero{px}"):
  - mask PNG read-only, threshold >127 (NO hole filling here);
  - Euclidean distance transform `distance_transform_edt(mask)`;
  - a pixel (ys, xs) is KEPT iff dist[ys, xs] > r  (strictly greater);
    i.e. the structuring element is the Euclidean disk of radius r
    (round kernel, NOT a square (2r+1)x(2r+1));
  - 15g degenerate rule: if kept < 50 pixels -> keep all pixels.
  The plan rule fixed for this step: if kept < 200 REAL pixels ->
  return the original mask and count a fallback. Both rules are computed
  and logged (mask_qc carries a `rule` column).

Parts (--parts, default "abcdef"):
  a  reproduce 15g: SNV+ABCD base 0.2993 -> ero1 0.3071 -> ero3 0.3243
     (tolerance +/-0.005), same blocks, same RF pipeline; cross-check our
     rebuilt matrices against the cached step15g_partial pixmatrix_*.npy
  b  control grid: features {SNV+ABCD, H2} x erosion {0,1,3 px} x RF;
     SVM and XGB are descriptive only (resource). Family declared here =
     2 feature sets x 2 radii x 3 metrics = 12 paired tests (full 24 with
     BoSW rows only AFTER step20b-fix -- dependency of the plan).
  c  erosion QC: remaining pixels, area ratio, empty/small masks,
     fallback counters (rule <200). No patient is ever excluded by a
     metric. Also descriptive: no-fallback common cohort.
  d  protocol: diagnostic on blocks 0-14 (printed per variant), then all
     50 blocks; radius choice by inner CV (reported, the main table stays
     over ALL radii); pooled-OOF MM precision/recall, SCC/DF; effect vs
     NCC and mask size (patient_audit.csv read-only); H2 with 200 real
     pixels x 3 seeds (quantile-estimation control) -> folds/summary.
  e  outputs: step15d_mask_qc.csv, step15d_folds.csv, step15d_summary.csv,
     step15d_tests.csv (family of 12), step15d_oof.csv (OOF plan schema).

Rules: n_jobs=4, ASCII-only prints, read-only towards the raw dataset,
new files only with the step15d_ prefix, existing files are NOT modified,
every expensive block is cached (resumable).
Run from normalisation/:  ..\venv\Scripts\python.exe -u step15d_erosion.py
"""
import argparse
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
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

import step1_protocol as s1

warnings.filterwarnings("ignore")

OUT = s1.RESULTS_DIR
HERE = Path(__file__).resolve().parent
CACHE = OUT / "step15d_cache"
PIXELS = HERE / "pixels"
DATASET = Path(r"D:\Projects\Целый датасет (Разложенный)")
MASKS = DATASET / "FINAL_MASKS_ALL"
G15_PARTIAL = OUT / "step15g_partial"

METRICS = ("acc", "bacc", "f1")
N_SPEC = 151
ABCD_N = 6
H2_N = 250
ERO_PX = (1, 3)
RULE_MAIN = 200          # plan rule: kept < 200 real pixels -> fallback
RULE_15G = 50            # degenerate rule used inside step15g part d
SUBPIX = 200
SUBPIX_SEEDS = (0, 1, 2)
SCREEN = 15              # diagnostic blocks 0..14
N_BLOCKS = 50
FAMILY_SIZE = 12         # 2 feature sets x 2 radii x 3 metrics (no BoSW yet)
CHANCE = 0.125
REF_15G = {"base_full_median": 0.2993, "ero1px": 0.3071, "ero3px": 0.3243}
REF_H2 = 0.3343          # RF+H2 etalon on 467 / 50 blocks (step20b log)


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


def precisions(y_true, y_pred, n_classes=8):
    r = precision_score(y_true, y_pred, average=None,
                        labels=np.arange(n_classes), zero_division=0)
    return {f"precision_c{c}": float(r[c]) for c in range(n_classes)}


def rf_mk():
    return RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                  random_state=s1.SEED, n_jobs=4)


def svm_mk():
    return SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced",
               random_state=s1.SEED)


def xgb_mk():
    return XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=5,
                         subsample=0.8, colsample_bytree=0.8,
                         objective="multi:softprob", eval_metric="mlogloss",
                         random_state=s1.SEED, n_jobs=4, verbosity=0)


MODELS = {"RF": rf_mk, "SVM": svm_mk, "XGB": xgb_mk}
# formal family is RF only; SVM/XGB are descriptive (resource)
DESCRIPTIVE = ("SVM", "XGB")


def fit_predict(M, tr, te, y, model="RF"):
    """Imputer(median) -> StandardScaler (fit on train) -> model.
    Exactly the 15g pipeline for RF."""
    imp = SimpleImputer(strategy="median").fit(M[tr])
    sc = StandardScaler().fit(imp.transform(M[tr]))
    clf = MODELS[model]().fit(sc.transform(imp.transform(M[tr])), y[tr])
    return clf.predict(sc.transform(imp.transform(M[te])))


def pooled_stats(preds, y, mask_patients=None):
    """Pool OOF predictions of all blocks (each patient once per block).
    bacc over the FIXED 8 classes (mean recall over labels 0..7); if a
    class is absent from the pooled y_true its recall is 0 and is
    reported via n_classes_pooled."""
    ys, yh = [], []
    for k in range(preds.shape[0]):
        te = np.flatnonzero(preds[k] >= 0)
        if mask_patients is not None:
            te = te[mask_patients[te]]
        ys.append(y[te])
        yh.append(preds[k][te])
    if len(ys) == 0:
        return {}
    yt = np.concatenate(ys)
    yp = np.concatenate(yh)
    present = np.unique(yt)
    rec8 = recall_score(yt, yp, average=None, labels=np.arange(8),
                        zero_division=0)
    out = dict(
        pooled_acc=accuracy_score(yt, yp),
        # fixed 8 classes: absent class contributes 0 (flag via
        # n_classes_pooled); for the full cohort all 8 are present
        pooled_bacc_fixed8=float(np.mean(rec8)),
        pooled_bacc_present=float(np.mean(rec8[present])),
        pooled_f1=f1_score(yt, yp, average="macro", zero_division=0),
        n_classes_pooled=len(present),
        n_oof_rows=len(yt),
    )
    out.update({f"pooled_{k}": v for k, v in recalls(yt, yp).items()})
    out.update({f"pooled_{k}": v for k, v in precisions(yt, yp).items()})
    return out


# ==========================================================================
# Context
# ==========================================================================
def load_ctx():
    ctx = {}
    ids, X, y, le = s1.load_all()
    assert len(ids) == 467
    ctx.update(ids=ids, X=X, y=y, le=le)

    hdr = pd.read_csv(s1.FEATURES_DIR / s1.DATASETS["Med+ABCD"],
                      sep=s1.CSV_SEP, nrows=0).columns
    n_spec = sum(c.startswith("wl_") for c in hdr)
    abcd = X["Med+ABCD"][:, n_spec:]
    z = np.load(OUT / "step13_features.npz")
    tmed, disp = z["tmed"], z["disp"]
    H2 = np.hstack([snv(tmed), abcd, disp])
    assert H2.shape == (467, H2_N) and abcd.shape == (467, ABCD_N)
    ctx.update(abcd=abcd, tmed=tmed, disp=disp, H2=H2)

    audit = pd.read_csv(OUT / "patient_audit.csv", dtype={"patient_id": str})
    assert audit.patient_id.tolist() == ids, "patient_audit order mismatch"
    ctx["audit"] = audit

    splits = s1.get_splits(y, OUT / "splits.json")
    assert len(splits) == N_BLOCKS
    ctx["splits"] = splits
    ctx["n_train"] = float(np.mean([len(tr) for tr, _ in splits]))
    ctx["n_test"] = float(np.mean([len(te) for _, te in splits]))
    p(f"[ctx] n_train={ctx['n_train']:.1f} n_test={ctx['n_test']:.1f}")
    return ctx


# ==========================================================================
# Pixel matrices: erosion (two rules) + 200-px subsamples, one pass
# ==========================================================================
def build_pixel_matrices(ctx):
    """467 x 157 = SNV(median raw spectrum) + ABCD for every pixel variant.
    One pass over patients: mask EDT computed once, used for both radii
    and both fallback rules. Cached (resumable)."""
    cache_npz, cache_qc = CACHE / "pixmat.npz", CACHE / "maskqc_raw.csv"
    if cache_npz.exists() and cache_qc.exists():
        z = np.load(cache_npz)
        mats = {k: z[k] for k in z.files}
        qc = pd.read_csv(cache_qc, dtype={"patient_id": str})
        p(f"  cached pixmat: matrices={sorted(mats)} rows_qc={len(qc)}")
        return mats, qc

    ids, abcd = ctx["ids"], ctx["abcd"]
    modes = ([f"ero{r}_fixed200" for r in ERO_PX] +
             [f"ero{r}_rule15g" for r in ERO_PX] +
             [f"sub_{s}" for s in SUBPIX_SEEDS])
    mats = {m: np.zeros((len(ids), N_SPEC + ABCD_N), np.float32)
            for m in modes}
    rngs = {s: np.random.default_rng(s1.SEED + s) for s in SUBPIX_SEEDS}
    qc = []
    t0 = time.time()
    for i, pid in enumerate(ids):
        z = np.load(PIXELS / f"{pid}.npz")
        spec = z["spectra"].astype(float)
        coords = z["coords"]
        mfile = str(z["mask_file"])
        mask = np.asarray(Image.open(MASKS / mfile).convert("L")) > 127
        dist = distance_transform_edt(mask)
        ys, xs = coords[:, 0], coords[:, 1]
        inside = (ys < mask.shape[0]) & (xs < mask.shape[1])
        d = np.zeros(len(coords))
        d[inside] = dist[ys[inside], xs[inside]]
        n_total = len(spec)
        for r in ERO_PX:
            kept = np.flatnonzero(d > r)          # strict > (15g verbatim)
            n_kept = len(kept)
            for rule, thr in (("fixed200", RULE_MAIN), ("rule15g", RULE_15G)):
                fb = n_kept < thr
                use = np.arange(n_total) if fb else kept
                med = np.median(spec[use], axis=0)
                key = f"ero{r}_{rule}"
                mats[key][i, :N_SPEC] = snv(med[None, :])[0]
                mats[key][i, N_SPEC:] = abcd[i]
                qc.append(dict(
                    patient_id=pid, radius=r, rule=rule,
                    n_pixels_total=n_total, n_kept_after_erosion=n_kept,
                    area_ratio=n_kept / max(n_total, 1), n_used=len(use),
                    fallback=int(fb), fallback_thr=thr,
                    empty_mask=int(n_kept == 0), small_orig=int(n_total < 200),
                    mask_file=mfile))
        for s in SUBPIX_SEEDS:
            k = min(SUBPIX, n_total)
            sel = rngs[s].choice(n_total, size=k, replace=False)
            med = np.median(spec[sel], axis=0)
            mats[f"sub_{s}"][i, :N_SPEC] = snv(med[None, :])[0]
            mats[f"sub_{s}"][i, N_SPEC:] = abcd[i]
        if (i + 1) % 100 == 0:
            p(f"    pixel matrices {i + 1}/{len(ids)} ({time.time()-t0:.0f}s)")
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_npz, **mats)
    pd.DataFrame(qc).to_csv(cache_qc, index=False)
    p(f"  built {len(mats)} matrices in {time.time()-t0:.0f}s")
    return mats, pd.DataFrame(qc)


def crosscheck_15g(mats):
    """max|diff| against the cached matrices of step15g part d (read-only)."""
    pairs = {"ero1_rule15g": "pixmatrix_ero1.npy",
             "ero3_rule15g": "pixmatrix_ero3.npy",
             "sub_0": "pixmatrix_sub0.npy",
             "sub_1": "pixmatrix_sub1.npy",
             "sub_2": "pixmatrix_sub2.npy"}
    res = {}
    for key, fname in pairs.items():
        f = G15_PARTIAL / fname
        if f.exists() and key in mats:
            ref = np.load(f)
            res[key] = float(np.max(np.abs(ref - mats[key])))
            p(f"[crosscheck 15g] {key} vs {fname}: max|diff|={res[key]:.3e}")
        else:
            p(f"[crosscheck 15g] {key}: reference {fname} not found")
    return res


# ==========================================================================
# RF/SVM/XGB runner over blocks with per-variant OOF cache
# ==========================================================================
def run_variant(M, y, splits, variant, model="RF", smoke=0):
    n = len(y)
    nb = len(splits) if smoke == 0 else min(smoke, len(splits))
    cache = CACHE / f"preds__{model}__{variant}.npz"
    preds = None
    if cache.exists():
        z = np.load(cache)
        pr = z["preds"]
        if pr.shape == (len(splits), n):
            preds = pr
            p(f"  cached {cache.name}")
    if preds is None:
        preds = np.full((len(splits), n), -1, dtype=np.int16)
        t0 = time.time()
        for k in range(nb):
            tr, te = splits[k]
            preds[k, te] = fit_predict(M, tr, te, y, model=model)
            if (k + 1) % 10 == 0:
                p(f"    {model}/{variant} block {k+1}/{nb} "
                  f"({time.time()-t0:.0f}s)")
        if smoke == 0 and nb == len(splits):
            CACHE.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cache, preds=preds)
    rows = []
    for k in range(nb):
        te = np.flatnonzero(preds[k] >= 0)
        rows.append(dict(split=k, **metric_block(y[te], preds[k][te]),
                         **recalls(y[te], preds[k][te])))
    return preds, pd.DataFrame(rows)


# ==========================================================================
# Main
# ==========================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default="abcde")
    ap.add_argument("--smoke", type=int, default=0,
                    help="blocks limit for smoke tests (0 = full)")
    a = ap.parse_args()
    parts = set(a.parts.strip().lower())
    smoke = int(a.smoke)
    n_blocks_diag = SCREEN if smoke == 0 else smoke
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    ctx = load_ctx()
    ids, y, le = ctx["ids"], ctx["y"], ctx["le"]
    splits = ctx["splits"]
    n_train, n_test = ctx["n_train"], ctx["n_test"]
    abcd, disp = ctx["abcd"], ctx["disp"]

    # ---------------- matrices ----------------
    snvabcd0 = np.hstack([snv(ctx["tmed"]), abcd]).astype(np.float32)
    h20 = np.hstack([snv(ctx["tmed"]), abcd, disp]).astype(np.float32)
    assert snvabcd0.shape == (467, 157) and h20.shape == (467, H2_N)

    mats, qc = build_pixel_matrices(ctx)
    xcheck = crosscheck_15g(mats) if "a" in parts else {}

    def ero(key_rule, r):
        return mats[f"ero{r}_{key_rule}"]

    def h2_from(M157):
        return np.hstack([M157[:, :N_SPEC], abcd, disp]).astype(np.float32)

    # main grid matrices (plan rule <200)
    grid = {
        ("SNVABCD", 0): snvabcd0, ("SNVABCD", 1): ero("fixed200", 1),
        ("SNVABCD", 3): ero("fixed200", 3),
        ("H2", 0): h20, ("H2", 1): h2_from(ero("fixed200", 1)),
        ("H2", 3): h2_from(ero("fixed200", 3)),
    }
    # reproduction matrices (15g degenerate rule <50)
    repro = {"base_full_median": snvabcd0,
             "ero1px": ero("rule15g", 1), "ero3px": ero("rule15g", 3)}

    fold_rows, summ_rows, test_rows, oof_rows = [], [], [], []
    preds_store = {}

    def summarize(variant, model, M, preds, folds, section, note="",
                  ref=None):
        row = dict(section=section, variant=variant, model=model,
                   n_cols=M.shape[1], **{f"{m}_mean": folds[m].mean()
                                         for m in METRICS},
                   **{f"{m}_std": folds[m].std(ddof=1) for m in METRICS},
                   note=note)
        if model == "RF":
            row.update(pooled_stats(preds, y))
        if ref is not None:
            row["ref_15g_bacc"] = ref
            row["diff_vs_ref"] = row["bacc_mean"] - ref
        d15 = folds[folds.split < n_blocks_diag]
        row["diag15_bacc"] = d15.bacc.mean() if len(d15) else np.nan
        summ_rows.append(row)
        p(f"[{section}] {variant}/{model}: bacc={row['bacc_mean']:.4f}"
          f"+-{row['bacc_std']:.4f} diag15={row['diag15_bacc']:.4f}"
          + (f" ref={ref:.4f} diff={row['diff_vs_ref']:+.4f}"
             if ref is not None else "")
          + (f" ({note})" if note else ""))
        return row

    # ---------------- (a) reproduction of step15g ----------------
    if "a" in parts:
        p("=== (a) reproduce step15g: SNV+ABCD 0.2993 -> 0.3071 -> 0.3243 ===")
        for vname, M in repro.items():
            preds, folds = run_variant(M, y, splits, f"repro__{vname}",
                                       model="RF", smoke=smoke)
            if smoke == 0:
                preds_store[f"repro__{vname}"] = preds
                fold_rows.append(folds.assign(variant=f"repro__{vname}",
                                              model="RF", section="repro"))
            summarize(f"repro__{vname}", "RF", M, preds, folds, "repro",
                      note="15g kernel verbatim (EDT, keep dist>r, "
                           "fallback<50)",
                      ref=REF_15G[vname])

    # ---------------- (b) control grid ----------------
    if "b" in parts:
        p("=== (b) control grid: {SNV+ABCD,H2} x {0,1,3 px} x RF ===")
        for (fs, r), M in grid.items():
            vname = f"{fs}_r{r}"
            preds, folds = run_variant(M, y, splits, vname, model="RF",
                                       smoke=smoke)
            if smoke == 0:
                preds_store[vname] = preds
                fold_rows.append(folds.assign(variant=vname, model="RF",
                                              section="grid"))
            summarize(vname, "RF", M, preds, folds, "grid",
                      note=f"plan rule: fallback if kept<{RULE_MAIN}px",
                      ref=(REF_15G["base_full_median"] if (fs, r) ==
                           ("SNVABCD", 0) else
                           (REF_H2 if (fs, r) == ("H2", 0) else None)))
        # descriptive SVM / XGB (resource)
        for model in DESCRIPTIVE:
            for (fs, r), M in grid.items():
                vname = f"{fs}_r{r}"
                preds, folds = run_variant(M, y, splits, vname, model=model,
                                           smoke=smoke)
                if smoke == 0:
                    fold_rows.append(folds.assign(variant=vname, model=model,
                                                  section="grid_desc"))
                summarize(vname, model, M, preds, folds, "grid_desc",
                          note="descriptive only, not in the test family")

    # ---------------- (d) quantile control: H2 sub200 x 3 seeds --------
    if "d" in parts:
        p("=== (d) H2 with 200 real pixels x 3 seeds (quantile control) ===")
        for s in SUBPIX_SEEDS:
            M = h2_from(mats[f"sub_{s}"])
            vname = f"H2_sub200_seed{s}"
            preds, folds = run_variant(M, y, splits, vname, model="RF",
                                       smoke=smoke)
            if smoke == 0:
                preds_store[vname] = preds
                fold_rows.append(folds.assign(variant=vname, model="RF",
                                              section="quantile"))
            summarize(vname, "RF", M, preds, folds, "quantile",
                      note="200 real pixels subsample, quantile-estimation "
                           "control")

    # ---------------- (d) inner-CV radius selection -------------------
    if "d" in parts and smoke == 0:
        p("=== (d) inner-CV radius selection (descriptive, main table "
          "keeps all radii) ===")
        for fs in ("SNVABCD", "H2"):
            Ms = {r: grid[(fs, r)] for r in (0, 1, 3)}
            preds = np.full((len(splits), len(y)), -1, dtype=np.int16)
            chosen = []
            skf = StratifiedKFold(3, shuffle=True, random_state=s1.SEED)
            t0i = time.time()
            for k, (tr, te) in enumerate(splits):
                scores = {}
                for r, M in Ms.items():
                    bs = []
                    for itr, iva in skf.split(np.zeros(len(tr)), y[tr]):
                        pr = fit_predict(M, tr[itr], tr[iva], y, model="RF")
                        bs.append(balanced_accuracy_score(y[tr[iva]], pr))
                    scores[r] = float(np.mean(bs))
                best = min(scores, key=lambda r: (-scores[r], r))
                chosen.append(best)
                preds[k, te] = fit_predict(Ms[best], tr, te, y, model="RF")
            vname = f"{fs}_innerCV"
            preds_store[vname] = preds
            folds = []
            for k in range(len(splits)):
                te = np.flatnonzero(preds[k] >= 0)
                folds.append(dict(split=k, **metric_block(y[te], preds[k][te]),
                                  **recalls(y[te], preds[k][te])))
            folds = pd.DataFrame(folds)
            fold_rows.append(folds.assign(variant=vname, model="RF",
                                          section="inner_cv"))
            counts = {r: chosen.count(r) for r in (0, 1, 3)}
            summarize(vname, "RF", Ms[0], preds, folds, "inner_cv",
                      note=f"inner 3-fold bacc choice per outer block; "
                           f"chosen r counts={counts}")
            p(f"  {fs}: inner-CV radius counts {counts} "
              f"({time.time()-t0i:.0f}s)")

    # ---------------- (c) erosion QC ----------------
    if "c" in parts:
        p("=== (c) erosion QC ===")
        qc_main = qc[qc.rule == "fixed200"]
        qc_rows = []
        for r in ERO_PX:
            q = qc_main[qc_main.radius == r]
            n_fb = int(q.fallback.sum())
            n_empty = int(q.empty_mask.sum())
            n_small = int(q.small_orig.sum())
            p(f"[qc] r={r}px: fallback(<{RULE_MAIN})={n_fb} "
              f"empty={n_empty} small_orig(<200)={n_small} "
              f"median area_ratio={q.area_ratio.median():.4f} "
              f"min={q.area_ratio.min():.4f}")
            qc_rows.append(dict(section="mask_qc_counts",
                                variant=f"ero{r}px_fixed200", model="",
                                n_cols=np.nan,
                                **{f"{m}_std": np.nan for m in METRICS},
                                note=f"fallback={n_fb}; empty={n_empty}; "
                                     f"small_orig={n_small}; "
                                     f"median_area_ratio="
                                     f"{q.area_ratio.median():.4f}",
                                diag15_bacc=np.nan))
        summ_rows.extend(qc_rows)
        if smoke == 0:
            qc_out = qc.merge(ctx["audit"][["patient_id", "class",
                                            "mask_area", "ncc_aligned"]],
                              on="patient_id", how="left")
            qc_out.round(6).to_csv(OUT / "step15d_mask_qc.csv", index=False)
            p(f"  step15d_mask_qc.csv rows={len(qc_out)}")

        # descriptive subgroups from pooled OOF (no patient excluded)
        if smoke == 0 and "SNVABCD_r0" in preds_store:
            audit = ctx["audit"]
            med_area = float(audit.mask_area.median())
            fb3 = set(qc[(qc.radius == 3) & (qc.rule == "fixed200") &
                         (qc.fallback == 1)].patient_id)
            groups = {
                "ncc_ge_0.8": set(audit.loc[audit.ncc_aligned >= 0.8,
                                            "patient_id"]),
                "ncc_lt_0.8": set(audit.loc[audit.ncc_aligned < 0.8,
                                            "patient_id"]),
                "mask_area_lo": set(audit.loc[audit.mask_area <= med_area,
                                              "patient_id"]),
                "mask_area_hi": set(audit.loc[audit.mask_area > med_area,
                                              "patient_id"]),
                "no_fallback_r3": set(audit.patient_id) - fb3,
            }
            idx = {pid: i for i, pid in enumerate(ids)}
            for gname, gset in groups.items():
                mask = np.array([p in gset for p in ids])
                for vname in ("SNVABCD_r0", "SNVABCD_r3", "H2_r0", "H2_r3"):
                    st = pooled_stats(preds_store[vname], y,
                                      mask_patients=mask)
                    summ_rows.append(dict(
                        section="subgroup", variant=f"{vname}__{gname}",
                        model="RF", n_cols=np.nan,
                        **{f"{m}_mean": np.nan for m in METRICS},
                        **{f"{m}_std": np.nan for m in METRICS},
                        note="descriptive pooled-OOF subgroup; no formal "
                             "test; classes may be missing in subgroup",
                        diag15_bacc=np.nan, **st))
                p(f"  subgroup {gname}: n={int(mask.sum())} "
                  f"SNVABCD_r0 pooled_bacc="
                  f"{summ_rows[-4]['pooled_bacc_fixed8']:.4f} "
                  f"r3={summ_rows[-1]['pooled_bacc_fixed8']:.4f}")

    # ---------------- (e) outputs ----------------
    if "e" in parts and smoke == 0:
        folds = pd.concat(fold_rows, ignore_index=True)
        folds.round(6).to_csv(OUT / "step15d_folds.csv", index=False)
        summ = pd.DataFrame(summ_rows)
        summ.round(6).to_csv(OUT / "step15d_summary.csv", index=False)
        p(f"[out] step15d_folds.csv rows={len(folds)}; "
          f"step15d_summary.csv rows={len(summ)}")

        # ---- family of 12 paired corrected t-tests (RF only) ----
        def col(variant, metric):
            m = folds[(folds.variant == variant) & (folds.model == "RF")]
            return m.sort_values("split")[metric].to_numpy()

        for fs in ("SNVABCD", "H2"):
            for r in ERO_PX:
                for metric in METRICS:
                    d, t, pv = s1.corrected_ttest(
                        col(f"{fs}_r{r}", metric), col(f"{fs}_r0", metric),
                        n_train, n_test)
                    test_rows.append(dict(
                        family="15d_erosion_grid", family_size=FAMILY_SIZE,
                        feature_set=fs, radius=r, metric=metric,
                        model="RF", n_blocks=len(splits),
                        delta_mean=d, t_stat=t, p_value=pv,
                        note="vs radius 0 on the same blocks; BoSW rows "
                             "NOT included -- added after step20b-fix "
                             "(full family then 24)"))
        tests = pd.DataFrame(test_rows)
        # Holm inside the declared family of 12
        order = np.argsort(tests.p_value.to_numpy())
        m = len(tests)
        holm = np.empty(m)
        running = 0.0
        for rank, i in enumerate(order):
            running = max(running, (m - rank) * tests.p_value.iloc[i])
            holm[i] = min(running, 1.0)
        tests["p_holm"] = holm
        tests["significant_holm_05"] = tests.p_holm < 0.05
        tests.round(6).to_csv(OUT / "step15d_tests.csv", index=False)
        p(f"[out] step15d_tests.csv rows={len(tests)} "
          f"(family={FAMILY_SIZE}); significant Holm<0.05: "
          f"{int(tests.significant_holm_05.sum())}/{len(tests)}")
        for _, r in tests.iterrows():
            p(f"    {r.feature_set} r={r.radius} {r.metric}: "
              f"delta={r.delta_mean:+.4f} p={r.p_value:.4f} "
              f"holm={r.p_holm:.4f}")

        # ---- OOF (plan schema) ----
        cls = le.classes_
        rows = []
        for vname, preds in preds_store.items():
            for k in range(len(splits)):
                te = np.flatnonzero(preds[k] >= 0)
                for i in te:
                    rows.append(dict(
                        experiment_id="step15d", split=k,
                        patient_id=ids[i], true_class=cls[y[i]],
                        pred_class=cls[preds[k][i]], variant=vname,
                        model="RF", seed=s1.SEED))
        oof = pd.DataFrame(rows)
        oof.to_csv(OUT / "step15d_oof.csv", index=False)
        p(f"[out] step15d_oof.csv rows={len(oof)} "
          f"variants={sorted(preds_store)}")

        # ---- inner-selected vs etalon quick view ----
        p("[summary grid]")
        grid_rows = summ[summ.section.isin(["grid", "repro", "quantile",
                                            "inner_cv"])]
        p(grid_rows[["section", "variant", "bacc_mean", "bacc_std",
                     "diag15_bacc"]].round(4).to_string(index=False))

    p(f"[done] parts={sorted(parts)} smoke={smoke} "
      f"total {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
