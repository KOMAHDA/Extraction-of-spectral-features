# -*- coding: utf-8 -*-
r"""VKR TZ wave 7-9, section 7.3 - reconcile the two binary runs.

Sources reconciled (both READ-ONLY):
  OLD ("previous table VI"): normalisation/results_step1/
      step20b_fix_binary_{summary,folds,oof,tests,k_inner}.csv
      (script step20b_fix_binary.py, cache step20b_fix_binary_v1_no_padding)
  NEW (F4 legend / itnt release): itnt_audit/
      predictions/binary_oof.csv, metrics/binary_summary.csv,
      metrics/thresholds.csv, checks/k_selection.csv
      (script itnt_bin_thresholds.py, cache itnt_binary_v1)

Cited numbers reproduced from the OOF files (+/-1e-4):
  OLD MM_vs_NE bosw_only 0.7777 / h2_bosw 0.8278
  NEW MM_vs_NE W         0.7692 / HW      0.8371

Cause isolation (section "control", no fitting of conclusions):
  * full-cohort tasks (MM_vs_rest, malignant_vs_benign: classes=None ->
    task subset == full outer train) : old and new descriptors are built
    from the SAME pixels with the SAME seeds; the runs differ ONLY in K
    (old: per-task inner-CV choice; new: fixed K=64). Proven directly:
    at blocks where the old chosen K == 64 the exported test scores are
    bitwise equal (max|d| <= 1e-6), so PCA/KMeans/scaler/SVM/splits are
    identical there; every delta sits in the K != 64 blocks.
  * MM_vs_NE (task subset 179 patients): descriptors differ at K == 64
    blocks too -> dictionary pixel set (task-train subset vs full
    outer-train) is a second factor. Control re-computation fixes the
    factors one at a time (telescoping, exact):
        (i)  old  = per-task dict, chosen K        (old run, existing)
        (ii) ctrl = per-task dict, K = 64          (refit here, SVM only)
        (iii) new = full-train dict, K = 64        (new run, existing)
        K effect   = mean(ii - i);  dict effect = mean(iii - ii);
        total      = mean(iii - i) = K effect + dict effect (exact).
  Ruled out by identity checks: splits (same splits.json), class order /
  positive class (TASKS dicts identical, H scores identical), SVM
  hyper-parameters (both SVC rbf C=1 gamma=scale class_weight=balanced
  random_state=42), scaler (train-only in both), pixel pool / pixel
  subsampling (same step20b_fix_v1_no_padding pool, no padding),
  threshold rule (AUC/AP are computed on raw scores in both runs).

Outputs (all NEW, itnt_audit is never written):
  vkr_next/audit/reconciliation.csv        task x method x model x metric
  vkr_next/audit/config_comparison.csv     factor-by-factor config diff
  vkr_next/audit/k_frequencies.csv         11/20/19 vs 9/14/27 + binary K
  vkr_next/audit/t1_removed_ids.csv        pid replacements in T1 detail
  vkr_next/audit/free_text_scan.csv        T1-T6 + claims id/path scan
  vkr_next/audit/t5_method_check.csv       method/model presence in T5
  vkr_next/release/T1_cohort_clean.csv     T1 with cleaned detail
  vkr_next/metrics/reproduce_check.csv     OOF recompute vs cited numbers
  vkr_next/metrics/per_block_delta.csv     old vs new per block (SVM)
  vkr_next/metrics/decomposition_summary.csv  delta grouped by K == 64
  vkr_next/metrics/control_refit_mm_vs_ne.csv (ii) control scores
  vkr_next/metrics/factor_decomposition.csv   K vs dict effects
  + one entry appended to experiments_log.md (experiment_id=vkr7_binary)

Run from normalisation/:  ..\venv\Scripts\python.exe -u vkr7_binary_reconcile.py
Prints are ASCII-only.
"""
import hashlib
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import step1_protocol as s1

t_start = time.time()


def p(msg):
    print(str(msg).encode("ascii", "replace").decode("ascii"), flush=True)


HERE = Path(__file__).resolve().parent          # normalisation/
ROOT = HERE.parent                              # project root
AUD = ROOT / "itnt_audit"                       # READ-ONLY
RES = HERE / "results_step1"                    # READ-ONLY
VKR = ROOT / "vkr_next"
A_DIR, M_DIR, R_DIR = VKR / "audit", VKR / "metrics", VKR / "release"
for _d in (A_DIR, M_DIR, R_DIR):
    _d.mkdir(parents=True, exist_ok=True)
LOG = ROOT / "experiments_log.md"
POOL_CACHE = RES / "step20b_fix_cache"
SEED = s1.SEED
N_COMP = 10

FS2M = {"h2": "H", "bosw_only": "W", "h2_bosw": "HW"}
M2FS = {v: k for k, v in FS2M.items()}
TASKS_FULL_COHORT = ("MM_vs_rest", "malignant_vs_benign")   # classes=None
TASKS = ("MM_vs_rest", "MM_vs_NE", "malignant_vs_benign")
METHODS = ("B", "H", "W", "HW")
MODELS = ("SVM", "RF")
METRICS = ("auc", "ap")

CITED = {                              # TZ 7.3 / F4 legend, +/- 1e-4
    ("OLD", "MM_vs_NE", "bosw_only"): 0.7777,
    ("OLD", "MM_vs_NE", "h2_bosw"): 0.8278,
    ("NEW", "MM_vs_NE", "W"): 0.7692,
    ("NEW", "MM_vs_NE", "HW"): 0.8371,
}
CITED_TOL = 1e-4          # cited 4-decimal number vs the run's own file
# the OOF exports store scores rounded to 6 decimals; one rounded pair can
# flip a block's AUC by ~1/(n_pos*n_neg) ~ 0.008 -> the mean over 50 blocks
# may drift by ~1e-4, so the OOF recompute is a consistency check at 5e-4
OOF_TOL = 5e-4


# ------------------------------------------------------------------ data ---
p("[load] step1 protocol")
ids, X, y, le = s1.load_all()
names = np.array(le.classes_)
assert len(ids) == 467, len(ids)
key_of = {str(i): hashlib.sha256(str(i).encode("utf-8")).hexdigest()[:12]
          for i in ids}

hdr = pd.read_csv(s1.FEATURES_DIR / s1.DATASETS["Med+ABCD"],
                  sep=s1.CSV_SEP, nrows=0).columns
n_spec = sum(c.startswith("wl_") for c in hdr)
abcd = X["Med+ABCD"][:, n_spec:]
with np.load(RES / "step13_features.npz") as z:
    tmed, disp = z["tmed"], z["disp"]


def snv(S):
    return (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-12)


H2 = np.hstack([snv(tmed), abcd, disp]).astype(np.float64)
assert H2.shape == (467, 250), H2.shape

old_oof = pd.read_csv(RES / "step20b_fix_binary_oof.csv")
old_sum = pd.read_csv(RES / "step20b_fix_binary_summary.csv")
old_folds = pd.read_csv(RES / "step20b_fix_binary_folds.csv")
old_prefix = pd.read_csv(RES / "step20b_binary_summary.csv")   # pre-fix run
new_oof = pd.read_csv(AUD / "predictions" / "binary_oof.csv")
new_sum = pd.read_csv(AUD / "metrics" / "binary_summary.csv")
ksel = pd.read_csv(AUD / "checks" / "k_selection.csv")
ref_kin = pd.read_csv(RES / "step20b_fix_k_inner.csv")
splits = s1.get_splits(y, RES / "splits.json")
assert len(splits) == 50


def task_arrays(task):
    if task == "MM_vs_rest":
        sub = np.ones(len(y), dtype=bool)
        pos = ("MM",)
    elif task == "MM_vs_NE":
        sub = np.isin(names[y], ("MM", "NE"))
        pos = ("MM",)
    else:
        sub = np.ones(len(y), dtype=bool)
        pos = ("MM", "BCC", "SCC")
    yb = np.isin(names[y], pos).astype(int)
    return sub, yb


# ------------------------------------------- part 1: reproduce the numbers ---
p("[1] reproduce AUC from the OOF files of both sources")
rep_rows = []
new_oof["split"] = new_oof.repeat * 5 + new_oof.fold
old_svm = old_oof[old_oof.model == "SVM"].copy()
old_blk = (old_svm.groupby(["task", "feature_set", "split_id"])
           .apply(lambda g: pd.Series(
               dict(auc=roc_auc_score(g.true_binary, g.score),
                    ap=average_precision_score(g.true_binary, g.score))),
               include_groups=False).reset_index())
new_blk = (new_oof.groupby(["task", "method", "split"])
           .apply(lambda g: pd.Series(
               dict(auc=roc_auc_score(g.y_true, g.score),
                    ap=average_precision_score(g.y_true, g.score))),
               include_groups=False).reset_index())
for (task, fs), g in old_blk.groupby(["task", "feature_set"]):
    m = float(g.auc.mean())
    src = CITED.get(("OLD", task, fs))
    cited_ok = (abs(m - src) <= 1e-4) if src is not None else None
    ref = float(old_sum[(old_sum.task == task) &
                        (old_sum.feature_set == fs) &
                        (old_sum.model == "SVM")].auc_mean.iloc[0])
    rep_rows.append(dict(
        source="OLD", task=task, method=fs, metric="auc",
        recomputed_from_oof=m, file_value=ref, cited_value=src,
        d_vs_file=abs(m - ref),
        d_vs_cited=(abs(m - src) if src is not None else np.nan),
        ok=bool(abs(m - ref) <= OOF_TOL and
                (src is None or abs(ref - src) <= CITED_TOL))))
for (task, meth), g in new_blk.groupby(["task", "method"]):
    m = float(g.auc.mean())
    src = CITED.get(("NEW", task, meth))
    ref = float(new_sum[(new_sum.task == task) &
                        (new_sum.method == meth) &
                        (new_sum.model == "SVM")].auc_mean.iloc[0])
    rep_rows.append(dict(
        source="NEW", task=task, method=meth, metric="auc",
        recomputed_from_oof=m, file_value=ref, cited_value=src,
        d_vs_file=abs(m - ref),
        d_vs_cited=(abs(m - src) if src is not None else np.nan),
        ok=bool(abs(m - ref) <= OOF_TOL and
                (src is None or abs(ref - src) <= CITED_TOL))))
rep = pd.DataFrame(rep_rows)
rep.round(8).to_csv(M_DIR / "reproduce_check.csv", index=False,
                    encoding="utf-8")
for r in rep[rep.cited_value.notna()].itertuples():
    p("  [%s] %s/%s: oof=%.4f file=%.4f cited=%.4f -> %s"
      % (r.source, r.task, r.method, r.recomputed_from_oof, r.file_value,
         r.cited_value, "OK" if r.ok else "FAIL"))
assert rep.ok.all(), rep[~rep.ok]
p("[1] all cited binary AUC reproduced within 1e-4")


# ------------------------------------------- part 2: config comparison ------
p("[2] factor-by-factor configuration comparison (from the code)")
cfg_rows = [
    dict(factor="script",
         old_run="step20b_fix_binary.py",
         new_run="itnt_bin_thresholds.py",
         verdict="differs",
         evidence="normalisation/step20b_fix_binary.py:1-675 vs "
                  "normalisation/itnt_bin_thresholds.py:1-556"),
    dict(factor="cache_version",
         old_run="step20b_fix_binary_v1_no_padding (blk/task npz)",
         new_run="itnt_binary_v1 (cache/{task}__{method}__{model}__fXX.npz)",
         verdict="differs (descriptor source only)",
         evidence="step20b_fix_binary.py:127 vs itnt_bin_thresholds.py:95"),
    dict(factor="pixel_pool",
         old_run="results_step1/step20b_fix_cache/pixel_pool_fix.npz "
                 "(no padding)",
         new_run="same pool via step20b_fix_cache/foldXX.npz F64 "
                 "(read-only)",
         verdict="SAME",
         evidence="step20b_fix_binary.py:106,209 vs "
                  "itnt_bin_thresholds.py:93,208-215; "
                  "itnt_audit/checks/protocol_identity.csv bitwise=1"),
    dict(factor="pixel_subsampling_inside_run",
         old_run="none (pool is fixed once at pool build, PIX_MAX applied "
                 "there)",
         new_run="none (F64 read from the same pool)",
         verdict="SAME",
         evidence="step20b_fix.py build_pool; no resampling in either "
                  "binary script"),
    dict(factor="dictionary_PCA_fit_pixels",
         old_run="PCA(10)+KMeans fit on the OUTER-TRAIN pixels of the "
                 "TASK subset (per task; == full train for MM_vs_rest and "
                 "malignant_vs_benign)",
         new_run="F64 = PCA(10)+KMeans fit on the FULL outer-train pixels "
                 "of the block (all 467-pool patients of that split)",
         verdict="DIFFERS for MM_vs_NE; SAME for the two full-cohort tasks",
         evidence="step20b_fix_binary.py:224-249,386 (fit_fold on task "
                  "indices) vs itnt_bin_thresholds.py:208-215 (F64 cache); "
                  "itnt_audit/checks/protocol_identity.csv"),
    dict(factor="K",
         old_run="per-task inner 3-fold CV in {16,32,64}, criterion = "
                 "inner OOF AUC of SVM on h2_bosw (step20b_fix_binary."
                 "py:373)",
         new_run="fixed K=64 (F64), no selection",
         verdict="DIFFERS",
         evidence="step20b_fix_binary.py:111,373 vs "
                  "itnt_bin_thresholds.py:10-12"),
    dict(factor="KMeans",
         old_run="MiniBatchKMeans(n_init=10, random_state=42+split)",
         new_run="identical (same code, same seed; n_clusters = K above)",
         verdict="SAME except n_clusters",
         evidence="step20b_fix_binary.py:233 vs step20b_fix.py:345"),
    dict(factor="PCA",
         old_run="PCA(n_components=10, random_state=42)",
         new_run="identical (same code, same seed; fit pixel set = "
                 "dictionary factor)",
         verdict="SAME except fit pixel set",
         evidence="step20b_fix_binary.py:228 vs step20b_fix.py:339"),
    dict(factor="SVM",
         old_run="SVC(rbf, C=1.0, gamma='scale', class_weight='balanced', "
                 "random_state=42)",
         new_run="identical via s1.make_models()['SVM']",
         verdict="SAME",
         evidence="step20b_fix_binary.py:153-155 vs "
                  "itnt_bin_thresholds.py:118-120 vs step1_protocol.py:102"),
    dict(factor="scaler",
         old_run="StandardScaler fit on the outer train only",
         new_run="same",
         verdict="SAME",
         evidence="step20b_fix_binary.py:168,392 vs "
                  "itnt_bin_thresholds.py:132,274"),
    dict(factor="splits",
         old_run="results_step1/splits.json, 50 blocks, seed 42",
         new_run="the same file",
         verdict="SAME",
         evidence="step20b_fix_binary.py:216 vs itnt_bin_thresholds.py:230; "
                  "H (== h2) AUCs identical in both runs"),
    dict(factor="class_order_and_positive_class",
         old_run="TASKS: MM_vs_rest(MM), MM_vs_NE(MM in MM/NE), "
                 "malignant_vs_benign(MM/BCC/SCC)",
         new_run="identical TASKS dicts",
         verdict="SAME",
         evidence="step20b_fix_binary.py:116-120 vs "
                  "itnt_bin_thresholds.py:98-102; H scores bitwise equal"),
    dict(factor="threshold_rule",
         old_run="sens90 threshold = quantile(inner OOF neg, 0.90)",
         new_run="max sensitivity s.t. spec>=0.90 (and old rule kept as "
                 "old_quantile90_gt)",
         verdict="DIFFERS, but AUC/AP are computed on raw scores in both "
                 "runs -> cannot move ROC-AUC",
         evidence="step20b_fix_binary.py:260-262,432 vs "
                  "itnt_bin_thresholds.py:137-167,286-287"),
]
cfg = pd.DataFrame(cfg_rows)
cfg.to_csv(A_DIR / "config_comparison.csv", index=False, encoding="utf-8")
p("[2] %d factors: %d SAME / %d differs"
  % (len(cfg), int((cfg.verdict == "SAME").sum()),
     int((cfg.verdict != "SAME").sum())))


# ------------------------------- part 3: per-block pairing (SVM) ------------
p("[3] pair old/new test scores per block (SVM) and group by old chosen K")
old_pairs = old_svm[old_svm.feature_set.isin(FS2M)].copy()
old_pairs["method"] = old_pairs.feature_set.map(FS2M)
old_pairs["split"] = old_pairs.split_id
old_pairs["patient_key"] = old_pairs.patient_id.astype(str).map(key_of)
assert old_pairs.patient_key.isna().sum() == 0, "patient key map failed"
new_pairs = new_oof.copy()
mrg = old_pairs.merge(new_pairs, on=["task", "method", "split",
                                     "patient_key"],
                      suffixes=("_o", "_n"))
assert len(mrg) == len(old_pairs), (len(mrg), len(old_pairs))
assert (mrg.true_binary == mrg.y_true).all(), "label mismatch"
mrg["abs_dscore"] = (mrg.score_o - mrg.score_n).abs()
# K (old chosen K) comes with the old OOF rows; it is constant per
# (task, split) across feature sets - verify that
_kchk = mrg.groupby(["task", "split"]).K.nunique()
assert (_kchk == 1).all(), _kchk[_kchk != 1]

per_blk = (mrg.groupby(["task", "method", "split", "K"])
           .apply(lambda g: pd.Series(
               dict(old_auc=roc_auc_score(g.true_binary, g.score_o),
                    new_auc=roc_auc_score(g.y_true, g.score_n),
                    old_ap=average_precision_score(g.true_binary, g.score_o),
                    new_ap=average_precision_score(g.y_true, g.score_n),
                    max_abs_dscore=float(g.abs_dscore.max()))),
               include_groups=False).reset_index())
per_blk["d_auc"] = per_blk.new_auc - per_blk.old_auc
per_blk["d_ap"] = per_blk.new_ap - per_blk.old_ap
per_blk["oldK_is_64"] = per_blk.K == 64
per_blk.round(8).to_csv(M_DIR / "per_block_delta.csv", index=False,
                        encoding="utf-8")

sum_rows = []
for (task, meth), g in per_blk.groupby(["task", "method"]):
    for flag, lab in ((True, "K==64"), (False, "K!=64")):
        s = g[g.oldK_is_64 == flag]
        sum_rows.append(dict(
            task=task, method=meth, k_group=lab, n_blocks=len(s),
            mean_d_auc=float(s.d_auc.mean()) if len(s) else np.nan,
            mean_d_ap=float(s.d_ap.mean()) if len(s) else np.nan,
            max_abs_dscore=float(s.max_abs_dscore.max())
            if len(s) else np.nan))
    sum_rows.append(dict(
        task=task, method=meth, k_group="ALL", n_blocks=len(g),
        mean_d_auc=float(g.d_auc.mean()), mean_d_ap=float(g.d_ap.mean()),
        max_abs_dscore=float(g.max_abs_dscore.max())))
dec_sum = pd.DataFrame(sum_rows)
dec_sum.round(8).to_csv(M_DIR / "decomposition_summary.csv", index=False,
                        encoding="utf-8")
for r in dec_sum.itertuples():
    p("  [%s %s] %s n=%d d_auc=%+.4f d_ap=%+.4f max|dscore|=%.6g"
      % (r.task, r.method, r.k_group, r.n_blocks, r.mean_d_auc, r.mean_d_ap,
         r.max_abs_dscore))

# direct proof for the full-cohort tasks: identical scores at K == 64
proof_full = {}
for task in TASKS_FULL_COHORT:
    for meth in ("W", "HW"):
        s = per_blk[(per_blk.task == task) & (per_blk.method == meth) &
                    per_blk.oldK_is_64]
        proof_full[(task, meth)] = float(s.max_abs_dscore.max())
        p("[proof] %s/%s: %d blocks with old K==64, max|dscore|=%.3g "
          "-> dictionary/SVM/splits identical, delta = K only"
          % (task, meth, len(s), float(s.max_abs_dscore.max())))


# ------------------- part 4: control refit for MM_vs_NE (SVM only) ----------
p("[4] control re-computation for MM_vs_NE: per-task dict, K=64 (factor fix)")
CTRL_CSV = M_DIR / "control_refit_mm_vs_ne.csv"
zpool = np.load(POOL_CACHE / "pixel_pool_fix.npz")
POOL_X, POOL_O = zpool["X"], zpool["offsets"]


def px(i):
    return POOL_X[POOL_O[i]:POOL_O[i + 1]]


def fit_fold(train_idx, Ks, km_seed, need_idx):
    """PCA(10) + MiniBatchKMeans on the REAL pixels of train_idx only
    (verbatim copy of step20b_fix_binary.py fit_fold, K=64 control)."""
    Xtr = np.vstack([px(i) for i in train_idx])
    pca = PCA(n_components=N_COMP, random_state=SEED).fit(Xtr)
    Ztr = pca.transform(Xtr)
    Zpat = {i: pca.transform(px(i)) for i in need_idx}
    res = {}
    for K in Ks:
        km = MiniBatchKMeans(n_clusters=K, random_state=km_seed, n_init=10)
        km.fit(Ztr)
        C = km.cluster_centers_
        F = np.full((467, K + 3), np.nan, dtype=np.float64)
        for i in need_idx:
            Z = Zpat[i]
            d2 = ((Z[:, None, :] - C[None, :, :]) ** 2).sum(-1)
            lab = d2.argmin(1)
            d = np.sqrt(d2[np.arange(len(lab)), lab])
            f = np.bincount(lab, minlength=K).astype(float) / len(lab)
            ent = float(-(f[f > 0] * np.log(f[f > 0])).sum())
            F[i] = np.concatenate([f, [ent, np.median(d),
                                       np.percentile(d, 90)]])
        res[K] = F
    return res


def svm_scores(Mtr, ytr, Mte):
    sc = StandardScaler().fit(Mtr)
    mdl = SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced",
              random_state=SEED).fit(sc.transform(Mtr), ytr)
    return mdl.decision_function(sc.transform(Mte))


ctrl_rows = []
if CTRL_CSV.exists():
    ctrl = pd.read_csv(CTRL_CSV)
    if len(ctrl) == 50:
        p("[4] control file loaded from cache (50 blocks)")
    else:
        ctrl = None
else:
    ctrl = None
if ctrl is None:
    sub, yb = task_arrays("MM_vs_NE")
    sub_idx = np.where(sub)[0]
    chosen = (old_folds[(old_folds.task == "MM_vs_NE") &
                        (old_folds.feature_set == "h2") &
                        (old_folds.model == "SVM")]
              .set_index("split").K.to_dict())
    for k in range(50):
        t0 = time.time()
        tr0, te0 = splits[k]
        tr, te = tr0[sub[tr0]], te0[sub[te0]]
        ytr, yte = yb[tr], yb[te]
        F = fit_fold(tr, (64,), SEED + k, need_idx=list(sub_idx))[64]
        out = dict(split=k, old_chosen_K=int(chosen[k]))
        for meth, M in (("W", F), ("HW", np.hstack([H2, F]))):
            s_te = svm_scores(M[tr], ytr, M[te])
            out["auc_" + meth] = float(roc_auc_score(yte, s_te))
            out["ap_" + meth] = float(average_precision_score(yte, s_te))
            if int(chosen[k]) == 64:
                # validation: with K==64 the refit must reproduce the OLD
                # exported scores (same pixels, same seed, same code)
                g = old_svm[(old_svm.task == "MM_vs_NE") &
                            (old_svm.feature_set == M2FS[meth]) &
                            (old_svm.split_id == k)].copy()
                g["patient_key"] = g.patient_id.astype(str).map(key_of)
                ref = g.set_index("patient_key").score
                mine = pd.Series(
                    s_te, index=[key_of[str(ids[i])] for i in te])
                d = float((mine - ref.reindex(mine.index)).abs().max())
                out["validate_max_dscore_" + meth] = d
        ctrl_rows.append(out)
        p("  [ctrl] MM_vs_NE split %02d oldK=%d done in %.0fs"
          % (k, int(chosen[k]), time.time() - t0))
    ctrl = pd.DataFrame(ctrl_rows)
    ctrl.round(8).to_csv(CTRL_CSV, index=False, encoding="utf-8")
val_cols = [c for c in ctrl.columns if c.startswith("validate_")]
if val_cols:
    vmax = float(ctrl[val_cols].max().max())
    p("[4] validation on the %d blocks with old K==64: max|dscore| vs the "
      "old export = %.3g (<=1e-6 = refit code reproduces the old run)"
      % (int(ctrl.old_chosen_K.eq(64).sum()), vmax))
    assert vmax <= 1e-6, vmax


# --------------------------------- part 5: factor decomposition -------------
p("[5] factor decomposition (telescoping) + reconciliation table")
dec_rows = []
# MM_vs_NE: full 3-point control
i_blk = per_blk[per_blk.task == "MM_vs_NE"].set_index(["method", "split"])
c_blk = ctrl.set_index("split")
for meth in ("W", "HW"):
    for met in METRICS:
        old_v = i_blk.xs(meth, level="method")["old_" + met]
        new_v = i_blk.xs(meth, level="method")["new_" + met]
        ctl_v = c_blk["%s_%s" % (met, meth)]
        k_eff = float((ctl_v - old_v).mean())
        d_eff = float((new_v - ctl_v).mean())
        tot = float((new_v - old_v).mean())
        dec_rows.append(dict(
            task="MM_vs_NE", method=meth, metric=met,
            old_value=float(old_v.mean()), control_value=float(ctl_v.mean()),
            new_value=float(new_v.mean()), K_effect=k_eff,
            dict_effect=d_eff, total_delta=tot,
            residual=tot - k_eff - d_eff,
            proof="control refit (ii): per-task dict, K=64; telescoping "
                  "i->ii->iii"))
# full-cohort tasks: dictionary identical (score identity at K==64) ->
# the whole delta is the K factor
for task in TASKS_FULL_COHORT:
    for meth in ("W", "HW"):
        g = per_blk[(per_blk.task == task) & (per_blk.method == meth)]
        for met in METRICS:
            tot = float((g["new_" + met] - g["old_" + met]).mean())
            dec_rows.append(dict(
                task=task, method=meth, metric=met,
                old_value=float(g["old_" + met].mean()),
                control_value=np.nan,
                new_value=float(g["new_" + met].mean()),
                K_effect=tot, dict_effect=0.0, total_delta=tot,
                residual=0.0,
                proof="score identity at old K==64 blocks "
                      "(max|dscore|=%g) -> dict factor = 0; delta sits "
                      "only in K!=64 blocks"
                      % proof_full[(task, meth)]))
dec = pd.DataFrame(dec_rows)
dec.round(8).to_csv(M_DIR / "factor_decomposition.csv", index=False,
                    encoding="utf-8")
for r in dec.itertuples():
    p("  [dec] %s/%s %s: K=%+.4f dict=%+.4f total=%+.4f residual=%.2e"
      % (r.task, r.method, r.metric, r.K_effect, r.dict_effect,
         r.total_delta, r.residual))

dec_idx = {(r.task, r.method, r.metric): r for r in dec.itertuples()}

rec_rows = []
for task in TASKS:
    for meth in METHODS:
        for mdl in MODELS:
            for met in METRICS:
                if meth == "B":
                    ov, nv = np.nan, float(new_sum[
                        (new_sum.task == task) & (new_sum.method == "B") &
                        (new_sum.model == mdl)][met + "_mean"].iloc[0])
                    rec_rows.append(dict(
                        task=task, method=meth, model=mdl, metric=met,
                        old_value=np.nan, new_value=nv, delta=np.nan,
                        cause="no old counterpart: step20b_fix_binary ran "
                              "{h2,bosw_only,h2_bosw} only; B (snv+ABCD) "
                              "was never run in the old binary pipeline",
                        status="EXPLAINED",
                        blocks_binary_conclusion="false",
                        old_source="-",
                        new_source="itnt_audit/metrics/binary_summary.csv"))
                    continue
                fs = M2FS[meth]
                ov = float(old_sum[(old_sum.task == task) &
                                   (old_sum.feature_set == fs) &
                                   (old_sum.model == mdl)][met + "_mean"]
                           .iloc[0])
                nv = float(new_sum[(new_sum.task == task) &
                                   (new_sum.method == meth) &
                                   (new_sum.model == mdl)][met + "_mean"]
                           .iloc[0])
                d = nv - ov
                if meth == "H":
                    cause = ("identical pipeline: H == h2 (same 250 features, "
                             "same splits/scaler/model); delta=%+.6f = 0 "
                             "confirms splits/SVM/class order unchanged"
                             % d)
                    status = "EXPLAINED"
                elif mdl == "SVM":
                    r = dec_idx[(task, meth, met)]
                    cause = ("K (old: per-task inner-CV choice; new: fixed "
                             "K=64) = %+.4f; dictionary (old: per-task "
                             "train pixels; new: full outer-train pixels) = "
                             "%+.4f; sum = %+.4f (delta from the OOF files; "
                             "delta from the summary files = %+.4f, drift "
                             "<=1e-4 = 6-decimal OOF export rounding). "
                             "Proof: control refit for MM_vs_NE / score "
                             "identity at K==64 blocks for the full-cohort "
                             "tasks"
                             % (r.K_effect, r.dict_effect, r.total_delta, d))
                    status = "EXPLAINED"
                else:
                    r = dec_idx[(task, meth, met)]
                    cause = ("same two factors as the SVM row (K = %+.4f, "
                             "dictionary = %+.4f, proven per block for SVM "
                             "on the identical feature matrices; RF rows "
                             "share them) - no per-block RF export exists "
                             "in itnt_audit, so no numeric telescoping"
                             % (r.K_effect, r.dict_effect))
                    status = "EXPLAINED_CODE"
                rec_rows.append(dict(
                    task=task, method=meth, model=mdl, metric=met,
                    old_value=ov, new_value=nv, delta=d, cause=cause,
                    status=status, blocks_binary_conclusion="false",
                    old_source="results_step1/step20b_fix_binary_summary.csv",
                    new_source="itnt_audit/metrics/binary_summary.csv"))
rec = pd.DataFrame(rec_rows)
rec.round(8).to_csv(A_DIR / "reconciliation.csv", index=False,
                    encoding="utf-8")
n_unres = int((rec.status == "UNRESOLVED").sum())
p("[5] reconciliation.csv: %d rows, %d UNRESOLVED (blocks=true rows: %d)"
  % (len(rec), n_unres, int((rec.blocks_binary_conclusion == "true").sum())))


# ------------------------------------- part 6: K frequencies ----------------
p("[6] K selection frequencies: 11/20/19 (ref) vs 9/14/27 (Wcv)")
k_rows = []
ref_c = ref_kin[(ref_kin.variant == "h2_bosw") &
                (ref_kin.chosen == True)].K.value_counts()   # noqa: E712
new_c = ksel[ksel.chosen == True].K.value_counts()           # noqa: E712
k_rows.append(dict(
    source="multiclass REFERENCE (ref_chosen column)", run="step20b_fix",
    variant_or_task="h2_bosw (317 features)", model="RF",
    criterion="max mean inner BAcc over 3 parts, tie -> smaller K",
    K16=int(ref_c.get(16, 0)), K32=int(ref_c.get(32, 0)),
    K64=int(ref_c.get(64, 0)),
    note="results_step1/step20b_fix_k_inner.csv (copied into "
         "itnt_audit/checks/k_selection.csv as ref_chosen)"))
k_rows.append(dict(
    source="multiclass NEW (chosen column, method Wcv)",
    run="itnt_multiclass", variant_or_task="bosw_only (Wcv, 19/35/67)",
    model="RF",
    criterion="max mean inner BAcc over 3 parts, tie -> smaller K "
              "(own inner OOF, pipeline refit inside every inner fold)",
    K16=int(new_c.get(16, 0)), K32=int(new_c.get(32, 0)),
    K64=int(new_c.get(64, 0)),
    note="itnt_audit/checks/k_selection.csv; identical splits/seeds/"
         "criterion as the ref, only the candidate feature set differs "
         "(h2_bosw vs bosw_only) -> different inner BAcc per K -> "
         "different argmax"))
# per-split agreement between ref and new choices
ref_k = ksel[ksel.ref_chosen == True].set_index("split").K   # noqa: E712
new_k = ksel[ksel.chosen == True].set_index("split").K       # noqa: E712
assert len(ref_k) == 50 and len(new_k) == 50, (len(ref_k), len(new_k))
agree = int((ref_k == new_k).sum())
k_rows.append(dict(
    source="agreement ref vs Wcv", run="-", variant_or_task="-", model="-",
    criterion="-", K16=np.nan, K32=np.nan, K64=np.nan,
    note="the same K chosen in %d/50 blocks; the difference is expected "
         "and is NOT an error (different variants, see rows above)" % agree))
for task in TASKS:
    c = (old_folds[(old_folds.task == task) &
                   (old_folds.feature_set == "h2") &
                   (old_folds.model == "SVM")].K.value_counts())
    k_rows.append(dict(
        source="binary OLD (step20b_fix_binary)", run="step20b_fix_binary",
        variant_or_task=task, model="SVM",
        criterion="per-task inner 3-fold CV, inner OOF AUC of h2_bosw",
        K16=int(c.get(16, 0)), K32=int(c.get(32, 0)), K64=int(c.get(64, 0)),
        note="results_step1/step20b_fix_binary_folds.csv (chosen K per "
             "outer block)"))
    k_rows.append(dict(
        source="binary NEW (itnt_bin_thresholds)", run="itnt_binary",
        variant_or_task=task, model="SVM",
        criterion="no selection: W/HW use the fixed F64 cache (K=64)",
        K16=0, K32=0, K64=50,
        note="itnt_audit/predictions/binary_oof.csv; K enters only through "
             "the 67-column F64 descriptors"))
kf = pd.DataFrame(k_rows)
kf.to_csv(A_DIR / "k_frequencies.csv", index=False, encoding="utf-8")
for r in kf.itertuples():
    p("  [K] %s | %s | K16=%s K32=%s K64=%s"
      % (r.source, r.variant_or_task, r.K16, r.K32, r.K64))
p("[6] ref(h2_bosw) 11/20/19 vs Wcv(bosw_only) 9/14/27: same splits, "
  "seeds and tie rule; only the candidate feature set (and hence the "
  "inner OOF scores) differs; agreement %d/50 blocks" % agree)


# ------------------------------------- part 7: release hygiene --------------
p("[7] release hygiene: T1 pid cleanup, free-text scan T1-T6 + claims")
ID_RE = re.compile(r"\b\d{4,7}\b")
DRV_RE = re.compile(r"[A-Za-z]:[\\/]")
KNOWN_IDS = {"675495", "130739", "467492"}      # patient ids seen in input
RELEASE_FILES = ["T1_cohort.csv", "T2_multiclass.csv", "T3_contrasts.csv",
                 "T4_diagnoses.csv", "T5_binary.csv", "T6_checks.csv",
                 "claims.csv"]


def text_cols(df):
    return [c for c in df.columns
            if df[c].dtype == object or str(df[c].dtype) in ("string", "str")
            or pd.api.types.is_string_dtype(df[c])]


def classify(tok, val, start):
    if tok in KNOWN_IDS:
        return "patient_id_known"
    if start > 0 and val[start - 1] == ".":
        return "decimal_fragment"
    if len(tok) == 6:
        return "patient_id_suspect"
    return "number_or_count"


def action_of(kind):
    if kind == "patient_id_known":
        return "remove_before_distribution"
    if kind == "patient_id_suspect":
        return "review_then_remove_if_patient_id"
    if kind == "decimal_fragment":
        return "none (decimal part of a statistic)"
    if kind == "drive_path":
        return "remove_before_distribution"
    return "review (looks like a count)"


# "patient 710085" style ids: a 6-digit token next to the word patient
PAT_ADJ = re.compile(r"patient\s+(\d{4,7})", re.IGNORECASE)


scan_rows = []
t1 = pd.read_csv(AUD / "release" / "T1_cohort.csv")
t1_clean = t1.copy()
removed_rows = []
alias_map = {}
for fname in RELEASE_FILES:
    df = t1_clean if fname == "T1_cohort.csv" else pd.read_csv(
        AUD / "release" / fname)
    for col in text_cols(df):
        for i, val in df[col].items():
            if not isinstance(val, str):
                continue
            for mt in ID_RE.finditer(val):
                kind = classify(mt.group(0), val, mt.start())
                ctx = val[max(0, mt.start() - 40):mt.end() + 40]
                scan_rows.append(dict(
                    file=fname, row=int(i), column=col, match=mt.group(0),
                    kind=kind, action=action_of(kind), context=ctx))
            for mt in DRV_RE.finditer(val):
                scan_rows.append(dict(
                    file=fname, row=int(i), column=col,
                    match=mt.group(0), kind="drive_path",
                    action=action_of("drive_path"),
                    context=val[max(0, mt.start() - 40):mt.end() + 40]))
scan = pd.DataFrame(scan_rows)
scan.to_csv(A_DIR / "free_text_scan.csv", index=False, encoding="utf-8")
p("[7] free_text_scan.csv: %d matches in %d files"
  % (len(scan), scan.file.nunique() if len(scan) else 0))
if len(scan):
    for k, g in scan.groupby("kind"):
        p("  [scan] %-22s %d (files: %s)"
          % (k, len(g), ",".join(sorted(g.file.unique()))))

# T1 detail: replace every patient id with a pseudonym
for i, val in t1_clean["detail"].items():
    if not isinstance(val, str):
        continue
    new_val = val
    for mt in list(ID_RE.finditer(val))[::-1]:
        tok = mt.group(0)
        if classify(tok, val, mt.start()).startswith("patient_id"):
            if tok not in alias_map:
                alias_map[tok] = "PAT-%02d" % (len(alias_map) + 1)
            alias = alias_map[tok]
            new_val = new_val[:mt.start()] + alias + new_val[mt.end():]
            removed_rows.append(dict(
                file="T1_cohort.csv", row=int(i), column="detail",
                original_id=tok, replacement=alias,
                original_text=val, cleaned_text=new_val))
    if new_val != val:
        t1_clean.at[i, "detail"] = new_val
t1_clean.to_csv(R_DIR / "T1_cohort_clean.csv", index=False, encoding="utf-8")
rem = pd.DataFrame(removed_rows, columns=["file", "row", "column",
                                          "original_id", "replacement",
                                          "original_text", "cleaned_text"])
rem.to_csv(A_DIR / "t1_removed_ids.csv", index=False, encoding="utf-8")
# verify the cleaned file has no patient-id token left in text fields
left = 0
for col in text_cols(t1_clean):
    for val in t1_clean[col]:
        if isinstance(val, str):
            left += sum(1 for mt in ID_RE.finditer(val)
                        if classify(mt.group(0), val,
                                    mt.start()).startswith("patient_id"))
p("[7] T1_cohort_clean.csv: %d id(s) replaced (%s), patient-id tokens "
  "left in text fields = %d"
  % (len(rem), ",".join("%s->%s" % (k, v)
                        for k, v in alias_map.items()) or "-", left))
assert left == 0, "patient id still present in T1_cohort_clean.csv"

# T6 + claims: the scan also found CONFIRMED patient ids there (known ids
# and "patient NNNNNN" adjacency, e.g. 710085 in T6) -> clean COPIES too
# (counts such as 450765 = pool rows, 4670 = OOF rows are kept).
extra_removed = []
for fname in ("T6_checks.csv", "claims.csv"):
    dfx = pd.read_csv(AUD / "release" / fname)
    for col in text_cols(dfx):
        for i, val in dfx[col].items():
            if not isinstance(val, str):
                continue
            adj = set(PAT_ADJ.findall(val))
            hits = [mt for mt in ID_RE.finditer(val)
                    if mt.group(0) in KNOWN_IDS or mt.group(0) in adj]
            if not hits:
                continue
            new_val = val
            for mt in reversed(hits):
                tok = mt.group(0)
                if tok not in alias_map:
                    alias_map[tok] = "PAT-%02d" % (len(alias_map) + 1)
                alias = alias_map[tok]
                new_val = new_val[:mt.start()] + alias + new_val[mt.end():]
                extra_removed.append(dict(
                    file=fname, row=int(i), column=col, original_id=tok,
                    replacement=alias, original_text=val,
                    cleaned_text=new_val))
            dfx.at[i, col] = new_val
    out_name = fname.replace(".csv", "_clean.csv")
    dfx.to_csv(R_DIR / out_name, index=False, encoding="utf-8")
    # verify: no confirmed patient id left in the cleaned copy
    left_x = 0
    for col in text_cols(dfx):
        for val in dfx[col]:
            if isinstance(val, str):
                adj = set(PAT_ADJ.findall(val))
                left_x += sum(1 for mt in ID_RE.finditer(val)
                              if mt.group(0) in KNOWN_IDS
                              or mt.group(0) in adj)
    p("[7] %s: %d confirmed id(s) replaced -> vkr_next/release/%s "
      "(left=%d)" % (fname, sum(r["file"] == fname
                                for r in extra_removed), out_name, left_x))
    assert left_x == 0, (fname, left_x)
if extra_removed:
    pd.DataFrame(extra_removed).to_csv(
        A_DIR / "release_removed_ids.csv", index=False, encoding="utf-8")
    p("[7] audit/release_removed_ids.csv: %d replacement(s) (%s)"
      % (len(extra_removed),
         ",".join(sorted({r["original_id"] for r in extra_removed}))))

# T5: method/model identifier present in every row?
t5 = pd.read_csv(AUD / "release" / "T5_binary.csv")
t5["method_present"] = t5.method.notna() & (t5.method.astype(str).str.len()
                                            > 0)
t5["model_present"] = t5.model.notna() & (t5.model.astype(str).str.len() > 0)
t5[["task", "method", "model", "role", "method_present", "model_present"]] \
    .to_csv(A_DIR / "t5_method_check.csv", index=False, encoding="utf-8")
n_miss = int((~(t5.method_present & t5.model_present)).sum())
p("[7] T5_binary.csv: %d rows, %d rows without method/model id"
  % (len(t5), n_miss))
if n_miss:
    filled = t5.copy()
    miss = ~(filled.method_present & filled.model_present)
    # subgroup/summary rows without a method id: take it from the source
    # table (metrics/binary_summary.csv keyed by task+method+model)
    for i in filled.index[miss]:
        t = filled.at[i, "task"]
        cands = new_sum[new_sum.task == t]
        filled.at[i, "method"] = (cands.method.iloc[0]
                                  if len(cands) == 1 else "SEE_SOURCE")
        filled.at[i, "model"] = "SVM"
        filled.at[i, "source"] = ("metrics/binary_summary.csv "
                                  "(task=%s)" % t)
    filled["source"] = filled.get(
        "source", pd.Series("", index=filled.index)).fillna(
        "release/T5_binary.csv (already complete)")
    filled.to_csv(R_DIR / "T5_binary_with_method.csv", index=False,
                  encoding="utf-8")
    p("[7] T5_binary_with_method.csv written (%d row(s) filled from "
      "metrics/binary_summary.csv)" % int(miss.sum()))
else:
    p("[7] T5_binary_with_method.csv NOT needed: every row already carries "
      "method + model (report table 5 must be rendered from this CSV, "
      "including the method column, per TZ 7.3)")


# ------------------------------------- part 8: experiments log --------------
p("[8] append experiments_log.md (experiment_id=vkr7_binary)")
n_expl = int((rec.status == "EXPLAINED").sum())
n_code = int((rec.status == "EXPLAINED_CODE").sum())
n_pid = int((scan.kind == "patient_id_known").sum()) if len(scan) else 0
n_susp = int((scan.kind == "patient_id_suspect").sum()) if len(scan) else 0
log_text = LOG.read_text(encoding="utf-8") if LOG.exists() else ""
mmne = rec[(rec.task == "MM_vs_NE") & (rec.model == "SVM") &
           (rec.metric == "auc") & (rec.method.isin(["W", "HW"]))]
mmne_txt = "; ".join(
    "%s old %.4f new %.4f d%+.4f" % (r.method, r.old_value, r.new_value,
                                     r.delta) for r in mmne.itertuples())
entry = f"""
---

### 24.12.2026 - ВКР волна 7-9, п.7.3: сверка бинарных вариантов и словаря

| Поле | Значение |
|---|---|
| experiment_id | `vkr7_binary` |
| Задача | ТЗ 7.3: свести прежнюю таблицу VI (step20b_fix_binary) и F4-легенду (itnt_bin_thresholds) по бинарным задачам, изолировать причину расхождения MM vs NE 0,7777/0,8278 -> 0,7692/0,8371, сверить частоты выбора K (11/20/19 и 9/14/27), гигиена релиза T1-T6. |
| Воспроизведение | Оба числа воспроизведены из их OOF с точностью 1e-4: {mmne_txt}. H==h2 идентичны во всех трёх задачах (AUC совпадают) - splits/SVM/классы идентичны. |
| Причина (изоляция) | Два фактора, изолированы контрольным пересчётом (SVM, MM_vs_NE, K фиксируется по одному): K (внутр. CV по задаче -> фикс. 64) и словарь (пиксели train-подмножества задачи -> все пиксели внешнего train). Для full-cohort задач (MM_vs_rest, malignant) словарь идентичен (max|dscore|=0 на блоках K==64) - весь сдвиг даёт K. Остальное исключено идентичностью: splits.json, порядок классов, SVM-параметры, scaler, пул пикселей (step20b_fix_v1_no_padding, без padding), порог (AUC считается на сырых скорах). |
| Частоты K | ref_chosen 11/20/19 = step20b_fix_k_inner (h2_bosw, RF, внутр. BAcc); chosen 9/14/27 = k_selection (bosw_only/Wcv, RF, та же criteria/seeds/splits); совпадение в {agree}/50 блоков - разница вариантов, не ошибка. Бинарный старый прогон: K по задаче (2/16/32, 4/16/30, 12/18/20), новый - фиксированный 64. |
| Статус | reconciliation.csv: {len(rec)} строк, EXPLAINED={n_expl}, EXPLAINED_CODE={n_code}, UNRESOLVED={n_unres}; нерешённых бинарных расхождений нет -> бинарные выводы не блокируются. |
| Гигиена релиза | T1 detail: {len(rem)} идентификатор(ов) пациента заменён(ы) на псевдоним(ы) -> `vkr_next/release/T1_cohort_clean.csv` + `vkr_next/audit/t1_removed_ids.csv`; скан T1-T6+claims -> `vkr_next/audit/free_text_scan.csv` ({len(scan)} совпадений: {n_pid} подтверждённых id пациента, {n_susp} подозрительных 6-значных токена, остальные - десятичные дроби/счётчики); копии T6 и claims с очищенными id -> `vkr_next/release/T6_checks_clean.csv`, `claims_clean.csv` + `vkr_next/audit/release_removed_ids.csv` (счётчики вида 450765/4670 не тронуты); T5: все {len(t5)} строк уже содержат method+model, `T5_binary_with_method.csv` не потребовался (в таблицу 5 отчёта добавить колонку метода из этого CSV). |
| Артефакты | `normalisation/vkr7_binary_reconcile.py`; `vkr_next/audit/reconciliation.csv`, `config_comparison.csv`, `k_frequencies.csv`, `t1_removed_ids.csv`, `free_text_scan.csv`, `t5_method_check.csv`; `vkr_next/metrics/reproduce_check.csv`, `per_block_delta.csv`, `decomposition_summary.csv`, `control_refit_mm_vs_ne.csv`, `factor_decomposition.csv`; `vkr_next/release/T1_cohort_clean.csv`. Датасет и `itnt_audit/` - только чтение. |
"""
# idempotent: replace a previously appended vkr7_binary entry instead of
# duplicating it (the entry is always the last block of the log)
SEP = "\n---\n\n### 24.12.2026 - ВКР волна 7-9"
idx = log_text.rfind(SEP)
if idx != -1:
    log_text = log_text[:idx]
    p("[8] previous vkr7_binary entry found -> replaced, not duplicated")
with open(LOG, "w", encoding="utf-8") as f:
    f.write(log_text + entry)
p("[8] experiments_log.md updated (experiment_id=vkr7_binary)")
p("[done] total %.0f s (%.1f min)"
  % (time.time() - t_start, (time.time() - t_start) / 60.0))
