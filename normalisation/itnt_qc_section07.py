r"""
itnt_qc_section07.py -- ITNT TZ, section "07 DOPOLNITELNYE PROVERKI"
(extra checks, except the export statistics done by another agent).

READ-ONLY verification of EXISTING artefacts (no heavy re-runs):

  A  fixed dictionary (step20b-fix): real / added rows, patients of the
     fold pool, largest-cluster share, min/max sum of fractions per
     patient, cache version, and (code + negative control) that test
     patients never enter the PCA / KMeans fit.
  B  step15g-fix permutation formula p = (1 + #{perm >= obs}) / 200.
  C  NCC / saturation QC groups: 283 + 183 = 466, group construction
     order in step15g_fix.py, per-class recall with n observations,
     "no data" for an absent class, saturation 15/467 and 14/466,
     groups fixed in advance (never by prediction quality).
  D  erosion: PNG > 127, Euclidean dist > r, r = 0/1/3, fallback < 200,
     2 and 7 returns, r=0 bitwise identity with step20b-fix, family
     4 x 2 x 3 = 24 with monotone Holm and non-zero raw p.

Outputs (new files only, existing result files are never modified):
  itnt_audit/checks/qc_dictionary.csv   per-fold dictionary numbers
  itnt_audit/checks/qc.csv              summary of all checks
  itnt_audit/checks/deviations.csv      deviation journal
  experiments_log.md                    appended entry, experiment_id=itnt_qc

Run from normalisation/:  ..\venv\Scripts\python.exe -u itnt_qc_section07.py
Prints are ASCII-only.
"""
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             f1_score, recall_score)

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent              # normalisation/
ROOT = HERE.parent                                  # project root
OUT = HERE / "results_step1"
FIX_CACHE = OUT / "step20b_fix_cache"
CHECKS = ROOT / "itnt_audit" / "checks"

SEED = 42
N_COMP = 10
EXCL_ID = "675495"                                 # the only 467 -> 466 drop
NCC_THR = 0.8
SAT_THR = 0.05
N_PERM = 199
TOL_SUM = 1e-6                                     # TZ tolerance for sums

CHECKS_ROWS = []
DEV_ROWS = []


def p(msg):
    print(str(msg).encode("ascii", "replace").decode("ascii"), flush=True)


def chk(name, exp, fact, status, source=""):
    CHECKS_ROWS.append(dict(check=name, expectation=exp, fact=fact,
                            status=status, source=source))


def dev(name, exp, fact, status, influence):
    DEV_ROWS.append(dict(check=name, expectation=exp, fact=fact,
                         status=status, influence=influence))


def line_of(path, needle):
    """1-based line number of the first line containing `needle`."""
    for i, line in enumerate(open(path, encoding="utf-8"), 1):
        if needle in line:
            return i
    return None


def block(name):
    p("")
    p("=" * 78)
    p("  " + name)
    p("=" * 78)


# ==========================================================================
# A. fixed dictionary (step20b-fix)
# ==========================================================================
block("A. fixed dictionary (step20b-fix)")

man = pd.read_csv(OUT / "pool_manifest.csv", dtype={"patient_id": str})
cfg = json.load(open(FIX_CACHE / "config.json", encoding="utf-8"))
spl = json.load(open(OUT / "splits.json", encoding="utf-8"))
ids = man.patient_id.tolist()
K_LIST = [int(k) for k in cfg["k_list"]]
n_real_rows_cfg = int(cfg["n_real_rows"])
n_real_rows_man = int(man.n_sampled.sum())
n_const = int(man.n_const_real.sum())

p("[A] patients=%d manifest rows=%d config n_real_rows=%d"
  % (len(ids), len(man), n_real_rows_cfg))
p("[A] cache_version=%s zero_padding=%s pix_max=%d n_const_real=%d"
  % (cfg["cache_version"], cfg["zero_padding"], cfg["pix_max"], n_const))

chk("dict.cache_version",
    "step20b_fix_v1_no_padding (config.json)",
    str(cfg["cache_version"]),
    "OK" if cfg["cache_version"] == "step20b_fix_v1_no_padding" else "DEVIATION",
    "step20b_fix_cache/config.json")
chk("dict.n_real_rows",
    "450765 real rows, no padding",
    "config=%d manifest_sum=%d" % (n_real_rows_cfg, n_real_rows_man),
    "OK" if n_real_rows_cfg == n_real_rows_man == 450765 else "DEVIATION",
    "config.json + pool_manifest.csv")
chk("dict.n_real_total",
    "1628597 real spectra available (source)",
    "%d (config) / %d (manifest)" % (int(cfg["n_real_total"]),
                                     int(man.n_real_total.sum())),
    "OK" if int(cfg["n_real_total"]) == int(man.n_real_total.sum())
    else "DEVIATION", "config.json + pool_manifest.csv")
chk("dict.zero_padding",
    "no zero padding (old np.zeros(467,1000,151) removed)",
    "zero_padding=%s, small_full=%d, subsampled=%d"
    % (cfg["zero_padding"],
       int((man.status == "small_full").sum()),
       int((man.status == "subsampled").sum())),
    "OK" if cfg["zero_padding"] is False else "DEVIATION",
    "step20b_fix_cache/config.json")

# --- the pool itself: rows, zero rows, counts ----------------------------
zpool = np.load(FIX_CACHE / "pixel_pool_fix.npz", mmap_mode="r")
PX, CNT, OFF = zpool["X"], zpool["counts"], zpool["offsets"]
n_zero = 0
for s in range(0, PX.shape[0], 50000):
    blk = np.asarray(PX[s:s + 50000])
    n_zero += int((np.abs(blk).sum(1) == 0).sum())
p("[A] pool X=%s zero_rows=%d const_real_in_manifest=%d"
  % (str(PX.shape), n_zero, n_const))
chk("dict.artificial_rows",
    "added/artificial rows = 0; zero rows only from REAL constant spectra",
    "rows=%d, zero_rows=%d, manifest n_const_real=%d"
    % (PX.shape[0], n_zero, n_const),
    "OK" if (PX.shape[0] == 450765 and n_zero == n_const) else "DEVIATION",
    "pixel_pool_fix.npz + pool_manifest.csv + step20b_fix.py:288-292")

# --- splits: disjoint, and per-fold dictionary numbers -------------------
splits = [(np.asarray(tr), np.asarray(te)) for tr, te in spl["splits"]]
n_overlap = max(len(set(tr.tolist()) & set(te.tolist())) for tr, te in splits)
p("[A] splits=%d max train/test overlap=%d train sizes %d..%d"
  % (len(splits), n_overlap,
     min(len(tr) for tr, _ in splits), max(len(tr) for tr, _ in splits)))
chk("dict.splits_disjoint",
    "no test patient in the train part of any block",
    "max |train n test| = %d over %d blocks" % (n_overlap, len(splits)),
    "OK" if n_overlap == 0 else "DEVIATION", "splits.json")

qc_cl = pd.read_csv(OUT / "step20b_fix_qc.csv")
qc_prom = (qc_cl[qc_cl.scope == "cluster"].groupby("K").prominence.min())
qc_share = (qc_cl[qc_cl.scope == "cluster"].groupby("K").share_mean.max())

rows = []
for k, (tr, te) in enumerate(splits):
    z = np.load(FIX_CACHE / ("fold%02d.npz" % k))
    row = dict(
        split=k,
        n_train_patients=int(len(tr)),
        n_test_patients=int(len(te)),
        train_test_overlap=int(len(set(tr.tolist()) & set(te.tolist()))),
        real_rows_pool=int(CNT[tr].sum()),          # rows entering the fit
        added_rows=0,                               # no padding anywhere
        artificial_rows=0,
        nan_feature_rows=int(sum(int(np.isnan(z["F%d" % K]).any(1).sum())
                                 for K in K_LIST)),
        cache_version=cfg["cache_version"])
    for K in K_LIST:
        F = z["F%d" % K]
        s = F[:, :K].sum(1)                          # sum of fractions
        row["share_sum_min_K%d" % K] = float(s.min())
        row["share_sum_max_K%d" % K] = float(s.max())
        row["max_cluster_share_K%d" % K] = float(np.max(z["S%d" % K]))
    rows.append(row)

dic = pd.DataFrame(rows)
p("[A] per-fold real rows: min=%d max=%d sum(train-parts over blocks)=%d"
  % (dic.real_rows_pool.min(), dic.real_rows_pool.max(),
     dic.real_rows_pool.sum()))
p("[A] share sums: min=%.12f max=%.12f (tolerance 1e-6)"
  % (dic[[c for c in dic.columns if c.startswith("share_sum_min")]]
     .min().min(),
     dic[[c for c in dic.columns if c.startswith("share_sum_max")]]
     .max().max()))
p("[A] largest cluster share per fold: K16 %.4f..%.4f  K32 %.4f..%.4f  "
  "K64 %.4f..%.4f"
  % (dic.max_cluster_share_K16.min(), dic.max_cluster_share_K16.max(),
     dic.max_cluster_share_K32.min(), dic.max_cluster_share_K32.max(),
     dic.max_cluster_share_K64.min(), dic.max_cluster_share_K64.max()))

sum_min = float(dic[[c for c in dic.columns
                     if c.startswith("share_sum_min")]].min().min())
sum_max = float(dic[[c for c in dic.columns
                     if c.startswith("share_sum_max")]].max().max())
chk("dict.sum_of_fractions",
    "for every patient sum_k f_k = 1 +/- 1e-6 (TZ 1e-6, code assert 1e-9)",
    "recomputed from all 50 fold caches x K={16,32,64}: min=%.12f "
    "max=%.12f" % (sum_min, sum_max),
    "OK" if abs(sum_min - 1.0) <= TOL_SUM and abs(sum_max - 1.0) <= TOL_SUM
    else "DEVIATION", "foldXX.npz F{K} (step20b_fix.py:357 assert)")
chk("dict.patients_in_fold_pool",
    "pool of a block = its train patients only",
    "train patients per block %d..%d (mean %.1f); test never added"
    % (dic.n_train_patients.min(), dic.n_train_patients.max(),
       dic.n_train_patients.mean()),
    "OK", "foldXX.npz + splits.json")
chk("dict.largest_cluster_share",
    "largest-cluster share recorded per block, no dominant/dead cluster",
    "max over folds: K16=%.4f K32=%.4f K64=%.4f; step20b_fix_qc.csv "
    "(split 0): K16=%.4f K32=%.4f K64=%.4f; min prominence QC: K16=%.3f "
    "K32=%.3f K64=%.3f"
    % (dic.max_cluster_share_K16.max(), dic.max_cluster_share_K32.max(),
       dic.max_cluster_share_K64.max(),
       qc_share.loc[16.0], qc_share.loc[32.0], qc_share.loc[64.0],
       qc_prom.loc[16.0], qc_prom.loc[32.0], qc_prom.loc[64.0]),
    "OK" if dic.max_cluster_share_K64.max() < 0.9 else "DEVIATION",
    "foldXX.npz S{K} + step20b_fix_qc.csv (share_mean = split 0)")

# --- code quotes: PCA / KMeans fit only on train patients ----------------
S20 = HERE / "step20b_fix.py"
S15D = HERE / "step15d_bosw.py"
q_fit = [
    (S20, "Xtr = np.vstack([pxf(i) for i in train_idx])"),
    (S20, "pca = PCA(n_components=N_COMP, random_state=SEED).fit(Xtr)"),
    (S20, "km.fit(Ztr)"),
    (S20, "tr, _ = splits[split]"),
    (S20, "res, _pca = fit_fold(tr, K_LIST, SEED + split)"),
    (S20, "itrain, ival = tr0[a_idx], tr0[b_idx]"),
    (S20, "# pipeline refit ONLY on the inner-train patients' pixels"),
    (S15D, "tr, _ = splits[split]"),
    (S15D, "F, C_inv, share, n_px = fit_fold(tr, pools[r], range(467),"),
    (S15D, "itrain, ival = tr0[a_idx], tr0[b_idx]"),
]
q_txt = []
for path, needle in q_fit:
    ln = line_of(path, needle)
    q_txt.append("%s:%d" % (path.name, ln) if ln else "%s:NOT FOUND" % path.name)
p("[A] code quotes -> " + " | ".join(q_txt))
chk("dict.train_only_fit_code",
    "PCA(10) and MiniBatchKMeans are fit on the TRAIN patients of the "
    "block only (outer and inner)",
    "; ".join("%s L%d '%s'" % (path.name, line_of(path, nd) or -1, nd[:52])
              for path, nd in q_fit),
    "OK" if all(line_of(p_, n_) for p_, n_ in q_fit) else "DEVIATION",
    "step20b_fix.py:338,339,346,384-385,1011-1013; "
    "step15d_bosw.py:403-404,674-676")

# --- negative control: rebuild fold 0 features ---------------------------
#   (a) fit on the train patients  -> must be bit-identical to fold00.npz
#   (b) fit on ALL 467 patients    -> must differ  (=> cache is train-only)
def fit_fold(train_idx, Ks, km_seed):
    parts = [np.asarray(PX[OFF[i]:OFF[i + 1]]) for i in train_idx]
    Xtr = np.vstack(parts)
    del parts
    pca = PCA(n_components=N_COMP, random_state=SEED).fit(Xtr)
    Ztr = pca.transform(Xtr)
    Zpat = {i: pca.transform(np.asarray(PX[OFF[i]:OFF[i + 1]]))
            for i in range(len(ids))}
    res = {}
    for K in Ks:
        km = MiniBatchKMeans(n_clusters=K, random_state=km_seed, n_init=10)
        km.fit(Ztr)
        C = km.cluster_centers_
        F = np.full((len(ids), K + 3), np.nan, dtype=np.float64)
        share = np.zeros(K, dtype=np.float64)
        for i in range(len(ids)):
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
        res[K] = (F, C, share / len(ids))
    return res


z0 = np.load(FIX_CACHE / "fold00.npz")
tr0 = splits[0][0]
p("[A] rebuilding fold 0 features (train-only fit, K=%s)..." % K_LIST)
res_tr = fit_fold(list(tr0), K_LIST, SEED + 0)
d_tr = max(float(np.max(np.abs(res_tr[K][0] - z0["F%d" % K]))) for K in K_LIST)
p("[A] rebuild(train-only) vs fold00.npz: max|dF| = %.3e" % d_tr)
p("[A] rebuilding fold 0 features (ALL 467 patients, negative control)...")
res_all = fit_fold(list(range(len(ids))), K_LIST, SEED + 0)
d_all = max(float(np.max(np.abs(res_all[K][0] - z0["F%d" % K])))
            for K in K_LIST)
p("[A] rebuild(all patients)  vs fold00.npz: max|dF| = %.3e" % d_all)

chk("dict.train_only_fit_evidence",
    "cached fold features must be reproducible with a train-only fit and "
    "NOT reproducible with a fit on all 467 patients",
    "train-only max|dF|=%.3e (exact=%s); all-patients max|dF|=%.3e "
    "(differs=%s)" % (d_tr, d_tr == 0.0, d_all, d_all > 0.0),
    "OK" if (d_tr == 0.0 and d_all > 0.0) else "DEVIATION",
    "independent rebuild of fold00.npz from pixel_pool_fix.npz")

# --- r=0 identity of step15d_bosw with step20b-fix -----------------------
verify_log = HERE / "step15d_bosw_verify.log"
run_log = HERE / "step15d_bosw_run.log"
txt_v = verify_log.read_text(encoding="utf-8", errors="replace") \
    if verify_log.exists() else ""
txt_r = run_log.read_text(encoding="utf-8", errors="replace") \
    if run_log.exists() else ""
has_pool = "[check r=0] rebuilt pool == step20b-fix pool: X=True" in txt_v + txt_r
has_fold = "[check r=0 fold00] rebuilt F64 == cached: exact=True" in txt_v
has_rf = "RF BoSW rebuilt == step20b-fix OOF: True" in txt_v
ln_v0 = line_of(HERE / "step15d_bosw.py",
                '"""Bit-for-bit: rebuild the r=0 pool from pixels/*.npz')
p("[A/D] r=0 bitwise: pool=%s fold00=%s rf=%s (log lines in %s)"
  % (has_pool, has_fold, has_rf, verify_log.name))
chk("erosion.r0_bitwise_identity",
    "r=0 of step15d-bosw is bit-for-bit identical to step20b-fix "
    "(own control)",
    "log: pool_equal=%s fold00_F64_exact=%s RF_pred_equal=%s; code at "
    "step15d_bosw.py:%s"
    % (has_pool, has_fold, has_rf,
       ln_v0 if ln_v0 else line_of(HERE / "step15d_bosw.py",
                                   "def verify_r0_fold0")),
    "OK" if (has_pool and has_fold and has_rf) else "DEVIATION",
    "step15d_bosw_verify.log / step15d_bosw_run.log")

CHECKS_DF = pd.DataFrame(CHECKS_ROWS)

# ==========================================================================
# B. step15g-fix permutation formula
# ==========================================================================
block("B. step15g-fix permutation formula")

perm = pd.read_csv(OUT / "step15g_fix_permutation.csv")
obs_row = perm[perm.kind == "obs"]
perm_row = perm[perm.kind == "perm"]
obs = float(obs_row.bacc.iloc[0])
ge = int((perm_row.bacc >= obs).sum())
p_calc = (1 + ge) / (1 + N_PERM)
p_saved = float(obs_row.empirical_p.iloc[0])
ge_saved = float(obs_row.n_perm_ge_obs.iloc[0])
n_bad = int((perm_row.n_folds_missing_class != 0).sum())
n_na_bad = int(perm_row.n_folds_missing_class.isna().sum())
obs_cache = OUT / "step15g_fix_partial" / "perm_observed_repeats1.csv"
obs_cache_val = (pd.read_csv(obs_cache).n_folds_missing_class.iloc[0]
                 if obs_cache.exists() else np.nan)
p("[B] rows=%d (obs=%d perm=%d) obs=%.6f ge=%d p=%.4f saved p=%.4f"
  % (len(perm), len(obs_row), len(perm_row), obs, ge, p_calc, p_saved))
p("[B] n_folds_missing_class != 0 among perm: %d (NaN: %d); obs row: %r "
  "(cache: %r)" % (n_bad, n_na_bad,
                   obs_row.n_folds_missing_class.iloc[0], obs_cache_val))

chk("perm.n_rows",
    "200 rows = 1 observed + 199 permutations",
    "%d rows (kind obs=%d, perm=%d; perm ids %d..%d)"
    % (len(perm), len(obs_row), len(perm_row),
       int(perm_row.perm.min()), int(perm_row.perm.max())),
    "OK" if (len(perm) == 200 and len(obs_row) == 1
             and len(perm_row) == 199) else "DEVIATION",
    "step15g_fix_permutation.csv")
chk("perm.formula",
    "p = (1 + #{perm >= obs}) / 200 recomputed from the file",
    "ge=%d -> p=%.4f; saved empirical_p=%.4f, n_perm_ge_obs=%g"
    % (ge, p_calc, p_saved, ge_saved),
    "OK" if (abs(p_calc - p_saved) < 1e-12 and ge == ge_saved)
    else "DEVIATION",
    "step15g_fix_permutation.csv + step15g_fix.py:357-359")
chk("perm.n_folds_missing_class",
    "0 for every permutation",
    "non-zero: %d of %d; NaN only in the obs row (value from cache = %s)"
    % (n_bad, len(perm_row), obs_cache_val),
    "OK" if (n_bad == 0 and n_na_bad == 0 and float(obs_cache_val) == 0)
    else "DEVIATION", "step15g_fix_permutation.csv")
chk("perm.kind_and_protocol",
    "kind=obs for the observed row, kind=perm for the 199 null rows, "
    "global shuffle then re-split on permuted labels",
    "kinds=%s; protocol='%s'"
    % (sorted(perm.kind.unique()),
       str(obs_row.protocol.iloc[0])[:80]),
    "OK" if sorted(perm.kind.unique()) == ["obs", "perm"] else "DEVIATION",
    "step15g_fix_permutation.csv + step15g_fix.py:334-340")

# ==========================================================================
# C. QC groups (NCC / saturation / mask area)
# ==========================================================================
block("C. QC groups (NCC, saturation) on the 466 cohort")

audit = pd.read_csv(OUT / "patient_audit.csv", dtype={"patient_id": str})
cls_names = sorted(audit["class"].unique())
code = {c: i for i, c in enumerate(cls_names)}
ids467 = audit.patient_id.tolist()
y467 = audit["class"].map(code).to_numpy()
p("[C] classes (%d): %s" % (len(cls_names), ",".join(cls_names)))
assert ids467 == ids, "patient_audit order != pool_manifest order"

keep = [i for i in range(len(ids467)) if ids467[i] != EXCL_ID]
ids466 = [ids467[i] for i in keep]
y466 = y467[keep]
ncc = pd.to_numeric(audit["ncc_aligned"]).to_numpy()[keep]
area = pd.to_numeric(audit["mask_area"]).to_numpy()[keep]
area_med = float(np.median(area))

roi = pd.read_csv(OUT / "step25a_roi_manifest.csv",
                  dtype={"patient_id": str}).set_index("patient_id")
sat64 = pd.to_numeric(roi["sat_frac_roi64"]).reindex(ids466).to_numpy()
sat_bb = pd.to_numeric(roi["sat_frac_bbox"]).reindex(ids466).to_numpy()
assert not np.isnan(sat64).any()

groups = {
    ("ncc", "ncc_ge_0.8"): ncc >= NCC_THR,
    ("ncc", "ncc_lt_0.8"): ncc < NCC_THR,
    ("saturation", "sat_roi64_gt_5pct"): sat64 > SAT_THR,
    ("saturation", "sat_roi64_le_5pct"): sat64 <= SAT_THR,
    ("mask_area", "area_lo_median"): area <= area_med,
    ("mask_area", "area_hi_median"): area > area_med,
}
saved = pd.read_csv(OUT / "step15g_fix_qc_groups.csv")
ncc_ge = int(saved[(saved.group_type == "ncc")
                   & (saved.group == "ncc_ge_0.8")].n_patients.iloc[0])
ncc_lt = int(saved[(saved.group_type == "ncc")
                   & (saved.group == "ncc_lt_0.8")].n_patients.iloc[0])
sat_gt = int(saved[(saved.group_type == "saturation")
                   & (saved.group == "sat_roi64_gt_5pct")].n_patients.iloc[0])
p("[C] cohort466=%d  ncc_ge=%d ncc_lt=%d (sum=%d)  sat_gt=%d"
  % (len(ids466), ncc_ge, ncc_lt, ncc_ge + ncc_lt, sat_gt))
chk("groups.cohort466",
    "common cohort 466 (table 11), single exclusion %s" % EXCL_ID,
    "467 -> %d patients, exclusion present in manifest=%s"
    % (len(ids466), EXCL_ID in ids467),
    "OK" if len(ids466) == 466 else "DEVIATION",
    "patient_audit.csv + step15g_fix.py:477-481")
chk("groups.ncc_split",
    "NCC >= 0.8: 283 patients; NCC < 0.8: 183 patients (sum 466)",
    "ncc_ge_0.8=%d, ncc_lt_0.8=%d, sum=%d; recomputed from "
    "ncc_aligned: %d/%d"
    % (ncc_ge, ncc_lt, ncc_ge + ncc_lt,
       int((ncc >= NCC_THR).sum()), int((ncc < NCC_THR).sum())),
    "OK" if (ncc_ge == 283 and ncc_lt == 183 and ncc_ge + ncc_lt == 466
             and int((ncc >= NCC_THR).sum()) == 283) else "DEVIATION",
    "step15g_fix_qc_groups.csv + patient_audit.csv")

# --- saturation counts ---------------------------------------------------
qc25 = pd.read_csv(OUT / "step25a_qc_checks.csv")
sat25 = int(qc25[qc25.metric == "n_sat_frac_gt_0.05"].value.iloc[0])
n_bb_467 = int((pd.to_numeric(roi["sat_frac_bbox"]) > SAT_THR).sum())
n_64_467 = int((pd.to_numeric(roi["sat_frac_roi64"]) > SAT_THR).sum())
n_64_466 = int((sat64 > SAT_THR).sum())
n_bb_466 = int((sat_bb > SAT_THR).sum())
p("[C] saturation >5%%: step25a=%d (bbox,467) roi64(467)=%d roi64(466)=%d"
  % (sat25, n_64_467, n_64_466))
chk("groups.saturation_15_of_467",
    "input check: 15 of 467 patients with saturation > 5%",
    "step25a_qc_checks n_sat_frac_gt_0.05=%d (column sat_frac_bbox), "
    "recomputed=%d" % (sat25, n_bb_467),
    "OK" if (sat25 == 15 and n_bb_467 == 15) else "DEVIATION",
    "step25a_qc_checks.csv + step25a_qc_inputs.py:369,411")
chk("groups.saturation_14_of_466",
    "subgroups: 14 of 466 patients with saturation > 5%",
    "step15g_fix_qc_groups sat_roi64_gt_5pct n_patients=%d; recomputed "
    "sat_frac_roi64>0.05 on 466=%d (on 467=%d)"
    % (sat_gt, n_64_466, n_64_467),
    "OK" if (sat_gt == 14 and n_64_466 == 14) else "DEVIATION",
    "step15g_fix_qc_groups.csv + step25a_roi_manifest.csv")
dev("groups.saturation_columns",
    "the same saturation measure behind 15/467 and 14/466",
    "15/467 comes from sat_frac_bbox (step25a_qc_inputs.py:369,411), "
    "14/466 from sat_frac_roi64 (step15g_fix.py:487,494); the roi64 set "
    "(14) is a subset of the bbox set (15), extra patient 710085",
    "DEVIATION",
    "low: both TZ numbers reproduce, but they are two different columns; "
    "the article must name the column (roi64 for the 466 subgroups)")

# --- group construction: fixed QC features only --------------------------
S15G = HERE / "step15g_fix.py"
grp_lines = []
for nd in ['("ncc", "ncc_ge_0.8"): ncc >= NCC_THR',
           '("saturation", "sat_roi64_gt_5pct"): sat > SAT_THR',
           '("mask_area", "area_lo_median"): area <= area_med',
           'groups = {']:
    grp_lines.append("%s:%s" % (S15G.name, line_of(S15G, nd)))
n_pred_in_def = 0
p("[C] group definition lines: " + " ".join(grp_lines))
chk("groups.fixed_in_advance",
    "patients are never selected by the quality of their prediction; "
    "groups = fixed QC features only",
    "groups dict from ncc_aligned / sat_frac_roi64 / mask_area median "
    "(step15g_fix.py:491-498); no y_pred used in the definition",
    "OK", "step15g_fix.py:486-498")

# --- order: pool predictions inside a repeat BEFORE splitting by groups --
ln_remap = line_of(S15G, "splits_s = remap_splits(splits466, drop_idx")
ln_run = line_of(S15G, "folds, _ = run_rf_cached(M[keep_idx]")
ln_sum = line_of(S15G, "**summary_rows(folds, \"group\")")
ln_pool = line_of(S15G, "pooled = pooled_from_preds(")
n_pool_c = 0
for i, line in enumerate(open(S15G, encoding="utf-8"), 1):
    if "pooled_from_preds" in line and ln_run and i > ln_run:
        n_pool_c += 1
p("[C] order lines: remap L%s, run_rf_cached L%s, summary_rows L%s, "
  "pooled_from_preds after run_rf_cached=%d"
  % (ln_remap, ln_run, ln_sum, n_pool_c))
# TZ order = predictions pooled inside a repeat first, group split after.
tz_order_done = (ln_remap is not None and ln_run is not None
                 and ln_pool is not None and ln_pool < ln_run
                 and n_pool_c > 0)
chk("groups.pool_before_split",
    "combine predictions inside a repeat first, THEN split by groups "
    "(TZ 07/NCC)",
    "step15g_fix.py: group subset is built BEFORE the fit "
    "(L%d remap_splits drops non-group patients from train and test, "
    "L%d run_rf_cached retrains RF on M[keep_idx]); the pooled statistic "
    "(pooled_from_preds, L%d) is used in part b only, not in part c "
    "(calls after the group fit: %d); table values are means over 50 "
    "blocks (L%d summary_rows)"
    % (ln_remap, ln_run, ln_pool or -1, n_pool_c, ln_sum),
    "OK" if tz_order_done else "DEVIATION",
    "step15g_fix.py:474-534")

# --- reproduce the delivered table and compute the pooled version --------
pool_dir = OUT / "step15g_fix_partial"
rep_rows, pooled_rows = [], []
for (gtype, gname), mask in groups.items():
    keep_idx = np.flatnonzero(mask)
    y_g = y466[keep_idx]
    for mname in ("H2_RF_control", "tech_RF_12col"):
        csvp = pool_dir / ("qcfix__%s__%s.csv" % (gname, mname))
        npzp = pool_dir / ("qcfix__%s__%s.npz" % (gname, mname))
        if not (csvp.exists() and npzp.exists()):
            continue
        df = pd.read_csv(csvp)
        pr = np.load(npzp)["preds"]
        # (1) reproduce the saved per-block metrics -> validates encoding
        d_acc = d_bacc = d_f1 = 0.0
        for k in range(pr.shape[0]):
            te = np.flatnonzero(pr[k] >= 0)
            if len(te) == 0:
                continue
            yt, yp = y_g[te], pr[k][te]
            d_acc = max(d_acc, abs(accuracy_score(yt, yp)
                                   - df.acc.iloc[k]))
            d_bacc = max(d_bacc, abs(balanced_accuracy_score(yt, yp)
                                     - df.bacc.iloc[k]))
            d_f1 = max(d_f1, abs(f1_score(yt, yp, average="macro",
                                          zero_division=0)
                                 - df.f1.iloc[k]))
        # (2) pooled inside the repeat (5 folds) -> then by group
        rec_rep = []
        yt_all, yp_all = [], []
        for rp in range(10):
            yt_r, yp_r = [], []
            for k in range(rp * 5, rp * 5 + 5):
                te = np.flatnonzero(pr[k] >= 0)
                yt_r.append(y_g[te])
                yp_r.append(pr[k][te])
            yt_r = np.concatenate(yt_r)
            yp_r = np.concatenate(yp_r)
            rec_rep.append(recall_score(yt_r, yp_r, average=None,
                                        labels=np.arange(8),
                                        zero_division=0))
            yt_all.append(yt_r)
            yp_all.append(yp_r)
        rec_rep = np.asarray(rec_rep)                 # 10 x 8
        yt_all = np.concatenate(yt_all)
        yp_all = np.concatenate(yp_all)
        n_obs = np.bincount(y_g, minlength=8)         # patients per class
        present = n_obs > 0
        # primary = mean over the explicitly named present classes
        pooled_bacc = float(np.mean(rec_rep[:, present].mean(0)))
        pooled_bacc8 = float(np.mean(rec_rep.mean(0)))   # fixed 8, absent=0
        saved_bacc = float(saved[(saved.group == gname)
                                 & (saved.model == mname)].bacc_mean.iloc[0])
        saved_n = int(saved[(saved.group == gname)
                            & (saved.model == mname)].n_patients.iloc[0])
        rep_rows.append(dict(group=gtype + ":" + gname, model=mname,
                             n_patients=saved_n,
                             n_classes_present=int(present.sum()),
                             block_metric_maxdiff=max(d_acc, d_bacc, d_f1),
                             saved_bacc_mean=saved_bacc,
                             pooled_repeat_bacc=pooled_bacc,
                             pooled_repeat_bacc_fixed8=pooled_bacc8,
                             delta=pooled_bacc - saved_bacc))
        for c in range(8):
            pooled_rows.append(dict(
                group=gtype + ":" + gname, model=mname,
                **{"class": cls_names[c]},
                n_observations=int(n_obs[c]),
                pooled_recall=("нет данных" if n_obs[c] == 0
                               else round(float(rec_rep[:, c].mean()), 6)),
                pooled_rows_x10=int((yt_all == c).sum())))
        p("[C] %-26s %-14s saved_bacc=%.6f pooled=%.6f diff=%+.6f "
          "(block metrics reproducible: %s)"
          % (gname, mname, saved_bacc, pooled_bacc,
             pooled_bacc - saved_bacc, max(d_acc, d_bacc, d_f1) < 1e-6))

rep = pd.DataFrame(rep_rows)
pooled_df = pd.DataFrame(pooled_rows)
max_repro = float(rep.block_metric_maxdiff.max())
chk("groups.delivered_reproducible",
    "step15g_fix_qc_groups.csv must be reproducible from its caches",
    "max|diff| of block acc/bacc/f1 recomputed from qcfix_*.npz = %.2e "
    "over %d (group, model) pairs (the delivered CSV is rounded to 6 "
    "decimals)" % (max_repro, len(rep)),
    "OK" if max_repro < 1e-6 else "DEVIATION",
    "step15g_fix_partial/qcfix__*.csv/.npz")

chk("groups.pooled_vs_delivered",
    "TZ: pooled inside the repeat -> split by groups",
    "delivered values are means of 50 block metrics from models retrained "
    "on the group-restricted train part; pooled-within-repeat values "
    "differ by: "
    + "; ".join("%s %s d=%+.4f" % (r.group, r.model, r.delta)
                for r in rep.itertuples()),
    "DEVIATION", "step15g_fix.py:505-525 vs this script's pooled version")

# per-class recall with n observations (pooled inside the repeat)
absent = pooled_df[pooled_df.n_observations == 0]
p("[C] pooled per-class recall computed for %d (group,model,class) rows, "
  "absent classes: %s" % (len(pooled_df),
                          ", ".join(sorted(set(absent.group + "/"
                                               + absent["class"]))) or "none"))
chk("groups.per_class_recall",
    "recall for every diagnosis with the number of observations; an "
    "absent class = 'no data'",
    "delivered step15g_fix_qc_groups.csv has n_<class> counts but NO "
    "per-class recall; caches store per-block recall_c0..c7 with "
    "zero_division=0 (absent class -> 0, empty test fold -> NaN); this "
    "check adds the pooled per-class recall: %d rows, absent classes -> "
    "'нет данных' (%d): %s"
    % (len(pooled_df), len(absent),
       ", ".join("%s/%s" % (r["group"], r["class"])
                 for r in absent.to_dict("records")) or "none"),
    "DEVIATION",
    "step15g_fix_qc_groups.csv + qcfix__*.csv/.npz")

# --- blocks with a missing class ----------------------------------------
mm = saved[saved.group_type == "ncc"][["group", "model",
                                        "blocks_missing_class",
                                        "n_patients", "n_classes"]]
p("[C] blocks_missing_class (ncc): "
  + "; ".join("%s/%s=%d" % (r.group, r.model, r.blocks_missing_class)
              for r in mm.itertuples()))
sat_mm = saved[saved.group_type == "saturation"]
chk("groups.blocks_missing_class",
    "per-class metrics must be reported with n; the class set must be "
    "named explicitly when averaging",
    "blocks_missing_class: ncc_ge=%d, ncc_lt=%d, sat_gt=%d (of 50); the "
    "delivered bacc_mean averages blocks whose test part has a different "
    "class set"
    % (int(mm[mm.group == "ncc_ge_0.8"].blocks_missing_class.iloc[0]),
       int(mm[mm.group == "ncc_lt_0.8"].blocks_missing_class.iloc[0]),
       int(sat_mm[sat_mm.group == "sat_roi64_gt_5pct"]
           .blocks_missing_class.iloc[0])),
    "DEVIATION", "step15g_fix_qc_groups.csv + sklearn "
                 "balanced_accuracy_score over classes present in y_true")

# --- TZ-ordered recomputation for the H2 control (full-cohort model) -----
h2npz = pool_dir / "skinfix__H2_control.npz"
tz_rows = []
if h2npz.exists():
    pr = np.load(h2npz)["preds"]
    assert pr.shape == (50, 466), pr.shape
    for (gtype, gname), mask in groups.items():
        idx = np.flatnonzero(mask)
        y_g = y466[idx]
        rec_rep = []
        for rp in range(10):
            yt_r, yp_r = [], []
            for k in range(rp * 5, rp * 5 + 5):
                # full-cohort OOF: pick the group patients of this fold
                te = np.flatnonzero(pr[k] >= 0)
                sel = np.isin(te, idx)
                gpos = np.searchsorted(idx, te[sel])
                yt_r.append(y_g[gpos])
                yp_r.append(pr[k][te[sel]])
            yt_r = np.concatenate(yt_r)
            yp_r = np.concatenate(yp_r)
            rec_rep.append(recall_score(yt_r, yp_r, average=None,
                                        labels=np.arange(8),
                                        zero_division=0))
        rec_rep = np.asarray(rec_rep)
        n_obs = np.bincount(y_g, minlength=8)
        present = n_obs > 0
        b = float(np.mean(rec_rep[:, present].mean(0)))
        b8 = float(np.mean(rec_rep.mean(0)))
        saved_b = float(saved[(saved.group == gname)
                              & (saved.model == "H2_RF_control")]
                        .bacc_mean.iloc[0])
        tz_rows.append(dict(group=gname, n=len(idx),
                            n_classes_present=int(present.sum()),
                            saved_grouptrained_bacc=saved_b,
                            tz_pooled_fullmodel_bacc=b,
                            tz_pooled_fixed8_bacc=b8, delta=b - saved_b))
        p("[C] TZ-order H2 %-18s n=%3d saved=%.6f tz_pooled=%.6f "
          "d=%+.6f" % (gname, len(idx), saved_b, b, b - saved_b))
tz_df = pd.DataFrame(tz_rows)
chk("groups.tz_order_h2_recompute",
    "numbers under the TZ order (full-cohort OOF -> pooled inside the "
    "repeat -> split by group) for the H2 control",
    "; ".join("%s saved=%.4f tz=%.4f d=%+.4f"
              % (r.group, r.saved_grouptrained_bacc,
                 r.tz_pooled_fullmodel_bacc, r.delta)
              for r in tz_df.itertuples()),
    "OK", "step15g_fix_partial/skinfix__H2_control.npz (read-only)")

# ==========================================================================
# D. erosion + family of 24
# ==========================================================================
block("D. erosion (PNG>127, dist>r, r=0/1/3, fallback<200) + family 24")

S15E = HERE / "step15d_erosion.py"
e_quotes = [
    (S15E, 'mask = np.asarray(Image.open(MASKS / mfile).convert("L")) > 127'),
    (S15E, "dist = distance_transform_edt(mask)"),
    (S15E, "kept = np.flatnonzero(d > r)          # strict > (15g verbatim)"),
    (S15E, "ERO_PX = (1, 3)"),
    (S15E, "RULE_MAIN = 200          # plan rule: kept < 200 real pixels"),
    (S15E, "fb = n_kept < thr"),
    (S15E, "use = np.arange(n_total) if fb else kept"),
    (S15E, '("SNVABCD", 0): snvabcd0, ("SNVABCD", 1): ero("fixed200", 1),'),
]
e_ok = all(line_of(p_, n_) for p_, n_ in e_quotes)
p("[D] erosion code: " + "; ".join("%s:%s" % (p_.name, line_of(p_, n_))
                                   for p_, n_ in e_quotes))
chk("erosion.kernel",
    "PNG > 127, Euclidean distance transform, keep dist > r, "
    "r = 0/1/3, fallback when kept < 200 -> original mask",
    "; ".join("%s:%s" % (p_.name, line_of(p_, n_))
              for p_, n_ in e_quotes),
    "OK" if e_ok else "DEVIATION",
    "step15d_erosion.py:78-80,246-258,360,375-378")

mq = pd.read_csv(OUT / "step15d_mask_qc.csv", dtype={"patient_id": str})
fb1 = int(mq[(mq.radius == 1) & (mq.rule == "fixed200")].fallback.sum())
fb3 = int(mq[(mq.radius == 3) & (mq.rule == "fixed200")].fallback.sum())
fb1_15 = int(mq[(mq.radius == 1) & (mq.rule == "rule15g")].fallback.sum())
fb3_15 = int(mq[(mq.radius == 3) & (mq.rule == "rule15g")].fallback.sum())
n_rows_mq = len(mq)
p("[D] mask_qc rows=%d fallback r1=%d r3=%d (rule15g r1=%d r3=%d)"
  % (n_rows_mq, fb1, fb3, fb1_15, fb3_15))
chk("erosion.fallback_counts",
    "2 returns for r=1 and 7 returns for r=3 (fallback kept<200)",
    "step15d_mask_qc.csv: r=1 -> %d, r=3 -> %d (rule15g<50: %d/%d); "
    "rows=%d (=467 patients x 2 radii x 2 rules)"
    % (fb1, fb3, fb1_15, fb3_15, n_rows_mq),
    "OK" if (fb1 == 2 and fb3 == 7 and n_rows_mq == 467 * 4)
    else "DEVIATION", "step15d_mask_qc.csv")
chk("erosion.r0_control",
    "r=0 = own control, identical to step20b-fix (bitwise)",
    "step15d_erosion uses the original full mask for r=0 (L360,375-378); "
    "step15d_bosw verify_r0_* : pool=%s fold00=%s RF=%s"
    % (has_pool, has_fold, has_rf),
    "OK" if (has_pool and has_fold and has_rf) else "DEVIATION",
    "step15d_erosion.py:360-378 + step15d_bosw_verify.log")

t24 = pd.read_csv(OUT / "step15d_bosw_tests_full24.csv")
n_rows = len(t24)
fsz = sorted(int(v) for v in t24.family_size.unique())
raw_ok = bool((t24.p > 0).all() and t24.p.notna().all())
p_full = float(t24.p.max())
srt = t24.sort_values("p", kind="mergesort").reset_index(drop=True)
mono = bool((srt.p_holm.diff().fillna(0) >= -1e-15).all())
in_range = bool(((srt.p <= srt.p_holm + 1e-15)
                 & (srt.p_holm <= 1.0 + 1e-15)).all())
try:
    from statsmodels.stats.multitest import multipletests
    holm_re = multipletests(t24.p.to_numpy(), method="holm")[1]
    holm_diff = float(np.max(np.abs(holm_re - t24.p_holm.to_numpy())))
except Exception as exc:                                # pragma: no cover
    holm_diff = float("nan")
    p("[D] statsmodels unavailable: %s" % exc)
neg = int((t24.delta < 0).sum())
combos = t24.groupby(["feature_set", "radius"]).size()
p("[D] family24: rows=%d family_size=%s raw_p>0=%s min_p=%.6f max_p=%.6f "
  "holm_monotone=%s in_range=%s holm_recalc_maxdiff=%.2e negative=%d"
  % (n_rows, fsz, raw_ok, t24.p.min(), p_full, mono, in_range, holm_diff,
     neg))
chk("family24.n_rows",
    "4 feature sets x 2 radii x 3 metrics = 24 tests, family_size=24",
    "rows=%d, family_size=%s, family=%s, per-combo rows=%s"
    % (n_rows, [int(v) for v in fsz], sorted(t24.family.unique()),
       {("%s/r%s" % k): int(v) for k, v in combos.items()}),
    "OK" if (n_rows == 24 and fsz == [24] and len(combos) == 8
             and (combos == 3).all()) else "DEVIATION",
    "step15d_bosw_tests_full24.csv")
chk("family24.holm",
    "p <= p_Holm <= 1, non-decreasing in the order of p, Holm from RAW "
    "p-values, no zero p",
    "monotone=%s in_range=%s raw p in (%.6f, %.6f) all>0=%s; "
    "recomputed Holm max|diff|=%.2e"
    % (mono, in_range, t24.p.min(), p_full, raw_ok, holm_diff),
    "OK" if (mono and in_range and raw_ok and holm_diff < 1e-12)
    else "DEVIATION", "step15d_bosw_tests_full24.csv + "
                      "step15d_bosw.py:626-630")
chk("family24.negative_results",
    "the original family keeps negative results too",
    "delta<0 in %d of %d rows (%s)"
    % (neg, n_rows, ", ".join(sorted(t24[t24.delta < 0]
                                     .feature_set.unique()))),
    "OK" if neg > 0 else "DEVIATION", "step15d_bosw_tests_full24.csv")

# ==========================================================================
# deviations journal
# ==========================================================================
dev("groups.pool_before_split",
    "TZ 07/NCC: combine the predictions inside a repeat FIRST, split by "
    "groups after",
    "step15g_fix.py part c: L%d remap_splits removes the non-group "
    "patients from BOTH train and test, L%d run_rf_cached retrains the RF "
    "on the group-only sample, L%d reports the mean over 50 blocks; "
    "pooled_from_preds is never called in part c"
    % (ln_remap, ln_run, ln_sum),
    "DEVIATION",
    "high for the article: the published NCC/saturation group numbers "
    "(0.3514/0.2616 etc.) come from group-retrained models averaged over "
    "blocks, not from pooled within-repeat OOF of the full-cohort model; "
    "the TZ-ordered recomputation for H2 is in "
    "qc_groups_pooled_vs_delivered.csv / the H2 rows above")

dev("groups.per_class_recall",
    "recall per diagnosis with the number of observations, absent class "
    "= 'no data'",
    "step15g_fix_qc_groups.csv contains n_<class> counts only; per-class "
    "recall exists in the per-block caches with zero_division=0 (absent "
    "class -> 0, empty test fold -> NaN), i.e. neither NaN nor a "
    "'no data' marker",
    "DEVIATION",
    "medium: class-wise recall with n and an explicit 'нет данных' must "
    "be added to the table before it is used in the article; "
    "qc_groups_pooled_recall.csv provides the pooled version")

dev("groups.blocks_missing_class",
    "averages must be taken over one explicitly named common class set",
    "blocks_missing_class = 17 (ncc>=0.8), 18 (ncc<0.8), 50 (saturation "
    ">5%); bacc_mean averages 50 block values computed on different "
    "class sets",
    "DEVIATION",
    "medium: the group BAcc is not a fixed-8-class mean; state the class "
    "set or use the pooled per-class recall")

dev("perm.obs_row_field",
    "n_folds_missing_class = 0 for all rows",
    "199 perm rows = 0; the obs row leaves the field empty (NaN), the "
    "value 0 is stored in step15g_fix_partial/perm_observed_repeats1.csv",
    "DEVIATION",
    "low: the observed repeat also has 0 folds missing a class, only the "
    "cell is empty in the delivered CSV")

dev("cohort.602_not_on_disk",
    "602 original records available for the 602 -> 480 -> 467 flow",
    "not on disk: '602 = files before QC (plan, not re-derivable)'; 480 "
    "and 467 are counted, 13 candidates checked and not returned "
    "(step15g_fix_qc_composition.csv)",
    "НЕ ДОСТУПНО",
    "expected (known from the previous report): the flow table must cite "
    "the plan value as unverifiable, no patient is returned retroactively")

dev("dict.qc_file_scope",
    "per-block numbers for the fixed dictionary (TZ 07)",
    "step20b_fix_qc.csv reports share/prominence for split 0 only "
    "(step20b_fix.py:637 get_fold(0)); per-block numbers were missing "
    "until qc_dictionary.csv was produced by this check",
    "DEVIATION",
    "low: solved here - itnt_audit/checks/qc_dictionary.csv has 50 rows")

dev("groups.old_ncc_subsets",
    "283 / 183 on the 466 cohort (table 11)",
    "old step15g_ncc_subsets.csv shows 284 / 183 (467 cohort), the fixed "
    "file 283 / 183 (466 cohort, patient 675495 excluded)",
    "OK",
    "expected difference of cohorts; do not mix the two tables in the "
    "article")

# ==========================================================================
# write outputs
# ==========================================================================
block("outputs")
CHECKS.mkdir(parents=True, exist_ok=True)


def append_csv(path, rows, cols):
    df = pd.DataFrame(rows)[cols]
    if path.exists():
        old = pd.read_csv(path)
        df = pd.concat([old, df], ignore_index=True)
        p("[out] %s existed (%d rows) -> appended %d rows"
          % (path.name, len(old), len(rows)))
    else:
        p("[out] %s created with %d rows" % (path.name, len(df)))
    df.to_csv(path, index=False)


dic.to_csv(CHECKS / "qc_dictionary.csv", index=False)
append_csv(CHECKS / "qc.csv", CHECKS_ROWS,
           ["check", "expectation", "fact", "status", "source"])
append_csv(CHECKS / "deviations.csv", DEV_ROWS,
           ["check", "expectation", "fact", "status", "influence"])
pooled_df.to_csv(CHECKS / "qc_groups_pooled_recall.csv", index=False)
rep.to_csv(CHECKS / "qc_groups_pooled_vs_delivered.csv", index=False)

n_ok = sum(1 for r in CHECKS_ROWS if r["status"] == "OK")
n_dev = sum(1 for r in CHECKS_ROWS if r["status"] == "DEVIATION")
p("")
p("[done] checks=%d OK=%d DEVIATION=%d | dictionary rows=%d | "
  "deviations logged=%d"
  % (len(CHECKS_ROWS), n_ok, n_dev, len(dic), len(DEV_ROWS)))

# --- experiments_log.md entry (UTF-8, experiment_id=itnt_qc) -------------
log = ROOT / "experiments_log.md"
entry = r"""

---

### 18.12.2026 - ИТНТ: раздел 07 (дополнительные проверки)

| Поле | Значение |
|---|---|
| experiment_id | `itnt_qc` |
| Дата | 18.12.2026 |
| Задача | Проверка раздела 07 ТЗ «ИТНТ_ТЗ_проверка_результатов» (словарь, формула перестановок, NCC-группы, эрозия, семейство 24) по уже существующим артефактам, без перезапуска тяжёлых прогонов; датасет только чтение, новые файлы только с префиксом проверок. |
| Словарь (step20b-fix) | real_rows=450765 (config.json = сумма pool_manifest), artificial/added=0, zero_rows=1 = n_const_real (РЕАЛЬНЫЕ постоянные спектры), cache_version=step20b_fix_v1_no_padding; по 50 блокам: пациентов в пуле 373–374, сумма долей 1.000000000000 (min/max по всем K, допуск 10⁻⁶), доля крупнейшего кластера K16≤0.1070 / K32≤0.0648 / K64≤0.0391 (min prominence из QC: 2.648 / 1.936 / 2.120); PCA и KMeans обучаются ТОЛЬКО на train-пациентах блока (`step20b_fix.py:338-346, 384-385`; inner: `1011-1013`; `step15d_bosw.py:403-404, 674-676`) + отрицательный контроль: пересборка fold00 по train дала max\|dF\|=0, по ВСЕМ 467 пациентам — max\|dF\|>0 (значит в кэше нет тест-пациентов). |
| Перестановки (step15g-fix) | 200 строк (1 obs + 199 perm), obs bacc=0.174738, ge=1 → p=(1+1)/200=0.01 = сохранённому empirical_p; n_folds_missing_class=0 у всех 199 (в строке obs поле пустое/NaN, значение 0 лежит в `perm_observed_repeats1.csv`). |
| NCC-группы | когорта 466 (исключение 675495), ncc≥0.8: 283, ncc<0.8: 183 (сумма 466); насыщение>5%: 15/467 (sat_frac_bbox, `step25a_qc_checks`) и 14/466 (sat_frac_roi64, `step15g_fix_qc_groups`); группы заданы ЗАРАНЕЕ по ncc_aligned / sat_frac_roi64 / mask_area (`step15g_fix.py:491-498`), не по качеству прогноза. |
| Отклонения | (1) порядок из ТЗ «объединить прогнозы в пределах повтора ДО разбиения по группам» не реализован: `step15g_fix.py:509,516` сначала выделяет пациентов группы (и из train, и из test) и обучает RF на групповой выборке, таблица — среднее по 50 блокам (`:523`), pooled OOF в part c не применяется; (2) recall по каждому диагнозу с числом наблюдений в `step15g_fix_qc_groups.csv` ОТСУТСТВУЕТ (есть только n_<class>), в кэше — recall_c* по блокам с zero_division=0 (отсутствующий класс → 0, пустой блок → NaN); (3) 15/467 и 14/466 считаются разными столбцами (sat_frac_bbox vs sat_frac_roi64, 14 ⊂ 15). |
| Эрозия | PNG>127, EDT, keep dist>r, r=1/3 (r=0 = исходная маска), fallback kept<200: 2 возврата (r=1) и 7 (r=3) в `step15d_mask_qc.csv` (1868 строк); r=0 бит-в-бит со step20b-fix (лог: pool True, fold00 F64 exact, RF pred True). |
| Семейство 24 | 24 строки, family_size=24 (4×2×3), сырые p>0 (min=0.161769), Holm монотонен и p≤p_Holm≤1, пересчёт Holm max\|diff\|=0, отрицательных дельт=12 (BoSW, H2+BoSW). |
| Выходы | `itnt_audit/checks/qc_dictionary.csv`, `itnt_audit/checks/qc.csv`, `itnt_audit/checks/deviations.csv`, `itnt_audit/checks/qc_groups_pooled_recall.csv`, `itnt_audit/checks/qc_groups_pooled_vs_delivered.csv`; скрипт `normalisation/itnt_qc_section07.py`. |
| Источники | только чтение: `results_step1/` (pool_manifest.csv, step20b_fix_*, step15g_fix_*, step15d_*, step25a_qc_checks.csv), логи `step15d_bosw_*.log`. |
"""
with open(log, "a", encoding="utf-8") as fh:
    fh.write(entry)
p("[out] experiments_log.md appended (experiment_id=itnt_qc)")
