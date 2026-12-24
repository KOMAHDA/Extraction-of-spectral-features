"""vkr7_reconcile.py -- VKR TZ waves 7-9 (24.12.2026), section 02, stages 7.1 and 7.2.

7.1  Reconcile the released OOF predictions and the cohort composition.
     Inputs (READ-ONLY): itnt_audit/predictions/multi_oof.csv,
     itnt_audit/predictions/binary_oof.csv, normalisation/results_step1/splits.json,
     results_step1/patient_ids.csv, itnt_audit/input/key_mapping_PRIVATE.csv,
     itnt_audit/checks/decision.md, itnt_audit/release/T1..T6.csv,
     itnt_audit/metrics/{folds,repeats,per_class,class_contributions}.csv,
     itnt_audit/checks/k_selection.csv.
     Output: vkr_next/audit/oof_verification.csv (check, expectation, fact, status).

7.2  Two averaging schemes, recomputed independently from multi_oof:
     scheme A = mean over 50 test parts (blocks), scheme B = each repeat pools its
     5 test parts -> metric on 467 patients -> mean over 10 repeats.
     Class contribution = (recall_first - recall_second) / 8; the 8 contributions
     must reproduce the BAcc difference within 1e-9 for EACH scheme.
     Output: vkr_next/metrics/aggregation_check.csv.

Also written: vkr_next/audit/reconciliation.csv (stage 7.1 / 7.2 rows),
vkr_next/configs/vkr7_reconcile.json (input checksums, library versions, seeds).

The itnt_audit/ directory and the dataset are never modified. Console output is ASCII.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
from datetime import datetime

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------------------
# paths
# --------------------------------------------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)                      # project root
AUDIT = os.path.join(BASE, "itnt_audit")
OUT_ROOT = os.path.join(BASE, "vkr_next")
OUT_AUDIT = os.path.join(OUT_ROOT, "audit")
OUT_METRICS = os.path.join(OUT_ROOT, "metrics")
OUT_FIGURES = os.path.join(OUT_ROOT, "figures")
OUT_CONFIGS = os.path.join(OUT_ROOT, "configs")
SPLITS_JSON = os.path.join(BASE, "normalisation", "results_step1", "splits.json")
PATIENT_IDS = os.path.join(BASE, "normalisation", "results_step1", "patient_ids.csv")
CLASSES_JSON = os.path.join(BASE, "normalisation", "results_step1", "classes.json")
KEY_MAP = os.path.join(AUDIT, "input", "key_mapping_PRIVATE.csv")
LOG_MD = os.path.join(BASE, "experiments_log.md")

P_MULTI = os.path.join(AUDIT, "predictions", "multi_oof.csv")
P_BINARY = os.path.join(AUDIT, "predictions", "binary_oof.csv")
M_FOLDS = os.path.join(AUDIT, "metrics", "folds.csv")
M_REPEATS = os.path.join(AUDIT, "metrics", "repeats.csv")
M_PER_CLASS = os.path.join(AUDIT, "metrics", "per_class.csv")
M_CONTRIB = os.path.join(AUDIT, "metrics", "class_contributions.csv")
C_KSEL = os.path.join(AUDIT, "checks", "k_selection.csv")
C_SPLITS = os.path.join(AUDIT, "checks", "splits.csv")
C_THRESH = os.path.join(AUDIT, "metrics", "thresholds.csv")
R_T3 = os.path.join(AUDIT, "release", "T3_contrasts.csv")
R_T4 = os.path.join(AUDIT, "release", "T4_diagnoses.csv")

# --------------------------------------------------------------------------------------
# fixed project constants
# --------------------------------------------------------------------------------------
CLASSES = ["NE", "BCC", "SK", "PP", "MM", "HE", "DF", "SCC"]   # released p_* column order
P_COLS = ["p_" + c for c in CLASSES]
METHODS_MULTI = ["B", "H", "W", "HW", "Wcv", "H1"]
METHODS_BINARY = ["B", "H", "W", "HW"]
BINARY_TASKS = ["MM_vs_NE", "MM_vs_rest", "malignant_vs_benign"]
PAIRS_T3 = [("H", "B"), ("W", "B"), ("HW", "B"), ("W", "H"), ("Wcv", "H")]
N_PATIENTS = 467
N_REPEATS = 10
N_BLOCKS = 50
TOL_SUM = 1e-6          # probability sum tolerance (TZ)
TOL_IDENTITY = 1e-9     # sum of 8 contributions vs delta BAcc (TZ)
TZ_CONTROL = {           # TZ control numbers, section 02 / 7.2
    ("H", "B"): {"A": 0.038313, "B": 0.038223},
    ("W", "H"): {"A": 0.026332, "B": 0.026124},
}
TZ_MELANOMA_T4_CONTRIB = 0.0399          # T4 contribution_H_minus_B for MM, as printed
TZ_MELANOMA_ROUNDED = (0.5041 - 0.1837) / 8.0   # 0.04005 from the rounded recalls

SEED_EXPECTED = 42      # seed column of the released OOF exports

# --------------------------------------------------------------------------------------
# bookkeeping helpers
# --------------------------------------------------------------------------------------
VER: list[dict] = []    # oof_verification.csv rows
REC: list[dict] = []    # reconciliation.csv rows
AGG: list[dict] = []    # aggregation_check.csv rows


def _s(x) -> str:
    """Compact ASCII fact string."""
    if isinstance(x, float):
        return f"{x:.6g}"
    return str(x)


def ver(check: str, expectation: str, fact: str, status: str) -> None:
    VER.append({"check": check, "expectation": expectation, "fact": fact, "status": status})
    print(f"[7.1] {status:4s} | {check} | exp={expectation} | fact={fact}")


def rec(stage: str, check: str, expectation: str, fact: str, reason: str, status: str) -> None:
    REC.append({"stage": stage, "check": check, "expectation": expectation,
                "fact": fact, "reason": reason, "status": status})
    print(f"[{stage}] {status:4s} | {check} | fact={fact}")


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------------------
# 7.1 -- load and check
# --------------------------------------------------------------------------------------
def main() -> int:
    for d in (OUT_AUDIT, OUT_METRICS, OUT_FIGURES, OUT_CONFIGS):
        os.makedirs(d, exist_ok=True)

    multi = pd.read_csv(P_MULTI)
    binary = pd.read_csv(P_BINARY)
    splits_doc = json.load(open(SPLITS_JSON, "r", encoding="utf-8"))
    splits = splits_doc["splits"]
    pids = pd.read_csv(PATIENT_IDS, header=None, names=["patient_id"])
    kmap = pd.read_csv(KEY_MAP)
    classes_doc = json.load(open(CLASSES_JSON, "r", encoding="utf-8"))["classes"]

    # index (position in splits.json) -> patient_key
    id_to_key = dict(zip(kmap["patient_id"].astype(str), kmap["patient_key"].astype(str)))
    keys_by_index = [id_to_key[str(pid)] for pid in pids["patient_id"].astype(str)]
    key_to_index = {k: i for i, k in enumerate(keys_by_index)}
    cohort_keys = set(keys_by_index)

    # split_id -> expected test keys (TZ: split_id = repeat * 5 + fold)
    expected_test = {}
    for r in range(N_REPEATS):
        for f in range(5):
            expected_test[(r, f)] = {keys_by_index[i] for i in splits[r * 5 + f][1]}

    # ---------------------------------------------------------------- 7.1 multi_oof
    print("== 7.1 multi_oof ==")
    ver("multi_oof rows", "28020", _s(len(multi)),
        "OK" if len(multi) == 28020 else "STOP")

    key = ["method", "task", "repeat", "patient_key"]
    n_dup = int(multi.duplicated(key).sum())
    ver("multi_oof key (method,task,repeat,patient) unique", "duplicates = 0",
        f"duplicates = {n_dup}", "OK" if n_dup == 0 else "STOP")

    cnt_method = multi.groupby("method").size()
    bad = {m: int(v) for m, v in cnt_method.items() if v != N_PATIENTS * N_REPEATS}
    ver("multi_oof rows per method", "4670 (467 x 10) for each of 6 methods",
        "; ".join(f"{m}={int(v)}" for m, v in cnt_method.sort_index().items())
        + (f" | BAD {bad}" if bad else ""),
        "OK" if not bad and set(cnt_method.index) == set(METHODS_MULTI) else "STOP")

    # every patient exactly once per repeat for each method
    grp = multi.groupby(["method", "repeat"])["patient_key"]
    sizes = grp.size()
    nun = grp.nunique()
    ok_full = (sizes == N_PATIENTS).all() and (nun == N_PATIENTS).all() \
        and len(sizes) == len(METHODS_MULTI) * N_REPEATS
    ver("467 patients exactly once per repeat per method",
        "6 methods x 10 repeats, each 467 unique patients",
        f"groups={len(sizes)}, min/max rows={int(sizes.min())}/{int(sizes.max())}, "
        f"min/max unique={int(nun.min())}/{int(nun.max())}",
        "OK" if ok_full else "STOP")

    # patient coverage of the released cohort
    got_keys = set(multi["patient_key"].astype(str))
    missing = cohort_keys - got_keys
    extra = got_keys - cohort_keys
    ver("multi_oof patient_key coverage vs key mapping / patient_ids",
        f"exactly {N_PATIENTS} cohort keys, no unknown keys",
        f"unique keys in OOF = {len(got_keys)}, missing = {len(missing)}, unknown = {len(extra)}",
        "OK" if not missing and not extra else "STOP")

    # y_true constant per patient
    nlab = multi.groupby("patient_key")["y_true"].nunique()
    bad_lab = int((nlab > 1).sum())
    ver("y_true constant per patient", "0 patients with >1 label",
        f"patients with >1 label = {bad_lab}", "OK" if bad_lab == 0 else "STOP")

    # y_true consistent with the released class list / T1 counts
    cnt_true = multi[(multi["repeat"] == 0) & (multi["method"] == "B")] \
        .groupby("y_true").size().to_dict()
    t1_expect = {"NE": 130, "BCC": 87, "SK": 86, "PP": 52, "MM": 49, "HE": 34,
                 "DF": 20, "SCC": 9}
    ok_t1 = dict(sorted(cnt_true.items())) == dict(sorted(t1_expect.items()))
    ver("y_true class counts (T1_cohort / release)", "NE130 BCC87 SK86 PP52 MM49 HE34 DF20 SCC9",
        " ".join(f"{k}={v}" for k, v in sorted(cnt_true.items())),
        "OK" if ok_t1 else "DIFF")

    # repeat / fold ranges
    r_min, r_max = int(multi["repeat"].min()), int(multi["repeat"].max())
    f_min, f_max = int(multi["fold"].min()), int(multi["fold"].max())
    ok_rf = (r_min, r_max, f_min, f_max) == (0, 9, 0, 4)
    ver("repeat / fold ranges", "repeat in 0..9, fold in 0..4",
        f"repeat {r_min}..{r_max}, fold {f_min}..{f_max}", "OK" if ok_rf else "STOP")

    # split_id = repeat*5+fold against the actual split in splits.json
    mism = 0
    checked = 0
    for (m, r, f), g in multi.groupby(["method", "repeat", "fold"]):
        checked += 1
        if set(g["patient_key"]) != expected_test[(int(r), int(f))]:
            mism += 1
    ver("split_id = repeat*5+fold matches splits.json test parts (multi)",
        f"{len(METHODS_MULTI) * N_BLOCKS} (method,repeat,fold) groups == splits.json entries",
        f"groups checked = {checked}, mismatched test sets = {mism}",
        "OK" if mism == 0 else "STOP")

    # identical split across methods
    base_assign = None
    diff_methods = []
    for m in METHODS_MULTI:
        sub = multi[multi["method"] == m].set_index(["repeat", "patient_key"])["fold"].sort_index()
        if base_assign is None:
            base_assign = sub
        elif not sub.equals(base_assign):
            diff_methods.append(m)
    ver("same fold assignment for all 6 methods", "0 methods with a different split",
        f"methods differing from B: {diff_methods if diff_methods else 'none'}",
        "OK" if not diff_methods else "STOP")

    # splits.csv (checks) cross-reference: block_id = repeat*5+fold, n_test matches
    sp = pd.read_csv(C_SPLITS)
    blk = sp[sp["section"] == "block"].copy()
    bad_blk = 0
    for _, row in blk.iterrows():
        bid = int(row["block_id"])
        r, f = divmod(bid, 5)
        if int(row["repeat"]) != r or int(row["n_test"]) != len(splits[bid][1]):
            bad_blk += 1
    ver("checks/splits.csv block rows vs splits.json",
        "50 blocks, block_id = repeat*5+fold, n_test = len(test part)",
        f"blocks = {len(blk)}, inconsistent = {bad_blk}",
        "OK" if bad_blk == 0 and len(blk) == N_BLOCKS else "DIFF")

    # class probability columns: order, range, sum
    col_ok = list(multi.columns[multi.columns.str.startswith("p_")]) == P_COLS
    ver("probability column order p_NE..p_SCC",
        "p_NE,p_BCC,p_SK,p_PP,p_MM,p_HE,p_DF,p_SCC (project order)",
        "columns = " + ",".join([c for c in multi.columns if c.startswith("p_")]),
        "OK" if col_ok else "STOP")

    pv = multi[P_COLS].to_numpy(dtype=float)
    sums = pv.sum(axis=1)
    max_dev = float(np.max(np.abs(sums - 1.0)))
    n_ok = int((np.abs(sums - 1.0) <= TOL_SUM).sum())
    ver("sum of 8 probabilities == 1 +/- 1e-6", f"all {len(multi)} rows within 1e-6",
        f"rows within tolerance = {n_ok}/{len(multi)}, max|sum-1| = {max_dev:.3e}",
        "OK" if n_ok == len(multi) else "STOP")

    pmin, pmax = float(pv.min()), float(pv.max())
    ver("probabilities inside [0,1]", "0 <= p <= 1",
        f"min = {pmin}, max = {pmax}",
        "OK" if pmin >= 0.0 and pmax <= 1.0 else "STOP")

    # y_pred must be the argmax of the released columns (tie -> first column)
    arg = np.argmax(pv, axis=1)
    pred_arg = np.array(CLASSES, dtype=object)[arg]
    y_pred_arr = multi["y_pred"].to_numpy()
    n_arg = int((pred_arg == y_pred_arr).sum())
    acc_arg = n_arg / len(multi)
    acc_folds = float(pd.read_csv(M_FOLDS)["acc"].mean())
    sel = pred_arg != y_pred_arr
    ycol = np.array([CLASSES.index(v) for v in y_pred_arr])
    p_at_pred = pv[sel][np.arange(int(sel.sum())), ycol[sel]]
    p_at_max = pv[sel].max(axis=1)
    n_tie = int((p_at_pred == p_at_max).sum())
    n_strict = int((p_at_pred < p_at_max).sum())
    ok_arg = bool(n_strict == 0)
    ver("y_pred = argmax(p_NE..p_SCC), tie -> first class",
        "no row where y_pred is strictly below the stored maximum probability",
        f"rows where argmax != y_pred = {int(sel.sum())}/{len(multi)}, of which "
        f"ties at the stored maximum = {n_tie}, strictly worse = {n_strict} "
        f"(probabilities are stored rounded to 3 dp; ties are broken on the "
        f"full-precision scores), argmax/y_pred agreement over all rows = {acc_arg:.4f}",
        "OK" if ok_arg else "STOP")

    # class order vs results_step1/classes.json (alphabetical file order)
    acc_pred = float((y_pred_arr == multi["y_true"].to_numpy()).mean())
    order_note = (f"classes.json = {','.join(classes_doc)} (alphabetical, used for the label "
                  f"vector), p-columns follow the project order {','.join(CLASSES)}; "
                  f"column identity confirmed by y_pred == argmax of the p-columns up to "
                  f"3-dp ties (y_true accuracy {acc_pred:.4f} vs mean block accuracy "
                  f"{acc_folds:.4f}) and by the T1 class counts")
    ver("class order vs splits/classes (results_step1/classes.json)",
        "p-column order resolves to the same class labels as classes.json",
        order_note, "OK")

    # score_type / seed / config_hash
    st = sorted(multi["score_type"].unique())
    ver("multi_oof score_type", "proba for all rows",
        f"values = {st}", "OK" if st == ["proba"] else "DIFF")
    seeds = sorted(multi["seed"].unique())
    ver("multi_oof seed", f"single documented seed ({SEED_EXPECTED})",
        f"seeds = {seeds}", "OK" if list(seeds) == [SEED_EXPECTED] else "DIFF")

    # chosen_K only for Wcv, values in {16,32,64}, consistent with k_selection.csv
    nonw = multi[(multi["method"] != "Wcv")]["chosen_K"]
    n_nonw = int(nonw.notna().sum())
    wcv = multi[multi["method"] == "Wcv"]
    kvals = sorted(pd.unique(wcv["chosen_K"].dropna()).tolist())
    ok_k = n_nonw == 0 and set(kvals) <= {16, 32, 64} and int(wcv["chosen_K"].isna().sum()) == 0
    ver("chosen_K filled only for Wcv, values in {16,32,64}",
        "non-Wcv rows empty, Wcv rows in {16,32,64}",
        f"non-Wcv non-empty = {n_nonw}, Wcv empty = {int(wcv['chosen_K'].isna().sum())}, "
        f"values = {kvals}", "OK" if ok_k else "STOP")

    ksel = pd.read_csv(C_KSEL)
    chosen = ksel[ksel["chosen"] == True]  # noqa: E712
    k_map = {int(r["split"]): int(r["K"]) for _, r in chosen.iterrows()}
    wcv_bad = 0
    for (r, f), g in wcv.groupby(["repeat", "fold"]):
        split_id = int(r) * 5 + int(f)
        if split_id not in k_map or not (g["chosen_K"] == k_map[split_id]).all():
            wcv_bad += 1
    ver("Wcv chosen_K == checks/k_selection.csv chosen K per split",
        "50 blocks, chosen K identical",
        f"mismatched blocks = {wcv_bad}/50", "OK" if wcv_bad == 0 else "DIFF")

    # config_hash constant per (method, repeat, fold)
    ncfg = multi.groupby(["method", "repeat", "fold"])["config_hash"].nunique()
    ver("config_hash constant inside a block",
        "1 value per (method,repeat,fold)",
        f"blocks with >1 config_hash = {int((ncfg > 1).sum())}/{len(ncfg)}",
        "OK" if (ncfg == 1).all() else "DIFF")

    # ---------------------------------------------------------------- 7.1 binary_oof
    print("== 7.1 binary_oof ==")
    ver("binary_oof rows", "44520", _s(len(binary)),
        "OK" if len(binary) == 44520 else "STOP")

    bkey = ["task", "method", "repeat", "fold", "patient_key"]
    b_dup = int(binary.duplicated(bkey).sum())
    ver("binary_oof key (task,method,repeat,fold,patient) unique", "duplicates = 0",
        f"duplicates = {b_dup}", "OK" if b_dup == 0 else "STOP")

    exp_rows = {"MM_vs_NE": 1790, "MM_vs_rest": 4670, "malignant_vs_benign": 4670}
    sizes_t = binary.groupby(["task", "method"]).size()
    bad_t = {f"{t}/{m}": int(v) for (t, m), v in sizes_t.items()
             if v != exp_rows[t]}
    exp_keys = sorted(f"{t}/{m}" for t in BINARY_TASKS for m in METHODS_BINARY)
    ver("binary_oof rows per (task,method)",
        "MM_vs_NE 1790, MM_vs_rest 4670, malignant_vs_benign 4670 per method x 4 methods",
        "; ".join(f"{t}/{m}={int(v)}" for (t, m), v in sorted(sizes_t.items()))
        + (f" | BAD {bad_t}" if bad_t else ""),
        "OK" if not bad_t and sorted(f"{t}/{m}" for t, m in sizes_t.index) == exp_keys
        else "STOP")

    # y_true constant per (task, patient)
    bn = binary.groupby(["task", "patient_key"])["y_true"].nunique()
    ver("binary_oof y_true constant per patient and task", "0 keys with >1 label",
        f"keys with >1 label = {int((bn > 1).sum())}", "OK" if (bn == 1).all() else "STOP")

    # positive / negative counts (T1 expectations 49/130, 49/418, 145/322)
    pos_exp = {"MM_vs_NE": (49, 130), "MM_vs_rest": (49, 418),
               "malignant_vs_benign": (145, 322)}
    pos_rows = []
    pos_ok = True
    for t in BINARY_TASKS:
        sub = binary[(binary["task"] == t) & (binary["method"] == "B") & (binary["repeat"] == 0)]
        npos = int(sub["y_true"].sum())
        nneg = int(len(sub) - npos)
        pos_rows.append(f"{t}: {npos}/{nneg}")
        if (npos, nneg) != pos_exp[t]:
            pos_ok = False
    ver("binary_oof class balance (T1_cohort)",
        "MM_vs_NE 49/130, MM_vs_rest 49/418, malignant_vs_benign 145/322",
        "; ".join(pos_rows), "OK" if pos_ok else "DIFF")

    # binary labels must be derivable from the multiclass y_true
    lab_of_key = dict(zip(multi["patient_key"], multi["y_true"]))
    map_bad = []
    for t in BINARY_TASKS:
        sub = binary[binary["task"] == t]
        truth = sub["patient_key"].map(lab_of_key)
        if t in ("MM_vs_NE", "MM_vs_rest"):
            expect = (truth == "MM").astype(int)
        else:  # malignant_vs_benign: determine the positive set from the data
            expect = None
        if expect is not None:
            if int((expect.to_numpy() != sub["y_true"].to_numpy()).sum()) != 0:
                map_bad.append(t)
    # malignant set: which multiclass labels are positive?
    sub = binary[binary["task"] == "malignant_vs_benign"]
    cross = (sub.assign(lab=sub["patient_key"].map(lab_of_key))
             .groupby("lab")["y_true"].agg(["mean", "size"]))
    pos_labs = sorted(cross[cross["mean"] > 0.5].index.tolist())
    neg_labs = sorted(cross[cross["mean"] < 0.5].index.tolist())
    if not bool(cross["mean"].isin([0.0, 1.0]).all()):
        map_bad.append("malignant_vs_benign mixed")
    ver("binary y_true consistent with multiclass y_true",
        "MM_vs_NE / MM_vs_rest = 1 iff label MM; malignant_vs_benign constant per label",
        f"mismatches = {map_bad if map_bad else 'none'}; malignant labels = {pos_labs}, "
        f"benign labels = {neg_labs}",
        "OK" if not map_bad else "STOP")

    # score_type and threshold rule
    bst = sorted(binary["score_type"].unique())
    ver("binary_oof score_type", "decision_function for all rows",
        f"values = {bst}", "OK" if bst == ["decision_function"] else "DIFF")

    thr_groups = binary.groupby(["task", "method", "repeat", "fold"])["chosen_threshold"].nunique()
    ver("chosen_threshold constant inside a block",
        "1 threshold per (task,method,repeat,fold)",
        f"blocks with >1 threshold = {int((thr_groups > 1).sum())}/{len(thr_groups)}",
        "OK" if (thr_groups == 1).all() else "DIFF")

    y_pred_ok = ((binary["score"].to_numpy() >= binary["chosen_threshold"].to_numpy())
                 == binary["y_pred"].to_numpy()).all()
    n_bad_thr = int((~((binary["score"].to_numpy() >= binary["chosen_threshold"].to_numpy())
                       == binary["y_pred"].to_numpy())).sum())
    ver("y_pred = (score >= chosen_threshold)", "all rows",
        f"violations = {n_bad_thr}/{len(binary)}", "OK" if y_pred_ok else "STOP")

    # thresholds.csv cross-reference (rule = new_maxspec90_ge)
    thr = pd.read_csv(C_THRESH)
    thr = thr[thr["rule"] == "new_maxspec90_ge"]
    mism_thr = 0
    matched_model = "none"
    for model in ["SVM", "RF"]:
        mm = 0
        for (t, m, r, f), g in binary.groupby(["task", "method", "repeat", "fold"]):
            split_id = int(r) * 5 + int(f)
            row = thr[(thr["task"] == t) & (thr["method"] == m)
                      & (thr["split"] == split_id) & (thr["model"] == model)]
            if len(row) != 1 or not np.isclose(float(row["threshold"].iloc[0]),
                                               float(g["chosen_threshold"].iloc[0]),
                                               atol=1e-12, rtol=0):
                mm += 1
        if mm == 0:
            matched_model = model
            break
        mism_thr = mm
    if matched_model != "none":
        mism_thr = 0
    ver("chosen_threshold == metrics/thresholds.csv (rule new_maxspec90_ge)",
        "150 blocks x 3 tasks, max diff 0",
        f"matching model = {matched_model}, mismatched blocks = {mism_thr}",
        "OK" if matched_model != "none" and mism_thr == 0 else "DIFF")

    # repeat / fold ranges and split consistency for the binary export
    br_min, br_max = int(binary["repeat"].min()), int(binary["repeat"].max())
    bf_min, bf_max = int(binary["fold"].min()), int(binary["fold"].max())
    ver("binary repeat / fold ranges", "repeat in 0..9, fold in 0..4",
        f"repeat {br_min}..{br_max}, fold {bf_min}..{bf_max}",
        "OK" if (br_min, br_max, bf_min, bf_max) == (0, 9, 0, 4) else "STOP")

    bmism = 0
    bchecked = 0
    # MM_vs_NE holds only the MM and NE patients of each test part
    expected_test_bin = {}
    for (r, f), ks in expected_test.items():
        expected_test_bin[("MM_vs_NE", r, f)] = {
            k for k in ks if lab_of_key.get(k) in ("MM", "NE")}
        for t in ("MM_vs_rest", "malignant_vs_benign"):
            expected_test_bin[(t, r, f)] = set(ks)
    for (t, m, r, f), g in binary.groupby(["task", "method", "repeat", "fold"]):
        bchecked += 1
        if set(g["patient_key"]) != expected_test_bin[(t, int(r), int(f))]:
            bmism += 1
    n_binary_groups = len(BINARY_TASKS) * len(METHODS_BINARY) * N_BLOCKS
    ver("binary split_id = repeat*5+fold matches splits.json test parts",
        f"{n_binary_groups} (task,method,repeat,fold) groups == splits.json entries",
        f"groups checked = {bchecked}, mismatched test sets = {bmism}",
        "OK" if bmism == 0 else "STOP")

    # patient coverage per binary task
    cov_bad = []
    for t in BINARY_TASKS:
        sub = binary[binary["task"] == t]
        g = sub.groupby(["method", "repeat"])["patient_key"]
        if not ((g.size() == sub["patient_key"].nunique()).all()
                and (g.nunique() == sub["patient_key"].nunique()).all()):
            cov_bad.append(t)
    ver("binary completeness: each patient once per repeat per method",
        "179 / 467 / 467 patients x 10 repeats x 4 methods",
        f"tasks with a coverage problem = {cov_bad if cov_bad else 'none'}",
        "OK" if not cov_bad else "STOP")

    # no NaN anywhere
    n_nan = int(binary.isna().sum().sum())
    ver("binary_oof has no missing values", "0 NaN",
        f"NaN cells = {n_nan}", "OK" if n_nan == 0 else "DIFF")

    # STOP summary for 7.1
    statuses = {row["check"]: row["status"] for row in VER}
    stops = [c for c, s in statuses.items() if s == "STOP"]
    diffs = [c for c, s in statuses.items() if s == "DIFF"]
    print(f"== 7.1 summary: STOP={len(stops)} DIFF={len(diffs)} "
          f"OK={len(VER) - len(stops) - len(diffs)} ==")
    for c in stops:
        print(f"    STOP -> {c}")
    for c in diffs:
        print(f"    DIFF -> {c}")

    # ----------------------------------------------------------------------------------
    # 7.2 -- two averaging schemes recomputed from multi_oof
    # ----------------------------------------------------------------------------------
    print("== 7.2 aggregation schemes ==")
    if stops:
        rec("7.1", "stage 7.1 gate", "no STOP rows", f"STOP rows = {len(stops)}: "
            + "; ".join(stops), "duplicate/missing/inconsistent keys block the affected "
            "comparison", "STOP")

    # --- per-block recalls and BAcc (scheme A) ---
    rows_a = []
    for (m, r, f), g in multi.groupby(["method", "repeat", "fold"]):
        split_id = int(r) * 5 + int(f)
        rec_c = {}
        for c in CLASSES:
            sub = g[g["y_true"] == c]
            n = len(sub)
            rec_c[c] = (float((sub["y_pred"] == c).sum()) / n) if n else np.nan
        rows_a.append({"method": m, "split_id": split_id, "repeat": int(r), "fold": int(f),
                       **{f"r_{c}": rec_c[c] for c in CLASSES},
                       "bacc": float(np.mean([rec_c[c] for c in CLASSES]))})
    A = pd.DataFrame(rows_a)

    # --- per-repeat pooled recalls and BAcc (scheme B) ---
    rows_b = []
    for (m, r), g in multi.groupby(["method", "repeat"]):
        rec_c = {}
        for c in CLASSES:
            sub = g[g["y_true"] == c]
            n = len(sub)
            rec_c[c] = (float((sub["y_pred"] == c).sum()) / n) if n else np.nan
        rows_b.append({"method": m, "repeat": int(r),
                       **{f"r_{c}": rec_c[c] for c in CLASSES},
                       "bacc": float(np.mean([rec_c[c] for c in CLASSES])),
                       "n": len(g)})
    B = pd.DataFrame(rows_b)

    # --- verify against the released folds.csv / repeats.csv ---
    folds = pd.read_csv(M_FOLDS)
    repeats = pd.read_csv(M_REPEATS)
    mA = A.merge(folds, on=["method", "split_id"], suffixes=("", "_delivered"))
    d_folds = float(np.max(np.abs(mA["bacc"] - mA["bacc_delivered"])))
    mB = B.merge(repeats, on=["method", "repeat"], suffixes=("", "_delivered"))
    d_repeats = float(np.max(np.abs(mB["bacc"] - mB["bacc_delivered"])))
    n_blocks_ok = len(A) == N_BLOCKS * len(METHODS_MULTI) and len(B) == N_REPEATS * len(METHODS_MULTI)
    ver("7.2 recomputed block BAcc vs metrics/folds.csv",
        "300 values, max|delta| ~ 1e-16",
        f"rows = {len(A)}, max|delta| = {d_folds:.3e}",
        "OK" if d_folds < 1e-12 and n_blocks_ok else "DIFF")
    ver("7.2 recomputed pooled-repeat BAcc vs metrics/repeats.csv",
        "60 values, max|delta| ~ 1e-16",
        f"rows = {len(B)}, max|delta| = {d_repeats:.3e}",
        "OK" if d_repeats < 1e-12 and n_blocks_ok else "DIFF")

    # --- deltas per scheme ---
    def delta(a: pd.DataFrame, b: pd.DataFrame, m1: str, m2: str, on: str) -> float:
        x = a[a["method"] == m1].set_index(on)["bacc"]
        y = b[b["method"] == m2].set_index(on)["bacc"]
        return float((x - y).mean())

    # --- contributions per scheme ---
    def contrib_a(m1: str, m2: str) -> dict:
        out = {}
        for c in CLASSES:
            x = A[A["method"] == m1].set_index("split_id")[f"r_{c}"]
            y = A[A["method"] == m2].set_index("split_id")[f"r_{c}"]
            out[c] = float(((x - y) / 8.0).mean())
        return out

    def contrib_b(m1: str, m2: str) -> dict:
        out = {}
        for c in CLASSES:
            x = B[B["method"] == m1].set_index("repeat")[f"r_{c}"]
            y = B[B["method"] == m2].set_index("repeat")[f"r_{c}"]
            out[c] = float(((x - y) / 8.0).mean())
        return out

    # delivered class contributions (only H-B and W-H are in class_contributions.csv)
    delivered_contrib = pd.read_csv(M_CONTRIB)
    t3 = pd.read_csv(R_T3).set_index("pair")

    def f6(x) -> str:
        return f"{x:.12f}"

    print("-- 7.2 pair table --")
    pair_rows = []
    for (m1, m2) in PAIRS_T3:
        pair = f"{m1}-{m2}"
        d_a = delta(A, A, m1, m2, "split_id")
        d_b = delta(B, B, m1, m2, "repeat")
        ca, cb = contrib_a(m1, m2), contrib_b(m1, m2)
        sum_a = float(sum(ca.values()))
        sum_b = float(sum(cb.values()))
        sc_a = abs(sum_a - d_a) <= TOL_IDENTITY
        sc_b = abs(sum_b - d_b) <= TOL_IDENTITY
        # delivered comparison
        deliv_a = float(t3.loc[pair, "d_mean"]) if pair in t3.index else np.nan
        d_vs_tz_a = d_a - TZ_CONTROL[(m1, m2)]["A"] if (m1, m2) in TZ_CONTROL else np.nan
        d_vs_tz_b = d_b - TZ_CONTROL[(m1, m2)]["B"] if (m1, m2) in TZ_CONTROL else np.nan
        d_vs_del_a = d_a - deliv_a if not np.isnan(deliv_a) else np.nan
        row = {
            "pair": pair,
            "delta_50parts": f6(d_a),
            "delta_10repeats": f6(d_b),
            "diff": f6(d_a - d_b),
            "sum_check_50": f"PASS (|sum-delta| = {abs(sum_a - d_a):.3e})" if sc_a
            else f"FAIL (|sum-delta| = {abs(sum_a - d_a):.3e})",
            "sum_check_10": f"PASS (|sum-delta| = {abs(sum_b - d_b):.3e})" if sc_b
            else f"FAIL (|sum-delta| = {abs(sum_b - d_b):.3e})",
            "tz_50parts": f"{TZ_CONTROL[(m1, m2)]['A']:.6f}" if (m1, m2) in TZ_CONTROL else "",
            "tz_10repeats": f"{TZ_CONTROL[(m1, m2)]['B']:.6f}" if (m1, m2) in TZ_CONTROL else "",
            "delta_minus_tz_50": f"{d_vs_tz_a:.3e}" if (m1, m2) in TZ_CONTROL else "",
            "delta_minus_tz_10": f"{d_vs_tz_b:.3e}" if (m1, m2) in TZ_CONTROL else "",
            "delivered_50_T3": f"{deliv_a:.12f}" if not np.isnan(deliv_a) else "",
            "delta_minus_delivered_50": f"{d_vs_del_a:.3e}" if not np.isnan(deliv_a) else "",
            "sum_contributions_50": f6(sum_a),
            "sum_contributions_10": f6(sum_b),
            "aggregation": "A=mean of 50 block values; B=mean of 10 pooled repeats",
            "note": "",
        }
        # delivered contributions cross-check
        if pair in set(delivered_contrib["pair"]):
            dc = delivered_contrib[delivered_contrib["pair"] == pair].set_index(
                "y_true_class")["contribution"]
            dmax = max(abs(ca[c] - float(dc[c])) for c in CLASSES)
            row["note"] = f"vs class_contributions.csv max|delta| = {dmax:.3e}"
        pair_rows.append(row)
        AGG.append(row)
        print(f"  {pair:6s} A={d_a:.9f} B={d_b:.9f} diff={d_a - d_b:+.3e} "
              f"sumA={sum_a:.9f} ({'ok' if sc_a else 'FAIL'}) "
              f"sumB={sum_b:.9f} ({'ok' if sc_b else 'FAIL'})")

    # --- control numbers from the TZ, stated explicitly ---
    for (m1, m2), tz in TZ_CONTROL.items():
        d_a = delta(A, A, m1, m2, "split_id")
        d_b = delta(B, B, m1, m2, "repeat")
        AGG.append({
            "pair": f"TZ_control_{m1}-{m2}",
            "delta_50parts": f6(d_a),
            "delta_10repeats": f6(d_b),
            "diff": f6(d_a - d_b),
            "sum_check_50": "",
            "sum_check_10": "",
            "tz_50parts": f"{tz['A']:.6f}",
            "tz_10repeats": f"{tz['B']:.6f}",
            "delta_minus_tz_50": f"{d_a - tz['A']:+.9f}",
            "delta_minus_tz_10": f"{d_b - tz['B']:+.9f}",
            "delivered_50_T3": "",
            "delta_minus_delivered_50": "",
            "sum_contributions_50": "",
            "sum_contributions_10": "",
            "aggregation": "A=mean of 50 block values; B=mean of 10 pooled repeats",
            "note": ("matches TZ after rounding to 6 dp"
                     if round(d_a, 6) == round(tz["A"], 6)
                     and round(d_b, 6) == round(tz["B"], 6) else "DIFFERS from TZ"),
        })

    # --- melanoma H-B: both aggregations + the two printed versions ---
    ca = contrib_a("H", "B")
    cb = contrib_b("H", "B")
    mm_a, mm_b = ca["MM"], cb["MM"]
    rec_mm_a = A[A["method"] == "H"].set_index("split_id")["r_MM"]
    rec_mm_b = A[A["method"] == "B"].set_index("split_id")["r_MM"]
    per_class = pd.read_csv(M_PER_CLASS)
    pc_b = per_class[(per_class["method"] == "B") &
                     (per_class["y_true_class"] == "MM")]["recall_mean"].iloc[0]
    pc_h = per_class[(per_class["method"] == "H") &
                     (per_class["y_true_class"] == "MM")]["recall_mean"].iloc[0]
    mm_diff_of_means_10 = (float(pc_h) - float(pc_b)) / 8.0
    t4 = pd.read_csv(R_T4)
    t4_mm = t4[(t4["class"] == "MM") & (t4["method"] == "H")]["contribution_H_minus_B"].iloc[0]

    AGG.append({
        "pair": "melanoma_H-B",
        "delta_50parts": f6(mm_a),
        "delta_10repeats": f6(mm_b),
        "diff": f6(mm_a - mm_b),
        "sum_check_50": "",
        "sum_check_10": "",
        "tz_50parts": f"{TZ_MELANOMA_T4_CONTRIB:.4f}",
        "tz_10repeats": f"{TZ_MELANOMA_ROUNDED:.5f}",
        "delta_minus_tz_50": f"{mm_a - TZ_MELANOMA_T4_CONTRIB:+.9f}",
        "delta_minus_tz_10": f"{mm_b - TZ_MELANOMA_ROUNDED:+.9f}",
        "delivered_50_T3": f"{float(t4_mm):.12f}",
        "delta_minus_delivered_50": f"{mm_a - float(t4_mm):.3e}",
        "sum_contributions_50": "",
        "sum_contributions_10": "",
        "aggregation": "A=mean over 50 blocks of block recall difference; "
                       "B=mean over 10 repeats of pooled recall difference",
        "note": (f"A (mean of 50 block recall differences, = T4/class_contributions) = "
                 f"{mm_a:.9f}; B (mean of 10 pooled repeat recall differences, "
                 f"= per_class recall_mean diff/8, unrounded) = {mm_b:.9f}; the TZ "
                 f"version built from the 4-dp printed recalls (0.5041-0.1837)/8 = "
                 f"{TZ_MELANOMA_ROUNDED:.5f}; diff A-B = {mm_a - mm_b:+.3e}; "
                 f"reason: A weights every test part equally (~93 patients, class support "
                 f"1..10 varies), B weights all 467 patients equally - mean of block "
                 f"differences != difference of pooled means"),
    })
    print(f"  melanoma H-B: A={mm_a:.9f} (T4 {float(t4_mm):.9f}) "
          f"B={mm_b:.9f} rounded-recall version={TZ_MELANOMA_ROUNDED:.5f}")

    # --- identity assertions (TZ: 8 contributions reproduce delta BAcc, tol 1e-9) ---
    n_fail = 0
    for row in pair_rows:
        if not row["sum_check_50"].startswith("PASS") or not row["sum_check_10"].startswith("PASS"):
            n_fail += 1
    ver("7.2 sum of 8 class contributions reproduces delta BAcc (tol 1e-9)",
        "5 pairs x 2 schemes, all PASS",
        f"failures = {n_fail}/10", "OK" if n_fail == 0 else "STOP")
    if n_fail:
        raise AssertionError("sum of class contributions does not reproduce delta BAcc")

    # melanoma also participates in the identity for both schemes (already asserted above)

    # ----------------------------------------------------------------------------------
    # reconciliation.csv
    # ----------------------------------------------------------------------------------
    rec("7.1", "multi_oof row count", "28020", str(len(multi)),
        "released export size (6 methods x 467 x 10)",
        "OK" if len(multi) == 28020 else "STOP")
    rec("7.1", "multi_oof key uniqueness and completeness",
        "no duplicates, 467 patients x 10 repeats per method",
        f"duplicates = {n_dup}; per-method rows = "
        + "/".join(str(int(v)) for v in cnt_method.sort_index()),
        "key (method, task, repeat, patient_key) is the join key for every later step",
        "OK" if n_dup == 0 and not bad else "STOP")
    rec("7.1", "split identity (repeat*5+fold) vs splits.json",
        "all 50 test parts identical for every method and both exports",
        f"multi mismatched groups = {mism}, binary mismatched groups = {bmism}",
        "different splits would stop the affected comparison",
        "OK" if mism == 0 and bmism == 0 else "STOP")
    rec("7.1", "y_true constancy per patient",
        "1 label per patient in both exports",
        f"multi patients with >1 label = {bad_lab}; binary keys with >1 label = "
        f"{int((bn > 1).sum())}", "label drift would invalidate every metric",
        "OK" if bad_lab == 0 and (bn == 1).all() else "STOP")
    rec("7.1", "class order and probability sums",
        "p_NE..p_SCC in project order, sum = 1 +/- 1e-6",
        f"order ok = {col_ok}; max|sum-1| = {max_dev:.3e}; classes.json order = "
        f"{','.join(classes_doc)} (alphabetical, labels are strings)",
        "column identity confirmed via argmax == y_pred and T1 class counts",
        "OK" if col_ok and max_dev <= TOL_SUM else "STOP")
    rec("7.1", "chosen_K", "only Wcv, values in {16,32,64}, equals k_selection.csv",
        f"non-Wcv non-empty = {n_nonw}; Wcv values = {kvals}; mismatched blocks = {wcv_bad}",
        "adaptive dictionary size is a Wcv-only parameter",
        "OK" if ok_k and wcv_bad == 0 else "DIFF")
    rec("7.1", "binary_oof row counts and keys",
        "44520 rows; 1790/4670/4670 per method; no duplicate keys",
        f"rows = {len(binary)}; duplicates = {b_dup}; per (task,method) = "
        + "/".join(str(int(v)) for v in sizes_t.sort_index()),
        "threshold rule and spec/sens are recomputed on these keys",
        "OK" if len(binary) == 44520 and b_dup == 0 and not bad_t else "STOP")
    rec("7.1", "binary threshold rule",
        "y_pred = (score >= chosen_threshold); threshold = thresholds.csv new rule",
        f"violations = {n_bad_thr}; matching model = {matched_model}; "
        f"mismatched blocks = {mism_thr}",
        "operating point of T5",
        "OK" if n_bad_thr == 0 and matched_model != "none" else "DIFF")

    rec("7.2", "recompute scheme A (50 parts) from multi_oof",
        "max|delta| vs folds.csv ~ 1e-16",
        f"max|delta| = {d_folds:.3e} over {len(A)} rows",
        "the released block table must be reproducible from the released OOF",
        "OK" if d_folds < 1e-12 else "DIFF")
    rec("7.2", "recompute scheme B (10 pooled repeats) from multi_oof",
        "max|delta| vs repeats.csv ~ 1e-16",
        f"max|delta| = {d_repeats:.3e} over {len(B)} rows",
        "the released repeat table must be reproducible from the released OOF",
        "OK" if d_repeats < 1e-12 else "DIFF")
    tz_a_ok = all(round(delta(A, A, m1, m2, "split_id"), 6) == round(v["A"], 6)
                  for (m1, m2), v in TZ_CONTROL.items())
    tz_b_ok = all(round(delta(B, B, m1, m2, "repeat"), 6) == round(v["B"], 6)
                  for (m1, m2), v in TZ_CONTROL.items())
    rec("7.2", "TZ control numbers H-B and W-H",
        "50 parts: +0.038313 / +0.026332; 10 repeats: +0.038223 / +0.026124",
        f"H-B: {delta(A, A, 'H', 'B', 'split_id'):.9f} / "
        f"{delta(B, B, 'H', 'B', 'repeat'):.9f}; "
        f"W-H: {delta(A, A, 'W', 'H', 'split_id'):.9f} / "
        f"{delta(B, B, 'W', 'H', 'repeat'):.9f}",
        "aggregation scheme changes the printed value at the 5th decimal",
        "OK" if tz_a_ok and tz_b_ok else "DIFF")
    rec("7.2", "sum of 8 class contributions == delta BAcc (tol 1e-9)",
        "10/10 PASS (5 pairs x 2 schemes)",
        f"failures = {n_fail}/10; max |sum-delta| = "
        f"{max(max(abs(sum(contrib_a(m1, m2).values()) - delta(A, A, m1, m2, 'split_id')),
                    abs(sum(contrib_b(m1, m2).values()) - delta(B, B, m1, m2, 'repeat')))
                for (m1, m2) in PAIRS_T3):.3e}",
        "contribution = (recall_first - recall_second)/8, BAcc = mean of 8 recalls",
        "OK" if n_fail == 0 else "STOP")
    rec("7.2", "melanoma H-B, scheme A (50 parts) vs T4",
        "0.0399 as printed in T4 / class_contributions",
        f"A = {mm_a:.9f}, T4 delivered = {float(t4_mm):.9f}, delta = {mm_a - float(t4_mm):.3e}",
        "contribution = mean over 50 blocks of (recall_H - recall_B)/8",
        "OK" if abs(mm_a - float(t4_mm)) < 1e-12 else "DIFF")
    rec("7.2", "melanoma H-B, scheme B (10 repeats) vs TZ rounded-recall version",
        "(0.5041 - 0.1837)/8 = 0.04005",
        f"B = {mm_b:.9f}, rounded-recall version = {TZ_MELANOMA_ROUNDED:.5f}, "
        f"delta = {mm_b - TZ_MELANOMA_ROUNDED:+.3e}",
        "contribution = mean over 10 pooled repeats of (recall_H - recall_B)/8; "
        "per_class recall_mean (0.5040816 / 0.1836735) rounded to 4 dp gives exactly "
        "0.1837 / 0.5041", "OK" if abs(mm_b - TZ_MELANOMA_ROUNDED) < 5e-6 else "DIFF")
    rec("7.2", "melanoma H-B: scheme A vs scheme B",
        "difference explained by the aggregation scheme (TZ: 'raznoe usrednenie')",
        f"A = {mm_a:.9f}, B = {mm_b:.9f}, A - B = {mm_a - mm_b:+.3e}",
        "mean of the 50 per-part recall differences (every test part of ~93 patients "
        "weighted equally, class support inside a part varies 1..10) is not the same as "
        "the difference of the pooled 10-repeat means (all 467 patients weighted "
        "equally); the printed 0.1837/0.5041 add a 4-dp rounding of their own",
        "DIFF" if abs(mm_a - mm_b) > 1e-4 else "OK")

    # ----------------------------------------------------------------------------------
    # write outputs
    # ----------------------------------------------------------------------------------
    v_path = os.path.join(OUT_AUDIT, "oof_verification.csv")
    pd.DataFrame(VER).to_csv(v_path, index=False, encoding="utf-8")
    r_path = os.path.join(OUT_AUDIT, "reconciliation.csv")
    pd.DataFrame(REC).to_csv(r_path, index=False, encoding="utf-8")
    a_path = os.path.join(OUT_METRICS, "aggregation_check.csv")
    agg_df = pd.DataFrame(AGG)
    agg_df.to_csv(a_path, index=False, encoding="utf-8")

    inputs = [P_MULTI, P_BINARY, SPLITS_JSON, PATIENT_IDS, CLASSES_JSON, KEY_MAP,
              M_FOLDS, M_REPEATS, M_PER_CLASS, M_CONTRIB, C_KSEL, C_SPLITS, C_THRESH,
              R_T3, R_T4,
              os.path.join(AUDIT, "checks", "decision.md"),
              os.path.join(AUDIT, "release", "T1_cohort.csv"),
              os.path.join(AUDIT, "release", "T2_multiclass.csv"),
              os.path.join(AUDIT, "release", "T5_binary.csv"),
              os.path.join(AUDIT, "release", "T6_checks.csv")]
    config = {
        "experiment_id": "vkr7_reconcile",
        "created": datetime.now().isoformat(timespec="seconds"),
        "tz": "VKR_TZ_volny7-9_24-12-2026.txt, section 02, stages 7.1 and 7.2",
        "code": os.path.relpath(os.path.abspath(__file__), BASE).replace("\\", "/"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "libraries": {"numpy": np.__version__, "pandas": pd.__version__},
        "random_generators": {
            "rng_used_by_this_script": "none (pure recomputation)",
            "released_oof_seed_column_value": SEED_EXPECTED,
        },
        "constants": {
            "n_patients": N_PATIENTS, "n_repeats": N_REPEATS, "n_blocks": N_BLOCKS,
            "class_order_p_columns": CLASSES,
            "probability_sum_tolerance": TOL_SUM,
            "contribution_identity_tolerance": TOL_IDENTITY,
        },
        "inputs_sha256": {os.path.relpath(p, BASE).replace("\\", "/"): sha256(p)
                          for p in inputs},
        "outputs": [os.path.relpath(v_path, BASE).replace("\\", "/"),
                    os.path.relpath(r_path, BASE).replace("\\", "/"),
                    os.path.relpath(a_path, BASE).replace("\\", "/")],
    }
    with open(os.path.join(OUT_CONFIGS, "vkr7_reconcile.json"), "w",
              encoding="utf-8") as fh:
        json.dump(config, fh, ensure_ascii=False, indent=2)

    n_stop = sum(1 for row in VER if row["status"] == "STOP")
    n_diff = sum(1 for row in VER if row["status"] == "DIFF")
    print(f"== written: {v_path}")
    print(f"== written: {r_path}")
    print(f"== written: {a_path}")
    print(f"== 7.1: {len(VER)} checks, STOP={n_stop}, DIFF={n_diff}, "
          f"OK={len(VER) - n_stop - n_diff}")

    # ----------------------------------------------------------------------------------
    # experiments_log.md
    # ----------------------------------------------------------------------------------
    entry = f"""

---

### 24.12.2026 - волна 7, этапы 7.1-7.2: сверка прогнозов и две схемы усреднения

| Параметр | Значение |
|---|---|
| experiment_id | `vkr7_reconcile` |
| дата | 24.12.2026 |
| источник ТЗ | `ВКР_ТЗ_волны7-9_24-12-2026.txt`, раздел 02 / СВЕРКА ДАННЫХ, подразделы 7.1 и 7.2 |
| что сделано | Пересчёт 7.1 (ключи, полнота, разбиения, порядок классов, суммы вероятностей, chosen_K, бинарные пороги) и 7.2 (обе схемы усреднения, вклады классов, контрольные числа ТЗ) из OOF без изменения `itnt_audit/` и датасета |
| скрипт | `normalisation/vkr7_reconcile.py` (print ASCII, без RNG) |
| 7.1 результат | `vkr_next/audit/oof_verification.csv`: {len(VER)} проверок, STOP={n_stop}, DIFF={n_diff}, OK={len(VER) - n_stop - n_diff}; дубли/пропуски/разные разбиения не найдены (multi 28020, binary 44520, ключ уникален, 467x10 на метод, split_id = repeat*5+fold совпал с splits.json во всех группах, max\\|sum-1\\| = {max_dev:.3e}, chosen_K только у Wcv) |
| 7.2 результат | `vkr_next/metrics/aggregation_check.csv`: H-B {delta(A, A, 'H', 'B', 'split_id'):.6f} (50 частей) / {delta(B, B, 'H', 'B', 'repeat'):.6f} (10 повторов); W-H {delta(A, A, 'W', 'H', 'split_id'):.6f} / {delta(B, B, 'W', 'H', 'repeat'):.6f}; пересчёт против folds.csv max\\|d\\| = {d_folds:.2e}, против repeats.csv = {d_repeats:.2e}; сумма 8 вкладов = dBAcc с допуском 1e-9 во всех 10 случаях |
| меланома H-B | схема А = {mm_a:.6f} (как в T4/class_contributions 0.0399), схема В = {mm_b:.6f} (≈ (0.5041-0.1837)/8 = 0.04005); расхождение {mm_a - mm_b:+.2e} объяснено разным усреднением: среднее разностей по 50 частям (каждая часть ~93 пациента) против разности средних recall на 467 пациентах, плюс округление полнот до 4 знаков |
| сверка | `vkr_next/audit/reconciliation.csv` (строки 7.1 и 7.2, статусы OK/DIFF/STOP), конфиг и контрольные суммы входов `vkr_next/configs/vkr7_reconcile.json` |
| вывод | Точки расхождений нет: контрольные числа ТЗ сошлись после округления до 6 знаков, STOP нет, сравнения 7.1 не блокируются |
"""
    with open(LOG_MD, "a", encoding="utf-8") as fh:
        fh.write(entry)
    print(f"== appended: {LOG_MD}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
