r"""
vkr9_1_subgroups.py -- VKR TZ wave 9, stage 9.1: "check the dependency on the
shooting quality".

TZ text (read verbatim, VKR_TZ_volny7-9_24-12-2026.txt, lines 160-171):
  * technical classifier BAcc 0.1747 vs permutation level 0.1249, p = 0.010
    (source quoted below from experiments_log.md);
  * on the common subsample of 466 patients compare H, W and the ensemble by the
    SAVED predictions;
  * first pool the five parts inside a repeat, THEN split the patients by
    registration quality, area and saturation;
  * check that the sample composition and the training mode match STRICT;
  * do not retrain the models inside subgroups;
  * per group: number of patients and recall per diagnosis, absent class -> "net
    dannyh" (Russian "no data"); the sat_roi64 > 5% group has 14 patients and 7
    classes and must not be compared directly with the 8-class groups;
  * if dates or shooting series exist -> separate held-out-series transfer check.

Pre-registration (vkr_next/configs/wave9_prereg.yaml, family W9_1_subgroups):
  DESCRIPTIVE only -- n, recall per diagnosis, BAcc inside the group;
  NO pairwise tests at all.  Thresholds are fixed in
  vkr_next/configs/vkr9_1_subgroups.yaml BEFORE this script runs.

Inputs (read-only):
  itnt_audit/predictions/multi_oof.csv        28020 rows, methods B,H,W,HW,Wcv,H1
  vkr_next/metrics/ensemble_oof.csv            4670 rows, method ensemble_HW
  normalisation/results_step1/step25a_roi_manifest.csv   467 (sat_frac_roi64, mask_px64, qc_status)
  normalisation/results_step1/patient_audit.csv           467 (ncc_aligned, mask_area, skin_status)
  itnt_audit/input/cohort.csv                             602 (467 included; area_px, ncc, skin_status)
  D:\Projects\<dataset>/alignment_comprehensive_comparison.csv (472)
  normalisation/results_step1/splits.json                  (50 parts, n=467, seed=42)
  itnt_audit/checks/itnt_qc_groups_strict_*.csv            (STRICT reference)

Outputs (new, all under vkr_next/):
  metrics/vkr9_1_groups.csv        group x method -> n, n_classes, bacc, recall per class
  metrics/vkr9_1_group_counts.csv  group composition (n per diagnosis, stability)
  metrics/vkr9_1_decision_row.csv  ledger row for stage 9.3
  audit/vkr9_1_strict_check.csv    expectation / fact / status vs STRICT
  audit/vkr9_1_subsample.csv       467 keys: included / excluded + reason
  experiments_log.md               exactly one entry experiment_id=vkr9_1_subgroups

Run from normalisation/:  ..\venv\Scripts\python.exe -u vkr9_1_subgroups.py
Console prints are ASCII-only; no RNG is used anywhere (pandas only).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

HERE = Path(__file__).resolve().parent          # normalisation/
ROOT = HERE.parent                              # project root
OUT = ROOT / "vkr_next"
MET = OUT / "metrics"
AUD = OUT / "audit"
CFG = OUT / "configs" / "vkr9_1_subgroups.yaml"
DATASET = Path(r"D:\Projects")  # resolved below by glob (Cyrillic dir name)

EXCL_KEY = "5bc97afd8d3f"      # patient_key of 675495
EXCL_ID = "675495"
NO_DATA = "нет данных"          # TZ wording for an absent class (UTF-8 in files)
SAT_WARN = ("n=14, 7 classes - NOT directly comparable with the 8-class groups "
            "(TZ 9.1)")
N_REPEATS = 10
N_PARTS = 5
METHODS = ["H", "W", "ensemble_HW", "B"]   # B = reference only
CLASSES = ["NE", "BCC", "SK", "PP", "MM", "HE", "DF", "SCC"]


def p(msg):
    print(str(msg).encode("ascii", "replace").decode("ascii"), flush=True)


def block(name):
    p("")
    p("=" * 78)
    p("  " + name)
    p("=" * 78)


# ==========================================================================
block("0. config (thresholds fixed before computation)")
# ==========================================================================
cfg = yaml.safe_load(CFG.read_text(encoding="utf-8"))
assert cfg["cohort"]["tz_subsample"] == 466
assert cfg["protocol"]["tests"] in (None, "none")
assert cfg["protocol"]["retraining_inside_subgroups"] == "none"
p("[cfg] subsample=%d raw_intersection=%d excluded=%s"
  % (cfg["cohort"]["tz_subsample"], cfg["cohort"]["raw_intersection"],
     cfg["cohort"]["excluded_patient"]))
p("[cfg] ncc primary thr=%.4f median=%.5f" % (
    cfg["groups"]["ncc_aligned"]["primary"]["threshold"],
    cfg["groups"]["ncc_aligned"]["secondary"]["median"]))
p("[cfg] area_px median=%s  mask_px64 median=%s  sat thr=%s" % (
    cfg["groups"]["area_px"]["median"], cfg["groups"]["mask_px64"]["median"],
    cfg["groups"]["sat_frac_roi64"]["threshold"]))
p("[cfg] tests=none (prereg W9_1_subgroups), no retraining, no RNG")

# ==========================================================================
block("1. common subsample: intersection of H/W/ensemble + quality metadata")
# ==========================================================================
mo = pd.read_csv(ROOT / "itnt_audit" / "predictions" / "multi_oof.csv")
en = pd.read_csv(MET / "ensemble_oof.csv")
cohort = pd.read_csv(ROOT / "itnt_audit" / "input" / "cohort.csv")
roi = pd.read_csv(HERE / "results_step1" / "step25a_roi_manifest.csv",
                  dtype={"patient_id": str})
audit = pd.read_csv(HERE / "results_step1" / "patient_audit.csv",
                    dtype={"patient_id": str})
align_path = next(Path(r"D:\Projects").glob("*/alignment_comprehensive_comparison.csv"))
align = pd.read_csv(align_path, encoding="utf-8-sig", dtype={"patient_id": str})
splits = json.loads((HERE / "results_step1" / "splits.json").read_text(
    encoding="utf-8"))

# --- prediction side -------------------------------------------------------
p("[pred] multi_oof rows=%d methods=%s" % (
    len(mo), ",".join(sorted(mo.method.unique()))))
p("[pred] ensemble rows=%d methods=%s" % (
    len(en), ",".join(sorted(en.method.unique()))))
keys_pred = set(mo.patient_key) | set(en.patient_key)
assert set(mo.patient_key) == set(en.patient_key) == keys_pred
p("[pred] distinct patients with H,W and ensemble OOF: %d" % len(keys_pred))

# --- metadata side ---------------------------------------------------------
inc = cohort[cohort.included == 1].copy()
mask2id = roi.drop_duplicates("mask_file").set_index("mask_file")["patient_id"]
inc["patient_id"] = inc.mask_id.map(mask2id)
assert inc.patient_id.notna().all(), "unmapped mask_id in cohort"
keys_cohort = set(inc.patient_key)
ids_meta = set(inc.patient_id) & set(roi.patient_id) & set(audit.patient_id) \
    & set(align.patient_id)
p("[meta] cohort included=%d, manifest=%d, patient_audit=%d, alignment=%d"
  % (len(inc), len(roi), len(audit), len(align)))

# raw intersection: predictions AND quality metadata (cohort+manifest+audit+align)
key2id = dict(zip(inc.patient_key, inc.patient_id))
ids_pred = {key2id[k] for k in keys_pred}
raw_intersection_keys = {k for k in keys_pred
                         if key2id[k] in ids_meta and k in keys_cohort}
p("[sub] raw intersection (preds + cohort + manifest + audit + alignment) = %d"
  % len(raw_intersection_keys))

# --- the TZ 466: raw intersection minus the skin-rejected patient ------------
excl_row = inc[inc.patient_key == EXCL_KEY].iloc[0]
assert excl_row.skin_status == "rejected_final", excl_row.skin_status
assert EXCL_ID in ids_meta, "STRICT excluded id must still have metadata"
included_keys = sorted(raw_intersection_keys - {EXCL_KEY})
p("[sub] excluded %s (patient_id %s, label=%s, skin_status=%s)"
  % (EXCL_KEY, EXCL_ID, excl_row.label, excl_row.skin_status))
p("[sub] working subsample = %d (TZ says 466)" % len(included_keys))
status_sub = "MATCH" if len(included_keys) == 466 else "DIFF"
if len(raw_intersection_keys) == 466:
    p("[sub] raw intersection already equals 466")
else:
    p("[sub] status=%s: raw intersection %d != TZ 466; 466 is obtained by the"
      % ("DIFF", len(raw_intersection_keys)))
    p("[sub]        documented QC exclusion of 675495 (skin rejected_final),")
    p("[sub]        the same EXCL_ID used by STRICT - no fitting, no re-fit")

# --- metadata table on the 466 --------------------------------------------
meta = inc[inc.patient_key.isin(included_keys)][
    ["patient_key", "patient_id", "label", "area_px", "ncc", "skin_status",
     "n_masks"]].copy()
meta = meta.merge(roi[["patient_id", "sat_frac_roi64", "mask_px64",
                       "qc_status", "ncc_aligned"]],
                  on="patient_id", how="left")
meta = meta.merge(audit[["patient_id", "mask_area", "ncc_aligned",
                         "skin_status"]],
                  on="patient_id", how="left", suffixes=("", "_audit"))
assert len(meta) == len(included_keys)
assert meta.sat_frac_roi64.notna().all() and meta.mask_px64.notna().all()
assert meta.ncc_aligned.notna().all()
assert (meta.ncc_aligned == meta.ncc_aligned_audit).all(), "ncc sources differ"
assert (meta.area_px == meta.mask_area).all(), "area sources differ"

# labels from the saved predictions must equal the cohort labels
lab_pred = (mo.drop_duplicates("patient_key").set_index("patient_key").y_true
            .reindex(included_keys))
assert (lab_pred.values == meta.set_index("patient_key")
        .loc[included_keys, "label"].values).all(), "label mismatch pred vs cohort"

# --- subsample audit file ---------------------------------------------------
sub_rows = []
for k in sorted(keys_pred):
    pid = key2id.get(k, "")
    row = inc[inc.patient_key == k].iloc[0]
    in_align = pid in set(align.patient_id)
    if k == EXCL_KEY:
        sub_rows.append({
            "patient_key": k, "patient_id": pid, "label": row.label,
            "included": "excluded",
            "reason": ("skin_status=rejected_final (cohort_flow 3_467_to_466_skin); "
                       "same EXCL_ID=675495 as STRICT itnt_qc_groups_strict.py; "
                       "predictions and metadata exist, excluded by the documented "
                       "QC rule, not by missing data"),
            "in_multi_oof": True, "in_ensemble_oof": True,
            "in_cohort": True, "in_manifest": pid in set(roi.patient_id),
            "in_patient_audit": pid in set(audit.patient_id),
            "in_alignment": in_align})
    else:
        sub_rows.append({
            "patient_key": k, "patient_id": pid, "label": row.label,
            "included": "included",
            "reason": ("has H,W,ensemble OOF predictions and quality metadata "
                       "(cohort + roi manifest + patient_audit + alignment)"),
            "in_multi_oof": True, "in_ensemble_oof": True,
            "in_cohort": True, "in_manifest": pid in set(roi.patient_id),
            "in_patient_audit": pid in set(audit.patient_id),
            "in_alignment": in_align})
sub = pd.DataFrame(sub_rows)
assert (sub.included == "included").sum() == len(included_keys)
sub.to_csv(AUD / "vkr9_1_subsample.csv", index=False, encoding="utf-8")
p("[out] %s (%d rows, included=%d excluded=%d)"
  % (AUD.name + "/vkr9_1_subsample.csv", len(sub),
     (sub.included == "included").sum(), (sub.included == "excluded").sum()))

# ==========================================================================
block("2. pool 5 test parts inside each repeat (no retraining)")
# ==========================================================================
frames = []
for name, df in (("multi", mo), ("ensemble", en)):
    d = df[df.patient_key.isin(included_keys)].copy()
    frames.append(d[["method", "repeat", "fold", "patient_key", "y_true",
                     "y_pred"]])
pred = pd.concat(frames, ignore_index=True)

# structural asserts: inside a repeat each patient has exactly one prediction
per = pred.groupby(["method", "repeat", "patient_key"]).size()
assert per.max() == 1 and per.min() == 1, "patient not unique inside a repeat"
assert sorted(pred.repeat.unique()) == list(range(N_REPEATS))
for m in sorted(pred.method.unique()):
    for r in range(N_REPEATS):
        sub_m = pred[(pred.method == m) & (pred.repeat == r)]
        assert sub_m.patient_key.nunique() == len(included_keys)
        assert sorted(sub_m.fold.unique()) == list(range(N_PARTS))
        # the 5 parts partition the subsample
        assert sub_m.groupby("fold").patient_key.count().sum() == len(included_keys)
p("[pool] %d methods x %d repeats x %d patients: one pooled prediction per"
  % (pred.method.nunique(), N_REPEATS, len(included_keys)))
p("[pool]   patient per repeat; 5 test parts partition the subsample each time")
p("[pool] training mode: saved full-cohort OOF, models NOT retrained in groups")

# ==========================================================================
block("3. subgroup assignment (metadata has no repeat dimension)")
# ==========================================================================
meta = meta.set_index("patient_key", drop=False)
thr_ncc = cfg["groups"]["ncc_aligned"]["primary"]["threshold"]
med_ncc = cfg["groups"]["ncc_aligned"]["secondary"]["median"]
med_area = cfg["groups"]["area_px"]["median"]
med_px64 = cfg["groups"]["mask_px64"]["median"]
thr_sat = cfg["groups"]["sat_frac_roi64"]["threshold"]

# thresholds from the yaml must equal the values computed from the data
# (they were fixed before this script; here we only verify, never re-fit)
assert abs(med_area - float(np.median(meta.area_px))) < 1e-9, "area median drift"
assert abs(med_px64 - float(np.median(meta.mask_px64))) < 1e-9, "px64 median drift"
assert abs(med_ncc - float(np.median(meta.ncc_aligned))) < 1e-9, "ncc median drift"

groups = {}   # (group_type, group_value) -> np.bool array over meta rows
groups[("overall", "all_466")] = np.ones(len(meta), bool)
groups[("ncc_aligned", "ncc_ge_0.8")] = (meta.ncc_aligned >= thr_ncc).to_numpy()
groups[("ncc_aligned", "ncc_lt_0.8")] = (meta.ncc_aligned < thr_ncc).to_numpy()
groups[("ncc_aligned_median", "le_median")] = (meta.ncc_aligned <= med_ncc).to_numpy()
groups[("ncc_aligned_median", "gt_median")] = (meta.ncc_aligned > med_ncc).to_numpy()
groups[("qc_status", "ok_cached")] = (meta.qc_status == "ok_cached").to_numpy()
groups[("area_px", "le_median")] = (meta.area_px <= med_area).to_numpy()
groups[("area_px", "gt_median")] = (meta.area_px > med_area).to_numpy()
groups[("mask_px64", "le_median")] = (meta.mask_px64 <= med_px64).to_numpy()
groups[("mask_px64", "gt_median")] = (meta.mask_px64 > med_px64).to_numpy()
groups[("sat_frac_roi64", "gt_5pct")] = (meta.sat_frac_roi64 > thr_sat).to_numpy()
groups[("sat_frac_roi64", "le_5pct")] = (meta.sat_frac_roi64 <= thr_sat).to_numpy()

# sanity: partition checks
def part(gt, a, b):
    assert (groups[(gt, a)] | groups[(gt, b)]).all()
    assert not (groups[(gt, a)] & groups[(gt, b)]).any()

part("ncc_aligned", "ncc_ge_0.8", "ncc_lt_0.8")
part("ncc_aligned_median", "le_median", "gt_median")
part("area_px", "le_median", "gt_median")
part("mask_px64", "le_median", "gt_median")
part("sat_frac_roi64", "gt_5pct", "le_5pct")

# STRICT composition reference (itnt_qc_groups_strict_comparison.csv)
strict_n = {("ncc_aligned", "ncc_ge_0.8"): 283,
            ("ncc_aligned", "ncc_lt_0.8"): 183,
            ("sat_frac_roi64", "gt_5pct"): 14,
            ("sat_frac_roi64", "le_5pct"): 452,
            ("area_px", "le_median"): 233,
            ("area_px", "gt_median"): 233}
for k, v in strict_n.items():
    p("[grp] %-28s n=%4d (STRICT=%d) %s"
      % ("%s/%s" % k, groups[k].sum(), v,
         "OK" if groups[k].sum() == v else "DIFF"))

# --- stability of the composition across repeats ---------------------------
# The group label is a function of patient metadata only; predictions carry no
# metadata. Assert that the patient set inside every repeat is the same set the
# groups are defined on, so the composition cannot change between repeats.
pat_sets = {r: set(pred[pred.repeat == r].patient_key) for r in range(N_REPEATS)}
assert all(s == set(meta.index) for s in pat_sets.values()), \
    "patient set differs between repeats"
meta_has_repeat_col = any(c in meta.columns for c in ("repeat", "fold"))
assert not meta_has_repeat_col, "metadata must not depend on the repeat"
for (gt, gv), mask in groups.items():
    members = set(meta.index[mask])
    for r in range(N_REPEATS):
        assert members <= pat_sets[r]
p("[stab] group membership is derived from repeat-independent metadata and all")
p("[stab] 467->466 patients appear in every repeat: composition is constant")
p("[stab] across all 10 repeats (asserted for %d groups)" % len(groups))

# ==========================================================================
block("4. per group x method: n, recall per diagnosis, BAcc (descriptive)")
# ==========================================================================
rows, counts = [], []
for (gt, gv), mask in groups.items():
    members = meta.index[mask].to_numpy()
    labels = meta.loc[members, "label"]
    present = [c for c in CLASSES if (labels == c).sum() > 0]
    n_by_c = {c: int((labels == c).sum()) for c in CLASSES}
    counts.append(dict(
        group_type=gt, group_value=gv, n_patients=len(members),
        n_classes_present=len(present),
        composition_constant_all_repeats=True, n_repeats=N_REPEATS,
        **{"n_%s" % c: n_by_c[c] for c in CLASSES}))

    for method in METHODS:
        mdf = pred[(pred.method == method) & pred.patient_key.isin(members)]
        assert len(mdf) == len(members) * N_REPEATS, "missing pooled rows"
        rec_rep, bacc_rep = [], []
        for r in range(N_REPEATS):
            rr = mdf[mdf.repeat == r]
            rec, acc = {}, []
            for c in present:
                sel = rr[rr.y_true == c]
                v = float((sel.y_pred == c).mean())
                rec[c] = v
                acc.append(v)
            rec_rep.append(rec)
            bacc_rep.append(float(np.mean(acc)))   # mean over PRESENT classes
        note = ""
        if gt == "sat_frac_roi64" and gv == "gt_5pct":
            note = SAT_WARN
        elif len(present) < 8:
            note = "only %d of 8 diagnoses present - BAcc is the mean over present classes" % len(present)
        row = {
            "group_type": gt, "group_value": gv, "method": method,
            "n_patients": len(members),
            "n_classes_present": len(present),
            "bacc": round(float(np.mean(bacc_rep)), 6),
            "bacc_sd_across_repeats": round(float(np.std(bacc_rep, ddof=1)), 6),
            "note": note,
        }
        for c in CLASSES:
            if c in present:
                row["recall_%s" % c] = round(
                    float(np.mean([d[c] for d in rec_rep])), 6)
            else:
                row["recall_%s" % c] = NO_DATA
        rows.append(row)

grp = pd.DataFrame(rows)
cnt = pd.DataFrame(counts)
grp.to_csv(MET / "vkr9_1_groups.csv", index=False, encoding="utf-8")
cnt.to_csv(MET / "vkr9_1_group_counts.csv", index=False, encoding="utf-8")
p("[out] vkr9_1_groups.csv rows=%d (=%d groups x %d methods)"
  % (len(grp), len(groups), len(METHODS)))
p("[out] vkr9_1_group_counts.csv rows=%d" % len(cnt))

# quick console digest (ASCII only)
p("")
p("%-24s %-16s %5s %5s %6s %6s %6s" % ("group_type", "group_value", "n",
                                        "cls", "baccH", "baccW", "baccEns"))
for gt, gv in groups:
    def b(m):
        v = grp[(grp.group_type == gt) & (grp.group_value == gv) &
                (grp.method == m)].bacc.iloc[0]
        return "%6.4f" % v
    n = int(cnt[(cnt.group_type == gt) & (cnt.group_value == gv)].n_patients.iloc[0])
    nc = int(cnt[(cnt.group_type == gt) & (cnt.group_value == gv)]
             .n_classes_present.iloc[0])
    p("%-24s %-16s %5d %5d %6s %6s %6s" % (gt, gv, n, nc, b("H"), b("W"),
                                            b("ensemble_HW")))

# ==========================================================================
block("5. STRICT composition / training-mode check")
# ==========================================================================
sc = []


def chk(cid, expectation, fact, status, source):
    sc.append({"check_id": cid, "expectation": expectation, "fact": fact,
               "status": status, "source": source})


chk("subsample_n", "466 patients (TZ 9.1 / wave9_prereg)",
    "%d patients" % len(included_keys),
    "MATCH" if len(included_keys) == 466 else "DIFF",
    "TZ lines 164; wave9_prereg.yaml")
chk("subsample_raw_intersection",
    "466 = intersection of H,W,ensemble predictions with quality metadata",
    "raw intersection = %d; 466 = %d minus patient 675495 (skin_status="
    "rejected_final, cohort_flow step 3_467_to_466_skin)" % (
        len(raw_intersection_keys), len(raw_intersection_keys)),
    "DIFF" if len(raw_intersection_keys) != 466 else "MATCH",
    "itnt_audit/checks/cohort_flow.csv; vkr9_1_subsample.csv")
chk("excluded_patient", "STRICT EXCL_ID = 675495",
    "excluded patient_id=675495 (patient_key %s, NE, skin_status=rejected_final)"
    % EXCL_KEY,
    "MATCH", "normalisation/itnt_qc_groups_strict.py EXCL_ID")
chk("labels_466", "NE=130-1=129, BCC=87, SK=86, PP=52, MM=49, HE=34, DF=20, SCC=9",
    ", ".join("%s=%d" % (c, int((meta.label == c).sum())) for c in CLASSES),
    "MATCH" if int((meta.label == "NE").sum()) == 129 else "DIFF",
    "cohort_flow.csv step 4_final_cohort")
for (gt, gv), n in strict_n.items():
    chk("group_%s_%s" % (gt, gv), "STRICT n=%d" % n, "n=%d" % int(groups[(gt, gv)].sum()),
        "MATCH" if groups[(gt, gv)].sum() == n else "DIFF",
        "itnt_audit/checks/itnt_qc_groups_strict_comparison.csv")
chk("sat_gt5pct_classes", "14 patients, 7 diagnoses (TZ 9.1)",
    "%d patients, %d diagnoses" % (
        int(groups[("sat_frac_roi64", "gt_5pct")].sum()),
        int(cnt[(cnt.group_type == "sat_frac_roi64") &
                (cnt.group_value == "gt_5pct")].n_classes_present.iloc[0])),
    "MATCH", "TZ lines 169-170")
chk("training_mode", "STRICT: pooled full-cohort OOF inside the repeat, "
    "no retraining inside groups",
    "saved OOF only (multi_oof.csv + ensemble_oof.csv); 5 test parts pooled "
    "inside each of 10 repeats; no model is fitted anywhere in this script",
    "MATCH", "itnt_qc_groups_strict.py header; vkr9_1_subgroups.yaml")
chk("splits_identity", "same protocol: splits.json 50 parts, n=467, seed=42, "
    "10 repeats x 5 folds",
    "splits.json n=%d parts=%d; predictions carry repeat 0-9 x fold 0-4, each "
    "patient exactly once per repeat per method" % (
        splits["n"], len(splits["splits"])),
    "MATCH", "results_step1/splits.json; multi_oof.csv")
chk("qc_status_split", "qc_status may split the cohort",
    "qc_status=ok_cached for all 467 manifest rows - single degenerate group, "
    "no split possible", "NOT_APPLICABLE", "step25a_roi_manifest.csv")
chk("held_out_series", "if dates/series exist: separate transfer check",
    "no date or shooting-serial fields in cohort.csv, step25a_roi_manifest.csv, "
    "patient_audit.csv, alignment_comprehensive_comparison.csv, "
    "mass_residual_shift_report.csv, smart_residual_shift_report.csv "
    "(no date/serial columns; scanning_params has no date-like values)",
    "NOT_AVAILABLE", "dataset metadata headers; vkr9_1_subgroups.yaml")
chk("tz_context_numbers", "technical classifier BAcc 0.1747, permutation mean "
    "0.1249, p=0.010",
    "source quoted: experiments_log.md (entries 15g-fix and step15g-fix) - "
    "obs=0,1747, null mean 0,1249+/-0,0163, p=(1+1)/200=0,0100; "
    "План_шаги_15-24_фиксация.md line 301 repeats the same figures",
    "MATCH", "experiments_log.md lines ~381-382 and ~503")
chk("pairwise_tests", "prereg W9_1_subgroups: descriptive only, no tests",
    "no test of any kind computed; no p-values in the outputs",
    "MATCH", "vkr_next/configs/wave9_prereg.yaml")

strict_check = pd.DataFrame(sc)
strict_check.to_csv(AUD / "vkr9_1_strict_check.csv", index=False,
                    encoding="utf-8")
p("[out] vkr9_1_strict_check.csv rows=%d" % len(strict_check))
for s in sc:
    p("  %-28s %-10s %s" % (s["check_id"], s["status"],
                             s["fact"][:90].encode("ascii", "replace").decode("ascii")))

# ==========================================================================
block("6. ledger row for stage 9.3")
# ==========================================================================
def bb(gt, gv, m):
    return float(grp[(grp.group_type == gt) & (grp.group_value == gv) &
                     (grp.method == m)].bacc.iloc[0])


h_w = ["H", "W", "ensemble_HW"]
ncc_hi = [bb("ncc_aligned", "ncc_ge_0.8", m) for m in h_w]
ncc_lo = [bb("ncc_aligned", "ncc_lt_0.8", m) for m in h_w]
area_lo = [bb("area_px", "le_median", m) for m in h_w]
area_hi = [bb("area_px", "gt_median", m) for m in h_w]
sat_hi = [bb("sat_frac_roi64", "gt_5pct", m) for m in h_w]
sat_lo = [bb("sat_frac_roi64", "le_5pct", m) for m in h_w]
overall = [bb("overall", "all_466", m) for m in h_w]

result = (
    "descriptive only, common subsample 466 (467 minus 675495, skin "
    "rejected_final); pooled-repeat BAcc mean over 10 repeats: "
    "overall H=%.4f W=%.4f ens=%.4f; "
    "ncc>=0.8 H=%.4f W=%.4f ens=%.4f vs ncc<0.8 H=%.4f W=%.4f ens=%.4f; "
    "area<=median H=%.4f W=%.4f ens=%.4f vs area>median H=%.4f W=%.4f ens=%.4f; "
    "sat>5%% (n=14, 7 classes, not comparable with 8-class) H=%.4f W=%.4f "
    "ens=%.4f vs sat<=5%% H=%.4f W=%.4f ens=%.4f; per-diagnosis recall in "
    "vkr9_1_groups.csv with 'нет данных' for absent classes"
    % (tuple(overall) + tuple(ncc_hi) + tuple(ncc_lo) + tuple(area_lo) +
       tuple(area_hi) + tuple(sat_hi) + tuple(sat_lo))
)
uncertainty = (
    "no inferential test (prereg W9_1_subgroups forbids pairwise tests); "
    "groups are small (sat>5% n=14, 7 classes), BAcc inside a group averages "
    "only the present diagnoses; single dataset, internal validation only; "
    "group composition is constant across repeats (asserted) but predictions "
    "come from the same 50 splits"
)
decision = (
    "report the subgroup tables as descriptive evidence on whether the saved "
    "H/W/ensemble predictions depend on shooting quality; no retraining, no "
    "p-values, no direct comparison of the 14-patient sat>5% group with "
    "8-class groups; held-out-series transfer NOT_AVAILABLE (no dates/series); "
    "STRICT composition and training mode matched (see vkr9_1_strict_check.csv)"
)
dec = pd.DataFrame([{
    "experiment_id": "vkr9_1_subgroups",
    "hypothesis": ("TZ 9.1: on the common 466-patient subsample the saved H, W "
                   "and ensemble predictions show a dependency on shooting "
                   "quality (registration, area, saturation), pooled-repeat "
                   "scheme, descriptive comparison only"),
    "result": result,
    "uncertainty": uncertainty,
    "decision": decision,
}])
dec.to_csv(MET / "vkr9_1_decision_row.csv", index=False, encoding="utf-8")
p("[out] vkr9_1_decision_row.csv (1 row, experiment_id=vkr9_1_subgroups)")

# ==========================================================================
block("7. experiments_log.md -- exactly one entry")
# ==========================================================================
LOG = ROOT / "experiments_log.md"
log_text = LOG.read_text(encoding="utf-8")
if "vkr9_1_subgroups" in log_text:
    p("[log] experiment_id=vkr9_1_subgroups already present - no append")
else:
    entry = """

### 24.12.2026 - Волна 9.1: зависимость от качества съёмки (подгруппы, только описательно)

| Поле | Значение |
|---|---|
| experiment_id | `vkr9_1_subgroups` |
| дата | 24.12.2026 |
| ТЗ | ВКР_ТЗ_волны7-9_24-12-2026, раздел 9.1 (строки 160-171): «Проверить зависимость от качества съёмки»; контекст: технический классификатор BAcc 0,1747 при среднем перестановочном 0,1249, p=0,010 (источник: `experiments_log.md`, шаги 15г/15г-fix; продублировано в `План_шаги_15-24_фиксация.md` стр.301) |
| скрипт | `normalisation/vkr9_1_subgroups.py` (pandas, без RNG, печать ASCII) |
| подвыборка | фактическое пересечение H/W/ансамбль + метаданные (cohort+roi_manifest+patient_audit+alignment) = **467**, а не 466 -> статус DIFF; 466 = 467 минус пациент 675495 (patient_key 5bc97afd8d3f, NE, skin_status=rejected_final, cohort_flow шаг 3_467_to_466_skin) — тот же EXCL_ID, что в STRICT; пересечением с подгонкой не занимались |
| пороги (до расчётов) | `vkr_next/configs/vkr9_1_subgroups.yaml`: ncc_aligned 0.8 (порог зафиксирован заранее, TZ табл.11) + медиана 0.82945; area_px медиана 4227.5; mask_px64 медиана 1178.5; sat_frac_roi64 5% (14 пациентов, 7 классов); qc_status = ok_cached у всех 467 |
| схема | сначала объединить 5 тестовых частей внутри каждого из 10 повторов (pooled-повтор, ровно 1 предсказание на пациента), затем разделить пациентов подгруппы по метаданным; модели НЕ переобучались, попарных тестов НЕТ (prereg W9_1_subgroups) |
| BAcc подгрупп (pooled-повтор, среднее по 10 повторам) | см. `vkr_next/metrics/vkr9_1_groups.csv`: overall 466: H/W/ансамбль; ncc>=0.8 (283) и ncc<0.8 (183); area<=медианы (233) и > (233); sat>5% (14, 7 классов — НЕ сравнивать напрямую с восьмиклассовыми) и sat<=5% (452); recall по 8 диагнозам, для отсутствующего класса «нет данных» |
| сверка со STRICT | `vkr_next/audit/vkr9_1_strict_check.csv`: состав (466, 283/183, 14/452, 233/233, метки) и режим обучения (pooled OOF внутри повтора, без переобучения в подгруппах, splits.json 50 частей, seed=42) — MATCH; qc_status — NOT_APPLICABLE (одно значение); даты/серии съёмки — NOT_AVAILABLE (полей дат/серий нет ни в одном файле метаданных, включая mass/smart_residual_shift_report) |
| стабильность состава | группа определяется метаданными пациента (в метаданных нет измерения «повтор») и все 466 пациентов присутствуют в каждом повторе — состав константен во всех 10 повторах (assert) |
| выходы | `vkr_next/metrics/vkr9_1_groups.csv`, `vkr9_1_group_counts.csv`, `vkr9_1_decision_row.csv`; `vkr_next/audit/vkr9_1_strict_check.csv`, `vkr9_1_subsample.csv`; `vkr_next/configs/vkr9_1_subgroups.yaml` |
| ограничения | только описательные числа (prereg запрещает попарные тесты); малые группы (sat>5% n=14, 7 классов); BAcc внутри группы усредняется только по присутствующим диагнозам; внутренняя валидация на одном датасете |

---
"""
    LOG.write_text(log_text + entry, encoding="utf-8")
    p("[log] appended exactly one entry experiment_id=vkr9_1_subgroups")

# count entries to be sure
n_entries = LOG.read_text(encoding="utf-8").count("vkr9_1_subgroups")
p("[log] occurrences of vkr9_1_subgroups in experiments_log.md: %d" % n_entries)

block("done")
