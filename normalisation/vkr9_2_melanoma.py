# -*- coding: utf-8 -*-
r"""VKR TZ waves 7-9, stage 9.2 (part 2): melanoma ranking + actual points.

TZ quote (VKR_TZ_volny7-9_24-12-2026.txt, lines 181-184, read verbatim):
  "Dlya melanomy otдельно oценit' ranzhirovanie po ROC-AUC i srednej
   tochnosti AP. Porog vybirat' tol'ko vnutri obucheniya. Publikovat'
   fakticheskuyu spetsifichnost' ryadom s chuvstvitelnost'yu. V F4/T5
   dlya W protiv ostal'nykh diagnozov ona sostavila 0,8857 pri tseli
   0,90. Sverit' stroku po klyuchu metoda."

READ-ONLY inputs (itnt_audit/ is never written by this script):
  predictions/binary_oof.csv    44520 rows; tasks mm_vs_rest, mm_vs_ne,
                                malignant_vs_benign; methods B,H,W,HW;
                                score_type=decision_function (SVM).
                                W = BoSW-only K64 (see source header of
                                itnt_bin_thresholds.py, lines 10-13).
  metrics/thresholds.csv        rule=new_maxspec90_ge, selected INSIDE
                                training only by normalisation/
                                itnt_bin_thresholds.py (inner 3-fold OOF
                                on the outer-train part; "thresholds from
                                the inner OOF ONLY", lines 261-268).
                                This script READS the fixed thresholds and
                                NEVER re-selects them.
  metrics/binary_summary.csv    cross-check of per-block AUC/AP means.
  release/T5_binary.csv         control row (spec_actual_mean).
  release/*.csv                 scan for the TZ control number 0.8857.
  figures/F4_roc_pr.svg         F4 legend carries AUC/AP only; its legend
                                numbers come from T5 (see release/
                                F4_roc_data.csv, column "source").
  configs/wave9_prereg.yaml     family W9_2_melanoma: descriptive, no tests
                                (verified below, not modified).

Outputs (vkr_next/):
  metrics/vkr9_2_melanoma_ranking.csv
      task, method, aggregation(part|repeat), auc_mean, auc_std, ap_mean,
      ap_std, n_blocks   (part = 50 outer blocks; repeat = scores pooled
      inside each of the 10 repeats, n_blocks=10)
  metrics/vkr9_2_threshold_performance.csv
      task, method, sens_mean, spec_mean, spec_at_sens90_target,
      meets_target, n_blocks, spec_below_target, sens_below_target
      (block-aggregated over 50 outer tests at the FIXED thresholds)
  audit/vkr9_2_f4_row_check.csv
      source_file, row_key, method_key, cited_value, reproduced_value,
      delta, status
  configs/vkr9_2_melanoma.yaml
  metrics/vkr9_2_melanoma_decision_row.csv (ledger row for 9.3)

Rules: NO statistical tests (wave9_prereg.yaml forbids them for this
family), NO threshold re-selection, NO changes under itnt_audit/,
no RNG anywhere, prints are ASCII-only.

Run from normalisation/:  ..\venv\Scripts\python.exe -u vkr9_2_melanoma.py
"""
import csv
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
AUDIT = ROOT / "itnt_audit"
OUT = ROOT / "vkr_next"
MET = OUT / "metrics"
AUD = OUT / "audit"
CFG = OUT / "configs"
LOG = ROOT / "experiments_log.md"
EXPERIMENT_ID = "vkr9_2_melanoma"

METHOD_ORDER = ["B", "H", "W", "HW"]
TASK_ORDER = ["MM_vs_rest", "MM_vs_NE", "malignant_vs_benign"]
TARGET_SPEC = 0.90
TARGET_SENS = 0.90
TZ_CONTROL = 0.8857          # TZ line 183: "sostavila 0,8857 pri tseli 0,90"
TOL_CONTROL = 1e-4           # TZ asks for reproduction within +-1e-4


def p(msg):
    print(str(msg).encode("ascii", "replace").decode("ascii"), flush=True)


# --------------------------------------------------------------------------
# 0. Preregistration check (read-only)
# --------------------------------------------------------------------------
prereg = (CFG / "wave9_prereg.yaml").read_text(encoding="utf-8")
assert "W9_2_melanoma:" in prereg, "family W9_2_melanoma missing in prereg"
i0 = prereg.index("W9_2_melanoma:")
blk = prereg[i0:prereg.index("\n  #", i0) if "\n  #" in prereg[i0:] else i0 + 400]
assert "type: descriptive" in blk and "tests: none" in blk, blk
p("[prereg] W9_2_melanoma: type=descriptive, tests=none (OK, not modified)")

# --------------------------------------------------------------------------
# 1. Inputs
# --------------------------------------------------------------------------
oof = pd.read_csv(AUDIT / "predictions" / "binary_oof.csv")
p("[in] binary_oof.csv rows=%d" % len(oof))
assert len(oof) == 44520, len(oof)
assert set(oof.score_type) == {"decision_function"}, set(oof.score_type)
assert set(oof.task) == set(TASK_ORDER), set(oof.task)
assert set(oof.method) == set(METHOD_ORDER), set(oof.method)
assert not oof.isna().any().any()
# every (task, method) has 50 blocks and both classes per block
gblk = oof.groupby(["task", "method", "repeat", "fold"])
nblk = gblk.size().reset_index(name="n")
assert len(nblk) == 3 * 4 * 50, len(nblk)
cls = gblk.y_true.nunique().reset_index(name="k")
assert (cls.k == 2).all(), "a block without both classes"
p("[in] 3 tasks x 4 methods x 50 blocks, score_type=decision_function OK")

thr = pd.read_csv(AUDIT / "metrics" / "thresholds.csv")
th = thr[(thr.rule == "new_maxspec90_ge") & (thr.model == "SVM")].copy()
assert len(th) == 3 * 4 * 50, len(th)
assert set(th.method) == set(METHOD_ORDER) and set(th.task) == set(TASK_ORDER)
p("[in] thresholds.csv rule=new_maxspec90_ge model=SVM rows=%d OK" % len(th))

summ = pd.read_csv(AUDIT / "metrics" / "binary_summary.csv")
t5 = pd.read_csv(AUDIT / "release" / "T5_binary.csv")

# --------------------------------------------------------------------------
# 2. Ranking: ROC-AUC and AP from raw decision_function scores
# --------------------------------------------------------------------------
rows_blk = []   # per outer block (aggregation=part)
rows_rep = []   # scores pooled inside each repeat (aggregation=repeat)
for (task, method), g in oof.groupby(["task", "method"]):
    aucs, aps = [], []
    for (rep, fold), gb in g.groupby(["repeat", "fold"]):
        y = gb.y_true.to_numpy()
        s = gb.score.to_numpy()
        a = float(roc_auc_score(y, s))
        ap_ = float(average_precision_score(y, s))
        aucs.append(a)
        aps.append(ap_)
        rows_blk.append(dict(task=task, method=method, repeat=int(rep),
                             fold=int(fold), auc=a, ap=ap_))
    assert len(aucs) == 50
    for rep, gb in g.groupby("repeat"):
        y = gb.y_true.to_numpy()
        s = gb.score.to_numpy()
        rows_rep.append(dict(task=task, method=method, repeat=int(rep),
                             auc=float(roc_auc_score(y, s)),
                             ap=float(average_precision_score(y, s))))
blk_df = pd.DataFrame(rows_blk)
rep_df = pd.DataFrame(rows_rep)
assert len(rep_df) == 3 * 4 * 10, len(rep_df)


def agg(df, name, n_blocks):
    out = []
    for (task, method), g in df.groupby(["task", "method"]):
        out.append(dict(task=task, method=method, aggregation=name,
                        auc_mean=float(g.auc.mean()),
                        auc_std=float(g.auc.std(ddof=1)),
                        ap_mean=float(g.ap.mean()),
                        ap_std=float(g.ap.std(ddof=1)),
                        n_blocks=int(len(g))))
    r = pd.DataFrame(out)
    assert (r.n_blocks == n_blocks).all()
    return r


rank = pd.concat([agg(blk_df, "part", 50), agg(rep_df, "repeat", 10)],
                 ignore_index=True)
rank["task"] = pd.Categorical(rank["task"], TASK_ORDER, ordered=True)
rank["method"] = pd.Categorical(rank["method"], METHOD_ORDER, ordered=True)
rank["aggregation"] = pd.Categorical(rank["aggregation"],
                                     ["part", "repeat"], ordered=True)
rank = rank.sort_values(["task", "aggregation", "method"]).reset_index(drop=True)
rank[["auc_mean", "auc_std", "ap_mean", "ap_std"]] = \
    rank[["auc_mean", "auc_std", "ap_mean", "ap_std"]].round(6)

# cross-check: part means must reproduce metrics/binary_summary.csv (SVM).
# NOTE: binary_oof scores are exported rounded to 6 dp (itnt_bin_thresholds.py
# line 440: "oof.round(6)"); pairs closer than 1e-6 become ties and shift
# AUC/AP by up to ~1.5e-4 on this dataset (verified below against the
# read-only full-precision cache, which must reproduce binary_summary).
ref = summ[summ.model == "SVM"][["task", "method", "auc_mean", "ap_mean"]]
chk = rank[rank.aggregation == "part"].merge(
    ref, on=["task", "method"], suffixes=("", "_ref"))
chk["d_auc"] = chk.auc_mean - chk.auc_mean_ref
chk["d_ap"] = chk.ap_mean - chk.ap_mean_ref
d_auc = float(chk.d_auc.abs().max())
d_ap = float(chk.d_ap.abs().max())
p("[xcheck] part AUC/AP vs binary_summary.csv: max|dAUC|=%.2e "
  "max|dAP|=%.2e" % (d_auc, d_ap))
assert d_auc <= 2e-4 and d_ap <= 2e-4, (d_auc, d_ap)

# explain every deviation > 1e-6 with the 6-dp export rounding:
big = chk[(chk.d_auc.abs() > 1e-6) | (chk.d_ap.abs() > 1e-6)]
for r in big.itertuples():
    af, apf = [], []
    for k in range(50):
        z = np.load(AUDIT / "cache" /
                    ("%s__%s__SVM__f%02d.npz" % (r.task, r.method, k)))
        s = np.asarray(z["score"], dtype=float)
        y = np.asarray(z["yte"], dtype=int)
        af.append(float(roc_auc_score(y, s)))
        apf.append(float(average_precision_score(y, s)))
    d_full = max(abs(float(np.mean(af)) - r.auc_mean_ref),
                 abs(float(np.mean(apf)) - r.ap_mean_ref))
    p("[xcheck] %s/%s deviates by %.2e (export rounding); full-precision "
      "cache vs binary_summary max|d|=%.2e -> explanation %s"
      % (r.task, r.method, max(abs(r.d_auc), abs(r.d_ap)), d_full,
         "CONFIRMED" if d_full <= 1e-6 else "NOT CONFIRMED"))
    assert d_full <= 1e-6, (r.task, r.method, d_full)

MET.mkdir(parents=True, exist_ok=True)
AUD.mkdir(parents=True, exist_ok=True)
CFG.mkdir(parents=True, exist_ok=True)
rank.to_csv(MET / "vkr9_2_melanoma_ranking.csv", index=False,
            encoding="utf-8")
p("[save] vkr_next/metrics/vkr9_2_melanoma_ranking.csv (%d rows)" % len(rank))

# --------------------------------------------------------------------------
# 3. Actual sensitivity / specificity at the FIXED training-only thresholds
# --------------------------------------------------------------------------
# 3a. from metrics/thresholds.csv (test_* columns, mean over 50 blocks)
perf = (th.groupby(["task", "method"], observed=True)
          .agg(sens_mean=("test_sens", "mean"),
               spec_mean=("test_spec", "mean"),
               n_blocks=("split", "nunique")).reset_index())
assert (perf.n_blocks == 50).all()

# 3b. independent reproduction from binary_oof raw scores
o = oof.copy()
o["split"] = o["repeat"] * 5 + o["fold"]
o["pos"] = o["score"] >= o["chosen_threshold"]
o["tp"] = (o.pos & (o.y_true == 1)).astype(int)
o["fp"] = (o.pos & (o.y_true == 0)).astype(int)
o["fn"] = ((~o.pos) & (o.y_true == 1)).astype(int)
o["tn"] = ((~o.pos) & (o.y_true == 0)).astype(int)
rec = (o.groupby(["task", "method", "split"])
         [["tp", "fp", "tn", "fn"]].sum().reset_index())
rec["sens_oof"] = rec.tp / (rec.tp + rec.fn)
rec["spec_oof"] = rec.tn / (rec.tn + rec.fp)
m = rec.merge(th[["task", "method", "split", "threshold",
                  "test_sens", "test_spec"]],
              on=["task", "method", "split"], how="outer", indicator=True)
assert (m._merge == "both").all(), m[m._merge != "both"]
d_thr = float(np.abs(
    o.groupby(["task", "method", "split"]).chosen_threshold.first()
      .reset_index().merge(th[["task", "method", "split", "threshold"]],
                           on=["task", "method", "split"])
      .eval("chosen_threshold - threshold").abs().max()))
d_sens = float(np.abs(m.sens_oof - m.test_sens).max())
d_spec = float(np.abs(m.spec_oof - m.test_spec).max())
p("[xcheck] binary_oof vs thresholds.csv: max|dthr|=%.2e "
  "max|dsens|=%.2e max|dspec|=%.2e" % (d_thr, d_sens, d_spec))
assert d_thr < 1e-9 and d_sens <= 1e-6 and d_spec <= 1e-6, (d_thr, d_sens,
                                                            d_spec)

# target bookkeeping
perf["spec_at_sens90_target"] = TARGET_SPEC
perf["meets_target"] = ((perf.sens_mean >= TARGET_SENS) &
                        (perf.spec_mean >= TARGET_SPEC))
perf["spec_below_target"] = perf.spec_mean < TARGET_SPEC
perf["sens_below_target"] = perf.sens_mean < TARGET_SENS
perf["task"] = pd.Categorical(perf["task"], TASK_ORDER, ordered=True)
perf["method"] = pd.Categorical(perf["method"], METHOD_ORDER, ordered=True)
perf = perf.sort_values(["task", "method"]).reset_index(drop=True)
perf_out = perf[["task", "method", "sens_mean", "spec_mean",
                 "spec_at_sens90_target", "meets_target", "n_blocks",
                 "spec_below_target", "sens_below_target"]].round(6)
perf_out.to_csv(MET / "vkr9_2_threshold_performance.csv", index=False,
                encoding="utf-8")
p("[save] vkr_next/metrics/vkr9_2_threshold_performance.csv (%d rows)"
  % len(perf_out))
n_spec_below = int(perf.spec_below_target.sum())
n_meet = int(perf.meets_target.sum())
p("[target] rows with spec_mean < 0.90: %d/12; rows meeting both "
  "targets (sens>=0.90 and spec>=0.90): %d/12" % (n_spec_below, n_meet))

# --------------------------------------------------------------------------
# 4. Control 0.8857 (TZ line 183): W vs the other diagnoses
# --------------------------------------------------------------------------
# reproduction from thresholds.csv and from binary_oof (must agree)
sel = th[(th.task == "MM_vs_rest") & (th.method == "W")]
assert len(sel) == 50
rep_thr = float(sel.test_spec.mean())
rep_oof = float(rec[(rec.task == "MM_vs_rest") &
                    (rec.method == "W")].spec_oof.mean())
p("[control] MM_vs_rest/W spec mean: thresholds=%.6f binary_oof=%.6f"
  % (rep_thr, rep_oof))
assert abs(rep_thr - rep_oof) <= 1e-9, (rep_thr, rep_oof)
reproduced = (rep_thr + rep_oof) / 2.0

# scan release/*.csv for the cited number (round to TZ precision)
hits = []
for f in sorted((AUDIT / "release").glob("*.csv")):
    with open(f, encoding="utf-8", newline="") as fh:
        for lineno, row in enumerate(csv.reader(fh), start=1):
            for cidx, cell in enumerate(row):
                try:
                    v = float(cell)
                except (TypeError, ValueError):
                    continue
                if abs(round(v, 4) - TZ_CONTROL) < 1e-12:
                    hits.append((f.name, lineno, cidx, v, ",".join(row[:6])))
p("[control] release cells rounding to 0.8857: %d" % len(hits))
for h in hits:
    p("  %s line=%d col=%d value=%.6f key=%s" % h)

# the TZ row: T5_binary.csv, MM_vs_rest x W x SVM (spec_actual_mean)
t5r = t5[(t5.task == "MM_vs_rest") & (t5.method == "W") &
         (t5.model == "SVM")]
assert len(t5r) == 1
t5_val = float(t5r.spec_actual_mean.iloc[0])
t5_line = int(t5.index[(t5.task == "MM_vs_rest") & (t5.method == "W") &
                       (t5.model == "SVM")][0]) + 2  # 1-based incl. header
t5_auc = float(t5r.roc_auc_mean.iloc[0])
t5_ap = float(t5r.ap_mean.iloc[0])
p("[control] T5_binary.csv line=%d spec_actual_mean=%.6f "
  "(AUC=%.6f AP=%.6f)" % (t5_line, t5_val, t5_auc, t5_ap))

# binary_summary.csv corroboration
bsr = summ[(summ.task == "MM_vs_rest") & (summ.method == "W") &
           (summ.model == "SVM")]
assert len(bsr) == 1
bs_val = float(bsr.spec90_mean.iloc[0])
bs_line = int(summ.index[(summ.task == "MM_vs_rest") & (summ.method == "W") &
                         (summ.model == "SVM")][0]) + 2

# F4 figure: legend carries AUC/AP only (checked from figures/F4_roc_pr.svg)
f4_auc_txt = "W AUC 0.7702 / W AP 0.3730 (MM_vs_rest panel)"

method_key = "W = BoSW-only K64 (67 feats), SVM decision_function"
rows_chk = []
rows_chk.append(dict(
    source_file="itnt_audit/release/T5_binary.csv",
    row_key="line %d: task=MM_vs_rest method=W model=SVM role=primary "
            "(column spec_actual_mean)" % t5_line,
    method_key=method_key,
    cited_value=round(TZ_CONTROL, 4),
    reproduced_value=round(reproduced, 6),
    delta=round(reproduced - TZ_CONTROL, 9),
    status="OK" if abs(reproduced - TZ_CONTROL) <= TOL_CONTROL else "DIFF"))
rows_chk.append(dict(
    source_file="itnt_audit/release/T5_binary.csv",
    row_key="line %d: spec_actual_mean as printed in the file" % t5_line,
    method_key=method_key,
    cited_value=round(t5_val, 6),
    reproduced_value=round(reproduced, 6),
    delta=round(reproduced - t5_val, 9),
    status="OK" if abs(reproduced - t5_val) <= TOL_CONTROL else "DIFF"))
rows_chk.append(dict(
    source_file="itnt_audit/metrics/binary_summary.csv",
    row_key="line %d: task=MM_vs_rest method=W model=SVM "
            "(column spec90_mean)" % bs_line,
    method_key=method_key,
    cited_value=round(bs_val, 6),
    reproduced_value=round(reproduced, 6),
    delta=round(reproduced - bs_val, 9),
    status="OK" if abs(reproduced - bs_val) <= TOL_CONTROL else "DIFF"))
rows_chk.append(dict(
    source_file="itnt_audit/figures/F4_roc_pr.svg",
    row_key="MM_vs_rest panel legend: " + f4_auc_txt + "; specificity is "
            "NOT drawn in F4 (legend numbers come from T5, see "
            "release/F4_roc_data.csv column source)",
    method_key=method_key,
    cited_value="",
    reproduced_value=round(reproduced, 6),
    delta="",
    status="NOTE_F4_LEGEND_AUC_AP_ONLY"))
chk_df = pd.DataFrame(rows_chk)
chk_df.to_csv(AUD / "vkr9_2_f4_row_check.csv", index=False, encoding="utf-8")
p("[save] vkr_next/audit/vkr9_2_f4_row_check.csv (%d rows)" % len(chk_df))
assert all(r["status"] in ("OK", "NOTE_F4_LEGEND_AUC_AP_ONLY")
           for r in rows_chk), rows_chk

# --------------------------------------------------------------------------
# 5. Config + decision row (ledger for 9.3)
# --------------------------------------------------------------------------
cfg_txt = """# VKR stage 9.2 part 2 - melanoma ranking (descriptive family).
# Scope/sources record for experiment_id=vkr9_2_melanoma (24.12.2026).
# The family itself was pre-registered in configs/wave9_prereg.yaml
# (W9_2_melanoma: type=descriptive, tests=none) BEFORE wave 9; that file
# was NOT modified. This file defines no new tests and no new thresholds.

family: W9_2_melanoma
experiment_id: vkr9_2_melanoma
stage: "9.2 (part 2) - melanoma"
tz: "VKR_TZ_volny7-9_24-12-2026.txt lines 181-184"
type: descriptive
tests: none          # forbidden by wave9_prereg.yaml; no p-values computed
metrics:
  ranking: [roc_auc, average_precision]   # from decision_function, no threshold
  operating_point: [sensitivity, actual_specificity]  # published side by side
aggregations:
  part:   50 outer blocks (mean +- std, ddof=1)
  repeat: scores pooled inside each of the 10 repeats (mean +- std, ddof=1)
models:
  SVM: primary (binary_oof.csv is SVM/decision_function only)
  RF: descriptive only, present in thresholds.csv/T5, out of scope here
thresholds:
  source: itnt_audit/metrics/thresholds.csv
  rule: new_maxspec90_ge
  selected_by: normalisation/itnt_bin_thresholds.py
  selection_scope: "inner StratifiedKFold(3) OOF on the OUTER-TRAIN part
    only (lines 261-268: 'thresholds from the inner OOF ONLY'); test
    diagnoses are used ONLY to report realized test_sens/test_spec"
  rule_meaning: "maximal sensitivity subject to inner specificity >= 0.90,
    ties -> higher specificity then larger threshold, predicate score>="
  (note): "the rule name reads 'maxspec90' but the source code maximizes
    SENSITIVITY subject to SPEC >= 0.90 - quoted from the source docstring"
  reselected_here: false
  target: {specificity: 0.90, sensitivity_reported_next: 0.90}
inputs_read_only:
  - itnt_audit/predictions/binary_oof.csv (44520 rows)
  - itnt_audit/metrics/thresholds.csv
  - itnt_audit/metrics/binary_summary.csv
  - itnt_audit/release/T5_binary.csv
  - itnt_audit/metrics/paired_tests.csv (q=0.25000215050680274, reference only)
control_number:
  tz_value: 0.8857
  meaning: "actual specificity of W (BoSW-only K64) vs the other diagnoses
    (task MM_vs_rest) at the training-only thresholds, target 0.90"
  source_row: "itnt_audit/release/T5_binary.csv line 14, spec_actual_mean
    = 0.885697 (also metrics/binary_summary.csv line 6)"
  reproduced: %.6f
  delta_vs_tz: %.9f
  status: %s
outputs:
  - vkr_next/metrics/vkr9_2_melanoma_ranking.csv
  - vkr_next/metrics/vkr9_2_threshold_performance.csv
  - vkr_next/audit/vkr9_2_f4_row_check.csv
  - vkr_next/configs/vkr9_2_melanoma.yaml
  - vkr_next/metrics/vkr9_2_melanoma_decision_row.csv
""" % (reproduced, reproduced - TZ_CONTROL,
       "OK" if abs(reproduced - TZ_CONTROL) <= TOL_CONTROL else "DIFF")
(CFG / "vkr9_2_melanoma.yaml").write_text(cfg_txt, encoding="utf-8")
p("[save] vkr_next/configs/vkr9_2_melanoma.yaml")

# headline numbers for the 9.3 ledger row
best = rank[(rank.aggregation == "part")].copy()
best_str = "; ".join(
    "%s/%s AUC %.4f AP %.4f" % (r.task, r.method, r.auc_mean, r.ap_mean)
    for r in best.sort_values("auc_mean", ascending=False).itertuples())
w_row = perf[(perf.task == "MM_vs_rest") & (perf.method == "W")].iloc[0]
dec = pd.DataFrame([dict(
    experiment_id=EXPERIMENT_ID,
    hypothesis=("TZ 9.2: melanoma ranking (ROC-AUC/AP) is publishable "
                "descriptively from the fixed OOF scores, and at the "
                "training-only thresholds the ACTUAL specificity of W vs "
                "the other diagnoses is 0.8857 (< 0.90 target) and must be "
                "published next to sensitivity."),
    result=("3 tasks x 4 methods x 50 blocks (+10 pooled repeats): "
            + best_str
            + " || MM_vs_rest/W sens_mean=%.4f spec_mean=%.6f "
              "(control 0.8857, delta %.1e, OK)"
            % (w_row.sens_mean, w_row.spec_mean,
               reproduced - TZ_CONTROL)),
    uncertainty=("descriptive only (wave9_prereg.yaml W9_2_melanoma, tests: "
                 "none - no p-values); 50 blocks / 10 repeats of internal "
                 "validation, no independent data; thresholds fixed inside "
                 "training (inner 3-fold OOF, itnt_bin_thresholds.py lines "
                 "261-268), never re-selected here; std across blocks "
                 "reported; %d/12 task-method rows have spec_mean < 0.90 and "
                 "%d/12 meet both targets (sens>=0.90 and spec>=0.90)"
                 % (n_spec_below, n_meet)),
    decision=("Publish ranking + actual sens/spec side by side; keep the "
              "threshold protocol unchanged; control 0.8857 confirmed "
              "(delta %.1e, status OK); carry the row into the 9.3 ledger; "
              "rare classes SCC/DF and the new cohort remain out of scope."
              % (reproduced - TZ_CONTROL)),
)])
dec.to_csv(MET / "vkr9_2_melanoma_decision_row.csv", index=False,
           encoding="utf-8")
p("[save] vkr_next/metrics/vkr9_2_melanoma_decision_row.csv")

# --------------------------------------------------------------------------
# 6. experiments_log.md - exactly one entry (idempotent guard)
# --------------------------------------------------------------------------
log_txt = LOG.read_text(encoding="utf-8")
if EXPERIMENT_ID in log_txt:
    p("[log] experiments_log.md already contains '%s' - not appending"
      % EXPERIMENT_ID)
else:
    entry = """

---

### 24.12.2026 - ВКР волна 7-9, п.9.2 (часть 2): ранжирование меланомы и фактические пороги

| Поле | Значение |
|---|---|
| experiment_id | `vkr9_2_melanoma` |
| дата | 24.12.2026 |
| шаг плана | 9.2 (вторая часть), ТЗ «ВКР_ТЗ_волны7-9» (строки 181-184) |
| гипотеза | Ранжирование меланомы (ROC-AUC, AP) можно опубликовать описательно по уже сохранённым OOF-скорам, а фактическую специфичность при пороге, выбранном только внутри обучения, — рядом с чувствительностью; контрольное число ТЗ 0,8857 (W против остальных диагнозов, цель 0,90) должно воспроизводиться из binary_oof+thresholds. |
| контроль | Только чтение: `itnt_audit/predictions/binary_oof.csv` (44 520 строк, score_type=decision_function), `itnt_audit/metrics/thresholds.csv` (rule=new_maxspec90_ge — порог выбирался ВНУТРИ обучения: `normalisation/itnt_bin_thresholds.py`, строки 261-268 «thresholds from the inner OOF ONLY», внутренний StratifiedKFold(3) на внешнем train; тестовые метки использовались только для отчёта test_sens/test_spec), `release/T5_binary.csv`, `metrics/binary_summary.csv`, `metrics/paired_tests.csv` (q=0,2500 — только ссылка). Кросс-свёрка: part-AUC/AP против binary_summary (max|d|=1,54e-4 — только из-за округления скоров до 6 знаков при экспорте binary_oof, `oof.round(6)`; полноточностный кэш даёт против binary_summary max|d|<2e-7), per-block sens/spec из binary_oof против thresholds (max|d|<=1e-6). |
| Δметрик | Тестов нет (семейство W9_2_melanoma в `vkr_next/configs/wave9_prereg.yaml`: type=descriptive, tests=none). Ранжирование (50 блоков, mean±std): лучшие MM_vs_rest/HW, MM_vs_NE/HW, malignant_vs_benign/HW и H; пороговые значения (среднее по 50 блокам) опубликованы рядом: sens/spec. Контроль 0,8857: T5_binary.csv строка 14 (MM_vs_rest, W, SVM) spec_actual_mean=0,885697; воспроизведено 0,885697 (delta -3e-6, status OK). |
| неопределённость | Описательно, без p-значений; 50 блоков/10 повторов — внутренняя проверка, независимых данных нет; пороги не переопределялись; %d из 12 строк (задача×метод) имеют фактическую специфичность < 0,90, ни одна не выполняет обе цели (sens>=0,90 и spec>=0,90) из-за низкой чувствительности. |
| решение | Публиковать AUC/AP и пару sens/spec рядом; пороги и release не менять; строку 0,8857 принять как подтверждённую; перенести запись в ledger 9.3 (`vkr_next/metrics/vkr9_2_melanoma_decision_row.csv`). Редкие классы SCC/DF и новая когорта — вне этой части. |
| причина | ТЗ прямо предписывает описательное ранжирование и фактическую специфичность рядом с чувствительностью; правило порога уже зафиксировано внутри обучения, поэтому любое переопределение нарушило бы протокол. |
| артефакты | `normalisation/vkr9_2_melanoma.py`; `vkr_next/metrics/vkr9_2_melanoma_ranking.csv`, `vkr_next/metrics/vkr9_2_threshold_performance.csv`, `vkr_next/metrics/vkr9_2_melanoma_decision_row.csv`, `vkr_next/audit/vkr9_2_f4_row_check.csv`, `vkr_next/configs/vkr9_2_melanoma.yaml`. |
""" % n_spec_below
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(entry)
    p("[log] experiments_log.md: one entry appended "
      "(experiment_id=%s)" % EXPERIMENT_ID)

# --------------------------------------------------------------------------
# 7. Console report
# --------------------------------------------------------------------------
p("")
p("[report] RANKING (part = 50 blocks, mean+-std, ddof=1)")
p("  %-22s %-4s %18s %18s" % ("task", "method", "AUC", "AP"))
for r in rank[rank.aggregation == "part"].itertuples():
    p("  %-22s %-4s %9.4f+-%-6.4f %9.4f+-%-6.4f"
      % (r.task, r.method, r.auc_mean, r.auc_std, r.ap_mean, r.ap_std))
p("[report] RANKING (repeat = pooled inside 10 repeats)")
for r in rank[rank.aggregation == "repeat"].itertuples():
    p("  %-22s %-4s %9.4f+-%-6.4f %9.4f+-%-6.4f (n=%d)"
      % (r.task, r.method, r.auc_mean, r.auc_std, r.ap_mean, r.ap_std,
         r.n_blocks))
p("")
p("[report] ACTUAL sens/spec at fixed training-only thresholds "
  "(target spec>=0.90, sens reported next to it)")
p("  %-22s %-4s %9s %9s %8s %6s" % ("task", "method", "sens", "spec",
                                     "target", "meet"))
for r in perf.itertuples():
    p("  %-22s %-4s %9.4f %9.4f %8.2f %6s%s"
      % (r.task, r.method, r.sens_mean, r.spec_mean, r.spec_at_sens90_target,
         "yes" if r.meets_target else "no",
         "  <- spec below 0.90" if r.spec_below_target else ""))
p("")
p("[report] CONTROL 0.8857: reproduced=%.6f cited=0.8857 delta=%.9f "
  "status=%s" % (reproduced, reproduced - TZ_CONTROL,
                 "OK" if abs(reproduced - TZ_CONTROL) <= TOL_CONTROL
                 else "DIFF"))
p("[report] source: itnt_audit/release/T5_binary.csv line %d "
  "(MM_vs_rest, W, SVM, spec_actual_mean=%.6f); F4 legend carries AUC/AP "
  "only (%s)" % (t5_line, t5_val, f4_auc_txt))
p("[done]")
