r"""
itnt_qc_groups_strict.py -- ITNT TZ section 07, follow-up: the NCC /
mask-area / saturation group tables built STRICTLY in the order required
by the TZ:

    pool the predictions INSIDE a repeat (5 test parts -> exactly one
    prediction per patient)  ->  only THEN split the patients into the
    fixed QC groups  ->  per-class recall with the number of
    observations, "нет данных" for an absent class  ->  mean (+sd) over
    the 10 repeats; averages are taken over one explicitly named class
    set (n_classes_used).

Two models on the common 466 cohort (patient 675495 excluded):
  H2    -- full-cohort OOF of the RF+H2 control, read from the existing
           cache results_step1/step15g_fix_partial/skinfix__H2_control.npz
           (read-only, no retraining);
  tech  -- RF on the 12 technical columns of patient_audit (the step15g
           protocol: median imputer + standard scaler fitted on the train
           part of each block, RF n_estimators=200, balanced, seed=42,
           n_jobs=4), 50 blocks, OOF cached next to the outputs.

Outputs (new files, prefix itnt_qc_groups_strict_):
  itnt_qc_groups_strict_h2.csv           per-class table, H2
  itnt_qc_groups_strict_tech.csv         per-class table, tech-RF
  itnt_qc_groups_strict_comparison.csv   delivered vs STRICT (cite STRICT)
  itnt_qc_groups_strict_tech_oof.npz     tech OOF cache (50 x 466)
  deviations.csv                         rows groups.pool_before_split and
                                         groups.per_class_recall marked
                                         FIXED_STRICT (old rows kept),
                                         groups.blocks_missing_class kept
                                         as DEVIATION with the n_classes_used
                                         clarification
  experiments_log.md                     entry experiment_id=
                                         itnt_qc_groups_strict

Run from normalisation/:  ..\venv\Scripts\python.exe -u itnt_qc_groups_strict.py
Prints are ASCII-only, dataset and existing results are read-only.
"""
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import recall_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "results_step1"
CHECKS = ROOT / "itnt_audit" / "checks"
PREFIX = "itnt_qc_groups_strict_"

EXCL_ID = "675495"
NCC_THR = 0.8
SAT_THR = 0.05
SEED = 42
N_REPEATS = 10
N_FOLDS = 5
TECH_COLS = ["mask_area", "n_masks", "n_skin", "cov", "ring_bright",
             "hair_frac", "template_corr", "skin_status_code", "n_frames",
             "has_registered_cube", "ncc_aligned", "inspection_code"]
NO_DATA = "нет данных"


def p(msg):
    print(str(msg).encode("ascii", "replace").decode("ascii"), flush=True)


def block(name):
    p("")
    p("=" * 78)
    p("  " + name)
    p("=" * 78)


def rf_mk():
    return RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                  random_state=SEED, n_jobs=4)


def remap_splits(splits, drop, n_total):
    """Copy of step15g_fix.remap_splits (drop patients from train AND test)."""
    drop = set(drop)
    mp, new = {}, 0
    for old in range(n_total):
        if old in drop:
            continue
        mp[old] = new
        new += 1
    return [(np.array([mp[j] for j in tr if j not in drop], dtype=int),
             np.array([mp[j] for j in te if j not in drop], dtype=int))
            for tr, te in splits]


# ==========================================================================
# context
# ==========================================================================
block("context: 466 cohort, fixed QC groups, cached full-cohort OOF")

audit = pd.read_csv(OUT / "patient_audit.csv", dtype={"patient_id": str})
cls_names = sorted(audit["class"].unique())
code = {c: i for i, c in enumerate(cls_names)}
ids467 = audit.patient_id.tolist()
y467 = audit["class"].map(code).to_numpy()
i_excl = ids467.index(EXCL_ID)
keep = [i for i in range(len(ids467)) if i != i_excl]
ids466 = [ids467[i] for i in keep]
y466 = y467[keep]
p("[ctx] classes: %s" % ",".join(cls_names))
p("[ctx] cohort 467 -> %d (excluded %s)" % (len(ids466), EXCL_ID))

splits467 = [(np.asarray(tr), np.asarray(te))
             for tr, te in json.load(open(OUT / "splits.json",
                                          encoding="utf-8"))["splits"]]
splits466 = remap_splits(splits467, [i_excl], 467)
assert len(splits466) == 50

ncc = pd.to_numeric(audit["ncc_aligned"]).to_numpy()[keep]
area = pd.to_numeric(audit["mask_area"]).to_numpy()[keep]
area_med = float(np.median(area))
roi = pd.read_csv(OUT / "step25a_roi_manifest.csv",
                  dtype={"patient_id": str}).set_index("patient_id")
sat = pd.to_numeric(roi["sat_frac_roi64"]).reindex(ids466).to_numpy()
assert not np.isnan(sat).any()

groups = {
    ("ncc", "ncc_ge_0.8"): ncc >= NCC_THR,
    ("ncc", "ncc_lt_0.8"): ncc < NCC_THR,
    ("saturation", "sat_roi64_gt_5pct"): sat > SAT_THR,
    ("saturation", "sat_roi64_le_5pct"): sat <= SAT_THR,
    ("mask_area", "area_lo_median"): area <= area_med,
    ("mask_area", "area_hi_median"): area > area_med,
}
for (gt, gn), m in groups.items():
    p("[ctx] group %-22s n=%d classes=%d"
      % (gt + ":" + gn, int(m.sum()),
         len(np.unique(y466[np.flatnonzero(m)]))))

# --- H2: existing full-cohort OOF (read-only) ---------------------------
h2_path = OUT / "step15g_fix_partial" / "skinfix__H2_control.npz"
pr_h2 = np.load(h2_path)["preds"]
assert pr_h2.shape == (50, 466), pr_h2.shape
cov = (pr_h2 >= 0).sum(0)
assert cov.min() == 10 and cov.max() == 10, (cov.min(), cov.max())
p("[ctx] H2 full-cohort OOF loaded from %s: %s, coverage %d..%d per patient"
  % (h2_path.name, str(pr_h2.shape), int(cov.min()), int(cov.max())))

# ==========================================================================
# tech-RF: full-cohort OOF on the 12 technical columns (466)
# ==========================================================================
block("tech-RF full-cohort OOF on 466 (12 technical columns)")

skin = pd.read_csv(HERE.parent / "skin_norm" / "skin_spectra_v2.csv",
                   dtype={"Patient_ID": str})
align = pd.read_csv(
    Path(r"D:\Projects\Целый датасет (Разложенный)")
    / "alignment_comprehensive_comparison.csv", dtype={"patient_id": str})
status_map = {v: i for i, v in enumerate(sorted(skin["status"]
                                                .dropna().unique()))}
insp_map = {v: i for i, v in enumerate(sorted(align["inspection_status"]
                                              .dropna().unique()))}
tech = audit.copy()
tech["skin_status_code"] = tech["skin_status"].map(
    lambda v: status_map.get(v, np.nan))
tech["inspection_code"] = tech["inspection_status"].map(
    lambda v: insp_map.get(v, np.nan))
M_tech = tech[TECH_COLS].astype(float).values[keep]
p("[tech] matrix %s, nan fraction %.4f"
  % (str(M_tech.shape), float(np.isnan(M_tech).mean())))

tech_cache = CHECKS / (PREFIX + "tech_oof.npz")
pr_tech = None
if tech_cache.exists():
    z = np.load(tech_cache)
    if z["preds"].shape == (50, 466):
        pr_tech = z["preds"]
        p("[tech] cached OOF loaded from %s" % tech_cache.name)
if pr_tech is None:
    pr_tech = np.full((50, 466), -1, dtype=np.int16)
    t0 = pd.Timestamp.now()
    for k, (tr, te) in enumerate(splits466):
        imp = SimpleImputer(strategy="median").fit(M_tech[tr])
        sc = StandardScaler().fit(imp.transform(M_tech[tr]))
        mdl = rf_mk().fit(sc.transform(imp.transform(M_tech[tr])), y466[tr])
        pr_tech[k, te] = mdl.predict(sc.transform(imp.transform(M_tech[te])))
        if (k + 1) % 10 == 0:
            p("[tech] block %d/50 (%.0fs)"
              % (k + 1, (pd.Timestamp.now() - t0).total_seconds()))
    CHECKS.mkdir(parents=True, exist_ok=True)
    np.savez(tech_cache, preds=pr_tech)
    p("[tech] OOF saved to %s" % tech_cache.name)
cov_t = (pr_tech >= 0).sum(0)
assert cov_t.min() == 10 and cov_t.max() == 10, (cov_t.min(), cov_t.max())
rep1 = np.concatenate([y466[np.flatnonzero(pr_tech[k] >= 0)]
                       for k in range(5)])
pred1 = np.concatenate([pr_tech[k][np.flatnonzero(pr_tech[k] >= 0)]
                        for k in range(5)])
r1 = recall_score(rep1, pred1, average=None, labels=np.arange(8),
                  zero_division=0)
p("[tech] sanity: pooled bacc of repeat 1 on 466 = %.4f (step15g-fix "
  "observed on 467 = 0.174738)" % float(r1.mean()))

# ==========================================================================
# STRICT group tables
# ==========================================================================
block("STRICT group tables (pool inside the repeat -> split by group)")


def strict_table(pr, model_name, y):
    """Per-class recall with n, pooled inside each repeat, then grouped.

    Returns (rows, summary) where summary has the group-level numbers.
    """
    rows, summary = [], []
    for (gtype, gname), mask in groups.items():
        idx = np.flatnonzero(mask)
        y_g = y[idx]
        n_obs = np.bincount(y_g, minlength=8)
        present = n_obs > 0
        recs, comp = [], []
        for rp in range(N_REPEATS):
            yt_l, yp_l = [], []
            for k in range(rp * N_FOLDS, rp * N_FOLDS + N_FOLDS):
                te = np.flatnonzero(pr[k] >= 0)
                sel = np.isin(te, idx)
                pos = np.searchsorted(idx, te[sel])       # idx is sorted
                yt_l.append(y_g[pos])
                yp_l.append(pr[k][te[sel]])
            yt = np.concatenate(yt_l)
            yp = np.concatenate(yp_l)
            assert len(yt) == len(idx), (gname, rp, len(yt), len(idx))
            assert len(np.unique(yt)) == len(np.unique(y_g)), (gname, rp)
            recs.append(recall_score(yt, yp, average=None,
                                    labels=np.arange(8), zero_division=0))
            comp.append(np.bincount(yt, minlength=8) > 0)
        recs = np.asarray(recs)                          # 10 x 8
        comp = np.asarray(comp)                          # 10 x 8
        assert comp.all(0).tolist() == present.tolist(), gname
        for c in range(8):
            note = ("class set of the group: %d classes (n_classes_used); "
                    "pooled inside the repeat, mean over %d repeats"
                    % (int(present.sum()), N_REPEATS))
            if n_obs[c] == 0:
                rows.append(dict(
                    group_type=gtype, group=gname,
                    **{"class": cls_names[c]},
                    n_patients=0, recall_mean=NO_DATA, recall_sd=NO_DATA,
                    blocks_or_repeats_missing=N_REPEATS,
                    note="нет данных: класс отсутствует в группе (n=0); "
                         "в среднее не входит"))
            else:
                miss = int((~comp[:, c]).sum())
                rows.append(dict(
                    group_type=gtype, group=gname,
                    **{"class": cls_names[c]},
                    n_patients=int(n_obs[c]),
                    recall_mean=round(float(recs[:, c].mean()), 6),
                    recall_sd=round(float(recs[:, c].std(ddof=1)), 6),
                    blocks_or_repeats_missing=miss,
                    note=note + ("" if miss == 0 else
                                 "; repeats without this class: %d" % miss)))
        # group-level summary
        b_present = float(np.mean(recs[:, present].mean(0)))
        b_fixed8 = float(np.mean(recs.mean(0)))
        summary.append(dict(
            group_type=gtype, group=gname, model=model_name,
            n_patients=int(len(idx)), n_classes_used=int(present.sum()),
            classes_full_all_repeats=bool(comp.all()),
            composition_constant_all_repeats=bool(
                (comp.sum(0) == np.where(present, N_REPEATS, 0)).all()),
            strict_bacc_all_repeats=round(b_present, 6),
            strict_bacc_full_repeats=round(b_present, 6),
            strict_bacc_fixed8=round(b_fixed8, 6),
            n_repeats=N_REPEATS))
    return rows, summary


h2_rows, h2_sum = strict_table(pr_h2, "H2_RF_control", y466)
tech_rows, tech_sum = strict_table(pr_tech, "tech_RF_12col", y466)

h2_tab = pd.DataFrame(h2_rows)
tech_tab = pd.DataFrame(tech_rows)
h2_tab.to_csv(CHECKS / (PREFIX + "h2.csv"), index=False, encoding="utf-8")
tech_tab.to_csv(CHECKS / (PREFIX + "tech.csv"), index=False, encoding="utf-8")
p("[strict] %s rows=%d, %s rows=%d"
  % (PREFIX + "h2.csv", len(h2_tab), PREFIX + "tech.csv", len(tech_tab)))
for r in h2_sum:
    p("[strict H2] %-22s n=%3d classes=%d bacc=%.6f (fixed8 %.6f)"
      % (r["group"] + "/" + r["group_type"], r["n_patients"],
         r["n_classes_used"], r["strict_bacc_all_repeats"],
         r["strict_bacc_fixed8"]))
for r in tech_sum:
    p("[strict tech] %-22s n=%3d classes=%d bacc=%.6f (fixed8 %.6f)"
      % (r["group"] + "/" + r["group_type"], r["n_patients"],
         r["n_classes_used"], r["strict_bacc_all_repeats"],
         r["strict_bacc_fixed8"]))

# ==========================================================================
# delivered vs STRICT comparison (+ the "same class set" rule)
# ==========================================================================
block("delivered (mean over 50 blocks) vs STRICT (pooled per repeat)")

saved = pd.read_csv(OUT / "step15g_fix_qc_groups.csv")
pool = OUT / "step15g_fix_partial"
cmp_rows = []
for (gtype, gname), mask in groups.items():
    idx = np.flatnonzero(mask)
    y_g = y466[idx]
    present = np.bincount(y_g, minlength=8) > 0
    for mname in ("H2_RF_control", "tech_RF_12col"):
        srow = saved[(saved.group == gname) & (saved.model == mname)]
        delivered = float(srow.bacc_mean.iloc[0])
        delivered_blocks_missing = int(srow.blocks_missing_class.iloc[0])
        # delivered, restricted to the blocks whose TEST part carries the
        # whole class set of this group (the TZ "same class set" rule)
        csvp = pool / ("qcfix__%s__%s.csv" % (gname, mname))
        npzp = pool / ("qcfix__%s__%s.npz" % (gname, mname))
        df = pd.read_csv(csvp)
        pr = np.load(npzp)["preds"]
        full_blocks = []
        for k in range(pr.shape[0]):
            te = np.flatnonzero(pr[k] >= 0)
            if len(te) == 0:
                continue
            if set(y_g[te].tolist()) >= set(np.flatnonzero(present).tolist()):
                full_blocks.append(k)
        if full_blocks:
            delivered_full = round(float(df.bacc.iloc[full_blocks].mean()), 6)
        else:
            delivered_full = NO_DATA
        strict = [r for r in (h2_sum if mname == "H2_RF_control"
                              else tech_sum)
                  if r["group"] == gname][0]
        ref_file = (PREFIX + "h2.csv" if mname == "H2_RF_control"
                    else PREFIX + "tech.csv")
        cmp_rows.append(dict(
            group_type=gtype, group=gname, model=mname,
            n_patients=int(len(idx)),
            n_classes_used=int(present.sum()),
            classes_full_all_repeats=bool(strict["classes_full_all_repeats"]),
            composition_constant_all_repeats=bool(
                strict["composition_constant_all_repeats"]),
            delivered_bacc=round(delivered, 6),
            delivered_bacc_full_class_blocks=delivered_full,
            n_full_class_blocks="%d/50" % len(full_blocks),
            delivered_blocks_missing_class=delivered_blocks_missing,
            strict_bacc=strict["strict_bacc_all_repeats"],
            strict_bacc_all_repeats=strict["strict_bacc_all_repeats"],
            strict_bacc_full_repeats=strict["strict_bacc_full_repeats"],
            strict_bacc_fixed8=strict["strict_bacc_fixed8"],
            delta_strict_minus_delivered=round(
                strict["strict_bacc_all_repeats"] - delivered, 6),
            strict_recall_ref=ref_file + ":group=" + gname,
            comment=("STRICT: cite strict_bacc_all_repeats; it equals "
                     "strict_bacc_full_repeats because pooling inside the "
                     "repeat covers the whole group, so the class set is "
                     "identical in all 10 repeats "
                     "(composition_constant_all_repeats=True). "
                     "classes_full_all_repeats=False means the group does "
                     "not contain all 8 diagnoses (see n_classes_used) - "
                     "then the average is taken over the explicitly named "
                     "present classes and strict_bacc_fixed8 (absent "
                     "class counted 0) is shown for reference only. "
                     "delivered = mean of 50 block values from models "
                     "retrained on the group subset; "
                     "delivered_bacc_full_class_blocks restricts it to "
                     "the blocks whose test part carries the whole class "
                     "set of the group"),
        ))
        p("[cmp] %-22s %-14s delivered=%.6f strict=%.6f d=%+.6f "
          "full-blocks=%s/%s"
          % (gname, mname, delivered,
             strict["strict_bacc_all_repeats"],
             strict["strict_bacc_all_repeats"] - delivered,
             len(full_blocks), delivered_blocks_missing))

cmp_tab = pd.DataFrame(cmp_rows)
cmp_tab.to_csv(CHECKS / (PREFIX + "comparison.csv"), index=False,
               encoding="utf-8")
p("[cmp] saved %s (%d rows)" % (PREFIX + "comparison.csv", len(cmp_tab)))

# ==========================================================================
# deviations.csv: mark the fixed rows (old rows are kept)
# ==========================================================================
block("deviations.csv update")
dev_path = CHECKS / "deviations.csv"
dev = pd.read_csv(dev_path)
n_before = len(dev)

strict_txt = ("FIXED by itnt_qc_groups_strict: full-cohort OOF pooled "
              "inside each of the 10 repeats (one prediction per patient) "
              "and only then split into the fixed QC groups; per-class "
              "tables with n and 'нет данных' written to "
              "itnt_qc_groups_strict_h2.csv / _tech.csv, numbers compared "
              "with the delivered table in itnt_qc_groups_strict_"
              "comparison.csv (cite the STRICT columns)")

new_rows = pd.DataFrame([
    dict(check="groups.pool_before_split",
         expectation=("combine predictions inside a repeat first, THEN "
                      "split by groups (TZ 07/NCC)"),
         fact=strict_txt,
         status="FIXED_STRICT",
         influence=("the delivered step15g_fix_qc_groups.csv keeps its "
                    "original status (see the DEVIATION row above); for "
                    "the article use itnt_qc_groups_strict_comparison.csv "
                    "STRICT columns - deltas vs delivered reach +0.148 "
                    "(H2, saturation>5%) and -0.177 (tech, "
                    "saturation>5%); other groups move by -0.031..+0.024")),
    dict(check="groups.per_class_recall",
         expectation=("recall for every diagnosis with the number of "
                      "observations; absent class = 'нет данных'"),
         fact=("FIXED: itnt_qc_groups_strict_h2.csv and _tech.csv hold "
               "6 groups x 8 classes with n_patients, recall_mean, "
               "recall_sd, blocks_or_repeats_missing; an absent class "
               "(SCC in saturation>5%, n=0) is written as 'нет данных' "
               "and excluded from the mean"),
         status="FIXED_STRICT",
         influence=("the delivered table still has no per-class recall; "
                    "quote the strict tables in the article")),
])
have = set(zip(dev.check, dev.status))
new_rows = new_rows[[ (r["check"], r["status"]) not in have
                      for r in new_rows.to_dict("records")]]
if len(new_rows):
    dev = pd.concat([dev, new_rows], ignore_index=True)

mask_bm = dev.check == "groups.blocks_missing_class"
dev.loc[mask_bm, "influence"] = (
    "medium: the group BAcc is not a fixed-8-class mean; for group "
    "subsets some blocks inevitably miss a class (17/18/50 of 50) - this "
    "cannot be removed while metrics are computed per block; it is "
    "handled by (a) the STRICT pooled tables where the class set of a "
    "group is constant over all repeats and (b) explicit n_classes_used / "
    "n_patients markers per class; keep DEVIATION for the delivered table")
dev.to_csv(dev_path, index=False, encoding="utf-8")
p("[dev] deviations.csv %d -> %d rows; FIXED_STRICT rows=%d; "
  "blocks_missing_class status=%s"
  % (n_before, len(dev),
     int((dev.status == "FIXED_STRICT").sum()),
     dev.loc[mask_bm, "status"].tolist()))

# ==========================================================================
# experiments_log.md
# ==========================================================================
def _cmp_txt(model):
    sub = cmp_tab[cmp_tab.model == model]
    return "; ".join(
        "%s: %.4f vs %.4f (%+.4f)"
        % (r.group, r.strict_bacc_all_repeats, r.delivered_bacc,
           r.delta_strict_minus_delivered) for r in sub.itertuples())


h2_txt = _cmp_txt("H2_RF_control")
tech_txt = _cmp_txt("tech_RF_12col")

entry = rf"""

---

### 18.12.2026 - ИТНТ: раздел 07, строгие группы (pooled-повтор -> группы)

| Поле | Значение |
|---|---|
| experiment_id | `itnt_qc_groups_strict` |
| Дата | 18.12.2026 |
| Задача | Доработка отклонения `groups.pool_before_split`: таблицы групп NCC / площадь / насыщение СТРОГО по ТЗ — объединение прогнозов в пределах повтора ДО разбиения по группам, полнота по каждому диагнозу с числом наблюдений, «нет данных» при отсутствии класса, усреднение по явно названному одинаковому составу классов. |
| Модели (когорта 466, исключение 675495) | H2 = полно-когортный OOF RF+H2 из кэша `step15g_fix_partial/skinfix__H2_control.npz` (50×466, каждый пациент ровно 10 раз, только чтение); tech = RF на 12 техпризнаках `patient_audit` (медиан-импьютация и scaler на train каждого блока, RF 200 деревьев, balanced, seed=42, n_jobs=4), 50 блоков, OOF закеширован в `itnt_qc_groups_strict_tech_oof.npz`. |
| Строгие числа H2 (STRICT vs delivered) | {h2_txt} |
| Строгие числа tech (STRICT vs delivered) | {tech_txt} |
| Правило одинакового состава | внутри повтора pooled покрывает всю группу → состав классов одинаков во всех 10 повторах (`composition_constant_all_repeats=True` у всех групп), поэтому strict_bacc_all_repeats == strict_bacc_full_repeats; `classes_full_all_repeats=False` только у насыщения>5% (в группе 7 классов, SCC отсутствует) — там среднее по явно названным присутствующим классам с `n_classes_used=7`, а `strict_bacc_fixed8` (отсутствующий класс = 0) дан справочно; у delivered те же числа получены средним по 50 блокам, где полный состав группы только в n_full_class_blocks блоках (колонки `delivered_bacc_full_class_blocks`, `n_full_class_blocks`). |
| «нет данных» | SCC в группе насыщения>5% (n=0) → строка `нет данных`, в среднее не входит (2 строки: H2 и tech). |
| Статус отклонений | `groups.pool_before_split` → **FIXED_STRICT** (старая строка DEVIATION сохранена, добавлена строка-результат); `groups.per_class_recall` → **FIXED_STRICT**; `groups.blocks_missing_class` остаётся **DEVIATION** (для групп неизбежно при подсчёте по блокам, решается пометками n_classes_used и строгими pooled-таблицами). |
| Что цитировать в статье | `itnt_qc_groups_strict_comparison.csv`, колонки STRICT (`strict_bacc_all_repeats`); delivered-числа из `step15g_fix_qc_groups.csv` приводить только с пометкой «среднее по 50 блокам, RF обучен на выборке группы». |
| Выходы | `itnt_audit/checks/itnt_qc_groups_strict_h2.csv`, `itnt_qc_groups_strict_tech.csv`, `itnt_qc_groups_strict_comparison.csv`, `itnt_qc_groups_strict_tech_oof.npz`, обновлён `deviations.csv`; скрипт `normalisation/itnt_qc_groups_strict.py`. |
| Источники | только чтение: `results_step1/` (patient_audit, step25a_roi_manifest, splits.json, step15g_fix_qc_groups, step15g_fix_partial/qcfix_*), `skin_norm/skin_spectra_v2.csv`, `alignment_comprehensive_comparison.csv`. |
"""
log_path = ROOT / "experiments_log.md"
log_txt = log_path.read_text(encoding="utf-8")
if "itnt_qc_groups_strict" in log_txt:
    p("[log] experiments_log.md already has the itnt_qc_groups_strict "
      "entry - not appended again")
else:
    with open(log_path, "a", encoding="utf-8") as fh:
        fh.write(entry)
    p("[log] experiments_log.md appended (experiment_id="
      "itnt_qc_groups_strict)")
p("[done] strict tables written, deviations updated")
