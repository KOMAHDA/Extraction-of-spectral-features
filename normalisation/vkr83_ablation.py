# -*- coding: utf-8 -*-
r"""VKR stage 8.3 (second part): ablation of the W feature set (plan 8.3).

Plan text (VKR_TZ_volny7-9_24-12-2026.txt, section 8.3, lines 143-146):
  "Dlya W sravnit polnyy nabor s 64 chastotami bez dobavok i otdelno s
   tremya svodnymi pokazatelyami. Ispolzovat' odni i te zhe obuchennye
   slovari, obuchat' zanovo tol'ko les. Proverit', kakie klassy terpyat
   polnotu. Pri nalichii tol'ko gotovykh chastot snachala proverit'
   khranenie priznakov otdel'no po vneshnim chastyam."

THREE VARIANTS (identical learned dictionaries / pools / PCA from the
step20b_fix cache; ONLY the forest is retrained, on a column subset of the
SAME 467 x 67 matrix F64 of the fold):
  full67        F64[:, 0:67]  = 64 cluster frequencies + 3 summary stats
                                (control: must reproduce W = bosw_only K64
                                RF, mean bacc 0.3606 on 50 parts)
  freqs_only64  F64[:, 0:64]  = 64 frequencies WITHOUT the 3 stats
  stats_only3   F64[:, 64:67] = entropy + median dist + p90 dist ONLY

FIRST (TZ: "snachala proverit' khranenie priznakov"): the feature-storage
check over the 50 external parts is executed BEFORE any model fitting and
written to vkr_next/audit/feature_storage_check.csv.

RULES: itnt_audit/ and results_step1/step20b_fix_cache/ are READ-ONLY
(original run preserved); the dataset is READ-ONLY. Everything new goes to
  vkr_next/metrics/       representation_ablation.csv,
                          representation_ablation_summary.csv,
                          representation_ablation_tests.csv,
                          representation_ablation_contributions.csv
  vkr_next/audit/         feature_storage_check.csv
  vkr_next/configs/       w_ablation.yaml (written BEFORE the run)
  experiments_log.md      one entry, experiment_id=vkr83_ablation
NEVER pick a "best" variant: the ablation is a RESEARCH analysis of the
source of the gain, not one of the five main tests; if the gain is
unstable, W stays the reference (TZ 8.3).

Statistics (family = exactly 2 paired tests, Holm INSIDE the family):
  d_i = bacc(variant_i) - bacc(full67_i) over 50 external parts
  s2 = var(d, ddof=1);  SE = sqrt((1/m + q) * s2), m=50, df=49,
  q = 0.2500021505 (itnt_audit/metrics/paired_tests.csv)
  t = d_mean / SE;  p = 2*sf(|t|, 49);  CI95 = d_mean +/- t(.975,49)*SE
  delta_pp = 100 * d_mean;  sign_10repeats = sign of d_mean in each of the
  10 repeats (5 parts each).

Control gate: full67 must reproduce step20b_fix_folds.csv (variant=
bosw_only, K=64, RF) with max|delta| <= 1e-6 (csv rounded to 1e-6);
otherwise the script STOPS before any test.

Run from normalisation/:
  ..\venv\Scripts\python.exe -u vkr83_ablation.py
  options: --stage check,run,tests,log (default: all)
Prints are ASCII-only. RF uses n_jobs=4.
"""
import argparse
import time
import warnings

import numpy as np
import pandas as pd
from scipy import stats as sps
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             f1_score)
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests

import step1_protocol as s1

warnings.filterwarnings("ignore")

ap = argparse.ArgumentParser()
ap.add_argument("--stage", default="check,run,tests,log")
a = ap.parse_args()
STAGES = [t.strip() for t in a.stage.split(",") if t.strip()]


def want(name):
    return "all" in STAGES or name in STAGES


OUT = s1.RESULTS_DIR                      # normalisation/results_step1
SRC_CACHE = OUT / "step20b_fix_cache"     # ORIGINAL run cache: READ-ONLY
VKR = OUT.parent.parent / "vkr_next"     # new outputs (project root)
MET = VKR / "metrics"
AUD = VKR / "audit"
CFG = VKR / "configs"
LOGBOOK = OUT.parent.parent / "experiments_log.md"
SEED = s1.SEED                            # 42
K = 64
N_STAT = 3                                # entropy, median dist, p90 dist
N_FEAT = K + N_STAT                       # 67
VARIANTS = ("full67", "freqs_only64", "stats_only3")
PAIRS = (("freqs_only64", "full67"), ("stats_only3", "full67"))
FAMILY = "vkr83_w_ablation_2pairs"
M = 50
Q = 0.25000215050680274                   # paired_tests.csv (mean n_test/n_train)
Q_TZ = 0.2500021505                       # TZ display value
REF_BACC = 0.3606                         # W = bosw_only K64 RF
TOL_CTRL = 1e-6                           # folds csv rounded to 1e-6
EXPERIMENT_ID = "vkr83_ablation"


def p(msg):
    print(str(msg).encode("ascii", "replace").decode("ascii"), flush=True)


t_start = time.time()
_stage_t = [t_start]


def stage(msg):
    now = time.time()
    p("[t+%.0fs, stage %.0fs] %s" % (now - t_start, now - _stage_t[0], msg))
    _stage_t[0] = now


def make_rf():
    return RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                  random_state=SEED, n_jobs=4)


# ------------------------------------------------------------------ dirs ---
for d in (MET, AUD, CFG):
    d.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------- config gate --------
CFG_PATH = CFG / "w_ablation.yaml"
assert CFG_PATH.exists(), "w_ablation.yaml must exist BEFORE the run"
cfg_txt = CFG_PATH.read_text(encoding="utf-8")
for token in ("full67", "freqs_only64", "stats_only3", "0.2500021505",
              "Holm", "forest_refit: true"):
    assert token in cfg_txt, "config misses pre-registered token: %s" % token
p("[config] vkr_next/configs/w_ablation.yaml verified (written before run)")

# ------------------------------------------------------------------ data ---
ids, X, y, le = s1.load_all()
assert len(ids) == 467 and len(set(ids)) == 467, len(ids)
classes = list(le.classes_)
assert len(classes) == 8, classes
splits = s1.get_splits(y, OUT / "splits.json")
assert len(splits) == M, len(splits)
p("[data] ids=%d classes=%s, 50 splits loaded" %
  (len(ids), ",".join(classes)))

W_REF = pd.read_csv(OUT / "step20b_fix_folds.csv")
W_REF = W_REF[(W_REF.variant == "bosw_only") & (W_REF.K == K) &
              (W_REF.model == "RF")].sort_values("split")
assert len(W_REF) == M, len(W_REF)
p("[ref] W (bosw_only K64 RF) read: %d parts, mean bacc=%.6f"
  % (len(W_REF), W_REF.bacc.mean()))


# ------------------------------------------- stage: feature storage check ----
def storage_check():
    """TZ: 'snachala proverit' khranenie priznakov otdel'no po vneshnim
    chastyam'. Which feature arrays are stored per external part, with what
    dimension. Written BEFORE any model fitting."""
    rows = []
    for k in range(M):
        path = SRC_CACHE / ("fold%02d.npz" % k)
        if path.exists():
            z = np.load(path)
            for key in ("F%d" % K, "F32", "F16"):
                if key in z:
                    arr = z[key]
                    rows.append(dict(
                        part=k,
                        source_file="step20b_fix_cache/fold%02d.npz::%s"
                                    % (k, key),
                        n_features=int(arr.shape[1]),
                        present=bool(arr.shape == (len(ids), int(key[1:]) + 3)
                                     and not np.isnan(arr).any())))
                else:
                    rows.append(dict(
                        part=k,
                        source_file="step20b_fix_cache/fold%02d.npz::%s"
                                    % (k, key),
                        n_features=0, present=False))
        else:
            for key in ("F%d" % K, "F32", "F16"):
                rows.append(dict(
                    part=k,
                    source_file="step20b_fix_cache/fold%02d.npz::%s"
                                % (k, key),
                    n_features=0, present=False))
    df = pd.DataFrame(rows)
    assert len(df) == M * 3, len(df)
    used = df[df.source_file.str.contains("::F%d" % K)]
    assert len(used) == M and used.present.all(), \
        "F%d not stored for every external part" % K
    df.to_csv(AUD / "feature_storage_check.csv", index=False)
    p("[storage] vkr_next/audit/feature_storage_check.csv: %d rows; "
      "F%d present in %d/%d parts, n_features=%d (file-per-part: foldXX.npz, "
      "shared pool pixel_pool_fix.npz)"
      % (len(df), K, int(used.present.sum()), M, int(used.n_features.iloc[0])))
    p("[storage] verdict: features ARE stored per external part -> "
      "no rebuild from raw pools needed")
    stage("feature storage check")
    return df


# ------------------------------------------------------------ evaluation -----
def eval_variant(variant, full_pred_by_split, metrics=True):
    """RF on the column subset of the SAME cached F64, 50 parts.

    Returns (rows, pred_by_split). full67 is computed FIRST so the other
    variants can measure the share of changed answers against it.
    """
    rows, pred_by_split = [], {}
    t0 = time.time()
    for k in range(M):
        z = np.load(SRC_CACHE / ("fold%02d.npz" % k))     # READ-ONLY
        F = z["F%d" % K]
        assert F.shape == (len(ids), N_FEAT) and not np.isnan(F).any(), \
            (k, F.shape)
        if variant == "full67":
            Mx = F
        elif variant == "freqs_only64":
            Mx = F[:, :K]
        else:
            assert variant == "stats_only3", variant
            Mx = F[:, K:]
        tr, te = splits[k]
        sc = StandardScaler().fit(Mx[tr])                 # train only
        mdl = make_rf().fit(sc.transform(Mx[tr]), y[tr])  # forest ONLY
        pred = mdl.predict(sc.transform(Mx[te]))
        true = np.array(classes)[y[te]]
        pred_s = np.array(classes)[pred]
        row = dict(split=k,
                   acc=accuracy_score(true, pred_s),
                   bacc=balanced_accuracy_score(true, pred_s),
                   f1=f1_score(true, pred_s, average="macro",
                               zero_division=0))
        if variant == "full67":
            row["changed_vs_full"] = 0.0
        else:
            ref = full_pred_by_split[k]
            assert sorted(ref) == sorted(te.tolist()), k
            row["changed_vs_full"] = float(
                np.mean([ref[i] != int(c)
                         for i, c in zip(te, pred)]))
        rows.append(row)
        pred_by_split[k] = {int(i): int(c) for i, c in zip(te, pred)}
    p("[clf] %s: %d parts bacc=%.4f f1=%.4f changed=%.4f (%.0fs)" %
      (variant, len(rows), np.mean([r["bacc"] for r in rows]),
       np.mean([r["f1"] for r in rows]),
       np.mean([r["changed_vs_full"] for r in rows]), time.time() - t0))
    return rows, pred_by_split


def run_stage():
    """3 variants x 50 parts + CONTROL gate against step20b_fix_folds."""
    rows_all, preds = [], {}
    for v in VARIANTS:
        r, pr = eval_variant(v, preds.get("full67"))
        rows_all += [dict(variant=v, **row) for row in r]
        preds[v] = pr
    df = pd.DataFrame(rows_all)
    assert len(df) == len(VARIANTS) * M, len(df)
    assert not df.duplicated(["variant", "split"]).any()
    df.round(6).to_csv(MET / "representation_ablation.csv", index=False)
    p("[save] vkr_next/metrics/representation_ablation.csv (%d rows)" %
      len(df))

    # ---- CONTROL: full67 must reproduce W (step20b_fix_folds.csv) --------
    f67 = df[df.variant == "full67"].sort_values("split")
    ref = W_REF.sort_values("split")
    assert (f67.split.values == ref.split.values).all()
    deltas = {}
    for met in ("acc", "bacc", "f1"):
        deltas[met] = float(np.max(np.abs(f67[met].values - ref[met].values)))
    max_d = max(deltas.values())
    mean_b = float(f67.bacc.mean())
    p("[control] full67 vs W (bosw_only K64 RF): max|delta| acc=%.3e "
      "bacc=%.3e f1=%.3e; mean bacc=%.6f vs ref %.4f (delta %+.2e)"
      % (deltas["acc"], deltas["bacc"], deltas["f1"], mean_b, REF_BACC,
         mean_b - REF_BACC))
    if max_d > TOL_CTRL or abs(mean_b - REF_BACC) > 5e-5:
        p("[control] FAILED to reproduce W - diagnostics:")
        p("  columns used: F64[:, 0:67] (order exactly as cached; the "
          "first 64 = frequencies, last 3 = entropy/median/p90)")
        p("  pool/dictionary version: cache step20b_fix_v1_no_padding "
          "(fold files read READ-ONLY, never refit)")
        p("  RF: n_estimators=200, class_weight=balanced, random_state=42, "
          "n_jobs=4; scaler=StandardScaler fit on train only "
          "(all as in step20b_fix.py)")
        p("  max|delta|=%e vs tolerance %e; mean bacc delta=%e"
          % (max_d, TOL_CTRL, mean_b - REF_BACC))
        raise SystemExit("[control] W NOT reproduced - run aborted before "
                         "any test (fix the mismatch first)")
    p("[control] PASSED: full67 reproduces W, max|delta|=%.2e <= %.0e"
      % (max_d, TOL_CTRL))
    stage("ablation run + control")
    return df, preds


# --------------------------------------------------------------- tests ------
def repeats_sign(d):
    """Sign of d_mean inside each of the 10 repeats (5 parts each)."""
    out = []
    for r in range(10):
        m = float(np.mean(d[r * 5:(r + 1) * 5]))
        out.append("+" if m > 0 else ("-" if m < 0 else "0"))
    return " ".join(out)


def tests_stage(df):
    """2 paired tests on bacc, Holm inside the family of 2 (TZ config)."""
    wide = df.pivot(index="split", columns="variant",
                    values="bacc").sort_index()
    assert wide.shape == (M, len(VARIANTS)), wide.shape
    rows = []
    for va, vb in PAIRS:
        d = wide[va].values - wide[vb].values
        assert len(d) == M, len(d)
        s2 = float(d.var(ddof=1))
        se = float(np.sqrt((1.0 / M + Q) * s2))
        dm = float(d.mean())
        t = dm / se
        dfree = M - 1
        pv = float(2 * sps.t.sf(abs(t), dfree))
        tc = float(sps.t.ppf(0.975, dfree))
        rows.append(dict(
            pair="%s-%s" % (va, vb), m=M, s2=s2, se=se, t=t, df=dfree,
            p=pv, ci_low=dm - tc * se, ci_high=dm + tc * se,
            delta=dm, delta_pp=100.0 * dm,
            sign_10repeats=repeats_sign(d)))
    tst = pd.DataFrame(rows)
    tst["p_holm"] = multipletests(tst.p.values, method="holm")[1]
    tst = tst[["pair", "m", "s2", "se", "t", "df", "p", "p_holm",
               "ci_low", "ci_high", "delta", "delta_pp",
               "sign_10repeats"]]
    assert len(tst) == 2, len(tst)
    assert (tst.p_holm + 1e-15 >= tst.p).all() and (tst.p_holm <= 1).all()
    # FULL precision - no rounding on purpose (p in scientific notation)
    tst.to_csv(MET / "representation_ablation_tests.csv", index=False)
    p("[save] vkr_next/metrics/representation_ablation_tests.csv (2 rows, "
      "family=%s, Holm inside 2 tests)" % FAMILY)
    for r in tst.itertuples():
        p("[test] %s: s2=%.10g se=%.10g t=%.6f p=%.10e p_holm=%.10e "
          "CI95=[%.6f, %.6f] delta=%+.6f (%+.3f pp) signs: %s"
          % (r.pair, r.s2, r.se, r.t, r.p, r.p_holm, r.ci_low, r.ci_high,
             r.delta, r.delta_pp, r.sign_10repeats))
    return tst


# ---------------------------------------------------- summary + classes -----
def class_recalls(preds):
    """Per-part recall of the 8 classes for every variant (nan if a class
    is absent from the part's test set) + 10-repeat means."""
    rec = {v: np.full((M, len(classes)), np.nan) for v in VARIANTS}
    for v in VARIANTS:
        for k in range(M):
            _, te = splits[k]
            true = y[te]
            pr = np.array([preds[v][k][int(i)] for i in te])
            for c in range(len(classes)):
                m = true == c
                if m.any():
                    rec[v][k, c] = float((pr[m] == c).mean())
    # 10 repeats x 5 parts: mean of the 5 per-part recalls per repeat
    rec_r10 = {v: np.nanmean(rec[v].reshape(10, 5, len(classes)), axis=1)
               for v in VARIANTS}
    for v in VARIANTS:
        assert np.isfinite(rec[v]).all(), \
            "%s: class missing in some part (stratified 5-fold expects all)" % v
    return rec, rec_r10


def summary_stage(df, rec):
    rows = []
    for v in VARIANTS:
        g = df[df.variant == v].sort_values("split")
        assert len(g) == M, (v, len(g))
        row = dict(variant=v, n_parts=M,
                   acc_mean=float(g.acc.mean()),
                   bacc_mean=float(g.bacc.mean()),
                   bacc_std=float(g.bacc.std(ddof=1)),
                   f1_mean=float(g.f1.mean()),
                   changed_vs_full_mean=float(g.changed_vs_full.mean()),
                   changed_vs_full_total=float(
                       np.sum([len(splits[k][1]) *
                               float(g[g.split == k].changed_vs_full.iloc[0])
                               for k in range(M)]) /
                       np.sum([len(splits[k][1]) for k in range(M)])))
        for j, c in enumerate(classes):
            row["recall_%s" % c] = float(np.nanmean(rec[v][:, j]))
        rows.append(row)
    summ = pd.DataFrame(rows)
    assert len(summ) == 3, len(summ)
    summ.round(6).to_csv(MET / "representation_ablation_summary.csv",
                         index=False)
    p("[save] vkr_next/metrics/representation_ablation_summary.csv "
      "(%d rows)" % len(summ))
    cols = ["variant", "bacc_mean", "f1_mean",
            "recall_%s" % classes[0]] + \
           ["recall_%s" % c for c in classes[1:]] + \
           ["changed_vs_full_mean"]
    p(summ[cols].round(4).to_string(index=False))
    return summ


def contributions_stage(df, rec, rec_r10, tst):
    """Class contribution to d(BAcc): sum_check must equal the test delta
    (per-part bacc = mean recall over the 8 classes present -> the class
    contribution is mean over parts of d_recall/8)."""
    wide = df.pivot(index="split", columns="variant", values="bacc")
    rows = []
    for va, vb in PAIRS:
        delta = float((wide[va] - wide[vb]).mean())
        contribs = []
        for j, c in enumerate(classes):
            dr = rec[va][:, j] - rec[vb][:, j]
            contribs.append(float(np.mean(dr) / len(classes)))
        s = float(np.sum(contribs))
        assert abs(s - delta) <= 1e-9, (va, vb, s, delta)
        for j, c in enumerate(classes):
            dr = rec[va][:, j] - rec[vb][:, j]
            rows.append(dict(
                pair="%s-%s" % (va, vb), class_=c,
                recall_full67=float(np.nanmean(rec["full67"][:, j])),
                recall_freqs_only64=float(np.nanmean(
                    rec["freqs_only64"][:, j])),
                recall_stats_only3=float(np.nanmean(
                    rec["stats_only3"][:, j])),
                recall_variant_r10=float(np.nanmean(rec_r10[va][:, j])),
                recall_full67_r10=float(np.nanmean(
                    rec_r10["full67"][:, j])),
                d_recall=float(np.mean(dr)),
                contribution=contribs[j],
                sum_check=s, delta=delta,
                sum_check_minus_delta=s - delta))
    ctr = pd.DataFrame(rows)
    assert len(ctr) == len(PAIRS) * len(classes), len(ctr)
    assert ctr.sum_check_minus_delta.abs().max() <= 1e-9
    ctr.round(10).to_csv(MET / "representation_ablation_contributions.csv",
                         index=False)
    p("[save] vkr_next/metrics/representation_ablation_contributions.csv "
      "(%d rows, max|sum_check-delta|=%.2e)"
      % (len(ctr), ctr.sum_check_minus_delta.abs().max()))
    for va, vb in PAIRS:
        g = ctr[ctr.pair == "%s-%s" % (va, vb)]
        g = g.assign(abs_c=g.contribution.abs()).sort_values(
            "abs_c", ascending=False)
        p("[classes] %s-%s (delta=%+.6f, sum_check ok): %s"
          % (va, vb, float(g.delta.iloc[0]),
             "; ".join("%s rec_f=%.3f d=%+.3f c=%+.5f"
                       % (r.class_, r.recall_full67, r.d_recall,
                          r.contribution) for r in g.itertuples())))
    return ctr


# ------------------------------------------------------------------ log -----
def log_stage(df, summ, tst, ctr):
    if EXPERIMENT_ID in LOGBOOK.read_text(encoding="utf-8"):
        p("[log] experiment_id=%s already in experiments_log.md - "
          "NOT appending a duplicate" % EXPERIMENT_ID)
        return
    f67 = df[df.variant == "full67"]
    ctrl_max = float(np.max(np.abs(
        f67.sort_values("split").bacc.values -
        W_REF.sort_values("split").bacc.values)))
    var_txt = "; ".join(
        "%s bacc=%.4f f1=%.4f recMM=%.3f changed=%.3f" %
        (r.variant, r.bacc_mean, r.f1_mean,
         getattr(r, "recall_MM", np.nan),
         r.changed_vs_full_mean) for r in summ.itertuples())
    test_txt = "; ".join(
        "%s d=%+.6f (%+.3f pp) SE=%.6f t=%.4f p=%.6e p_Holm=%.6e "
        "CI95=[%+.6f, %+.6f] signs %s" %
        (r.pair, r.delta, r.delta_pp, r.se, r.t, r.p, r.p_holm,
         r.ci_low, r.ci_high, r.sign_10repeats)
        for r in tst.itertuples())
    lost = {}
    for r in ctr.itertuples():
        lost.setdefault(r.pair, []).append((abs(r.d_recall), r))
    lost_txt = []
    for pair, items in lost.items():
        items.sort(key=lambda x: -x[0])
        top = ", ".join("%s d_recall=%+.3f" % (r.class_, r.d_recall)
                        for _, r in items[:3])
        lost_txt.append("%s: biggest recall drops -> %s" % (pair, top))
    entry = f"""
---

### 24.12.2026 - ВКР 8.3 (часть 2): ablation признаков W (64 частоты vs 3 сводных показателя)

| Поле | Значение |
|---|---|
| experiment_id | `{EXPERIMENT_ID}` |
| Дата | 24.12.2026 |
| ТЗ | ВКР_ТЗ_волны7-9, раздел 8.3 (строки 143-146), абзац «Для W…» |
| Скрипт | `normalisation/vkr83_ablation.py` |
| Проверка хранения (до расчётов) | `vkr_next/audit/feature_storage_check.csv`: признаки лежат ФАЙЛ-НА-ФОЛД (`step20b_fix_cache/foldXX.npz`), по одному файлу на каждую из 50 внешних частей; `F64` = 467×67 (64 частоты + 3 сводных), `F32`=467×35, `F16`=467×19; пул `pixel_pool_fix.npz` общий; пересборка из пулов НЕ потребовалась |
| Конфигурация ДО расчётов | `vkr_next/configs/w_ablation.yaml` (3 варианта, одни и те же словари/пулы/PCA из кэша, обучается заново только лес; семейство 2 парных тестов с Холмом; m=50, q=0.2500021505, df=49, seed=42) |
| Варианты (mean BAcc / F1 / recall_MM / доля смен ответов) | {var_txt} |
| Контроль W | full67 воспроизводит bosw_only K64 RF (step20b_fix_folds.csv): max\\|Δ\\| bacc = {ctrl_max:.2e} (допуск 1e-6), mean BAcc {float(f67.bacc.mean()):.6f} vs 0.3606 |
| Парные тесты (bacc, 50 частей, семейство из 2, Холм внутри) | {test_txt} |
| Какие классы теряют полноту | {'; '.join(lost_txt)} |
| Природа анализа | ablation — исследовательский анализ источника прироста, НЕ один из пяти основных тестов; лучший вариант НЕ выбирается, при нестабильном приросте W остаётся ориентиром (ТЗ 8.3) |
| Выходы | `vkr_next/metrics/representation_ablation{{,_summary,_tests,_contributions}}.csv`, `vkr_next/audit/feature_storage_check.csv`, `vkr_next/configs/w_ablation.yaml` |
| Ограничения | `itnt_audit/`, `results_step1/step20b_fix_cache/` и датасет — только чтение (исходный запуск сохранён); сравнение H с H1 выполняется отдельным агентом и здесь не затрагивается |
"""
    with open(LOGBOOK, "a", encoding="utf-8") as f:
        f.write(entry)
    p("[save] experiments_log.md: experiment_id=%s appended (exactly one)"
      % EXPERIMENT_ID)


# ------------------------------------------------------------------ main ----
if want("check"):
    storage_check()

df = preds = None
if want("run"):
    df, preds = run_stage()
if df is None and (MET / "representation_ablation.csv").exists():
    df = pd.read_csv(MET / "representation_ablation.csv")
    p("[load] representation_ablation.csv reloaded (%d rows, rounded to "
      "1e-6 as saved)" % len(df))

if want("tests") and df is not None:
    if preds is None:
        # prediction maps are needed for the changed-shares and the class
        # recalls; rebuild them from the same read-only cache
        for v in VARIANTS:
            _, pr = eval_variant(v, preds.get("full67"))
            preds[v] = pr
    tst = tests_stage(df)
    rec, rec_r10 = class_recalls(preds)
    summ = summary_stage(df, rec)
    ctr = contributions_stage(df, rec, rec_r10, tst)
    if want("log"):
        log_stage(df, summ, tst, ctr)

p("\n[done] total %.0fs" % (time.time() - t_start))
