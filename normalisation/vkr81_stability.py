# -*- coding: utf-8 -*-
r"""VKR stage 8.1: stability of the K=64 BoSW dictionary (plan wave 8, 8.1).

Plan text (ВКР_ТЗ_волны7-9_24-12-2026.txt, section 8.1, lines 120-131):
  "Для K = 64 использовать первые три полных повтора по splits.json. Сохранить
   исходный запуск. Поочерёдно заменить только seed отбора пикселей и только
   seed кластеризации на два заранее заданных значения, например 17 и 73.
   Зафиксировать seed леса и PCA. Итого 5 конфигураций x 15 частей, включая
   контроль. Брать до 1000 реальных спектров пациента без нулевого дополнения.
   PCA и центры кластеров обучать внутри каждой обучающей части. Собрать
   среднюю BAcc, диапазон по seed, долю сменившихся ответов и полноту
   меланомы. Сравнивать с W и H на тех же 15 частях. Не выбирать лучший seed.
   Если знак W - H меняется или разброс средних BAcc превышает 0,01,
   повторить всю зафиксированную сетку на 50 частях. Иначе ограничиться
   описанием пилота. Разброс оценивать отдельно для двух факторов."

5 CONFIGURATIONS (all K=64, RF seed=42 and PCA seed=42 FIXED as in the
original step20b_fix run; the base seed of ONE factor is replaced by 17/73):
  control        pool base seed 42 + km base seed 42 (original run, READ from
                 step20b_fix_cache / step20b_fix_folds / step20b_fix_oof,
                 NEVER recomputed)
  pool_seed_17   ONLY the pixel-subsample base seed -> 17
                 (rng = default_rng(17 + pid); per-patient structure of the
                 original default_rng(42 + pid) kept; <=1000 REAL spectra,
                 no padding), km base seed stays 42
  pool_seed_73   ONLY the pixel-subsample base seed -> 73, km base 42
  km_seed_17     ONLY the MiniBatchKMeans random_state base -> 17
                 (random_state = 17 + split, mirroring the original
                 42 + split), pool as control
  km_seed_73     km random_state base -> 73 + split, pool as control
So in both factors ONLY the seed value changes; every other structure
(per-patient pool rng, per-split km rng, PCA seed, RF seed, protocol) is
identical to control.

Mechanics inherited from step20b_fix.py (read-only reference):
  pool: n = min(1000, N) REAL mask pixels per patient, row-wise SNV
        (std + 1e-12), float32, NO zero-padding;
  per outer fold: PCA(10, random_state=42) fit on the REAL pixels of the
        TRAIN patients only -> MiniBatchKMeans(64, n_init=10,
        random_state=km_base + split) fit on the train PC scores ->
        K+3 = 67 patient features (fractions summing to 1 over REAL pixels
        only, entropy, median and p90 distance to the nearest centroid);
  RF: RandomForestClassifier(200, class_weight="balanced",
        random_state=42, n_jobs=4) on StandardScaler fit on train only.

RULES: itnt_audit/ and results_step1/step20b_fix_cache/ are READ-ONLY;
the dataset and pixels/ are READ-ONLY. Everything new goes to
  vkr_next/metrics/       stability.csv, stability_summary.csv,
                          stability_gate.md
  vkr_next/configs/       vkr81_stability_config.json, stability_gate.json
  vkr_next/logs/          vkr81_stability_run.log
  results_step1/vkr81_cache/   own rebuild cache (pools, per-split features,
                          per-config OOF predictions) -> restart-safe
Never pick a "best" seed; all 5 configurations are equal; no selection.

Outputs:
  vkr_next/metrics/stability.csv          (scope, config, split, acc, bacc, f1,
                                           recall_MM, pool_seed, km_seed_base)
  vkr_next/metrics/stability_summary.csv  5 configs + W/H reference rows +
                                           factor spread rows, per scope
  vkr_next/metrics/stability_gate.md      gate criterion + observed values +
                                           decision, written BEFORE any
                                           possible full-50 run
  experiments_log.md                      one entry, experiment_id=vkr81_stability

Run from normalisation/:
  ..\venv\Scripts\python.exe -u vkr81_stability.py
  options: --stage pilot,gate,full50,log (default: all)
Prints are ASCII-only. RF uses n_jobs=4.
"""
import argparse
import gc
import hashlib
import json
import platform
import time
import warnings

import numpy as np
import pandas as pd
import sklearn
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             f1_score)
from sklearn.preprocessing import StandardScaler

import step1_protocol as s1

warnings.filterwarnings("ignore")

ap = argparse.ArgumentParser()
ap.add_argument("--stage", default="pilot,gate,full50,log")
a = ap.parse_args()
STAGES = [t.strip() for t in a.stage.split(",") if t.strip()]


def want(name):
    return "all" in STAGES or name in STAGES


OUT = s1.RESULTS_DIR                      # normalisation/results_step1
SRC_CACHE = OUT / "step20b_fix_cache"     # ORIGINAL run cache: READ-ONLY
CACHE = OUT / "vkr81_cache"               # NEW own rebuild cache
VKR = OUT.parent / "vkr_next"             # new outputs (metrics/configs/logs)
MET = VKR / "metrics"
CFG_DIR = VKR / "configs"
LOG_DIR = VKR / "logs"
LOGBOOK = OUT.parent.parent / "experiments_log.md"
SEED = s1.SEED                            # 42: RF seed, PCA seed, control seeds
N_COMP = 10
PIX_MAX = 1000
K = 64
NEW_SEEDS = (17, 73)                      # pre-fixed by the plan
PILOT_SPLITS = tuple(range(15))           # first three full repeats (0-14)
ALL_SPLITS = tuple(range(50))
EXPERIMENT_ID = "vkr81_stability"
CONFIGS = ("control", "pool_seed_17", "pool_seed_73",
           "km_seed_17", "km_seed_73")
# factor levels: control (seed 42) is a level of BOTH factors
FACTOR_POOL = ("control", "pool_seed_17", "pool_seed_73")
FACTOR_KM = ("control", "km_seed_17", "km_seed_73")
CFG_PARAMS = {
    "control": dict(pool_seed=SEED, km_seed_base=SEED,
                    note="original step20b_fix run, read from its cache"),
    "pool_seed_17": dict(pool_seed=17, km_seed_base=SEED,
                         note="ONLY pixel-subsample seed changed"),
    "pool_seed_73": dict(pool_seed=73, km_seed_base=SEED,
                         note="ONLY pixel-subsample seed changed"),
    "km_seed_17": dict(pool_seed=SEED, km_seed_base=17,
                       note="ONLY MiniBatchKMeans seed changed"),
    "km_seed_73": dict(pool_seed=SEED, km_seed_base=73,
                       note="ONLY MiniBatchKMeans seed changed"),
}
GATE_MD = MET / "stability_gate.md"
GATE_JSON = CFG_DIR / "stability_gate.json"


def p(msg):
    print(str(msg).encode("ascii", "replace").decode("ascii"), flush=True)


t_start = time.time()
_stage_t = [t_start]


def stage(msg):
    now = time.time()
    p("[t+%.0fs, stage %.0fs] %s" % (now - t_start, now - _stage_t[0], msg))
    _stage_t[0] = now


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def snv(S):
    """Row-wise SNV with protection against zero variance (std + 1e-12)."""
    return (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-12)


def make_rf():
    return RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                  random_state=SEED, n_jobs=4)


# ------------------------------------------------------------------ dirs ---
for d in (CACHE, MET, CFG_DIR, LOG_DIR):
    d.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------ data ---
ids, X, y, le = s1.load_all()
assert len(ids) == 467 and len(set(ids)) == 467, len(ids)
classes = list(le.classes_)
pid2idx = {str(v): i for i, v in enumerate(ids)}
assert "MM" in classes, classes
MM = classes.index("MM")

PIX = OUT.parent / "pixels"               # READ-ONLY source of real spectra
splits = s1.get_splits(y, OUT / "splits.json")
assert len(splits) == 50, len(splits)
p("[data] ids=%d classes=%s (MM=%d), 50 splits loaded" %
  (len(ids), ",".join(classes), MM))

# ------------------------------------------------------- original artifacts --
def control_artifacts(split_ids):
    """Original run: per-split metrics (folds csv) + predictions (oof csv).

    VERIFICATION: metrics recomputed from the stored OOF predictions must
    match the stored fold metrics exactly (folds csv is rounded to 1e-6).
    Returns (rows, preds{k: {patient_idx: pred_class_str}}, max_abs_delta).
    """
    folds = pd.read_csv(OUT / "step20b_fix_folds.csv")
    fc = folds[(folds.variant == "bosw_only") & (folds.K == K) &
               (folds.model == "RF")]
    assert len(fc) == 50, len(fc)
    oof = pd.read_csv(OUT / "step20b_fix_oof.csv")
    oc = oof[oof.config == "bosw_only_K64"].copy()
    oc["patient_id"] = oc["patient_id"].astype(str)
    assert len(oc) == 467 * 10, len(oc)   # every patient once per repeat x10
    rows, preds, deltas = [], {}, []
    for k in split_ids:
        tr, te = splits[k]
        g = oc[oc.split_id == k]
        m = {pid2idx[p]: str(c) for p, c in zip(g.patient_id, g.pred_class)}
        assert set(m) == set(te.tolist()), (k, len(m), len(te))
        true = np.array(classes)[y[te]]
        assert (g.set_index("patient_id").true_class
                .reindex([str(ids[i]) for i in te]).values == true).all(), k
        pred = np.array([m[i] for i in te])
        r = fc[fc.split == k].iloc[0]
        row = dict(split=k,
                   acc=accuracy_score(true, pred),
                   bacc=balanced_accuracy_score(true, pred),
                   f1=f1_score(true, pred, average="macro", zero_division=0),
                   recall_MM=float((pred[true == "MM"] == "MM").mean()))
        for met in ("acc", "bacc", "f1"):
            deltas.append(abs(row[met] - float(r[met])))
        rows.append(row)
        preds[k] = m
    return rows, preds, float(np.max(deltas))


CTRL_ROWS_ALL, CTRL_PREDS, CTRL_DELTA = control_artifacts(ALL_SPLITS)
CTRL_ROWS = [r for r in CTRL_ROWS_ALL if r["split"] in PILOT_SPLITS]
p("[control] original run read: 50 splits, pilot 0-14 = %d rows, "
  "OOF-vs-folds max |delta|=%.2e (folds csv rounded to 1e-6)"
  % (len(CTRL_ROWS), CTRL_DELTA))
assert len(CTRL_ROWS) == 15 and CTRL_DELTA <= 1e-6, CTRL_DELTA

W_REF = pd.read_csv(OUT / "step20b_fix_folds.csv")
W_REF = W_REF[(W_REF.variant == "bosw_only") & (W_REF.K == K) &
              (W_REF.model == "RF")].sort_values("split")
H_REF = pd.read_csv(OUT / "step15a_folds.csv")
H_REF = H_REF[(H_REF.model == "RF") & (H_REF.variant == "h2")].sort_values(
    "split")
assert len(W_REF) == len(H_REF) == 50, (len(W_REF), len(H_REF))


def ref_bacc(df, split_ids):
    g = df[df.split.isin(split_ids)]
    assert len(g) == len(split_ids), (len(g), len(split_ids))
    return float(g.bacc.mean())


# ------------------------------------------------------------ pool/features --
def get_pool(pool_seed):
    """REAL-pixel SNV pool of one base seed (no padding, <=1000 px/patient)."""
    if pool_seed == SEED:
        path = SRC_CACHE / "pixel_pool_fix.npz"     # READ-ONLY original
        readonly = True
    else:
        path = CACHE / ("pool_s%d.npz" % pool_seed)
        readonly = False
    if path.exists():
        z = np.load(path)
        Xa, cnt, off = z["X"], z["counts"], z["offsets"]
        p("[pool] loaded %s %s (%.0f MB)" %
          (path.name, Xa.shape, Xa.nbytes / 1e6))
    else:
        assert not readonly, path
        t0 = time.time()
        chunks, cnt_l, n_disc = [], [], 0
        for i, pid in enumerate(ids):
            zz = np.load(PIX / ("%s.npz" % pid))
            S = zz["spectra"]
            assert S.ndim == 2 and S.shape[1] == 151, (pid, S.shape)
            N = S.shape[0]
            assert N > 0, pid
            if N <= PIX_MAX:
                idx = np.arange(N)
            else:
                rng = np.random.default_rng(pool_seed + int(pid))
                idx = np.sort(rng.choice(N, PIX_MAX, replace=False))
            assert len(idx) == min(PIX_MAX, N), (pid, len(idx), N)
            n_disc += int(N - len(idx))
            Sp = snv(S[idx].astype(np.float32))
            assert Sp.shape == (len(idx), 151), Sp.shape
            chunks.append(Sp)
            cnt_l.append(len(idx))
            if i % 100 == 0:
                p("[pool] %d/%d seed_base=%d" % (i, len(ids), pool_seed))
        Xa = np.vstack(chunks)
        cnt = np.asarray(cnt_l, dtype=np.int32)
        off = np.zeros(len(ids) + 1, dtype=np.int64)
        off[1:] = np.cumsum(cnt)
        assert Xa.shape == (int(cnt.sum()), 151), Xa.shape
        np.savez(path, X=Xa, counts=cnt, offsets=off)
        p("[pool] saved %s: rows=%d (real only), mean px/patient=%.0f "
          "min=%d max=%d, discarded=%d (%.0fs)"
          % (path.name, Xa.shape[0], cnt.mean(), cnt.min(), cnt.max(),
             n_disc, time.time() - t0))
    assert len(Xa) == int(cnt.sum()) == int(off[-1]), (len(Xa), cnt.sum())
    assert cnt.min() > 0 and cnt.max() <= PIX_MAX, (cnt.min(), cnt.max())
    return Xa, cnt, off


def fit_features(pool_x, pool_off, train_idx, km_seed_base, split):
    """PCA(10) on REAL train pixels -> MiniBatchKMeans(64) -> F (467 x 67)."""
    t0 = time.time()
    pxf = lambda i: pool_x[pool_off[i]:pool_off[i + 1]]  # noqa: E731
    Xtr = np.vstack([pxf(i) for i in train_idx])
    assert Xtr.shape[1] == 151, Xtr.shape
    pca = PCA(n_components=N_COMP, random_state=SEED).fit(Xtr)   # FIXED seed
    Ztr = pca.transform(Xtr)
    Zpat = {i: pca.transform(pxf(i)) for i in range(len(ids))}
    km = MiniBatchKMeans(n_clusters=K, random_state=km_seed_base + split,
                         n_init=10)
    km.fit(Ztr)
    C = km.cluster_centers_
    F = np.full((len(ids), K + 3), np.nan, dtype=np.float64)
    for i in range(len(ids)):
        Z = Zpat[i]
        d2 = ((Z[:, None, :] - C[None, :, :]) ** 2).sum(-1)
        lab = d2.argmin(1)
        d = np.sqrt(d2[np.arange(len(lab)), lab])
        f = np.bincount(lab, minlength=K).astype(float) / len(lab)
        assert abs(float(f.sum()) - 1.0) < 1e-9, (i, f.sum())
        nz = f > 0
        ent = float(-(f[nz] * np.log(f[nz])).sum())    # 0*ln0 = 0
        F[i] = np.concatenate([f, [ent, np.median(d), np.percentile(d, 90)]])
    assert not np.isnan(F).any()
    p("[fit] split %02d K=%d km_seed=%d done in %.0fs (real train px=%d)"
      % (split, K, km_seed_base + split, time.time() - t0, len(Xtr)))
    return F


def get_features(cfg, split, pool_x, pool_off):
    """Per-split K=64 features of one config; own cache vkr81_cache."""
    if cfg == "control":
        z = np.load(SRC_CACHE / ("fold%02d.npz" % split))   # READ-ONLY
        assert "F%d" % K in z, split
        return z["F%d" % K]
    path = CACHE / ("%s_split%02d.npz" % (cfg, split))
    if path.exists():
        z = np.load(path)
        if "F" in z and z["F"].shape == (len(ids), K + 3):
            p("[feat] %s split %02d loaded from cache" % (cfg, split))
            return z["F"]
    prm = CFG_PARAMS[cfg]
    tr, _ = splits[split]
    F = fit_features(pool_x, pool_off, tr, prm["km_seed_base"], split)
    np.savez(path, F=F, pool_seed=prm["pool_seed"],
             km_seed_base=prm["km_seed_base"], split=split, K=K)
    return F


def eval_config(cfg, split_ids):
    """RF protocol on one config over the requested splits.

    Returns (rows, pred_map {split: {patient_idx: pred_class}}, oof arrays).
    """
    prm = CFG_PARAMS[cfg]
    pool_x = pool_off = None
    if cfg != "control":
        pool_x, _cnt, pool_off = get_pool(prm["pool_seed"])
    rows, pred_map, te_l, pr_l, sp_l = [], {}, [], [], []
    t0 = time.time()
    for k in split_ids:
        F = get_features(cfg, k, pool_x, pool_off)
        tr, te = splits[k]
        sc = StandardScaler().fit(F[tr])                 # scaler on train only
        mdl = make_rf().fit(sc.transform(F[tr]), y[tr])  # FIXED RF seed
        pred = mdl.predict(sc.transform(F[te]))
        pred_s = np.array(classes)[pred]
        true = np.array(classes)[y[te]]
        rows.append(dict(split=k,
                         acc=accuracy_score(true, pred_s),
                         bacc=balanced_accuracy_score(true, pred_s),
                         f1=f1_score(true, pred_s, average="macro",
                                     zero_division=0),
                         recall_MM=float((pred_s[true == "MM"] == "MM").mean())))
        pred_map[k] = {int(i): str(c) for i, c in zip(te, pred_s)}
        te_l.append(te)
        pr_l.append(pred)
        sp_l.append(k)
    if cfg != "control":
        np.savez(CACHE / ("%s_oof.npz" % cfg), te=np.concatenate(te_l),
                 pred=np.concatenate(pr_l),
                 split=np.repeat(np.asarray(sp_l),
                                 [len(t) for t in te_l]),   # per-row labels
                 classes=np.array(classes))
        del pool_x, pool_off
        gc.collect()
    p("[clf] %s: %d splits bacc=%.4f f1=%.4f recall_MM=%.4f (%.0fs)" %
      (cfg, len(rows), np.mean([r["bacc"] for r in rows]),
       np.mean([r["f1"] for r in rows]),
       np.mean([r["recall_MM"] for r in rows]), time.time() - t0))
    return rows, pred_map


def load_pred_map(cfg, split_ids):
    """Predictions of any config (control from oof csv, others from cache)."""
    if cfg == "control":
        return {k: CTRL_PREDS[k] for k in split_ids}
    path = CACHE / ("%s_oof.npz" % cfg)
    z = np.load(path)
    cls = [str(c) for c in z["classes"]]
    spl, te, pr = z["split"], z["te"], z["pred"]
    if len(spl) != len(te):
        # legacy format: one split id per split -> expand to per-row labels
        # (test rows were concatenated in the same split order)
        spl = np.repeat(spl, [len(splits[int(k)][1]) for k in spl])
    assert len(spl) == len(te) == len(pr), (len(spl), len(te), len(pr))
    out = {}
    for k in split_ids:
        m = spl == k
        assert m.any(), (cfg, k)
        out[k] = {int(i): cls[int(c)]
                  for i, c in zip(te[m], pr[m])}
        assert set(out[k]) == set(splits[k][1].tolist()), (cfg, k)
    return out


def share_changed(cfg, split_ids):
    """Share of (patient, split) answers differing from the control run."""
    if cfg == "control":
        return 0.0
    new = load_pred_map(cfg, split_ids)
    n = nch = 0
    for k in split_ids:
        for i, c in new[k].items():
            n += 1
            nch += int(CTRL_PREDS[k][i] != c)
    assert n == sum(len(splits[k][1]) for k in split_ids), (n, split_ids)
    return nch / float(n)


# ------------------------------------------------------- stability.csv ------
def write_stability(df):
    df = df.sort_values(["scope", "config", "split"])
    df.round(6).to_csv(MET / "stability.csv", index=False)
    p("[save] vkr_next/metrics/stability.csv (%d rows)" % len(df))


def pilot_rows():
    """5 configs x 15 parts -> stability.csv (control from original run)."""
    path = MET / "stability.csv"
    df = pd.read_csv(path) if path.exists() else pd.DataFrame()
    if len(df):
        p15 = df[df.scope == "pilot15"]
        if len(p15) == 5 * 15 and set(p15.config) == set(CONFIGS):
            p("[pilot] complete pilot15 already in stability.csv "
              "(%d rows total), skipped" % len(df))
            return df
        df = df[df.scope != "pilot15"]       # drop partial pilot rows
    rows = [dict(scope="pilot15", config="control", pool_seed=SEED,
                 km_seed_base=SEED, **r) for r in CTRL_ROWS]
    for cfg in ("pool_seed_17", "pool_seed_73", "km_seed_17", "km_seed_73"):
        prm = CFG_PARAMS[cfg]
        cr, _ = eval_config(cfg, PILOT_SPLITS)
        rows += [dict(scope="pilot15", config=cfg, pool_seed=prm["pool_seed"],
                      km_seed_base=prm["km_seed_base"], **r) for r in cr]
    new = pd.DataFrame(rows)
    assert len(new) == 5 * 15, len(new)
    df = pd.concat([df, new], ignore_index=True) if len(df) else new
    assert not df.duplicated(["scope", "config", "split"]).any()
    write_stability(df)
    return df


# ------------------------------------------------------------- summary ------
def summary_rows(df, scope, split_ids):
    """Present configs + W/H reference rows + per-factor seed spread rows.

    At full50 scope only the gate-affected configs (plus control) are
    present - absent configs are skipped, factor rows are emitted only when
    all three levels of the factor exist in this scope.
    """
    g = df[df.scope == scope]
    w_ref = ref_bacc(W_REF, split_ids)
    h_ref = ref_bacc(H_REF, split_ids)
    rows = []
    means = {}
    for cfg in CONFIGS:
        gc_ = g[g.config == cfg].sort_values("split")
        if not len(gc_):
            p("[summary] %s: config %s absent in scope %s (skipped)"
              % (scope, cfg, scope))
            continue
        assert len(gc_) == len(split_ids), (cfg, len(gc_), len(split_ids))
        means[cfg] = float(gc_.bacc.mean())
        wh = means[cfg] - h_ref
        rows.append(dict(
            scope=scope, config=cfg, n_splits=len(gc_),
            acc_mean=float(gc_.acc.mean()), bacc_mean=means[cfg],
            bacc_min=float(gc_.bacc.min()), bacc_max=float(gc_.bacc.max()),
            bacc_range=float(gc_.bacc.max() - gc_.bacc.min()),
            f1_mean=float(gc_.f1.mean()),
            recall_MM_mean=float(gc_.recall_MM.mean()),
            share_changed_vs_control=share_changed(cfg, split_ids),
            W_ref_bacc=w_ref, H_ref_bacc=h_ref, W_minus_H=wh,
            sign_W_minus_H=int(np.sign(wh)), note=CFG_PARAMS[cfg]["note"]))
    for name, levels in (("factor_pool_seed", FACTOR_POOL),
                         ("factor_km_seed", FACTOR_KM)):
        if not all(c in means for c in levels):
            p("[summary] %s: factor levels not all present in scope %s "
              "(skipped)" % (name, scope))
            continue
        lv = {c: means[c] for c in levels}
        new_only = [means[c] for c in levels if c != "control"]
        rows.append(dict(
            scope=scope, config=name, n_splits=len(split_ids),
            acc_mean=np.nan, bacc_mean=float(np.mean(list(lv.values()))),
            bacc_min=float(min(lv.values())),
            bacc_max=float(max(lv.values())),
            bacc_range=float(max(lv.values()) - min(lv.values())),
            f1_mean=np.nan, recall_MM_mean=np.nan,
            share_changed_vs_control=np.nan, W_ref_bacc=w_ref,
            H_ref_bacc=h_ref, W_minus_H=np.nan, sign_W_minus_H=np.nan,
            note="levels: " + "; ".join("%s=%.6f" % (c, v)
                                        for c, v in lv.items()) +
                 " | range_new_seeds_only=%.6f" %
                 (max(new_only) - min(new_only))))
    for name, ref in (("W_ref_bosw_only_K64_RF", W_REF),
                      ("H_ref_RF_H2", H_REF)):
        rows.append(dict(
            scope=scope, config=name, n_splits=len(split_ids),
            acc_mean=float(ref[ref.split.isin(split_ids)].acc.mean()),
            bacc_mean=float(ref[ref.split.isin(split_ids)].bacc.mean()),
            bacc_min=np.nan, bacc_max=np.nan, bacc_range=np.nan,
            f1_mean=float(ref[ref.split.isin(split_ids)].f1.mean()),
            recall_MM_mean=np.nan, share_changed_vs_control=np.nan,
            W_ref_bacc=w_ref, H_ref_bacc=h_ref, W_minus_H=np.nan,
            sign_W_minus_H=np.nan,
            note="reference on the same %d parts" % len(split_ids)))
    return pd.DataFrame(rows)


def write_summary(df):
    parts = []
    for scope, sp in (("pilot15", PILOT_SPLITS), ("full50", ALL_SPLITS)):
        if (df.scope == scope).any():
            parts.append(summary_rows(df, scope, sp))
    summ = pd.concat(parts, ignore_index=True)
    summ.round(6).to_csv(MET / "stability_summary.csv", index=False)
    p("[save] vkr_next/metrics/stability_summary.csv (%d rows)" % len(summ))
    p(summ[summ.config.isin(CONFIGS)][
        ["scope", "config", "bacc_mean", "bacc_range", "recall_MM_mean",
         "share_changed_vs_control", "W_minus_H", "sign_W_minus_H"]]
        .round(4).to_string(index=False))
    p(summ[summ.config.str.startswith("factor")][
        ["scope", "config", "bacc_min", "bacc_max", "bacc_range", "note"]]
        .round(6).to_string(index=False))
    return summ


# ---------------------------------------------------------------- gate ------
def gate_stage(df):
    """Gate criterion + observed values -> stability_gate.md BEFORE full50."""
    summ = summary_rows(df, "pilot15", PILOT_SPLITS)
    conf = summ[summ.config.isin(CONFIGS)].set_index("config")
    fac = summ[summ.config.str.startswith("factor")].set_index("config")
    signs = {c: int(conf.loc[c, "sign_W_minus_H"]) for c in CONFIGS}
    ctrl_sign = signs["control"]
    sign_change = any(s != ctrl_sign for s in signs.values())
    spread_pool = float(fac.loc["factor_pool_seed", "bacc_range"])
    spread_km = float(fac.loc["factor_km_seed", "bacc_range"])
    fired = bool(sign_change or spread_pool > 0.01 or spread_km > 0.01)
    affected = [c for c in CONFIGS if c != "control"
                and signs[c] != ctrl_sign]
    if spread_pool > 0.01:
        affected += [c for c in ("pool_seed_17", "pool_seed_73")
                     if c not in affected]
    if spread_km > 0.01:
        affected += [c for c in ("km_seed_17", "km_seed_73")
                     if c not in affected]
    if fired and not affected:
        affected = [c for c in CONFIGS if c != "control"]
    affected = [c for c in CONFIGS if c in affected]     # keep plan order

    h_ref = float(conf.loc["control", "H_ref_bacc"])
    w_ref = float(conf.loc["control", "W_ref_bacc"])
    lines = []
    lines.append("# Гейт ТЗ 8.1 - устойчивость словаря K=64 (vkr81_stability)\n")
    lines.append("Критерий ТЗ (дословно, строки 129-131):")
    lines.append("> Если знак W - H меняется или разброс средних BAcc "
                 "превышает 0,01, повторить всю зафиксированную сетку на 50 "
                 "частях. Иначе ограничиться описанием пилота. Разброс "
                 "оценивать отдельно для двух факторов.\n")
    lines.append("Условия запуска: первые три полных повтора (блоки 0-14, "
                 "15 частей), K=64, bosw_only, RF-seed=42 и PCA-seed=42 "
                 "зафиксированы; меняется только базовый seed одного "
                 "фактора (17 и 73). W = bosw_only K64 RF, H = RF+H2 "
                 "(step15a), обе референсы на тех же 15 частях.\n")
    lines.append("## Наблюдаемые значения (15 частей)\n")
    lines.append("| config | mean BAcc | W - H | знак | recall_MM | доля "
                 "сменившихся ответов |")
    lines.append("|---|---|---|---|---|---|")
    for c in CONFIGS:
        r = conf.loc[c]
        lines.append("| %s | %.6f | %+.6f | %s | %.4f | %.4f |" %
                     (c, r.bacc_mean, r.W_minus_H,
                      "+" if r.sign_W_minus_H > 0 else
                      ("-" if r.sign_W_minus_H < 0 else "0"),
                      r.recall_MM_mean, r.share_changed_vs_control))
    lines.append("")
    lines.append("Референсы на тех же 15 частях: W (control) = %.6f, "
                 "H = %.6f.\n" % (w_ref, h_ref))
    lines.append("Разброс отдельно по двум факторам (диапазон средних BAcc "
                 "по уровням seed, контроль - уровень seed 42):\n")
    lines.append("| фактор | уровни | min | max | разброс | >0.01? |")
    lines.append("|---|---|---|---|---|---|")
    for name, fac_name in (("pool-seed (отбор пикселей)", "factor_pool_seed"),
                           ("km-seed (кластеризация)", "factor_km_seed")):
        r = fac.loc[fac_name]
        lines.append("| %s | control/17/73 | %.6f | %.6f | %.6f | %s |" %
                     (name, r.bacc_min, r.bacc_max, r.bacc_range,
                      "ДА" if r.bacc_range > 0.01 else "нет"))
    lines.append("")
    lines.append("## Решение по гейту\n")
    lines.append("- знак W - H меняется: **%s** (знаки: %s);"
                 % ("ДА" if sign_change else "нет",
                    ", ".join("%s=%s" % (c, "+" if signs[c] > 0 else "-")
                              for c in CONFIGS)))
    lines.append("- разброс средних BAcc > 0,01: **%s** (pool-seed=%.6f, "
                 "km-seed=%.6f);" % ("ДА" if (spread_pool > 0.01 or
                                              spread_km > 0.01) else "нет",
                                     spread_pool, spread_km))
    lines.append("- **ИТОГ: ГЕЙТ %s**; затронутые конфиги: %s; полная сетка "
                 "на 50 частях: %s." %
                 ("СРАБОТАЛ" if fired else "НЕ СРАБОТАЛ",
                  ", ".join(affected) if affected else "-",
                  "ЗАПУСКАЕТСЯ" if fired else "НЕ ЗАПУСКАЕТСЯ "
                  "(пилот описательно)"))
    lines.append("")
    lines.append("Решение зафиксировано ДО запуска полной сетки. Все 5 "
                 "конфигураций равноправны; лучший seed не выбирается.")
    GATE_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    json.dump(dict(fired=fired, affected=affected, sign_change=sign_change,
                   signs=signs, spread_pool_seed=spread_pool,
                   spread_km_seed=spread_km, threshold=0.01,
                   splits=list(PILOT_SPLITS), criterion="plan 8.1 lines "
                   "129-131", decided_before_full50=True),
              open(GATE_JSON, "w", encoding="utf-8"), indent=1,
              ensure_ascii=False)
    p("[gate] fired=%s sign_change=%s spread_pool=%.6f spread_km=%.6f "
      "affected=%s" % (fired, sign_change, spread_pool, spread_km,
                       ",".join(affected) or "-"))
    p("[save] vkr_next/metrics/stability_gate.md (written BEFORE full50)")
    stage("gate")
    return fired, affected


# -------------------------------------------------------------- full 50 -----
def full50_stage(df, affected):
    if not GATE_JSON.exists():
        p("[full50] no gate decision found - run stage 'gate' first, skipped")
        return df
    gate = json.load(open(GATE_JSON, encoding="utf-8"))
    if not gate.get("fired"):
        p("[full50] gate NOT fired -> pilot described descriptively, "
          "no 50-part grid launched")
        return df
    affected = gate.get("affected") or [c for c in CONFIGS if c != "control"]
    p("[full50] gate fired -> fixed grid on 50 parts for: %s"
      % ",".join(affected))
    keep = ~((df.scope == "full50") &
             (df.config.isin(list(affected) + ["control"])))
    df = df[keep]                                # restart-safe: drop old rows
    new_rows = []
    for cfg in affected:
        cr, _ = eval_config(cfg, ALL_SPLITS)
        prm = CFG_PARAMS[cfg]
        new_rows += [dict(scope="full50", config=cfg,
                          pool_seed=prm["pool_seed"],
                          km_seed_base=prm["km_seed_base"], **r) for r in cr]
    # control on 50 parts = the ORIGINAL run (read, never recomputed)
    p("[full50] control original run re-read for 50 parts, "
      "OOF-vs-folds max |delta|=%.2e" % CTRL_DELTA)
    new_rows += [dict(scope="full50", config="control", pool_seed=SEED,
                      km_seed_base=SEED, **r) for r in CTRL_ROWS_ALL]
    df = pd.concat([df, pd.DataFrame(new_rows)], ignore_index=True)
    assert not df.duplicated(["scope", "config", "split"]).any()
    write_stability(df)
    stage("full50")
    return df


# ------------------------------------------------------------------ log -----
def log_stage(df):
    summ = pd.read_csv(MET / "stability_summary.csv")
    s15 = summ[summ.scope == "pilot15"]
    conf = s15[s15.config.isin(CONFIGS)]
    fac = s15[s15.config.str.startswith("factor")]
    gate = json.load(open(GATE_JSON, encoding="utf-8")) \
        if GATE_JSON.exists() else dict(fired=None, affected=[])
    rows_txt = "; ".join("%s bacc=%.4f dW-H=%+.4f recMM=%.3f churn=%.3f"
                         % (r.config, r.bacc_mean, r.W_minus_H,
                            r.recall_MM_mean, r.share_changed_vs_control)
                         for r in conf.itertuples())
    fac_txt = "; ".join("%s range=%.4f" % (r.config, r.bacc_range)
                        for r in fac.itertuples())
    full_txt = ""
    if (df.scope == "full50").any():
        s50 = summ[summ.scope == "full50"]
        c50 = s50[s50.config.isin(CONFIGS) & (s50.config != "control")]
        full_txt = "\n| Полная сетка 50 (гейт) | %s |" % "; ".join(
            "%s=%.4f" % (r.config, r.bacc_mean) for r in c50.itertuples())
    entry = f"""
---

### 24.12.2026 - ВКР 8.1: устойчивость словаря K=64 (по seed)

| Поле | Значение |
|---|---|
| experiment_id | `{EXPERIMENT_ID}` |
| Дата | 24.12.2026 |
| ТЗ | ВКР_ТЗ_волны7-9, раздел 8.1 (строки 120-131) |
| Скрипт | `normalisation/vkr81_stability.py` |
| Датасет / пул | только чтение; пул: до 1000 реальных спектров пациента, SNV, без padding |
| Конфигурации | 5 x 15 частей (блоки 0-14): control (оригинальный запуск из кэша, не пересчитан), pool_seed_17/73 (ТОЛЬКО seed отбора пикселей), km_seed_17/73 (ТОЛЬКО random_state MiniBatchKMeans) |
| Зафиксировано | RF random_state=42 (n_jobs=4), PCA(10) random_state=42, K=64, признаки K+3=67, протокольный RF 200 деревьев |
| Средняя BAcc (15 частей) | {rows_txt} |
| Разброс по факторам (уровни control/17/73) | {fac_txt} |
| Референсы (те же 15 частей) | W (bosw_only K64 RF) = {float(conf.W_ref_bacc.iloc[0]):.4f}; H (RF+H2 из step15a) = {float(conf.H_ref_bacc.iloc[0]):.4f} |
| Сверка control | метрики из step20b_fix_folds.csv сверены с пересчётом из step20b_fix_oof.csv: max abs delta = {CTRL_DELTA:.2e} (округление csv до 1e-6) |
| Гейт ТЗ | fired={gate.get('fired')}, затронутые конфиги: {', '.join(gate.get('affected') or []) or '-'} (критерий и значения зафиксированы в stability_gate.md ДО запуска 50) |{full_txt}
| Выходы | `vkr_next/metrics/stability.csv`, `stability_summary.csv`, `stability_gate.md`; кэш `results_step1/vkr81_cache/` |
| Ограничения | лучший seed НЕ выбирался; все 5 конфигураций равноправны; `itnt_audit/` и `step20b_fix_cache/` не изменялись |
"""
    with open(LOGBOOK, "a", encoding="utf-8") as f:
        f.write(entry)
    p("[save] experiments_log.md: experiment_id=%s appended" % EXPERIMENT_ID)
    stage("log")


# ------------------------------------------------------------- config -------
def write_config_json():
    path = CFG_DIR / "vkr81_stability_config.json"
    inputs = ["splits.json", "step20b_fix_folds.csv", "step20b_fix_oof.csv",
              "step15a_folds.csv"]
    cfg = dict(
        experiment_id=EXPERIMENT_ID, script="normalisation/vkr81_stability.py",
        date="2026-12-24", k=K, n_comp=N_COMP, pix_max=PIX_MAX,
        features="K+3=67 (fractions, entropy, median dist, p90 dist)",
        snv="rowwise (std+1e-12)", n_patients=len(ids),
        seeds=dict(rf_random_state=SEED, pca_random_state=SEED,
                   control_pool_seed_base=SEED,
                   control_km_random_state="%d+split" % SEED,
                   new_seed_values=list(NEW_SEEDS),
                   pool_seed_replacement="default_rng(seed_base + pid), "
                                         "seed_base in {17,73}",
                   km_random_state_replacement="seed_base + split, "
                                               "seed_base in {17,73}"),
        rf=dict(n_estimators=200, class_weight="balanced",
                random_state=SEED, n_jobs=4, scaler="StandardScaler on train"),
        configs=list(CONFIGS),
        pilot_splits=list(PILOT_SPLITS), full_splits=list(ALL_SPLITS),
        gate=dict(criterion="plan 8.1 lines 129-131: sign(W-H) change OR "
                            "mean-BAcc spread > 0.01 (per factor)",
                  threshold=0.01, decided_in="stability_gate.md"),
        read_only=["itnt_audit/", "results_step1/step20b_fix_cache/",
                   "results_step1/step20b_fix_folds.csv",
                   "results_step1/step20b_fix_oof.csv",
                   "results_step1/step15a_folds.csv", "pixels/", "features/"],
        cache="results_step1/vkr81_cache/",
        outputs=["vkr_next/metrics/stability.csv",
                 "vkr_next/metrics/stability_summary.csv",
                 "vkr_next/metrics/stability_gate.md"],
        inputs_md5={n: md5(OUT / n) for n in inputs},
        versions=dict(python=platform.python_version(),
                      numpy=np.__version__, pandas=pd.__version__,
                      sklearn=sklearn.__version__),
        n_jobs=4, ascii_prints=True)
    json.dump(cfg, open(path, "w", encoding="utf-8"), indent=1,
              ensure_ascii=False)
    p("[save] vkr_next/configs/vkr81_stability_config.json")


# ------------------------------------------------------------------ main ----
write_config_json()

df = None
if want("pilot"):
    p("\n[pilot] 5 configs x 15 parts (blocks 0-14), K=64, one factor at a "
      "time; control is READ from the original step20b_fix run")
    df = pilot_rows()
    write_summary(df)
    stage("pilot")

if df is None:
    df = pd.read_csv(MET / "stability.csv")

if want("gate"):
    p("\n[gate] evaluating the plan criterion BEFORE any possible 50-part run")
    gate_stage(df)

if want("full50"):
    df = full50_stage(df, None)

if want("log"):
    if not (MET / "stability.csv").exists():
        p("[log] no stability.csv - nothing to log")
    else:
        df = pd.read_csv(MET / "stability.csv")
        write_summary(df)
        log_stage(df)

p("\n[done] total %.0fs" % (time.time() - t_start))
