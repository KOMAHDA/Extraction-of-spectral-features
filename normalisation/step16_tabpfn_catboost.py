# -*- coding: utf-8 -*-
"""Step 16 (plan section "Step 16"): TabPFN and CatBoost on the verified H2 table.

Run from the `normalisation` folder:
    ..\\venv\\Scripts\\python.exe step16_tabpfn_catboost.py --stage env
    ..\\venv\\Scripts\\python.exe step16_tabpfn_catboost.py --stage smoke
    ..\\venv\\Scripts\\python.exe step16_tabpfn_catboost.py --stage run
    ..\\venv\\Scripts\\python.exe step16_tabpfn_catboost.py --stage assemble

Stages
------
env       write results_step1\\step16_environment.txt (versions, device,
          licence notes, local-mode statement).
smoke     TabPFN on block 0 / feature_set=h2 ONLY: fit + predict_proba,
          checks 8 classes and probabilities summing to 1; plus one quick
          CatBoost fit on the same block. Nothing else runs before this.
run       9 configurations x 50 blocks (per-config cache in
          results_step1\\step16_cache\\ so an interrupted run resumes):
          models  : TabPFN (defaults), CatBoost_unw, CatBoost_bal
          features: snv (151), base (157), h2 (250)
assemble  build step16_folds.csv / step16_summary.csv / step16_tests.csv /
          step16_oof.csv / step16_configs.json and append to experiments_log.md.

Protocol facts (fixed here, no tuning on test):
  * splits: s1.get_splits() -> 50 blocks from results_step1/splits.json,
    SEED=42, same blocks as step15a (the reference RF+H2, bacc 0.3343).
  * scaler: StandardScaler fit on the OUTER train only, applied to train/test.
  * CatBoost: depth=6, iterations=500, lr=0.05, early_stopping_rounds=50 on an
    internal StratifiedShuffleSplit(15%) of train, loss_function=MultiClass,
    verbose=False, random_seed=42; _bal uses class_weights built from
    compute_sample_weight("balanced") on the inner-fit part.
  * TabPFN: TabPFNClassifier(device=...) with DEFAULT hyperparameters
    (no search, nothing selected on the test set).
  * probabilities are re-aligned to the global label order le.classes_
    = [BCC, DF, HE, MM, NE, PP, SCC, SK]; a class missing in train is an error.

Privacy / licence (documented in step16_environment.txt):
  * TabPFN weights are downloaded ONCE from HuggingFace into the local cache;
    inference is 100% local - patient spectra never leave the machine.
  * package license Apache-2.0; weight-licence note recorded in the env file.
  * medical data are never sent anywhere (no telemetry, no API calls).
"""
import argparse
import hashlib
import json
import os
import platform
import sys
import time
import traceback
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier  # noqa: F401 (protocol parity)
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             f1_score)
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

import step1_protocol as s1

warnings.filterwarnings("ignore")

SEED = s1.SEED
OUT = s1.RESULTS_DIR
CACHE_DIR = OUT / "step16_cache"
MODELS = ("TabPFN", "CatBoost_unw", "CatBoost_bal")
FEATURE_SETS = ("snv", "base", "h2")
CLASSES = ["BCC", "DF", "HE", "MM", "NE", "PP", "SCC", "SK"]
FAMILY = "step16_v2_27"          # 9 configs x 3 metrics (plan's 36 -> see report)
REFERENCE_FILE = OUT / "step15a_folds.csv"
REFERENCE = ("RF", "h2")         # step15a, bacc = 0.3343

# --- TabPFN weight version (see step16_environment.txt) --------------------
# Attempt 1 (package default, TABPFN_MODEL_VERSION unset -> v3.5) FAILED in
# this non-interactive run: tabpfn>=10 requires a one-time PriorLabs licence
# acceptance (browser login) before downloading the v3.5 weights; there is no
# TTY/user here, so fit() aborted (OSError on select(stdin), see smoke log).
# Attempt 2 (the allowed second attempt under the plan's stopping rule):
# official v2 weights (Prior-Labs/TabPFN-v2-clf, PUBLIC download, licence
# "priorlabs-1-1" = Apache-2.0 with additional terms, research/evaluation
# allowed). Same TabPFNClassifier API and DEFAULT hyper-parameters - nothing
# is tuned. Override with the TABPFN_MODEL_VERSION environment variable.
TABPFN_MODEL_VERSION = os.environ.get("TABPFN_MODEL_VERSION", "v2")
os.environ["TABPFN_MODEL_VERSION"] = TABPFN_MODEL_VERSION


# ---------------------------------------------------------------- environment
def peak_rss_mb():
    """Peak resident set size of this process in MB (Windows-safe)."""
    try:
        import resource
        v = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return float(v) / (1024 * 1024) if sys.platform == "darwin" else float(v) / 1024
    except ImportError:                                  # Windows
        import ctypes

        class PMC(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_uint32),
                ("PageFaultCount", ctypes.c_uint32),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]
        pmc = PMC()
        pmc.cb = ctypes.sizeof(PMC)
        proc = ctypes.windll.kernel32.GetCurrentProcess()
        fn = getattr(ctypes.windll.kernel32, "K32GetProcessMemoryInfo", None)
        if fn is None:
            fn = ctypes.windll.psapi.GetProcessMemoryInfo
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(PMC), ctypes.c_uint32]
        fn.restype = ctypes.c_bool
        ok = fn(proc, ctypes.byref(pmc), pmc.cb)
        return pmc.PeakWorkingSetSize / 1e6 if ok else float("nan")


def device_name():
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda", torch.cuda.get_device_name(0)
        return "cpu", "cpu"
    except Exception:
        return "cpu", "torch unavailable"


def stage_env(offline_note=""):
    """Write results_step1/step16_environment.txt."""
    import catboost
    import sklearn
    import tabpfn
    try:
        import torch
        torch_v = f"{torch.__version__} (cuda_available={torch.cuda.is_available()})"
    except Exception as e:                               # pragma: no cover
        torch_v = f"unavailable: {e}"
    dev, gpu = device_name()

    lic = []
    pkg = Path(s1.RESULTS_DIR).parent.parent / "venv" / "Lib" / "site-packages"
    for name in ("tabpfn", "catboost"):
        for meta in pkg.glob(f"{name}-*.dist-info/METADATA"):
            for line in meta.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.startswith(("License:", "License-Expression:")):
                    lic.append(f"{name}: {line}")
                    break
    # weight licence: read from the local cache once the model was downloaded
    weight_lic = "not yet downloaded"
    hf = Path.home() / ".cache" / "huggingface" / "hub"
    if hf.exists():
        repos = [p.name for p in hf.glob("models--Prior-Labs--*")]
        if repos:
            weight_lic = ("weights cached locally: " + ", ".join(repos)
                          + " (licence: see https://huggingface.co/<repo> "
                            "and step16_pip_install.log)")
    appdata = os.environ.get("APPDATA", "")
    ck_dir = Path(appdata) / "tabpfn" if appdata else None
    if ck_dir and ck_dir.exists():
        for c in sorted(ck_dir.glob("*.ckpt")):
            weight_lic = (f"{c} ({c.stat().st_size/1e6:.0f} MB), downloaded "
                          f"from https://huggingface.co/Prior-Labs/TabPFN-v2-clf "
                          f"(licence priorlabs-1-1 = Apache-2.0 with additional "
                          f"terms); local file, inference offline")

    txt = f"""Step 16 environment (fixed before any experiment)
generated: {time.strftime("%Y-%m-%d %H:%M:%S")}
python: {sys.version.replace(chr(10), " ")}
platform: {platform.platform()}
venv: {sys.prefix}
torch: {torch_v}
device (requested): {dev}
gpu: {gpu}
tabpfn: {tabpfn.__version__} (weight version used: {TABPFN_MODEL_VERSION})
catboost: {catboost.__version__}
sklearn: {sklearn.__version__}
numpy: {np.__version__}
peak_rss_mb (at this moment): {peak_rss_mb():.0f}

licence / weights
-----------------
package licences: {'; '.join(lic) if lic else 'see dist-info'}
weights: {weight_lic}
licence notes (fixed BEFORE the experiments):
  * tabpfn package default weights = v3.5 ("tabpfn-3-5-license-v1.0") are
    GATED: tabpfn>=10 demands a one-time interactive PriorLabs licence
    acceptance (browser login / API key). In this non-interactive run fit()
    aborted -> recorded as attempt 1, no data were sent anywhere.
  * weights actually used = official TabPFN v2 classifier
    (Prior-Labs/TabPFN-v2-clf, PUBLIC download), licence "priorlabs-1-1"
    (Apache-2.0 with additional terms; research/internal evaluation allowed),
    selected via TABPFN_MODEL_VERSION=v2. Same estimator, DEFAULT
    hyper-parameters, no tuning. Attempt 2 of the plan's 2-attempt rule.
  * downloaded from https://huggingface.co/Prior-Labs/TabPFN-v2-clf only;
    no other network endpoints are contacted with data.
local mode: weights are fetched ONCE into the local cache; inference runs
    locally on {dev}. NO patient data, spectra or features are transmitted
    anywhere (no API calls, no telemetry); only public weight files are
    downloaded. Medical data stay on this machine.
{offline_note}
log: results_step1/step16_pip_install.log
"""
    (OUT / "step16_environment.txt").write_text(txt, encoding="utf-8")
    print(txt)


# ------------------------------------------------------------------- features
def snv(S):
    return (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-12)


def load_features():
    """-> ids, y, le, {feature_set: matrix}. Shapes checked against the plan."""
    ids, X, y, le = s1.load_all()
    assert list(le.classes_) == CLASSES, list(le.classes_)
    Xm = X["Med+ABCD"]
    head = pd.read_csv(s1.FEATURES_DIR / s1.DATASETS["Med+ABCD"],
                       sep=s1.CSV_SEP, nrows=0).columns
    n_spec = sum(c.startswith("wl_") for c in head)
    abcd = Xm[:, n_spec:]
    snv_M = snv(Xm[:, :n_spec])
    base_M = np.hstack([snv_M, abcd])

    z = np.load(OUT / "step13_features.npz")
    tmed, disp = z["tmed"], z["disp"]
    assert tmed.shape == (len(ids), n_spec) and disp.shape[0] == len(ids), \
        (tmed.shape, disp.shape)
    h2_M = np.hstack([snv(tmed), abcd, disp])

    feats = {"snv": snv_M, "base": base_M, "h2": h2_M}
    expect = {"snv": 151, "base": 157, "h2": 250}
    for k, v in feats.items():
        assert v.shape[1] == expect[k], (k, v.shape)
        assert np.isfinite(v).all(), f"non-finite values in {k}"
    print(f"[features] " + ", ".join(f"{k}={v.shape}" for k, v in feats.items()),
          flush=True)
    return ids, y, le, feats


def config_hash(feature_set, model):
    return hashlib.sha1(
        f"{feature_set}|{model}|{SEED}|0:50".encode()).hexdigest()[:12]


# -------------------------------------------------------------------- models
def make_tabpfn(device):
    from tabpfn import TabPFNClassifier
    # default hyperparameters, only the device is fixed (plan: no tuning)
    return TabPFNClassifier(device=device)


def make_catboost(weighted, y_fit):
    from catboost import CatBoostClassifier
    kw = dict(depth=6, iterations=500, learning_rate=0.05,
              early_stopping_rounds=50, loss_function="MultiClass",
              verbose=False, random_seed=SEED, allow_writing_files=False)
    if weighted:
        w = compute_sample_weight("balanced", y_fit)
        kw["class_weights"] = {int(c): float(w[y_fit == c][0])
                               for c in np.unique(y_fit)}
    return CatBoostClassifier(**kw)


def proba_full(model, Z, n_classes):
    """predict_proba re-aligned to the global label order 0..n_classes-1."""
    P = model.predict_proba(Z)
    out = np.zeros((Z.shape[0], n_classes), dtype=float)
    for j, c in enumerate(model.classes_):
        out[:, int(c)] = P[:, j]
    return out


def fit_predict(model_name, Xtr, ytr, Xte, device):
    """Fit on train only, return (model, P_test). Raises if a class is missing."""
    missing = sorted(set(range(len(CLASSES))) - set(np.unique(ytr).tolist()))
    if missing:
        raise RuntimeError(f"classes {[CLASSES[c] for c in missing]} missing in train")
    if model_name == "TabPFN":
        m = make_tabpfn(device)
        m.fit(Xtr, ytr)
    else:
        # internal 15% stratified validation split of TRAIN for early stopping
        ii, jj = next(StratifiedShuffleSplit(1, test_size=0.15,
                                             random_state=SEED).split(Xtr, ytr))
        m = make_catboost(model_name == "CatBoost_bal", ytr[ii])
        m.fit(Xtr[ii], ytr[ii], eval_set=(Xtr[jj], ytr[jj]), verbose=False)
    P = proba_full(m, Xte, len(CLASSES))
    return m, P


# ------------------------------------------------------------------- stages
def stage_smoke():
    """TabPFN on ONE block (0), feature_set=h2, before anything else."""
    ids, y, le, feats = load_features()
    splits = s1.get_splits(y, OUT / "splits.json")
    tr, te = splits[0]
    M = feats["h2"]
    sc = StandardScaler().fit(M[tr])
    Xtr, Xte = sc.transform(M[tr]), sc.transform(M[te])
    dev, gpu = device_name()
    print(f"[smoke] device={dev} ({gpu}); block 0: train={len(tr)} test={len(te)}",
          flush=True)

    t0 = time.time()
    try:
        m, P = fit_predict("TabPFN", Xtr, y[tr], Xte, dev)
    except Exception:
        print("[smoke][FAIL] TabPFN on cuda failed, retrying on cpu", flush=True)
        traceback.print_exc()
        dev = "cpu"
        m, P = fit_predict("TabPFN", Xtr, y[tr], Xte, dev)
    dt = time.time() - t0

    assert P.shape == (len(te), 8), P.shape
    row_sums = P.sum(1)
    dev_max = float(np.abs(row_sums - 1).max())
    pred = np.array(CLASSES)[P.argmax(1)]
    truth = np.array(CLASSES)[y[te]]
    acc = accuracy_score(truth, pred)
    bacc = balanced_accuracy_score(truth, pred)
    print(f"[smoke] TabPFN fit+predict {dt:.1f}s | proba {P.shape}, "
          f"max|sum-1|={dev_max:.2e}, min={P.min():.3g} max={P.max():.3g} | "
          f"acc={acc:.4f} bacc={bacc:.4f}", flush=True)
    assert dev_max < 1e-4, "probabilities do not sum to 1"
    assert set(np.unique(P.argmax(1))) <= set(range(8))
    print("[smoke] TabPFN OK (8 classes, probabilities normalised)", flush=True)

    t0 = time.time()
    m2, P2 = fit_predict("CatBoost_bal", Xtr, y[tr], Xte, dev)
    assert P2.shape == (len(te), 8) and abs(P2.sum(1) - 1).max() < 1e-6
    print(f"[smoke] CatBoost_bal OK in {time.time()-t0:.1f}s "
          f"bacc={balanced_accuracy_score(np.array(CLASSES)[y[te]], np.array(CLASSES)[P2.argmax(1)]):.4f}",
          flush=True)
    print("[smoke] PASSED - starting full runs is allowed", flush=True)


def cache_path(model, fs):
    return CACHE_DIR / f"{model}__{fs}.npz"


def run_config(model, fs, feats, ids, y, splits, device):
    M = feats[fs]
    Pbuf = np.full((len(splits), len(ids), len(CLASSES)), np.nan, dtype=np.float32)
    frows = []
    t_cfg = time.time()
    for k, (tr, te) in enumerate(splits):
        t0 = time.time()
        sc = StandardScaler().fit(M[tr])
        Xtr, Xte = sc.transform(M[tr]), sc.transform(M[te])
        _, P = fit_predict(model, Xtr, y[tr], Xte, device)
        pred = np.array(CLASSES)[P.argmax(1)]
        truth = np.array(CLASSES)[y[te]]
        Pbuf[k, te] = P
        frows.append(dict(model=model, feature_set=fs, split=k,
                          acc=accuracy_score(truth, pred),
                          bacc=balanced_accuracy_score(truth, pred),
                          f1=f1_score(truth, pred, average="macro",
                                      zero_division=0),
                          runtime_s=round(time.time() - t0, 3)))
        print(f"  [{model}/{fs}] fold {k+1}/{len(splits)} "
              f"acc={frows[-1]['acc']:.3f} bacc={frows[-1]['bacc']:.3f} "
              f"({frows[-1]['runtime_s']}s)", flush=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path(model, fs), P=Pbuf,
                        folds=np.array([[r["acc"], r["bacc"], r["f1"],
                                         r["runtime_s"]] for r in frows]),
                        peak_mb=peak_rss_mb(),
                        meta=json.dumps(dict(model=model, feature_set=fs,
                                             seed=SEED,
                                             config_hash=config_hash(fs, model))))
    print(f"[done] {model}/{fs}: {time.time()-t_cfg:.0f}s, "
          f"peak_rss={peak_rss_mb():.0f} MB", flush=True)


def stage_run(only=None, force=False):
    ids, y, le, feats = load_features()
    splits = s1.get_splits(y, OUT / "splits.json")
    assert len(splits) == 50, len(splits)
    dev, gpu = device_name()
    todo = [(m, fs) for m in MODELS for fs in FEATURE_SETS
            if only is None or only == f"{m}:{fs}"]
    failed = []
    for model, fs in todo:
        if cache_path(model, fs).exists() and not force:
            print(f"[skip] {model}/{fs} already cached", flush=True)
            continue
        print(f"[run] {model}/{fs} on {len(splits)} blocks, device={dev}",
              flush=True)
        try:
            run_config(model, fs, feats, ids, y, splits, dev)
        except Exception as e:
            # one documented failure is recorded; a retry is a separate launch
            failed.append(f"{model}/{fs}: {type(e).__name__}: {e}")
            print(f"[FAIL] {model}/{fs}: {e}", flush=True)
            traceback.print_exc()
            with open(OUT / "step16_errors.log", "a", encoding="utf-8") as f:
                f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {model}/{fs}\n"
                        f"{traceback.format_exc()}\n")
    if failed:
        print("[run] FAILED configs:\n  " + "\n  ".join(failed), flush=True)
    else:
        print("[run] all requested configs completed", flush=True)


# --------------------------------------------------------------- statistics
def holm(p):
    p = np.asarray(p, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i])
        adj[i] = min(run, 1.0)
    return adj


def reference_folds():
    ref = pd.read_csv(REFERENCE_FILE)
    ref = ref[(ref.model == REFERENCE[0]) & (ref.variant == REFERENCE[1])]
    ref = ref.sort_values("split")
    assert len(ref) == 50, len(ref)
    return ref


def stage_assemble(write_log=True):
    ids, y, le, feats = load_features()
    splits = s1.get_splits(y, OUT / "splits.json")
    n_train = float(np.mean([len(tr) for tr, _ in splits]))
    n_test = float(np.mean([len(te) for _, te in splits]))
    ref = reference_folds()
    ref_bacc = float(ref.bacc.mean())

    fold_rows, oof_rows, cfg_meta = [], [], {}
    for model in MODELS:
        for fs in FEATURE_SETS:
            p = cache_path(model, fs)
            if not p.exists():
                print(f"[assemble] missing cache for {model}/{fs} - skipped",
                      flush=True)
                continue
            z = np.load(p, allow_pickle=True)
            P, F = z["P"], z["folds"]
            peak = float(z["peak_mb"])
            chash = config_hash(fs, model)
            for k, (tr, te) in enumerate(splits):
                acc, bacc, f1, rt = F[k]
                fold_rows.append(dict(model=model, feature_set=fs, split=k,
                                      acc=acc, bacc=bacc, f1=f1,
                                      runtime_s=rt))
                for i, pidx in enumerate(te):
                    Pi = P[k, pidx]
                    assert np.isfinite(Pi).all(), (model, fs, k)
                    row = dict(experiment_id="step16", dataset_version="v467",
                               split_id=k, patient_id=ids[pidx],
                               true_class=CLASSES[y[pidx]],
                               pred_class=CLASSES[int(np.nanargmax(Pi))])
                    for c, name in enumerate(CLASSES):
                        row[f"p_{name}"] = float(Pi[c])
                    row.update(seed=SEED, feature_set=fs, model=model,
                               config_hash=chash)
                    oof_rows.append(row)
            cfg_meta[f"{model}__{fs}"] = dict(
                model=model, feature_set=fs, config_hash=chash,
                peak_rss_mb=round(peak, 1),
                params=("TabPFNClassifier(device=auto, defaults)"
                        if model == "TabPFN" else
                        dict(depth=6, iterations=500, learning_rate=0.05,
                             early_stopping_rounds=50,
                             loss_function="MultiClass",
                             class_weights=("balanced" if model.endswith("_bal")
                                            else None),
                             inner_split="StratifiedShuffleSplit 15%, "
                                         "random_state=42")))

    folds = pd.DataFrame(fold_rows)
    folds.to_csv(OUT / "step16_folds.csv", index=False)

    summ = (folds.groupby(["model", "feature_set"], sort=False)
            .agg(n_blocks=("split", "nunique"),
                 acc_mean=("acc", "mean"), acc_sd=("acc", "std"),
                 bacc_mean=("bacc", "mean"), bacc_sd=("bacc", "std"),
                 f1_mean=("f1", "mean"), f1_sd=("f1", "std"),
                 mean_runtime_s=("runtime_s", "mean"))
            .reset_index())
    summ["acc_mean"] = summ.acc_mean.round(4)
    summ["acc_sd"] = summ.acc_sd.round(4)
    summ["bacc_mean"] = summ.bacc_mean.round(4)
    summ["bacc_sd"] = summ.bacc_sd.round(4)
    summ["f1_mean"] = summ.f1_mean.round(4)
    summ["f1_sd"] = summ.f1_sd.round(4)
    summ["mean_runtime_s"] = summ.mean_runtime_s.round(2)
    summ["delta_bacc_vs_RF_H2"] = (summ.bacc_mean - ref_bacc).round(4)
    summ["peak_rss_mb"] = [cfg_meta.get(f"{m}__{f}", {}).get("peak_rss_mb", np.nan)
                           for m, f in zip(summ.model, summ.feature_set)]
    summ.to_csv(OUT / "step16_summary.csv", index=False)

    # ---- paired tests vs reference RF+H2 (step15a), same 50 blocks
    trows = []
    for model in MODELS:
        for fs in FEATURE_SETS:
            sub = folds[(folds.model == model) & (folds.feature_set == fs)]
            if len(sub) != 50:
                continue
            sub = sub.sort_values("split")
            assert (sub.split.values == np.arange(50)).all()
            for met in ("acc", "bacc", "f1"):
                d, t, p = s1.corrected_ttest(sub[met].values, ref[met].values,
                                             n_train, n_test)
                trows.append(dict(config=f"{model}/{fs}",
                                  model=model, feature_set=fs,
                                  vs=f"{REFERENCE[0]}/{REFERENCE[1]} (step15a)",
                                  metric=met, delta=round(d, 4),
                                  t=round(t, 4) if t == t else np.nan,
                                  p=p, in_family=1))
    # control row: reference against itself (delta = 0) - excluded from Holm
    for met in ("acc", "bacc", "f1"):
        d, t, p = s1.corrected_ttest(ref[met].values, ref[met].values,
                                     n_train, n_test)
        trows.append(dict(config=f"{REFERENCE[0]}/{REFERENCE[1]} (control)",
                          model=REFERENCE[0], feature_set=REFERENCE[1],
                          vs=f"{REFERENCE[0]}/{REFERENCE[1]} (step15a)",
                          metric=met, delta=round(d, 4), t=0.0, p=p,
                          in_family=0))
    tests = pd.DataFrame(trows)
    fam = tests.loc[tests.in_family == 1, "p"].values
    assert len(fam) == 27, len(fam)
    tests["p_holm"] = np.nan
    tests.loc[tests.in_family == 1, "p_holm"] = holm(fam)
    tests.loc[tests.in_family == 0, "p_holm"] = 1.0
    tests["family"] = FAMILY
    tests["significant_05"] = np.where(tests.in_family == 1,
                                       tests.p_holm < 0.05, False)
    tests = tests[["config", "model", "feature_set", "vs", "metric", "delta",
                   "t", "p", "p_holm", "family", "in_family",
                   "significant_05"]]
    tests.round(6).to_csv(OUT / "step16_tests.csv", index=False)

    oof = pd.DataFrame(oof_rows)
    oof.to_csv(OUT / "step16_oof.csv", index=False)

    json.dump(dict(family=FAMILY, n_family_tests=27,
                   reason=("plan fixed 4 feature sets x 3 models x 3 metrics = 36; "
                           "step 16 runs 3 feature sets (snv, base, h2 - H2+new "
                           "features arrive after step 19) x 3 models = 9 configs "
                           "+ RF+H2 reference, i.e. 9 x 3 = 27 actual tests"),
                   reference=f"{REFERENCE[0]}/{REFERENCE[1]}",
                   reference_bacc_mean=ref_bacc,
                   seed=SEED, n_blocks=50, n_train=n_train, n_test=n_test,
                   configs=cfg_meta),
              open(OUT / "step16_configs.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)

    print("\n[summary]", flush=True)
    print(summ.to_string(index=False), flush=True)
    print("\n[tests, p_holm<0.05]", flush=True)
    print(tests[tests.significant_05].to_string(index=False), flush=True)
    print(f"[assemble] step16_folds ({len(folds)} rows), step16_summary "
          f"({len(summ)}), step16_tests ({len(tests)}), step16_oof "
          f"({len(oof)} rows), step16_configs.json", flush=True)
    if write_log:
        append_log(summ, tests)


def append_log(summ, tests):
    best = summ.sort_values("bacc_mean", ascending=False).iloc[0]
    sig = tests[tests.significant_05]
    gains = summ[summ.delta_bacc_vs_RF_H2 >= 0.02]
    lines = [
        "",
        "---",
        "",
        "### 2026-12-10 — Шаг 16: TabPFN и CatBoost на проверенной таблице H2",
        "",
        "| Поле | Значение |",
        "|---|---|",
        "| experiment_id | `step16` |",
        "| дата | 10.12.2026 |",
        "| гипотеза | Смена классификатора (TabPFN — фундаментальная модель, "
        "CatBoost — градиентный бустинг) на тех же 50 блоках и тех же трёх "
        "наборах признаков (SNV 151 / SNV+ABCD 157 / H2 250) даёт устойчивый "
        "прирост bacc ≥ 0,02 относительно эталона RF+H2 = 0,3343. |",
        "| контроль | `results_step1\\step15a_folds.csv`, RF+H2 "
        "(bacc 0,3343), те же 50 блоков `splits.json`, seed=42; "
        "scaler fit только на train; ничего не подбиралось по тесту. |",
        f"| результат | лучшая конфигурация — **{best.model}/{best.feature_set}**: "
        f"acc {best.acc_mean:.4f}, bacc {best.bacc_mean:.4f} "
        f"(Δ {best.delta_bacc_vs_RF_H2:+.4f}), f1 {best.f1_mean:.4f}; "
        f"сумма p_holm<0,05 — {len(sig)} из 27. |",
        f"| решение | {'кандидат(ы) есть (Δbacc ≥ 0,02): ' + ', '.join(gains.model + '/' + gains.feature_set) if len(gains) else 'выигрыша ≥ 0,02 НЕТ — замена классификатора отклонена, остаётся RF+H2 как основная модель; шаг 17 (коррекция α) приоритетнее'} |",
        "| семейство Холма | `step16_v2_27` = 9 конфигураций × 3 метрики = 27 "
        "(плановские 36 = 4 набора × 3 модели × 3 метрики не достижимы: "
        "H2+новые признаки появятся после шага 19, у нас 3 набора × 3 модели "
        "+ эталон). Контроль RF+H2 vs сам себя (delta=0) в семейство не входит. |",
        "| сохранено | `step16_environment.txt`, `step16_folds.csv`, "
        "`step16_summary.csv`, `step16_tests.csv`, `step16_oof.csv`, "
        "`step16_configs.json`, кэш `step16_cache\\`, лог `step16_pip_install.log` |",
        "",
    ]
    with open(Path(s1.RESULTS_DIR).parent.parent / "experiments_log.md",
              "a", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("[log] appended step16 entry to experiments_log.md", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["env", "smoke", "run", "assemble",
                                        "all"], default="run")
    ap.add_argument("--only", default=None,
                    help="run only MODEL:FEATURE_SET (e.g. TabPFN:h2)")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if a.stage in ("env", "all"):
        stage_env()
    if a.stage in ("smoke", "all"):
        stage_smoke()
    if a.stage in ("run", "all"):
        stage_run(only=a.only, force=a.force)
    if a.stage in ("assemble", "all"):
        stage_assemble()
    print(f"[step16] stage={a.stage} finished in {time.time()-t0:.0f}s, "
          f"peak_rss={peak_rss_mb():.0f} MB", flush=True)


if __name__ == "__main__":
    main()
