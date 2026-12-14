# -*- coding: utf-8 -*-
"""Step 22b (plan section "6. Steps 22b and 25a", sub-item 22b):
FIXED pseudo-RGB control -- the step-22 pseudo-RGB used the WHOLE frame and a
bare /255; here the same frozen ResNet18 gets a properly scaled ROI input.

Run from the `normalisation` folder (AFTER step25a_roi_cache.py):
    ..\\venv\\Scripts\\python.exe step22b_rgb_fixed.py

FIXED choices (declared a priori, nothing is tuned on the test set)
-------------------------------------------------------------------
* input     : ROI from the step-25a cache (64x64, 20% margin, centered zero
              padding), 3 fixed channels R=700 / G=550 / B=470 nm, resized
              to 224x224 with INTER_AREA (same as step 22).
* variants  :
    (a) roi_rgb_imagenet : /255 -> [0,1] + ImageNet mean/std
                           (mean=0.485,0.456,0.406, std=0.229,0.224,0.225)
                           = the "correctly scaled" input;
    (b) roi_rgb          : /255 only, NO ImageNet normalisation (control of
                           "what changed");
    (c) pca3             : 3 PCA components fit on the TRAIN embeddings of
                           variant (a) -> RF (optional plan variant).
* encoder   : torchvision ResNet18, IMAGENET1K_V1, fc->Identity, 512-d,
              FROZEN, CUDA; weights already in the local torch.hub cache
              (no download).
* control   : RF+H2 recomputed on the same 50 blocks (step15a = 0.3343) and
              the KNOWN full-frame pseudo-RGB result of step 22
              (rgb_emb/RF bacc 0.1889, rgb_emb/LogReg 0.1950, late 0.3310)
              re-read from step22_summary.csv into the comparison table.
* modelling : exactly as step 22 -- embeddings only: train-only
              StandardScaler -> PCA(32) -> LogReg(C=1,max_iter=2000) / RF
              (n_estimators=200, class_weight=balanced, random_state=42,
              n_jobs=4); late fusion = 0.5*P(H2-RF) + 0.5*P(emb-RF), fixed
              equal weights; every scaler/PCA fit on the OUTER train only.
* Holm family (fixed in advance): 4 configs x 3 metrics = 12 vs RF+H2:
      roi_rgb/RF, roi_rgb_imagenet/RF, late_imagenet/RF, pca3/RF
  (late fusion of the primary, ImageNet-normalised variant; late_nonorm is
   reported descriptively, in_family=0).

NOTE: pseudo-RGB is NOT dermatoscopy and NOT an independent modality; the
ImageNet pretraining domain is not a medical domain.

Outputs (results_step1):
    step22b_embeddings_roi.npy (+ _meta.json) -- 2x467x512 cache
    step22b_folds.csv, step22b_summary.csv, step22b_tests.csv
and appends experiment_id=step22b to experiments_log.md.
"""
import json
import time
import warnings
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             f1_score)
from sklearn.preprocessing import StandardScaler

import step1_protocol as s1

warnings.filterwarnings("ignore")

SEED = s1.SEED
OUT = s1.RESULTS_DIR
ROI_DIR = OUT / "step25a_roi"
CHANNELS = (("R", 700.00), ("G", 550.00), ("B", 470.00))   # fixed, as step22
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
BATCH = 32
PCA_EMB, PCA_PCA3 = 32, 3
FAMILY = "step22b_12"                # 4 configs x 3 metrics (fixed)
REF_H2_15A = 0.3343                  # step15a RF+H2 reference bacc
CLASSES = ["BCC", "DF", "HE", "MM", "NE", "PP", "SCC", "SK"]
EMB_VARIANTS = ["roi_rgb_imagenet", "roi_rgb"]   # index order of the cache


def log(*a):
    print(*a, flush=True)


# ------------------------------------------------------------ ROI pseudo-RGB
def wl_index(wl):
    i = int(round((wl - 450.0) / 2.0))
    assert abs(450.0 + 2.0 * i - wl) < 1e-6, wl
    return i


def roi_rgb_batch(ids):
    """B,H,W,3 uint8 pseudo-RGB of the ROI cache for the fixed channels."""
    idx = [wl_index(w) for _, w in CHANNELS]
    arrs = []
    for pid in ids:
        z = np.load(ROI_DIR / f"{pid}.npz")
        roi = z["roi"].astype(np.float32)               # 151x64x64, 0..255
        rgb = np.transpose(roi[idx], (1, 2, 0))         # 64x64x3
        rgb = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
        arrs.append(cv2.resize(rgb, (224, 224),
                               interpolation=cv2.INTER_AREA))
    return np.stack(arrs)                               # B,224,224,3 uint8


def embed_all(ids):
    """(2, 467, 512) frozen-ResNet18 embeddings of the ROI pseudo-RGB."""
    npy = OUT / "step22b_embeddings_roi.npy"
    meta_p = OUT / "step22b_embeddings_roi_meta.json"
    if npy.exists() and meta_p.exists():
        meta = json.load(open(meta_p, encoding="utf-8"))
        E = np.load(npy)
        if meta.get("ids") == list(ids) and E.shape == (2, len(ids), 512):
            log(f"[embed] cache loaded {E.shape} from {npy.name}")
            return E, meta
        log("[embed] cache mismatch, recomputing")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"[embed] device={device}"
        + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    model = torchvision.models.resnet18(
        weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Identity()
    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)

    out = np.zeros((len(EMB_VARIANTS), len(ids), 512), dtype=np.float32)
    t0 = time.time()
    for i0 in range(0, len(ids), BATCH):
        chunk = ids[i0:i0 + BATCH]
        x = roi_rgb_batch(chunk)                       # B,224,224,3 uint8
        t = torch.from_numpy(x).permute(0, 3, 1, 2).float().div_(255.0)
        t = t.to(device)
        with torch.no_grad():
            f_norm = model((t - mean) / std)            # variant (a)
            f_raw = model(t)                            # variant (b)
        out[0, i0:i0 + len(chunk)] = f_norm.cpu().numpy()
        out[1, i0:i0 + len(chunk)] = f_raw.cpu().numpy()
        log(f"[embed] {min(i0 + BATCH, len(ids))}/{len(ids)} "
            f"({time.time() - t0:.0f}s)")
    np.save(npy, out)
    meta = dict(ids=list(ids),
                order=EMB_VARIANTS,
                channels="R=700.00, G=550.00, B=470.00 nm",
                input="step25a ROI 64x64 -> cv2.resize 224x224 INTER_AREA",
                roi_rgb_imagenet="/255 + ImageNet mean/std",
                roi_rgb="/255 only, NO ImageNet normalisation",
                encoder="resnet18 IMAGENET1K_V1, frozen, fc=Identity, 512-d")
    json.dump(meta, open(meta_p, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    log(f"[embed] saved {npy.name} {out.shape}")
    return out, meta


# ----------------------------------------------------------------- modelling
def rf():
    return RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                  random_state=SEED, n_jobs=4)


def logreg():
    return LogisticRegression(C=1.0, max_iter=2000, random_state=SEED)


def proba_full(model, Z, n_classes=8):
    P = model.predict_proba(Z)
    out = np.zeros((Z.shape[0], n_classes), dtype=float)
    for j, c in enumerate(model.classes_):
        out[:, int(c)] = P[:, j]
    return out


def h2_matrix(ids, y, X):
    Xm = X["Med+ABCD"]
    n_spec = sum(c.startswith("wl_") for c in pd.read_csv(
        s1.FEATURES_DIR / s1.DATASETS["Med+ABCD"], sep=s1.CSV_SEP,
        nrows=0).columns)
    abcd = Xm[:, n_spec:]
    z = np.load(OUT / "step13_features.npz")
    tmed, disp = z["tmed"], z["disp"]
    assert tmed.shape == (len(ids), n_spec) and disp.shape[0] == len(ids), \
        (tmed.shape, disp.shape)
    snv = lambda S: (S - S.mean(1, keepdims=True)) / \
        (S.std(1, keepdims=True) + 1e-12)
    return np.hstack([snv(tmed), abcd, disp])


def holm(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adj = np.empty(len(p))
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(p) - rank) * p[i])
        adj[i] = min(run, 1.0)
    return adj


def cv(ids, y, E, h2, splits):
    """50 blocks; every scaler/PCA fit on the OUTER train only."""
    rows, proba = [], {}
    n_train = float(np.mean([len(tr) for tr, _ in splits]))
    n_test = float(np.mean([len(te) for _, te in splits]))
    for k, (tr, te) in enumerate(splits):
        t0 = time.time()
        P = {}
        for vi, vname in enumerate(EMB_VARIANTS):       # embeddings only
            emb = E[vi]
            sc = StandardScaler().fit(emb[tr])
            Ztr, Zte = sc.transform(emb[tr]), sc.transform(emb[te])
            pca = PCA(n_components=PCA_EMB, random_state=SEED).fit(Ztr)
            Xtr, Xte = pca.transform(Ztr), pca.transform(Zte)
            m_lr = logreg().fit(Xtr, y[tr])
            m_rf = rf().fit(Xtr, y[tr])
            P[f"{vname}/LogReg"] = proba_full(m_lr, Xte)
            P[f"{vname}/RF"] = proba_full(m_rf, Xte)

        # control: H2, train-only scaler, protocol RF
        sch = StandardScaler().fit(h2[tr])
        m_h2 = rf().fit(sch.transform(h2[tr]), y[tr])
        P["h2/RF"] = proba_full(m_h2, sch.transform(h2[te]))

        # (c) PCA-3 on the primary (ImageNet) embeddings, fit on train
        emb0 = E[0]
        sc3 = StandardScaler().fit(emb0[tr])
        p3 = PCA(n_components=PCA_PCA3, random_state=SEED).fit(
            sc3.transform(emb0[tr]))
        m3 = rf().fit(p3.transform(sc3.transform(emb0[tr])), y[tr])
        P["pca3/RF"] = proba_full(m3, p3.transform(sc3.transform(emb0[te])))

        # late fusion, fixed 0.5/0.5 on probabilities
        P["late_imagenet/RF"] = 0.5 * P["h2/RF"] + 0.5 * P[f"{EMB_VARIANTS[0]}/RF"]
        P["late_nonorm/RF"] = 0.5 * P["h2/RF"] + 0.5 * P[f"{EMB_VARIANTS[1]}/RF"]

        for key, PP in P.items():
            v, m = key.split("/")
            pred = PP.argmax(1)
            rows.append(dict(variant=v, model=m, split=k,
                             acc=accuracy_score(y[te], pred),
                             bacc=balanced_accuracy_score(y[te], pred),
                             f1=f1_score(y[te], pred, average="macro",
                                        zero_division=0)))
        proba[k] = {key: PP for key, PP in P.items()}
        log(f"[cv] block {k+1}/{len(splits)} in {time.time()-t0:.1f}s")
    return pd.DataFrame(rows), proba, n_train, n_test


def main():
    t_start = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    ids, X, y, le = s1.load_all()
    assert list(le.classes_) == CLASSES, list(le.classes_)

    missing = [p for p in ids if not (ROI_DIR / f"{p}.npz").exists()]
    if missing:
        raise SystemExit(f"step25a ROI cache missing for {len(missing)} "
                         f"patients, e.g. {missing[:5]} - run step25a first")

    E, meta = embed_all(ids)
    log(f"[norm] variant (a) /255+ImageNet mean/std; variant (b) /255 only; "
        f"ROI 64x64 from step25a cache; pseudo-RGB is NOT dermatoscopy")

    h2 = h2_matrix(ids, y, X)
    log(f"[features] h2 {h2.shape}, emb {E.shape}")

    splits = s1.get_splits(y, OUT / "splits.json")
    assert len(splits) == 50, len(splits)
    n_train = float(np.mean([len(tr) for tr, _ in splits]))
    n_test = float(np.mean([len(te) for _, te in splits]))

    folds, _, n_train, n_test = cv(ids, y, E, h2, splits)
    folds.to_csv(OUT / "step22b_folds.csv", index=False)
    log(f"[save] step22b_folds.csv ({len(folds)} rows)")

    ref = folds[(folds.variant == "h2") & (folds.model == "RF")].sort_values(
        "split").reset_index(drop=True)
    assert len(ref) == 50 and (ref.split.values == np.arange(50)).all()
    ref_bacc = float(ref.bacc.mean())
    log(f"[control] recomputed RF+H2 bacc={ref_bacc:.4f} "
        f"(step15a reference {REF_H2_15A}, diff {ref_bacc - REF_H2_15A:+.4f})")

    summ = (folds.groupby(["variant", "model"], sort=False)
            .agg(n_blocks=("split", "nunique"),
                 acc_mean=("acc", "mean"), acc_sd=("acc", "std"),
                 bacc_mean=("bacc", "mean"), bacc_sd=("bacc", "std"),
                 f1_mean=("f1", "mean"), f1_sd=("f1", "std"))
            .reset_index())
    for c in ("acc_mean", "acc_sd", "bacc_mean", "bacc_sd",
              "f1_mean", "f1_sd"):
        summ[c] = summ[c].round(4)
    summ["delta_bacc_vs_h2"] = (summ.bacc_mean - ref_bacc).round(4)
    summ["delta_bacc_vs_step15a_0.3343"] = (
        summ.bacc_mean - REF_H2_15A).round(4)

    # known FULL-FRAME step-22 results -> comparison table (re-read, no refit)
    old = pd.read_csv(OUT / "step22_summary.csv")
    old_ff = old[old.variant.isin(["rgb_emb", "late"])].copy()
    old_ff["variant"] = "fullframe_" + old_ff.variant
    old_ff["source"] = "step22_fullframe_ref"
    old_rf = float(old[(old.variant == "rgb_emb") &
                       (old.model == "RF")].bacc_mean.iloc[0])
    summ["delta_bacc_vs_fullframe_rgb_RF"] = (
        summ.bacc_mean - old_rf).round(4)
    summ["source"] = "step22b_roi"
    out_summ = pd.concat([summ, old_ff], ignore_index=True)
    out_summ.to_csv(OUT / "step22b_summary.csv", index=False)
    log("[summary] (step22b ROI variants + known full-frame step22 reference)")
    log(out_summ.to_string(index=False))

    # ---- tests: Holm family = 4 configs x 3 metrics vs H2-RF = 12 ----
    configs = [("roi_rgb", "RF"), ("roi_rgb_imagenet", "RF"),
               ("late_imagenet", "RF"), ("pca3", "RF")]

    def sub(v, m):
        d = folds[(folds.variant == v) & (folds.model == m)].sort_values(
            "split")
        assert len(d) == 50 and (d.split.values == np.arange(50)).all()
        return d

    trows = []
    for v, m in configs:
        d = sub(v, m)
        for met in ("acc", "bacc", "f1"):
            dm, t, p = s1.corrected_ttest(d[met].values, ref[met].values,
                                          n_train, n_test)
            trows.append(dict(config=f"{v}/{m}",
                              vs="h2/RF (recomputed, step15a bacc 0.3343)",
                              metric=met, delta=round(dm, 4),
                              t=round(t, 4) if t == t else np.nan, p=p,
                              in_family=1))
    fam = [r["p"] for r in trows if r["in_family"] == 1]
    assert len(fam) == 12, len(fam)
    adj = holm(fam)
    i = 0
    for r in trows:
        if r["in_family"] == 1:
            r["p_holm"] = float(adj[i])
            i += 1
        else:
            r["p_holm"] = 1.0
    # descriptive (NOT in the family): late_nonorm vs h2, LogReg vs RF
    for v, m, vs in (("late_nonorm", "RF", "descriptive (late /255-only)"),
                     ("roi_rgb_imagenet", "LogReg",
                      "descriptive (inside ROI+ImageNet)")):
        d = sub(v, m)
        for met in ("acc", "bacc", "f1"):
            dm, t, p = s1.corrected_ttest(d[met].values, ref[met].values
                                          if v == "late_nonorm"
                                          else sub("roi_rgb_imagenet",
                                                   "RF")[met].values,
                                          n_train, n_test)
            trows.append(dict(config=f"{v}/{m}", vs=vs, metric=met,
                              delta=round(dm, 4),
                              t=round(t, 4) if t == t else np.nan, p=p,
                              in_family=0, p_holm=1.0))
    tests = pd.DataFrame(trows)
    tests["family"] = FAMILY
    tests["significant_05"] = np.where(tests.in_family == 1,
                                       tests.p_holm < 0.05, False)
    tests = tests[["config", "vs", "metric", "delta", "t", "p", "p_holm",
                   "family", "in_family", "significant_05"]]
    tests.round(6).to_csv(OUT / "step22b_tests.csv", index=False)
    sig = tests[tests.significant_05]
    log(f"[tests] family {FAMILY}: 12 tests, significant p_holm<0.05: "
        f"{len(sig)} of 12")
    if len(sig):
        log(sig.to_string(index=False))
    log("[tests] descriptive (in_family=0):")
    log(tests[tests.in_family == 0].to_string(index=False))

    # ------------------------ experiments_log.md --------------------------
    roi_rows = summ[summ.source == "step22b_roi"]
    best = roi_rows.sort_values("bacc_mean", ascending=False).iloc[0]
    gains = roi_rows[roi_rows.delta_bacc_vs_h2 >= 0.02]
    lines = [
        "", "---", "",
        "### 2026-12-14 - Шаг 22б: Исправленный псевдо-RGB (ROI, масштаб)",
        "",
        "| Поле | Значение |",
        "|---|---|",
        "| experiment_id | `step22b` |",
        "| дата | 14.12.2026 |",
        "| гипотеза | Псевдо-RGB из ROI-кэша (шаг 25а, отступ 20%, 64x64) с "
        "КОРРЕКТНЫМ масштабированием (ImageNet transforms) даёт "
        "устойчивый прирост bacc >= 0,02 относительно RF+H2 = 0,3343 на тех "
        "же 50 блоках; полнокадровый RGB шага 22 (bacc 0,1889) служит "
        "контрольным сравнением. |",
        "| варианты | (а) ROI R=700/G=550/B=470 нм -> 224x224 -> /255 + "
        "ImageNet mean/std; (б) то же без ImageNet-нормировки (контроль); "
        "(в) PCA-3 по эмбеддингам (а), fit на train -> RF; позднее "
        "объединение 0,5/0,5 с RF+H2; эмбеддинги полнокадрового RGB "
        "переиспользованы из step22 (без пересчёта). |",
        "| контроль | RF+H2 пересчитан на тех же 50 блоках (bacc "
        f"{ref_bacc:.4f}; шаг 15а = 0,3343); все scaler/PCA только на "
        "train; ResNet18 заморожен (ImageNet, fc->Identity, 512-d, CUDA); "
        "псевдо-RGB - НЕ дерматоскопия и НЕ независимая модальность. |",
        f"| результат | лучший ROI-вариант - **{best.variant}/{best.model}**: "
        f"acc {best.acc_mean:.4f}, bacc {best.bacc_mean:.4f} "
        f"(Δ vs H2 {best.delta_bacc_vs_h2:+.4f}, Δ vs полнокадровый RGB "
        f"{best.delta_bacc_vs_fullframe_rgb_RF:+.4f}), f1 {best.f1_mean:.4f}; "
        f"значимых после Холма - {len(sig)} из 12. |",
        f"| решение | {'кандидат есть (Δbacc >= 0,02): ' + ', '.join(gains.variant + '/' + gains.model) if len(gains) else 'прироста >= 0,02 НЕТ - ROI-псевдо-RGB не даёт выигрыша, остаётся RF+H2'} |",
        "| семейство Холма | `step22b_12` = 4 конфигурации (ROI-RGB RF без "
        "нормировки, ROI+ImageNet RF, позднее объединение RF, PCA-3 RF) x 3 "
        "метрики = 12 против H2-RF; late_nonorm и LogReg - descriptive "
        "(in_family=0). |",
        "| сохранено | `step22b_embeddings_roi.npy` (+meta), "
        "`step22b_folds.csv`, `step22b_summary.csv`, `step22b_tests.csv` |",
        "",
    ]
    with open(Path(s1.RESULTS_DIR).parent.parent / "experiments_log.md",
              "a", encoding="utf-8") as f:
        f.write("\n".join(lines))
    log("[log] appended step22b entry to experiments_log.md")
    log(f"[done] total time {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
