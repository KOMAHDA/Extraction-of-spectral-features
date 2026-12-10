# -*- coding: utf-8 -*-
"""Step 22 (plan section "Step 22. Multimodality (pseudo-RGB)"): visual
modality built from the hypercube ONLY -- external RGB/clinical data do NOT
exist (fixed in the plan, section 2), so the visual modality is a pseudo-RGB
composite of 3 fixed spectral channels.

Run from the `normalisation` folder:
    ..\\venv\\Scripts\\python.exe step22_pseudorgb.py

FIXED choices (declared a priori, nothing is tuned on the test set)
-------------------------------------------------------------------
* channels   : R = 700.00 nm, G = 550.00 nm, B = 470.00 nm. Verified on disk
               before the run: all three wavelengths exist for EVERY patient
               (0 fallbacks), so the fallback rule "largest available <=
               target, else smallest available" is implemented but was NOT
               needed. Recorded per patient in step22_channels.csv /
               step22_embeddings_meta.json.
* norm       : each channel /255 -> [0,1] float32. NO per-image normalisation
               (no histogram matching, no per-image rescale, no skin
               reference) -- fixed and documented here.
* frame      : the whole 1360x1024 frame; masks are NOT applied (fixed).
               Filename pattern accepted: `<pid>_<wl>_nm_aligned.tif` (all
               patients) and, for 724478 only, `<pid>_1_<wl>_nm.tif` (same
               151 channels, same 1360x1024 8-bit frame, registration was
               flagged bad in the audit) -- logged in the meta json.
* encoder    : torchvision ResNet18, weights=ResNet18_Weights.IMAGENET1K_V1,
               all layers except fc -> 512-d, FROZEN (eval() + no_grad(),
               requires_grad=False), input = cv2.resize to 224x224
               (INTER_AREA, fixed) + ImageNet normalisation
               mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225).
               Weights are downloaded once into the local torch.hub cache.
* classifiers: protocol RF (n_estimators=200, class_weight="balanced",
               random_state=42, n_jobs=4) and LogReg(C=1, max_iter=2000).
* protocol   : 50 blocks from results_step1/splits.json (SEED=42), same blocks
               as step15a; EVERY scaler/PCA is fit on the OUTER train only,
               inside each block.

Variants compared (plan: spectral only / pseudo-RGB only / early fusion /
late fusion of probabilities):
    rgb_emb + LogReg, rgb_emb + RF   -- embeddings only, train-only PCA(32)
    h2      + RF                     -- control (recomputed), scaler only
    early   + RF                     -- hstack(H2, emb), train-only PCA(64)
    late    + RF                     -- 0.5*P(H2-RF) + 0.5*P(rgb-RF), fixed
                                        equal weights, no weight search.

CAVEATS (wording for the report):
  * pseudo-RGB is NOT dermatoscopy: it is 3 spectral slices of one
    hyperspectral cube of the same frame, without contact/polarisation
    optics and without any external camera;
  * the ImageNet pretraining domain is NOT a medical/dermatological domain:
    the frozen encoder is only a generic visual feature extractor, it was not
    trained on skin lesions.

Outputs (results_step1):
    step22_embeddings.npy (+ step22_embeddings_meta.json) -- 467x512 cache
    step22_channels.csv      -- chosen wavelength per patient/channel
    step22_folds.csv         -- variant, model, split, acc, bacc, f1
    step22_summary.csv       -- means/sd per config + deltas vs H2
    step22_tests.csv         -- Holm family step22_v2_12 (4 configs x 3
                                metrics vs H2-RF) + descriptive LogReg vs RF
    step22_pseudorgb_example.png -- pseudo-RGB of patient 101932
and appends experiment_id=step22 to experiments_log.md.
"""
import json
import re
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
CUBES = Path(r"D:\Projects\Целый датасет (Разложенный)\registered_cubes")
EXAMPLE_PID = "101932"

# fixed pseudo-RGB channels (nm) -> R, G, B
CHANNELS = (("R", 700.00), ("G", 550.00), ("B", 470.00))
TIF_RE = re.compile(r"^\d+(?:_\d+)?_([0-9.]+)_nm(?:_aligned)?\.tif$")
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
BATCH = 32
PCA_RGB, PCA_EARLY = 32, 64
FAMILY = "step22_v2_12"          # 4 configs x 3 metrics (fixed)
REF_H2_15A = 0.3343              # step15a RF+H2 reference bacc
CLASSES = ["BCC", "DF", "HE", "MM", "NE", "PP", "SCC", "SK"]


def log(*a):
    print(*a, flush=True)


# ------------------------------------------------------------- pseudo-RGB IO
def channel_paths(pid):
    """[(role, wavelength_used, Path)] for one patient; exact match preferred,
    otherwise the fixed fallback rule (largest available <= target, else the
    smallest available). Read-only access."""
    d = CUBES / pid
    if not d.is_dir():
        raise FileNotFoundError(f"missing cube folder: {d}")
    avail = {}
    for f in d.iterdir():
        m = TIF_RE.match(f.name)
        if m:
            avail[float(m.group(1))] = f
    if not avail:
        raise FileNotFoundError(f"no aligned tif in {d}")
    out, fallback = [], 0
    for role, tgt in CHANNELS:
        if tgt in avail:
            out.append((role, tgt, avail[tgt]))
        else:
            le = [w for w in avail if w <= tgt]
            w = max(le) if le else min(avail)
            out.append((role, w, avail[w]))
            fallback += 1
    return out, fallback


def read_gray(path):
    """Read-only: np.fromfile opens the file in binary mode."""
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8),
                        cv2.IMREAD_GRAYSCALE)


def pseudo_rgb(pid):
    """HxWx3 uint8 RGB stack of the 3 fixed channels (whole frame, no mask)."""
    chans, fb = channel_paths(pid)
    planes = []
    for role, wl, path in chans:
        img = read_gray(path)
        if img is None:
            raise RuntimeError(f"cannot decode {path}")
        if img.shape != (1024, 1360):
            raise RuntimeError(f"unexpected shape {img.shape} in {path}")
        planes.append(img)
    return np.stack(planes, axis=2), [w for _, w, _ in chans], fb


def embed_all(ids):
    """467x512 frozen ResNet18 embeddings; cached on disk."""
    npy, meta_p = OUT / "step22_embeddings.npy", OUT / "step22_embeddings_meta.json"
    if npy.exists() and meta_p.exists():
        meta = json.load(open(meta_p, encoding="utf-8"))
        if meta.get("ids") == list(ids):
            E = np.load(npy)
            if E.shape == (len(ids), 512):
                log(f"[embed] cache loaded {E.shape} from {npy.name}")
                return E, meta
            log("[embed] cache shape mismatch, recomputing")
        else:
            log("[embed] cache id order differs, recomputing")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"[embed] device={device}"
        + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1
    model = torchvision.models.resnet18(weights=weights)
    model.fc = nn.Identity()                 # all layers except fc -> 512-d
    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)              # frozen
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)

    rows, chan_rows, n_fb, nonstd = [], [], 0, []
    t0 = time.time()
    for i0 in range(0, len(ids), BATCH):
        chunk = ids[i0:i0 + BATCH]
        arrs, wls_all = [], []
        for pid in chunk:
            rgb, wls, fb = pseudo_rgb(pid)
            n_fb += fb
            wls_all.append(wls)
            if not (CUBES / pid / f"{pid}_700.00_nm_aligned.tif").exists():
                nonstd.append(pid)          # e.g. 724478: *_1_<wl>_nm.tif
            if pid == EXAMPLE_PID:
                png = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))[1]
                png.tofile(str(OUT / "step22_pseudorgb_example.png"))
                log(f"[example] pseudo-RGB saved: {OUT/'step22_pseudorgb_example.png'} "
                    f"(pid {pid}, R/G/B = {wls[0]:.2f}/{wls[1]:.2f}/"
                    f"{wls[2]:.2f} nm, /255, whole frame, NOT dermatoscopy)")
            # fixed resize to 224x224 (INTER_AREA), then /255 and ImageNet norm
            arrs.append(cv2.resize(rgb, (224, 224),
                                   interpolation=cv2.INTER_AREA))
        x = np.stack(arrs)                                   # B,H,W,3 uint8
        t = torch.from_numpy(x).permute(0, 3, 1, 2).float().div_(255.0)
        t = t.to(device)
        t = (t - mean) / std
        with torch.no_grad():                                # frozen encoder
            f = model(t)
        rows.append(f.cpu().numpy().astype(np.float32))
        for pid, wls in zip(chunk, wls_all):
            chan_rows.append(dict(patient_id=pid, wl_R=wls[0],
                                  wl_G=wls[1], wl_B=wls[2]))
        log(f"[embed] {min(i0 + BATCH, len(ids))}/{len(ids)} "
            f"({time.time() - t0:.0f}s)")
    E = np.vstack(rows)
    assert E.shape == (len(ids), 512), E.shape
    np.save(npy, E)
    meta = dict(ids=list(ids), channels="R=700.00, G=550.00, B=470.00 nm",
                norm="per-channel /255 -> [0,1]; NO per-image normalisation",
                encoder="resnet18 IMAGENET1K_V1, frozen, fc=Identity, 512-d",
                input="cv2.resize 224x224 INTER_AREA + ImageNet mean/std",
                n_fallback_channels=int(n_fb),
                nonstandard_filenames=nonstd,
                example_pid=EXAMPLE_PID)
    json.dump(meta, open(meta_p, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    pd.DataFrame(chan_rows).to_csv(OUT / "step22_channels.csv", index=False)
    log(f"[embed] saved {npy.name} {E.shape}, step22_channels.csv "
        f"(fallback channels used: {n_fb}; non-standard file names: "
        f"{nonstd if nonstd else 'none'})")
    return E, meta


# ----------------------------------------------------------------- modelling
def rf():
    """Protocol RF (step1/15), n_jobs fixed to 4 per the performance rule."""
    return RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                  random_state=SEED, n_jobs=4)


def logreg():
    return LogisticRegression(C=1.0, max_iter=2000, random_state=SEED)


def proba_full(model, Z, n_classes=8):
    """predict_proba re-aligned to the global label order 0..n_classes-1."""
    P = model.predict_proba(Z)
    out = np.zeros((Z.shape[0], n_classes), dtype=float)
    for j, c in enumerate(model.classes_):
        out[:, int(c)] = P[:, j]
    return out


def h2_matrix(ids, y, X):
    """H2 = hstack(snv(tmed), abcd, disp) exactly as step15a/step13 (250)."""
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


def cv(ids, y, emb, h2, splits):
    """50 blocks x 5 configs; every scaler/PCA fit on the OUTER train only."""
    rows, proba = [], {}
    n_train = float(np.mean([len(tr) for tr, _ in splits]))
    n_test = float(np.mean([len(te) for _, te in splits]))
    for k, (tr, te) in enumerate(splits):
        t0 = time.time()

        # --- A) embeddings only: train-only StandardScaler -> PCA(32)
        sc = StandardScaler().fit(emb[tr])
        Ztr, Zte = sc.transform(emb[tr]), sc.transform(emb[te])
        pca = PCA(n_components=PCA_RGB, random_state=SEED).fit(Ztr)
        Xtr, Xte = pca.transform(Ztr), pca.transform(Zte)

        m_lr = logreg().fit(Xtr, y[tr])
        m_rf = rf().fit(Xtr, y[tr])
        P_lr, P_rf = proba_full(m_lr, Xte), proba_full(m_rf, Xte)

        # --- B) control: H2, train-only scaler, protocol RF
        sch = StandardScaler().fit(h2[tr])
        Htr, Hte = sch.transform(h2[tr]), sch.transform(h2[te])
        m_h2 = rf().fit(Htr, y[tr])
        P_h2 = proba_full(m_h2, Hte)

        # --- C) early fusion: hstack(H2, emb) -> train-only scaler -> PCA(64) -> RF
        Etr = np.hstack([h2[tr], emb[tr]])
        Ete = np.hstack([h2[te], emb[te]])
        sce = StandardScaler().fit(Etr)
        pcae = PCA(n_components=PCA_EARLY, random_state=SEED).fit(
            sce.transform(Etr))
        m_early = rf().fit(pcae.transform(sce.transform(Etr)), y[tr])
        P_early = proba_full(m_early, pcae.transform(sce.transform(Ete)))

        # --- D) late fusion: equal fixed weights 0.5/0.5 on probabilities
        P_late = 0.5 * P_h2 + 0.5 * P_rf

        for variant, model_name, P in (
                ("rgb_emb", "LogReg", P_lr),
                ("rgb_emb", "RF", P_rf),
                ("h2", "RF", P_h2),
                ("early", "RF", P_early),
                ("late", "RF", P_late)):
            pred = P.argmax(1)
            rows.append(dict(variant=variant, model=model_name, split=k,
                             acc=accuracy_score(y[te], pred),
                             bacc=balanced_accuracy_score(y[te], pred),
                             f1=f1_score(y[te], pred, average="macro",
                                        zero_division=0)))
        proba[k] = dict(rgb_rf=P_rf, h2=P_h2)
        log(f"[cv] block {k+1}/50 in {time.time()-t0:.1f}s")
    return pd.DataFrame(rows), proba, n_train, n_test


def main():
    t_start = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    ids, X, y, le = s1.load_all()
    assert list(le.classes_) == CLASSES, list(le.classes_)

    # pseudo-RGB embeddings (cached) + channel manifest
    emb, meta = embed_all(ids)
    log(f"[channels] fixed R/G/B = 700.00/550.00/470.00 nm; "
        f"fallback channels used: {meta['n_fallback_channels']}")
    log("[norm] per-channel /255 -> [0,1]; NO per-image normalisation; "
        "whole frame, no mask; pseudo-RGB is NOT dermatoscopy; "
        "ImageNet domain != medical domain")

    h2 = h2_matrix(ids, y, X)
    log(f"[features] h2 {h2.shape}, emb {emb.shape}")

    splits = s1.get_splits(y, OUT / "splits.json")
    assert len(splits) == 50, len(splits)
    n_train = float(np.mean([len(tr) for tr, _ in splits]))
    n_test = float(np.mean([len(te) for _, te in splits]))

    folds, _, n_train, n_test = cv(ids, y, emb, h2, splits)
    folds.to_csv(OUT / "step22_folds.csv", index=False)
    log(f"[save] step22_folds.csv ({len(folds)} rows)")

    # reference = recomputed H2-RF on the same blocks (must match step15a)
    ref = folds[(folds.variant == "h2") & (folds.model == "RF")].sort_values(
        "split").reset_index(drop=True)
    assert len(ref) == 50 and (ref.split.values == np.arange(50)).all()
    ref_bacc = float(ref.bacc.mean())
    log(f"[control] recomputed RF+H2 bacc={ref_bacc:.4f} "
        f"(step15a reference {REF_H2_15A}, "
        f"diff {ref_bacc - REF_H2_15A:+.4f})")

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
    summ.to_csv(OUT / "step22_summary.csv", index=False)
    log("[summary]")
    log(summ.to_string(index=False))

    # ---- tests: Holm family = 4 configs x 3 metrics vs H2-RF = 12 ----
    configs = [("rgb_emb", "LogReg"), ("rgb_emb", "RF"),
               ("early", "RF"), ("late", "RF")]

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
    # descriptive: LogReg vs RF inside rgb_emb (NOT part of the family)
    lr, rfr = sub("rgb_emb", "LogReg"), sub("rgb_emb", "RF")
    for met in ("acc", "bacc", "f1"):
        dm, t, p = s1.corrected_ttest(lr[met].values, rfr[met].values,
                                      n_train, n_test)
        trows.append(dict(config="rgb_emb/LogReg vs rgb_emb/RF",
                          vs="descriptive (inside RGB)", metric=met,
                          delta=round(dm, 4),
                          t=round(t, 4) if t == t else np.nan, p=p,
                          in_family=0, p_holm=1.0))
    tests = pd.DataFrame(trows)
    tests["family"] = FAMILY
    tests["significant_05"] = np.where(tests.in_family == 1,
                                       tests.p_holm < 0.05, False)
    tests = tests[["config", "vs", "metric", "delta", "t", "p", "p_holm",
                   "family", "in_family", "significant_05"]]
    tests.round(6).to_csv(OUT / "step22_tests.csv", index=False)
    sig = tests[tests.significant_05]
    log(f"[tests] family {FAMILY}: 12 tests, significant p_holm<0.05: "
        f"{len(sig)} of 12")
    if len(sig):
        log(sig.to_string(index=False))
    log("[tests] descriptive LogReg vs RF inside rgb_emb:")
    log(tests[tests.in_family == 0].to_string(index=False))

    # ------------------------ experiments_log.md entry ------------------------
    best = summ.sort_values("bacc_mean", ascending=False).iloc[0]
    gains = summ[summ.delta_bacc_vs_h2 >= 0.02]
    lines = [
        "",
        "---",
        "",
        "### 2026-12-10 - Шаг 22: Мультимодальность (псевдо-RGB из гиперкуба)",
        "",
        "| Поле | Значение |",
        "|---|---|",
        "| experiment_id | `step22` |",
        "| дата | 10.12.2026 |",
        "| гипотеза | Визуальная модальность (псевдо-RGB из 3 фиксированных "
        "каналов гиперкуба -> замороженный ResNet18/ImageNet эмбеддинги) "
        "сама или в объединении со спектральными признаками даёт устойчивый "
        "прирост bacc >= 0,02 относительно RF+H2 = 0,3343 на тех же 50 "
        "блоках. |",
        "| контроль | RF+H2 (пересчитан в этом же скрипте, bacc "
        f"{ref_bacc:.4f}; шаг 15а = 0,3343), те же 50 блоков splits.json, "
        "seed=42; все scaler/PCA только на train; внешних RGB/клинических "
        "данных НЕТ - берёмся только с гиперкуба (план, п.2). |",
        "| каналы/нормировка | фиксированно R=700.00, G=550.00, B=470.00 нм "
        "(есть у всех пациентов, 0 fallback); каждый канал /255 -> [0,1], "
        "без per-image нормировки; весь кадр 1360x1024, без масок; "
        "псевдо-RGB - НЕ дерматоскопия; домен предобучения ImageNet != "
        "медицинский. |",
        f"| результат | лучший вариант - **{best.variant}/{best.model}**: "
        f"acc {best.acc_mean:.4f}, bacc {best.bacc_mean:.4f} "
        f"(Δ vs H2 {best.delta_bacc_vs_h2:+.4f}), f1 {best.f1_mean:.4f}; "
        f"значимых после Холма (p_holm<0,05) - {len(sig)} из 12. |",
        f"| решение | {'кандидат есть (Δbacc >= 0,02): ' + ', '.join(gains.variant + '/' + gains.model) if len(gains) else 'прироста >= 0,02 НЕТ - визуальная модальность (псевдо-RGB) не даёт выигрыша, остаётся RF+H2 как основная модель'} |",
        "| семейство Холма | `step22_v2_12` = 4 конфигурации (RGB LogReg, "
        "RGB RF, раннее объединение RF, позднее объединение) x 3 метрики = 12 "
        "против H2-RF; descriptive-тест LogReg vs RF внутри RGB в семейство "
        "не входит (in_family=0). |",
        "| сохранено | `step22_embeddings.npy` (+meta), "
        "`step22_channels.csv`, `step22_folds.csv`, `step22_summary.csv`, "
        "`step22_tests.csv`, `step22_pseudorgb_example.png` |",
        "",
    ]
    with open(Path(s1.RESULTS_DIR).parent.parent / "experiments_log.md",
              "a", encoding="utf-8") as f:
        f.write("\n".join(lines))
    log("[log] appended step22 entry to experiments_log.md")
    log(f"[done] total time {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
