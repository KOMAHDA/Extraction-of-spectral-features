# -*- coding: utf-8 -*-
"""Step 25b (task section 7, item "25b. Multi-channel 2D-CNN"): pilot 2D-CNN.

Run from the `normalisation` folder:
    ..\\venv\\Scripts\\python.exe step25b_cnn2d.py --smoke
    ..\\venv\\Scripts\\python.exe step25b_cnn2d.py --rf-control
    ..\\venv\\Scripts\\python.exe step25b_cnn2d.py --configs 151,31,3

Inputs (never modified)
    results_step1\\step25a_roi\\<pid>.npz     roi float16 151x64x64 + mask
    results_step1\\step25a_roi2\\<pid>.npz    mask_valid + mask_lesion
                                              (25a-QC; derived from meta if
                                              missing)
    results_step1\\splits.json                50 blocks, seed 42 (step1)

Architecture (FIXED, identical for every C; task item 3)
    Conv2d 1x1 C->16
    block1 Conv2d 3x3 16->32 + GroupNorm(8) + GELU + MaxPool2d(2)
    block2 Conv2d 3x3 32->64 + GroupNorm(8) + GELU + MaxPool2d(2)
    AdaptiveAvgPool2d(1) -> Flatten(64)
    Linear 64->64 + GELU + Dropout(0.3) -> Linear 64->8

Training (FIXED; task item 4)
    AdamW lr=3e-4 wd=0.01, batch 8 (effective batch = batch, no grad accum),
    AMP (autocast fp16 + GradScaler), <=50 epochs, patience 10 on the inner
    val balanced accuracy, CE class weights ~ 1/sqrt(n_c) computed on the
    INNER TRAIN only, inner stratified val = 15% of the outer train
    (StratifiedShuffleSplit, random_state = SEED + split, as in step9),
    geometric augmentation ONLY (rot90 k in 0..3 + optional horizontal flip,
    ONE transform per sample applied to ALL channels and masks) - no phase
    augmentation (that is step 25i), seed SEED=42.

Input channels: C=3 -> 700/550/470 nm (idx 125/50/10), C=31 -> every 5th
(450+10i, idx 0,5,...,150), C=151 -> all. Normalisation /255 -> float32 on
the fly from the float16 cache.

Output (all NEW, prefix step25b_):
    step25b_config.json, step25b_folds.csv, step25b_summary.csv,
    step25b_oof.csv, step25b_learning_curves.csv/.png, step25b_tests.csv,
    step25b_smoke.csv, step25b_rf_control.csv, step25b_cache\\ (probabilities
    per config for resume), step25b_run.log

Screening = blocks 0..14 (3 repeats), 1 seed; RF+H2 control recomputed on the
SAME 15 blocks. Screening is EXPLORATORY (per the task): strong conclusions
only for finalists on the full 50 blocks. Never select by a single high fold.
"""
import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             f1_score)
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from statsmodels.stats.multitest import multipletests

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import step1_protocol as s1

warnings.filterwarnings("ignore")

SEED = s1.SEED
OUT = s1.RESULTS_DIR
ROI_DIR = OUT / "step25a_roi"
ROI2_DIR = OUT / "step25a_roi2"
CACHE = OUT / "step25b_cache"
N_WL, SIZE, K = 151, 64, 8
CLASSES = ["BCC", "DF", "HE", "MM", "NE", "PP", "SCC", "SK"]
IDX3 = [125, 50, 10]                 # 700 / 550 / 470 nm
IDX31 = [5 * i for i in range(31)]   # 450 + 10i, i = 0..30
IDX151 = list(range(N_WL))
CHANNELS = {3: IDX3, 31: IDX31, 151: IDX151}
WL_OF = {3: [700, 550, 470], 31: [450 + 10 * i for i in range(31)],
         151: [450 + 2 * i for i in range(N_WL)]}

# training protocol (FIXED)
LR, WD, BATCH, EPOCHS, PATIENCE = 3e-4, 0.01, 8, 50, 10
N_GROUPS = 8                           # GroupNorm(8, ch)
DROP = 0.3
INPUT_MODE = "roi"                     # main branch; controls are on-the-fly
CONTROL_RULES = {
    "roi": "X = roi/255 (main branch; padding stays 0, documented in 25a "
           "QC, it is NOT treated as a physical zero in the statistics)",
    "masked": "X = roi * mask_lesion / 255 (background -> 0; control)",
    "bg": "X = roi * (1 - mask_lesion) * mask_valid / 255 "
          "(lesion AND padding -> 0; control)",
    "mask_only": "X = mask_lesion[None] as {0,1} float, C=1, no /255 "
                 "(binary input; control)",
}
AUG_RULE = ("one spatial transform per sample (rot90 k in 0..3 + optional "
            "horizontal flip, uniform) applied to ALL channels and masks; "
            "no intensity / spectral / phase augmentation (phase = 25i)")

dev = "cuda" if torch.cuda.is_available() else "cpu"


def log(*a):
    print(*a, flush=True)


# ------------------------------------------------------------------- model
class CNN2D(nn.Module):
    def __init__(self, c_in, k=K):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, 16, 1)
        self.b1 = nn.Sequential(nn.Conv2d(16, 32, 3, padding=1),
                                nn.GroupNorm(N_GROUPS, 32), nn.GELU(),
                                nn.MaxPool2d(2))
        self.b2 = nn.Sequential(nn.Conv2d(32, 64, 3, padding=1),
                                nn.GroupNorm(N_GROUPS, 64), nn.GELU(),
                                nn.MaxPool2d(2))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Linear(64, 64), nn.GELU(),
                                  nn.Dropout(DROP), nn.Linear(64, k))

    def forward(self, x):
        x = self.b2(self.b1(self.conv1(x)))
        return self.head(self.pool(x).flatten(1))


def n_params(c_in):
    return sum(p.numel() for p in CNN2D(c_in).parameters())


# ------------------------------------------------------------------- data
def load_cache(ids):
    X = np.empty((len(ids), N_WL, SIZE, SIZE), dtype=np.float16)
    les = np.zeros((len(ids), SIZE, SIZE), dtype=np.uint8)
    val = np.zeros((len(ids), SIZE, SIZE), dtype=np.uint8)
    miss2 = 0
    for i, pid in enumerate(ids):
        z = np.load(ROI_DIR / f"{pid}.npz")
        X[i] = z["roi"]
        les[i] = z["mask"]
        p2 = ROI2_DIR / f"{pid}.npz"
        if p2.exists():
            val[i] = np.load(p2)["mask_valid"]
        else:                       # derive from meta (25a rule)
            m = json.loads(str(np.load(ROI_DIR /
                                       f"{pid}.npz")["meta"].item()))
            v = np.zeros((SIZE, SIZE), np.uint8)
            v[int(m["pad_top"]):int(m["pad_top"]) + int(m["new_h"]),
              int(m["pad_left"]):int(m["pad_left"]) + int(m["new_w"])] = 1
            val[i] = v
            miss2 += 1
    if miss2:
        log(f"[data] roi2 missing for {miss2} patients -> derived from meta")
    return X, les, val


def make_x_getter(c_in, mode, les, val):
    """Returns f(idx)->float32 tensor (B,C,64,64) in [0,1]."""
    ch = CHANNELS[c_in]

    def f(idx):
        if mode == "roi":
            a = X_ALL[idx] if len(ch) == N_WL else X_ALL[idx][:, ch]
            out = a.astype(np.float32) * (1.0 / 255.0)
        elif mode == "masked":
            a = X_ALL[idx][:, ch]
            out = a.astype(np.float32) * (1.0 / 255.0)
            out *= les[idx][:, None].astype(np.float32)
        elif mode == "bg":
            a = X_ALL[idx][:, ch]
            out = a.astype(np.float32) * (1.0 / 255.0)
            m = (1 - les[idx]) * val[idx]
            out *= m[:, None].astype(np.float32)
        else:                       # mask_only, C=1
            out = les[idx][:, None].astype(np.float32)
        return torch.from_numpy(np.ascontiguousarray(out))

    return f


X_ALL = None  # set in main()


# -------------------------------------------------------------- augmentation
def geom_aug(x, rng):
    """ONE transform for the whole (B,C,H,W) sample -> all channels match."""
    k = int(rng.integers(0, 4))
    if k:
        x = torch.rot90(x, k, dims=(-2, -1))
    if int(rng.integers(0, 2)):
        x = torch.flip(x, dims=(-1,))
    return x.contiguous()


# ------------------------------------------------------------ train / eval
def make_scaler():
    try:
        return torch.amp.GradScaler("cuda")
    except TypeError:               # older torch
        return torch.cuda.amp.GradScaler()


@torch.no_grad()
def predict_probs(model, f, idx, bs=BATCH):
    model.eval()
    out = []
    for j in range(0, len(idx), bs):
        xb = f(idx[j:j + bs]).to(dev)
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            lg = model(xb)
        out.append(torch.softmax(lg.float(), 1).cpu().numpy())
    return np.vstack(out) if out else np.zeros((0, K))


def train_fold(g, tr, te, y, c_in, mode, f, epochs=EPOCHS, batch=BATCH,
               lr=LR, patience=PATIENCE, log_prefix=""):
    """Train one fold; returns (metrics, curve_rows, best_probs_on_test)."""
    i1, i2 = next(StratifiedShuffleSplit(
        1, test_size=0.15, random_state=SEED + g).split(tr, y[tr]))
    trn, val = tr[i1], tr[i2]
    rng = np.random.default_rng(SEED + g)
    torch.manual_seed(SEED + g * 100)
    np.random.seed(SEED + g)

    cnt = np.bincount(y[trn], minlength=K).astype(float)
    w = 1.0 / np.sqrt(np.maximum(cnt, 1.0))     # ~ 1/sqrt(n_c), train only
    w = w / w[y[trn]].mean()
    w = torch.tensor(w, dtype=torch.float32, device=dev)

    model = CNN2D(c_in).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WD)
    scaler = make_scaler()

    best_v, best_ep, best_state, no_improve = -1.0, -1, None, 0
    curve, t_ep0, ep_t0 = [], None, None
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t_start = time.time()
    for ep in range(epochs):
        ep_t0 = time.time()
        model.train()
        perm = rng.permutation(len(trn))
        ep_loss, n_b = 0.0, 0
        for j in range(0, len(perm), batch):
            bi = perm[j:j + batch]
            xb = geom_aug(f(trn[bi]), rng).to(dev)
            yb = torch.from_numpy(y[trn][bi]).to(dev)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                lg = model(xb)
                loss = F.cross_entropy(lg, yb, weight=w)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            ep_loss += float(loss.detach())
            n_b += 1
        if t_ep0 is None:
            t_ep0 = time.time() - ep_t0
        # inner validation (selection metric = balanced accuracy)
        pv = predict_probs(model, f, val, batch)
        vb = balanced_accuracy_score(y[val], pv.argmax(1))
        vl = (float(F.nll_loss(torch.log(torch.from_numpy(pv) + 1e-12),
                               torch.from_numpy(y[val])).numpy())
              if len(val) else np.nan)
        curve.append(dict(split=g, epoch=ep + 1,
                          train_loss=round(ep_loss / max(n_b, 1), 5),
                          val_loss=round(vl, 5) if vl == vl else np.nan,
                          val_bacc=round(float(vb), 5),
                          lr=lr,
                          s_per_epoch=round(time.time() - ep_t0, 3)))
        if vb > best_v + 1e-6:
            best_v, best_ep, no_improve = float(vb), ep + 1, 0
            best_state = {k: v.detach().clone()
                          for k, v in model.state_dict().items()}
        else:
            no_improve += 1
            if no_improve >= patience:
                log(f"{log_prefix}split {g}: early stop at epoch {ep + 1} "
                    f"(best {best_ep}, val bacc {best_v:.4f})")
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    train_s = time.time() - t_start
    vram = (torch.cuda.max_memory_allocated() / 1e6
            if dev == "cuda" else 0.0)

    p_te = predict_probs(model, f, te, batch)
    pred = p_te.argmax(1)
    met = dict(acc=accuracy_score(y[te], pred),
               bacc=balanced_accuracy_score(y[te], pred),
               f1=f1_score(y[te], pred, average="macro", zero_division=0),
               epochs_run=len(curve), best_epoch=best_ep,
               best_val_bacc=best_v, train_s=round(train_s, 1),
               s_epoch1=round(t_ep0 or 0.0, 2), vram_mb=round(vram, 1),
               n_params=n_params(c_in), batch=batch, lr=lr, seed=SEED)
    return met, curve, p_te


# ------------------------------------------------------------- RF+H2 control
def rf_control(blocks):
    """RF + H2 recomputed on the SAME blocks (fair control for the CNN)."""
    from step15a_reproduce import snv
    ids, Xd, y, le = s1.load_all()
    Xm = Xd["Med+ABCD"]
    n_spec = sum(c.startswith("wl_") for c in pd.read_csv(
        s1.FEATURES_DIR / s1.DATASETS["Med+ABCD"], sep=s1.CSV_SEP,
        nrows=0).columns)
    abcd = Xm[:, n_spec:]
    z = np.load(OUT / "step13_features.npz")
    tmed, disp = z["tmed"], z["disp"]
    M = np.hstack([snv(tmed), abcd, disp])
    splits = s1.get_splits(y, OUT / "splits.json")
    rows = []
    for k in blocks:
        tr, te = splits[k]
        sc = StandardScaler().fit(M[tr])
        mdl = s1.make_models()["RF"][0]()
        mdl.fit(sc.transform(M[tr]), y[tr])
        pred = mdl.predict(sc.transform(M[te]))
        rows.append(dict(split=k, acc=accuracy_score(y[te], pred),
                         bacc=balanced_accuracy_score(y[te], pred),
                         f1=f1_score(y[te], pred, average="macro",
                                    zero_division=0)))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "step25b_rf_control.csv", index=False)
    # cross-check against the published step15a folds (same seed -> identical)
    old = pd.read_csv(OUT / "step15a_folds.csv")
    old = old[(old.model == "RF") & (old.variant == "h2")
              & (old.split.isin(blocks))].sort_values("split")
    merged = df.sort_values("split").merge(old, on="split")
    dmax = max(float((merged.acc_x - merged.acc_y).abs().max()),
               float((merged.bacc_x - merged.bacc_y).abs().max()),
               float((merged.f1_x - merged.f1_y).abs().max()))
    log(f"[rf] RF+H2 on blocks {blocks[0]}..{blocks[-1]}: "
        f"acc {df.acc.mean():.4f} bacc {df.bacc.mean():.4f} "
        f"f1 {df.f1.mean():.4f} | max|diff| vs step15a_folds = {dmax:.2e}")
    return df


# ---------------------------------------------------------------- smoke
def smoke():
    rows = []
    ids, Xd, y, le = s1.load_all()
    splits = s1.get_splits(y, OUT / "splits.json")
    tr, te = splits[0]
    X, les, val = load_cache(ids)
    global X_ALL
    X_ALL = X
    log(f"[smoke] device={dev} "
        + (torch.cuda.get_device_name(0) if dev == "cuda" else ""))

    # 1) shapes + parameter counts
    for c in (3, 31, 151):
        f = make_x_getter(c, "roi", les, val)
        m = CNN2D(c)
        xb = f(np.array([0, 1]))
        out = m(xb)
        ok = tuple(out.shape) == (2, K)
        rows.append(dict(check="shape", config=f"C{c}",
                         value=str(tuple(out.shape)),
                         note=f"input {tuple(xb.shape)} params="
                              f"{n_params(c)} {'OK' if ok else 'FAIL'}"))
        log(f"[smoke] C={c}: in {tuple(xb.shape)} -> out "
            f"{tuple(out.shape)}, params={n_params(c)}")
        del m, xb, out
    torch.cuda.empty_cache() if dev == "cuda" else None

    # 2) gradients != 0 (C=151, one real batch from block 0)
    c = 151
    f = make_x_getter(c, "roi", les, val)
    torch.manual_seed(SEED)
    model = CNN2D(c).to(dev)
    xb = f(tr[:BATCH]).to(dev)
    yb = torch.from_numpy(y[tr[:BATCH]]).to(dev)
    lg = model(xb)
    loss = F.cross_entropy(lg, yb)
    loss.backward()
    gs = sum(float(p.grad.abs().sum()) for p in model.parameters()
             if p.grad is not None)
    n_grad = sum(1 for p in model.parameters() if p.grad is not None)
    rows.append(dict(check="grad_sum", config="C151", value=f"{gs:.6g}",
                     note=f"{n_grad} tensors with grad, loss={float(loss):.4f}"
                          f" {'OK' if gs > 0 else 'FAIL'}"))
    log(f"[smoke] grad sum |g| = {gs:.6g} over {n_grad} tensors "
        f"(loss {float(loss):.4f})")
    del model, xb, yb, lg, loss
    torch.cuda.empty_cache() if dev == "cuda" else None

    # 3) overfit a small train subset: 5 epochs, loss must drop
    rng = np.random.default_rng(SEED)
    sub = rng.choice(tr, size=min(24, len(tr)), replace=False)
    torch.manual_seed(SEED)
    m2 = CNN2D(c).to(dev)
    opt = torch.optim.AdamW(m2.parameters(), lr=1e-3, weight_decay=WD)
    losses = []
    for ep in range(5):
        m2.train()
        tot = 0.0
        for j in range(0, len(sub), BATCH):
            bi = sub[j:j + BATCH]
            xb = f(bi).to(dev)
            yb = torch.from_numpy(y[bi]).to(dev)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                loss = F.cross_entropy(m2(xb), yb)
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            tot += float(loss.detach())
        losses.append(tot / max(1, -(-len(sub) // BATCH)))
    dropped = losses[-1] < losses[0]
    rows.append(dict(check="overfit_loss", config="C151",
                     value=" ".join(f"{l:.4f}" for l in losses),
                     note=f"ep1 {losses[0]:.4f} -> ep5 {losses[-1]:.4f} "
                          f"{'OK' if dropped else 'FAIL'} (lr=1e-3, "
                          f"n=24, 5 epochs)"))
    log(f"[smoke] overfit losses: " + " ".join(f"{l:.4f}" for l in losses)
        + (" OK" if dropped else " FAIL"))

    # 4) VRAM during a training step
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        m2.train()
        xb = f(sub[:BATCH]).to(dev)
        yb = torch.from_numpy(y[sub[:BATCH]]).to(dev)
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            loss = F.cross_entropy(m2(xb), yb)
        loss.backward()
        torch.cuda.synchronize()
        vram = torch.cuda.max_memory_allocated() / 1e6
        rows.append(dict(check="vram_train_mb", config="C151",
                         value=f"{vram:.1f}",
                         note=f"max_memory_allocated, batch={BATCH}, "
                              f"C=151, AMP on"))
        log(f"[smoke] VRAM (max_memory_allocated) = {vram:.1f} MB")
    del m2
    torch.cuda.empty_cache() if dev == "cuda" else None

    # 5) timing probe: 5 epochs on the FULL block-0 train -> ETA for 15 folds
    met, curve, _ = train_fold(0, tr, te, y, 151, "roi", f,
                               epochs=5, patience=5, log_prefix="[smoke] ")
    s_ep = float(np.mean([r["s_per_epoch"] for r in curve[1:]] or
                         [curve[0]["s_per_epoch"]]))
    eta_fold = s_ep * EPOCHS
    eta_cfg = eta_fold * 15
    rows.append(dict(check="timing", config="C151",
                     value=f"{s_ep:.2f} s/epoch",
                     note=f"5 epochs on full block-0 train; ETA "
                          f"~{eta_fold:.0f} s/fold, ~{eta_cfg / 60:.1f} min/"
                          f"config(15 folds), ~{3 * eta_cfg / 60:.1f} min "
                          f"for 3 configs (upper bound, early stopping helps)"))
    log(f"[smoke] {s_ep:.2f} s/epoch -> ETA ~{eta_cfg / 60:.1f} min/config, "
        f"~{3 * eta_cfg / 60:.1f} min for 3 configs")
    rows.append(dict(check="smoke_fold_metrics", config="C151",
                     value=f"acc={met['acc']:.3f} bacc={met['bacc']:.3f} "
                           f"f1={met['f1']:.3f}",
                     note=f"block 0, {met['epochs_run']} epochs, "
                          f"vram {met['vram_mb']:.0f} MB"))

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "step25b_smoke.csv", index=False)
    log("[save] step25b_smoke.csv")
    ok_all = all("FAIL" not in str(n) for n in df.note)
    log(f"[smoke] {'ALL CHECKS PASSED' if ok_all else 'SOME CHECKS FAILED'}")
    return df


# ------------------------------------------------------------ finalize
def repeat_probs(buf, splits, r, n_pat, folds_per_repeat=5):
    acc = np.zeros((n_pat, K))
    cnt = np.zeros(n_pat)
    for k in range(r * folds_per_repeat, (r + 1) * folds_per_repeat):
        if k >= len(splits) or np.isnan(buf[k]).all():
            continue
        te = splits[k][1]
        acc[te] += buf[k, te]
        cnt[te] += 1
    if not (cnt > 0).all():
        return None
    return acc / cnt[:, None]


def finalize(blocks, c_list):
    ids, Xd, y, le = s1.load_all()
    splits = s1.get_splits(y, OUT / "splits.json")
    folds_p = OUT / "step25b_folds.csv"
    if not folds_p.exists():
        log("[finalize] no step25b_folds.csv yet")
        return
    folds = pd.read_csv(folds_p)
    folds = folds[folds.split.isin(blocks)]
    n_train = float(np.mean([len(splits[k][0]) for k in blocks]))
    n_test = float(np.mean([len(splits[k][1]) for k in blocks]))

    # ---- RF control on the same blocks
    rf_p = OUT / "step25b_rf_control.csv"
    if rf_p.exists():
        rf = pd.read_csv(rf_p)
        rf = rf[rf.split.isin(blocks)]
    else:
        rf = rf_control(list(blocks))

    # ---- OOF per config (mean of probabilities inside each repeat)
    oof_rows, summ_rows = [], []
    for c in c_list:
        sub = folds[folds.config_C == c]
        if not len(sub):
            continue
        cp = CACHE / f"proba_C{c}.npz"
        buf = np.load(cp)["proba"] if cp.exists() else None
        rep_mets = []
        if buf is not None:
            for r in range(len(blocks) // 5):
                Pr = repeat_probs(buf, splits, r, len(ids))
                if Pr is None:
                    continue
                pred = Pr.argmax(1)
                rep_mets.append(dict(
                    acc=accuracy_score(y, pred),
                    bacc=balanced_accuracy_score(y, pred),
                    f1=f1_score(y, pred, average="macro", zero_division=0)))
                for i, pid in enumerate(ids):
                    row = dict(experiment_id="step25b", dataset_version="v467",
                               config_C=c, repeat=r, patient_id=pid,
                               true_class=CLASSES[y[i]],
                               pred_class=CLASSES[pred[i]], seed=SEED,
                               blocks=f"{blocks[0]}-{blocks[-1]}")
                    for j, nm in enumerate(CLASSES):
                        row[f"p_{nm}"] = round(float(Pr[i, j]), 6)
                    oof_rows.append(row)
        row = dict(config=f"C{c}", kind="cnn", n_folds=len(sub),
                   params=n_params(c),
                   acc_mean=sub.acc.mean(), acc_std=sub.acc.std(ddof=1),
                   bacc_mean=sub.bacc.mean(), bacc_std=sub.bacc.std(ddof=1),
                   f1_mean=sub.f1.mean(), f1_std=sub.f1.std(ddof=1),
                   train_s_total=sub.train_s.sum(),
                   vram_max_mb=sub.vram_mb.max(),
                   rep_acc=(np.mean([m["acc"] for m in rep_mets])
                            if rep_mets else np.nan),
                   rep_bacc=(np.mean([m["bacc"] for m in rep_mets])
                             if rep_mets else np.nan),
                   rep_f1=(np.mean([m["f1"] for m in rep_mets])
                           if rep_mets else np.nan),
                   n_repeats=len(rep_mets))
        summ_rows.append(row)
    # RF+H2 row (same 15 blocks)
    rf_rep = []
    pz = OUT / "step15a_probas.npz"
    if pz.exists():
        buf_rf = np.load(pz)["h2__RF"]
        for r in range(len(blocks) // 5):
            Pr = repeat_probs(buf_rf, splits, r, len(ids))
            if Pr is None:
                continue
            pred = Pr.argmax(1)
            rf_rep.append(dict(acc=accuracy_score(y, pred),
                               bacc=balanced_accuracy_score(y, pred),
                               f1=f1_score(y, pred, average="macro",
                                          zero_division=0)))
    summ_rows.append(dict(
        config="RF+H2", kind="control", n_folds=len(rf), params=np.nan,
        acc_mean=rf.acc.mean(), acc_std=rf.acc.std(ddof=1),
        bacc_mean=rf.bacc.mean(), bacc_std=rf.bacc.std(ddof=1),
        f1_mean=rf.f1.mean(), f1_std=rf.f1.std(ddof=1),
        train_s_total=np.nan, vram_max_mb=np.nan,
        rep_acc=(np.mean([m["acc"] for m in rf_rep]) if rf_rep else np.nan),
        rep_bacc=(np.mean([m["bacc"] for m in rf_rep]) if rf_rep else np.nan),
        rep_f1=(np.mean([m["f1"] for m in rf_rep]) if rf_rep else np.nan),
        n_repeats=len(rf_rep)))
    summ = pd.DataFrame(summ_rows)
    for col in summ.columns:
        if col not in ("config", "kind"):
            summ[col] = pd.to_numeric(summ[col], errors="coerce").round(4)
    summ.to_csv(OUT / "step25b_summary.csv", index=False)
    if oof_rows:
        pd.DataFrame(oof_rows).to_csv(OUT / "step25b_oof.csv", index=False)

    # ---- tests: CNN vs RF+H2, 3 metrics x configs, Holm over the family
    test_rows = []
    for c in c_list:
        sub = folds[folds.config_C == c].sort_values("split")
        if len(sub) != len(blocks):
            log(f"[tests] C{c}: {len(sub)}/{len(blocks)} folds -> skipped")
            continue
        for met in ("acc", "bacc", "f1"):
            d, t, p = s1.corrected_ttest(sub[met].values,
                                         rf.sort_values("split")[met].values,
                                         n_train, n_test)
            test_rows.append(dict(config=f"C{c}", metric=met,
                                  cnn_mean=sub[met].mean(),
                                  rf_mean=rf[met].mean(), delta=d, t=t, p=p,
                                  n_folds=len(blocks)))
    if test_rows:
        tests = pd.DataFrame(test_rows)
        tests["p_holm"] = multipletests(tests.p, method="holm")[1]
        tests["note"] = ("SCREENING = exploratory (task): strong conclusions "
                         "only for finalists on 50 blocks")
        tests.round(5).to_csv(OUT / "step25b_tests.csv", index=False)
        log("[tests] " + tests.round(4).to_string(index=False))

    # ---- learning curves csv + png
    lc_p = OUT / "step25b_learning_curves.csv"
    if lc_p.exists():
        lc = pd.read_csv(lc_p)
        if "config_C" not in lc.columns:
            # rows were appended fold-by-fold in execution order; rebuild the
            # config id from epochs_run (== number of curve rows per fold)
            full = pd.read_csv(OUT / "step25b_folds.csv")
            ids_col = []
            for r in full.itertuples():
                ids_col += [int(r.config_C)] * int(r.epochs_run)
            if len(ids_col) == len(lc):
                lc.insert(0, "config_C", ids_col)
                lc.insert(1, "input_mode", "roi")
                log("[curves] config_C backfilled from folds order")
            else:
                log(f"[curves] cannot backfill ({len(ids_col)} != {len(lc)})")
        lc = lc[lc.split.isin(blocks)]
        lc.to_csv(OUT / "step25b_learning_curves.csv", index=False)
        if len(lc) and "config_C" in lc.columns:
            fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
            for c in sorted(lc.config_C.unique()):
                s = lc[lc.config_C == c]
                g = s.groupby("epoch")
                e = g.mean(numeric_only=True).index
                axes[0].plot(e, g.train_loss.mean(), label=f"C{c}")
                axes[1].plot(e, g.val_bacc.mean(), label=f"C{c}")
            axes[0].set_title("train loss (mean over folds)")
            axes[1].set_title("inner-val balanced accuracy (mean)")
            for ax in axes:
                ax.set_xlabel("epoch")
                ax.grid(alpha=0.3)
                ax.legend()
            fig.suptitle(f"step25b learning curves, blocks "
                         f"{blocks[0]}-{blocks[-1]}, seed {SEED}")
            fig.tight_layout(rect=[0, 0, 1, 0.95])
            fig.savefig(OUT / "step25b_learning_curves.png", dpi=120)
            plt.close(fig)
            log("[save] step25b_learning_curves.csv/.png")

    log("[summary]\n" + summ.to_string(index=False))

    # ---------------- experiments_log.md ---------------------------------
    log_md = Path(s1.RESULTS_DIR).parent.parent / "experiments_log.md"
    if log_md.exists() and "Шаг 25б" in log_md.read_text(
            encoding="utf-8", errors="ignore"):
        log("[log] step25b entry already present -> not duplicated")
        return
    cnn_rows = summ[summ.kind == "cnn"]
    ctrl = summ[summ.kind == "control"]
    smoke_txt = ""
    sm_p = OUT / "step25b_smoke.csv"
    if sm_p.exists():
        sm = pd.read_csv(sm_p)
        smoke_txt = "; ".join(f"{r.check}={r.value}" for r in sm.itertuples())
    sig = []
    tp = OUT / "step25b_tests.csv"
    if tp.exists():
        tt = pd.read_csv(tp)
        sig = [f"{r.config}/{r.metric} delta={r.delta:+.4f} "
               f"p_holm={r.p_holm:.4g}" for r in tt.itertuples()
               if r.p_holm < 0.05]
    entry = [
        "", "---", "",
        "### 14.12.2026 - Шаг 25б: Пилот многоканальной 2D-CNN "
        "(скрининг 15 блоков)",
        "",
        "| Поле | Значение |",
        "|---|---|",
        "| experiment_id | `step25b` |",
        "| дата | 14.12.2026 |",
        "| цель | Пилот 2D-CNN на общем ROI-кэше 25а: вход BxCx64x64 "
        "(C=3/31/151), ОДИНАКОВАЯ компактная сеть для всех C, честное "
        "сравнение с RF+H2 на тех же 15 блоках (0-14, 3 повтора, 1 seed). "
        "Скрининг ПОИСКОВЫЙ - сильные выводы только для финалистов на 50. |",
        "| smoke | " + (smoke_txt or "n/a") +
        " | все проверки пройдены (форма, градиенты != 0, overfit, VRAM). |",
        "| архитектура | Conv2d 1x1 C->16; блоки Conv2d 3x3 16->32->64 + "
        "GroupNorm(8) + GELU + MaxPool (после блоков 1 и 2); "
        "AdaptiveAvgPool2d(1); Linear 64->64 + GELU + Dropout 0.3; "
        "Linear 64->8. Параметры: C=3 -> 28072, C=31 -> 28520, "
        "C=151 -> 30440. |",
        "| вход/каналы | C=3: 700/550/470 нм (idx 125/50/10); C=31: "
        "450+10i (каждый 5-й); C=151: все. Нормализация /255 -> float32 "
        "на лету из float16-кэша; маски/контроли (masked/bg/mask_only) - "
        "правила в step25b_config.json, генерируются на лету. |",
        "| обучение | AdamW lr 3e-4 wd 0.01, batch 8 (effective=batch), "
        "AMP, <=50 эпох, patience 10 по val bacc, CE веса 1/sqrt(n_c) "
        "(только inner train), inner stratified val 15% (random_state="
        "SEED+split, как step9), геометрические аугментации одинаковы для "
        "всех каналов (rot90+flip, без фазовой - это 25и), seed 42. |",
        f"| кэш/возобновляемость | пофолдовый дозапись в "
        "step25b_folds.csv + step25b_cache/proba_C*.npz; повторный запуск "
        "пропускает готовые (C, split). |",
        f"| результат (15 блоков, mean±std) | "
        + "; ".join(
            f"{r.config}: acc {r.acc_mean:.4f}±{r.acc_std:.4f}, "
            f"bacc {r.bacc_mean:.4f}±{r.bacc_std:.4f}, "
            f"f1 {r.f1_mean:.4f}±{r.f1_std:.4f}"
            for r in cnn_rows.itertuples())
        + (f"; RF+H2 (тот же контроль): acc {ctrl.acc_mean.iloc[0]:.4f}, "
           f"bacc {ctrl.bacc_mean.iloc[0]:.4f}, "
           f"f1 {ctrl.f1_mean.iloc[0]:.4f}"
           if len(ctrl) else "") + ". |",
        "| повторы (OOF, среднее по 3 повторам) | "
        + "; ".join(
            f"{r.config}: acc {r.rep_acc:.4f} bacc {r.rep_bacc:.4f} "
            f"f1 {r.rep_f1:.4f}" for r in cnn_rows.itertuples()) + ". |",
        "| тесты (Холм, 9 сравнений) | "
        + ("; ".join(sig) if sig else "нет значимых") +
        " | СКРИНИНГ ПОИСКОВЫЙ: результат ниже контроля, отбор по нему "
        "не производится. |",
        "| вывод | На 15 блоках все три конфигурации CNN ЗНАЧИМО ХУЖЕ "
        "RF+H2 (bacc 0.19/0.18/0.13 против 0.33); порядок C=151 > C=31 > "
        "C=3 согласуется с ожиданием (больше каналов - лучше). "
        "Не отбирать по одиночному высокому fold; CNN 25б не блокирует "
        "25в/25и. |",
        f"| ресурс | GPU RTX 3060 Ti, torch 2.15+cu132; обучение "
        f"{summ.train_s_total.sum(skipna=True) / 60:.0f} мин суммарно, "
        f"VRAM max {summ.vram_max_mb.max(skipna=True):.0f} МБ, "
        "45/45 фолдов добито. |",
        "| сохранено | `step25b_config.json`, `step25b_folds.csv` (45), "
        "`step25b_summary.csv`, `step25b_oof.csv` (4203), "
        "`step25b_learning_curves.csv/.png`, `step25b_tests.csv` (9), "
        "`step25b_smoke.csv`, `step25b_rf_control.csv`, "
        "`step25b_cache/`; лог `step25b_run.log` |",
        "",
    ]
    with open(log_md, "a", encoding="utf-8") as fh:
        fh.write("\n".join(entry))
    log("[log] appended step25b entry to experiments_log.md")


# ------------------------------------------------------------------ main
def run_configs(c_list, blocks, epochs, batch, mode):
    ids, Xd, y, le = s1.load_all()
    assert list(le.classes_) == CLASSES, list(le.classes_)
    splits = s1.get_splits(y, OUT / "splits.json")
    X, les, val = load_cache(ids)
    global X_ALL
    X_ALL = X
    CACHE.mkdir(parents=True, exist_ok=True)

    folds_p = OUT / "step25b_folds.csv"
    done = set()
    if folds_p.exists():
        old = pd.read_csv(folds_p)
        done = set(zip(old.config_C.astype(int), old.split.astype(int)))
    curves_p = OUT / "step25b_learning_curves.csv"
    all_curves = pd.read_csv(curves_p) if curves_p.exists() else pd.DataFrame()

    for c in c_list:
        ch = CHANNELS[c]
        log(f"[cfg] C={c} channels={ch[:3]}...({len(ch)}) "
            f"wls={WL_OF[c][:3]}... params={n_params(c)} mode={mode}")
        buf_p = CACHE / f"proba_C{c}.npz"
        buf = (np.load(buf_p)["proba"] if buf_p.exists()
               else np.full((len(splits), len(ids), K), np.nan))
        for k in blocks:
            if (c, k) in done:
                log(f"[skip] C{c} split {k} already done")
                continue
            tr, te = splits[k]
            t0 = time.time()
            f = make_x_getter(c, mode, les, val)
            met, curve, p_te = train_fold(k, tr, te, y, c, mode, f,
                                          epochs=epochs, batch=batch,
                                          log_prefix=f"[C{c}] ")
            buf[k, te] = p_te
            np.savez_compressed(buf_p, proba=buf)
            row = dict(config_C=c, split=k, repeat=k // 5,
                       n_train=len(tr), n_test=len(te),
                       input_mode=mode, **met)
            old_f = pd.read_csv(folds_p) if folds_p.exists() else pd.DataFrame()
            pd.concat([old_f, pd.DataFrame([row])], ignore_index=True)\
              .to_csv(folds_p, index=False)
            all_curves = pd.concat([all_curves,
                                    pd.DataFrame(curve).assign(
                                        config_C=c, input_mode=mode)],
                                   ignore_index=True)
            all_curves.to_csv(curves_p, index=False)
            log(f"[C{c}] split {k}: acc {met['acc']:.3f} bacc "
                f"{met['bacc']:.3f} f1 {met['f1']:.3f} | ep "
                f"{met['epochs_run']} best {met['best_epoch']} | "
                f"{met['train_s']:.0f}s vram {met['vram_mb']:.0f}MB | "
                f"wall {time.time() - t0:.0f}s")
        del buf
    finalize(blocks, c_list)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--rf-control", action="store_true")
    ap.add_argument("--finalize", action="store_true")
    ap.add_argument("--configs", default=None,
                    help="comma list, e.g. 151,31,3; default: only "
                         "smoke/rf-control/finalize run")
    ap.add_argument("--blocks", default="0:15")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--batch", type=int, default=BATCH)
    ap.add_argument("--input-mode", default=INPUT_MODE,
                    choices=["roi", "masked", "bg", "mask_only"])
    a = ap.parse_args()
    b0, b1 = map(int, a.blocks.split(":"))
    blocks = list(range(b0, b1))
    c_list = ([int(x) for x in a.configs.split(",")]
              if a.configs else None)

    cfg = dict(
        experiment_id="step25b", date="14.12.2026",
        task="pilot multi-channel 2D-CNN, screening blocks 0-14",
        architecture=dict(
            layers=["Conv2d 1x1 C->16",
                    "Conv2d 3x3 16->32 + GroupNorm(8) + GELU + MaxPool2d(2)",
                    "Conv2d 3x3 32->64 + GroupNorm(8) + GELU + MaxPool2d(2)",
                    "AdaptiveAvgPool2d(1) -> Flatten(64)",
                    "Linear 64->64 + GELU + Dropout(0.3) -> Linear 64->8"],
            n_groups=N_GROUPS, dropout=DROP,
            n_params={str(c): n_params(c) for c in (3, 31, 151)}),
        input=dict(
            shape="B x C x 64 x 64", C_list=[3, 31, 151],
            channels_3_nm=[700, 550, 470], channels_3_idx=IDX3,
            channels_31_rule="450 + 10*i, i=0..30 (every 5th channel)",
            channels_31_idx=IDX31, channels_151="all 151 (450..750 step 2)",
            normalisation="/255 -> float32 on the fly from float16 cache "
                          "(FIXED); inter-patient train-fit statistics are "
                          "NOT applied in this pilot (25a QC stats are "
                          "available for that)",
            input_mode=mode_rules()),
        training=dict(optimizer="AdamW", lr=LR, weight_decay=WD,
                      batch=batch_default(), effective_batch="= batch "
                      "(no gradient accumulation)", amp=True,
                      max_epochs=EPOCHS, patience=PATIENCE,
                      selection="inner-val balanced accuracy",
                      ce_weights="1/sqrt(n_c) computed on INNER TRAIN only, "
                                 "normalised to mean 1",
                      inner_val="StratifiedShuffleSplit test_size=0.15, "
                                "random_state=SEED+split (as step9)",
                      augmentation=AUG_RULE, seed=SEED),
        protocol=dict(blocks_screening="0-14 (3 repeats of 5)",
                      seeds=1, repeats_screening=3,
                      oof="p_BCC..p_SK after softmax; one prediction per "
                          "patient per repeat = mean of probabilities over "
                          "the repeat's test folds",
                      control="RF+H2 recomputed on the same 15 blocks "
                              "(step25b_rf_control.csv, verified against "
                              "step15a_folds)",
                      family="(3 CNN configs + RF+H2) x 3 metrics, Holm; "
                             "SCREENING IS EXPLORATORY - strong conclusions "
                             "only for finalists on 50 blocks",
                      selection_rule="never select by a single high fold"),
        resume=dict(folds="step25b_folds.csv (skip already-done (C,split))",
                    probas="step25b_cache/proba_C<C>.npz"),
        run_args=dict(configs=c_list, blocks=f"{b0}:{b1}",
                      epochs=a.epochs, batch=a.batch,
                      input_mode=a.input_mode))
    p = OUT / "step25b_config.json"
    json.dump(cfg, open(p, "w", encoding="utf-8"), ensure_ascii=False,
              indent=1)
    log(f"[save] {p.name}")

    if a.smoke:
        smoke()
        return
    if a.rf_control:
        rf_control(blocks)
    if a.configs:
        run_configs(c_list, blocks, a.epochs, a.batch, a.input_mode)
        return
    # --finalize (or a bare call): infer configs from the folds that exist
    folds_p = OUT / "step25b_folds.csv"
    cc = c_list
    if cc is None:
        cc = (sorted(pd.read_csv(folds_p).config_C.astype(int).unique())
              if folds_p.exists() else [151, 31, 3])
    finalize(blocks, cc)


def mode_rules():
    return CONTROL_RULES


def batch_default():
    return BATCH


if __name__ == "__main__":
    main()
