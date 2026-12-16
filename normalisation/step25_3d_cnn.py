# -*- coding: utf-8 -*-
"""Step 25в (task section 7, item "25в. Compact 3D-CNN"): pilot 3D-CNN.

Run from the `normalisation` folder:
    ..\\venv\\Scripts\\python.exe step25_3d_cnn.py --smoke
    ..\\venv\\Scripts\\python.exe step25_3d_cnn.py --run
    ..\\venv\\Scripts\\python.exe step25_3d_cnn.py --finalize

Inputs (never modified)
    results_step1\\step25a_roi\\<pid>.npz      roi float16 151x64x64 + mask
    results_step1\\splits.json                50 blocks, seed 42 (step1)
    results_step1\\step25b_rf_control.csv     RF+H2 on the same 15 blocks
    results_step1\\step25b_folds.csv          2D-CNN C=151 folds (descriptive)
    results_step1\\step25b_cache\\proba_C151.npz  2D-CNN OOF probas (descr.)
    results_step1\\step15a_probas.npz         RF+H2 OOF probas (h2__RF)

Architecture (FIXED, task item 2)
    Input B x 1 x 151 x 64 x 64  (wavelength axis = "depth", NOT tissue depth)
    Conv3d 1: 1->8,  kernel (7,3,3), stride (2,1,1), padding (3,1,1),
             GroupNorm(8) + GELU; MaxPool3d (2,2,2)     -> 8 x 76 x 64 x 64
    Conv3d 2: 8->16, kernel (5,3,3), stride 1, padding (2,1,1),
             GroupNorm(8) + GELU; MaxPool3d (2,2,2)     -> 16 x 38 x 32 x 32
    Conv3d 3: 16->32, kernel (3,3,3), stride 1, padding (1,1,1),
             GroupNorm(8) + GELU                        -> 32 x 19 x 16 x 16
    Head: AdaptiveAvgPool3d (4,1,1) -> flatten (32*4 = 128)
          -> Linear 128->64 + GELU + Dropout 0.3 -> Linear 64->8

    GroupNorm(8) is FIXED: 8 divides every channel count (8/16/32) and
    matches step25b (N_GROUPS=8) so the two pilots share one normalisation
    style; per-layer it is 1 (conv1, instance-norm-like with affine), 2
    (conv2) and 4 (conv3) channels per group.

Training (FIXED; task item 3 = mirror of step25b_cnn2d.py)
    AdamW lr=3e-4 wd=0.01, batch 8 (effective batch = batch, no grad
    accumulation; reduced and RECORDED if OOM), AMP (autocast fp16 +
    GradScaler), <=50 epochs, patience 10 on the inner val balanced
    accuracy, CE class weights ~ 1/sqrt(n_c) computed on the INNER TRAIN
    only, inner stratified val = 15% of the outer train
    (StratifiedShuffleSplit, random_state = SEED + split, as in step9),
    ONE geometric transform per sample (rot90 k in 0..3 + optional
    horizontal flip) applied to ALL channels (no phase augmentation = 25i),
    seed SEED=42. Only ONE config (C=151 is the input itself; the 3D net
    has no channel variants per the task).

Input normalisation: roi / 255 -> float32 on the fly from the float16
cache - IDENTICAL to step25b for comparability.

Output (all NEW, prefix step25_3d_)
    step25_3d_config.json, step25_3d_folds.csv, step25_3d_summary.csv,
    step25_3d_oof.csv, step25_3d_learning_curves.csv/.png,
    step25_3d_tests.csv, step25_3d_smoke.csv, step25_3d_cache\\ (proba +
    checkpoints per split), step25_3d_run.log

Comparison on the SAME blocks 0..14 (1 seed, 3 repeats):
    RF+H2 control (bacc 0.3324) and 2D-CNN C=151 (bacc 0.1921).
    Holm family = 3: (3D vs RF+H2) x 3 metrics. 3D vs 2D-CNN is
    DESCRIPTIVE only (marked in step25_3d_tests.csv).
    Screening is EXPLORATORY; never select by a single high fold; a 3D
    loss = result of these concrete configurations, not a refutation of
    all 3D nets (task wording, fixed in the conclusion).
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
from statsmodels.stats.multitest import multipletests

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import step1_protocol as s1

warnings.filterwarnings("ignore")

SEED = s1.SEED
OUT = s1.RESULTS_DIR
ROI_DIR = OUT / "step25a_roi"
CACHE = OUT / "step25_3d_cache"
LOG_P = OUT / "step25_3d_run.log"
N_WL, SIZE, K = 151, 64, 8
CLASSES = ["BCC", "DF", "HE", "MM", "NE", "PP", "SCC", "SK"]

# training protocol (FIXED, mirror of step25b)
LR, WD, BATCH, EPOCHS, PATIENCE = 3e-4, 0.01, 8, 50, 10
N_GROUPS = 8                           # GroupNorm(8, ch); see module docstring
DROP = 0.3
ARCH = [
    "Input B x 1 x 151 x 64 x 64 (wavelength axis = depth)",
    "Conv3d 1->8, (7,3,3), stride (2,1,1), pad (3,1,1) + GroupNorm(8) "
    "+ GELU + MaxPool3d(2,2,2)",
    "Conv3d 8->16, (5,3,3), pad (2,1,1) + GroupNorm(8) + GELU "
    "+ MaxPool3d(2,2,2)",
    "Conv3d 16->32, (3,3,3), pad (1,1,1) + GroupNorm(8) + GELU",
    "AdaptiveAvgPool3d(4,1,1) -> Flatten(128) -> Linear 128->64 + GELU "
    "+ Dropout(0.3) -> Linear 64->8",
]

dev = "cuda" if torch.cuda.is_available() else "cpu"
X_ALL = None                           # set in main()/smoke()


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    try:
        with open(LOG_P, "a", encoding="utf-8") as fh:
            fh.write(s + "\n")
    except OSError:
        pass


# ------------------------------------------------------------------- model
class CNN3D(nn.Module):
    def __init__(self, k=K, groups=N_GROUPS):
        super().__init__()
        self.c1 = nn.Sequential(
            nn.Conv3d(1, 8, (7, 3, 3), stride=(2, 1, 1), padding=(3, 1, 1)),
            nn.GroupNorm(groups, 8), nn.GELU(), nn.MaxPool3d((2, 2, 2)))
        self.c2 = nn.Sequential(
            nn.Conv3d(8, 16, (5, 3, 3), padding=(2, 1, 1)),
            nn.GroupNorm(groups, 16), nn.GELU(), nn.MaxPool3d((2, 2, 2)))
        self.c3 = nn.Sequential(
            nn.Conv3d(16, 32, (3, 3, 3), padding=(1, 1, 1)),
            nn.GroupNorm(groups, 32), nn.GELU())
        self.pool = nn.AdaptiveAvgPool3d((4, 1, 1))
        self.head = nn.Sequential(nn.Linear(32 * 4, 64), nn.GELU(),
                                  nn.Dropout(DROP), nn.Linear(64, k))

    def forward(self, x):
        x = self.c3(self.c2(self.c1(x)))
        return self.head(self.pool(x).flatten(1))


def n_params():
    return sum(p.numel() for p in CNN3D().parameters())


# ------------------------------------------------------------------- data
def load_cache(ids):
    X = np.empty((len(ids), N_WL, SIZE, SIZE), dtype=np.float16)
    les = np.zeros((len(ids), SIZE, SIZE), dtype=np.uint8)
    for i, pid in enumerate(ids):
        z = np.load(ROI_DIR / f"{pid}.npz")
        X[i] = z["roi"]
        les[i] = z["mask"]
    return X, les


def make_x_getter():
    """Returns f(idx)->float32 tensor (B,1,151,64,64) in [0,1] (/255)."""
    def f(idx):
        a = X_ALL[idx].astype(np.float32) * (1.0 / 255.0)
        return torch.from_numpy(np.ascontiguousarray(a[:, None]))
    return f


# -------------------------------------------------------------- augmentation
def geom_aug(x, rng):
    """ONE transform for the whole (B,1,D,H,W) sample -> all channels match."""
    k = int(rng.integers(0, 4))
    if k:
        x = torch.rot90(x, k, dims=(-2, -1))       # spatial H,W only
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


def train_fold(g, tr, te, y, f, epochs=EPOCHS, batch=BATCH, lr=LR,
               patience=PATIENCE, log_prefix="", save_ckpt=True):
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

    model = CNN3D().to(dev)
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

    if save_ckpt and dev == "cuda":
        CACHE.mkdir(parents=True, exist_ok=True)
        torch.save(dict(split=g, best_epoch=best_ep, best_val_bacc=best_v,
                        state=best_state,
                        n_params=n_params()),
                   CACHE / f"ckpt_split{g}.pt")

    p_te = predict_probs(model, f, te, batch)
    pred = p_te.argmax(1)
    met = dict(acc=accuracy_score(y[te], pred),
               bacc=balanced_accuracy_score(y[te], pred),
               f1=f1_score(y[te], pred, average="macro", zero_division=0),
               epochs_run=len(curve), best_epoch=best_ep,
               best_val_bacc=best_v, train_s=round(train_s, 1),
               s_epoch1=round(t_ep0 or 0.0, 2), vram_mb=round(vram, 1),
               n_params=n_params(), batch=batch, lr=lr, seed=SEED)
    return met, curve, p_te


# ---------------------------------------------------------------- smoke
def smoke():
    """Task item 1: shape, gradients, small-train overfit, VRAM, timing."""
    rows = []
    ids, Xd, y, le = s1.load_all()
    splits = s1.get_splits(y, OUT / "splits.json")
    tr, te = splits[0]
    global X_ALL
    X_ALL, les = load_cache(ids)
    f = make_x_getter()
    log(f"[smoke] device={dev} "
        + (torch.cuda.get_device_name(0) if dev == "cuda" else ""))

    # 1) shape: B x 1 x 151 x 64 x 64 -> (B, 8)
    torch.manual_seed(SEED)
    m = CNN3D()
    xb = f(np.array([0, 1, 2]))
    out = m(xb)
    ok = tuple(out.shape) == (3, K)
    rows.append(dict(check="shape", value=str(tuple(out.shape)),
                     note=f"input {tuple(xb.shape)} params={n_params()} "
                          f"{'OK' if ok else 'FAIL'}"))
    log(f"[smoke] in {tuple(xb.shape)} -> out {tuple(out.shape)}, "
        f"params={n_params()} {'OK' if ok else 'FAIL'}")
    del m, xb, out

    # 2) gradients != 0 (one real batch from block 0)
    torch.manual_seed(SEED)
    model = CNN3D().to(dev)
    xb = f(tr[:BATCH]).to(dev)
    yb = torch.from_numpy(y[tr[:BATCH]]).to(dev)
    lg = model(xb)
    loss = F.cross_entropy(lg, yb)
    loss.backward()
    gs = sum(float(p.grad.abs().sum()) for p in model.parameters()
             if p.grad is not None)
    n_grad = sum(1 for p in model.parameters() if p.grad is not None)
    rows.append(dict(check="grad_sum", value=f"{gs:.6g}",
                     note=f"{n_grad} tensors with grad, loss={float(loss):.4f}"
                          f" {'OK' if gs > 0 else 'FAIL'}"))
    log(f"[smoke] grad sum |g| = {gs:.6g} over {n_grad} tensors "
        f"(loss {float(loss):.4f})")
    del model, xb, yb, lg, loss
    if dev == "cuda":
        torch.cuda.empty_cache()

    # 3) overfit a small train subset: 5 epochs, loss must drop
    rng = np.random.default_rng(SEED)
    sub = rng.choice(tr, size=min(24, len(tr)), replace=False)
    torch.manual_seed(SEED)
    m2 = CNN3D().to(dev)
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
    rows.append(dict(check="overfit_loss",
                     value=" ".join(f"{l:.4f}" for l in losses),
                     note=f"ep1 {losses[0]:.4f} -> ep5 {losses[-1]:.4f} "
                          f"{'OK' if dropped else 'FAIL'} (lr=1e-3, n=24, "
                          f"5 epochs)"))
    log("[smoke] overfit losses: " + " ".join(f"{l:.4f}" for l in losses)
        + (" OK" if dropped else " FAIL"))

    # 4) VRAM during a training step (fwd+bwd, AMP on)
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
        rows.append(dict(check="vram_train_mb", value=f"{vram:.1f}",
                         note=f"max_memory_allocated, batch={BATCH}, "
                              f"input Bx1x151x64x64, AMP on"))
        log(f"[smoke] VRAM (max_memory_allocated) = {vram:.1f} MB")
    del m2
    if dev == "cuda":
        torch.cuda.empty_cache()

    # 5) timing probe: 5 epochs on the FULL block-0 train -> ETA for 15 folds
    met, curve, _ = train_fold(0, tr, te, y, f, epochs=5, patience=5,
                               log_prefix="[smoke] ", save_ckpt=False)
    s_ep = float(np.mean([r["s_per_epoch"] for r in curve[1:]] or
                         [curve[0]["s_per_epoch"]]))
    eta_fold = s_ep * EPOCHS
    eta_cfg = eta_fold * 15
    rows.append(dict(check="timing", value=f"{s_ep:.2f} s/epoch",
                     note=f"5 epochs on full block-0 train; ETA "
                          f"~{eta_fold:.0f} s/fold, ~{eta_cfg / 60:.1f} min/"
                          f"15 folds (upper bound, early stopping helps)"))
    log(f"[smoke] {s_ep:.2f} s/epoch -> ETA ~{eta_cfg / 60:.1f} min "
        f"/ 15 folds")
    rows.append(dict(check="smoke_fold_metrics",
                     value=f"acc={met['acc']:.3f} bacc={met['bacc']:.3f} "
                           f"f1={met['f1']:.3f}",
                     note=f"block 0, {met['epochs_run']} epochs, "
                          f"vram {met['vram_mb']:.0f} MB"))

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "step25_3d_smoke.csv", index=False)
    log("[save] step25_3d_smoke.csv")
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


def get_rf_folds(blocks):
    p = OUT / "step25b_rf_control.csv"
    if p.exists():
        rf = pd.read_csv(p)
        rf = rf[rf.split.isin(blocks)]
        if len(rf) == len(blocks):
            return rf
    import step25b_cnn2d as s25b           # fallback: recompute on blocks
    return s25b.rf_control(list(blocks))


def get_2d_folds(blocks):
    p = OUT / "step25b_folds.csv"
    if not p.exists():
        return None
    d = pd.read_csv(p)
    d = d[(d.config_C == 151) & (d.split.isin(blocks))]
    return d if len(d) == len(blocks) else None


def finalize(blocks):
    ids, Xd, y, le = s1.load_all()
    splits = s1.get_splits(y, OUT / "splits.json")
    folds_p = OUT / "step25_3d_folds.csv"
    if not folds_p.exists():
        log("[finalize] no step25_3d_folds.csv yet")
        return
    folds = pd.read_csv(folds_p)
    folds = folds[folds.split.isin(blocks)]
    n_train = float(np.mean([len(splits[k][0]) for k in blocks]))
    n_test = float(np.mean([len(splits[k][1]) for k in blocks]))

    rf = get_rf_folds(blocks)
    d2 = get_2d_folds(blocks)

    # ---- OOF per model (mean of probabilities inside each repeat)
    oof_rows, rep_all = [], {}
    models = []
    cp3 = CACHE / "proba_3d.npz"
    if cp3.exists():
        models.append(("step25_3d", "3d_cnn", np.load(cp3)["proba"]))
    pz = OUT / "step15a_probas.npz"
    if pz.exists():
        models.append(("step15a", "rf_h2", np.load(pz)["h2__RF"]))
    cz = OUT / "step25b_cache" / "proba_C151.npz"
    if cz.exists():
        models.append(("step25b", "2d_cnn_c151", np.load(cz)["proba"]))

    for src, name, buf in models:
        rep_mets = []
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
                row = dict(experiment_id="step25_3d", dataset_version="v467",
                           model=name, src=src, repeat=r, patient_id=pid,
                           true_class=CLASSES[y[i]],
                           pred_class=CLASSES[pred[i]], seed=SEED,
                           blocks=f"{blocks[0]}-{blocks[-1]}")
                for j, nm in enumerate(CLASSES):
                    row[f"p_{nm}"] = round(float(Pr[i, j]), 6)
                oof_rows.append(row)
        rep_all[name] = rep_mets
    if oof_rows:
        pd.DataFrame(oof_rows).to_csv(OUT / "step25_3d_oof.csv", index=False)
        log("[save] step25_3d_oof.csv")

    # ---- summary: 3D (main) + RF+H2 + 2D-CNN C=151 (same 15 blocks)
    summ_rows = []
    sub = folds
    if len(sub):
        rep = rep_all.get("3d_cnn", [])
        summ_rows.append(dict(
            model="3D-CNN (step25_3d)", kind="main", n_folds=len(sub),
            params=n_params(),
            acc_mean=sub.acc.mean(), acc_std=sub.acc.std(ddof=1),
            bacc_mean=sub.bacc.mean(), bacc_std=sub.bacc.std(ddof=1),
            f1_mean=sub.f1.mean(), f1_std=sub.f1.std(ddof=1),
            train_s_total=sub.train_s.sum(),
            vram_max_mb=sub.vram_mb.max(),
            rep_acc=(np.mean([m["acc"] for m in rep]) if rep else np.nan),
            rep_bacc=(np.mean([m["bacc"] for m in rep]) if rep else np.nan),
            rep_f1=(np.mean([m["f1"] for m in rep]) if rep else np.nan),
            n_repeats=len(rep)))
    if rf is not None and len(rf):
        rep = rep_all.get("rf_h2", [])
        summ_rows.append(dict(
            model="RF+H2 (control)", kind="control", n_folds=len(rf),
            params=np.nan,
            acc_mean=rf.acc.mean(), acc_std=rf.acc.std(ddof=1),
            bacc_mean=rf.bacc.mean(), bacc_std=rf.bacc.std(ddof=1),
            f1_mean=rf.f1.mean(), f1_std=rf.f1.std(ddof=1),
            train_s_total=np.nan, vram_max_mb=np.nan,
            rep_acc=(np.mean([m["acc"] for m in rep]) if rep else np.nan),
            rep_bacc=(np.mean([m["bacc"] for m in rep]) if rep else np.nan),
            rep_f1=(np.mean([m["f1"] for m in rep]) if rep else np.nan),
            n_repeats=len(rep)))
    if d2 is not None and len(d2):
        rep = rep_all.get("2d_cnn_c151", [])
        summ_rows.append(dict(
            model="2D-CNN C=151 (step25b)", kind="descriptive",
            n_folds=len(d2), params=30440,
            acc_mean=d2.acc.mean(), acc_std=d2.acc.std(ddof=1),
            bacc_mean=d2.bacc.mean(), bacc_std=d2.bacc.std(ddof=1),
            f1_mean=d2.f1.mean(), f1_std=d2.f1.std(ddof=1),
            train_s_total=d2.train_s.sum(),
            vram_max_mb=d2.vram_mb.max(),
            rep_acc=(np.mean([m["acc"] for m in rep]) if rep else np.nan),
            rep_bacc=(np.mean([m["bacc"] for m in rep]) if rep else np.nan),
            rep_f1=(np.mean([m["f1"] for m in rep]) if rep else np.nan),
            n_repeats=len(rep)))
    summ = pd.DataFrame(summ_rows)
    for col in summ.columns:
        if col not in ("model", "kind"):
            summ[col] = pd.to_numeric(summ[col], errors="coerce").round(4)
    summ.to_csv(OUT / "step25_3d_summary.csv", index=False)

    # ---- tests: Holm family = 3 (3D vs RF+H2 x 3 metrics);
    #      3D vs 2D-CNN = DESCRIPTIVE (marked, no Holm correction)
    test_rows = []
    sub = folds.sort_values("split")
    rf_s = rf.sort_values("split") if rf is not None else None
    d2_s = d2.sort_values("split") if d2 is not None else None
    if len(sub) == len(blocks) and rf_s is not None:
        for met in ("acc", "bacc", "f1"):
            d, t, p = s1.corrected_ttest(sub[met].values, rf_s[met].values,
                                         n_train, n_test)
            test_rows.append(dict(pair="3D vs RF+H2", metric=met,
                                  a_mean=sub[met].mean(),
                                  b_mean=rf_s[met].mean(), delta=d, t=t,
                                  p=p, n_folds=len(blocks),
                                  family="HOLM_FAMILY_3"))
        if d2_s is not None:
            for met in ("acc", "bacc", "f1"):
                d, t, p = s1.corrected_ttest(sub[met].values,
                                             d2_s[met].values,
                                             n_train, n_test)
                test_rows.append(dict(pair="3D vs 2D-CNN C151", metric=met,
                                      a_mean=sub[met].mean(),
                                      b_mean=d2_s[met].mean(), delta=d, t=t,
                                      p=p, n_folds=len(blocks),
                                      family="DESCRIPTIVE_not_in_family"))
    if test_rows:
        tests = pd.DataFrame(test_rows)
        tests["p_holm"] = np.nan
        fam = tests.family == "HOLM_FAMILY_3"
        tests.loc[fam, "p_holm"] = multipletests(tests.loc[fam, "p"],
                                                  method="holm")[1]
        tests["note"] = [
            ("HOLM family = 3 (3D vs RF+H2 x acc/bacc/f1); "
             "SCREENING = exploratory, strong conclusions only for "
             "finalists on 50 blocks")
            if f == "HOLM_FAMILY_3" else
            ("DESCRIPTIVE only: 3D vs 2D-CNN is NOT in the Holm family "
             "(task); p is raw, no claim of significance")
            for f in tests.family]
        tests.round(5).to_csv(OUT / "step25_3d_tests.csv", index=False)
        log("[tests] " + tests.round(4).to_string(index=False))

    # ---- learning curves csv + png
    lc_p = OUT / "step25_3d_learning_curves.csv"
    if lc_p.exists():
        lc = pd.read_csv(lc_p)
        lc = lc[lc.split.isin(blocks)]
        lc.to_csv(lc_p, index=False)
        if len(lc):
            g = lc.groupby("epoch")
            e = g.mean(numeric_only=True).index
            fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
            axes[0].plot(e, g.train_loss.mean(), label="3D-CNN")
            axes[0].plot(e, g.val_loss.mean(), label="val loss", ls="--")
            axes[1].plot(e, g.val_bacc.mean(), label="3D-CNN")
            axes[0].set_title("train / val loss (mean over folds)")
            axes[1].set_title("inner-val balanced accuracy (mean)")
            for ax in axes:
                ax.set_xlabel("epoch")
                ax.grid(alpha=0.3)
                ax.legend()
            fig.suptitle(f"step25_3d learning curves, blocks "
                         f"{blocks[0]}-{blocks[-1]}, seed {SEED}")
            fig.tight_layout(rect=[0, 0, 1, 0.95])
            fig.savefig(OUT / "step25_3d_learning_curves.png", dpi=120)
            plt.close(fig)
            log("[save] step25_3d_learning_curves.csv/.png")

    log("[summary]\n" + summ.to_string(index=False))
    update_config(subm=summ, blocks=blocks)
    append_log_md(summ, blocks)


def update_config(subm, blocks):
    """Add results (VRAM/time/params) to step25_3d_config.json."""
    p = OUT / "step25_3d_config.json"
    if not p.exists():
        return
    cfg = json.load(open(p, encoding="utf-8"))
    main = subm[subm.kind == "main"]
    cfg["results"] = dict(
        blocks=f"{blocks[0]}-{blocks[-1]}", n_folds=int(main.n_folds.iloc[0])
        if len(main) else 0,
        n_params=n_params(),
        vram_max_mb=float(main.vram_max_mb.iloc[0]) if len(main) else None,
        train_s_total=float(main.train_s_total.iloc[0]) if len(main) else None,
        batch_recorded=int(pd.read_csv(OUT / "step25_3d_folds.csv").batch.max())
        if (OUT / "step25_3d_folds.csv").exists() else BATCH)
    json.dump(cfg, open(p, "w", encoding="utf-8"), ensure_ascii=False,
              indent=1)
    log(f"[save] {p.name} (results block updated)")


def append_log_md(summ, blocks):
    log_md = Path(s1.RESULTS_DIR).parent.parent / "experiments_log.md"
    if not log_md.exists():
        log("[log] experiments_log.md not found -> skipped")
        return
    if "Шаг 25в" in log_md.read_text(encoding="utf-8", errors="ignore"):
        log("[log] step25_3d entry already present -> not duplicated")
        return
    main = summ[summ.kind == "main"]
    ctrl = summ[summ.kind == "control"]
    desc = summ[summ.kind == "descriptive"]
    smoke_txt = ""
    sm_p = OUT / "step25_3d_smoke.csv"
    if sm_p.exists():
        sm = pd.read_csv(sm_p)
        smoke_txt = "; ".join(f"{r.check}={r.value}" for r in sm.itertuples())
    sig, descr = [], []
    tp = OUT / "step25_3d_tests.csv"
    if tp.exists():
        tt = pd.read_csv(tp)
        for r in tt.itertuples():
            s = (f"{r.metric}: delta={r.delta:+.4f} p_holm={r.p_holm:.4g}"
                 if r.family == "HOLM_FAMILY_3" and r.p_holm == r.p_holm
                 else f"{r.metric}: delta={r.delta:+.4f} p_raw={r.p:.4g}")
            (sig if r.family == "HOLM_FAMILY_3" else descr).append(s)
    m = main.iloc[0] if len(main) else None
    c = ctrl.iloc[0] if len(ctrl) else None
    d = desc.iloc[0] if len(desc) else None
    entry = [
        "", "---", "",
        "### 16.12.2026 - Шаг 25в: Компактная 3D-CNN "
        "(скрининг 15 блоков)",
        "",
        "| Поле | Значение |",
        "|---|---|",
        "| experiment_id | `step25_3d` |",
        "| дата | 16.12.2026 |",
        "| цель | Пилот компактной 3D-CNN на общем ROI-кэше 25а: вход "
        "B×1×151×64×64 (ось длины волны = глубина входа), честное "
        "сравнение с RF+H2 и 2D-CNN C=151 на тех же 15 блоках "
        "(0-14, 3 повтора, 1 seed). Скрининг ПОИСКОВЫЙ. |",
        "| smoke | " + (smoke_txt or "n/a") +
        " | форма, градиенты != 0, overfit, VRAM, время эпохи. |",
        "| архитектура | Conv3d 1→8 (7,3,3) stride (2,1,1) + GroupNorm(8) "
        "+ GELU + MaxPool(2,2,2); Conv3d 8→16 (5,3,3) + GN(8) + GELU + "
        "MaxPool(2,2,2); Conv3d 16→32 (3,3,3) + GN(8) + GELU; "
        "AdaptiveAvgPool3d(4,1,1) → 128 → Linear→64 + GELU + Dropout 0.3 "
        "→ Linear→8. GroupNorm(8): 8 делится на 8/16/32, как в 25б "
        f"(N_GROUPS=8). Параметры: {n_params()}. |",
        "| вход/нормализация | B×1×151×64×64, roi/255 → float32 на лету "
        "из float16-кэша (ИДЕНТИЧНО 25б для сопоставимости); одна "
        "геометрическая аугментация на образец (rot90+flip) для всех "
        "каналов, без фазовой (это 25и). |",
        "| обучение | AdamW lr 3e-4 wd 0.01, batch 8 (effective=batch), "
        "AMP, ≤50 эпох, patience 10 по val bacc, CE веса 1/√n_c (только "
        "inner train), inner stratified val 15% (random_state=SEED+split), "
        "seed 42. Один конфиг (вариантов каналов у 3D по ТЗ нет). |",
        "| кэш/возобновляемость | пофолдовый дозапуск в "
        "step25_3d_folds.csv + step25_3d_cache/proba_3d.npz, чекпоинты "
        "step25_3d_cache/ckpt_split*.pt; повторный запуск пропускает "
        "готовые (split). |",
        "| результат (15 блоков, mean±std) | "
        + (f"3D-CNN: acc {m.acc_mean:.4f}±{m.acc_std:.4f}, "
           f"bacc {m.bacc_mean:.4f}±{m.bacc_std:.4f}, "
           f"f1 {m.f1_mean:.4f}±{m.f1_std:.4f}; "
           if m is not None else "")
        + (f"RF+H2: acc {c.acc_mean:.4f}±{c.acc_std:.4f}, "
           f"bacc {c.bacc_mean:.4f}±{c.bacc_std:.4f}, "
           f"f1 {c.f1_mean:.4f}±{c.f1_std:.4f}; "
           if c is not None else "")
        + (f"2D-CNN C=151 (дескриптивно): acc {d.acc_mean:.4f}, "
           f"bacc {d.bacc_mean:.4f}, f1 {d.f1_mean:.4f}."
           if d is not None else "") + " |",
        "| повторы (OOF, среднее по 3 повторам) | "
        + "; ".join(
            f"{r.model}: acc {r.rep_acc:.4f} bacc {r.rep_bacc:.4f} "
            f"f1 {r.rep_f1:.4f}" for r in summ.itertuples()
            if r.rep_bacc == r.rep_bacc) + ". |",
        "| тесты (семейство Холма = 3) | "
        + ("; ".join(sig) if sig else "нет") +
        " | 3D vs 2D-CNN - ДЕСКРИПТИВНО (вне семейства): "
        + ("; ".join(descr) if descr else "нет") + ". |",
        "| вывод | Сравнение конкретных конфигураций на 15 блоках "
        "(скрининг ПОИСКОВЫЙ). Если 3D проигрывает - это результат "
        "сравнения конкретных конфигураций, а не опровержение всех "
        "3D-сетей. Не отбирать по одиночному высокому fold; сильные "
        "выводы - только для финалистов на 50 блоках. |",
        "| ресурс | GPU RTX 3060 Ti 8GB; обучение "
        + (f"{summ.train_s_total.sum(skipna=True) / 60:.0f} мин суммарно, "
           if "train_s_total" in summ else "")
        + (f"VRAM max {summ.vram_max_mb.max(skipna=True):.0f} МБ, "
           if "vram_max_mb" in summ else "")
        + f"{len(pd.read_csv(OUT / 'step25_3d_folds.csv'))}/15 фолдов. |",
        "| сохранено | `step25_3d_config.json`, `step25_3d_folds.csv`, "
        "`step25_3d_summary.csv`, `step25_3d_oof.csv`, "
        "`step25_3d_learning_curves.csv/.png`, `step25_3d_tests.csv`, "
        "`step25_3d_smoke.csv`, `step25_3d_cache/`; лог "
        "`step25_3d_run.log` |",
        "",
    ]
    with open(log_md, "a", encoding="utf-8") as fh:
        fh.write("\n".join(entry))
    log("[log] appended step25_3d entry to experiments_log.md")


# ------------------------------------------------------------------ main
def run(blocks, epochs, batch):
    ids, Xd, y, le = s1.load_all()
    assert list(le.classes_) == CLASSES, list(le.classes_)
    splits = s1.get_splits(y, OUT / "splits.json")
    global X_ALL
    X_ALL, les = load_cache(ids)
    f = make_x_getter()
    CACHE.mkdir(parents=True, exist_ok=True)

    folds_p = OUT / "step25_3d_folds.csv"
    done = set()
    if folds_p.exists():
        old = pd.read_csv(folds_p)
        done = set(int(s) for s in old.split)
    curves_p = OUT / "step25_3d_learning_curves.csv"
    all_curves = (pd.read_csv(curves_p) if curves_p.exists()
                  else pd.DataFrame())
    buf_p = CACHE / "proba_3d.npz"
    buf = (np.load(buf_p)["proba"] if buf_p.exists()
           else np.full((len(splits), len(ids), K), np.nan))

    log(f"[cfg] 3D-CNN params={n_params()} batch={batch} epochs<={epochs} "
        f"blocks {blocks[0]}-{blocks[-1]} seed {SEED} mode=roi(/255)")
    for k in blocks:
        if k in done:
            log(f"[skip] split {k} already done")
            continue
        tr, te = splits[k]
        t0 = time.time()
        met, curve, p_te = train_fold(k, tr, te, y, f, epochs=epochs,
                                      batch=batch,
                                      log_prefix="[3D] ")
        buf[k, te] = p_te
        np.savez_compressed(buf_p, proba=buf)
        row = dict(model="3d_cnn_c151", split=k, repeat=k // 5,
                   n_train=len(tr), n_test=len(te), input_mode="roi",
                   **met)
        old_f = pd.read_csv(folds_p) if folds_p.exists() else pd.DataFrame()
        pd.concat([old_f, pd.DataFrame([row])], ignore_index=True)\
          .to_csv(folds_p, index=False)
        all_curves = pd.concat([all_curves, pd.DataFrame(curve)
                                .assign(split=k)], ignore_index=True)
        all_curves.to_csv(curves_p, index=False)
        log(f"[3D] split {k}: acc {met['acc']:.3f} bacc {met['bacc']:.3f} "
            f"f1 {met['f1']:.3f} | ep {met['epochs_run']} "
            f"best {met['best_epoch']} | {met['train_s']:.0f}s "
            f"vram {met['vram_mb']:.0f}MB | wall {time.time() - t0:.0f}s")
    finalize(blocks)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--finalize", action="store_true")
    ap.add_argument("--blocks", default="0:15")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--batch", type=int, default=BATCH)
    a = ap.parse_args()
    b0, b1 = map(int, a.blocks.split(":"))
    blocks = list(range(b0, b1))

    cfg = dict(
        experiment_id="step25_3d", date="16.12.2026",
        task="pilot compact 3D-CNN, screening blocks 0-14",
        architecture=dict(layers=ARCH, n_groups=N_GROUPS, dropout=DROP,
                          n_params=n_params(),
                          group_norm_justification=(
                              "8 divides every channel count (8/16/32) and "
                              "matches step25b N_GROUPS=8; 1/2/4 channels "
                              "per group in conv1/2/3 (conv1 is "
                              "instance-norm-like with affine)")),
        input=dict(
            shape="B x 1 x 151 x 64 x 64",
            wavelength_axis="depth of the 3D input (NOT tissue depth)",
            normalisation="/255 -> float32 on the fly from float16 cache "
                          "(IDENTICAL to step25b for comparability)",
            source="results_step1/step25a_roi/<pid>.npz (roi + mask)"),
        training=dict(optimizer="AdamW", lr=LR, weight_decay=WD,
                      batch=a.batch, effective_batch="= batch "
                      "(no gradient accumulation; reduced and recorded if "
                      "OOM)", amp=True, max_epochs=EPOCHS,
                      patience=PATIENCE,
                      selection="inner-val balanced accuracy",
                      ce_weights="1/sqrt(n_c) on INNER TRAIN only, "
                                 "normalised to mean 1",
                      inner_val="StratifiedShuffleSplit test_size=0.15, "
                                "random_state=SEED+split (as step9)",
                      augmentation="one rot90/flip per sample, same for "
                                   "all channels (no phase aug = 25i)",
                      seed=SEED),
        protocol=dict(configs="single: C=151 IS the 3D input (the task "
                              "defines no channel variants for 3D)",
                      blocks_screening="0-14 (3 repeats of 5)", seeds=1,
                      oof="mean of probabilities over the repeat's 5 test "
                          "folds (same scheme as step25b)",
                      controls="RF+H2 (step25b_rf_control.csv, bacc 0.3324) "
                               "and 2D-CNN C=151 (step25b, bacc 0.1921) on "
                               "the SAME 15 blocks",
                      family="Holm family = 3: (3D vs RF+H2) x "
                             "acc/bacc/f1; 3D vs 2D-CNN is DESCRIPTIVE only",
                      screening="EXPLORATORY: strong conclusions only for "
                                "finalists on 50 blocks",
                      selection_rule="never select by a single high fold; a "
                                     "3D loss = these concrete "
                                     "configurations, not a refutation of "
                                     "all 3D nets"),
        resume=dict(folds="step25_3d_folds.csv (skip done splits)",
                    probas="step25_3d_cache/proba_3d.npz",
                    checkpoints="step25_3d_cache/ckpt_split*.pt"),
        run_args=dict(blocks=f"{b0}:{b1}", epochs=a.epochs,
                      batch=a.batch))
    p = OUT / "step25_3d_config.json"
    json.dump(cfg, open(p, "w", encoding="utf-8"), ensure_ascii=False,
              indent=1)
    log(f"[save] {p.name}")

    if a.smoke:
        smoke()
        return
    if a.run:
        run(blocks, a.epochs, a.batch)
        return
    if a.finalize or True:
        finalize(blocks)


if __name__ == "__main__":
    main()
