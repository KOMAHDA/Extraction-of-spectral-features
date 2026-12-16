# -*- coding: utf-8 -*-
"""Step 25i (task section 8, item "25i - phase augmentation"): phase
sub-discretisation of the hypercubes - the research supervisor's idea.

Run from the `normalisation` folder:
    ..\\venv\\Scripts\\python.exe step25i_phases.py --gen
    ..\\venv\\Scripts\\python.exe step25i_phases.py --smoke
    ..\\venv\\Scripts\\python.exe step25i_phases.py --train --variants B,C
    ..\\venv\\Scripts\\python.exe step25i_phases.py --finalize

Inputs (READ-ONLY)
    results_step1\\step25a_precrop\\<pid>.npz   crop uint8 151xh xw (bbox+20%,
                                                ORIGINAL resolution, no resize)
                                                + mask_lesion + meta
    results_step1\\step25a_roi\\<pid>.npz       standard ROI 151x64x64 (A)
    results_step1\\step25a_roi2\\<pid>.npz      mask_valid + mask_lesion
    results_step1\\step25b_folds.csv            A = step25b C=151 (bacc 0.1921)
    results_step1\\step25b_cache\\proba_C151.npz  A OOF probabilities
    results_step1\\splits.json                  50 blocks, seed 42 (step1)

PHASE RULE (task item 1, BEFORE any resize - the interpolated 64x64 is NOT
the phase source)
    even trim  : h2 = h - h%2, w2 = w - w%2 (drop the last row/column when
                 odd; ONE rule for everyone, logged per patient)
    phases     : X[:, dy::2, dx::2] for (dy,dx) in {(0,0),(0,1),(1,0),(1,1)};
                 the SAME spatial offset for all 151 channels (one offset per
                 phase, not per channel); mask_lesion shifted identically
    resize     : AFTER the phase selection, fit into 64x64 preserving aspect
                 (same rule as step25a: scale=min(64/w,64/h), round, centred
                 zero padding), channels INTER_AREA, mask INTER_NEAREST
    caveat     : the subsequent resize still mixes spectra - "no interpolation"
                 applies ONLY to the phase selection itself (task item 3)

Artificial test (task item 2): the four raw phases are re-assembled into the
even crop; max|diff| must be 0 (per patient, crop AND mask) ->
step25i_phase_qc.csv.

Experiment matrix (task item 5; A is REUSED from step25b, never retrained):
    A  control      standard ROI, anti-aliasing resize   = step25b C=151
    B  fixed phase  train (0,0), test (0,0)
    C  phase aug    train random phase per patient ACCESS, test (0,0)
    D  C + TTA      same trained C net, test = mean of the 4 phase
                    probability vectors (averaged BEFORE patient metrics)
    E  combination  only if the C-B signal is positive: C net + TTA over
                    4 phases x 8 rot90/flip transforms; geometric control
                    WITHOUT phase augmentation = B net + the same 8
                    transforms (B is trained without phase augmentation)

Budget parity (task item 4): identical inner split (random_state=SEED+split),
identical batch -> IDENTICAL optimizer steps per epoch for B and C; identical
max epochs / patience / selection rule; patient contribution = exactly one
sample per patient per epoch in every variant (phases never duplicate or split
patients across folds). epochs_run may differ only through the shared early-
stopping rule; both values are recorded (steps_epoch, steps_total).

Outputs (all NEW, prefix step25i_):
    step25i_config.json, step25i_phase_qc.csv, step25i_phase_examples.png,
    step25i_folds.csv, step25i_summary.csv, step25i_oof.csv,
    step25i_phase_probs.csv, step25i_learning_curves.csv/.png,
    step25i_tests.csv (family = 9 = 3 comparisons x 3 metrics, Holm),
    step25i_phases\\<pid>.npz (phase cache), step25i_cache\\ (probas +
    checkpoints), step25i_run.log
"""
import argparse
import json
import math
import time
import warnings
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             f1_score)
from sklearn.model_selection import StratifiedShuffleSplit
from statsmodels.stats.multitest import multipletests

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import step1_protocol as s1
import step25b_cnn2d as s25b

warnings.filterwarnings("ignore")

SEED = s1.SEED
OUT = s1.RESULTS_DIR
PRE_DIR = OUT / "step25a_precrop"
ROI_DIR = OUT / "step25a_roi"
PH_DIR = OUT / "step25i_phases"
CACHE = OUT / "step25i_cache"
LOG_P = Path(__file__).with_name("step25i_run.log")
N_WL, SIZE, K = 151, 64, 8
CLASSES = ["BCC", "DF", "HE", "MM", "NE", "PP", "SCC", "SK"]
PHASES = [(0, 0), (0, 1), (1, 0), (1, 1)]          # (dy, dx)
PH_NAMES = ["00", "01", "10", "11"]
WL600 = 75                                          # 450 + 2*75 = 600 nm

# training protocol - MIRROR of step25b (FIXED)
LR, WD, BATCH, EPOCHS, PATIENCE = 3e-4, 0.01, 8, 50, 10
N_GROUPS, DROP = 8, 0.3
VARIANTS = ("A", "B", "C", "D")

TRIM_RULE = ("h2 = h - h%2, w2 = w - w%2 (drop last row/column when odd); "
             "ONE rule for all patients, logged")
PHASE_RULE = ("X[:, dy::2, dx::2] on the PRE-RESIZE precrop crop, the same "
              "(dy,dx) offset for all 151 channels; mask_lesion shifted "
              "identically; phase selection happens BEFORE the resize "
              "(the interpolated 64x64 is never the phase source)")
RESIZE_RULE = ("fit into 64x64 preserving aspect (scale=min(64/w,64/h), "
               "round, centred zero padding), channels INTER_AREA, mask "
               "INTER_NEAREST - identical to step25a geometry")
RESIZE_CAVEAT = ("the subsequent resize still mixes spectra: 'no "
                 "interpolation' applies ONLY to the phase selection itself; "
                 "B is therefore compared against the anti-aliased A on the "
                 "same 64x64 size (B-A)")

dev = "cuda" if torch.cuda.is_available() else "cpu"


def log(*a):
    print(*a, flush=True)
    try:
        with open(LOG_P, "a", encoding="utf-8") as fh:
            fh.write(" ".join(str(x) for x in a) + "\n")
    except OSError:
        pass


# --------------------------------------------------------------- geometry
def fit_resize(chw, nearest=False):
    """(C,h,w) or (h,w) -> fit into SIZE x SIZE + centred zero padding."""
    if chw.ndim == 2:
        h, w = chw.shape
        c = None
    else:
        c, h, w = chw.shape
    scale = min(SIZE / w, SIZE / h)
    nw = max(1, min(SIZE, int(round(w * scale))))
    nh = max(1, min(SIZE, int(round(h * scale))))
    pl, pt = (SIZE - nw) // 2, (SIZE - nh) // 2
    interp = cv2.INTER_NEAREST if nearest else cv2.INTER_AREA
    if c is None:
        r = cv2.resize(chw, (nw, nh), interpolation=interp)
        out = np.zeros((SIZE, SIZE), dtype=chw.dtype)
        out[pt:pt + nh, pl:pl + nw] = r
    else:
        out = np.zeros((c, SIZE, SIZE), dtype=chw.dtype)
        for i in range(c):                     # cv2.resize: <=4 ch reliably
            r = cv2.resize(chw[i], (nw, nh), interpolation=interp)
            out[i, pt:pt + nh, pl:pl + nw] = r
    return out, dict(new_w=nw, new_h=nh, pad_left=pl, pad_top=pt)


# ------------------------------------------------------------------ gen
def gen():
    t0 = time.time()
    ids, Xd, y, le = s1.load_all()
    cls_of = dict(zip(ids, le.inverse_transform(y)))
    PH_DIR.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)

    rows, n_trim_h, n_trim_w, n_missing = [], 0, 0, 0
    rebuild_crop_max, rebuild_mask_max = 0, 0
    for i, pid in enumerate(ids):
        p = PRE_DIR / f"{pid}.npz"
        if not p.exists():
            n_missing += 1
            continue
        z = np.load(p)
        crop = z["crop"]                       # (151, h, w) uint8
        msk = z["mask_lesion"]                 # (h, w) uint8
        h, w = msk.shape
        he, we = h - h % 2, w - w % 2
        trim_h, trim_w = int(he != h), int(we != w)
        n_trim_h += trim_h
        n_trim_w += trim_w
        c2 = crop[:, :he, :we]
        m2 = msk[:he, :we]

        # ---- raw phases + artificial re-assembly test (task item 2)
        ph_raw, rec_c = [], np.empty_like(c2)
        rec_m = np.zeros_like(m2)
        for j, (dy, dx) in enumerate(PHASES):
            pr = c2[:, dy::2, dx::2]
            pm = m2[dy::2, dx::2]
            ph_raw.append((pr, pm))
            rec_c[:, dy::2, dx::2] = pr
            rec_m[dy::2, dx::2] = pm
        d_c = int(np.abs(rec_c.astype(np.int16) -
                         c2.astype(np.int16)).max()) if c2.size else 0
        d_m = int(np.abs(rec_m.astype(np.int16) -
                         m2.astype(np.int16)).max()) if m2.size else 0
        rebuild_crop_max = max(rebuild_crop_max, d_c)
        rebuild_mask_max = max(rebuild_mask_max, d_m)

        # ---- anti-aliased reference on the SAME even area (degradation)
        ref64, g_ref = fit_resize(c2)

        # ---- phase selection BEFORE resize, then resize to 64x64
        phases = np.zeros((4, N_WL, SIZE, SIZE), dtype=np.uint8)
        masks = np.zeros((4, SIZE, SIZE), dtype=np.uint8)
        geoms = []
        les_orig = float(m2.sum())
        frac_orig = les_orig / max(he * we, 1)
        for j, (dy, dx) in enumerate(PHASES):
            pr, pm = ph_raw[j]
            l64, g = fit_resize(pr)
            m64, _ = fit_resize(pm, nearest=True)
            m64 = (m64 > 0).astype(np.uint8)
            phases[j] = l64
            masks[j] = m64
            geoms.append(dict(dy=dy, dx=dx, phase_h=pr.shape[1],
                              phase_w=pr.shape[2], **g))
            deg = float(np.abs(l64.astype(np.int16) -
                               ref64.astype(np.int16)).mean())
            content = max(g["new_w"] * g["new_h"], 1)
            les64 = int(m64.sum())
            rows.append(dict(
                patient_id=pid, phase=j,
                phase_name=PH_NAMES[j], dy=dy, dx=dx,
                **{"class": cls_of[pid]},
                crop_h=h, crop_w=w, even_h=he, even_w=we,
                trim_h=trim_h, trim_w=trim_w,
                phase_h=pr.shape[1], phase_w=pr.shape[2],
                new_w=g["new_w"], new_h=g["new_h"],
                pad_left=g["pad_left"], pad_top=g["pad_top"],
                valid_frac=round(content / (SIZE * SIZE), 6),
                ref_new_w=g_ref["new_w"], ref_new_h=g_ref["new_h"],
                lesion_px_orig=int(les_orig),
                lesion_frac_orig=round(frac_orig, 6),
                lesion_px64=les64,
                lesion_frac64_grid=round(les64 / (SIZE * SIZE), 6),
                lesion_frac64_content=round(les64 / content, 6),
                lesion_ratio_content=round(
                    (les64 / content) / max(frac_orig, 1e-9), 4),
                empty_mask=int(les64 == 0),
                lost_mask=int(les_orig > 0 and les64 == 0),
                deg_mae_uint8=round(deg, 4),
                deg_mae_norm=round(deg / 255.0, 6),
                rebuild_maxdiff_crop=d_c,
                rebuild_maxdiff_mask=d_m))

        np.savez_compressed(PH_DIR / f"{pid}.npz", phases=phases,
                            masks=masks,
                            meta=np.array(json.dumps(dict(
                                even_h=he, even_w=we, trim_h=trim_h,
                                trim_w=trim_w, geoms=geoms,
                                rule=PHASE_RULE, trim_rule=TRIM_RULE),
                                ensure_ascii=False)))
        if (i + 1) % 50 == 0:
            log(f"[gen] {i + 1}/{len(ids)} ({time.time() - t0:.0f}s)")

    qc = pd.DataFrame(rows)
    qc.to_csv(OUT / "step25i_phase_qc.csv", index=False)
    log(f"[gen] {len(qc)} rows, {len(ids) - n_missing} patients "
        f"({time.time() - t0:.0f}s); missing precrop: {n_missing}")
    log(f"[gen] odd trims: h={n_trim_h}, w={n_trim_w} (rule: {TRIM_RULE})")
    log(f"[test] re-assembly of 4 phases -> even crop: "
        f"max|diff| crop={rebuild_crop_max}, mask={rebuild_mask_max} "
        f"({'PASS' if rebuild_crop_max == 0 and rebuild_mask_max == 0 else 'FAIL'})")
    log(f"[qc] empty masks after phase: {int(qc.empty_mask.sum())} "
        f"({qc.patient_id.nunique()} patients, "
        f"lost: {int(qc.lost_mask.sum())}); "
        f"degradation mean|L-H| = {qc.deg_mae_uint8.mean():.3f} uint8 "
        f"(norm {qc.deg_mae_norm.mean():.5f}), "
        f"max {qc.deg_mae_uint8.max():.3f}")
    log(f"[qc] lesion fraction content/orig ratio: "
        f"mean {qc.lesion_ratio_content.mean():.4f}, "
        f"min {qc.lesion_ratio_content.min():.4f}, "
        f"max {qc.lesion_ratio_content.max():.4f}; "
        f"valid_frac mean {qc.valid_frac.mean():.4f}")

    examples(qc, ids, cls_of)
    write_config(dict(gen=dict(
        patients=len(ids) - n_missing, rows=len(qc),
        odd_trim_h=n_trim_h, odd_trim_w=n_trim_w,
        rebuild_maxdiff_crop=rebuild_crop_max,
        rebuild_maxdiff_mask=rebuild_mask_max,
        empty_masks=int(qc.empty_mask.sum()),
        lost_masks=int(qc.lost_mask.sum()),
        deg_mae_uint8_mean=round(float(qc.deg_mae_uint8.mean()), 4),
        deg_mae_norm_mean=round(float(qc.deg_mae_norm.mean()), 6),
        lesion_ratio_mean=round(float(qc.lesion_ratio_content.mean()), 4),
        valid_frac_mean=round(float(qc.valid_frac.mean()), 4),
        seconds=round(time.time() - t0, 1))))
    log(f"[save] step25i_phase_qc.csv, step25i_phase_examples.png, "
        f"step25i_phases\\ ({len(ids)} npz)")


def examples(qc, ids, cls_of):
    """4 phases of a few patients (600 nm) + anti-aliased reference."""
    pick = []
    for c in CLASSES:
        cand = sorted(qc[(qc["class"] == c) & (qc.empty_mask == 0)]
                      .patient_id.unique())
        if cand:
            pick.append(cand[0])
    pick = pick[:4]
    fig, axes = plt.subplots(len(pick), 5, figsize=(2.6 * 5, 2.7 * len(pick)))
    axes = np.array(axes).reshape(len(pick), 5)
    for r, pid in enumerate(pick):
        z = np.load(PRE_DIR / f"{pid}.npz")
        c2 = z["crop"][:, :z["mask_lesion"].shape[0] -
                       z["mask_lesion"].shape[0] % 2,
                       :z["mask_lesion"].shape[1] -
                       z["mask_lesion"].shape[1] % 2]
        ref, _ = fit_resize(c2)
        ph = np.load(PH_DIR / f"{pid}.npz")
        panels = [("A ref (AA resize)", ref[WL600], None)] + [
            (f"phase {PH_NAMES[j]} ({PHASES[j][0]},{PHASES[j][1]})",
             ph["phases"][j][WL600], ph["masks"][j]) for j in range(4)]
        for col, (title, img, m) in enumerate(panels):
            ax = axes[r, col]
            rgb = np.stack([img] * 3, -1).astype(np.float32)
            if m is not None:
                rgb[m > 0] = 0.55 * rgb[m > 0] + 0.45 * np.array(
                    [255, 60, 60])
            ax.imshow(rgb.astype(np.uint8))
            ax.set_title(f"{pid} {title}", fontsize=7)
            ax.axis("off")
            if col == 0:
                ax.text(-0.15, 0.5, cls_of[pid], transform=ax.transAxes,
                        fontsize=10, rotation=90, va="center",
                        fontweight="bold")
    fig.suptitle("step 25i: phase sub-discretisation BEFORE resize "
                 f"(600 nm, mask in red), ref = anti-aliased A", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUT / "step25i_phase_examples.png", dpi=110)
    plt.close(fig)


# --------------------------------------------------------------- config
def write_config(extra=None, run_args=None):
    cfg_p = OUT / "step25i_config.json"
    cfg = json.load(open(cfg_p, encoding="utf-8")) if cfg_p.exists() else {}
    cfg.update(dict(
        experiment_id="step25i", date="16.12.2026",
        task="phase sub-discretisation of the hypercubes (task section 8); "
             "a robustness test of the discretisation, NOT an increase of "
             "the number of independent patients",
        phase=dict(even_trim=TRIM_RULE, selection=PHASE_RULE,
                   resize=RESIZE_RULE, caveat=RESIZE_CAVEAT,
                   phases=[dict(id=j, name=PH_NAMES[j], dy=dy, dx=dx)
                           for j, (dy, dx) in enumerate(PHASES)],
                   channels="all 151 kept; ONE spatial offset per phase for "
                            "all channels (never per-channel offsets)",
                   masks="mask_lesion shifted by the same (dy,dx); validity "
                         "at precrop = the whole crop (bbox+20% clipped to "
                         "the frame); after resize validity = content box"),
        variants=dict(
            A="control: standard ROI + anti-aliasing resize - REUSED "
              "step25b C=151 (bacc 0.192131), never retrained",
            B="fixed phase (0,0): train (0,0), test (0,0)",
            C="phase augmentation: random phase per patient ACCESS in "
              "training, inner-val and test on (0,0)",
            D="C + TTA: the same trained C net, test = mean of the 4 phase "
              "probability vectors, averaged BEFORE patient metrics",
            E="only on a positive C-B signal: C net + TTA over 4 phases x "
              "8 rot90/flip; geometric control without phase augmentation "
              "= B net + the same 8 transforms"),
        training=dict(mirror="step25b (FIXED)", optimizer="AdamW", lr=LR,
                      weight_decay=WD, batch=BATCH,
                      effective_batch="= batch (no grad accumulation)",
                      amp=True, max_epochs=EPOCHS, patience=PATIENCE,
                      selection="inner-val balanced accuracy",
                      ce_weights="1/sqrt(n_c) on INNER TRAIN only",
                      inner_val="StratifiedShuffleSplit test_size=0.15, "
                                "random_state=SEED+split (as step9/25b)",
                      augmentation=s25b.AUG_RULE +
                                   "; phase draw for C comes from a "
                                   "SEPARATE rng (SEED+split+7777) so the "
                                   "geometric stream is identical to B",
                      seed=SEED,
                      budget_parity="identical inner split + batch -> "
                                    "identical steps/epoch for B and C; "
                                    "identical epochs/patience/selection "
                                    "rule; 1 sample per patient per epoch "
                                    "in every variant; steps_epoch and "
                                    "steps_total recorded per fold"),
        protocol=dict(blocks_screening="0-14 (3 repeats of 5)", seeds=1,
                      oof="mean of probabilities over the repeat's 5 test "
                          "folds; ONE OOF row per patient per repeat per "
                          "variant (phases of a patient never cross folds)",
                      family="3 comparisons (D-C, C-B, B-A) x 3 metrics "
                             "(acc/bacc/f1) = 9, Holm",
                      screening="EXPLORATORY: strong conclusions only on "
                                "50 blocks; a stable 0.008-0.015 bacc gain "
                                "must be re-checked on 50 blocks and binary "
                                "tasks (separate run, on command)"),
        inputs=dict(precrop="results_step1/step25a_precrop (READ-ONLY)",
                    roi="results_step1/step25a_roi (A)",
                    roi2="results_step1/step25a_roi2",
                    splits="results_step1/splits.json",
                    A_folds="results_step1/step25b_folds.csv (config_C=151)"),
        versions=dict(python=".".join(map(str, __import__("sys")
                                          .version_info[:3])),
                      torch=torch.__version__, cv2=cv2.__version__,
                      numpy=np.__version__)))
    if extra:
        cfg.update(extra)
    if run_args is not None:
        cfg["run_args"] = run_args
    json.dump(cfg, open(cfg_p, "w", encoding="utf-8"), ensure_ascii=False,
              indent=1, default=float)
    return cfg


# ----------------------------------------------------------- phase cache
def load_phases(ids):
    X = np.empty((len(ids), 4, N_WL, SIZE, SIZE), dtype=np.uint8)
    M = np.empty((len(ids), 4, SIZE, SIZE), dtype=np.uint8)
    miss = 0
    for i, pid in enumerate(ids):
        p = PH_DIR / f"{pid}.npz"
        if not p.exists():
            miss += 1
            continue
        z = np.load(p)
        X[i] = z["phases"]
        M[i] = z["masks"]
    if miss:
        log(f"[data] phase cache missing for {miss} patients")
    return X, M


def make_getter(X, variant, fold, mode):
    """f(idx) -> float32 (n,151,64,64) in [0,1]; mode in {train, eval}."""
    if variant == "B" or mode == "eval":          # fixed phase (0,0)
        def f(idx):
            a = X[idx, 0].astype(np.float32)
            return torch.from_numpy(np.ascontiguousarray(a * (1.0 / 255.0)))
        return f
    # variant C, training: random phase per patient ACCESS
    rng_ph = np.random.default_rng(SEED + fold + 7777)

    def f(idx):
        ph = rng_ph.integers(0, 4, len(idx))
        a = X[idx, ph].astype(np.float32)
        return torch.from_numpy(np.ascontiguousarray(a * (1.0 / 255.0)))
    return f


def phase_getter(X, p):
    def f(idx):
        a = X[idx, p].astype(np.float32)
        return torch.from_numpy(np.ascontiguousarray(a * (1.0 / 255.0)))
    return f


# ------------------------------------------------------------- training
def train_fold(g, tr, te, y, f_tr, f_ev, epochs=EPOCHS, batch=BATCH,
               lr=LR, patience=PATIENCE, log_prefix=""):
    """Mirror of step25b.train_fold with separate train/eval phase getters."""
    i1, i2 = next(StratifiedShuffleSplit(
        1, test_size=0.15, random_state=SEED + g).split(tr, y[tr]))
    trn, val = tr[i1], tr[i2]
    rng = np.random.default_rng(SEED + g)
    torch.manual_seed(SEED + g * 100)
    np.random.seed(SEED + g)

    cnt = np.bincount(y[trn], minlength=K).astype(float)
    w = 1.0 / np.sqrt(np.maximum(cnt, 1.0))
    w = w / w[y[trn]].mean()
    w = torch.tensor(w, dtype=torch.float32, device=dev)

    model = s25b.CNN2D(N_WL).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WD)
    scaler = s25b.make_scaler()

    best_v, best_ep, best_state, no_improve = -1.0, -1, None, 0
    curve, t_ep0 = [], None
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
            xb = s25b.geom_aug(f_tr(trn[bi]), rng).to(dev)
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
        pv = s25b.predict_probs(model, f_ev, val, batch)
        vb = balanced_accuracy_score(y[val], pv.argmax(1))
        vl = float(F.nll_loss(torch.log(torch.from_numpy(pv) + 1e-12),
                              torch.from_numpy(y[val])).numpy())
        curve.append(dict(split=g, epoch=ep + 1,
                          train_loss=round(ep_loss / max(n_b, 1), 5),
                          val_loss=round(vl, 5), val_bacc=round(float(vb), 5),
                          lr=lr, s_per_epoch=round(time.time() - ep_t0, 3)))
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

    p_te = s25b.predict_probs(model, f_ev, te, batch)
    pred = p_te.argmax(1)
    steps_epoch = -(-len(trn) // batch)
    met = dict(acc=accuracy_score(y[te], pred),
               bacc=balanced_accuracy_score(y[te], pred),
               f1=f1_score(y[te], pred, average="macro", zero_division=0),
               epochs_run=len(curve), best_epoch=best_ep,
               best_val_bacc=best_v, train_s=round(train_s, 1),
               s_epoch1=round(t_ep0 or 0.0, 2), vram_mb=round(vram, 1),
               n_params=s25b.n_params(N_WL), batch=batch, lr=lr, seed=SEED,
               n_inner_train=len(trn), steps_epoch=steps_epoch,
               steps_total=steps_epoch * len(curve))
    return met, curve, p_te, model


def run(variants, blocks, epochs, batch):
    ids, Xd, y, le = s1.load_all()
    assert list(le.classes_) == CLASSES
    splits = s1.get_splits(y, OUT / "splits.json")
    t0 = time.time()
    log(f"[data] loading phase cache ({len(ids)} patients)...")
    X, M = load_phases(ids)
    log(f"[data] X {X.shape} {X.dtype} "
        f"({X.nbytes / 1e9:.2f} GB), device={dev} "
        + (torch.cuda.get_device_name(0) if dev == "cuda" else ""))

    folds_p = OUT / "step25i_folds.csv"
    done = set()
    if folds_p.exists():
        old = pd.read_csv(folds_p)
        old = old[old.variant.isin(["B", "C"])]
        done = set(zip(old.variant, old.split.astype(int)))
    curves_p = OUT / "step25i_learning_curves.csv"
    all_curves = (pd.read_csv(curves_p) if curves_p.exists()
                  else pd.DataFrame())

    for v in variants:
        if v == "A":
            log("[skip] A is reused from step25b (never retrained)")
            continue
        if v == "D":
            log("[skip] D needs no training (TTA over C's phases)")
            continue
        log(f"[variant] {v}: "
            + ("fixed phase (0,0) train+test" if v == "B"
               else "random phase per access, test (0,0)"))
        buf4_p = CACHE / "proba_C4.npz"
        bufB_p = CACHE / "proba_B.npz"
        if v == "C":
            buf = (np.load(buf4_p)["proba"] if buf4_p.exists()
                   else np.full((len(splits), len(ids), 4, K), np.nan))
        else:
            buf = (np.load(bufB_p)["proba"] if bufB_p.exists()
                   else np.full((len(splits), len(ids), K), np.nan))
        for k in blocks:
            if (v, k) in done:
                log(f"[skip] {v} split {k} already done")
                continue
            tr, te = splits[k]
            t1 = time.time()
            f_tr = make_getter(X, v, k, "train")
            f_ev = make_getter(X, v, k, "eval")
            met, curve, p_te, model = train_fold(
                k, tr, te, y, f_tr, f_ev, epochs=epochs, batch=batch,
                log_prefix=f"[{v}] ")
            if v == "C":
                buf[k, te] = np.stack([
                    s25b.predict_probs(model, phase_getter(X, p), te,
                                       batch) for p in range(4)], axis=1)
                np.savez_compressed(buf4_p, proba=buf)
                torch.save(model.state_dict(),
                           CACHE / f"ckpt_C_split{k}.pt")
            else:
                buf[k, te] = p_te
                np.savez_compressed(bufB_p, proba=buf)
                torch.save(model.state_dict(),
                           CACHE / f"ckpt_B_split{k}.pt")
            row = dict(variant=v, split=k, repeat=k // 5, n_train=len(tr),
                       n_test=len(te), trained=1, source="step25i",
                       **met)
            old_f = pd.read_csv(folds_p) if folds_p.exists() else pd.DataFrame()
            pd.concat([old_f, pd.DataFrame([row])], ignore_index=True)\
              .to_csv(folds_p, index=False)
            all_curves = pd.concat([all_curves,
                                    pd.DataFrame(curve).assign(
                                        variant=v)],
                                   ignore_index=True)
            all_curves.to_csv(curves_p, index=False)
            log(f"[{v}] split {k}: acc {met['acc']:.3f} bacc "
                f"{met['bacc']:.3f} f1 {met['f1']:.3f} | ep "
                f"{met['epochs_run']} best {met['best_epoch']} | "
                f"steps {met['steps_total']} | {met['train_s']:.0f}s "
                f"vram {met['vram_mb']:.0f}MB | wall {time.time() - t1:.0f}s")
        del buf
        torch.cuda.empty_cache() if dev == "cuda" else None
    log(f"[run] variants {variants} done in {(time.time() - t0) / 60:.1f} min")
    finalize(blocks)


# ---------------------------------------------------------------- smoke
def smoke():
    ids, Xd, y, le = s1.load_all()
    rows = []
    X, M = load_phases(ids[:4])
    f = make_getter(X, "C", 0, "train")
    fe = make_getter(X, "C", 0, "eval")
    xb = f(np.array([0, 1, 2]))
    rows.append(dict(check="shape", value=str(tuple(xb.shape)),
                     note="random-phase getter (C train) "
                          + ("OK" if tuple(xb.shape) == (3, N_WL, SIZE, SIZE)
                             else "FAIL")))
    xb2 = fe(np.array([0, 1, 2]))
    same = bool((xb2.numpy() == X[[0, 1, 2], 0].astype(np.float32) *
                 (1.0 / 255.0)).all())
    rows.append(dict(check="eval_phase0", value=str(same),
                     note="eval getter must be fixed phase (0,0) "
                          + ("OK" if same else "FAIL")))
    torch.manual_seed(SEED)
    model = s25b.CNN2D(N_WL).to(dev)
    lg = model(xb.to(dev))
    loss = F.cross_entropy(lg, torch.tensor([0, 1, 2]).to(dev))
    loss.backward()
    gs = sum(float(p.grad.abs().sum()) for p in model.parameters()
             if p.grad is not None)
    rows.append(dict(check="grad_sum", value=f"{gs:.6g}",
                     note=f"loss={float(loss):.4f} "
                          + ("OK" if gs > 0 else "FAIL")))
    # phase draw is deterministic per fold
    f1 = make_getter(X, "C", 3, "train")
    f2 = make_getter(X, "C", 3, "train")
    d1 = f1(np.arange(4)).numpy()
    d2 = f2(np.arange(4)).numpy()
    det = bool((d1 == d2).all())
    rows.append(dict(check="phase_rng_deterministic", value=str(det),
                     note="two getters with the same fold seed give the "
                          "same phases " + ("OK" if det else "FAIL")))
    del model, xb, lg, loss
    if dev == "cuda":
        torch.cuda.empty_cache()
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "step25i_smoke.csv", index=False)
    for r in df.itertuples():
        log(f"[smoke] {r.check} = {r.value} ({r.note})")
    ok = all("FAIL" not in str(n) for n in df.note)
    log(f"[smoke] {'ALL CHECKS PASSED' if ok else 'SOME CHECKS FAILED'}")
    return df


# ------------------------------------------------------------ finalize
def _mets(y_true, proba):
    pred = proba.argmax(1)
    return dict(acc=accuracy_score(y_true, pred),
                bacc=balanced_accuracy_score(y_true, pred),
                f1=f1_score(y_true, pred, average="macro", zero_division=0))


def tta_probs(model, X, ids_idx, phases, geom, bs=BATCH):
    """Mean probability over the given phases x geometric transforms."""
    n = len(ids_idx)
    acc = np.zeros((n, K))
    n_t = 0
    tf = []
    if geom:
        for k in range(4):
            for fl in (0, 1):
                tf.append((k, fl))
    else:
        tf = [(0, 0)]
    for p in phases:
        f = phase_getter(X, p)
        for k, fl in tf:
            out = []
            for j in range(0, n, bs):
                xb = f(ids_idx[j:j + bs])
                if k:
                    xb = torch.rot90(xb, k, dims=(-2, -1))
                if fl:
                    xb = torch.flip(xb, dims=(-1,))
                xb = xb.contiguous().to(dev)
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    lg = model(xb)
                out.append(torch.softmax(lg.float(), 1).cpu().numpy())
            acc += np.vstack(out)
            n_t += 1
    return acc / n_t


def finalize(blocks):
    ids, Xd, y, le = s1.load_all()
    splits = s1.get_splits(y, OUT / "splits.json")
    n_train = float(np.mean([len(splits[k][0]) for k in blocks]))
    n_test = float(np.mean([len(splits[k][1]) for k in blocks]))
    folds_p = OUT / "step25i_folds.csv"
    if not folds_p.exists():
        log("[finalize] no step25i_folds.csv yet")
        return
    folds = pd.read_csv(folds_p)

    # ---- A (reused step25b C=151)
    bf = pd.read_csv(OUT / "step25b_folds.csv")
    A = bf[(bf.config_C == 151) & (bf.split.isin(blocks))].sort_values(
        "split").copy()
    A["variant"] = "A"
    A["trained"] = 0
    A["source"] = "step25b C=151 (reused, never retrained)"
    A["steps_epoch"] = np.nan
    A["steps_total"] = np.nan

    B = folds[(folds.variant == "B") & folds.split.isin(blocks)]
    C = folds[(folds.variant == "C") & folds.split.isin(blocks)]

    # ---- D (and optionally E) derived from the C phase buffer
    buf4_p = CACHE / "proba_C4.npz"
    bufB_p = CACHE / "proba_B.npz"
    buf4 = np.load(buf4_p)["proba"] if buf4_p.exists() else None
    D_rows = []
    if buf4 is not None and len(C):
        for k in blocks:
            te = splits[k][1]
            if np.isnan(buf4[k, te]).all():
                continue
            pd4 = buf4[k, te].mean(axis=1)          # TTA BEFORE metrics
            m = _mets(y[te], pd4)
            cr = C[C.split == k]
            D_rows.append(dict(
                variant="D", split=k, repeat=k // 5, n_train=len(splits[k][0]),
                n_test=len(te), trained=0,
                source="TTA over 4 phases of the trained C net", **m,
                epochs_run=(int(cr.epochs_run.iloc[0]) if len(cr) else np.nan),
                best_epoch=(int(cr.best_epoch.iloc[0]) if len(cr) else np.nan),
                best_val_bacc=(float(cr.best_val_bacc.iloc[0])
                               if len(cr) else np.nan),
                train_s=0.0, vram_mb=(float(cr.vram_mb.max())
                                      if len(cr) else np.nan),
                n_params=s25b.n_params(N_WL), batch=BATCH, lr=LR, seed=SEED,
                steps_epoch=(int(cr.steps_epoch.iloc[0]) if len(cr)
                             else np.nan),
                steps_total=(int(cr.steps_total.iloc[0]) if len(cr)
                             else np.nan)))
    D = pd.DataFrame(D_rows)

    # ---- E only on a positive C-B signal (task item 6)
    E_rows, BG_rows, e_note = [], [], ""
    if len(B) and len(C):
        delta_cb = float(C.bacc.mean() - B.bacc.mean())
        if delta_cb > 0 and buf4 is not None:
            log(f"[E] C-B bacc = {delta_cb:+.4f} > 0 -> running E "
                "(C net + phase/geom TTA) and the no-phase geometric "
                "control (B net + geom TTA)")
            X, M = load_phases(ids)
            for k in blocks:
                for var, rows_out in (("C", E_rows), ("B", BG_rows)):
                    ck = CACHE / f"ckpt_{var}_split{k}.pt"
                    if not ck.exists():
                        continue
                    model = s25b.CNN2D(N_WL).to(dev)
                    model.load_state_dict(
                        torch.load(ck, map_location=dev, weights_only=True))
                    model.eval()
                    te = splits[k][1]
                    if var == "C":
                        pr = tta_probs(model, X, te, range(4), geom=True)
                    else:
                        pr = tta_probs(model, X, te, [0], geom=True)
                    m = _mets(y[te], pr)
                    cr = folds[(folds.variant == var) &
                               (folds.split == k)]
                    rows_out.append(dict(
                        variant=("E" if var == "C" else "Bgeom"),
                        split=k, repeat=k // 5, n_train=len(splits[k][0]),
                        n_test=len(te), trained=0,
                        source=("C net + TTA 4 phases x 8 rot/flip"
                                if var == "C" else
                                "B net + TTA 8 rot/flip (control without "
                                "phase augmentation)"), **m,
                        epochs_run=(int(cr.epochs_run.iloc[0]) if len(cr)
                                    else np.nan),
                        train_s=0.0,
                        vram_mb=(float(cr.vram_mb.max()) if len(cr)
                                 else np.nan),
                        n_params=s25b.n_params(N_WL), batch=BATCH, lr=LR,
                        seed=SEED,
                        steps_epoch=(int(cr.steps_epoch.iloc[0]) if len(cr)
                                     else np.nan),
                        steps_total=(int(cr.steps_total.iloc[0]) if len(cr)
                                     else np.nan)))
                    del model
                    if dev == "cuda":
                        torch.cuda.empty_cache()
            e_note = (f"E RUN: C-B bacc = {delta_cb:+.4f} > 0"
                      if E_rows else "E requested but checkpoints missing")
        else:
            e_note = (f"E SKIPPED (task item 6): C-B bacc = {delta_cb:+.4f} "
                      f"<= 0 -> no phase-augmentation signal, the "
                      f"combination variant is not justified")
            log(f"[E] {e_note}")
    E = pd.DataFrame(E_rows)
    Bg = pd.DataFrame(BG_rows)

    # ---- folds.csv = A + B + C + D (+E/Bgeom)
    keep = ["variant", "split", "repeat", "n_train", "n_test", "trained",
            "source", "acc", "bacc", "f1", "epochs_run", "best_epoch",
            "best_val_bacc", "train_s", "s_epoch1", "vram_mb", "n_params",
            "batch", "lr", "seed", "steps_epoch", "steps_total"]
    parts = []
    for d in (A, B, C, D, E, Bg):
        if len(d):
            dd = d.copy()
            for c in keep:
                if c not in dd.columns:
                    dd[c] = np.nan
            parts.append(dd[keep])
    allf = pd.concat(parts, ignore_index=True)
    allf = allf[allf.split.isin(blocks)]
    allf.round(5).to_csv(OUT / "step25i_folds.csv", index=False)
    log(f"[save] step25i_folds.csv ({len(allf)} rows: "
        f"{sorted(allf.variant.unique())})")

    # ---- summary
    summ_rows = []
    bufA = np.load(OUT / "step25b_cache" / "proba_C151.npz")["proba"]
    bufC = buf4[:, :, 0, :] if buf4 is not None else None
    bufD = buf4.mean(axis=2) if buf4 is not None else None
    for name, df_, buf_ in (("A", A, bufA), ("B", B,
                            np.load(bufB_p)["proba"] if bufB_p.exists()
                            else None),
                            ("C", C, bufC), ("D", D, bufD),
                            ("E", E, None), ("Bgeom", Bg, None)):
        if not len(df_):
            continue
        rep = []
        if buf_ is not None:
            for r in range(len(blocks) // 5):
                Pr = s25b.repeat_probs(buf_, splits, r, len(ids))
                if Pr is None:
                    continue
                mm = _mets(y, Pr)
                rep.append(mm)
        summ_rows.append(dict(
            variant=name,
            kind=("control-reused" if name == "A" else
                  "variant" if name in ("B", "C", "D") else "exploratory"),
            n_folds=len(df_),
            acc_mean=df_.acc.mean(), acc_std=df_.acc.std(ddof=1),
            bacc_mean=df_.bacc.mean(), bacc_std=df_.bacc.std(ddof=1),
            f1_mean=df_.f1.mean(), f1_std=df_.f1.std(ddof=1),
            epochs_mean=(df_.epochs_run.mean()
                         if "epochs_run" in df_ else np.nan),
            steps_total_mean=(df_.steps_total.mean()
                              if "steps_total" in df_ else np.nan),
            train_s_total=df_.train_s.sum(skipna=True),
            vram_max_mb=df_.vram_mb.max(skipna=True),
            rep_acc=(np.mean([m["acc"] for m in rep]) if rep else np.nan),
            rep_bacc=(np.mean([m["bacc"] for m in rep]) if rep else np.nan),
            rep_f1=(np.mean([m["f1"] for m in rep]) if rep else np.nan),
            n_repeats=len(rep),
            source=(df_.source.iloc[0] if "source" in df_ else "")))
    summ = pd.DataFrame(summ_rows)
    for c in summ.columns:
        if c not in ("variant", "kind", "source"):
            summ[c] = pd.to_numeric(summ[c], errors="coerce").round(4)
    summ.to_csv(OUT / "step25i_summary.csv", index=False)

    # ---- OOF (ONE row per patient per repeat per variant)
    oof_rows = []
    for name, buf_ in (("A", bufA), ("B",
                        np.load(bufB_p)["proba"] if bufB_p.exists()
                        else None),
                       ("C", bufC), ("D", bufD)):
        if buf_ is None:
            continue
        for r in range(len(blocks) // 5):
            Pr = s25b.repeat_probs(buf_, splits, r, len(ids))
            if Pr is None:
                continue
            pred = Pr.argmax(1)
            for i, pid in enumerate(ids):
                row = dict(experiment_id="step25i", dataset_version="v467",
                           variant=name, repeat=r, patient_id=pid,
                           true_class=CLASSES[y[i]],
                           pred_class=CLASSES[pred[i]], seed=SEED,
                           blocks=f"{blocks[0]}-{blocks[-1]}")
                for j, nm in enumerate(CLASSES):
                    row[f"p_{nm}"] = round(float(Pr[i, j]), 6)
                oof_rows.append(row)
    pd.DataFrame(oof_rows).to_csv(OUT / "step25i_oof.csv", index=False)

    # ---- phase_probs diagnostic (NOT independent observations)
    pp_rows = []
    if buf4 is not None:
        for k in blocks:
            te = splits[k][1]
            if np.isnan(buf4[k, te]).all():
                continue
            P = buf4[k, te]                        # (n, 4, 8)
            std_c = P.std(axis=1)                  # spread across phases
            for i, pi in enumerate(te):
                for j in range(4):
                    row = dict(split=k, patient_id=ids[pi],
                               true_class=CLASSES[y[pi]], phase=j,
                               phase_name=PH_NAMES[j],
                               spread_note="phases of ONE patient in ONE "
                                           "fold - NOT independent "
                                           "observations",
                               std_p_true=round(float(std_c[i, y[pi]]), 6),
                               std_p_mean=round(float(std_c[i].mean()), 6))
                    for c_i, nm in enumerate(CLASSES):
                        row[f"p_{nm}"] = round(float(P[i, j, c_i]), 6)
                    pp_rows.append(row)
    pd.DataFrame(pp_rows).to_csv(OUT / "step25i_phase_probs.csv", index=False)
    if pp_rows:
        pp = pd.DataFrame(pp_rows)
        log(f"[phase_probs] {len(pp)} rows; mean std across phases: "
            f"p_true {pp.std_p_true.mean():.4f}, "
            f"all classes {pp.std_p_mean.mean():.4f}")

    # ---- tests: family = 9 (D-C, C-B, B-A) x 3 metrics, Holm
    test_rows = []

    def add_tests(cmp_name, left, right):
        if not len(left) or not len(right):
            log(f"[tests] {cmp_name}: missing side -> skipped")
            return
        l = left.sort_values("split")
        r = right.sort_values("split")
        # both sides may come from different sources (in-memory full
        # precision vs CSV rounded to 5 dp) -> compare at the SAME
        # precision, otherwise rounding noise fabricates a t-statistic
        if len(l) == len(r) and (l.split.values == r.split.values).all():
            pairs = [(np.round(l[x].values, 5), np.round(r[x].values, 5))
                     for x in ("acc", "bacc", "f1")]
        else:                       # align on the common splits only
            m = l.merge(r, on="split", suffixes=("_l", "_r"))
            pairs = [(np.round(m[f"{x}_l"].values, 5),
                      np.round(m[f"{x}_r"].values, 5))
                     for x in ("acc", "bacc", "f1")]
            log(f"[tests] {cmp_name}: aligned on {len(m)} common splits")
        for met, (a, b) in zip(("acc", "bacc", "f1"), pairs):
            d, t, p = s1.corrected_ttest(a, b, n_train, n_test)
            test_rows.append(dict(comparison=cmp_name, metric=met,
                                  mean_left=float(np.mean(a)),
                                  mean_right=float(np.mean(b)),
                                  delta=d, t=t, p=p, n_folds=len(blocks)))

    add_tests("D-C", D, C)          # TTA contribution
    add_tests("C-B", C, B)          # effect of training on phases
    add_tests("B-A", B, A)          # direct sub-discretisation vs resize
    tests = pd.DataFrame(test_rows)
    if len(tests):
        tests["p_holm"] = multipletests(tests.p, method="holm")[1]
        tests["family"] = "9 = 3 comparisons x 3 metrics, Holm"
        tests["note"] = ("SCREENING = exploratory; a stable 0.008-0.015 "
                         "bacc gain must be re-checked on 50 blocks "
                         "(separate run, on command)")
        tests.round(6).to_csv(OUT / "step25i_tests.csv", index=False)
        log("[tests]\n" + tests.round(4).to_string(index=False))

    # ---- learning curves png
    lc_p = OUT / "step25i_learning_curves.csv"
    if lc_p.exists():
        lc = pd.read_csv(lc_p)
        lc = lc[lc.split.isin(blocks)]
        if len(lc) and "variant" in lc.columns:
            fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
            for v in sorted(lc.variant.unique()):
                s = lc[lc.variant == v]
                g = s.groupby("epoch")
                e = g.mean(numeric_only=True).index
                axes[0].plot(e, g.train_loss.mean(), label=v)
                axes[1].plot(e, g.val_bacc.mean(), label=v)
            axes[0].set_title("train loss (mean over folds)")
            axes[1].set_title("inner-val balanced accuracy (mean)")
            for ax in axes:
                ax.set_xlabel("epoch")
                ax.grid(alpha=0.3)
                ax.legend()
            fig.suptitle(f"step25i learning curves, blocks "
                         f"{blocks[0]}-{blocks[-1]}, seed {SEED}")
            fig.tight_layout(rect=[0, 0, 1, 0.95])
            fig.savefig(OUT / "step25i_learning_curves.png", dpi=120)
            plt.close(fig)
            log("[save] step25i_learning_curves.csv/.png")

    # ---- checks (task item 8): phases stay in one fold, ONE OOF per patient
    checks = {}
    overlap = 0
    for k in blocks:
        tr, te = splits[k]
        overlap += len(set(tr.tolist()) & set(te.tolist()))
    checks["patient_overlap_in_folds"] = overlap
    oof = pd.read_csv(OUT / "step25i_oof.csv") if (
        OUT / "step25i_oof.csv").exists() else pd.DataFrame()
    if len(oof):
        cnt = oof.groupby(["variant", "repeat", "patient_id"]).size()
        checks["oof_rows_per_patient_repeat"] = int(cnt.max())
        checks["oof_all_one"] = bool((cnt == 1).all())
        checks["oof_n_variants"] = sorted(oof.variant.unique().tolist())
    checks["phase_cache_one_file_per_patient"] = (
        len(list(PH_DIR.glob("*.npz"))) == len(ids))
    checks["phase_split_rule"] = ("phases are generated PER PATIENT from "
                                  "splits.json; a patient's 4 phases are "
                                  "always in the same fold by construction")
    checks["budget_parity"] = {}
    if len(B) and len(C):
        checks["budget_parity"] = dict(
            steps_epoch_B=sorted(B.steps_epoch.dropna().unique().tolist()),
            steps_epoch_C=sorted(C.steps_epoch.dropna().unique().tolist()),
            steps_epoch_equal=bool(
                set(B.steps_epoch.dropna()) == set(C.steps_epoch.dropna())),
            steps_total_mean_B=round(float(B.steps_total.mean()), 1),
            steps_total_mean_C=round(float(C.steps_total.mean()), 1),
            epochs_mean_B=round(float(B.epochs_run.mean()), 1),
            epochs_mean_C=round(float(C.epochs_run.mean()), 1),
            note=("steps/epoch identical by construction (same inner split "
                  "+ batch); total steps differ only through the shared "
                  "early-stopping rule; patient contribution = 1 sample per "
                  "patient per epoch in every variant"))
    log("[checks] " + json.dumps(checks, ensure_ascii=False))
    if e_note:
        checks["E"] = e_note

    cfg = write_config(extra=dict(results=dict(
        summary=summ.to_dict("records"),
        tests=(tests.to_dict("records") if len(tests) else []),
        checks=checks)))
    log("[summary]\n" + summ.to_string(index=False))

    # ---------------- experiments_log.md -------------------------------
    log_md = Path(s1.RESULTS_DIR).parent.parent / "experiments_log.md"
    if log_md.exists() and "Шаг 25и" in log_md.read_text(
            encoding="utf-8", errors="ignore"):
        log("[log] step25i entry already present -> not duplicated")
        return
    sig = []
    if len(tests):
        sig = [f"{r.comparison}/{r.metric} delta={r.delta:+.4f} "
               f"p_holm={r.p_holm:.4g}" for r in tests.itertuples()
               if r.p_holm < 0.05]
    sm = OUT / "step25i_phase_qc.csv"
    smd = pd.read_csv(sm) if sm.exists() else None
    entry = [
        "", "---", "",
        "### 16.12.2026 - Шаг 25и: Фазовая субдискретизация гиперкубов "
        "(идея научного руководителя)",
        "",
        "| Поле | Значение |",
        "|---|---|",
        "| experiment_id | `step25i` |",
        "| дата | 16.12.2026 |",
        "| цель | Четыре подрешётки с разными пространственными фазами "
        "(X[:, dy::2, dx::2], dy,dx in {0,1}) ДО resize из precrop-кэша; "
        "тест устойчивости к дискретизации, НЕ увеличение числа "
        "независимых пациентов. |",
        "| правило фаз | " + PHASE_RULE + "; нечётные размеры: " +
        TRIM_RULE + "; resize после отбора: " + RESIZE_RULE + "; " +
        RESIZE_CAVEAT + ". |",
        "| тест 4 фаз | восстановление чётной области из 4 фаз: "
        f"max|diff| = {int(smd.rebuild_maxdiff_crop.max()) if smd is not None else 'n/a'} "
        "(кроп) / "
        f"{int(smd.rebuild_maxdiff_mask.max()) if smd is not None else 'n/a'} "
        "(маска) -> "
        + ("PASS" if smd is not None and
           smd.rebuild_maxdiff_crop.max() == 0 and
           smd.rebuild_maxdiff_mask.max() == 0 else "n/a") + ". |",
        "| QC фаз | "
        + (f"пустых масок после фазы: {int(smd.empty_mask.sum())} "
           f"(потерянных: {int(smd.lost_mask.sum())}); "
           f"деградация mean|L-H| = {smd.deg_mae_uint8.mean():.3f} uint8 "
           f"(max {smd.deg_mae_uint8.max():.3f}); "
           f"отношение доли очага фаза/оригинал "
           f"{smd.lesion_ratio_content.mean():.3f}; "
           f"доля валидной области {smd.valid_frac.mean():.3f}."
           if smd is not None else "n/a") + " |",
        "| варианты | A = шаг25б C=151 (bacc 0.1921, ПЕРЕИСПОЛЬЗОВАН, не "
        "переобучался); B = фикс. фаза (0,0); C = случайная фаза на "
        "обращение (тест (0,0)); D = C + TTA (среднее 4 фаз ДО метрик); "
        f"E = {e_note or 'skipped (no signal)'} |",
        "| результат (15 блоков, mean±std) | "
        + "; ".join(
            f"{r.variant}: bacc {r.bacc_mean:.4f}±{r.bacc_std:.4f} "
            f"(OOF {r.rep_bacc:.4f})" for r in summ.itertuples()
            if r.variant in ("A", "B", "C", "D")) + ". |",
        "| семейство 9 (Холм) | "
        + ("; ".join(sig) if sig else "нет значимых") + ". |",
        "| проверки | пересечений пациентов в fold: "
        f"{checks.get('patient_overlap_in_folds')}; OOF по 1 строке на "
        f"пациента/повтор: {checks.get('oof_all_one')}; "
        f"шаги/эпоху B==C: "
        f"{checks.get('budget_parity', {}).get('steps_epoch_equal')}. |",
        "| вывод | Скрининг ПОИСКОВЫЙ (15 блоков). Критерий ТЗ: при "
        "устойчивом выигрыше 0,008-0,015 bacc - проверка на 50 блоках "
        "(отдельным прогоном по команде, сейчас НЕ делалась); при "
        "отсутствии выигрыша - не включать в основной пайплайн. |",
        f"| ресурс | генерация фаз CPU (~мин), обучение B+C "
        f"{summ[summ.variant.isin(['B', 'C'])].train_s_total.sum(skipna=True) / 60:.1f} "
        f"мин суммарно, VRAM max {summ.vram_max_mb.max(skipna=True):.0f} МБ, "
        f"генерация фаз CPU. |",
        "| сохранено | `step25i_config.json`, `step25i_phase_qc.csv`, "
        "`step25i_phase_examples.png`, `step25i_phases/` (npz), "
        "`step25i_folds.csv`, `step25i_summary.csv`, `step25i_oof.csv`, "
        "`step25i_phase_probs.csv`, `step25i_learning_curves.csv/.png`, "
        "`step25i_tests.csv`, `step25i_cache/`; лог `step25i_run.log` |",
        "",
    ]
    with open(log_md, "a", encoding="utf-8") as fh:
        fh.write("\n".join(entry))
    log("[log] appended step25i entry to experiments_log.md")


# ----------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--finalize", action="store_true")
    ap.add_argument("--variants", default="B,C")
    ap.add_argument("--blocks", default="0:15")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--batch", type=int, default=BATCH)
    a = ap.parse_args()
    b0, b1 = map(int, a.blocks.split(":"))
    blocks = list(range(b0, b1))
    variants = [x.strip().upper() for x in a.variants.split(",") if x.strip()]

    write_config(run_args=dict(gen=a.gen, smoke=a.smoke, train=a.train,
                               finalize=a.finalize, variants=variants,
                               blocks=f"{b0}:{b1}", epochs=a.epochs,
                               batch=a.batch))
    log(f"[start] step25i mode: "
        f"{'gen ' if a.gen else ''}{'smoke ' if a.smoke else ''}"
        f"{'train ' if a.train else ''}{'finalize' if a.finalize else ''} "
        f"| variants={variants} blocks={b0}:{b1} | device={dev}")

    if a.gen:
        gen()
        return
    if a.smoke:
        smoke()
        return
    if a.train:
        run(variants, blocks, a.epochs, a.batch)
        return
    if a.finalize:
        finalize(blocks)
        return
    finalize(blocks)


if __name__ == "__main__":
    main()
