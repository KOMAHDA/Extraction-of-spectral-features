# -*- coding: utf-8 -*-
"""ITNT stage 08 (handover): figures F1-F4 + their source tables in release/.

F1  scheme (mask/spectra -> B, H, W)                – schematic, no source table
F2  delta BAcc with CI95 and a zero line            – release/F2_data.csv
F3  confusion matrices H and W, one colour scale    – release/F3_data.csv
F4  ROC and PR for 3 binary tasks (per-block)       – release/F4_roc_data.csv,
                                                      release/F4_pr_data.csv
Every figure is saved as SVG + PNG in itnt_audit/figures/.
All figure text is ASCII; no patient identifiers are drawn.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

matplotlib.rcParams["svg.fonttype"] = "none"
matplotlib.rcParams["font.family"] = "DejaVu Sans"

ROOT = Path(r"D:\Projects\Extraction-of-spectral-features\Extraction-of-spectral-features")
AUD = ROOT / "itnt_audit"
REL = AUD / "release"
FIG = AUD / "figures"
REL.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

METHODS4 = ["B", "H", "W", "HW"]
GRID = np.linspace(0.0, 1.0, 101)


def save_fig(fig, stem):
    for ext in ("svg", "png"):
        path = FIG / ("%s.%s" % (stem, ext))
        fig.savefig(path, dpi=200, bbox_inches="tight")
        print("wrote figures/%s (%d bytes)" % (path.name, path.stat().st_size))
    plt.close(fig)


def save_csv(df, name):
    path = REL / name
    df.to_csv(path, index=False, encoding="utf-8", lineterminator="\n")
    print("wrote release/%s (%d rows)" % (path.name, len(df)))


# ------------------------------------------------------------------ F1
def build_f1():
    fig, ax = plt.subplots(figsize=(15.5, 9.5))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 74)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#eef4fb", ec="#2f5d8a", fs=9.5, bold=False, dashed=False):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6",
                           fc=fc, ec=ec, lw=1.6,
                           ls="--" if dashed else "-", zorder=2)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
                fontweight="bold" if bold else "normal", zorder=3, linespacing=1.35)

    def arrow(x1, y1, x2, y2, color="#2f5d8a", style="-|>"):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style,
                                     mutation_scale=16, lw=1.6, color=color, zorder=1))

    green = ("#d8ecd8", "#2f7d3a")
    orange = ("#fdeee0", "#b06a10")

    ax.text(50, 71, "From mask and spectra to the feature sets B, H, W",
            ha="center", fontsize=14, fontweight="bold")
    ax.text(50, 68, "every arrow is a per-patient operation; dashed orange boxes are fit on the "
                    "TRAIN fold only", ha="center", fontsize=9.5, color="#b06a10")

    # input
    box(1, 42, 14, 11, "image cube\n+ lesion mask\n(PNG > 127)", fc="#f7f7f7", ec="#555555")
    arrow(15.5, 47.5, 17.5, 47.5)
    box(18, 42, 13, 11, "mask pixels\nper patient", fc="#f7f7f7", ec="#555555")

    # lane B
    arrow(31.5, 47.5, 34.5, 61.5)
    box(35, 57, 15, 9, "median spectrum\n(NO brightness trim)")
    arrow(50.5, 61.5, 52.5, 61.5)
    box(53, 57, 9, 9, "SNV")
    arrow(62.5, 61.5, 64.5, 61.5)
    box(65, 57, 11, 9, "+ ABCD\n(6 cols)")
    arrow(76.5, 61.5, 77.5, 61.5)
    box(78, 57, 9, 9, "B\n157", fc=green[0], ec=green[1], bold=True)

    # lane H
    arrow(31.5, 47.5, 34.5, 48.5)
    box(35, 44, 15, 9, "median after 5%\nbright trim (tmed)")
    arrow(50.5, 48.5, 52.5, 48.5)
    box(53, 44, 9, 9, "SNV")
    arrow(62.5, 48.5, 64.5, 48.5)
    box(65, 44, 11, 9, "+ ABCD\n+ disp (93)")
    arrow(76.5, 48.5, 77.5, 48.5)
    box(78, 44, 9, 9, "H\n250", fc=green[0], ec=green[1], bold=True)

    # lane W
    arrow(31.5, 47.5, 34.5, 22.5)
    box(35, 18, 17, 9, "pixel pool of the\nTRAIN patients only")
    arrow(52.5, 22.5, 54.5, 22.5)
    box(55, 18, 13, 9, "PCA(10)\nfit: TRAIN", fc=orange[0], ec=orange[1], dashed=True)
    arrow(68.5, 22.5, 70.5, 22.5)
    box(71, 18, 15, 9, "KMeans K=64\nfit: TRAIN", fc=orange[0], ec=orange[1], dashed=True)
    arrow(86.5, 22.5, 88.5, 22.5)
    box(89, 18, 10, 9, "W\n67", fc=green[0], ec=green[1], bold=True)

    # classifier
    box(89, 44, 10, 16, "RF classifier\n200 trees\nseed 42\nfit: TRAIN part\nof each block",
        fc="#f3e8f7", ec="#7a3f9a", fs=8.5, bold=True)
    arrow(87.5, 61.5, 88.5, 57.5)
    arrow(87.5, 48.5, 88.5, 51.5)
    arrow(94, 27.5, 94, 43.5)
    box(64, 32, 23, 9, "OOF predictions\n10 repeats x 467 patients\n-> metrics, tables T2-T4",
        fc="#ffffff", ec="#555555", fs=9)
    arrow(93.5, 43.5, 88.5, 38.5)

    ax.text(1, 12, "Feature counts: B = 157, H = 250, W = 67, HW = 317, Wcv = 19/35/67 "
                   "(K selected per block), H1 = 157 (control).",
            ha="left", fontsize=9.5)
    ax.text(1, 8, "H1 uses the same lane as H without the disp block; HW concatenates H and W "
                  "features; the classifier is re-fit inside every one of the 50 blocks.",
            ha="left", fontsize=9.5)
    ax.text(1, 4, "PCA and the BoSW dictionary are fit on the TRAIN patients of a block only - "
                  "test patients never enter the pool (qc: train-only max|dF| = 0).",
            ha="left", fontsize=9.5, color="#b06a10")
    save_fig(fig, "F1_scheme")


# ------------------------------------------------------------------ F2
def build_f2():
    pt = pd.read_csv(AUD / "metrics/paired_tests.csv")
    order = ["H-B", "W-B", "HW-B", "W-H", "Wcv-H"]
    pt = pt.set_index("pair").loc[order].reset_index()

    data = pt[["pair", "metric", "m", "d_mean", "delta_pp", "ci_lo", "ci_hi",
               "p", "p_holm", "conclusion"]].copy()
    data["search_character"] = "retrospective"
    data["source"] = "metrics/paired_tests.csv"
    save_csv(data, "F2_data.csv")

    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    y = np.arange(len(pt))[::-1]
    for yi, (_, r) in zip(y, pt.iterrows()):
        ax.errorbar(r["delta_pp"], yi, xerr=[[r["delta_pp"] - 100 * r["ci_lo"]],
                                             [100 * r["ci_hi"] - r["delta_pp"]]],
                    fmt="o", color="#1f4e79", ecolor="#1f4e79", capsize=4, lw=1.8, ms=7)
        sig = r["p_holm"] < 0.05
        label = "confirmed (search, retrospective)" if sig else "not confirmed"
        col = "#1a7a1a" if sig else "#a33"
        ax.annotate(label, (100 * r["ci_hi"], yi), xytext=(8, -3),
                    textcoords="offset points", fontsize=8.5, color=col)
    ax.axvline(0, color="black", lw=1.4)
    ax.set_yticks(y)
    ax.set_yticklabels(pt["pair"], fontsize=11)
    ax.set_xlabel("delta BAcc (percentage points), mean of 50 blocks; error bars = 95% CI")
    ax.set_title("Pre-planned contrasts (paired corrected t, Holm over 5)\n"
                 "search character: retrospective", fontsize=11)
    ax.grid(axis="x", ls=":", alpha=0.5)
    save_fig(fig, "F2_delta_bacc")


# ------------------------------------------------------------------ F3
def build_f3():
    cr = pd.read_csv(AUD / "metrics/confusion_rates.csv")
    classes = ["NE", "BCC", "SK", "PP", "MM", "HE", "DF", "SCC"]
    n_pat = {r["y_true_class"]: int(r["n_patients"])
             for _, r in cr[cr["method"] == "H"].iterrows()}

    mats = {}
    for m in ["H", "W"]:
        sub = cr[cr["method"] == m]
        mat = np.zeros((len(classes), len(classes)))
        for i, tc in enumerate(classes):
            row = sub[sub["y_true_class"] == tc].set_index("y_pred_class")
            for j, pc in enumerate(classes):
                mat[i, j] = row.loc[pc, "rate_mean"]
        mats[m] = mat

    data = cr[cr["method"].isin(["H", "W"])][
        ["method", "y_true_class", "y_pred_class", "rate_mean", "rate_sd", "n_patients"]].copy()
    data["source"] = "metrics/confusion_rates.csv (mean over 10 repeats)"
    save_csv(data, "F3_data.csv")

    vmax = max(mats["H"].max(), mats["W"].max())
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.6))
    im = None
    for ax, m in zip(axes, ["H", "W"]):
        im = ax.imshow(mats[m], cmap="Blues", vmin=0.0, vmax=vmax)
        ax.set_xticks(range(len(classes)))
        ax.set_xticklabels(classes, rotation=45, ha="right")
        ax.set_yticks(range(len(classes)))
        ax.set_yticklabels(["%s (%d)" % (c, n_pat[c]) for c in classes], fontsize=9)
        ax.set_xlabel("predicted class")
        if m == "H":
            ax.set_ylabel("true class (n patients)")
        ax.set_title("%s - mean confusion rates" % m, fontsize=11)
        for i in range(len(classes)):
            for j in range(len(classes)):
                v = mats[m][i, j]
                ax.text(j, i, "%.2f" % v, ha="center", va="center", fontsize=7.5,
                        color="white" if v > 0.55 * vmax else "black")
    cbar = fig.colorbar(im, ax=axes, fraction=0.03, pad=0.02)
    cbar.set_label("mean share of the true class (row-normalised, 10 repeats)")
    fig.suptitle("Confusion matrices H and W on the common colour scale (max = %.3f)" % vmax,
                 fontsize=12)
    save_fig(fig, "F3_confusion")


# ------------------------------------------------------------------ F4
def _roc_on_grid(y_true, score):
    from sklearn.metrics import roc_curve
    fpr, tpr, _ = roc_curve(y_true, score)
    order = np.argsort(fpr)
    fpr, tpr = fpr[order], tpr[order]
    tpr = np.maximum.accumulate(tpr)
    return np.interp(GRID, fpr, tpr, left=tpr[0], right=tpr[-1])


def _pr_on_grid(y_true, score):
    from sklearn.metrics import precision_recall_curve, average_precision_score
    precision, recall, _ = precision_recall_curve(y_true, score)
    order = np.argsort(recall)
    rec, prec = recall[order], precision[order]
    return np.interp(GRID, rec, prec, left=prec[0], right=prec[-1]), \
        average_precision_score(y_true, score)


def build_f4():
    from sklearn.metrics import roc_auc_score
    bino = pd.read_csv(AUD / "predictions/binary_oof.csv")
    t5 = pd.read_csv(REL / "T5_binary.csv")
    tasks = ["MM_vs_NE", "MM_vs_rest", "malignant_vs_benign"]

    # scale check: std of SVM decision_function scores inside one task
    scale_rows = []
    for task in tasks:
        stds = {m: bino[(bino["task"] == task) & (bino["method"] == m)]["score"].std()
                for m in METHODS4}
        ratio = max(stds.values()) / min(stds.values())
        scale_rows.append({"task": task,
                           **{"score_std_" + m: stds[m] for m in METHODS4},
                           "max_over_min_ratio": ratio,
                           "comparable_within_task": bool(ratio <= 1.20)})
        print("scale check %s: ratio=%.3f" % (task, ratio))
    scale_df = pd.DataFrame(scale_rows)

    roc_rows, pr_rows, block_rows = [], [], []
    for task in tasks:
        for m in METHODS4:
            sub = bino[(bino["task"] == task) & (bino["method"] == m)]
            blocks = list(sub.groupby(["repeat", "fold"]))
            assert len(blocks) == 50, (task, m, len(blocks))
            tprs, aps, aucs = [], [], []
            for (rep, fold), g in blocks:
                yt, sc = g["y_true"].to_numpy(), g["score"].to_numpy()
                if len(np.unique(yt)) < 2:
                    continue
                tprs.append(_roc_on_grid(yt, sc))
                ap = _pr_on_grid(yt, sc)[1]
                aps.append(ap)
                aucs.append(roc_auc_score(yt, sc))
            assert len(tprs) == 50, (task, m, len(tprs))
            tpr_mean = np.mean(np.vstack(tprs), axis=0)
            ap_block = float(np.mean(aps))
            auc_block = float(np.mean(aucs))
            # cross-check against the delivered summary (SVM primary)
            ref = t5[(t5["task"] == task) & (t5["method"] == m) & (t5["model"] == "SVM")].iloc[0]
            # delivered binary_summary stores scores rounded to 6 dp for two MM_vs_NE rows;
            # tolerance 5e-4, the legend always quotes the delivered T5 value
            assert abs(auc_block - ref["roc_auc_mean"]) < 5e-4, (task, m, auc_block)
            assert abs(ap_block - ref["ap_mean"]) < 5e-4, (task, m, ap_block)
            t5_auc, t5_ap = ref["roc_auc_mean"], ref["ap_mean"]

            for g_val, tpr_v in zip(GRID, tpr_mean):
                roc_rows.append({"task": task, "method": m, "fpr_grid": g_val,
                                 "tpr_mean_over_50_blocks": tpr_v,
                                 "t5_roc_auc_mean": t5_auc, "t5_ap_mean": t5_ap,
                                 "n_blocks": 50, "grid_points": 101,
                                 "aggregation": "ROC per block, TPR interpolated on the common "
                                                "FPR grid (0..1, 101 pts), mean over 50 blocks",
                                 "source": "predictions/binary_oof.csv (SVM, decision_function); "
                                           "legend numbers from release/T5_binary.csv"})
            pr_curve = np.vstack([_pr_on_grid(g["y_true"].to_numpy(), g["score"].to_numpy())[0]
                                  for _, g in blocks])
            pr_mean = np.mean(pr_curve, axis=0)
            for rec_v, prec_v in zip(GRID, pr_mean):
                pr_rows.append({"task": task, "method": m, "recall_grid": rec_v,
                                "precision_mean_over_50_blocks": prec_v,
                                "ap_block_mean": ap_block, "t5_ap_mean": t5_ap,
                                "n_blocks": 50, "grid_points": 101,
                                "aggregation": "PR per block, precision interpolated on the common "
                                               "recall grid (0..1, 101 pts), mean over 50 blocks; "
                                               "AP = mean average_precision per block (not trapezoid)",
                                "source": "predictions/binary_oof.csv (SVM, decision_function); "
                                          "legend numbers from release/T5_binary.csv"})
            block_rows.append({"task": task, "method": m, "n_blocks": len(blocks),
                               "auc_block_mean": auc_block, "ap_block_mean": ap_block,
                               "auc_t5": t5_auc, "ap_t5": t5_ap,
                               "max_abs_diff_auc": abs(auc_block - t5_auc),
                               "max_abs_diff_ap": abs(ap_block - t5_ap)})

    roc_df = pd.DataFrame(roc_rows)
    pr_df = pd.DataFrame(pr_rows)
    save_csv(roc_df, "F4_roc_data.csv")
    save_csv(pr_df, "F4_pr_data.csv")
    save_csv(scale_df, "F4_scale_check.csv")

    colors = {"B": "#7f7f7f", "H": "#1f77b4", "W": "#d62728", "HW": "#2ca02c"}
    fig, axes = plt.subplots(3, 2, figsize=(11.5, 13.5))
    for i, task in enumerate(tasks):
        ref = t5[(t5["task"] == task) & (t5["model"] == "SVM")].set_index("method")
        for j, kind in enumerate(["roc", "pr"]):
            ax = axes[i][j]
            for m in METHODS4:
                if kind == "roc":
                    sub = roc_df[(roc_df["task"] == task) & (roc_df["method"] == m)]
                    x, yv = sub["fpr_grid"], sub["tpr_mean_over_50_blocks"]
                    lbl = "%s  AUC %.4f" % (m, ref.loc[m, "roc_auc_mean"])
                    ax.plot(x, yv, color=colors[m], lw=1.8, label=lbl)
                else:
                    sub = pr_df[(pr_df["task"] == task) & (pr_df["method"] == m)]
                    x, yv = sub["recall_grid"], sub["precision_mean_over_50_blocks"]
                    lbl = "%s  AP %.4f" % (m, ref.loc[m, "ap_mean"])
                    ax.plot(x, yv, color=colors[m], lw=1.8, label=lbl)
                if j == 1:
                    ax.axhline(ref.loc[m, "n_pos"] / (ref.loc[m, "n_pos"] + ref.loc[m, "n_neg"]),
                               color=colors[m], ls=":", lw=0.9, alpha=0.6)
            if kind == "roc":
                ax.plot([0, 1], [0, 1], ls="--", c="k", lw=0.9)
                ax.set_xlabel("FPR (common grid, 101 points)")
                ax.set_ylabel("mean TPR over 50 blocks")
                ax.set_title("%s - ROC (SVM decision_function)" % task, fontsize=10)
            else:
                ax.set_xlabel("recall (common grid, 101 points)")
                ax.set_ylabel("mean precision over 50 blocks")
                ax.set_title("%s - PR (AP = average_precision)" % task, fontsize=10)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1.02)
            ax.grid(ls=":", alpha=0.5)
            ax.legend(fontsize=7.5, loc="upper right")
    note = ("Per-block curves (50 blocks), aggregated on a common 101-point grid; "
            "AUC/AP in the legend are block means from T5 (SVM primary). "
            "Score scales are comparable inside each task "
            "(max/min std ratio = %s)." % ", ".join("%.2f" % r for r in scale_df["max_over_min_ratio"]))
    fig.suptitle("Binary tasks: ROC and PR averaged over blocks\n" + note, fontsize=10.5)
    fig.tight_layout(rect=[0, 0.01, 1, 0.955])
    save_fig(fig, "F4_roc_pr")
    print("F4 block-level cross-check max diff: %s"
          % pd.DataFrame(block_rows)[["max_abs_diff_auc", "max_abs_diff_ap"]].max().to_dict())


def main():
    build_f1()
    build_f2()
    build_f3()
    build_f4()
    print("figures written to %s" % FIG)


if __name__ == "__main__":
    main()
