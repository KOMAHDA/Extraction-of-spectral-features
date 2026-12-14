r"""
Step 21a (plan 21a): pairwise separability - 28 binary tasks, all unordered
pairs of the 8 diagnoses (BCC, DF, HE, MM, NE, PP, SCC, SK), 2 protocol
models (SVM+H2, RF+H2), 50 outer blocks.

Protocol (pattern copied from step15c_binary.py; that file is NOT modified):
  - patients are restricted to the two classes of the pair (subset task);
    the outer blocks from splits.json are NOT rebuilt, only restricted
    (remapped) to the subset - no patient is moved between parts;
  - StandardScaler is fit on the OUTER train subset only, then the model
    (s1.make_models(): SVM rbf C=1 gamma=scale class_weight=balanced,
    RF 200 trees class_weight=balanced, n_jobs=4) is fit on the scaled
    train subset;
  - scores on the outer test subset: SVM = decision_function,
    RF = predict_proba[:, 1].

Per block, per model, metrics are stored TWICE (one row per positive class
of the pair):
  auc    - ROC AUC with the stated class as positive;
  ap     - average_precision_score with the stated class as positive
           (computed explicitly for BOTH orientations: AP is NOT symmetric,
           AP(neg as pos) != 1 - AP(pos as neg));
  bacc   - balanced accuracy at the model's NATIVE decision rule
           (documented threshold): SVM = sign(decision_function) i.e. 0 on
           the score, equivalent to 0.5 of a Platt probability; RF = argmax
           of predict_proba i.e. probability threshold 0.5. bacc is
           orientation-independent (the same value in both rows).
  recall - sensitivity of the stated positive class (= spec of the other);
  spec   - specificity w.r.t. the stated positive class (= recall of the
           other). For the flipped orientation: recall_b = spec_a,
           spec_b = recall_a.
  valid  - 1 if BOTH classes are present in the train subset AND in the
           test subset, else 0 and all metrics are NA (empty). The number
           of valid blocks is reported per pair (plan: "check the number of
           valid blocks, especially for SCC and DF").

AUC orientation identity: for the SAME fitted classifier
  AUC(j positive) = 1 - AUC(i positive).
This is verified numerically on EVERY block (max |direct - (1 - auc)| is
printed at the end) and the stored value uses 1 - auc(i positive).

CI method (documented as required): NADEAU-BENJIO CORRECTED CI over the
blocks, the same correction as s1.corrected_ttest, applied to a single
mean:
  se_corr = sqrt((1/j + n_test/n_train) * var),  j = number of valid
  blocks, n_train / n_test = mean sizes of the restricted (subset) train /
  test parts over the valid blocks;
  CI = mean +/- t_{0.975, j-1} * se_corr.
Column ci_method in the summary file records this ("corrected_nadeau_benjio").

Predeclared test (family = 1, no other significance testing): the "problem"
pair MM vs NE, SVM, AUC against 0.5, via s1.corrected_ttest with a constant
0.5 reference vector (step21a_tests.csv). Everything else is descriptive.

Outputs (results_step1\, encoding utf-8):
  step21a_pairwise_folds.csv    pair, model, split, positive_class, auc, ap,
                                bacc, recall, spec, valid
                                (28 x 2 x 50 x 2 = 5600 rows);
  step21a_pairwise_summary.csv  pair, model, positive_class, metric, mean,
                                std, ci_lo, ci_hi, ci_method, n_valid,
                                n_blocks, ntr_mean, nte_mean;
  step21a_ordered_auc.csv       model, pos, neg, auc_mean, ci_lo, ci_hi,
                                n_valid (all ordered pairs i != j);
  step21a_vs_confusion.csv      pairwise AUC vs the multiclass RF+H2
                                confusion fractions (step15_confusion_rf_h2_
                                norm.csv, rows = true class, cols =
                                predicted, row-normalized);
  step21a_auc_matrix.png        2 x 2 panels: M (ordered AUC, rows = positive
                                class) and S = max(AUC, 1-AUC) separability,
                                for SVM and RF; diagonal is empty (NaN);
  step21a_tests.csv             the single predeclared test (family=1).
  Cache: results_step1\step21a_cache\ (one file per pair x model, resumable).

Run from normalisation/:   ..\venv\Scripts\python.exe step21a_pairwise.py
Smoke test (3 blocks, writes *_smoke.csv, cache step21a_cache_smoke\):
                           set STEP21A_SMOKE=1
Prints are ASCII-only.
"""
import os
import time
from itertools import combinations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             roc_auc_score)
from sklearn.preprocessing import StandardScaler

import step1_protocol as s1

SEED = s1.SEED
MODELS = ("SVM", "RF")
METRICS = ("auc", "ap", "bacc", "recall", "spec")
CI_METHOD = "corrected_nadeau_benjio"
FOLD_COLS = ["pair", "model", "split", "positive_class", "auc", "ap", "bacc",
             "recall", "spec", "valid"]
SUMM_COLS = ["pair", "model", "positive_class", "metric", "mean", "std",
             "ci_lo", "ci_hi", "ci_method", "n_valid", "n_blocks",
             "ntr_mean", "nte_mean"]
ORD_COLS = ["model", "pos", "neg", "auc_mean", "ci_lo", "ci_hi", "n_valid"]
VS_COLS = ["pair", "n_patients", "n_a", "n_b",
           "auc_svm_a_pos", "auc_svm_b_pos", "auc_svm_sep",
           "auc_rf_a_pos", "auc_rf_b_pos", "auc_rf_sep",
           "err_a_to_b", "err_b_to_a", "err_mean", "err_max"]


def p(msg):
    print(str(msg).encode("ascii", "replace").decode("ascii"), flush=True)


def snv(S):
    return (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-12)


def make_model(m):
    """Protocol model from s1.make_models(); RF forced to n_jobs=4 (rule)."""
    mod = s1.make_models()[m][0]()
    if m == "RF":
        mod.n_jobs = 4
    return mod


def fit_scores(m, M, tr, te, ytr):
    """Scaler + model on the OUTER train subset only -> (scores, pred) on te.

    pred = native rule (see bacc definition in the module docstring).
    """
    sc = StandardScaler().fit(M[tr])
    mod = make_model(m).fit(sc.transform(M[tr]), ytr)
    Z = sc.transform(M[te])
    s = mod.decision_function(Z) if m == "SVM" else mod.predict_proba(Z)[:, 1]
    return s, mod.predict(Z)


def ci_corrected(v, ntr, nte):
    """Nadeau-Benjio corrected CI of the mean over blocks (see docstring)."""
    v = np.asarray(v, dtype=float)
    j = len(v)
    if j < 2:
        return np.nan, np.nan, np.nan
    mean = float(v.mean())
    var = float(v.var(ddof=1))
    se = np.sqrt((1.0 / j + nte / ntr) * var) if var > 0 else 0.0
    tc = stats.t.ppf(0.975, j - 1)
    return mean, mean - tc * se, mean + tc * se


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
np.random.seed(SEED)
ids, X, y, le = s1.load_all()
names = np.array(le.classes_)                      # BCC DF HE MM NE PP SCC SK
splits = s1.get_splits(y, s1.RESULTS_DIR / "splits.json")
SMOKE = os.environ.get("STEP21A_SMOKE") == "1"
SUFFIX = "_smoke" if SMOKE else ""
blocks = splits[:3] if SMOKE else splits

hdr = pd.read_csv(s1.FEATURES_DIR / s1.DATASETS["Med+ABCD"], sep=s1.CSV_SEP,
                  nrows=0).columns
n_spec = sum(c.startswith("wl_") for c in hdr)
Xm = X["Med+ABCD"]
with np.load(s1.RESULTS_DIR / "step13_features.npz") as z:
    tmed, disp = z["tmed"], z["disp"]
h2 = np.hstack([snv(tmed), Xm[:, n_spec:], disp])   # 250 cols, order of load_all
assert h2.shape == (467, 250), h2.shape

pairs = list(combinations(list(names), 2))          # 28 unordered pairs
assert len(pairs) == 28, len(pairs)
counts = {c: int((names[y] == c).sum()) for c in names}
p("H2=%s blocks=%d pairs=%d%s" % (h2.shape, len(blocks), len(pairs),
                                  " (SMOKE)" if SMOKE else ""))
p("class counts: " + ", ".join("%s=%d" % (c, counts[c]) for c in names))

CACHE = s1.RESULTS_DIR / ("step21a_cache_smoke" if SMOKE else "step21a_cache")
CACHE.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------
# Main loop: 28 pairs x 2 models x 50 blocks (resumable per pair x model)
# --------------------------------------------------------------------------
# raw[(pair, model)] = DataFrame with one row per block:
#   split, valid, ntr, nte, auc, ap, bacc, rec_a, spec_a, auc_b_direct, ap_b
raw = {}
sizes = {}              # (pair, split) -> (n_train subset, n_test subset)
max_inv_err = 0.0       # max |AUC(j pos) direct - (1 - AUC(i pos))|
t0 = time.time()

for (a, b) in pairs:
    pair = "%s_vs_%s" % (a, b)
    mask = np.isin(names[y], (a, b))
    yb = (names[y] == a).astype(int)                # a = "positive" of the fit
    ntr_m = float(np.mean([int(mask[tr].sum()) for tr, _ in blocks]))
    nte_m = float(np.mean([int(mask[te].sum()) for _, te in blocks]))
    p("[%s] patients=%d (%s=%d, %s=%d) n_train=%.1f n_test=%.1f"
      % (pair, int(mask.sum()), a, counts[a], b, counts[b], ntr_m, nte_m))
    for m in MODELS:
        cpath = CACHE / ("%s__%s.csv" % (pair, m))
        df = None
        if cpath.exists():
            cand = pd.read_csv(cpath)
            if len(cand) == len(blocks):
                df = cand
                p("  %s / %s: cache hit (%d blocks)" % (pair, m, len(df)))
                # the cached rows carry the subset sizes -> refill `sizes`
                for _, r in df.iterrows():
                    sizes[(pair, int(r["split"]))] = (int(r["ntr"]),
                                                      int(r["nte"]))
                vdf = df[df.valid == 1]
                if len(vdf):
                    max_inv_err = max(
                        max_inv_err,
                        float((vdf["auc_b_direct"] -
                               (1.0 - vdf["auc"])).abs().max()))
        if df is None:
            rows = []
            for k, (tr0, te0) in enumerate(blocks):
                tr = tr0[mask[tr0]]                 # subset + remap of indices
                te = te0[mask[te0]]
                ytr, yte = yb[tr], yb[te]
                sizes[(pair, k)] = (len(tr), len(te))
                valid = int(len(np.unique(ytr)) == 2 and
                            len(np.unique(yte)) == 2)
                r = dict(split=k, valid=valid, ntr=len(tr), nte=len(te),
                         auc=np.nan, ap=np.nan, bacc=np.nan, rec_a=np.nan,
                         spec_a=np.nan, auc_b_direct=np.nan, ap_b=np.nan)
                if valid:
                    s_te, pred = fit_scores(m, h2, tr, te, ytr)
                    auc_a = float(roc_auc_score(yte, s_te))
                    r.update(
                        auc=auc_a,
                        ap=float(average_precision_score(yte, s_te)),
                        bacc=float(balanced_accuracy_score(yte, pred)),
                        rec_a=float((pred[yte == 1] == 1).mean()),
                        spec_a=float((pred[yte == 0] == 0).mean()),
                        # identity check: AUC(j pos) = 1 - AUC(i pos)
                        auc_b_direct=float(roc_auc_score(1 - yte, s_te)),
                        # AP is NOT symmetric -> computed explicitly
                        ap_b=float(average_precision_score(1 - yte, s_te)))
                    max_inv_err = max(max_inv_err,
                                      abs(r["auc_b_direct"] - (1 - auc_a)))
                rows.append(r)
            df = pd.DataFrame(rows)
            df.round(10).to_csv(cpath, index=False, encoding="utf-8")
        raw[(pair, m)] = df
        nv = int(df["valid"].sum())
        vm = df.loc[df.valid == 1, "auc"]
        p("  %s / %s: valid=%d/%d auc_a=%.4f (%.0fs)"
          % (pair, m, nv, len(blocks),
             float(vm.mean()) if len(vm) else np.nan, time.time() - t0))
p("AUC orientation identity: max |AUC(j pos) direct - (1 - AUC(i pos))| "
  "= %.3e over all valid blocks" % max_inv_err)
assert max_inv_err < 1e-9, max_inv_err
_stage = time.time()


def stage(msg):
    global _stage
    now = time.time()
    p("  [loop+%.0fs, stage %.1fs] %s" % (now - t0, now - _stage, msg))
    _stage = now


# --------------------------------------------------------------------------
# Expand to both positive orientations -> step21a_pairwise_folds.csv
# --------------------------------------------------------------------------
fold_rows = []
for (pair, m), df in raw.items():
    a, b = pair.split("_vs_")
    for _, r in df.iterrows():
        for pos, auc_v, ap_v, rec_v, spc_v in (
                (a, r["auc"], r["ap"], r["rec_a"], r["spec_a"]),
                # AUC(j pos) = 1 - AUC(i pos); the direct value is computed
                # and compared in max_inv_err (identity verified)
                (b, 1.0 - r["auc"], r["ap_b"], r["spec_a"], r["rec_a"])):
            fold_rows.append(dict(
                pair=pair, model=m, split=int(r["split"]),
                positive_class=pos,
                auc=auc_v if r["valid"] else np.nan,
                ap=ap_v if r["valid"] else np.nan,
                bacc=r["bacc"] if r["valid"] else np.nan,
                recall=rec_v if r["valid"] else np.nan,
                spec=spc_v if r["valid"] else np.nan,
                valid=int(r["valid"])))
folds = pd.DataFrame(fold_rows, columns=FOLD_COLS)
assert len(folds) == 28 * 2 * len(blocks) * 2, len(folds)
folds.round(6).to_csv(s1.RESULTS_DIR / ("step21a_pairwise_folds%s.csv" % SUFFIX),
                      index=False, encoding="utf-8")
stage("folds csv (%d rows)" % len(folds))

# --------------------------------------------------------------------------
# Summary: mean + Nadeau-Benjio corrected CI over the valid blocks
# --------------------------------------------------------------------------
summ_rows = []
for (pair, model, pos), g in folds.groupby(["pair", "model", "positive_class"],
                                            sort=False):
    gv = g[g.valid == 1]
    j = len(gv)
    ntr = float(np.mean([sizes[(pair, k)][0] for k in gv["split"]])) if j else np.nan
    nte = float(np.mean([sizes[(pair, k)][1] for k in gv["split"]])) if j else np.nan
    for met in METRICS:
        v = gv[met].dropna().values
        mean, lo, hi = ci_corrected(v, ntr, nte) if j else (np.nan,) * 3
        summ_rows.append(dict(
            pair=pair, model=model, positive_class=pos, metric=met,
            mean=mean, std=float(v.std(ddof=1)) if len(v) > 1 else np.nan,
            ci_lo=lo, ci_hi=hi, ci_method=CI_METHOD, n_valid=j,
            n_blocks=len(g), ntr_mean=ntr, nte_mean=nte))
summ = pd.DataFrame(summ_rows, columns=SUMM_COLS)
assert len(summ) == 28 * 2 * 2 * len(METRICS), len(summ)
summ.round(6).to_csv(
    s1.RESULTS_DIR / ("step21a_pairwise_summary%s.csv" % SUFFIX),
    index=False, encoding="utf-8")
stage("summary csv (%d rows)" % len(summ))

# --------------------------------------------------------------------------
# Ordered AUC (all i != j, both models) -> matrix M and separability S
# --------------------------------------------------------------------------
auc_s = summ[summ.metric == "auc"]
ord_rows = []
for _, r in auc_s.iterrows():
    a, b = r["pair"].split("_vs_")
    pos = r["positive_class"]
    neg = b if pos == a else a           # the OTHER class of the pair
    ord_rows.append(dict(model=r["model"], pos=pos, neg=neg,
                         auc_mean=r["mean"],
                         ci_lo=r["ci_lo"], ci_hi=r["ci_hi"],
                         n_valid=r["n_valid"]))
ordered = pd.DataFrame(ord_rows, columns=ORD_COLS)
# 56 ordered pairs (i != j) x 2 models = 112 rows
assert len(ordered) == 8 * 7 * len(MODELS), len(ordered)
ordered.round(6).to_csv(
    s1.RESULTS_DIR / ("step21a_ordered_auc%s.csv" % SUFFIX),
    index=False, encoding="utf-8")
stage("ordered auc csv (%d rows)" % len(ordered))


def matrix_for(model, col):
    """M[i][j] = AUC(i positive) vs j (row = positive class); diag = NaN."""
    M = np.full((len(names), len(names)), np.nan)
    g = ordered[ordered.model == model]
    for _, r in g.iterrows():
        i = int(np.where(names == r["pos"])[0][0])
        j = int(np.where(names == r["neg"])[0][0])
        M[i, j] = r[col]
    return M


def draw(ax, Mat, title, vmin, vmax, fmt="%.3f"):
    im = ax.imshow(Mat, cmap="viridis", vmin=vmin, vmax=vmax)
    ax.set_xticks(range(len(names)))
    ax.set_yticks(range(len(names)))
    ax.set_xticklabels(names, fontsize=9)
    ax.set_yticklabels(names, fontsize=9)
    ax.set_xlabel("negative class (column)", fontsize=9)
    ax.set_ylabel("positive class (row)", fontsize=9)
    ax.set_title(title, fontsize=10)
    for i in range(len(names)):
        for j in range(len(names)):
            v = Mat[i, j]
            if np.isnan(v):
                ax.text(j, i, "-", ha="center", va="center", fontsize=9,
                        color="0.6")
            else:
                ax.text(j, i, fmt % v, ha="center", va="center", fontsize=8,
                        color="white" if v < vmin + 0.55 * (vmax - vmin)
                        else "black")
    ax.grid(False)
    return im


fig, axes = plt.subplots(2, 2, figsize=(11.5, 10.0))
for r_i, model in enumerate(MODELS):
    M = matrix_for(model, "auc_mean")
    # S[i][j] = max(AUC, 1 - AUC): orientation-free SEPARABILITY (diagonal empty)
    S = np.fmax(M, 1.0 - M)
    np.fill_diagonal(M, np.nan)
    np.fill_diagonal(S, np.nan)
    # consistency: M[i][j] + M[j][i] = 1 (orientation identity, means over the
    # SAME blocks) and S must be exactly symmetric
    off = ~np.eye(len(names), dtype=bool)
    d_anti = np.nanmax(np.abs((M + M.T - 1.0)[off]))
    d_sym = np.nanmax(np.abs(S - S.T))
    assert np.isnan(d_anti) or d_anti < 1e-9, d_anti
    assert np.isnan(d_sym) or d_sym < 1e-12, d_sym
    assert not np.isnan(M[off]).any(), "ordered AUC matrix has empty cells"
    p("%s: matrix check |M+M.T-1|max=%.2e |S-S.T|max=%.2e (all cells filled)"
      % (model, d_anti, d_sym))
    finite_M = M[~np.isnan(M)]
    im1 = draw(axes[r_i, 0], M,
               "%s: M[i][j] = AUC(i as positive) vs j (ordered)" % model,
               float(np.floor(finite_M.min() * 20) / 20), 1.0)
    im2 = draw(axes[r_i, 1], S,
               "%s: S[i][j] = max(AUC, 1-AUC) = separability (symmetric)"
               % model, 0.5, 1.0)
    fig.colorbar(im1, ax=axes[r_i, 0], fraction=0.046, pad=0.03)
    fig.colorbar(im2, ax=axes[r_i, 1], fraction=0.046, pad=0.03)
fig.suptitle("Step 21a: pairwise AUC matrices over 50 blocks (H2, "
             "corrected-CI means); diagonal empty", fontsize=11)
fig.tight_layout(rect=[0, 0, 1, 0.97])
png_name = "step21a_auc_matrix%s.png" % SUFFIX
fig.savefig(s1.RESULTS_DIR / png_name, dpi=150)
plt.close(fig)
stage("heatmap %s" % png_name)

# --------------------------------------------------------------------------
# Comparison with the multiclass RF+H2 confusion matrix
# --------------------------------------------------------------------------
cm = pd.read_csv(s1.RESULTS_DIR / "step15_confusion_rf_h2_norm.csv",
                 index_col=0)
vs_rows = []
for (a, b) in pairs:
    pair = "%s_vs_%s" % (a, b)
    row = dict(pair=pair, n_patients=counts[a] + counts[b],
               n_a=counts[a], n_b=counts[b])
    for m, tag in (("SVM", "svm"), ("RF", "rf")):
        ga = auc_s[(auc_s.pair == pair) & (auc_s.model == m) &
                   (auc_s.positive_class == a)]
        gb = auc_s[(auc_s.pair == pair) & (auc_s.model == m) &
                   (auc_s.positive_class == b)]
        row["auc_%s_a_pos" % tag] = float(ga["mean"].iloc[0])
        row["auc_%s_b_pos" % tag] = float(gb["mean"].iloc[0])
        # separability = max(AUC, 1-AUC), the same quantity as matrix S
        row["auc_%s_sep" % tag] = max(row["auc_%s_a_pos" % tag],
                                      row["auc_%s_b_pos" % tag])
    e_ab = float(cm.loc[a, b])      # true a predicted as b
    e_ba = float(cm.loc[b, a])      # true b predicted as a
    row.update(err_a_to_b=e_ab, err_b_to_a=e_ba,
               err_mean=0.5 * (e_ab + e_ba), err_max=max(e_ab, e_ba))
    vs_rows.append(row)
vs = pd.DataFrame(vs_rows, columns=VS_COLS)
assert len(vs) == 28, len(vs)
vs.round(6).to_csv(s1.RESULTS_DIR / ("step21a_vs_confusion%s.csv" % SUFFIX),
                   index=False, encoding="utf-8")
stage("vs confusion csv (%d rows)" % len(vs))

p("")
p("=== AUC by pair (separability = max(AUC, 1-AUC); sorted best -> worst) ===")
show = vs.sort_values("auc_svm_sep", ascending=False)
p(show[["pair", "n_patients", "auc_svm_a_pos", "auc_svm_b_pos",
        "auc_svm_sep", "auc_rf_sep", "err_mean",
        "err_max"]].round(4).to_string(index=False))

p("")
p("=== pairs EASY pairwise but CONFUSED in multiclass RF (err_mean >= 0.06) ===")
hard = vs[(vs.err_mean >= 0.06) & (vs.auc_svm_sep >= 0.85)].sort_values(
    "err_mean", ascending=False)
if len(hard):
    p(hard[["pair", "n_patients", "auc_svm_sep", "auc_rf_sep", "err_a_to_b",
            "err_b_to_a", "err_mean"]].round(4).to_string(index=False))
else:
    p("(none with thresholds err_mean>=0.06 and sep>=0.85)")

p("")
p("=== valid blocks / small-pair warnings (plan: SCC and DF) ===")
for (pair, m), df in sorted(raw.items()):
    nv = int(df["valid"].sum())
    a, b = pair.split("_vs_")
    small = [c for c in (a, b) if counts[c] < 10]
    flag = " WARN small class: " + ",".join(small) if small else ""
    if nv < len(blocks) or small:
        p("  %-14s %-3s valid=%d/%d%s" % (pair, m, nv, len(blocks), flag))
n_bad = sum(1 for df in raw.values() if int(df["valid"].sum()) < len(blocks))
p("pair-model cells with NA blocks: %d / %d" % (n_bad, len(raw)))

# --------------------------------------------------------------------------
# Single predeclared test (family = 1): MM vs NE, SVM, AUC vs 0.5
# --------------------------------------------------------------------------
pair_mn = "MM_vs_NE"
v = raw[(pair_mn, "SVM")].query("valid == 1")["auc"].values
ntr = float(np.mean([sizes[(pair_mn, k)][0]
                     for k in raw[(pair_mn, "SVM")].query("valid == 1")["split"]]))
nte = float(np.mean([sizes[(pair_mn, k)][1]
                     for k in raw[(pair_mn, "SVM")].query("valid == 1")["split"]]))
d, t, pv = s1.corrected_ttest(v, np.full(len(v), 0.5), ntr, nte)
tests = pd.DataFrame([dict(
    family="predeclared_MM_NE_SVM_auc_vs_0.5", family_size=1,
    pair=pair_mn, model="SVM", metric="auc", n_blocks=len(v),
    ntr_mean=ntr, nte_mean=nte, mean=float(v.mean()), delta_vs_05=d,
    t=t, p=pv, ci_method=CI_METHOD)])
tests.round(6).to_csv(s1.RESULTS_DIR / ("step21a_tests%s.csv" % SUFFIX),
                      index=False, encoding="utf-8")
p("")
p("PREDECLARED TEST (family=1): MM vs NE, SVM, AUC vs 0.5 -> "
  "n=%d mean=%.4f delta=%+.4f t=%.3f p=%.4g" % (len(v), v.mean(), d, t, pv))

p("DONE step21a: step21a_*%s.csv/png in %s (%.0fs, %d blocks x 28 pairs "
  "x 2 models)" % (SUFFIX, str(s1.RESULTS_DIR), time.time() - t0,
                   len(blocks)))
