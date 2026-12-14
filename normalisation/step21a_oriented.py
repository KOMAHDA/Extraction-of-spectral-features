r"""
Step 21a-orientation (plan 21a clarification, "ne povtoryat ves perbor").

Produces the ORIENTED AUC table with the positive class fixed BY RULE
BEFORE any computation (predeclared), from the existing 21a outputs
(step21a_pairwise_folds.csv / step21a_pairwise_summary.csv - nothing is
refit, no search is repeated):

  RULE (fixed in advance, applied to every unordered pair {a, b}):
    1) if EXACTLY ONE class of the pair is in {MM, BCC, SCC} (malignant)
       -> positive = that malignant class;
    2) otherwise (both malignant or both benign) -> positive = the class
       with the SMALLER number of patients (dataset counts, fixed);
    3) exact count tie -> alphabetical order (lexicographically smaller
       class name is positive).
  The rule is deterministic and independent of any measured AUC.

  auc_oriented = mean AUC with that positive class over the valid blocks,
  with the NADEAU-BENJIO CORRECTED CI (same correction as step21a and
  s1.corrected_ttest), n_valid = number of valid blocks.

Also checks (step21a_oriented_check.txt):
  - corrected CI for the RARE-class pair SCC vs DF recomputed directly
    from the fold rows and compared with step21a_pairwise_summary.csv;
  - the predeclared MM vs NE SVM test recomputed at FULL precision
    (step21a_tests.csv stores p rounded to 6 decimals -> 0.0) and
    compared with the reported p = 1.5e-13.

Notes recorded in the outputs:
  - S = max(AUC, 1 - AUC) stays a DESCRIPTIVE separability index; it can
    OVERSTATE separability (orientation is chosen post hoc) and is not an
    oriented, interpretable AUC.

New files only (prefix step21a_oriented; nothing existing is modified):
  results_step1\step21a_oriented.csv
  results_step1\step21a_oriented_check.txt

Run from normalisation/:   ..\venv\Scripts\python.exe step21a_oriented.py
Prints are ASCII-only.
"""
import numpy as np
import pandas as pd
from scipy import stats

import step1_protocol as s1

OUT = s1.RESULTS_DIR
MALIGNANT = ("MM", "BCC", "SCC")
RULE_MAL = "rule1_exactly_one_malignant"
RULE_FEW = "rule2_fewer_patients"
RULE_TIE = "rule3_tie_alphabetical"


def p(msg):
    print(str(msg).encode("ascii", "replace").decode("ascii"), flush=True)


def choose_positive(a, b, counts):
    """Predeclared rule -> (positive_class, rule_tag). Fixed BEFORE looking
    at any AUC value."""
    inm = [c for c in (a, b) if c in MALIGNANT]
    if len(inm) == 1:
        return inm[0], RULE_MAL
    if counts[a] != counts[b]:
        return (a, RULE_FEW) if counts[a] < counts[b] else (b, RULE_FEW)
    return (a, RULE_TIE) if a < b else (b, RULE_TIE)


def ci_corrected(v, ntr, nte):
    """Nadeau-Benjio corrected CI of the mean (identical to step21a)."""
    v = np.asarray(v, dtype=float)
    j = len(v)
    if j < 2:
        return np.nan, np.nan, np.nan
    mean = float(v.mean())
    var = float(v.var(ddof=1))
    se = np.sqrt((1.0 / j + nte / ntr) * var) if var > 0 else 0.0
    tc = stats.t.ppf(0.975, j - 1)
    return mean, mean - tc * se, mean + tc * se


def main():
    ids, X, y, le = s1.load_all()
    names = np.array(le.classes_)
    counts = {c: int((names[y] == c).sum()) for c in names}
    p("class counts: " + ", ".join("%s=%d" % (c, counts[c]) for c in names))

    summ = pd.read_csv(OUT / "step21a_pairwise_summary.csv")
    folds = pd.read_csv(OUT / "step21a_pairwise_folds.csv")
    auc_s = summ[summ.metric == "auc"].copy()
    assert len(auc_s) == 28 * 2 * 2, len(auc_s)

    rows = []
    for pair in sorted(auc_s.pair.unique()):
        a, b = pair.split("_vs_")
        pos, rule = choose_positive(a, b, counts)
        neg = b if pos == a else a
        for model in ("SVM", "RF"):
            g = auc_s[(auc_s.pair == pair) & (auc_s.model == model) &
                      (auc_s.positive_class == pos)]
            assert len(g) == 1, (pair, model, pos, len(g))
            r = g.iloc[0]
            rows.append(dict(
                pair=pair, model=model, positive_class=pos, negative_class=neg,
                orientation_rule=rule,
                auc_oriented=r["mean"], ci_lo=r["ci_lo"], ci_hi=r["ci_hi"],
                ci_method=r["ci_method"], n_valid=int(r["n_valid"]),
                n_blocks=int(r["n_blocks"]), ntr_mean=r["ntr_mean"],
                nte_mean=r["nte_mean"],
                s_descriptive=max(float(r["mean"]), 1.0 - float(r["mean"])),
                note="S=max(AUC,1-AUC) is descriptive and may overstate "
                     "separability; auc_oriented uses the predeclared "
                     "positive class"))
    out = pd.DataFrame(rows)
    assert len(out) == 56, len(out)
    out.round(6).to_csv(OUT / "step21a_oriented.csv", index=False,
                        encoding="utf-8")
    p("saved step21a_oriented.csv (%d rows = 28 pairs x 2 models)" % len(out))

    # ------------------------------------------------------------------
    # Checks
    # ------------------------------------------------------------------
    lines = []
    lines.append("step21a oriented-AUC checks (predeclared positive class)")
    lines.append("rule: 1) exactly one of {MM,BCC,SCC} -> that class; "
                 "2) else fewer patients; 3) tie -> alphabetical")
    lines.append("class counts: " + ", ".join("%s=%d" % (c, counts[c])
                                              for c in names))
    lines.append("")

    # (a) rare-class pair SCC vs DF: recompute the corrected CI from the
    # fold rows and compare with the stored summary
    lines.append("[check 1] rare-class pair SCC_vs_DF: corrected CI "
                 "recomputed from fold rows vs stored summary")
    for model in ("SVM", "RF"):
        for pos in ("SCC", "DF"):
            pair = next(pr for pr in auc_s.pair.unique()
                        if set(pr.split("_vs_")) == {"SCC", "DF"})
            g = folds[(folds.pair == pair) & (folds.model == model) &
                      (folds.positive_class == pos) & (folds.valid == 1)]
            srow = auc_s[(auc_s.pair == pair) & (auc_s.model == model) &
                         (auc_s.positive_class == pos)].iloc[0]
            # subset sizes for this pair (mean over the VALID blocks only,
            # exactly as step21a_pairwise_summary.csv computes them)
            tr_mask = np.isin(names[y], ("SCC", "DF"))
            splits = s1.get_splits(y, OUT / "splits.json")
            valid_k = [int(k) for k in g["split"]]
            ntr = float(np.mean([int(tr_mask[splits[k][0]].sum())
                                 for k in valid_k]))
            nte = float(np.mean([int(tr_mask[splits[k][1]].sum())
                                 for k in valid_k]))
            m, lo, hi = ci_corrected(g["auc"].values, ntr, nte)
            d = max(abs(m - srow["mean"]), abs(lo - srow["ci_lo"]),
                    abs(hi - srow["ci_hi"]))
            lines.append(
                "  %-3s pos=%-3s n_valid=%d ntr=%.1f nte=%.1f | "
                "recomputed mean=%.6f CI=[%.6f, %.6f] | stored mean=%.6f "
                "CI=[%.6f, %.6f] | max|diff|=%.2e %s"
                % (model, pos, len(g), ntr, nte, m, lo, hi,
                   srow["mean"], srow["ci_lo"], srow["ci_hi"], d,
                   "OK" if d < 5e-6 else "MISMATCH"))
            assert d < 5e-6, (model, pos, d)

    # (b) MM vs NE SVM, AUC vs 0.5 at FULL precision (stored p is rounded
    # to 6 decimals -> 0.0; the plan quotes p = 1.5e-13)
    lines.append("")
    lines.append("[check 2] predeclared test MM_vs_NE SVM AUC vs 0.5 "
                 "(family=1), recomputed at full precision")
    pair_mn = "MM_vs_NE"
    gm = folds[(folds.pair == pair_mn) & (folds.model == "SVM") &
               (folds.positive_class == "MM") & (folds.valid == 1)]
    splits = s1.get_splits(y, OUT / "splits.json")
    mn_mask = np.isin(names[y], ("MM", "NE"))
    valid_k = [int(k) for k in gm["split"]]
    ntr = float(np.mean([int(mn_mask[splits[k][0]].sum())
                         for k in valid_k]))
    nte = float(np.mean([int(mn_mask[splits[k][1]].sum())
                         for k in valid_k]))
    v = gm["auc"].values
    d, t, pv = s1.corrected_ttest(v, np.full(len(v), 0.5), ntr, nte)
    stored = pd.read_csv(OUT / "step21a_tests.csv").iloc[0]
    lines.append("  n=%d mean=%.6f delta=%.6f t=%.6f p=%.6e "
                 "(stored: mean=%.6f t=%.6f p_rounded=%.1e)"
                 % (len(v), v.mean(), d, t, pv, stored["mean"], stored["t"],
                    stored["p"]))
    lines.append("  plan quote p=1.5e-13: |log10 ratio| = %.3f -> %s"
                 % (abs(np.log10(pv / 1.5e-13)),
                    "CONFIRMED (same order)" if abs(np.log10(pv / 1.5e-13))
                    < 0.5 else "DIFFERS"))
    lines.append("  MM is positive of the pair by rule1 (exactly one "
                 "malignant), so auc_oriented(MM_vs_NE, SVM) = %.6f = "
                 "the tested mean" % float(
                     out[(out.pair == pair_mn) &
                         (out.model == "SVM")]["auc_oriented"].iloc[0]))

    # (c) orientation sanity + top / bottom of the oriented table
    lines.append("")
    lines.append("[check 3] orientation sanity: for every pair the chosen "
                 "positive class is the SAME for SVM and RF")
    piv = out.pivot(index="pair", columns="model",
                    values="positive_class")
    bad = piv[piv["SVM"] != piv["RF"]]
    lines.append("  pairs with differing orientation: %d %s"
                 % (len(bad), "OK" if len(bad) == 0 else "MISMATCH"))
    assert len(bad) == 0

    lines.append("")
    lines.append("[note] S = max(AUC, 1-AUC) is DESCRIPTIVE only: the "
                 "orientation is then chosen post hoc, so S can OVERSTATE "
                 "the separability; use auc_oriented for interpretation.")
    lines.append("")
    lines.append("oriented AUC, SVM, best 5:")
    sv = out[out.model == "SVM"].sort_values("auc_oriented", ascending=False)
    for _, r in sv.head(5).iterrows():
        lines.append("  %-14s pos=%-3s auc=%.4f CI=[%.4f, %.4f] n=%d"
                     % (r["pair"], r["positive_class"], r["auc_oriented"],
                        r["ci_lo"], r["ci_hi"], r["n_valid"]))
    lines.append("oriented AUC, SVM, worst 5:")
    for _, r in sv.tail(5).iterrows():
        lines.append("  %-14s pos=%-3s auc=%.4f CI=[%.4f, %.4f] n=%d"
                     % (r["pair"], r["positive_class"], r["auc_oriented"],
                        r["ci_lo"], r["ci_hi"], r["n_valid"]))
    lines.append("oriented AUC, RF, best 3 / worst 3:")
    rv = out[out.model == "RF"].sort_values("auc_oriented", ascending=False)
    for _, r in pd.concat([rv.head(3), rv.tail(3)]).iterrows():
        lines.append("  %-14s pos=%-3s auc=%.4f CI=[%.4f, %.4f] n=%d"
                     % (r["pair"], r["positive_class"], r["auc_oriented"],
                        r["ci_lo"], r["ci_hi"], r["n_valid"]))

    txt = "\n".join(lines) + "\n"
    with open(OUT / "step21a_oriented_check.txt", "w",
              encoding="utf-8") as f:
        f.write(txt)
    p(txt.encode("ascii", "replace").decode("ascii"))
    p("saved step21a_oriented_check.txt")


if __name__ == "__main__":
    main()
