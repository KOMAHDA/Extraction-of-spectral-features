# -*- coding: utf-8 -*-
r"""ITNT TZ section 06 - score DIRECTION checks (checks/auc_direction.csv).

Part 1 (synthetic pair, TZ line 128): scores with a KNOWN order ->
  sklearn roc_auc_score must give 1.0 (correct direction),
                              0.0 (inverted direction),
                              0.5 (equal scores). 3 rows.

Part 2 (score rule, TZ line 127) - FIXED BEFORE any AUC is looked at:
  * binary SVM decision_function: sign(score) corresponds to classes_[1];
    if the TARGET class is classes_[0], flip the sign of the score.
  * predict_proba: take the column whose classes_ entry equals the target
    class; if the target is classes_[0] that column IS the target column
    (equivalently: invert the sign of the classes_[1]-oriented score).
  * the direction is NEVER changed because of the AUC magnitude.
  The rule is verified numerically on a fitted SVC and written to the file.

Part 3 (step21a pairs, TZ line 128 - "do not cite before this check"):
  DF/MM  expected 0.1619, HE/MM expected 0.1443, BCC/MM expected 0.1110
  (SVM, positive class = MM). Values are read from
  results_step1\step21a_oriented.csv and compared with the TZ expectation;
  the training set and the meaning of the output are confirmed from the code
  of step21a_pairwise.py (2-class subset, outer blocks restricted not
  rebuilt, scaler+model fit on the outer-train subset, score =
  decision_function) and step21a_oriented.py (positive class by a
  predeclared rule: rule1 exactly-one-malignant / rule2 fewer patients).

Part 4 (one concrete fold): DF_vs_MM, SVM, the first valid split - the
  AUC is recomputed with the direct score and with the inverted score for
  BOTH positive classes and the identity AUC(i pos) + AUC(j pos) = 1 is
  checked; the direct value is compared with the step21a cache.

Output: itnt_audit\checks\auc_direction.csv (utf-8).
Run from normalisation/:  ..\venv\Scripts\python.exe itnt_bin_direction.py
Prints are ASCII-only.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import step1_protocol as s1

SEED = s1.SEED
OUT = s1.RESULTS_DIR
ROOT = OUT.parent.parent
AUDIT = ROOT / "itnt_audit"
CHECKS = AUDIT / "checks"

# TZ expectations (section 06, "V shage 21a proverit otдельно")
TZ_PAIRS = [
    ("DF_vs_MM", 0.1619),
    ("HE_vs_MM", 0.1443),
    ("BCC_vs_MM", 0.1110),
]
RULE_TEXT = ("binary decision_function: sign(score) == classes_[1]; "
             "predict_proba: take the column with classes_ == target; "
             "if target == classes_[0] flip the score sign; "
             "never flip because of the AUC magnitude")


def p(msg):
    print(str(msg).encode("ascii", "replace").decode("ascii"), flush=True)


def snv(S):
    return (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-12)


rows = []


def add(section, item, expected, observed, ok, interpretation):
    rows.append(dict(section=section, item=item, expected=expected,
                     observed=observed, ok=bool(ok),
                     interpretation=interpretation))


# --------------------------------------------------------------------------
# Part 1: synthetic pair with a known order
# --------------------------------------------------------------------------
y_syn = np.array([0, 0, 0, 1, 1, 1])
s_good = np.array([0.10, 0.20, 0.30, 0.70, 0.80, 0.90])   # order OK
s_bad = -s_good                                            # inverted
s_eq = np.array([0.5, 0.5, 0.5, 0.5, 0.5, 0.5])           # all equal
a_good = float(roc_auc_score(y_syn, s_good))
a_bad = float(roc_auc_score(y_syn, s_bad))
a_eq = float(roc_auc_score(y_syn, s_eq))
add("synthetic_auc", "known_order (scores rise with y=1)", "1.0", repr(a_good),
    abs(a_good - 1.0) < 1e-12,
    "correct direction must give AUC 1")
add("synthetic_auc", "inverted_order (scores fall with y=1)", "0.0",
    repr(a_bad), abs(a_bad - 0.0) < 1e-12,
    "inverted direction must give AUC 0")
add("synthetic_auc", "equal_scores", "0.5", repr(a_eq),
    abs(a_eq - 0.5) < 1e-12, "equal scores must give AUC 0.5")
p("[synthetic] order=%.1f inverted=%.1f equal=%.1f" % (a_good, a_bad, a_eq))

# --------------------------------------------------------------------------
# Part 2: decision_function / predict_proba direction rule
# --------------------------------------------------------------------------
rng = np.random.RandomState(SEED)
Xr = np.vstack([rng.randn(40, 5) + 0.0, rng.randn(40, 5) + 1.6])
yr = np.array([0] * 40 + [1] * 40)
clf = SVC(kernel="rbf", C=1.0, gamma="scale", random_state=SEED)
clf.fit(Xr, yr)
dec = clf.decision_function(Xr)
classes = list(clf.classes_)
pred = clf.predict(Xr)
# sign(decision_function) must select classes_[1]
reconstructed = np.where(dec > 0, classes[1], classes[0])
sign_ok = bool(np.array_equal(reconstructed, pred))
add("score_rule", "sign(decision_function) == classes_[1]",
    "predict == where(dec>0, classes_[1], classes[0])",
    "equal=%s (classes_=%s)" % (sign_ok, classes), sign_ok, RULE_TEXT)

# predict_proba: SVC(probability=True) is NOT used in the protocol, so the
# column rule is verified on the equivalent discrete mapping: the column of
# predict_proba indexed by classes_ == target must reproduce the target.
# Numerical form: AUC(target=classes_[0]) with the flipped score must equal
# AUC(target=classes_[1]) with the direct score.
auc_direct_c1 = float(roc_auc_score(yr, dec))            # target = classes_[1]
auc_target_c0 = float(roc_auc_score(1 - yr, dec))        # target = classes_[0]
auc_target_c0_flipped = float(roc_auc_score(1 - yr, -dec))
col_ok = abs(auc_target_c0_flipped - auc_direct_c1) < 1e-12
add("score_rule", "target==classes_[0] -> flip score (prob column by classes_)",
    "AUC(target=c0, -dec) == AUC(target=c1, dec)",
    "%.12f == %.12f (%s)" % (auc_target_c0_flipped, auc_direct_c1, col_ok),
    col_ok, RULE_TEXT)
add("score_rule", "identity AUC(c0 pos)+AUC(c1 pos)=1", "1.0",
    repr(auc_target_c0 + auc_direct_c1),
    abs(auc_target_c0 + auc_direct_c1 - 1.0) < 1e-12, RULE_TEXT)

# --------------------------------------------------------------------------
# Data for parts 3-4 (same construction as step21a_pairwise.py)
# --------------------------------------------------------------------------
ids, X, y, le = s1.load_all()
names = np.array(le.classes_)
hdr = pd.read_csv(s1.FEATURES_DIR / s1.DATASETS["Med+ABCD"], sep=s1.CSV_SEP,
                  nrows=0).columns
n_spec = sum(c.startswith("wl_") for c in hdr)
with np.load(OUT / "step13_features.npz") as z:
    tmed, disp = z["tmed"], z["disp"]
h2 = np.hstack([snv(tmed), X["Med+ABCD"][:, n_spec:], disp])
assert h2.shape == (467, 250), h2.shape
splits = s1.get_splits(y, OUT / "splits.json")
assert len(splits) == 50

# --------------------------------------------------------------------------
# Part 3: step21a pairs (TZ expectation vs step21a_oriented.csv)
# --------------------------------------------------------------------------
oriented = pd.read_csv(OUT / "step21a_oriented.csv")
INTERP = {
    "DF_vs_MM": ("model trained ONLY on the 2-class subset (DF, MM), outer "
                 "blocks restricted not rebuilt, scaler+model on the outer "
                 "train subset; positive=MM by rule1 (exactly one malignant); "
                 "fit label was DF=classes_[1], so decision_function points to "
                 "DF (the non-MM class)"),
    "HE_vs_MM": ("same protocol on the (HE, MM) subset; positive=MM by rule1; "
                 "fit label HE=classes_[1] -> the score points to HE"),
    "BCC_vs_MM": ("same protocol on the (BCC, MM) subset; positive=MM by "
                  "rule2 (fewer patients, both malignant); fit label "
                  "BCC=classes_[1] -> the score points to BCC"),
}
for pair, exp in TZ_PAIRS:
    g = oriented[(oriented.pair == pair) & (oriented.model == "SVM")]
    assert len(g) == 1, (pair, len(g))
    r = g.iloc[0]
    assert r.positive_class == "MM", (pair, r.positive_class)
    obs = float(r.auc_oriented)
    ok = abs(obs - exp) < 5e-5
    interp = (INTERP[pair] +
              "; AUC<0.5 with positive=MM means the model systematically "
              "scores the NON-MM class higher (score oriented to "
              "classes_[1]); separability = 1-AUC = %.4f; the direction is "
              "NOT flipped because of the AUC magnitude" % (1.0 - obs))
    add("step21a_pair", "%s (SVM, positive=MM, rule=%s)"
        % (pair, r.orientation_rule), "%.4f" % exp, "%.6f" % obs, ok, interp)
    p("[step21a] %s expected=%.4f observed=%.6f -> %s"
      % (pair, exp, obs, "OK" if ok else "MISMATCH"))

add("step21a_protocol", "training_set",
    "2-class subset of the pair; outer blocks restricted, not rebuilt; "
    "scaler+model fit on the OUTER TRAIN subset only; SVM score = "
    "decision_function, RF score = predict_proba[:,1]",
    "confirmed in step21a_pairwise.py lines 194-196 (subset mask + fit "
    "label a), 221-231 (restricted tr/te + fit_scores), 127-136 "
    "(fit_scores: StandardScaler on train only)",
    True,
    "the output is an ORIENTED AUC: P(score(positive) > score(negative)) "
    "on the outer-test subset of that block; stored twice, once per "
    "positive class, with AUC(j pos) = 1 - AUC(i pos)")
add("step21a_protocol", "positive_class_rule",
    "predeclared rule fixed BEFORE looking at any AUC: rule1 if exactly one "
    "malignant (MM/BCC/SCC), else rule2 fewer patients, else alphabetical",
    "confirmed in step21a_oriented.py choose_positive() lines 58-66; "
    "DF/MM and HE/MM -> rule1 -> MM; BCC/MM -> rule2 -> MM",
    True, "for all three TZ pairs the positive class is MM by the rule")

# --------------------------------------------------------------------------
# Part 4: one concrete fold - direct vs inverted score, identity = 1
# --------------------------------------------------------------------------
pair = "DF_vs_MM"
a, b = pair.split("_vs_")
cache = pd.read_csv(OUT / "step21a_cache" / ("%s__SVM.csv" % pair))
valid_splits = cache.loc[cache.valid == 1, "split"].astype(int).tolist()
k = int(valid_splits[0])
mask = np.isin(names[y], (a, b))
yb = (names[y] == a).astype(int)               # a=DF = fit-positive (classes_[1])
tr0, te0 = splits[k]
tr, te = tr0[mask[tr0]], te0[mask[te0]]
ytr, yte = yb[tr], yb[te]
sc = StandardScaler().fit(h2[tr])
mod = SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced",
          random_state=SEED).fit(sc.transform(h2[tr]), ytr)
s_te = mod.decision_function(sc.transform(h2[te]))
classes = list(mod.classes_)
assert classes == [0, 1], classes
sign_ok = bool(np.array_equal(np.where(s_te > 0, classes[1], classes[0]),
                              mod.predict(sc.transform(h2[te]))))
auc_df_pos = float(roc_auc_score(yte, s_te))            # direct, DF positive
auc_mm_pos = float(roc_auc_score(1 - yte, s_te))        # direct, MM positive
auc_mm_inv = float(roc_auc_score(1 - yte, -s_te))       # inverted score, MM pos
sum_id = auc_df_pos + auc_mm_pos
inv_id = abs(auc_mm_inv - auc_df_pos)
stored = float(cache.loc[cache.split == k, "auc"].iloc[0])
p("[fold] %s split=%02d classes_=%s sign_rule=%s" % (pair, k, classes, sign_ok))
add("fold_check", "%s split=%02d sign(decision_function)==classes_[1]"
    % (pair, k), "True", str(sign_ok), sign_ok, RULE_TEXT)
add("fold_check", "%s split=%02d AUC(pos=DF)+AUC(pos=MM)" % (pair, k), "1.0",
    "%.12f" % sum_id, abs(sum_id - 1.0) < 1e-12,
    "direct score, both orientations of the SAME fitted classifier; "
    "AUC(pos=MM)=roc_auc_score(1-yte, decision_function)")
add("fold_check", "%s split=%02d AUC(pos=MM, inverted score)==AUC(pos=DF)"
    % (pair, k), "0 difference", "%.3e" % inv_id, inv_id < 1e-12,
    "flipping the score sign is equivalent to swapping the positive class")
add("fold_check", "%s split=%02d vs step21a cache" % (pair, k), "%.6f" % stored,
    "%.6f" % auc_df_pos, abs(stored - auc_df_pos) < 1e-6,
    "independent refit reproduces the cached step21a value "
    "(fit label DF=classes_[1]; with positive=MM the value is 1-AUC = "
    "%.6f -> AUC<0.5 means the score points to the non-MM class)"
    % auc_mm_pos)

# --------------------------------------------------------------------------
df = pd.DataFrame(rows, columns=["section", "item", "expected", "observed",
                                 "ok", "interpretation"])
CHECKS.mkdir(parents=True, exist_ok=True)
df.to_csv(CHECKS / "auc_direction.csv", index=False, encoding="utf-8")
p("[save] %s (%d rows, all_ok=%s)"
  % (str(CHECKS / "auc_direction.csv"), len(df), bool(df.ok.all())))
assert df.ok.all(), df[~df.ok]
p("DONE itnt_bin_direction")
