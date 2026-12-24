# -*- coding: utf-8 -*-
"""EXPLORATORY (post-hoc, descriptive ONLY): variant B split into its two
spatial features. Not part of the pre-registered 3-variant design; no tests,
no variant selection - only to report what each of the two additions gives."""
import sys, json, time
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, r"D:\Projects\Extraction-of-spectral-features\Extraction-of-spectral-features\normalisation")
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
import step1_protocol as s1

OUT = s1.RESULTS_DIR
VKR = OUT.parent.parent / "vkr_next"
CACHE = OUT / "vkr84_cache" / "features"
ids, X, y, le = s1.load_all()
classes = list(le.classes_)
splits = s1.get_splits(y, OUT / "splits.json")
SEED = 42
K = 64

def rf(Mx, blocks):
    rows = []
    for k in blocks:
        tr, te = splits[k]
        sc = StandardScaler().fit(Mx[tr])
        mdl = RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                     random_state=SEED, n_jobs=4)
        mdl.fit(sc.transform(Mx[tr]), y[tr])
        pr = mdl.predict(sc.transform(Mx[te]))
        rows.append(dict(split=k,
                         bacc=balanced_accuracy_score(y[te], pr),
                         f1=f1_score(y[te], pr, average="macro", zero_division=0)))
    return pd.DataFrame(rows)

blocks = list(range(15))
FB = [np.load(CACHE / ("fold%02d.npz" % k)) for k in blocks]
res = {}
for name, cols in (("A (freqs64)", "a"), ("B1 = +same_frac", "s"),
                   ("B2 = +center_dist", "d"), ("B = +both", "b"),
                   ("C (shuffled both)", "c")):
    Ms = []
    for fb in FB:
        f = fb["freqs"]
        if cols == "a":
            Mx = f
        elif cols == "s":
            Mx = np.hstack([f, fb["same"][:, None]])
        elif cols == "d":
            Mx = np.hstack([f, fb["dist"][:, None]])
        elif cols == "b":
            Mx = np.hstack([f, fb["same"][:, None], fb["dist"][:, None]])
        else:
            Mx = np.hstack([f, fb["same_s"][:, None], fb["dist_s"][:, None]])
        Ms.append(Mx)
    # matrix is per-block; evaluate per block
    rows = []
    for bi, k in enumerate(blocks):
        Mx = Ms[bi]
        tr, te = splits[k]
        sc = StandardScaler().fit(Mx[tr])
        mdl = RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                     random_state=SEED, n_jobs=4)
        mdl.fit(sc.transform(Mx[tr]), y[tr])
        pr = mdl.predict(sc.transform(Mx[te]))
        rows.append(dict(split=k, bacc=balanced_accuracy_score(y[te], pr),
                         f1=f1_score(y[te], pr, average="macro", zero_division=0)))
    d = pd.DataFrame(rows)
    res[name] = d
    print("%-20s bacc=%.4f+-%.4f  f1=%.4f" %
          (name, d.bacc.mean(), d.bacc.std(ddof=1), d.f1.mean()))

base = res["A (freqs64)"].bacc.values
rows_out = []
for name in ("A (freqs64)", "B1 = +same_frac", "B2 = +center_dist",
             "B = +both", "C (shuffled both)"):
    d = res[name]
    rows_out.append(dict(
        variant=name, n_blocks=15,
        bacc_mean=float(d.bacc.mean()), bacc_std=float(d.bacc.std(ddof=1)),
        f1_mean=float(d.f1.mean()),
        delta_vs_A=float(d.bacc.mean() - res["A (freqs64)"].bacc.mean()),
        note="post-hoc exploratory split of variant B, descriptive only, "
             "NOT pre-registered in spatial.yaml, no tests, no selection"))
out = Path(r"D:\Projects\Extraction-of-spectral-features\Extraction-of-spectral-features\vkr_next\metrics\spatial_exploratory_split.csv")
pd.DataFrame(rows_out).round(6).to_csv(out, index=False)
print("[save]", out)
for name in ("B1 = +same_frac", "B2 = +center_dist", "B = +both",
             "C (shuffled both)"):
    d = res[name].bacc.values - base
    print("delta vs A: %-20s %+.4f  (repeat signs %s)" %
          (name, d.mean(),
           " ".join("%+d" % np.sign(d[r*5:(r+1)*5].mean()) for r in range(3))))
print("EXPLORATORY ONLY - not part of the pre-registered analysis")
