# -*- coding: utf-8 -*-
"""ITNT stage 08 final control (TZ 09/08 "Final control before handover").

(a) rebuild T2/T3 from metrics/ in a CLEAN temporary directory and compare every
    numeric value with the released files (tolerance 1e-12);
(b) no patient identifiers and no absolute patient paths in release/*.csv and
    figures/* (patient_key is allowed - it is a de-identified hash);
(c) control sums: 467 cohort, 1790/4670/4670 binary OOF rows, 28020 multi OOF rows.

Result: itnt_audit/checks/release_verify.csv
"""
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(r"D:\Projects\Extraction-of-spectral-features\Extraction-of-spectral-features")
AUD = ROOT / "itnt_audit"
REL = AUD / "release"
FIG = AUD / "figures"
OUT = AUD / "checks" / "release_verify.csv"

BAD_PATTERNS = [
    (r"patient_id", "patient identifier column/name"),
    (r"(?<![A-Za-z0-9])[A-Za-z]:[\\/]", "absolute windows path"),
    (r"key_mapping", "private key mapping reference"),
    (r"Изначальный датасет", "dataset folder name (patient path)"),
    (r"FINAL_MASKS", "mask folder name (patient path)"),
]
ALLOWED = re.compile(r"patient_key")


def rows():
    return []


def add(out, check, expectation, fact, status, source):
    out.append({"check": check, "expectation": expectation, "fact": fact,
                "status": status, "source": source})


def rebuild_t2_t3(tmpdir):
    """Recompute the numeric part of T2 and T3 from metrics/ only (clean dir)."""
    folds = pd.read_csv(AUD / "metrics/folds.csv")
    repeats = pd.read_csv(AUD / "metrics/repeats.csv")
    pt = pd.read_csv(AUD / "metrics/paired_tests.csv")
    order = ["B", "H", "W", "HW", "Wcv", "H1"]
    t2 = []
    for m in order:
        f = folds[folds["method"] == m]
        r = repeats[repeats["method"] == m]
        t2.append({"method": m,
                   "blocks50_bacc_mean": f["bacc"].mean(),
                   "blocks50_bacc_sd": f["bacc"].std(ddof=1),
                   "blocks50_f1_mean": f["f1"].mean(),
                   "blocks50_f1_sd": f["f1"].std(ddof=1),
                   "blocks50_acc_mean": f["acc"].mean(),
                   "blocks50_acc_sd": f["acc"].std(ddof=1),
                   "repeats10_bacc_mean": r["bacc"].mean(),
                   "repeats10_bacc_sd": r["bacc"].std(ddof=1),
                   "repeats10_f1_mean": r["f1"].mean(),
                   "repeats10_f1_sd": r["f1"].std(ddof=1),
                   "repeats10_acc_mean": r["acc"].mean(),
                   "repeats10_acc_sd": r["acc"].std(ddof=1)})
    t3 = pt[["pair", "d_mean", "delta_pp", "ci_lo", "ci_hi", "t", "p", "p_holm"]].copy()
    t3 = t3.rename(columns={"ci_lo": "ci95_lo", "ci_hi": "ci95_hi", "p": "p_raw"})
    p2 = Path(tmpdir) / "T2_multiclass.csv"
    p3 = Path(tmpdir) / "T3_contrasts.csv"
    pd.DataFrame(t2).to_csv(p2, index=False, lineterminator="\n")
    t3.to_csv(p3, index=False, lineterminator="\n")
    return p2, p3


def compare_frames(name, rebuilt, released, key="method", tol=1e-12):
    a = pd.read_csv(rebuilt)
    b = pd.read_csv(released)
    merged = a.merge(b, on=key, suffixes=("_rebuild", "_release"))
    assert len(merged) == len(a), "%s: rebuild rows not all present in the release file" % name
    # order of the shared keys must be preserved
    ia = [list(a[key]).index(k) for k in merged[key]]
    ib = [list(b[key]).index(k) for k in merged[key]]
    assert ia == ib, "%s: row order differs" % name
    maxdiff = 0.0
    for c in a.columns:
        if c == key:
            continue
        cr, cs = c + "_rebuild", c + "_release"
        if cr not in merged.columns:
            continue
        if not np.issubdtype(merged[cr].dtype, np.number):
            continue
        d = float(np.max(np.abs(merged[cr].astype(float) - merged[cs].astype(float))))
        maxdiff = max(maxdiff, d)
    return maxdiff


def scan_text(text):
    hits = []
    for pat, label in BAD_PATTERNS:
        for m in re.finditer(pat, text, flags=re.IGNORECASE):
            snippet = text[max(0, m.start() - 30):m.end() + 30].replace("\n", " ")
            if ALLOWED.search(snippet) and "patient_key" in snippet:
                continue
            hits.append("%s: ...%s..." % (label, snippet))
            break
    return hits


def main():
    out = []
    tmp = tempfile.mkdtemp(prefix="itnt_release_verify_")

    # (a) rebuild in a clean temp directory
    p2, p3 = rebuild_t2_t3(tmp)
    d2 = compare_frames("T2", p2, REL / "T2_multiclass.csv")
    add(out, "rebuild_T2", "max |diff| <= 1e-12 vs release/T2_multiclass.csv",
        "max_abs_diff=%.3e" % d2, "OK" if d2 <= 1e-12 else "FAIL",
        "normalisation/itnt_release_verify.py (clean dir %s)" % tmp)
    d3 = compare_frames("T3", p3, REL / "T3_contrasts.csv", key="pair")
    add(out, "rebuild_T3", "max |diff| <= 1e-12 vs release/T3_contrasts.csv",
        "max_abs_diff=%.3e" % d3, "OK" if d3 <= 1e-12 else "FAIL",
        "normalisation/itnt_release_verify.py (clean dir %s)" % tmp)

    # (b) identifier / path leak scan
    csv_files = sorted(REL.glob("*.csv"))
    leaks = []
    for f in csv_files:
        text = f.read_text(encoding="utf-8", errors="replace")
        header = text.split("\n", 1)[0]
        if re.search(r"patient_id|,pid,|^pid,", header, flags=re.IGNORECASE):
            leaks.append("%s: identifier column in header" % f.name)
        for h in scan_text(text):
            leaks.append("%s: %s" % (f.name, h))
    add(out, "release_csv_no_identifiers",
        "no patient_id / absolute paths / dataset folder names in release/*.csv",
        "%d files scanned, %d hits" % (len(csv_files), len(leaks)),
        "OK" if not leaks else "FAIL",
        "; ".join(leaks[:5]) if leaks else "release/*.csv")

    fig_hits = []
    fig_files = sorted(FIG.glob("*"))
    for f in fig_files:
        if f.suffix.lower() == ".svg":
            text = f.read_text(encoding="utf-8", errors="replace")
            for h in scan_text(text):
                fig_hits.append("%s: %s" % (f.name, h))
        elif f.suffix.lower() == ".png":
            # PNG IDAT is binary: check only exact ASCII needles inside printable runs
            raw = f.read_bytes()
            for needle in (b"patient_id", b"D:\\", b"D:/", b"C:\\", b"C:/",
                           b"key_mapping", b"FINAL_MASKS"):
                if needle in raw:
                    fig_hits.append("%s: needle %s" % (f.name, needle.decode()))
        elif f.suffix.lower() == ".pdf":
            raw = f.read_bytes()
            if b"patient_id" in raw:
                fig_hits.append("%s: patient_id" % f.name)
    add(out, "figures_no_identifiers",
        "no patient_id / absolute paths in figures/* (SVG text + PNG bytes)",
        "%d files scanned, %d hits" % (len(fig_files), len(fig_hits)),
        "OK" if not fig_hits else "FAIL",
        "; ".join(fig_hits[:5]) if fig_hits else "figures/*")

    # patient_key columns are allowed but reported
    pk = [f.name for f in csv_files
          if "patient_key" in f.read_text(encoding="utf-8", errors="replace")
          .split("\n", 1)[0]]
    add(out, "patient_key_allowed", "patient_key (de-identified hash) may stay",
        "columns found in: %s" % (pk if pk else "none of the release files"),
        "OK", "release/*.csv headers")

    # (c) control sums
    t1 = pd.read_csv(REL / "T1_cohort.csv")
    diag = t1[t1["section"] == "diagnosis"]
    diag = diag[diag["item"] != "SUM_8_CLASSES"]
    s = int(diag["n_patients"].sum())
    add(out, "sum_8_classes_467", "467", str(s), "OK" if s == 467 else "FAIL",
        "release/T1_cohort.csv")

    bino = pd.read_csv(AUD / "predictions/binary_oof.csv", usecols=["task", "method"])
    exp = {"MM_vs_NE": 1790, "MM_vs_rest": 4670, "malignant_vs_benign": 4670}
    fact = {}
    for task, e in exp.items():
        n = int((bino["task"] == task).sum() // bino[bino["task"] == task]["method"].nunique())
        fact[task] = n
        add(out, "binary_oof_rows_%s" % task, "%d per method" % e, "%d" % n,
            "OK" if n == e else "FAIL", "predictions/binary_oof.csv")
    t1_task = t1[t1["section"] == "binary_task"].set_index("item")["n_oof_rows_per_method"].to_dict()
    same = all(int(t1_task[k]) == v for k, v in fact.items())
    add(out, "T1_matches_binary_oof", "T1 binary_task rows equal the OOF counts",
        str(t1_task), "OK" if same else "FAIL", "release/T1_cohort.csv")

    multi = pd.read_csv(AUD / "predictions/multi_oof.csv", usecols=["method"])
    n_multi = len(multi)
    add(out, "multi_oof_28020", "28020 rows (6 methods x 467 x 10)", str(n_multi),
        "OK" if n_multi == 28020 else "FAIL", "predictions/multi_oof.csv")

    # release file inventory
    for f in csv_files:
        n_rows = sum(1 for _ in open(f, encoding="utf-8")) - 1
        add(out, "file_rows/%s" % f.name, "readable csv", "%d rows" % n_rows, "OK",
            "release/%s" % f.name)

    df = pd.DataFrame(out, columns=["check", "expectation", "fact", "status", "source"])
    df.to_csv(OUT, index=False, encoding="utf-8", lineterminator="\n")
    n_fail = int((df["status"] == "FAIL").sum())
    print("wrote checks/release_verify.csv: %d rows, %d FAIL" % (len(df), n_fail))
    if n_fail:
        print(df[df["status"] == "FAIL"].to_string())
    return n_fail


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
