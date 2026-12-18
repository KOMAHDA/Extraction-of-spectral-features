# -*- coding: utf-8 -*-
"""ITNT audit, section 01 item 3: checks of results_step1/splits.json.

Output: itnt_audit/checks/splits.csv
  - one row per external block (50): n_train, n_test, empty train/test
    intersection (assert), number of patients of each of the 8 classes in
    train and in test;
  - one row per repeat (10): union of the 5 test parts must cover the cohort
    of 467 exactly once (assert).

Any violation stops the script (assert -> non-zero exit) and is printed.
Console output is ASCII only. Existing project files are read-only.
"""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PROJ = Path(r"D:\Projects\Extraction-of-spectral-features\Extraction-of-spectral-features")
RES = PROJ / "normalisation" / "results_step1"
OUT = PROJ / "itnt_audit" / "checks"
CLASSES = ["NE", "BCC", "SK", "PP", "MM", "HE", "DF", "SCC"]
EXPECTED_467 = {"NE": 130, "BCC": 87, "SK": 86, "PP": 52, "MM": 49, "HE": 34,
                "DF": 20, "SCC": 9}


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    ids = [ln.strip() for ln in open(RES / "patient_ids.csv", encoding="utf-8")
           if ln.strip()]
    labels = {}
    with open(PROJ / "features" / "features_median_abcde.csv", encoding="utf-8-sig",
              newline="") as fh:
        for r in csv.DictReader(fh, delimiter=";"):
            labels[r["Patient_ID"]] = r["class"]
    assert len(ids) == 467, "patient_ids.csv = %d" % len(ids)
    assert set(ids) == set(labels), "patient_ids.csv and label file differ"
    y = [labels[i] for i in ids]           # y[i] = class of split index i
    assert Counter(y) == Counter(EXPECTED_467), "label totals mismatch"

    data = json.load(open(RES / "splits.json", encoding="utf-8"))
    splits = data["splits"]
    assert data["n"] == 467, "splits.json n = %s" % data["n"]
    assert len(splits) == 50, "blocks = %d (expected 50)" % len(splits)

    rows = []
    violations = []

    for bi, (tr, te) in enumerate(splits):
        tr, te = set(tr), set(te)
        if not (tr | te) == set(range(467)):
            violations.append("block %d: train+test != 467" % bi)
        inter = tr & te
        if inter:
            violations.append("block %d: %d patients in BOTH train and test"
                              % (bi, len(inter)))
        row = {"section": "block", "block_id": bi, "repeat": bi // 5,
               "n_train": len(tr), "n_test": len(te),
               "train_test_intersection": len(inter),
               "assert_ok": 0 if inter else 1,
               "union_unique": "", "covered_exactly_once": "", "note": ""}
        for c in CLASSES:
            row["train_%s" % c] = sum(1 for i in tr if y[i] == c)
            row["test_%s" % c] = sum(1 for i in te if y[i] == c)
        rows.append(row)

    # repeats: blocks 0-4, 5-9, ... ; union of the 5 test parts = 467 once
    for rep in range(10):
        te_all = []
        for bi in range(rep * 5, rep * 5 + 5):
            te_all.extend(splits[bi][1])
        cnt = Counter(te_all)
        unique = len(cnt)
        once = (unique == 467 and max(cnt.values()) == 1 and len(te_all) == 467)
        if not once:
            violations.append("repeat %d: union=%d, max_coverage=%d, total=%d"
                              % (rep, unique, max(cnt.values()), len(te_all)))
        row = {"section": "repeat", "block_id": "%d-%d" % (rep * 5, rep * 5 + 4),
               "repeat": rep, "n_train": "", "n_test": "",
               "train_test_intersection": "",
               "assert_ok": 1 if once else 0,
               "union_unique": unique, "covered_exactly_once": int(once),
               "note": "union of the 5 test parts = 467 unique patients, "
                       "each covered exactly once"}
        for c in CLASSES:
            row["train_%s" % c] = ""
            row["test_%s" % c] = sum(1 for i in cnt if y[i] == c)
        rows.append(row)

    # class totals of the test coverage must reproduce the cohort breakdown
    for rep in range(10):
        te_ids = [i for bi in range(rep * 5, rep * 5 + 5)
                  for i in splits[bi][1]]
        cnt = Counter(y[i] for i in set(te_ids))
        if dict(cnt) != EXPECTED_467:
            violations.append("repeat %d: test class totals %s"
                              % (rep, dict(cnt)))

    fields = ["section", "block_id", "repeat", "n_train", "n_test",
              "train_test_intersection", "assert_ok", "union_unique",
              "covered_exactly_once"] + \
             ["train_%s" % c for c in CLASSES] + \
             ["test_%s" % c for c in CLASSES] + ["note"]
    path = OUT / "splits.csv"
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    if violations:
        print("VIOLATIONS: %d" % len(violations))
        for v in violations:
            print("  - " + v)
        raise SystemExit(1)

    print("splits.csv written: 50 block rows + 10 repeat rows")
    print("intersection violations: 0")
    print("repeat coverage: all 10 repeats cover 467 patients exactly once")
    print("DONE itnt_audit_splits: OK (0 violations)")


if __name__ == "__main__":
    main()
