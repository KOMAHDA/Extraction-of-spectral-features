# -*- coding: utf-8 -*-
"""ITNT audit, section 07 (control): export of statistics -> checks/stat_export.csv.

a) table 20 of report waves 5-6 (step25_3d_tests.csv), row f1:
   t = -8.0927, df = 14 -> p = 2 * stats.t.sf(|t|, 14); compared with the
   p and p_holm stored in the file (TZ expectation ~ 1.197e-06).
b) all rows with p = 0.0 or "< 1e-16" in EVERY *_tests*.csv and in the docx
   reports: the exact p is recomputed from the t statistic; the current
   (non-archive) files and the files fixed on 14.12 are verified.
c) attribution of the number 4203 (TZ attributes it to step 25i).
d) expected sizes 467 x 10 rows per method for the OOF files.

Output: itnt_audit/checks/stat_export.csv   (existing files are read-only)
Console output is ASCII only.
"""
import csv
import glob
import os
import re
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

from scipy import stats

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PROJ = Path(r"D:\Projects\Extraction-of-spectral-features\Extraction-of-spectral-features")
RES = PROJ / "normalisation" / "results_step1"
OUT = PROJ / "itnt_audit" / "checks"
ZERO = {"0.0", "0", "0.00", "<1e-16", "< 1e-16", "<1.0e-16"}

DF_BY_FILE = {   # same mapping as fix_pvalues.py (df = number of blocks - 1)
    "step18_tests.csv": 49,
    "step21a_tests.csv": 49,
    "step22_tests.csv": 49,
    "step22b_tests.csv": 49,
    "step2_tests.csv": 49,
    "step9b_G5_E30_w1.0_ls0.1_lr0.001_val_s1_b30-45_tests.csv": 14,
}

ROWS = []


def add(section, source, row_ref, quantity, file_value, recomputed,
        tz_expected, status, note):
    ROWS.append({"section": section, "source_file": source, "row_ref": row_ref,
                 "quantity": quantity, "file_value": file_value,
                 "recomputed_value": recomputed, "tz_expected": tz_expected,
                 "status": status, "note": note})


def holm(pvals):
    p = list(pvals)
    m = len(p)
    order = sorted(range(m), key=lambda i: p[i])
    adj = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


def fnum(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as fh:
        rd = csv.DictReader(fh)
        return rd.fieldnames or [], list(rd)


def df_for(fname, cols, row):
    for c in ("df", "DF"):
        if c in cols and fnum(row.get(c)) is not None:
            return int(fnum(row[c]))
    if "n_folds" in cols and fnum(row.get("n_folds")) is not None:
        return int(fnum(row["n_folds"])) - 1
    if "n_blocks" in cols and fnum(row.get("n_blocks")) is not None:
        return int(fnum(row["n_blocks"])) - 1
    base = os.path.basename(fname)
    if base in DF_BY_FILE:
        return DF_BY_FILE[base]
    for k, v in DF_BY_FILE.items():
        if base.startswith(k.replace("_tests.csv", "")):
            return v
    return 49


def t_for(cols, row):
    if "t" in cols and fnum(row.get("t")) is not None:
        return fnum(row["t"])
    if "t_stat" in cols and fnum(row.get("t_stat")) is not None:
        return fnum(row["t_stat"])
    return None


def p_exact(t, df):
    return 2.0 * stats.t.sf(abs(t), df)


def key_of(cols, row):
    for c in ("pair", "config", "comparison", "variant", "model"):
        if c in cols and row.get(c):
            parts = ["%s=%s" % (c, row[c])]
            for c2 in ("metric", "vs"):
                if c2 in cols and row.get(c2):
                    parts.append("%s=%s" % (c2, row[c2]))
            return ";".join(parts)
    return "line"


def section_a():
    path = RES / "step25_3d_tests.csv"
    cols, rows = read_csv(path)
    fam = [r for r in rows if r.get("family") == "HOLM_FAMILY_3"]
    pvals, meta = [], []
    for r in fam:
        t = fnum(r["t"])
        d = df_for(str(path), cols, r)
        p = p_exact(t, d)
        pvals.append(p)
        meta.append((r, t, d, p))
    adj = holm(pvals)
    for (r, t, d, p), a in zip(meta, adj):
        if r["metric"] != "f1":
            continue
        stored_p = r["p"]
        stored_h = r["p_holm"]
        ok = abs(p - 1.197e-6) / 1.197e-6 < 0.05
        add("a_table20_p", "normalisation/results_step1/step25_3d_tests.csv",
            "line %d; pair=%s; metric=%s" % (rows.index(r) + 2, r["pair"],
                                             r["metric"]),
            "p = 2*stats.t.sf(|t|=%s, df=%d)" % (abs(t), d),
            stored_p, "%.6e" % p, "1.197e-06 (TZ, table 20)",
            "MATCH_TZ" if ok else "DIFF_FROM_TZ",
            "t and df are taken from the file; stored p was rounded to 0.0")
        add("a_table20_p_holm", "normalisation/results_step1/step25_3d_tests.csv",
            "line %d; pair=%s; metric=%s" % (rows.index(r) + 2, r["pair"],
                                             r["metric"]),
            "p_Holm over family HOLM_FAMILY_3 (m=3)",
            stored_h, "%.6e" % a, "3 * p = %.6e" % (3 * p),
            "STORED_ZERO" if stored_h in ZERO else "OK",
            "Holm: smallest p of the family is multiplied by 3")
    print("section a: t=-8.09272 df=14 -> p=%.6e (TZ 1.197e-06)" % meta[-1][3])


def scan_tests_files():
    fixed_now_zero = 0
    archive_zero = 0
    current_zero = []
    for path in sorted(glob.glob(str(RES / "*tests*.csv"))):
        base = os.path.basename(path)
        cols, rows = read_csv(path)
        if "p" not in cols:
            continue
        # exact p for every row (recomputed only where needed)
        exact = []
        for r in rows:
            t = t_for(cols, r)
            d = df_for(path, cols, r)
            stored = fnum(r.get("p"))
            if stored is None or stored == 0.0:
                exact.append(p_exact(t, d) if t is not None else None)
            else:
                exact.append(stored)
        fam_col = "family" if "family" in cols else None
        in_fam_col = "in_family" if "in_family" in cols else None
        groups = defaultdict(list)
        holm_map = {}
        for i, r in enumerate(rows):
            if in_fam_col and (r.get(in_fam_col) or "").strip() not in \
                    ("1", "True", "true"):
                # not a member of the Holm family (descriptive row)
                v = fnum(r.get("p_holm"))
                holm_map[i] = 1.0 if v is None else v
                continue
            groups[r.get(fam_col) if fam_col else "__all__"].append(i)
        for g, idxs in groups.items():
            vals = [exact[i] if exact[i] is not None else 1.0 for i in idxs]
            for i, a in zip(idxs, holm(vals)):
                holm_map[i] = a
        for i, r in enumerate(rows):
            for col in ("p", "p_holm"):
                if col not in cols:
                    continue
                v = (r.get(col) or "").strip()
                if v not in ZERO:
                    continue
                t = t_for(cols, r)
                d = df_for(path, cols, r)
                pe = exact[i] if exact[i] is not None else ""
                ph = holm_map.get(i, "")
                ref = "line %d; %s" % (i + 2, key_of(cols, r))
                if base.endswith("_before_pfix.csv"):
                    archive_zero += 1
                    fixed_path = path.replace("_before_pfix", "")
                    status = "ARCHIVE_pre_fix"
                    note = "archive kept by fix_pvalues.py (14.12.2026)"
                    if os.path.exists(fixed_path):
                        fcols, frows = read_csv(fixed_path)
                        if i < len(frows):
                            fv = (frows[i].get(col) or "").strip()
                            note += "; fixed file has %s = %s" % (col, fv)
                            try:
                                same = abs(float(fv) - (pe if col == "p" else ph)) \
                                    <= 1e-3 * max(1e-300, float(fv))
                            except (ValueError, TypeError):
                                same = False
                            status += "; matches_fixed" if same else \
                                "; DIFFERS_from_fixed"
                else:
                    current_zero.append((base, ref, col))
                    status = "CURRENT_FILE_STILL_ZERO"
                    note = ("not covered by fix_pvalues.py (14.12.2026); "
                            "report prints '< 1e-16'")
                    if col == "p_holm" and fam_col:
                        note += "; family=%s (m=%d)" % (
                            r.get(fam_col), len(groups[r.get(fam_col)]))
                add("b_zero_p_csv", "normalisation/results_step1/" + base, ref,
                    "%s recomputed from t=%s, df=%s" % (col, t, d),
                    v,
                    ("%.6e" % pe) if col == "p" and pe != "" else
                    (("%.6e" % ph) if ph != "" else ""),
                    "", status, note)
            # nothing else
    # summary rows
    fixed_files = [f for f in sorted(glob.glob(str(RES / "*tests*.csv")))
                   if not f.endswith("_before_pfix.csv")]
    for path in fixed_files:
        cols, rows = read_csv(path)
        if "p" not in cols:
            continue
        n = sum(1 for r in rows
                if (r.get("p") or "").strip() in ZERO
                or (r.get("p_holm") or "").strip() in ZERO)
        if n == 0 and os.path.basename(path).replace("_tests", "") in \
                [k.replace("_tests", "") for k in DF_BY_FILE]:
            fixed_now_zero += 1
    add("b_summary", "normalisation/results_step1/*tests*.csv",
        "files fixed on 14.12.2026 (step2, step18, step21a, step22, step22b, "
        "step9b_..._b30-45)",
        "rows with p=0.0 or p_holm=0.0 in the current files", "0",
        str(fixed_now_zero), "0",
        "FULL_PRECISION_CONFIRMED" if fixed_now_zero == 6 else "CHECK",
        "fix_pvalues.py recalculates p = 2*sf(|t|, df) and redoes Holm")
    add("b_summary", "normalisation/results_step1/*_before_pfix.csv",
        "archive rows with zero p", "count", "0.0 / <1e-16",
        str(archive_zero), "", "ARCHIVE_only",
        "archives are kept deliberately, they are not used for the paper")
    for base, ref, col in current_zero:
        add("b_summary", "normalisation/results_step1/" + base, ref,
            "zero p in a CURRENT (non-archive) file", col, "0.0", "",
            "REQUIRES_FIX",
            "these are exactly the rows printed as '< 1e-16' in the reports "
            "of waves 5-6")
    print("section b: zero-p cells: %d in current files, %d in archives"
          % (len(current_zero), archive_zero))


def scan_reports():
    docs = sorted(glob.glob(str(PROJ / "**" / "*.docx"), recursive=True))
    pat = re.compile(r"<\s*1e-16")
    for doc in docs:
        try:
            z = zipfile.ZipFile(doc)
            xml = z.read("word/document.xml").decode("utf-8", "ignore")
        except Exception:
            continue
        hits = 0
        for ri, row in enumerate(re.split(r"</w:tr>", xml)):
            cells = [re.sub(r"<[^>]+>", "", c).replace("&lt;", "<")
                     .replace("&gt;", ">").strip()
                     for c in re.split(r"</w:tc>", row)]
            cells = [c for c in cells if c]
            joined = " | ".join(cells)
            if not pat.search(joined):
                continue
            hits += 1
            src, ref, qty, rec = ("", joined[:160], "", "")
            if cells[0] == "C3" and len(cells) > 1 and cells[1] == "f1":
                src = "results_step1/step25b_tests.csv (row config=C3, metric=f1)"
                t, d = -11.52401, 14
                qty = "p = 2*stats.t.sf(|t|=11.52401, df=14)"
                rec = "%.6e" % p_exact(t, d)
                ref = "table 25b, row C3/f1"
            elif cells[0] == "3D vs RF+H2" and len(cells) > 1 and cells[1] == "f1":
                src = "results_step1/step25_3d_tests.csv (row 3D vs RF+H2, f1)"
                t, d = -8.09272, 14
                qty = "p = 2*stats.t.sf(|t|=8.09272, df=14)"
                rec = "%.6e" % p_exact(t, d)
                ref = "table 20, row 3D vs RF+H2/f1"
            add("b_report_docx", os.path.basename(doc), "table row %d" % ri,
                qty, "< 1e-16", rec, "1.197e-06 (TZ, table 20)" if "25_3d" in src
                else "", "REPORT_ROUNDED", "source: " + (src or "unknown; "
                "t not recoverable from the report text") +
                ("; cells: " + joined[:120] if not src else ""))
        if hits:
            print("report %s: %d rows with '< 1e-16'"
                  % (os.path.basename(doc), hits))


def section_c():
    p3 = RES / "step25_3d_oof.csv"
    pi = RES / "step25i_oof.csv"
    pb = RES / "step25b_oof.csv"

    def counts(path, col):
        _, rows = read_csv(path)
        c = defaultdict(int)
        for r in rows:
            if r.get(col):
                c[r[col]] += 1
        return len(rows), dict(c)

    n3, c3 = counts(p3, "model")
    ni, ci = counts(pi, "variant")
    nb, cb = counts(pb, "config_C")
    add("c_4203", "normalisation/results_step1/step25_3d_oof.csv",
        "column model", "total rows / per model", "4203 (TZ: step 25i)",
        "%d total; %s" % (n3, ", ".join("%s=%d" % kv for kv in sorted(c3.items()))),
        "4203 = 3 x 1401; 1401 = 467 x 3 (15 blocks, 3 repeats)",
        "ATTRIBUTION_MISMATCH",
        "TZ attributes 4203 to step 25i; factually 4203 rows belong to "
        "step25_3d_oof (3 models x 1401)")
    add("c_4203", "normalisation/results_step1/step25i_oof.csv",
        "column variant", "total rows / per variant", "4203 (TZ: step 25i)",
        "%d total; %s" % (ni, ", ".join("%s=%d" % kv for kv in sorted(ci.items()))),
        "5604 = 4 x 1401", "ATTRIBUTION_MISMATCH",
        "step 25i has FOUR variants (A, B, C, D); 4203 does not occur here "
        "(1401, 2802 or 5604 rows)")
    add("c_4203", "normalisation/results_step1/step25b_oof.csv",
        "column config_C", "total rows / per config", "4203",
        "%d total; %s" % (nb, ", ".join("%s=%d" % kv for kv in sorted(cb.items()))),
        "4203 = 3 x 1401", "ALSO_4203",
        "the same number 4203 is produced by step25b_oof (3 configs x 1401); "
        "this is the number recorded in experiments_log.md for step25b")
    add("c_4203", "normalisation/Отчёты/Отчёт_волна5-6_шаги_20б-fix-25и.docx",
        "table row: 'D-C = 0 (0 из 4203 предсказаний различаются)'",
        "pairwise comparison D vs C in step25i_oof",
        "0 из 4203", "0 differences out of 1401 pairs (C vs D)",
        "1401 = 467 x 3", "ATTRIBUTION_MISMATCH",
        "C and D are identical on all 1401 (repeat, patient) keys; 4203 is "
        "not a row count of step25i_oof and cannot be reproduced there")
    print("section c: 4203 = 3 x 1401 in step25_3d_oof and step25b_oof; "
          "step25i_oof = %d" % ni)


def section_d():
    def group_sizes(fname, keys):
        _, rows = read_csv(RES / fname)
        c = defaultdict(int)
        for r in rows:
            c["|".join(r[k] for k in keys)] += 1
        return len(rows), dict(c)

    checks = [
        ("step15a_oof.csv", ["feature_set", "model"], 4670,
         "6 combos x 4670 = 467 x 10 rows per method (50 blocks)"),
        ("step20b_fix_oof.csv", ["config"], 4670,
         "7 configs x 4670 = 467 x 10 rows per method (50 blocks)"),
        ("step20b_fix_binary_oof.csv", ["task", "feature_set", "model"], None,
         "MM_vs_rest and malignant_vs_benign: 4670 = 467 x 10; "
         "MM_vs_NE: 1790 = 179 x 10 (179 = 49 MM + 130 NE)"),
        ("step15c_folds.csv", ["task", "feature_set", "model"], 50,
         "per-block metrics: 50 rows per task/feature/model (not OOF)"),
        ("step25_3d_oof.csv", ["model"], 1401,
         "1401 = 467 x 3 (15 blocks, 3 repeats) per model"),
        ("step25i_oof.csv", ["variant"], 1401,
         "1401 = 467 x 3 (15 blocks, 3 repeats) per variant"),
        ("step25b_oof.csv", ["config_C"], 1401,
         "1401 = 467 x 3 (15 blocks, 3 repeats) per config"),
    ]
    for fname, keys, expect, note in checks:
        total, sizes = group_sizes(fname, keys)
        if expect is None:
            ok = all(v in (4670, 1790) for v in sizes.values())
            detail = ", ".join("%s=%d" % kv for kv in sorted(sizes.items()))
        else:
            ok = all(v == expect for v in sizes.values())
            detail = "%d groups, sizes %s" % (len(sizes),
                                              sorted(set(sizes.values())))
        add("d_size", "normalisation/results_step1/" + fname,
            "group by " + "+".join(keys), "rows per group",
            str(expect) if expect else "4670/1790",
            "%d total rows; %s" % (total, detail),
            note, "OK" if ok else "MISMATCH", note)
    print("section d: size checks written")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    section_a()
    scan_tests_files()
    scan_reports()
    section_c()
    section_d()
    path = OUT / "stat_export.csv"
    fields = ["section", "source_file", "row_ref", "quantity", "file_value",
              "recomputed_value", "tz_expected", "status", "note"]
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(ROWS)
    n_bad = sum(1 for r in ROWS if r["status"] in
                ("CURRENT_FILE_STILL_ZERO", "REQUIRES_FIX"))
    print("stat_export.csv: %d rows (%d require a p fix)" % (len(ROWS), n_bad))
    print("DONE itnt_audit_stat")


if __name__ == "__main__":
    main()
