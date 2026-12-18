# -*- coding: utf-8 -*-
"""ITNT audit, section 01 (input data): manifest, cohort, flow.

Writes ONLY new files under <project>\\itnt_audit\\ (input/, checks/).
Existing project files and the dataset are opened for reading only.

Outputs:
  itnt_audit/input/manifest.csv
  itnt_audit/input/cohort.csv
  itnt_audit/input/key_mapping PRIVATE.csv   (pid <-> pseudonym, NOT for the paper)
  itnt_audit/checks/cohort_flow.csv

Console output is ASCII only.
"""
import csv
import hashlib
import json
import re
import subprocess
import sys
from collections import Counter, OrderedDict
from datetime import datetime
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PROJ = Path(r"D:\Projects\Extraction-of-spectral-features\Extraction-of-spectral-features")
DATASET = Path(r"D:\Projects\Целый датасет (Разложенный)")
INITIAL = DATASET / "Изначальный датасет"
MASKS = DATASET / "FINAL_MASKS_ALL"
RES = PROJ / "normalisation" / "results_step1"
OUT = PROJ / "itnt_audit"
NOT_SET = "не установлено — запросить у ответственного"
NOT_ON_DISK = "не установлено (нет на диске)"

CLASSES = ["NE", "BCC", "SK", "PP", "MM", "HE", "DF", "SCC"]  # paper order
EXPECTED_467 = {"NE": 130, "BCC": 87, "SK": 86, "PP": 52, "MM": 49, "HE": 34,
                "DF": 20, "SCC": 9}
# protocol list of 602 (report v8 section 1, "by user data"); NOT on disk
PROTOCOL_602 = {"MM": 65, "BCC": 120, "SCC": 12, "DF": 26, "PP": 61,
                "HE": 40, "SK": 111, "NE": 167}
USABLE_SKIN = {"ok", "recovered", "recovered_lowconf"}


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def file_version(path, base):
    """git hash for tracked code/data, otherwise file date (version tag)."""
    st = path.stat()
    mtime = datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d")
    if base == "project":
        rel = path.relative_to(PROJ).as_posix()
        try:
            out = subprocess.run(["git", "ls-files", "--error-unmatch", rel],
                                 cwd=str(PROJ), capture_output=True, text=True)
            if out.returncode == 0:
                head = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                                      cwd=str(PROJ), capture_output=True, text=True)
                return "git:%s (tracked)" % head.stdout.strip()
        except OSError:
            pass
        return "mtime:%s (untracked)" % mtime
    return "dataset-mtime:%s" % mtime


def read_table(path, sep=","):
    with open(path, encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh, delimiter=sep))


def pkey(pid):
    """De-identified key: sha256(str(pid))[:12]."""
    return hashlib.sha256(str(pid).encode("utf-8")).hexdigest()[:12]


def folder_pid(name):
    m = re.match(r"\s*(\d+)", name)
    return m.group(1) if m else None


def main():
    (OUT / "input").mkdir(parents=True, exist_ok=True)
    (OUT / "predictions").mkdir(exist_ok=True)
    (OUT / "metrics").mkdir(exist_ok=True)
    (OUT / "figures").mkdir(exist_ok=True)
    (OUT / "checks").mkdir(exist_ok=True)
    (OUT / "release").mkdir(exist_ok=True)

    problems = []

    # ---------------------------------------------------------------- labels
    labels = read_table(PROJ / "features" / "features_median_abcde.csv", sep=";")
    lab = OrderedDict((r["Patient_ID"], r["class"]) for r in labels)
    assert len(lab) == 467, "label file rows = %d (expected 467)" % len(lab)
    got = Counter(lab.values())
    for c in CLASSES:
        if got[c] != EXPECTED_467[c]:
            problems.append("class %s: %d (expected %d)" % (c, got[c], EXPECTED_467[c]))
    assert not problems, "class count mismatch: " + "; ".join(problems)
    print("labels: 467 rows, class counts OK (NE130 BCC87 SK86 PP52 MM49 HE34 DF20 SCC9)")

    # ------------------------------------------------------- disk availability
    avail = {}   # pid -> class code
    for d in sorted(INITIAL.iterdir()):
        if not d.is_dir():
            continue
        code = d.name.split(" - ")[0].strip()
        if code not in CLASSES:
            continue
        for sub in sorted(d.iterdir()):
            if not sub.is_dir() or sub.name.upper() == "FINAL_MASKS":
                continue
            pid = folder_pid(sub.name)
            if pid is None:
                problems.append("unreadable folder name: %s" % sub.name)
                continue
            if pid in avail:
                problems.append("duplicate pid on disk: %s" % pid)
            avail[pid] = code
    assert len(avail) == 480, "patient folders on disk = %d (expected 480)" % len(avail)
    print("available on disk: 480 patient folders in Изначальный датасет")

    inc = set(lab)
    missing_in_avail = inc - set(avail)
    assert not missing_in_avail, "included patients missing on disk: %s" % sorted(missing_in_avail)
    excl13 = sorted(set(avail) - inc)
    assert len(excl13) == 13, "candidates = %d (expected 13)" % len(excl13)

    # --------------------------------------------------------------- masks
    masks_by_pid = {}
    for f in sorted(MASKS.glob("*.png")):
        pid = folder_pid(f.name)
        masks_by_pid.setdefault(pid, []).append(f)
    multi = {k: v for k, v in masks_by_pid.items() if len(v) > 1}
    print("masks on disk: %d files, %d patients with 2 masks (%s)"
          % (sum(len(v) for v in masks_by_pid.values()), len(multi),
             ",".join(sorted(multi))))
    no_mask = [p for p in inc if p not in masks_by_pid]
    if no_mask:
        problems.append("included patients without mask: %s" % sorted(no_mask))

    # ------------------------------------------------------- aux tables
    audit = {r["patient_id"]: r for r in read_table(RES / "patient_audit.csv")}
    roi = {r["patient_id"]: r for r in read_table(RES / "step25a_roi_manifest.csv")}
    skin = {r["Patient_ID"]: r for r in read_table(PROJ / "skin_norm" / "skin_spectra_v2.csv")}
    cand = {}
    for r in read_table(RES / "step15b_candidates.csv"):
        if r["patient_id"].strip() == "SUMMARY":
            continue
        pid = folder_pid(r["patient_id"])
        cand[pid] = r
    assert len(cand) == 13, "candidates parsed = %d" % len(cand)

    # ------------------------------------------------- key mapping (PRIVATE)
    mapping_rows = []
    for pid in sorted(avail, key=lambda x: (avail[x], int(x))):
        mapping_rows.append({
            "patient_key": pkey(pid),
            "patient_id": pid,
            "label": lab.get(pid, avail[pid]),
            "class_folder": avail[pid],
            "available": 1,
            "included": 1 if pid in inc else 0,
            "note": "" if pid in inc else "candidate, not returned to the main run",
        })
    # uniqueness of pseudonyms
    keys = [r["patient_key"] for r in mapping_rows]
    assert len(set(keys)) == len(keys), "patient_key collision"
    with open(OUT / "input" / "key_mapping PRIVATE.csv", "w", encoding="utf-8",
              newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(mapping_rows[0].keys()))
        w.writeheader()
        w.writerows(mapping_rows)
    print("key_mapping PRIVATE.csv: %d pid<->key rows (private, not for the paper)"
          % len(mapping_rows))

    # ------------------------------------------------------------ cohort.csv
    fields = ["patient_key", "lesion_key", "label", "source", "available",
              "included", "reason", "mask_id", "skin_available", "area_px",
              "ncc", "saturation", "lesion_keys_all", "mask_selected",
              "skin_status", "n_masks", "diagnosis_confirmation",
              "scanning_params", "permission"]
    rows = []

    def skin_fields(pid):
        r = skin.get(pid)
        if r is None:
            return "", "no_record"
        st = r["status"]
        return ("yes" if st in USABLE_SKIN else "no"), st

    for pid in sorted(avail, key=lambda x: (avail[x], int(x))):
        code = avail[pid]
        kl = pkey(pid)
        mfiles = masks_by_pid.get(pid, [])
        n_masks = len(mfiles)
        if n_masks:
            lesion_ids = ["%s_%d" % (kl, i + 1) for i in range(n_masks)]
            mask_id = mfiles[0].name           # first of sorted (pipeline rule)
            lesion_key = lesion_ids[0]
            mask_selected = lesion_ids[0]
        else:
            lesion_ids = []
            mask_id = ""
            lesion_key = ""
            mask_selected = ""
        a = audit.get(pid)
        rr = roi.get(pid)
        s_av, s_st = skin_fields(pid)

        if pid in inc:
            if pid == "675495":
                reason = ("в выборке; исключён только из skin-ветки "
                          "(rejected_final)")
            else:
                reason = ""
            available, included = "1", "1"
            label = lab[pid]
        else:
            available, included = "1", "0"
            label = code
            c = cand[pid]
            if c["in_bad_ids"].strip() == "1":
                reason = "куб в bad_ids (нет в registered_cubes)"
            elif c["has_registered_fft"].strip() == "0":
                reason = ("нет зарегистрированного куба и маски "
                          "(has_registered_fft=0)")
            else:
                reason = "не установлено (нет в журнале исключений)"
        rows.append({
            "patient_key": kl,
            "lesion_key": lesion_key,
            "label": label,
            "source": "Изначальный датасет\\%s - %s" % (
                code, next(d.name.split(" - ")[1].strip()
                           for d in INITIAL.iterdir()
                           if d.is_dir() and d.name.startswith(code + " - "))),
            "available": available,
            "included": included,
            "reason": reason,
            "mask_id": mask_id,
            "skin_available": s_av,
            "area_px": (a["mask_area"].split(".")[0] if a else ""),
            "ncc": (a["ncc_aligned"] if a else ""),
            "saturation": (rr["sat_frac_bbox"] if rr else ""),
            "lesion_keys_all": ";".join(lesion_ids),
            "mask_selected": mask_selected,
            "skin_status": s_st,
            "n_masks": str(n_masks),
            "diagnosis_confirmation": NOT_SET,
            "scanning_params": NOT_SET,
            "permission": NOT_SET,
        })

    # 122 protocol records of 602 that are not on disk (identity unknown)
    for _ in range(602 - 480):
        rows.append({
            "patient_key": "", "lesion_key": "", "label": "не установлено",
            "source": "protokolnyj spisok 602 (otchet v8, section 1); na diske otsutstvuet",
            "available": "0", "included": "0", "reason": NOT_ON_DISK,
            "mask_id": "", "skin_available": "", "area_px": "", "ncc": "",
            "saturation": "", "lesion_keys_all": "", "mask_selected": "",
            "skin_status": "", "n_masks": "",
            "diagnosis_confirmation": NOT_SET, "scanning_params": NOT_SET,
            "permission": NOT_SET,
        })
    assert len(rows) == 602, "cohort rows = %d" % len(rows)
    with open(OUT / "input" / "cohort.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    n_inc = sum(1 for r in rows if r["included"] == "1")
    print("cohort.csv: %d rows (480 available + 122 not on disk), included=%d"
          % (len(rows), n_inc))

    # ------------------------------------------------------- manifest.csv
    entries = [
        (PROJ / "normalisation" / "results_step1" / "splits.json", "project",
         "50 external blocks of the split (n=467), data AND split configuration"),
        (PROJ / "features" / "features_median_abcde.csv", "project",
         "labels (class) + median spectrum/ABCD feature matrix, 467 rows"),
        (RES / "step13_features.npz", "project",
         "H2 feature matrix: tmed 467x151, disp 467x93, idx 467x6"),
        (RES / "step19_features.npz", "project",
         "extended feature matrix of step 19 (A/B_raw/B_snv/C/D)"),
        (RES / "step20b_fix_cache" / "config.json", "project",
         "configuration of step 20b_fix (BoSW pool, K, RF, seed)"),
        (RES / "step20b_fix_binary_cache" / "config.json", "project",
         "configuration of step 20b_fix_binary"),
        (RES / "step25b_config.json", "project",
         "configuration of step 25b (2D CNN)"),
        (RES / "step25_3d_config.json", "project",
         "configuration of step 25 (3D CNN, wave 6: 25v)"),
        (RES / "step25i_config.json", "project",
         "configuration of step 25i (phase discretisation)"),
        (RES / "step15a_oof.csv", "project",
         "individual predictions step15a (6 feature/model combos)"),
        (RES / "step20b_fix_oof.csv", "project",
         "individual predictions step20b_fix (7 configs)"),
        (RES / "step20b_fix_binary_oof.csv", "project",
         "individual predictions step20b_fix_binary (3 tasks)"),
        (RES / "step15c_folds.csv", "project",
         "per-block metrics of step15c (binary baselines)"),
    ]
    man_rows = []
    for path, base, purpose in entries:
        if not path.exists():
            problems.append("missing file: %s" % path)
            continue
        man_rows.append({
            "relative_path": (path.relative_to(PROJ).as_posix() if base == "project"
                              else path.name),
            "base": base,
            "purpose": purpose,
            "size_bytes": path.stat().st_size,
            "sha256": sha256_file(path),
            "version": file_version(path, base),
        })
    # masks actually referenced by patient_audit (one chosen mask per patient)
    for pid in sorted(inc, key=int):
        mfiles = masks_by_pid.get(pid, [])
        if not mfiles:
            continue
        man_rows.append({
            "relative_path": "FINAL_MASKS_ALL/%s" % mfiles[0].name,
            "base": "dataset",
            "purpose": "mask of patient_key %s (first of sorted, as in the pipeline)"
                       % pkey(pid),
            "size_bytes": mfiles[0].stat().st_size,
            "sha256": sha256_file(mfiles[0]),
            "version": file_version(mfiles[0], "dataset"),
        })
    with open(OUT / "input" / "manifest.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["relative_path", "base", "purpose",
                                           "size_bytes", "sha256", "version"])
        w.writeheader()
        w.writerows(man_rows)
    n_mask_rows = sum(1 for r in man_rows if r["base"] == "dataset")
    print("manifest.csv: %d rows (%d masks)" % (len(man_rows), n_mask_rows))

    # -------------------------------------------------- checks/cohort_flow.csv
    avail_by_class = Counter(avail.values())
    excl_by_class = Counter(avail[p] for p in excl13)
    inc_by_class = Counter(lab.values())
    proto_delta = {c: PROTOCOL_602[c] - avail_by_class[c] for c in CLASSES}
    flow = []

    def add(step, frm, to, delta, brk, reason, source):
        flow.append({"step": step, "from_n": frm, "to_n": to, "delta": delta,
                     "class_breakdown": brk, "reason": reason, "source": source})

    brk602 = " ".join("%s=%d" % (c, PROTOCOL_602[c]) for c in CLASSES)
    brk480 = " ".join("%s=%d" % (c, avail_by_class[c]) for c in CLASSES)
    brk13 = " ".join("%s=%d" % (c, excl_by_class[c]) for c in CLASSES)
    brk467 = " ".join("%s=%d" % (c, inc_by_class[c]) for c in CLASSES)
    brk122 = " ".join("%s=%d" % (c, proto_delta[c]) for c in CLASSES)

    add("0_602_protocol", "", 602, "", brk602,
        "protocol list before QC (report v8 section 1); identity of records NOT on disk",
        "otchet_shagi_1-14_v8.docx, cited in plan_sag15-24")
    add("1_602_to_480", 602, 480, -122, brk122,
        NOT_ON_DISK + "; папки Изначальный датасет посчитаны как пациенты "
        "(488 папок = 480 пациентов + 8 служебных FINAL_MASKS)",
        "Изначальный датасет (read-only count)")
    add("2_480_to_467", 480, 467, -13, brk13,
        "13 локальных кандидатов проверены, НЕ возвращены: 9 без регистрации "
        "(has_registered_fft=0), 3 куба в bad_ids (541640,709722,716157), "
        "1 не установлено (467492)",
        "results_step1/step15b_candidates.csv")
    add("3_467_to_466_skin", 467, 466, -1, "NE=1",
        "patient 675495 excluded from the skin branch only: "
        "skin_spectra_v2.csv status=rejected_final (NE, scalp)",
        "skin_norm/skin_spectra_v2.csv; step15g_composition.csv")
    add("4_final_cohort", "", 467, "", brk467,
        "main multiclass cohort; sum of 8 classes = 467",
        "features/features_median_abcde.csv")
    add("4b_masks", "", 467, "",
        "with_1_mask=463; with_2_masks=4; without_mask=0",
        "4 patients with two masks (385729,451583,672113,750854): both keys kept, "
        "chosen mask = first of sorted",
        "patient_audit.csv n_masks; FINAL_MASKS_ALL")
    add("4c_skin_coverage", "", 466, "",
        "in cohort 467: ok=442, recovered=18, recovered_lowconf=6, "
        "rejected_final=1 (675495); in skin_spectra_v2.csv one more row "
        "(467492, recovered_lowconf) belongs to a candidate, file total = 468",
        "skin branch cohort = 466 (usable statuses only)",
        "skin_norm/skin_spectra_v2.csv")
    add("4d_ncc_split", "", 466, "",
        "patient_audit (467): ncc>=0.8 -> 284, ncc<0.8 -> 183; "
        "common cohort 466 (without 675495, ncc=0.8021): ncc>=0.8 -> 283, "
        "ncc<0.8 -> 183",
        "threshold 0.8 fixed in advance; 283/183 matches the TZ (table 11)",
        "patient_audit.csv; step15g_composition.csv")
    add("5_nesting", "", "", "", "",
        "602 — протокольный список, на диске отсутствует; вложенность 480 ⊃ 467 "
        "подтверждена по ключам; 13 кандидатов — в 480 и не в 467 "
        "(для 122 недостающих записей вложенность 602 ⊃ 480 не проверяема)",
        "cohort.csv + step15b_candidates.csv")
    with open(OUT / "checks" / "cohort_flow.csv", "w", encoding="utf-8",
              newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["step", "from_n", "to_n", "delta",
                                           "class_breakdown", "reason", "source"])
        w.writeheader()
        w.writerows(flow)
    print("cohort_flow.csv: %d rows (602 -> 480 -> 467 -> 466)" % len(flow))

    # ------------------------------------------------------------- asserts
    assert sum(EXPECTED_467.values()) == 467
    assert sum(PROTOCOL_602.values()) == 602
    assert sum(avail_by_class.values()) == 480
    assert sum(excl_by_class.values()) == 13
    assert sum(proto_delta.values()) == 122
    # NCC split on the common 466 cohort (TZ: 283 and 183 patients)
    ncc = [(r["patient_id"], float(r["ncc_aligned"])) for r in
           read_table(RES / "patient_audit.csv")]
    assert len(ncc) == 467
    ge = sum(1 for _, v in ncc if v >= 0.8)
    lt = sum(1 for _, v in ncc if v < 0.8)
    ncc466 = [(p, v) for p, v in ncc if p != "675495"]
    ge2 = sum(1 for _, v in ncc466 if v >= 0.8)
    lt2 = sum(1 for _, v in ncc466 if v < 0.8)
    assert (ge, lt) == (284, 183), "NCC split on 467 = %d/%d" % (ge, lt)
    assert (ge2, lt2) == (283, 183), "NCC split on 466 = %d/%d" % (ge2, lt2)
    print("NCC split: 467 -> %d/%d, common 466 -> %d/%d (TZ 283/183 OK)"
          % (ge, lt, ge2, lt2))
    if problems:
        print("PROBLEMS: " + " | ".join(problems))
        raise SystemExit(1)
    print("DONE itnt_audit_input: OK (0 problems)")


if __name__ == "__main__":
    main()
