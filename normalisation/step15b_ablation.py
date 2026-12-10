r"""
Step 15b (plan 15, items 4-5 + audit):
  Part 1: group ablations of H2 on all 50 fixed blocks, RF and XGBoost_balanced.
  Part 2: group permutation importance (RF + H2, all 50 blocks, one pass/fold).
  Part 3: data audit (patient_audit.csv), technical-features-only classifier
          (bias check) and inventory of 13 local candidates for return.
Read-only towards the raw dataset. Prints are ASCII-only.
Run from normalisation/:
  python step15b_ablation.py --parts 123   (default)
  python step15b_ablation.py --parts 23    (fast parts only)
Part 1 caches every (variant, model) block in results_step1/step15b_partial/.
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from statsmodels.stats.multitest import multipletests

import step1_protocol as s1

DATASET = Path(r"D:\Projects\Целый датасет (Разложенный)")
RAW_DS = DATASET / "Изначальный датасет"
MASKS = DATASET / "FINAL_MASKS_ALL"
CUBES = DATASET / "registered_cubes"
BAD_IDS = DATASET / "bad_ids"
ALIGN_CSV = DATASET / "alignment_comprehensive_comparison.csv"
SKIN_CSV = s1.RESULTS_DIR.parent.parent / "skin_norm" / "skin_spectra_v2.csv"
PARTIAL = s1.RESULTS_DIR / "step15b_partial"
METRICS = ("acc", "bacc", "f1")
CTRL = "H2"
CHANCE_BACC = 0.125  # 8 classes


def p(msg):
    print(str(msg).encode("ascii", "replace").decode("ascii"), flush=True)


def snv(S):
    return (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-12)


def metric_block(y_true, y_pred):
    return dict(
        acc=accuracy_score(y_true, y_pred),
        bacc=balanced_accuracy_score(y_true, y_pred),
        f1=f1_score(y_true, y_pred, average="macro", zero_division=0),
    )


# --------------------------------------------------------------------------
# Data (loaded once, read-only)
# --------------------------------------------------------------------------
ids, X, y, le = s1.load_all()
hdr = pd.read_csv(s1.FEATURES_DIR / s1.DATASETS["Med+ABCD"], sep=s1.CSV_SEP,
                  nrows=0).columns
n_spec = sum(c.startswith("wl_") for c in hdr)
abcd = X["Med+ABCD"][:, n_spec:]
z = np.load(s1.RESULTS_DIR / "step13_features.npz")
tmed, disp = z["tmed"], z["disp"]
Bspec = snv(tmed)
H2 = np.hstack([Bspec, abcd, disp])
p(f"n_spec={n_spec} abcd={abcd.shape} tmed={tmed.shape} disp={disp.shape}")
assert H2.shape == (467, 250), f"unexpected H2 shape {H2.shape}"
assert disp.shape[1] == 93 and abcd.shape[1] == 6

splits = s1.get_splits(y, s1.RESULTS_DIR / "splits.json")
n_train = float(np.mean([len(tr) for tr, _ in splits]))
n_test = float(np.mean([len(te) for _, te in splits]))
p(f"splits={len(splits)} n_train={n_train:.1f} n_test={n_test:.1f}")

models = s1.make_models()
rf_mk = models["RF"][0]
runs = {"RF": (models["RF"][0], False),
        "XGBoost_balanced": (models["XGBoost"][0], True)}


def run_variant(M, mk, weighted):
    rows = []
    for k, (tr, te) in enumerate(splits):
        sc = StandardScaler().fit(M[tr])
        kw = {"sample_weight": compute_sample_weight("balanced", y[tr])} if weighted else {}
        pred = mk().fit(sc.transform(M[tr]), y[tr], **kw).predict(sc.transform(M[te]))
        rows.append(dict(split=k, **metric_block(y[te], pred)))
    return pd.DataFrame(rows)


# ==========================================================================
# PART 1 - group ablations
# ==========================================================================
def part1():
    variants = {
        "H2": H2,                                                  # control, 250
        "H2_minus_abcd": np.hstack([Bspec, disp]),                 # 244
        "H2_minus_p10": np.hstack([Bspec, abcd, disp[:, 31:]]),    # 219
        "H2_minus_p90": np.hstack([Bspec, abcd, disp[:, :31], disp[:, 62:]]),  # 219
        "H2_minus_iqr": np.hstack([Bspec, abcd, disp[:, :62]]),    # 219
        "only_disp": disp,                                         # 93
        "only_med": np.hstack([Bspec, abcd]),                      # 157 (= H1)
    }
    for k, v in variants.items():
        p(f"variant {k}: {v.shape[1]} cols")
    assert variants["H2_minus_abcd"].shape[1] == 244
    assert variants["only_med"].shape[1] == 157

    PARTIAL.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    fold_frames = {}
    fold_rows = []
    summary_rows = []
    for vname, M in variants.items():
        for mname, (mk, w) in runs.items():
            cache = PARTIAL / f"{vname}__{mname}.csv"
            if cache.exists():
                df = pd.read_csv(cache)
                if len(df) == len(splits):
                    p(f"cached {mname} / {vname}: bacc={df['bacc'].mean():.4f}")
                    fold_frames[(vname, mname)] = df
                    fold_rows.append(df.assign(variant=vname, model=mname))
                    summary_rows.append(dict(
                        variant=vname, model=mname, n_cols=M.shape[1],
                        **{f"{m}_mean": df[m].mean() for m in METRICS},
                        **{f"{m}_std": df[m].std(ddof=1) for m in METRICS}))
                    continue
            df = run_variant(M, mk, w)
            df.to_csv(cache, index=False)
            fold_frames[(vname, mname)] = df
            fold_rows.append(df.assign(variant=vname, model=mname))
            summary_rows.append(dict(
                variant=vname, model=mname, n_cols=M.shape[1],
                **{f"{m}_mean": df[m].mean() for m in METRICS},
                **{f"{m}_std": df[m].std(ddof=1) for m in METRICS}))
            p(f"{mname} / {vname}: bacc={df['bacc'].mean():.4f} "
              f"acc={df['acc'].mean():.4f} f1={df['f1'].mean():.4f} "
              f"({time.time() - t0:.0f}s)")

    folds = (pd.concat(fold_rows, ignore_index=True)
             [["variant", "model", "split", "acc", "bacc", "f1"]]
             .sort_values(["variant", "model", "split"]).reset_index(drop=True))
    folds.round(4).to_csv(s1.RESULTS_DIR / "step15b_folds.csv", index=False)

    summ = pd.DataFrame(summary_rows)
    summ.round(4).to_csv(s1.RESULTS_DIR / "step15b_summary.csv", index=False)

    test_rows = []
    for mname in runs:
        ctrl = fold_frames[(CTRL, mname)]
        for vname in variants:
            if vname == CTRL:
                continue
            for m in METRICS:
                d, t, pv = s1.corrected_ttest(fold_frames[(vname, mname)][m].values,
                                              ctrl[m].values, n_train, n_test)
                test_rows.append(dict(model=mname, variant=vname, metric=m,
                                      new=fold_frames[(vname, mname)][m].mean(),
                                      base=ctrl[m].mean(), delta=d, t=t, p=pv))
    tests = pd.DataFrame(test_rows)
    tests["p_holm"] = multipletests(tests.p, method="holm")[1]
    tests.round(4).to_csv(s1.RESULTS_DIR / "step15b_tests.csv", index=False)
    p(f"tests rows = {len(tests)} (expect 36)")
    assert len(tests) == 36, len(tests)

    ref_path = s1.RESULTS_DIR / "step13_tests_50blocks.csv"
    if ref_path.exists():
        ref = pd.read_csv(ref_path)
        ref = ref[(ref.variant == "H2_trim+disp") & (ref.metric == "bacc")]
        for _, r in ref.iterrows():
            if (CTRL, r.model) in fold_frames:
                mine = fold_frames[(CTRL, r.model)].bacc.mean()
                p(f"cross-check H2 bacc {r.model}: mine={mine:.4f} ref={r.new:.4f}")
    return summ


# ==========================================================================
# PART 2 - group permutation importance (RF + H2)
# ==========================================================================
def part2():
    groups = {"med_snv": (0, 151), "abcd": (151, 157), "p10": (157, 188),
              "p90": (188, 219), "iqr": (219, 250)}
    perm_rows = []
    t0 = time.time()
    for k, (tr, te) in enumerate(splits):
        sc = StandardScaler().fit(H2[tr])
        Ztr, Zte = sc.transform(H2[tr]), sc.transform(H2[te])
        model = rf_mk().fit(Ztr, y[tr])
        bacc_clean = balanced_accuracy_score(y[te], model.predict(Zte))
        rng = np.random.default_rng(s1.SEED + k)
        for g, (a, b) in groups.items():
            Zp = Zte.copy()
            Zp[:, a:b] = Zte[rng.permutation(len(te)), a:b]
            bacc_sh = balanced_accuracy_score(y[te], model.predict(Zp))
            perm_rows.append(dict(group=g, split=k, bacc_clean=bacc_clean,
                                  bacc_shuffled=bacc_sh,
                                  delta_bacc=bacc_clean - bacc_sh))
        if k % 10 == 0:
            p(f"perm importance fold {k} ({time.time() - t0:.0f}s)")

    perm = pd.DataFrame(perm_rows)
    perm.round(4).to_csv(s1.RESULTS_DIR / "step15b_permimportance.csv",
                         index=False)
    perm_sum = (perm.groupby("group")["delta_bacc"]
                .agg(mean="mean", std=lambda s: s.std(ddof=1),
                     frac_positive=lambda s: float((s > 0).mean()),
                     n="count").reset_index()
                .sort_values("mean", ascending=False))
    perm_sum.round(4).to_csv(s1.RESULTS_DIR / "step15b_permimportance_summary.csv",
                             index=False)
    p("permutation importance (delta_bacc = clean - shuffled):")
    p(perm_sum.round(4).to_string(index=False))
    return perm_sum


# ==========================================================================
# PART 3a - patient audit
# ==========================================================================
def collect_audit():
    skin = pd.read_csv(SKIN_CSV, dtype={"Patient_ID": str}).set_index("Patient_ID")
    align = pd.read_csv(ALIGN_CSV, dtype={"patient_id": str}).set_index("patient_id")

    mask_files = {}
    if MASKS.is_dir():
        for f in sorted(os.listdir(MASKS)):
            mask_files.setdefault(f.split("_")[0], []).append(f)

    cube_counts = {}
    if CUBES.is_dir():
        for d in os.listdir(CUBES):
            pth = CUBES / d
            if pth.is_dir():
                cube_counts[d] = sum(1 for f in os.listdir(pth)
                                     if (pth / f).is_file())

    audit_rows = []
    for i, pid in enumerate(ids):
        files = mask_files.get(pid, [])
        area = np.nan
        if files:
            with Image.open(MASKS / files[0]) as img:
                arr = np.asarray(img.convert("L"))
            area = float((arr > 127).sum())
        srow = skin.loc[pid] if pid in skin.index else None
        arow = align.loc[pid] if pid in align.index else None
        audit_rows.append(dict(
            patient_id=pid, **{"class": str(le.classes_[y[i]])},
            mask_area=area, n_masks=len(files),
            n_skin=float(srow["n_skin"]) if srow is not None else np.nan,
            cov=float(srow["cov"]) if srow is not None else np.nan,
            ring_bright=float(srow["ring_bright"]) if srow is not None else np.nan,
            hair_frac=float(srow["hair_frac"]) if srow is not None else np.nan,
            template_corr=float(srow["template_corr"]) if srow is not None else np.nan,
            skin_status=str(srow["status"]) if srow is not None else "",
            n_frames=int(cube_counts.get(pid, -1)),
            has_registered_cube=int(pid in cube_counts),
            ncc_aligned=float(arow["ncc_aligned"]) if arow is not None else np.nan,
            inspection_status=str(arow["inspection_status"]) if arow is not None else "",
        ))
    audit = pd.DataFrame(audit_rows)
    audit.round(4).to_csv(s1.RESULTS_DIR / "patient_audit.csv", index=False,
                          encoding="utf-8")
    p(f"patient_audit rows = {len(audit)} (expect 467)")
    assert len(audit) == 467
    p(f"missing masks: {int(audit.n_masks.eq(0).sum())}, "
      f"two masks: {int(audit.n_masks.eq(2).sum())}, "
      f"no cube: {int(audit.has_registered_cube.eq(0).sum())}, "
      f"mask_area NaN: {int(audit.mask_area.isna().sum())}")
    p(f"skin joined: {int(audit.skin_status.ne('').sum())}, "
      f"align joined: {int(audit.inspection_status.ne('').sum())}")
    return audit


# ==========================================================================
# PART 3b - classifier on technical features only (bias check)
# ==========================================================================
def part3b(audit, skin_status_values, inspection_values):
    status_map = {s: i for i, s in enumerate(sorted(skin_status_values))}
    insp_map = {s: i for i, s in enumerate(sorted(inspection_values))}
    tech = audit.copy()
    tech["skin_status_code"] = tech["skin_status"].map(lambda v: status_map.get(v, np.nan))
    tech["inspection_code"] = tech["inspection_status"].map(lambda v: insp_map.get(v, np.nan))
    TECH_COLS = ["mask_area", "n_masks", "n_skin", "cov", "ring_bright",
                 "hair_frac", "template_corr", "skin_status_code", "n_frames",
                 "has_registered_cube", "ncc_aligned", "inspection_code"]
    T = tech[TECH_COLS].astype(float).values
    p(f"tech matrix {T.shape}, NaN share = {np.isnan(T).mean():.3f}")

    tech_rows = []
    for k, (tr, te) in enumerate(splits):
        imp = SimpleImputer(strategy="median").fit(T[tr])
        Ztr_raw = imp.transform(T[tr])
        sc = StandardScaler().fit(Ztr_raw)
        Ztr = sc.transform(Ztr_raw)
        Zte = sc.transform(imp.transform(T[te]))
        pred = rf_mk().fit(Ztr, y[tr]).predict(Zte)
        tech_rows.append(dict(split=k, **metric_block(y[te], pred)))
    tech_df = pd.DataFrame(tech_rows)
    tech_out = pd.concat([
        tech_df.assign(split=tech_df.split.astype(str)),
        pd.DataFrame([dict(split="mean", **tech_df[list(METRICS)].mean()),
                      dict(split="std", **tech_df[list(METRICS)].std(ddof=1))])],
        ignore_index=True)
    tech_out.round(4).to_csv(s1.RESULTS_DIR / "step15b_tech_clf.csv", index=False)
    p(f"tech-clf: bacc mean={tech_df.bacc.mean():.4f} "
      f"std={tech_df.bacc.std(ddof=1):.4f} chance={CHANCE_BACC}")
    p(f"tech-clf: acc={tech_df.acc.mean():.4f} f1={tech_df.f1.mean():.4f}")
    p("BIAS: " + ("YES - technical features predict the class"
                   if tech_df.bacc.mean() > CHANCE_BACC + 0.03 else
                   "NO - technical features are near chance"))
    return tech_df


# ==========================================================================
# PART 3c - inventory of candidates for return
# ==========================================================================
def part3c(mask_pids):
    all_patients = {}
    if RAW_DS.is_dir():
        for cname in sorted(os.listdir(RAW_DS)):
            cpath = RAW_DS / cname
            if not cpath.is_dir():
                continue
            for d in sorted(os.listdir(cpath)):
                if d != "FINAL_MASKS" and (cpath / d).is_dir():
                    all_patients[d] = cname.split(" - ")[0].strip()
    p(f"raw dataset patient folders = {len(all_patients)} (expect 480)")
    sel = set(ids)
    cands = sorted(set(all_patients) - sel)
    p(f"in sample = {len(sel)}, candidates = {len(cands)} (expect 13)")
    bad_pids = set(os.listdir(BAD_IDS)) if BAD_IDS.is_dir() else set()
    class_dirs = {}
    if RAW_DS.is_dir():
        for cname in sorted(os.listdir(RAW_DS)):
            if (RAW_DS / cname).is_dir():
                class_dirs[cname.split(" - ")[0].strip()] = RAW_DS / cname
    cand_rows = []
    for pid in cands:
        cpath = None
        for cdir in class_dirs.values():
            pp = cdir / pid
            if pp.is_dir():
                cpath = pp
                break
        cand_rows.append(dict(
            patient_id=pid, **{"class": all_patients[pid]},
            has_registered_fft=int(bool(cpath) and (cpath / "registered_fft").is_dir()),
            in_bad_ids=int(pid in bad_pids),
            has_final_mask=int(pid in mask_pids)))
    cands_df = pd.DataFrame(cand_rows)
    cands_df = pd.concat([cands_df,
                          pd.DataFrame([dict(
                              patient_id="SUMMARY",
                              **{"class": f"total={len(all_patients)};"
                                          f"in_sample={len(sel)};"
                                          f"candidates={len(cands)}"},
                              has_registered_fft="", in_bad_ids="",
                              has_final_mask="")])], ignore_index=True)
    cands_df.to_csv(s1.RESULTS_DIR / "step15b_candidates.csv", index=False,
                    encoding="utf-8")
    p(f"candidates csv rows = {len(cands_df)} (13 + summary)")
    for _, r in cands_df.iloc[:len(cands)].iterrows():
        p(f"  cand {r.patient_id} class={r['class']} fft={r.has_registered_fft} "
          f"bad={r.in_bad_ids} mask={r.has_final_mask}")
    assert len(cands) == 13, f"expected 13 candidates, got {len(cands)}"


# ==========================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default="123",
                    help="subset of '1' (ablations), '2' (perm importance), "
                         "'3' (audit/tech/candidates)")
    a = ap.parse_args()
    parts = set(a.parts.strip())

    if "1" in parts:
        part1()
    if "2" in parts:
        part2()
    if "3" in parts:
        audit = collect_audit()
        skin = pd.read_csv(SKIN_CSV, dtype={"Patient_ID": str})
        align = pd.read_csv(ALIGN_CSV, dtype={"patient_id": str})
        part3b(audit, sorted(skin["status"].dropna().unique()),
               sorted(align["inspection_status"].dropna().unique()))
        mask_pids = {f.split("_")[0] for f in os.listdir(MASKS)} \
            if MASKS.is_dir() else set()
        part3c(mask_pids)
    p("DONE: outputs in " + str(s1.RESULTS_DIR))


if __name__ == "__main__":
    main()
