import numpy as np, pandas as pd, step1_protocol as s1
OUT = s1.RESULTS_DIR.parent / "pixels"
r = pd.read_csv(OUT / "extract_report.csv", dtype={"id": str})
print(r[r.status != "ok"])
print(r[r.n_masks > 1][["id", "n_pixels", "n_masks"]])
F = pd.read_csv(s1.FEATURES_DIR / s1.DATASETS["Med+ABCD"], sep=s1.CSV_SEP)
F["Patient_ID"] = F["Patient_ID"].astype(str)
F = F.drop_duplicates("Patient_ID").set_index("Patient_ID")
wc = [c for c in F.columns if c.startswith("wl_")]
ok = r[r.status == "ok"].id
print("нет в таблице признаков:", sorted(set(ok) - set(F.index)))
print("нет в пикселях:", sorted(set(F.index) - set(ok)))
rows = []
for pid in ok:
    med = np.load(OUT / f"{pid}.npz")["median"]
    c = np.corrcoef(med, F.loc[pid, wc].astype(float).values)[0, 1] if pid in F.index else np.nan
    rows.append(dict(id=pid, corr=c, level=med.mean(), minband=med.min()))
o = pd.DataFrame(rows)
print(o[o["corr"] < 0.999].merge(r[["id", "n_pixels", "n_masks"]], on="id"))
print(o.level.describe())