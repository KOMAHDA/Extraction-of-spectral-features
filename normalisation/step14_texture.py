import argparse, re, time
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image
from scipy.ndimage import distance_transform_edt
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from statsmodels.stats.multitest import multipletests
import step1_protocol as s1

ap = argparse.ArgumentParser()
ap.add_argument("--blocks", default="0:25")
ap.add_argument("--masks", default=r"D:\Projects\Целый датасет (Разложенный)\FINAL_MASKS_ALL")
ap.add_argument("--cubes", default=r"D:\Projects\Целый датасет (Разложенный)\registered_cubes")
a = ap.parse_args()
b0, b1 = map(int, a.blocks.split(":"))
TARGET_WL = [480.0, 550.0, 600.0, 660.0, 730.0]
EPS = 1e-6

def snv(S): return (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-12)

def glcm_masked(img, mask, levels=16, dists=(1, 3)):
    vals = img[mask]
    lo, hi = np.percentile(vals, [2, 98])
    if hi - lo < EPS:
        return [0.0] * (4 * len(dists))
    q = np.clip(((img - lo) / (hi - lo) * (levels - 1)).astype(np.int32), 0, levels - 1)
    i_idx, j_idx = np.indices((levels, levels))
    out = []
    for d in dists:
        shifts = [(0, d), (d, 0), (d, d), (d, -d)]
        C = np.zeros((levels, levels), dtype=np.float64)
        for dy, dx in shifts:
            y0, y1 = max(0, -dy), q.shape[0] - max(0, dy)
            x0, x1 = max(0, -dx), q.shape[1] - max(0, dx)
            m = mask[y0:y1, x0:x1] & mask[y0+dy:y1+dy, x0+dx:x1+dx]
            if not np.any(m): continue
            a1 = q[y0:y1, x0:x1][m]; a2 = q[y0+dy:y1+dy, x0+dx:x1+dx][m]
            idx = a1 * levels + a2
            C += np.bincount(idx, minlength=levels*levels).reshape(levels, levels)
        C = C + C.T
        s = C.sum()
        if s < 1:
            out += [0.0, 0.0, 0.0, 0.0]; continue
        P = C / s
        contrast = np.sum(P * (i_idx - j_idx) ** 2)
        homog = np.sum(P / (1.0 + np.abs(i_idx - j_idx)))
        energy = np.sqrt(np.sum(P ** 2))
        mu = np.sum(i_idx * P)
        sig = np.sqrt(np.sum(P * (i_idx - mu) ** 2)) + EPS
        corr = np.sum(P * (i_idx - mu) * (j_idx - mu)) / (sig ** 2)
        out += [contrast, homog, energy, corr]
    return out

def spatial_feats(img, mask, dist_map):
    vals = img[mask]
    med = np.median(vals); denom = max(abs(med), EPS)
    d_med = np.median(dist_map[mask])
    c_vals = img[mask & (dist_map >= d_med)]
    b_vals = img[mask & (dist_map < d_med)]
    if len(c_vals) < 5 or len(b_vals) < 5:
        diff_cb, iqr_ratio = 0.0, 1.0
    else:
        diff_cb = (np.median(c_vals) - np.median(b_vals)) / denom
        iqr_c = np.subtract(*np.percentile(c_vals, [75, 25]))
        iqr_b = np.subtract(*np.percentile(b_vals, [75, 25]))
        iqr_ratio = (iqr_b + EPS) / (iqr_c + EPS)
    gx = np.abs(img[:, 1:] - img[:, :-1]); mx = mask[:, 1:] & mask[:, :-1]
    gy = np.abs(img[1:, :] - img[:-1, :]); my = mask[1:, :] & mask[:-1, :]
    g_mean = (gx[mx].mean() + gy[my].mean()) / (2.0 * denom) if (mx.any() and my.any()) else 0.0
    return [diff_cb, iqr_ratio, g_mean]

ids, X, y, le = s1.load_all()
hdr = pd.read_csv(s1.FEATURES_DIR / s1.DATASETS["Med+ABCD"], sep=s1.CSV_SEP, nrows=0).columns
n_spec = sum(c.startswith("wl_") for c in hdr)
abcd = X["Med+ABCD"][:, n_spec:]
z13 = np.load(s1.RESULTS_DIR / "step13_features.npz")
H2 = np.hstack([snv(z13["tmed"]), abcd, z13["disp"]])

cache = s1.RESULTS_DIR / "step14_texture.npz"
if cache.exists():
    z14 = np.load(cache); F_glcm, F_spat = z14["glcm"], z14["spat"]
    print("текстурные признаки загружены из кэша")
else:
    mdir, cdir = Path(a.masks), Path(a.cubes)
    mask_map = {}
    for p in mdir.glob("*.png"):
        pid_key = p.stem.split("_")[0]
        mask_map.setdefault(pid_key, p)
    F_glcm, F_spat, missing = [], [], 0
    for i, pid in enumerate(ids):
        spid = str(pid)
        mp = mask_map.get(spid)
        pdir = cdir / spid
        if mp is None or not pdir.is_dir():
            missing += 1
            F_glcm.append([np.nan] * (8 * len(TARGET_WL)))
            F_spat.append([np.nan] * (3 * len(TARGET_WL)))
            continue
        tifs = []
        for f in pdir.glob("*.tif"):
            m_wl = re.search(r"_(\d+(?:\.\d+)?)_nm", f.name)
            if m_wl: tifs.append((float(m_wl.group(1)), f))
        if not tifs:
            missing += 1
            F_glcm.append([np.nan] * (8 * len(TARGET_WL)))
            F_spat.append([np.nan] * (3 * len(TARGET_WL)))
            continue
        mask_full = np.array(Image.open(mp).convert("L")) > 127
        ys, xs = np.where(mask_full)
        if len(ys) < 20:
            missing += 1
            F_glcm.append([np.nan] * (8 * len(TARGET_WL)))
            F_spat.append([np.nan] * (3 * len(TARGET_WL)))
            continue
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        mask_crop = mask_full[y0:y1, x0:x1]
        dmap = distance_transform_edt(mask_crop)
        row_g, row_s = [], []
        for twl in TARGET_WL:
            _, tf = min(tifs, key=lambda kv: abs(kv[0] - twl))
            im = np.array(Image.open(tf), dtype=np.float64)
            if im.shape != mask_full.shape:
                im = np.array(Image.open(tf).resize((mask_full.shape[1], mask_full.shape[0])), dtype=np.float64)
            crop = im[y0:y1, x0:x1]
            row_g += glcm_masked(crop, mask_crop)
            row_s += spatial_feats(crop, mask_crop, dmap)
        F_glcm.append(row_g); F_spat.append(row_s)
        if i % 50 == 0: print(f"обработано: {i}/{len(ids)} (пропусков: {missing})", flush=True)
    F_glcm, F_spat = np.array(F_glcm, dtype=np.float64), np.array(F_spat, dtype=np.float64)
    print(f"готово: всего {len(ids)}, пропусков {missing}")
    np.savez(cache, glcm=F_glcm, spat=F_spat)

variants = {
    "H5_h2+glcm": np.hstack([H2, F_glcm]),
    "H6_h2+spat": np.hstack([H2, F_spat]),
    "H7_h2+all_tex": np.hstack([H2, F_glcm, F_spat]),
}
splits = s1.get_splits(y, s1.RESULTS_DIR / "splits.json")
n_train = np.mean([len(t) for t, _ in splits]); n_test = np.mean([len(e) for _, e in splits])
models = s1.make_models()
runs = {"SVM": (models["SVM"][0], False), "RF": (models["RF"][0], False),
        "XGBoost_balanced": (models["XGBoost"][0], True)}
mets = ("acc", "bacc", "f1macro")

def run(M, mk, w):
    rows = []
    for k in range(b0, b1):
        tr, te = splits[k]
        imp = SimpleImputer(strategy="median").fit(M[tr])
        sc = StandardScaler().fit(imp.transform(M[tr]))
        Xtr, Xte = sc.transform(imp.transform(M[tr])), sc.transform(imp.transform(M[te]))
        kw = {"sample_weight": compute_sample_weight("balanced", y[tr])} if w else {}
        pred = mk().fit(Xtr, y[tr], **kw).predict(Xte)
        rows.append(dict(split=k, acc=accuracy_score(y[te], pred), bacc=balanced_accuracy_score(y[te], pred),
                         f1macro=f1_score(y[te], pred, average="macro", zero_division=0)))
    return pd.DataFrame(rows)

res, summ = [], []
for mname, (mk, w) in runs.items():
    base = pd.read_csv(s1.RESULTS_DIR / f"step13_H2_trim+disp_{mname}_b{b0}-{b1}.csv").sort_values("split")
    summ.append(dict(model=mname, variant="BASE_H2", **base[list(mets)].mean().round(4).to_dict()))
    for vname, M in variants.items():
        t0 = time.time()
        df = run(M, mk, w)
        df.to_csv(s1.RESULTS_DIR / f"step14_{vname}_{mname}_b{b0}-{b1}.csv", index=False)
        summ.append(dict(model=mname, variant=vname, **df[list(mets)].mean().round(4).to_dict()))
        for met in mets:
            dl, t, p = s1.corrected_ttest(df[met].values, base[met].values, n_train, n_test)
            res.append(dict(model=mname, variant=vname, metric=met, new=df[met].mean(), base=base[met].mean(), delta=dl, p=p))
        print(f"{mname} / {vname}: {df[list(mets)].mean().round(4).to_dict()} ({time.time()-t0:.0f} c)", flush=True)

pd.DataFrame(summ).to_csv(s1.RESULTS_DIR / f"step14_summary_b{b0}-{b1}.csv", index=False)
print("\n" + pd.DataFrame(summ).to_string(index=False))
res = pd.DataFrame(res); res["p_holm"] = multipletests(res.p, method="holm")[1]
res.round(4).to_csv(s1.RESULTS_DIR / f"step14_tests_b{b0}-{b1}.csv", index=False)
print("\n(семейство: 3 варианта × 3 модели × 3 метрики = 27 тестов)")
print(res.round(4).to_string(index=False))