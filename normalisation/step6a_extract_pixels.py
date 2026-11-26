"""
Шаг 6a (v2). Пиксельные спектры очагов по маскам.
- маска: порог >127, заполнение внутренних дыр, выбор первой по алфавиту при нескольких масках
- поиск tif по длине волны в имени (.tif/.tiff)
- сохраняются спектры, координаты, медиана заполненной маски
"""
import re
import numpy as np, pandas as pd
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
from scipy.ndimage import binary_closing, binary_fill_holes
import step1_protocol as s1

try:
    import tifffile
    def read_tif(p): return tifffile.imread(str(p))
except ImportError:
    def read_tif(p): return np.array(Image.open(p))

ROOT = Path(r"D:\Projects\Целый датасет (Разложенный)")
CUBES, MASKS = ROOT / "registered_cubes", ROOT / "FINAL_MASKS_ALL"
OUT = s1.RESULTS_DIR.parent / "pixels"; OUT.mkdir(exist_ok=True)

MAX_PIX = 5000            # максимум пикселей на пациента в npz (n_total хранится отдельно)
FILL_HOLES = True         # заполнять тёмные пятна внутри границы
CLOSE_ITER = 0            # >0: сначала замкнуть небольшие разрывы границы (2-3), по умолчанию выкл.
SUSPICIOUS_FRAC = 0.2     # доля кадра, выше которой маска помечается подозрительной
WL_RE = re.compile(r"(\d+(?:\.\d+)?)_nm")

ids = [l.strip() for l in open(s1.RESULTS_DIR / "patient_ids.csv", encoding="utf-8") if l.strip()]
mask_files = {}
for f in MASKS.glob("*.png"):
    m = re.match(r"(\d+)", f.name)
    if m: mask_files.setdefault(m.group(1), []).append(f)

MED = {}

def band_files(folder):
    if not folder.exists(): return []
    fs = [f for f in folder.iterdir()
          if f.suffix.lower() in (".tif", ".tiff") and WL_RE.search(f.name)]
    return sorted(fs, key=lambda f: float(WL_RE.search(f.name).group(1)))

def refine(mask):
    m = mask.copy()
    if CLOSE_ITER > 0: m = binary_closing(m, iterations=CLOSE_ITER)
    if FILL_HOLES: m = binary_fill_holes(m)
    return m | mask

def process(pid):
    files = band_files(CUBES / pid)
    if not files: return dict(id=pid, status="нет tif")
    mf = sorted(mask_files.get(pid, []))
    if not mf: return dict(id=pid, status="нет маски")
    mask0 = np.array(Image.open(mf[0]).convert("L")) > 127
    mask = refine(mask0)
    with ThreadPoolExecutor(8) as ex: bands = list(ex.map(read_tif, files))
    if bands[0].ndim != 2 or bands[0].shape != mask.shape:
        return dict(id=pid, status=f"размеры: tif {bands[0].shape}, маска {mask.shape}")
    ys, xs = np.nonzero(mask)
    spec = np.stack([b[ys, xs] for b in bands], axis=1).astype(np.float32)
    coords = np.stack([ys, xs], 1)
    wl = np.array([float(WL_RE.search(f.name).group(1)) for f in files])
    n, n0 = len(spec), int(mask0.sum())
    med = np.median(spec, axis=0); MED[pid] = med
    if n > MAX_PIX:
        idx = np.random.default_rng(int(pid) % (2**32)).choice(n, MAX_PIX, replace=False)
        sub, cs = spec[idx], coords[idx]
    else:
        sub, cs = spec, coords
    np.savez_compressed(OUT / f"{pid}.npz", spectra=sub, coords=cs, wl=wl,
                        n_total=n, n_orig=n0, median=med, mask_file=mf[0].name)
    frac = n / mask.size
    return dict(id=pid, status="ok", n_pixels=n, n_orig=n0, n_added=n - n0,
                frac_added=(n - n0) / max(n0, 1), mask_frac=frac,
                suspicious=frac > SUSPICIOUS_FRAC, n_bands=len(files), n_masks=len(mf),
                dtype=str(bands[0].dtype), wl_min=wl[0], wl_max=wl[-1], mask_file=mf[0].name)

res = []
for i, pid in enumerate(ids):
    res.append(process(pid))
    if i % 20 == 0: print(i, "из", len(ids), res[-1]["status"], pid)
r = pd.DataFrame(res); r.to_csv(OUT / "extract_report.csv", index=False)
ok = r[r.status == "ok"].copy()

print(r.status.value_counts())
print(r[r.status != "ok"][["id", "status"]])
print(ok.n_pixels.describe())
print("каналов:", ok.n_bands.unique(), "| диапазон:", ok.wl_min.min(), ok.wl_max.max())
print("несколько масок:", ok[ok.n_masks > 1][["id", "mask_file"]].to_string(index=False))
print("подозрительно большие маски:", ok[ok.suspicious][["id", "n_pixels", "mask_frac"]].to_string(index=False))
print("очагов < 200 пикселей:", int((ok.n_pixels < 200).sum()))
print("маски с заполнением:", int((ok.n_added > 0).sum()), "из", len(ok))
print(ok[ok.n_added > 0].sort_values("frac_added", ascending=False)
      .head(15)[["id", "n_orig", "n_added", "frac_added"]].round(3).to_string(index=False))

F = pd.read_csv(s1.FEATURES_DIR / s1.DATASETS["Med+ABCD"], sep=s1.CSV_SEP)
F["Patient_ID"] = F["Patient_ID"].astype(str)
F = F.drop_duplicates("Patient_ID").set_index("Patient_ID")
wcols = [c for c in F.columns if c.startswith("wl_")]
rows = []
for pid in ok.id:
    if pid in F.index and len(MED[pid]) == len(wcols):
        rows.append(dict(id=pid, corr=np.corrcoef(MED[pid], F.loc[pid, wcols].astype(float).values)[0, 1]))
c = pd.DataFrame(rows).merge(ok[["id", "n_added", "frac_added", "n_pixels"]], on="id")
print("корреляция с таблицей признаков:\n", c["corr"].describe())
print("корр. < 0.999 БЕЗ заполнения (нужно разобраться):")
print(c[(c["corr"] < 0.999) & (c.n_added == 0)].round(4).to_string(index=False))
print("корр. < 0.999 С заполнением (ожидаемо):", int(((c["corr"] < 0.999) & (c.n_added > 0)).sum()))

cols = wcols if len(wcols) == len(next(iter(MED.values()))) else [f"wl_{w:.0f}" for w in np.arange(450, 752, 2)]
pd.DataFrame({pid: m for pid, m in MED.items()}, index=cols).T.rename_axis("Patient_ID") \
  .to_csv(OUT / "medians_filled.csv")
print("готово:", OUT)