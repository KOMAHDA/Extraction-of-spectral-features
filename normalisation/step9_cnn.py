import argparse, time
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score
from statsmodels.stats.multitest import multipletests
import step1_protocol as s1

ap = argparse.ArgumentParser()
ap.add_argument("--group", type=int, default=5)
ap.add_argument("--epochs", type=int, default=30)
ap.add_argument("--wpow", type=float, default=1.0)
ap.add_argument("--ls", type=float, default=0.1)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--select", choices=["val", "last"], default="val")
ap.add_argument("--seeds", type=int, default=1)
ap.add_argument("--blocks", default="15:30")
ap.add_argument("--test", action="store_true")
ap.add_argument("--aug", choices=["roll", "edge"], default="roll")
a = ap.parse_args()
b0, b1 = map(int, a.blocks.split(":"))
N_PER_EPOCH, N_TEST, N_VAL, POOL, BS, SEED = 20, 100, 30, 2000, 256, s1.SEED
TAG = f"G{a.group}_E{a.epochs}_w{a.wpow}_ls{a.ls}_lr{a.lr}_{a.select}_s{a.seeds}_b{b0}-{b1}"
if a.aug == "edge": TAG += "_edge"
dev = "cuda" if torch.cuda.is_available() else "cpu"
print("конфигурация:", TAG, "| устройство:", dev)

def snv(S): return (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-12)

ids, X, y, le = s1.load_all()
K = len(le.classes_)
PIX = s1.RESULTS_DIR.parent / "pixels"
splits = s1.get_splits(y, s1.RESULTS_DIR / "splits.json")[b0:b1]
n_train = np.mean([len(t) for t, _ in splits]); n_test = np.mean([len(e) for _, e in splits])
pool_rng = np.random.default_rng(SEED)
P = []
for pid in ids:
    s = np.load(PIX / f"{pid}.npz")["spectra"]
    if len(s) > POOL: s = s[pool_rng.choice(len(s), POOL, replace=False)]
    P.append(s)

def sample(idx, n, rng):
    out = []
    for i in idx:
        pool = P[i]
        if a.group == 1: e = pool[rng.choice(len(pool), n, replace=len(pool) < n)]
        else: e = pool[rng.integers(0, len(pool), (n, a.group))].mean(1)
        out.append(e)
    return snv(np.vstack(out)).astype(np.float32)

def augment(x):
    B, Ln = x.shape
    x = x + 0.05 * torch.randn_like(x)
    t = torch.linspace(-1, 1, Ln, device=x.device)
    x = x + 0.15 * torch.randn(B, 1, device=x.device) * t
    if a.aug == "roll":
        return torch.roll(x, int(np.random.randint(-2, 3)), dims=1)
    sh = torch.randint(-2, 3, (B,), device=x.device)
    idx = (torch.arange(Ln, device=x.device)[None, :] - sh[:, None]).clamp(0, Ln - 1)
    return torch.gather(x, 1, idx)

class Net(nn.Module):
    def __init__(self, K):
        super().__init__()
        def blk(i, o, k, pool=True):
            l = [nn.Conv1d(i, o, k, padding=k // 2), nn.BatchNorm1d(o), nn.GELU()]
            return nn.Sequential(*(l + ([nn.MaxPool1d(2)] if pool else [])))
        self.f = nn.Sequential(blk(1, 16, 7), blk(16, 32, 5), blk(32, 64, 3, False),
                               nn.AdaptiveAvgPool1d(4), nn.Flatten())
        self.h = nn.Sequential(nn.Dropout(0.3), nn.Linear(256, 64), nn.GELU(),
                               nn.Dropout(0.3), nn.Linear(64, K))
    def forward(self, x): return self.h(self.f(x.unsqueeze(1)))

@torch.no_grad()
def predict(model, idx, n, rng):
    model.eval()
    Xs = torch.from_numpy(sample(idx, n, rng)); pr = []
    for j in range(0, len(Xs), 1024):
        pr.append(F.softmax(model(Xs[j:j + 1024].to(dev)), 1).cpu().numpy())
    return np.vstack(pr).reshape(len(idx), n, K).mean(1)

def train_one(trn, val, seed, rng):
    torch.manual_seed(seed); np.random.seed(seed)
    cnt = np.bincount(y[trn], minlength=K)
    wc = (1.0 / np.maximum(cnt, 1)) ** a.wpow
    wc = wc / wc[y[trn]].mean()
    w = torch.tensor(wc, dtype=torch.float32, device=dev)
    model = Net(K).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    best_v, best_state = -1, None
    for ep in range(a.epochs):
        model.train()
        Xtr = torch.from_numpy(sample(trn, N_PER_EPOCH, rng))
        ytr = torch.from_numpy(np.repeat(y[trn], N_PER_EPOCH))
        perm = torch.randperm(len(Xtr))
        for j in range(0, len(perm), BS):
            bi = perm[j:j + BS]
            xb, yb = augment(Xtr[bi].to(dev)), ytr[bi].to(dev)
            loss = F.cross_entropy(model(xb), yb, weight=w, label_smoothing=a.ls)
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        if a.select == "val":
            vb = balanced_accuracy_score(y[val], predict(model, val, N_VAL, rng).argmax(1))
            if vb > best_v:
                best_v = vb; best_state = {kk: v.detach().clone() for kk, v in model.state_dict().items()}
    if a.select == "val": model.load_state_dict(best_state)
    return model

rows, allp = [], []
for k, (tr, te) in enumerate(splits):
    t0 = time.time(); g = b0 + k
    rng = np.random.default_rng(SEED + g)
    if a.select == "val":
        i1, i2 = next(StratifiedShuffleSplit(1, test_size=0.15, random_state=SEED + g).split(tr, y[tr]))
        trn, val = tr[i1], tr[i2]
    else:
        trn, val = tr, None
    pr = np.zeros((len(te), K))
    for sd in range(a.seeds):
        pr += predict(train_one(trn, val, SEED + g * 100 + sd, rng), te, N_TEST, rng)
    pred = pr.argmax(1)
    rows.append(dict(split=g, acc=accuracy_score(y[te], pred), bacc=balanced_accuracy_score(y[te], pred),
                     f1macro=f1_score(y[te], pred, average="macro", zero_division=0)))
    allp.append(pd.DataFrame({"true": y[te], "pred": pred}))
    print(f"блок {g}: bacc {rows[-1]['bacc']:.3f}, {time.time() - t0:.0f} c")

df = pd.DataFrame(rows); df.to_csv(s1.RESULTS_DIR / f"step9b_{TAG}_folds.csv", index=False)
print("\nCNN:", df[["acc", "bacc", "f1macro"]].mean().round(4).to_dict())
d = pd.concat(allp)
rep = pd.DataFrame({"n": np.bincount(y, minlength=K),
    "recall": recall_score(d.true, d.pred, labels=range(K), average=None, zero_division=0)},
    index=le.classes_).round(3)
rep.to_csv(s1.RESULTS_DIR / f"step9b_{TAG}_per_class.csv"); print(rep.T.to_string())

refs, res = {}, []
for m in ("SVM", "RF", "XGBoost"):
    r = pd.read_csv(s1.RESULTS_DIR / f"per_split_SNV_ABCD_{m}.csv").sort_values("split").iloc[b0:b1]
    refs[m] = r
    print(f"эталон {m} SNV+ABCD (те же блоки):", r[["acc", "bacc", "f1macro"]].mean().round(4).to_dict())
if a.test:
    for m, r in refs.items():
        for met in ("acc", "bacc", "f1macro"):
            dl, t, p = s1.corrected_ttest(df[met].values, r[met].values, n_train, n_test)
            res.append(dict(reference=m, metric=met, cnn=df[met].mean(), ref=r[met].mean(), delta=dl, t=t, p=p))
    res = pd.DataFrame(res); res["p_holm"] = multipletests(res.p, method="holm")[1]
    res.round(4).to_csv(s1.RESULTS_DIR / f"step9b_{TAG}_tests.csv", index=False)
    print(res.round(4).to_string(index=False))