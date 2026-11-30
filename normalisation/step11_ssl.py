import argparse, time
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from scipy import stats
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score
from statsmodels.stats.multitest import multipletests
import step1_protocol as s1

ap = argparse.ArgumentParser()
ap.add_argument("--group", type=int, default=5)
ap.add_argument("--bag", type=int, default=32)
ap.add_argument("--epochs", type=int, default=30)
ap.add_argument("--reps", type=int, default=4)
ap.add_argument("--wpow", type=float, default=0.5)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--seeds", type=int, default=1)
ap.add_argument("--blocks", default="15:30")
ap.add_argument("--pre_steps", type=int, default=0)
ap.add_argument("--pre_bs", type=int, default=256)
ap.add_argument("--temp", type=float, default=0.2)
ap.add_argument("--freeze", action="store_true")
ap.add_argument("--vs", default="")
ap.add_argument("--test", action="store_true")
a = ap.parse_args()
b0, b1 = map(int, a.blocks.split(":"))
M, PB, POOL, SEED = a.bag, 16, 2000, s1.SEED
TAG = f"ssl_pre{a.pre_steps}{'_frozen' if a.freeze else ''}_G{a.group}_s{a.seeds}_b{b0}-{b1}"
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

def augment(x, mask=False):
    B, Ln = x.shape
    x = x + 0.05 * torch.randn_like(x)
    t = torch.linspace(-1, 1, Ln, device=x.device)
    x = x + 0.15 * torch.randn(B, 1, device=x.device) * t
    sh = torch.randint(-2, 3, (B,), device=x.device)
    idx = (torch.arange(Ln, device=x.device)[None, :] - sh[:, None]).clamp(0, Ln - 1)
    x = torch.gather(x, 1, idx)
    if mask:
        w = torch.randint(10, 31, (B, 1), device=x.device)
        st = (torch.rand(B, 1, device=x.device) * (Ln - w)).long()
        ar = torch.arange(Ln, device=x.device)[None, :]
        x = x.masked_fill((ar >= st) & (ar < st + w), 0.0)
    return x

class MIL(nn.Module):
    def __init__(self, K):
        super().__init__()
        def blk(i, o, k, p=True):
            l = [nn.Conv1d(i, o, k, padding=k // 2), nn.BatchNorm1d(o), nn.GELU()]
            return nn.Sequential(*(l + ([nn.MaxPool1d(2)] if p else [])))
        self.enc = nn.Sequential(blk(1, 16, 7), blk(16, 32, 5), blk(32, 64, 3, False),
                                 nn.AdaptiveAvgPool1d(4), nn.Flatten())
        self.proj = nn.Sequential(nn.Linear(256, 64), nn.GELU(), nn.Dropout(0.3))
        self.att = nn.Sequential(nn.Linear(64, 32), nn.Tanh(), nn.Linear(32, 1))
        self.cls = nn.Sequential(nn.Dropout(0.3), nn.Linear(64, K))
    def embed(self, x): return self.proj(self.enc(x.unsqueeze(1)))
    def forward(self, x):
        B, m, L = x.shape
        h = self.embed(x.reshape(B * m, L)).reshape(B, m, -1)
        return self.cls((F.softmax(self.att(h), 1) * h).sum(1))

def ntxent(z1, z2, T):
    z = F.normalize(torch.cat([z1, z2]), dim=1); n = len(z1)
    sim = z @ z.T / T
    sim.fill_diagonal_(-1e9)
    tgt = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)]).to(z.device)
    return F.cross_entropy(sim, tgt)

def pretrain(model, pats, rng):
    head = nn.Sequential(nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 32)).to(dev)
    params = list(model.enc.parameters()) + list(model.proj.parameters()) + list(head.parameters())
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.pre_steps)
    model.train()
    for step in range(a.pre_steps):
        pb = rng.choice(pats, min(a.pre_bs, len(pats)), replace=False)
        x = torch.from_numpy(sample(pb, 1, rng)).to(dev)
        z1 = head(model.embed(augment(x, True))); z2 = head(model.embed(augment(x, True)))
        loss = ntxent(z1, z2, a.temp)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if step % 200 == 0: print(f"    предобучение шаг {step}: loss {loss.item():.3f}", flush=True)

@torch.no_grad()
def predict(model, idx, rng, nbags=4):
    model.eval(); out = np.zeros((len(idx), K))
    for _ in range(nbags):
        for j in range(0, len(idx), 64):
            pb = idx[j:j + 64]
            x = torch.from_numpy(sample(pb, M, rng)).to(dev).reshape(len(pb), M, -1)
            out[j:j + len(pb)] += F.softmax(model(x), 1).cpu().numpy()
    return out / nbags

def train_one(tr, trn, val, seed, rng):
    torch.manual_seed(seed); np.random.seed(seed)
    model = MIL(K).to(dev)
    if a.pre_steps > 0: pretrain(model, tr, rng)
    if a.freeze and a.pre_steps == 0:
        model.train()
        with torch.no_grad():
            for _ in range(50):
                pb = rng.choice(tr, min(256, len(tr)), replace=False)
                model.embed(augment(torch.from_numpy(sample(pb, 1, rng)).to(dev)))
    if a.freeze:
        for p in list(model.enc.parameters()) + list(model.proj.parameters()): p.requires_grad = False
    cnt = np.bincount(y[trn], minlength=K)
    wc = (1.0 / np.maximum(cnt, 1)) ** a.wpow; wc = wc / wc[y[trn]].mean()
    w = torch.tensor(wc, dtype=torch.float32, device=dev)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    best_v, best_state = -1, None
    for ep in range(a.epochs):
        model.train()
        if a.freeze: model.enc.eval(); model.proj.eval()
        for _ in range(a.reps):
            order = rng.permutation(trn)
            for j in range(0, len(order), PB):
                pb = order[j:j + PB]
                xb = augment(torch.from_numpy(sample(pb, M, rng)).to(dev)).reshape(len(pb), M, -1)
                yb = torch.from_numpy(y[pb]).to(dev)
                loss = F.cross_entropy(model(xb), yb, weight=w)
                opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        vb = balanced_accuracy_score(y[val], predict(model, val, rng, 2).argmax(1))
        if vb > best_v:
            best_v = vb; best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model

rows, allp = [], []
for k, (tr, te) in enumerate(splits):
    t0 = time.time(); g = b0 + k
    rng = np.random.default_rng(SEED + g)
    i1, i2 = next(StratifiedShuffleSplit(1, test_size=0.15, random_state=SEED + g).split(tr, y[tr]))
    trn, val = tr[i1], tr[i2]
    pr = np.zeros((len(te), K))
    for sd in range(a.seeds):
        pr += predict(train_one(tr, trn, val, SEED + g * 100 + sd, rng), te, rng)
    pred = pr.argmax(1)
    rows.append(dict(split=g, acc=accuracy_score(y[te], pred), bacc=balanced_accuracy_score(y[te], pred),
                     f1macro=f1_score(y[te], pred, average="macro", zero_division=0)))
    allp.append(pd.DataFrame({"true": y[te], "pred": pred}))
    print(f"блок {g}: bacc {rows[-1]['bacc']:.3f}, {time.time() - t0:.0f} c", flush=True)

df = pd.DataFrame(rows); df.to_csv(s1.RESULTS_DIR / f"step11_{TAG}_folds.csv", index=False)
print("\nSSL:", df[["acc", "bacc", "f1macro"]].mean().round(4).to_dict())
d = pd.concat(allp)
rep = pd.DataFrame({"n": np.bincount(y, minlength=K),
    "recall": recall_score(d.true, d.pred, labels=range(K), average=None, zero_division=0)},
    index=le.classes_).round(3)
rep.to_csv(s1.RESULTS_DIR / f"step11_{TAG}_per_class.csv"); print(rep.T.to_string())

mets = ("acc", "bacc", "f1macro")
if a.vs:
    c = pd.read_csv(a.vs).sort_values("split").reset_index(drop=True)
    r = []
    for met in mets:
        dl, t, p = s1.corrected_ttest(df[met].values, c[met].values, n_train, n_test)
        r.append(dict(metric=met, ssl=df[met].mean(), control=c[met].mean(), delta=dl, t=t, p=p))
    r = pd.DataFrame(r); r["p_holm"] = multipletests(r.p, method="holm")[1]
    print("\nсравнение с контролем (семейство 3 теста):"); print(r.round(4).to_string(index=False))
    r.round(4).to_csv(s1.RESULTS_DIR / f"step11_{TAG}_vs_control.csv", index=False)

refs, res = {}, []
for m in ("SVM", "RF", "XGBoost"):
    rr = pd.read_csv(s1.RESULTS_DIR / f"per_split_SNV_ABCD_{m}.csv").sort_values("split").iloc[b0:b1]
    refs[m] = rr
    print(f"эталон {m} SNV+ABCD:", rr[list(mets)].mean().round(4).to_dict())
if a.test:
    for m, rr in refs.items():
        for met in mets:
            dl, t, p = s1.corrected_ttest(df[met].values, rr[met].values, n_train, n_test)
            res.append(dict(reference=m, metric=met, ssl=df[met].mean(), ref=rr[met].mean(), delta=dl, t=t, p=p))
    res = pd.DataFrame(res); res["p_holm"] = multipletests(res.p, method="holm")[1]
    res.round(4).to_csv(s1.RESULTS_DIR / f"step11_{TAG}_tests.csv", index=False)
    print(res.round(4).to_string(index=False))