"""
Шаг 2. Влияние нормировки спектра (SNV, сумма, SNV + уровень)
на тех же разбиениях, что и в шаге 1.
Запуск:  python step2_normalizations.py
"""
import numpy as np
import pandas as pd

import step1_protocol as s1

BASE = "Med+ABCD"


def add_variants(X):
    n_spec = X[BASE].shape[1] - len(s1.ABCD_COLS)
    S, M = X[BASE][:, :n_spec], X[BASE][:, n_spec:]
    mu = S.mean(axis=1, keepdims=True)
    sd = S.std(axis=1, keepdims=True)
    sd[sd == 0] = 1.0
    snv = (S - mu) / sd
    tot = np.maximum(S.sum(axis=1, keepdims=True), 1e-9)
    return {
        "Med+ABCD": X[BASE],
        "SNV+ABCD": np.hstack([snv, M]),
        "SNV+level+ABCD": np.hstack([snv, mu, sd, M]),
        "Sum+ABCD": np.hstack([S / tot, M]),
    }


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (len(p) - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


def main():
    out = s1.RESULTS_DIR
    out.mkdir(parents=True, exist_ok=True)
    ids, X, y, le = s1.load_all()
    V = add_variants(X)

    splits = s1.get_splits(y, out / "splits.json")
    n_train = np.mean([len(tr) for tr, _ in splits])
    n_test = np.mean([len(te) for _, te in splits])
    print(f"Пациентов: {len(y)}, разбиений: {len(splits)}")

    models = s1.make_models()
    per, rows = {}, []
    for (vn, Xv), (mn, (mk, w)) in [(a, b) for a in V.items() for b in models.items()]:
        print(f"Считаю {vn} / {mn} ({Xv.shape[1]} признаков) ...")
        df = s1.run_one(Xv, y, mk, w, splits)
        df.to_csv(out / f"step2_{vn}_{mn}.csv".replace("+", "_"), index=False)
        per[(vn, mn)] = df
        rows.append({"variant": vn, "model": mn,
                     **{f"{m}_mean": df[m].mean() for m in ("acc", "bacc", "f1macro")},
                     **{f"{m}_std": df[m].std(ddof=1) for m in ("acc", "bacc", "f1macro")}})
    summ = pd.DataFrame(rows).round(4)
    summ.to_csv(out / "step2_summary.csv", index=False)

    cmp = []
    for (vn, mn), df in per.items():
        if vn == BASE:
            continue
        for m in ("acc", "bacc", "f1macro"):
            d, t, p = s1.corrected_ttest(df[m], per[(BASE, mn)][m], n_train, n_test)
            cmp.append({"variant": vn, "model": mn, "metric": m,
                        "delta_vs_Med": d, "t": t, "p": p})
    cmp = pd.DataFrame(cmp)
    for m in ("acc", "bacc", "f1macro"):
        mask = cmp["metric"] == m
        cmp.loc[mask, "p_holm"] = holm(cmp.loc[mask, "p"].values)
    cmp.round(4).to_csv(out / "step2_pairwise_vs_Med.csv", index=False)

    print("\n", summ.to_string(index=False))
    print("\n", cmp.round(3).to_string(index=False))


if __name__ == "__main__":
    main()