import numpy as np
import pandas as pd

import step1_protocol as s1
import step2_normalizations as s2


def minmax_variant(X):
    n_spec = X[s2.BASE].shape[1] - len(s1.ABCD_COLS)
    S, M = X[s2.BASE][:, :n_spec], X[s2.BASE][:, n_spec:]
    lo = S.min(axis=1, keepdims=True)
    rng = S.max(axis=1, keepdims=True) - lo
    rng[rng == 0] = 1.0
    return np.hstack([(S - lo) / rng, M])


def main():
    out = s1.RESULTS_DIR
    ids, X, y, le = s1.load_all()
    V = s2.add_variants(X)
    V["MinMax+ABCD"] = minmax_variant(X)

    splits = s1.get_splits(y, out / "splits.json")
    n_train = np.mean([len(tr) for tr, _ in splits])
    n_test = np.mean([len(te) for _, te in splits])
    models = s1.make_models()

    per, rows = {}, []
    for vn in ["Med+ABCD", "SNV+ABCD", "MinMax+ABCD"]:
        for mn, (mk, w) in models.items():
            print(f"Считаю {vn} / {mn} ...")
            df = s1.run_one(V[vn], y, mk, w, splits)
            df.to_csv(out / f"step2b_{vn}_{mn}.csv".replace("+", "_"), index=False)
            per[(vn, mn)] = df
            rows.append({"variant": vn, "model": mn,
                         **{f"{m}_mean": df[m].mean() for m in ("acc", "bacc", "f1macro")},
                         **{f"{m}_std": df[m].std(ddof=1) for m in ("acc", "bacc", "f1macro")}})
    pd.DataFrame(rows).round(4).to_csv(out / "step2b_summary.csv", index=False)

    cmp = []
    for mn in models:
        for ref in ("Med+ABCD", "SNV+ABCD"):
            for m in ("acc", "bacc", "f1macro"):
                d, t, p = s1.corrected_ttest(per[("MinMax+ABCD", mn)][m],
                                             per[(ref, mn)][m], n_train, n_test)
                cmp.append({"model": mn, "vs": ref, "metric": m,
                            "delta": d, "t": t, "p": p})
    cmp = pd.DataFrame(cmp)
    for (ref, m), g in cmp.groupby(["vs", "metric"]):
        cmp.loc[g.index, "p_holm"] = s2.holm(g["p"].values)
    cmp.round(4).to_csv(out / "step2b_pairwise.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print(cmp.round(3).to_string(index=False))


if __name__ == "__main__":
    main()