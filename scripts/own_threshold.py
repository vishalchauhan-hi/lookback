"""Check: every policy gets the threshold that is best for itself on the development documents."""

import json, numpy as np, multiprocessing as mp, replay as R

N = ["main_17", "main_29", "main_43"]
PO = ("Task only", "Position", "Paragraph", "LookBack", "Error-aware")
OLD = json.load(open("results/replay.json"))
if __name__ == "__main__":
    with mp.Pool(18) as p:
        C = (0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7)
        dv = {c: R.run(p, "dev", 30, dict(tau=OLD["tau"]), {s: c for s in N}, N)["policies"] for c in C}
        o = {}
        T = {
            f"{z}/{s}": max(C, key=lambda c: (round(dv[c][f"{z}/{s}"]["recall"], 4), c))
            for z in PO
            for s in N
        }
        te = {
            c: R.run(p, "test", 100, dict(tau=OLD["tau"]), {s: c for s in N}, N)["policies"]
            for c in sorted(set(T.values()))
        }
    F = sorted(next(iter(te.values()))["LookBack/main_17"]["fam"])
    A = {z: np.mean([[te[T[f"{z}/{s}"]][f"{z}/{s}"]["fam"][f] for f in F] for s in N], 0) for z in PO}
    I = np.random.default_rng(7).integers(0, 10, (5000, 10))
    o = dict(thr=T, recall={z: float(a.mean()) for z, a in A.items()})
    d = A["LookBack"] - A["Paragraph"]
    o["lead"] = [float(d.mean()), *map(float, np.quantile(d[I].mean(1), [0.025, 0.975]))]
    json.dump(o, open("results/own_threshold.json", "w"), indent=1)
    print(o)
