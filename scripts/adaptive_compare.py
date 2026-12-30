"""Adaptive LookBack against the simple rule and LookBack on the final 10,000 sessions (ten new templates).
Uses the saved sessions, weights, cutoffs and rule settings. Nothing is trained or tuned here."""

import csv, json, pickle, numpy as np
from adaptive import load, policies, per_template, stats

M = pickle.load(open("models/adaptive.pkl", "rb"))
I = np.random.default_rng(7).integers(0, 10, (5000, 10))
old = json.load(open("results/adaptive_fresh.json"))
P = ("LookBack", "Rule", "Adaptive")
K = ("recall", "unnecessary")
out = {}
rows = []
for c in ("0.5", "2"):
    z = load("fresh", c)
    Q = {n: [] for n in P}
    for s in range(3):
        o = policies(M, z, s, full=False)[0]
        for n in P:
            Q[n].append(per_template(z, *o[n]))
    m = {n: {k: np.array([stats(q)[k][0] for q in Q[n]]) for k in K} for n in P}
    b = {n: {k: np.mean([stats(q, I)[k] for q in Q[n]], 0) for k in K} for n in P}
    for n in P:
        for k in K:
            assert np.allclose(m[n][k], old[c]["policy"][n][k]["seeds"], atol=1e-9), (
                c,
                n,
                k,
            )  # same numbers as in the saved results
    ci = lambda v: [float(x) for x in np.quantile(v, [0.025, 0.975])]
    out[c] = dict(
        sessions=int(z["S"]),
        with_target=int((z["nt"] > 0).sum()),
        value={n: {k: dict(mean=float(m[n][k].mean()), ci=ci(b[n][k])) for k in K} for n in P},
        diff={},
    )
    for x, y in (("Adaptive", "Rule"), ("Adaptive", "LookBack"), ("Rule", "LookBack")):
        out[c]["diff"][f"{x} - {y}"] = {}
        for k in K:
            tx, ty = [
                np.mean([q["rec"] if k == "recall" else q["empty"] / q["none"] for q in Q[n]], 0)
                for n in (x, y)
            ]
            d = m[x][k] - m[y][k]
            r = dict(
                mean=float(d.mean()),
                ci=ci(b[x][k] - b[y][k]),
                seeds=[float(v) for v in d],
                templates=[float(v) for v in tx - ty],
            )
            out[c]["diff"][f"{x} - {y}"][k] = r
            rows.append(
                [
                    c,
                    x,
                    y,
                    k,
                    *(
                        round(100 * v, 3)
                        for v in (m[x][k].mean(), m[y][k].mean(), r["mean"], *r["ci"], *r["seeds"])
                    ),
                    sum(v > 0 for v in r["templates"]),
                ]
            )
json.dump(
    dict(cutoffs=dict(adaptive=[t[1] for t in M["theta"]["net"]], rule=[r[1] for r in M["rule"]]), **out),
    open("results/adaptive_compare.json", "w"),
    indent=1,
)
w = csv.writer(open("results/adaptive_compare.csv", "w"))
w.writerow(
    "gaze_error_lines policy compared_with measure policy_% compared_% difference_points ci_low ci_high seed17 seed29 seed43 templates_with_positive_difference".split()
)
w.writerows(rows)
print("cutoffs", [t[1] for t in M["theta"]["net"]], [r[1] for r in M["rule"]])
[print(*r) for r in rows]
