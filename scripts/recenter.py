"""Recentering baseline against the existing policies. Weights, cutoffs and rule settings of the existing policies are the saved ones.
python scripts/recenter.py dev | test | fresh"""

import csv, json, pickle, sys, numpy as np
import adaptive as A
from adaptive import THR, SEED, NAMES, top2, tie, per_template, stats, choose, policies, prob, cut, HS, US
from recenter_sim import VAR, COND

M = pickle.load(open("models/adaptive.pkl", "rb"))
SET = "results/recenter_settings.json"
G, U = NAMES.index("sentence_s"), NAMES.index("off_text")


def load(split, c):
    z = dict(np.load(f"data/recenter_{split}_{c}.npz", allow_pickle=False))
    S = len(z["doc"])
    n = np.bincount(z["session"], minlength=S)
    st = np.concatenate([[0], np.cumsum(n)[:-1]])
    z["col"] = np.arange(len(z["y"])) - st[z["session"]]
    z["S"] = S
    z["M"] = int(n.max())
    z["nt"] = np.bincount(z["session"], z["y"], minlength=S)
    return z


def rec(z, v):
    return {**z, "X": z["XR"][VAR.index(v)]}


def hide(
    z, s, h=0.2, u=9.0
):  # LookBack's order; an edit is left out after h seconds of gaze, unless too much gaze lies off the text
    p = z["p"][:, s]
    g = z["X"][:, G] + 1e-6
    return top2(
        z, p + tie(z) + 10 * (g < 0.2), (p >= THR[f"main_{SEED[s]}"]) & ((g < h) | (z["X"][:, U] > u))
    )[:2]


if sys.argv[1] == "dev":
    D = {c: load("dev", c) for c in ("0.5", "2")}
    o = []
    for s in range(3):
        lb = [stats(per_template(D[c], *A.base(D[c], s, "LookBack")[:2]))["recall"][0] for c in D]
        R = {(c, v): rec(D[c], v) for c in D for v in VAR}
        o.append(
            choose(
                [
                    ((v, h, u), lambda z, c, v=v, h=h, u=u: hide(R[c, v], s, h, u))
                    for v in VAR
                    for h in HS
                    for u in US
                ],
                D,
                s,
                lb,
            )
        )
        print(SEED[s], "LookBack", np.round(lb, 4), "tuned", o[-1])
        for v in VAR:
            print(
                "   fixed 200 ms",
                v,
                [
                    (round(100 * float(q["recall"][0]), 1), round(100 * float(q["unnecessary"][0]), 1))
                    for q in (stats(per_template(D[c], *hide(R[c, v], s))) for c in D)
                ],
            )
    json.dump([x[1] for x in o], open(SET, "w"))
    sys.exit()
split = sys.argv[1]
T = json.load(open(SET))
I = np.random.default_rng(7).integers(0, 10, (5000, 10))
out = {}
rows = []
K = ("recall", "unnecessary")
B = "Recentered"
for c in COND:
    z = load(split, c)
    Q = {}
    for s in range(3):
        o = {
            k: v
            for k, v in policies(M, z, s, full=False)[0].items()
            if k in ("No gaze", "Paragraph", "LookBack", "Visited hidden", "Rule", "Logistic", "Adaptive")
        }
        y = rec(z, "y_mm")
        v, h, u = T[s]
        o[B] = hide(y, s)
        o["Recentered, tuned"] = hide(rec(z, v), s, h, u)
        o["LookBack, recentered"] = A.base(y, s, "LookBack")[:2]
        o["Paragraph, recentered"] = A.base(y, s, "Paragraph")[:2]
        o["Adaptive, recentered"] = cut(
            top2(y, prob(M["net"][s], y, s), np.ones(len(y["y"]), bool)), M["theta"]["net"][s][1]
        )
        for n, w in o.items():
            Q.setdefault(n, []).append(per_template(z, *w))
    try:
        old = json.load(open(f"results/adaptive_{split}.json"))[c]["policy"]
        for n in ("LookBack", "Rule", "Adaptive", "Paragraph"):
            for k in K:
                assert np.allclose([stats(q)[k][0] for q in Q[n]], old[n][k]["seeds"], atol=1e-6), (c, n, k)
        same = True
    except KeyError:
        same = False
    m = {n: {k: np.array([stats(q)[k][0] for q in V]) for k in K} for n, V in Q.items()}
    b = {n: {k: np.mean([stats(q, I)[k] for q in V], 0) for k in K} for n, V in Q.items()}
    ci = lambda v: [float(x) for x in np.quantile(v, [0.025, 0.975])]
    e = abs(z["shift"][:, 0, 1] - z["true"][:, 1])
    dv = lambda x, y: {
        k: dict(
            mean=float((m[x][k] - m[y][k]).mean()),
            ci=ci(b[x][k] - b[y][k]),
            seeds=[float(v) for v in m[x][k] - m[y][k]],
        )
        for k in K
    }
    out[c] = dict(
        sessions=int(z["S"]),
        with_target=int((z["nt"] > 0).sum()),
        same_as_saved=same,
        vertical_error_left=[float(v) for v in np.quantile(e, [0.5, 0.9])],
        policy={
            n: {
                k: dict(mean=float(m[n][k].mean()), seeds=[float(v) for v in m[n][k]], ci=ci(b[n][k]))
                for k in K
            }
            for n in Q
        },
        diff={
            f"{x} - {y}": dv(x, y)
            for x, y in (
                (B, "Rule"),
                (B, "Adaptive"),
                (B, "LookBack"),
                ("Recentered, tuned", "Adaptive"),
                ("Adaptive, recentered", "Adaptive"),
                ("LookBack, recentered", "LookBack"),
                ("LookBack, recentered", "Paragraph"),
                ("LookBack, recentered", "Paragraph, recentered"),
                ("LookBack", "Paragraph"),
            )
        },
    )
    for n in Q:
        rows.append(
            [split, c, out[c]["with_target"], n]
            + [
                round(100 * x, 2)
                for k in K
                for x in (out[c]["policy"][n][k]["mean"], *out[c]["policy"][n][k]["ci"])
            ]
        )
    print(
        split,
        c,
        out[c]["with_target"],
        "saved results reproduced" if same else "new condition",
        {n: tuple(round(100 * float(m[n][k].mean()), 1) for k in K) for n in Q},
        flush=True,
    )
json.dump(out, open(f"results/recenter_{split}.json", "w"), indent=1)
w = csv.writer(open(f"results/recenter_{split}.csv", "w"))
w.writerow(
    "test_set condition sessions_with_target policy recall recall_low recall_high unnecessary unnecessary_low unnecessary_high".split()
)
w.writerows(rows)
print("RECENTER DONE", split)
