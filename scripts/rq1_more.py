"""Precision-recall trade-off: threshold chosen for the best F2 on development data, confusion counts, matched comparison with Qwen, errors by type of edit."""

import json, os, numpy as np
from sklearn.metrics import (
    f1_score,
    fbeta_score,
    confusion_matrix,
    precision_recall_curve,
    average_precision_score as AP,
)

J = lambda f: json.load(open(f"results/{f}.json"))
rd = lambda f: [json.loads(l) for l in open(f"data/{f}.jsonl")]
P = rd("pairs")
dev = [p for p in P if p["split"] == "dev"]
te = [p for p in P if p["split"] == "test"]
X = rd("external")
N = ["main_17", "main_29", "main_43"]
B = J("baselines")["pairs"]
out = {}


def thr(s):
    y = np.array([p["label"] for p in dev])
    v = np.array([s[p["id"]] for p in dev])
    c = np.unique(np.r_[0.005, 0.01, 0.02, np.arange(0.03, 0.98, 0.01)])
    f = [fbeta_score(y, v >= t, beta=2) for t in c]
    return float(c[int(np.flatnonzero(np.array(f) >= max(f) - 1e-12)[-1])])


def m(Q, s, t):
    y = np.array([p["label"] for p in Q])
    h = np.array([s[p["id"]] >= t for p in Q]).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, h, labels=[0, 1]).ravel()
    return dict(
        f1=f1_score(y, h, average="macro"),
        f2=fbeta_score(y, h, beta=2, zero_division=0),
        prec=tp / max(1, tp + fp),
        rec=tp / (tp + fn),
        tn=int(tn),
        fp=int(fp),
        fn=int(fn),
        tp=int(tp),
    )


S = {k: J("pred_" + k) for k in N + ["noq_17", "base_17"]}
D = {k: {**v["dev"], **v["test"]} for k, v in S.items()}
D.update(rules=B["rules"], detector=B["detector"], tfidf=B["tfidf"])
E = {**J("ext_scores"), **J("ext_base"), "qwen": {k: float(v[2]) for k, v in J("ext_qwen").items()}}
sets = dict(ext=(X, E))
if os.path.exists("results/known_scores.json"):
    K = rd("known")
    sets["known"] = (K, {**J("known_scores"), **J("known_base")})
    if os.path.exists("results/known_qwen.json"):
        sets["known"][1]["qwen"] = {k: float(v[2]) for k, v in J("known_qwen").items()}
T = {k: thr(D[k]) for k in D if k not in ("rules", "detector")}
out["thr_f2"] = T
for nm, (Q, s) in dict(test=(te, D), **sets).items():
    o = out[nm] = dict(pairs=len(Q), positive=sum(p["label"] for p in Q), models={})
    for k in s:
        o["models"][k] = dict(at50=m(Q, s[k], 0.5 + 1e-9), **({"atF2": m(Q, s[k], T[k])} if k in T else {}))
        y = [p["label"] for p in Q]
        o["models"][k]["ap"] = AP(y, [s[k][p["id"]] for p in Q])
    if nm != "test":
        src = np.array([p["source"] for p in Q])
        u = np.unique(src)
        rng = np.random.default_rng(1)
        R = [np.concatenate([np.where(src == z)[0] for z in rng.choice(u, len(u))]) for _ in range(1000)]
        y = np.array([p["label"] for p in Q])
        H = {k: np.array([s[k][p["id"]] > 0.5 for p in Q]).astype(int) for k in s}
        H2 = {k: np.array([s[k][p["id"]] >= T[k] for p in Q]).astype(int) for k in N}

        def boot(f):
            v = [f(i) for i in R]
            return [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))]

        mf = lambda i, G=H: np.mean([f1_score(y[i], G[k][i], average="macro") for k in N])
        o["ci"] = {k: boot(lambda i: f1_score(y[i], H[k][i], average="macro")) for k in H if k not in N}
        o["ci"]["ours"] = boot(mf)
        o["ci"]["ours_rec"] = boot(lambda i: np.mean([H[k][i][y[i] == 1].mean() for k in N]))
        o["ci"]["ours_f2thr"] = boot(lambda i: mf(i, H2))
        for r in ("qwen", "rules"):
            if r in H:
                d = lambda i: mf(i) - f1_score(y[i], H[r][i], average="macro")
                o[f"ours_minus_{r}"] = [float(d(np.arange(len(y)))), *boot(d)]
        C = {}
        kind = (lambda p: p["kind"]) if nm == "known" else (lambda p: p["slot"])
        for z in sorted({kind(p) for p in Q}):
            i = np.array([kind(p) == z for p in Q])
            C[z] = dict(
                n=int(i.sum()),
                pos=int(y[i].sum()),
                ours_missed=float(np.mean([(y[i] > H[k][i]).sum() for k in N])),
                ours_false=float(np.mean([(y[i] < H[k][i]).sum() for k in N])),
                **(
                    {
                        "qwen_missed": int((y[i] > H["qwen"][i]).sum()),
                        "qwen_false": int((y[i] < H["qwen"][i]).sum()),
                    }
                    if "qwen" in H
                    else {}
                ),
            )
        o["by"] = C
        C = {}
        for z in "tgpwcnqy":
            i = np.array([p["slot"] == z for p in Q])
            if i.any():
                C[z] = dict(
                    pos=int(y[i].sum()),
                    ours_missed=float(np.mean([(y[i] > H[k][i]).sum() for k in N])),
                    ours_false=float(np.mean([(y[i] < H[k][i]).sum() for k in N])),
                )
        o["by_question"] = C
        o["pr"] = {
            k: [a.round(4).tolist() for a in precision_recall_curve(y, [s[k][p["id"]] for p in Q])[:2]]
            for k in N + ["tfidf"]
        }
# the same 500 pairs for everybody
q = J("qwen_sub")
Q = [p for p in te if p["id"] in q]
s = {**D, "qwen": {k: float(v[2]) for k, v in q.items()}}
out["matched500"] = {k: m(Q, s[k], 0.5 + 1e-9) for k in s}
out["matched500_n"] = len(Q)
import collections
from external_labels import UNASKED

out["unasked"] = dict(
    edits=len(UNASKED),
    answers=sum(map(len, UNASKED.values())),
    per_edit=dict(collections.Counter(map(len, UNASKED.values()))),
)
json.dump(out, open("results/rq1_more.json", "w"), default=float, indent=1)
r = lambda x: {a: (round(b, 3) if isinstance(b, float) else b) for a, b in x.items()}
print("thr", r(T))
for nm in ["test", *sets]:
    print("\n##", nm, out[nm]["pairs"], out[nm]["positive"])
    for k, v in out[nm]["models"].items():
        print(k, r(v["at50"]), "| F2thr", r(v["atF2"]) if "atF2" in v else "", "ap", round(v["ap"], 3))
    for z in ("ci", "ours_minus_qwen", "ours_minus_rules", "by", "by_question"):
        print(z, out[nm].get(z))
print("\nmatched", out["matched500_n"], {k: round(v["f1"], 3) for k, v in out["matched500"].items()})
print(out["unasked"])
