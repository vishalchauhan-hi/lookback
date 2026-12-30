"""Exploratory: score every changed passage alone and keep the highest score, instead of one pass over all changed sentences together."""

import json, sys, numpy as np, torch

sys.path.insert(0, "scripts")
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import f1_score
from show_external import ch

o = {}
for f, sf in (("known", "known_scores"), ("external", "ext_scores")):
    P = [json.loads(l) for l in open(f"data/{f}.jsonl")]
    y = np.array([p["label"] for p in P])
    old = json.load(open(f"results/{sf}.json"))
    src = np.array([p["source"] for p in P])
    o[f] = {}
    A = []
    B = []
    X = []
    own = []
    for j, p in enumerate(P):
        for a, b in ch(p["docb"], p["doc"]):
            X.append(
                (p["question"], f"Before: {a or '(no text)'} After: {b or '(deleted)'} Document: {p['doc']}")
            )
            own.append(j)
    own = np.array(own)
    print(f, len(P), "pairs", len(X), "passages")
    for s in (17, 29, 43):
        tok = AutoTokenizer.from_pretrained(f"models/main_{s}")
        m = AutoModelForSequenceClassification.from_pretrained(f"models/main_{s}").cuda().eval()
        v = []
        for i in range(0, len(X), 32):
            e = tok(
                [a for a, _ in X[i : i + 32]],
                [c for _, c in X[i : i + 32]],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512,
            ).to("cuda")
            with torch.no_grad():
                v += m(**e).logits.float().softmax(-1)[:, 1].tolist()
        w = np.zeros(len(P))
        np.maximum.at(w, own, np.array(v))
        w0 = np.array([old[f"main_{s}"][p["id"]] for p in P])
        r = {}
        for n, z in (("together", w0), ("one_by_one", w)):
            h = (z > 0.5).astype(int)
            r[n] = dict(
                f1=float(f1_score(y, h, average="macro")),
                prec=float(y[h == 1].mean()),
                rec=float(h[y == 1].mean()),
            )
        r["p"] = w.tolist()
        o[f][s] = r
        A.append(w0 > 0.5)
        B.append(w > 0.5)
        print(f, s, {k: {a: round(b, 3) for a, b in x.items()} for k, x in r.items() if k != "p"}, flush=True)
    U = np.unique(src)
    ix = [np.where(src == u)[0] for u in U]
    g = np.random.default_rng(7)
    d = []
    for _ in range(2000):
        t = np.concatenate([ix[k] for k in g.integers(0, len(U), len(U))])
        d.append(
            np.mean(
                [
                    f1_score(y[t], b[t], average="macro") - f1_score(y[t], a[t], average="macro")
                    for a, b in zip(A, B)
                ]
            )
        )
    o[f]["diff"] = [
        float(
            np.mean([f1_score(y, b, average="macro") - f1_score(y, a, average="macro") for a, b in zip(A, B)])
        ),
        *map(float, np.quantile(d, [0.025, 0.975])),
    ]
    print("one by one minus together", o[f]["diff"])
    if f == "known":
        kd = np.array([p["kind"] for p in P])
        o[f]["missed"] = {
            k: [float(np.mean([1 - a[(y == 1) & (kd == k)].mean() for a in M])) for M in (A, B)]
            for k in ("one", "two", "one+rewrite")
        }
        print("missed together / one by one", o[f]["missed"])
json.dump(o, open("results/split_score.json", "w"))
print("SPLIT DONE")
