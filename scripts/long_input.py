"""Exploratory: does the 256-token limit cause the missed changes? Same models, limit 512."""

import json, numpy as np, torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import f1_score

o = {}
for f in ("known", "external"):
    P = [json.loads(l) for l in open(f"data/{f}.jsonl")]
    y = np.array([p["label"] for p in P])
    X = [(p["question"], f"Before: {p['before']} After: {p['after']} Document: {p['doc']}") for p in P]
    old = json.load(open("results/known_scores.json" if f == "known" else "results/ext_scores.json"))
    o[f] = {}
    for s in (17, 29, 43):
        tok = AutoTokenizer.from_pretrained(f"models/main_{s}")
        m = AutoModelForSequenceClassification.from_pretrained(f"models/main_{s}").to("cuda").eval()
        ln = np.array([len(tok(*x)["input_ids"]) for x in X])
        cut = ln > 256
        r = {}
        for L in (256, 512):
            v = []
            for i in range(0, len(X), 32):
                b = X[i : i + 32]
                e = tok(
                    [a for a, _ in b],
                    [c for _, c in b],
                    return_tensors="pt",
                    padding=True,
                    truncation="only_second",
                    max_length=L,
                ).to("cuda")
                with torch.no_grad():
                    v += m(**e).logits.float().softmax(-1)[:, 1].tolist()
            v = np.array(v)
            h = (v > 0.5).astype(int)
            g = lambda k: dict(
                n=int(k.sum()),
                pos=int(y[k].sum()),
                f1=round(float(f1_score(y[k], h[k], average="macro")), 3),
                rec=round(float(h[k][y[k] == 1].mean()), 3),
                prec=round(float(y[k][h[k] == 1].mean()), 3),
            )
            r[L] = dict(all=g(cut | ~cut), cut=g(cut), fits=g(~cut))
            r[f"p{L}"] = v.tolist()
            if L == 256:
                print(
                    f,
                    s,
                    "max difference to stored scores",
                    np.abs(
                        v
                        - np.array(
                            [
                                old[f"main_{s}"][p["id"]]
                                if isinstance(old[f"main_{s}"], dict)
                                else old[f"main_{s}"][j]
                                for j, p in enumerate(P)
                            ]
                        )
                    ).max(),
                )
        print(
            f,
            s,
            "cut",
            cut.mean().round(3),
            "median",
            np.median(ln),
            "max",
            ln.max(),
            {k: v for k, v in r.items() if k in (256, 512)},
            flush=True,
        )
        o[f][s] = r
    o[f]["ids"] = [p["id"] for p in P]
json.dump(o, open("results/long_input.json", "w"))
