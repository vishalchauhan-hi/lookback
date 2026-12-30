"""One flat table with every prediction, a list of the splits, and pictures of the curves."""

import json, csv

J = lambda f: json.load(open(f"results/{f}.json"))
rd = lambda f: [json.loads(l) for l in open(f"data/{f}.jsonl")]
N = ["main_17", "main_29", "main_43", "noq_17", "base_17"]
P = {n: J("pred_" + n) for n in N}
B = J("baselines")["pairs"]
q = J("qwen_sub")
ext = {**J("ext_scores"), **J("ext_base")}
kn = {**J("known_scores"), **J("known_base")}
eq, kq = J("ext_qwen"), J("known_qwen")
with open("results/predictions.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(
        [
            "test",
            "split",
            "id",
            "question",
            "before",
            "after",
            "label",
            "model",
            "seed",
            "probability",
            "prediction",
        ]
    )

    def out(t, split, p, m, v):
        nm, _, seed = m.partition("_")
        w.writerow(
            [
                t,
                split,
                p["id"],
                p["question"],
                p["before"],
                p["after"],
                p["label"],
                dict(main="deberta-small", noq="deberta-small-no-question", base="deberta-base").get(nm, nm),
                seed,
                round(float(v), 5),
                int(v > 0.5),
            ]
        )

    for p in rd("pairs"):
        if p["split"] in ("dev", "test"):
            for n in N:
                out("templates", p["split"], p, n, P[n][p["split"]][p["id"]])
            for m in ("rules", "detector", "tfidf"):
                out("templates", p["split"], p, m, B[m][p["id"]])
            if p["id"] in q:
                out("templates", p["split"], p, "qwen", q[p["id"]][2])
    for t, Q, S, z in (("free edits", rd("external"), ext, eq), ("known answers", rd("known"), kn, kq)):
        for p in Q:
            for m in S:
                out(t, "test", p, m, S[m][p["id"]])
            out(t, "test", p, "qwen", z[p["id"]][2])
D = json.load(open("data/docs.json"))
sp = {}
for d in D:
    sp.setdefault(d["split"], {}).setdefault(d["family"], []).append(d["id"])
json.dump(sp, open("data/splits.json", "w"), indent=1)
print({k: (len(v), sum(map(len, v.values()))) for k, v in sp.items()})
