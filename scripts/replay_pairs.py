import json, copy
from build import *

out = []
meta = {}
for d in json.load(open("data/docs.json")):
    if d["split"] == "train":
        continue
    A, B = d["states"][0], d["states"][-1]
    ta, tb = texts(A), texts(B)
    c = [i for i in range(len(ta)) if ta[i] != tb[i]]
    rel = {}
    for i in c:
        R = copy.deepcopy(B)
        R["S"][i] = A["S"][i]
        for s in slots(A["S"][i]["s"]):
            R["v"][s] = A["v"][s]
        rel[i] = [q for q in "tgpwcnqy" if ans(R, q) != ans(B, q)]
        for q in "tgpwcnqy":
            out.append(
                dict(
                    id=f"{d['id']}|{i}|{q}",
                    split=d["split"],
                    question=Q[d["domain"]][q][2],
                    slot=q,
                    before=ta[i] or "(no text)",
                    after=tb[i] or "(deleted)",
                    doc=" ".join(x for x in tb if x),
                    docb=" ".join(x for x in ta if x),
                    label=int(q in rel[i]),
                )
            )
    meta[d["id"]] = dict(cand=c, rel=rel)
open("data/replay_pairs.jsonl", "w").write("\n".join(map(json.dumps, out)))
json.dump(meta, open("data/replay_meta.json", "w"))
print(len(out), sum(p["label"] for p in out) / len(out))
