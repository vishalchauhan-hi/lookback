"""Documents, candidate pairs and text layout for Adaptive LookBack: the training documents and the ten new templates."""

import copy, html, json, os, random, re, subprocess, sys, tempfile
from collections import Counter
from build import *
from fresh_templates import F as NEW

fresh = []
for d in NEW:
    for f, t in enumerate(NEW[d]):
        assert Counter(x for s in re.split(r"\|+", t) for x in slots(s)) == Counter("tgpwcnqy"), (d, f)
        for n in range(10):
            r = random.Random(f"fresh{d}{f}{n}")
            S = []
            par = []
            for pi, p in enumerate(t.split("||")):
                for x in p.split("|"):
                    S.append(dict(s=x, on=True, f=0, lead=""))
                    par.append(pi)
            st = [dict(S=S, v={x: rnd(d, x, r, "test") for x in "tgpwcnqy"})]
            while len(st) < 11:
                z = edit(st[-1], d, "test", r)
                if z:
                    st.append(z)
            fresh.append(
                dict(
                    id=f"{d}-new{f}-{n}",
                    domain=d,
                    family=f"{d}-new{f}",
                    split="fresh",
                    par=par,
                    texts=[texts(x) for x in st],
                    slots=[slots(x["s"]) for x in S],
                    states=st,
                )
            )
tr = [d for d in json.load(open("data/docs.json")) if d["split"] == "train"]
D = tr + fresh
out = []
meta = {}
for d in D:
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
                    fold=int(d["family"][-1]) if d["split"] == "train" else None,
                    question=Q[d["domain"]][q][2],
                    before=ta[i] or "(no text)",
                    after=tb[i] or "(deleted)",
                    doc=" ".join(x for x in tb if x),
                    docb=" ".join(x for x in ta if x),
                    slot=q,
                    label=int(q in rel[i]),
                )
            )
    meta[d["id"]] = dict(cand=c, rel=rel)
s = open("scripts/layout.py").read()
s = (
    s[: s.index("import statistics")]
    .replace("D=[d for d in json.load(open('data/docs.json')) if d['split']!='train']", "")
    .replace("data/layout.html", "data/layout_adaptive.html")
    .replace("data/layout.json", "data/layout_adaptive.json")
    .replace("import tempfile,json,subprocess,re,html", "")
)
exec(s)
for d in D:
    d.pop("states")
json.dump(D, open("data/docs_adaptive.json", "w"))
open("data/adaptive_pairs.jsonl", "w").write("\n".join(map(json.dumps, out)))
json.dump(meta, open("data/adaptive_meta.json", "w"))
print(
    len(tr),
    len(fresh),
    "documents",
    len(out),
    "pairs",
    len(json.load(open("data/layout_adaptive.json"))),
    "layouts",
)
print("\n".join(x or "-" for x in fresh[0]["texts"][-1]))
