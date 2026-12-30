"""Puts one document from each of the ten test templates and its task scores into the demo page."""

import json, sys

sys.path.insert(0, "scripts")
from templates import Q

D = [d for d in json.load(open("data/docs.json")) if d["split"] == "test"]
M = json.load(open("data/replay_meta.json"))
S = json.load(open("results/replay_main_17.json"))
thr = json.load(open("results/replay.json"))["thr"]["main_17"]
NAME = dict(
    maintenance="Maintenance order",
    handover="Shift handover",
    delivery="Delivery notice",
    booking="Robot cell booking",
    production="Production plan",
)
o = []
for d in D:
    if not d["id"].endswith("-4"):
        continue
    m = M[d["id"]]
    n = sum(x["name"].startswith(NAME[d["domain"]]) for x in o) + 1
    o.append(
        dict(
            id=d["id"],
            name=f"{NAME[d['domain']]} {n}",
            par=d["par"],
            texts=d["texts"],
            slots=["".join(s) for s in d["slots"]],
            rel=m["rel"],
            score={i: {q: round(S[f"{d['id']}|{i}|{q}"], 7) for q in "tgpwcnqy"} for i in m["cand"]},
            q={q: Q[d["domain"]][q][2] for q in "tgpwcnqy"},
        )
    )
open("demo/index.html", "w").write(
    open("demo/template.html")
    .read()
    .replace(
        "/*DATA*/",
        json.dumps(dict(thr=thr, docs=o, net=json.load(open("results/adaptive_net_17.json")))).replace(
            "</", "<\\/"
        ),
    )
)
print(len(o), "documents")
