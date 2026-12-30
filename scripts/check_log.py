"""Second, separate calculation of the main results from results/session_log.jsonl.gz. Uses none of the code of the simulation.
It also counts what is shown in sessions without a target."""

import gzip
import json
import random
from collections import defaultdict
from statistics import mean

S = ["main_17", "main_29", "main_43"]
L = [json.loads(x) for x in gzip.open("results/session_log.jsonl.gz", "rt")]
out = {}
for off in (0.5, 2):
    Z = [r for r in L if r["offset"] == off]
    o = out[str(off)] = dict(
        sessions=len(Z),
        with_target=sum(bool(r["targets"]) for r in Z),
        without_target=sum(not r["targets"] for r in Z),
        without_target_but_needed_edit=sum(not r["targets"] and bool(r["needed"]) for r in Z),
        methods={},
    )
    fam = {}
    base = (
        ["Recency", "Gaze only"]
        + [n[:-8] for n in Z[0]["ranked"] if n.endswith("/main_17")]
        + [n for n in Z[0]["ranked"] if n.endswith("/rules")]
    )
    for m in base:
        names = [m] if m in ("Recency", "Gaze only") or m.endswith("/rules") else [f"{m}/{s}" for s in S]
        per = []
        any_ = []
        cnt = []
        oth = []
        for n in names:
            D = defaultdict(lambda: defaultdict(list))
            for r in Z:
                top = r["ranked"][n][:2]
                hit = len(set(top) & set(r["targets"]))
                if r["targets"]:
                    D[r["template"]][r["doc"]].append(hit / len(r["targets"]))
            per.append({f: mean(mean(v) for v in d.values()) for f, d in D.items()})
            E = [r["ranked"][n][:2] for r in Z if not r["targets"]]
            any_.append(mean(bool(e) for e in E))
            cnt.append(mean(map(len, E)))
            oth.append(mean(len(set(r["ranked"][n][:2]) - set(r["targets"])) for r in Z))
        fam[m] = {f: mean(p[f] for p in per) for f in per[0]}
        o["methods"][m] = dict(
            recall=mean(fam[m].values()),
            other_items=mean(oth),
            empty_any=mean(any_),
            empty_any_runs=any_,
            empty_items=mean(cnt),
        )
    rnd = random.Random(1)
    F = sorted(fam["LookBack"])

    def diff(a, b):
        d = [fam[a][f] - fam[b][f] for f in F]
        B = sorted(mean(rnd.choices(d, k=10)) for _ in range(10000))
        return dict(mean=mean(d), ci=[B[250], B[9750]])

    o["diff"] = {
        f"{a} - {b}": diff(a, b)
        for a, b in (
            ("LookBack", "Paragraph"),
            ("LookBack", "No gaze"),
            ("Error-aware", "LookBack"),
            ("LookBack, visited hidden", "LookBack"),
            ("LookBack, visited hidden", "Paragraph, visited hidden"),
        )
    }
    ref = json.load(open("results/replay_more.json"))["offset"]["0.5" if off == 0.5 else "2"]["s200"]
    for m in ("No gaze", "Paragraph", "LookBack", "Error-aware"):
        assert (
            abs(o["methods"][m]["recall"] - ref["recall"][m][0]) < 1e-9
            and abs(o["methods"][m]["other_items"] - ref["false"][m]) < 1e-9
        ), m
    assert o["with_target"] == ref["with_target"]
    print(
        "\noffset",
        off,
        {k: v for k, v in o.items() if k not in ("methods", "diff")},
        "agrees with replay_more.json",
    )
    for m, v in o["methods"].items():
        print(
            f"{m:36s} recall {100 * v['recall']:6.2f}  other {v['other_items']:.3f}  no target: shows something {100 * v['empty_any']:5.1f}%  items {v['empty_items']:.2f}"
        )
    for k, v in o["diff"].items():
        print(k, round(100 * v["mean"], 2), [round(100 * c, 2) for c in v["ci"]])
json.dump(out, open("results/check_log.json", "w"), indent=1)
