"""The 10,000 sessions with task scores drawn from the test on AI-written edits, given the true label. PYTHONPATH=scripts python scripts/ai_error_sessions.py [large]"""

import json, random, sys, os, multiprocessing as mp, numpy as np
import replay

BIG = "large" in sys.argv or os.environ.get("BIG")
N = [("large" if BIG else "main") + f"_{s}" for s in (17, 29, 43)]
DRAWS = 5
if BIG:
    os.environ["BIG"] = "1"  # also for the worker processes
lab = {p["id"]: p["label"] for p in map(json.loads, open("data/known.jsonl"))}
K = (
    {m: json.load(open(f"results/size_{m}.json"))["known"] for m in N}
    if BIG
    else json.load(open("results/known_scores.json"))
)
truth = replay.Sc["truth"]
for m in N:
    pool = {y: [K[m][i] for i in lab if lab[i] == y] for y in (0, 1)}
    for k in range(DRAWS):
        r = random.Random(f"{m}-{k}")
        replay.Sc[f"{m}~{k}"] = {i: r.choice(pool[int(truth[i])]) for i in sorted(truth)}
if __name__ == "__main__":
    base = (
        {m: v["threshold"] for m, v in json.load(open("results/size.json"))["runs"].items()}
        if BIG
        else json.load(open("results/replay.json"))["thr"]
    )
    A = [f"{m}~{k}" for m in N for k in range(DRAWS)]
    thr = {a: base[a.split("~")[0]] for a in A}
    Z = ("LookBack", "Paragraph", "Task only")
    o = dict(thr={m: base[m] for m in N})
    with mp.Pool() as pool:
        for e in (0.5, 2):
            P = replay.run(pool, "test", 100, dict(err=e), thr, A)["policies"]
            f = P[f"LookBack/{A[0]}"]["fam"]
            o[str(e)] = dict(
                recall={z: float(np.mean([P[f"{z}/{a}"]["recall"] for a in A])) for z in Z},
                by_model={
                    m: {z: float(np.mean([P[f"{z}/{m}~{k}"]["recall"] for k in range(DRAWS)])) for z in Z}
                    for m in N
                },
            )
            for z in Z[1:]:
                d = np.array(
                    [
                        np.mean([P[f"LookBack/{a}"]["fam"][t] - P[f"{z}/{a}"]["fam"][t] for a in A])
                        for t in sorted(f)
                    ]
                )
                g = np.random.default_rng(1)
                b = d[g.integers(0, len(d), (10000, len(d)))].mean(1)
                o[str(e)]["minus " + z] = [float(d.mean()), *map(float, np.quantile(b, (0.025, 0.975)))]
    json.dump(o, open(f"results/ai_error_sessions{'_large' if BIG else ''}.json", "w"), indent=1)
    print(json.dumps(o, indent=1))
