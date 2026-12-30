import json, numpy as np

r = json.load(open("results/replay.json"))["main"]
p = r["policies"]
N = ["main_17", "main_29", "main_43"]
F = sorted(p["Recency"]["fam"])
rng = np.random.default_rng(7)
I = rng.integers(0, 10, (5000, 10))


def fam(z, s):
    k = [f"{z}/{n}" for n in s] if s else [z]
    return np.mean([[p[a]["fam"][f] for f in F] for a in k], 0)


def g(z, s, f):
    k = [f"{z}/{n}" for n in s] if s else [z]
    return np.mean([p[a][f] for a in k])


out = {}
for lab, s in (("model", N), ("rules", ["rules"]), ("truth", ["truth"])):
    print("==", lab)
    for z in (
        "Task only",
        "Position",
        "Paragraph",
        "Arrival",
        "LookBack",
        "Error-aware",
        "Task only B1",
        "Paragraph B1",
        "LookBack B1",
        "Task only B3",
        "Paragraph B3",
        "LookBack B3",
        "Position strict",
        "Paragraph strict",
        "LookBack strict",
    ):
        a = fam(z, s)
        print(
            f"{z:18} recall {a.mean():.3f} false {g(z, s, 'false'):.2f} shown {g(z, s, 'shown'):.2f} emptyalert {g(z, s, 'empty'):.2f}"
        )
    for a, b in (
        ("LookBack", "Paragraph"),
        ("LookBack", "Task only"),
        ("LookBack", "Error-aware"),
        ("LookBack strict", "Paragraph strict"),
        ("LookBack strict", "Task only"),
        ("LookBack B1", "Paragraph B1"),
    ):
        d = fam(a, s) - fam(b, s)
        q = np.quantile(d[I].mean(1), [0.025, 0.975])
        out[f"{lab}|{a}|{b}"] = [d.mean(), *q]
        lo = [np.delete(d, i).mean() for i in range(10)]
        print(
            f"  {a} - {b}: {100 * d.mean():.1f} [{100 * q[0]:.1f},{100 * q[1]:.1f}] families>0: {(d > 0).sum()}/10 leave-one-out {100 * min(lo):.1f}-{100 * max(lo):.1f}"
        )
for z in ("Recency", "Gaze only", "Oracle"):
    print(z, p[z]["recall"], p[z]["false"])
print(r["visits"], r["nt"], r["cand"])
json.dump(out, open("results/summary.json", "w"))
