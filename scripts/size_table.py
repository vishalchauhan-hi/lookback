"""Small, base and large DeBERTa compared, mean and SD over three seeds. PYTHONPATH=scripts python scripts/size_table.py"""

import json, os, multiprocessing as mp, numpy as np
import replay

L = lambda f: json.load(open(f"results/{f}.json"))
rows = lambda f: [json.loads(l) for l in open(f"data/{f}.jsonl")]
RUN = {
    "small": ["main_17", "main_29", "main_43"],
    "base": ["base_17", "base_29", "base_43"],
    "large": ["large_17", "large_29", "large_43"],
}
ALL = sum(RUN.values(), [])
SZ = {t: L("size_" + t) for t in ALL if os.path.exists(f"results/size_{t}.json")}
for t in SZ:
    if t[:4] != "main":
        replay.Sc[t] = SZ[t]["replay"]


def met(P, s):
    y = np.array([p["label"] for p in P], bool)
    h = np.array([s[p["id"]] for p in P]) > 0.5
    tp, fp, fn, tn = (y & h).sum(), (~y & h).sum(), (y & ~h).sum(), (~y & ~h).sum()
    f = 2 * tp / (2 * tp + fp + fn)
    return dict(
        macro=(f + 2 * tn / (2 * tn + fp + fn)) / 2, prec=tp / max(1, tp + fp), rec=tp / (tp + fn), f1=f
    )


if __name__ == "__main__":
    T = [p for p in rows("pairs") if p["split"] == "test"]
    o = {}
    C = (0.05, 0.1, 0.2, 0.3, 0.5, 0.7)
    with mp.Pool() as pool:
        dv = {c: replay.run(pool, "dev", 30, {}, {s: c for s in ALL}, ALL)["policies"] for c in C}
        thr = {s: max(C, key=lambda c: (round(dv[c][f"LookBack/{s}"]["recall"], 4), c)) for s in ALL}
        te = {e: replay.run(pool, "test", 100, dict(err=e), thr, ALL)["policies"] for e in (0.5, 2)}
    for s in ALL:
        pr = L("pred_" + s)
        o[s] = dict(
            test=met(T, pr["test"]),
            known=met(rows("known"), SZ[s]["known"]),
            free=met(rows("external"), SZ[s]["external"]),
            threshold=thr[s],
            dev_f1=pr["dev_f1"],
            train_s=pr["seconds"],
            train_gb=pr["peak_gb"],
            params_m=SZ[s]["params_m"],
            ms1=SZ[s]["ms_batch1"]["median"],
            ms16=SZ[s]["ms_batch16"]["median"],
            infer_gb=SZ[s]["inference_peak_gb"],
            sessions={
                str(e): {z: te[e][f"{z}/{s}"]["recall"] for z in ("LookBack", "Paragraph", "Task only")}
                for e in te
            },
        )

    def agg(v):
        return (
            {k: agg([x[k] for x in v]) for k in v[0]}
            if isinstance(v[0], dict)
            else [float(np.mean(v)), float(np.std(v, ddof=1))]
        )

    r = dict(runs=o, size={z: agg([o[t] for t in RUN[z]]) for z in RUN})
    json.dump(r, open("results/size.json", "w"), indent=1, default=float)
    for z, a in r["size"].items():
        print(z)
        for k, v in a.items():
            print(
                "  ",
                k,
                {
                    i: [round(q, 3) for q in j]
                    if isinstance(j, list)
                    else {x: [round(q, 3) for q in w] for x, w in j.items()}
                    for i, j in v.items()
                }
                if isinstance(v, dict)
                else [round(q, 3) for q in v],
            )
