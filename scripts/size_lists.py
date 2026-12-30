"""How often a list is shown in sessions without a target, for the three model sizes, with visited edits lowered or hidden."""

import json, multiprocessing as mp, numpy as np
import size_table as z, replay

if __name__ == "__main__":
    R = json.load(open("results/size.json"))["runs"]
    thr = {s: R[s]["threshold"] for s in z.ALL}
    o = {}
    with mp.Pool() as pool:
        for e in (0.5, 2):
            P = replay.run(pool, "test", 100, dict(err=e, strict=1), thr, z.ALL)["policies"]
            o[str(e)] = {
                k: {
                    n: dict(
                        recall=float(np.mean([P[f"{n}/{s}"]["recall"] for s in v])),
                        lists=float(np.mean([P[f"{n}/{s}"]["empty"] for s in v])),
                    )
                    for n in ("Task only", "LookBack", "LookBack strict")
                }
                for k, v in z.RUN.items()
            }
            if e == 0.5:
                o["template range, small, LookBack"] = [
                    float(f(np.mean([list(P[f"LookBack/{s}"]["fam"].values()) for s in z.RUN["small"]], 0)))
                    for f in (np.min, np.max)
                ]
    json.dump(o, open("results/size_lists.json", "w"), indent=1)
    print(json.dumps(o))
