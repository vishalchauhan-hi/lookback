"""Weights of the adaptive network of seed 17 for the browser page."""

import json, pickle
import adaptive as A

f = pickle.load(open("models/adaptive.pkl", "rb"))
n = f["net"][0]
r = lambda a: [[round(float(v), 5) for v in x] for x in a]
json.dump(
    dict(
        mu=[float(v) for v in n["mu"]],
        sd=[float(v) for v in n["sd"]],
        cut=f["theta"]["net"][0][1],
        w=[
            [r(n["w"][f"f.{k}.weight"].numpy()), [round(float(v), 5) for v in n["w"][f"f.{k}.bias"].numpy()]]
            for k in (0, 3, 6)
        ],
    ),
    open("results/adaptive_net_17.json", "w"),
)
print("EXPORT DONE", f["theta"]["net"][0])
