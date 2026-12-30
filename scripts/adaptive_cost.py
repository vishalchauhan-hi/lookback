"""Time and memory of the adaptive network: one session at a time on one CPU core, and on the GPU."""

import json, pickle, time, numpy as np, torch
import adaptive as A, adaptive_sim as Q

M = pickle.load(open("models/adaptive.pkl", "rb"))
f = M["net"][0]
n = A.Net(len(f["mu"]))
n.load_state_dict(f["w"])
n.eval()
torch.set_num_threads(1)
z = A.load("test", "0.5")
X = torch.tensor((A.inputs(z, 0) - f["mu"]) / f["sd"], dtype=torch.float32)
ss = z["session"]
ix = [np.where(ss == i)[0] for i in range(1000)]
o = {}
for d in ("cpu", "cuda"):
    m = n.to(d)
    torch.cuda.reset_peak_memory_stats()
    t = []
    with torch.no_grad():
        for i in ix:
            x = X[i].to(d)
            a = time.perf_counter()
            m(x)
            if d == "cuda":
                torch.cuda.synchronize()
            t.append(time.perf_counter() - a)
    o[d + "_ms"] = 1e3 * float(np.median(t[50:]))
o["gpu_mb"] = torch.cuda.max_memory_allocated() / 1e6
o["weights"] = sum(p.numel() for p in n.parameters())
o["train_gb"] = M["gb"]
o["train_s"] = [a["seconds"] for a in M["net"]]
D = [d for d in Q.R.D if Q.R.D[d]["split"] == "test"][:20]
t = time.perf_counter()
[Q.one((d, k, {})) for d in D for k in range(5)]
o["simulate_and_inputs_ms"] = 10 * (time.perf_counter() - t)
json.dump(o, open("results/adaptive_cost.json", "w"))
print(o)
