"""Time and memory of the adaptive network, one session at a time, on one CPU core and on the GPU.

python scripts/adaptive_cost.py     # writes results/adaptive_cost.json
"""

from __future__ import annotations

import time

import numpy as np
import torch

import adaptive_sim
from adaptive import Net, load, load_models
from lookback.corpus import load_adaptive_corpus, save_json
from lookback.inputs import transform


def median_ms(net: Net, sessions: list[torch.Tensor], device: str) -> float:
    net, times = net.to(device), []
    with torch.no_grad():
        for x in sessions:
            x = x.to(device)
            start = time.perf_counter()
            net(x)
            if device == "cuda":
                torch.cuda.synchronize()
            times.append(time.perf_counter() - start)
    return 1000 * float(np.median(times[50:]))


def main() -> None:
    torch.set_num_threads(1)
    models, data = load_models(), load("test", "0.5")
    fitted = models["net"][0]
    net = Net(len(fitted["mu"]))
    net.load_state_dict(fitted["w"])
    net.eval()
    x = (transform(data["X"], data["p"][:, 0]) - fitted["mu"]) / fitted["sd"]
    x = torch.tensor(x, dtype=torch.float32)
    sessions = [x[data["session"] == i] for i in range(1000)]
    results = {f"{device}_ms": median_ms(net, sessions, device) for device in ("cpu", "cuda")}
    results["gpu_mb"] = torch.cuda.max_memory_allocated() / 1e6
    results["weights"] = sum(p.numel() for p in net.parameters())
    results["train_gb"] = models["gb"]
    results["train_s"] = [run["seconds"] for run in models["net"]]
    corpus = load_adaptive_corpus()
    start = time.perf_counter()
    for doc_id in corpus.in_split("test")[:20]:
        for number in range(5):
            adaptive_sim.observe(corpus, doc_id, number, "0.5")
    results["simulate_and_inputs_ms"] = 1000 * (time.perf_counter() - start) / 100
    save_json("results/adaptive_cost.json", results)
    print(results)


if __name__ == "__main__":
    main()
