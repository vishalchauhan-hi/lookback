"""Time of the classifier on four CPU threads, without a GPU (Linux).

python scripts/size_cpu.py main_17 base_17 large_17     # results/size_cpu.json
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

from lookback.classifier import latency_ms, load_classifier
from lookback.corpus import load_jsonl, save_json

THREADS = 4


def cpu_name() -> str:
    lines = Path("/proc/cpuinfo").read_text().splitlines()
    return next(line.split(":")[1].strip() for line in lines if line.startswith("model name"))


def main() -> None:
    torch.set_num_threads(THREADS)
    pairs = [p for p in load_jsonl("data/pairs.jsonl") if p["split"] == "test"][:60]
    results = {"cpu": cpu_name(), "threads": THREADS}
    for run in sys.argv[1:]:
        classifier = load_classifier(run, device="cpu", torch_dtype=torch.float32)
        results[run] = {
            f"ms_batch{batch}": latency_ms(*classifier, pairs, batch, runs, warm_up=4)["median"]
            for batch, runs in ((1, 24), (16, 9))
        }
    save_json("results/size_cpu.json", results, indent=1)
    print(results)


if __name__ == "__main__":
    main()
