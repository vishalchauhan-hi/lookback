"""Scores of all model sizes on every set, and their time and memory on the GPU.

python scripts/size_eval.py main_17 base_17 large_17    # results/size_<run>.json
"""

from __future__ import annotations

import sys

import torch

from lookback.classifier import latency_ms, load_classifier, score
from lookback.corpus import load_jsonl, save_json

# name in the results file -> file, batch size, longest input
SETS = {"known": ("known", 32, 512), "external": ("external", 32, 512), "replay": ("replay_pairs", 64, 256)}


def main() -> None:
    timed = [p for p in load_jsonl("data/pairs.jsonl") if p["split"] == "test"][:120]
    sets = {name: (load_jsonl(f"data/{file}.jsonl"), *limits) for name, (file, *limits) in SETS.items()}
    for run in sys.argv[1:]:
        tokenizer, model = load_classifier(run, torch_dtype=torch.float32)
        costs = {"params_m": sum(p.numel() for p in model.parameters()) / 1e6}
        scores = {}
        for name, (pairs, batch, longest) in sets.items():
            found = score(tokenizer, model, pairs, batch, longest)
            scores[name] = dict(zip([p["id"] for p in pairs], found, strict=True))
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        for batch in (1, 16):
            costs[f"ms_batch{batch}"] = latency_ms(tokenizer, model, timed, batch, runs=100, warm_up=10)
        costs["inference_peak_gb"] = torch.cuda.max_memory_allocated() / 1e9
        save_json(f"results/size_{run}.json", {**costs, **scores})
        print(run, costs, flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
