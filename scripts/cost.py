"""Input length, latency and memory of the small classifier, and of Qwen answering twice.

python scripts/cost.py ["note about the machine"]       # writes results/cost.json
"""

from __future__ import annotations

import sys
import time

import numpy as np
import torch

from lookback.classifier import edit_text, latency_ms, load_classifier
from lookback.corpus import load_jsonl, save_json
from lookback.qwen import ANSWER_TOKENS, Qwen, answer_request

RUN = "main_17"
CPU_THREADS = 4


def token_counts(tokenizer, pairs: list[dict]) -> np.ndarray:
    return np.array([len(tokenizer(p["question"], edit_text(p))["input_ids"]) for p in pairs])


def main() -> None:
    pairs = load_jsonl("data/pairs.jsonl")
    test = [p for p in pairs if p["split"] == "test"][:400]
    results = {}
    for device, runs in (("cuda", 45), ("cpu", 15)):
        if device == "cpu":
            torch.set_num_threads(CPU_THREADS)
        tokenizer, model = load_classifier(RUN, device, torch_dtype=torch.float32)
        if device == "cuda":
            for key, chosen in (
                ("tokens", pairs),
                ("tokens_external", load_jsonl("data/external.jsonl")),
                ("tokens_known", load_jsonl("data/known.jsonl")),
            ):
                counts = token_counts(tokenizer, chosen)
                results[key] = {"median": float(np.median(counts)), "max": int(counts.max())}
                results[key]["over256"] = int((counts > 256).sum())
            torch.cuda.reset_peak_memory_stats()
            results["params_m"] = sum(p.numel() for p in model.parameters()) / 1e6
        for batch in (1, 16):
            results[f"small_{device}_batch{batch}_ms"] = latency_ms(tokenizer, model, test, batch, runs, 5)
        if device == "cuda":
            results["small_gpu_peak_gb"] = torch.cuda.max_memory_allocated() / 1e9
        del model
        torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    qwen, times = Qwen(), []
    for p in test[:25]:
        start = time.perf_counter()
        for document in (p["docb"], p["doc"]):
            qwen.reply([answer_request(document, p["question"])], ANSWER_TOKENS, batch=1)
        times.append(1000 * (time.perf_counter() - start))
    times = times[5:]
    results["qwen_two_answers_ms"] = {
        "median": float(np.median(times)),
        "p90": float(np.quantile(times, 0.9)),
    }
    results["qwen_gpu_peak_gb"] = torch.cuda.max_memory_allocated() / 1e9
    results["gpu"] = torch.cuda.get_device_name(0)
    results["note"] = " ".join(sys.argv[1:])
    save_json("results/cost.json", results, indent=1)
    print(results)


if __name__ == "__main__":
    main()
