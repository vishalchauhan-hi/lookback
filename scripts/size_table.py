"""DeBERTa small, base and large compared: mean and SD over three training seeds.

python scripts/size_table.py        # writes results/size.json
"""

from __future__ import annotations

import numpy as np

from lookback.corpus import SEEDS, Corpus, load_corpus, load_json, load_jsonl, save_json
from lookback.reading import Settings
from lookback.session import Workers
from replay import TEST_SESSIONS, choose_thresholds, run

RUNS = {
    size: tuple(f"{name}_{seed}" for seed in SEEDS)
    for size, name in (("small", "main"), ("base", "base"), ("large", "large"))
}
ALL_RUNS = sum(RUNS.values(), ())
OFFSETS = (0.5, 2)


def corpus_with_sizes(measured: dict[str, dict]) -> Corpus:
    corpus = load_corpus()
    corpus.scores |= {name: measured[name]["replay"] for name in RUNS["base"] + RUNS["large"]}
    return corpus


def detection(pairs: list[dict], scores: dict[str, float]) -> dict[str, float]:
    """Macro-F1, and precision, recall and F1 of "changed", at a cutoff of 0.5."""
    y = np.array([p["label"] for p in pairs], bool)
    found = np.array([scores[p["id"]] for p in pairs]) > 0.5
    tp, fp = (y & found).sum(), (~y & found).sum()
    fn, tn = (y & ~found).sum(), (~y & ~found).sum()
    f1 = 2 * tp / (2 * tp + fp + fn)
    return {
        "macro": float((f1 + 2 * tn / (2 * tn + fp + fn)) / 2),
        "prec": float(tp / max(1, tp + fp)),
        "rec": float(tp / (tp + fn)),
        "f1": float(f1),
    }


def mean_and_sd(values: list) -> dict | list[float]:
    """Merges equal dictionaries of numbers into [mean, SD]."""
    if isinstance(values[0], dict):
        return {key: mean_and_sd([v[key] for v in values]) for key in values[0]}
    return [float(np.mean(values)), float(np.std(values, ddof=1))]


def main() -> None:
    measured = {name: load_json(f"results/size_{name}.json") for name in ALL_RUNS}
    test = [p for p in load_jsonl("data/pairs.jsonl") if p["split"] == "test"]
    known, free = load_jsonl("data/known.jsonl"), load_jsonl("data/external.jsonl")
    with Workers(corpus_with_sizes(measured)) as workers:
        thresholds = choose_thresholds(workers, ALL_RUNS)
        sessions = {
            offset: run(workers, "test", TEST_SESSIONS, Settings(offset=offset), thresholds)["policies"]
            for offset in OFFSETS
        }
    results = {}
    for name in ALL_RUNS:
        size, training = measured[name], load_json(f"results/pred_{name}.json")
        results[name] = {
            "test": detection(test, training["test"]),
            "known": detection(known, size["known"]),
            "free": detection(free, size["external"]),
            "threshold": thresholds[name],
            "dev_f1": training["dev_f1"],
            "train_s": training["seconds"],
            "train_gb": training["peak_gb"],
            "params_m": size["params_m"],
            "ms1": size["ms_batch1"]["median"],
            "ms16": size["ms_batch16"]["median"],
            "infer_gb": size["inference_peak_gb"],
            "sessions": {
                str(offset): {
                    p: found[f"{p}/{name}"]["recall"] for p in ("LookBack", "Paragraph", "Task only")
                }
                for offset, found in sessions.items()
            },
        }
    by_size = {size: mean_and_sd([results[name] for name in names]) for size, names in RUNS.items()}
    save_json("results/size.json", {"runs": results, "size": by_size}, indent=1)
    for size, values in by_size.items():
        print(
            size, "known answers", values["known"]["macro"], "recall", values["sessions"]["0.5"]["LookBack"]
        )


if __name__ == "__main__":
    main()
