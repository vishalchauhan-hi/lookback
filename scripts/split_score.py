"""Exploratory: score every changed passage alone and keep the highest score, instead of one pass over
all changed sentences together.

    python scripts/split_score.py       # writes results/split_score.json
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score

from lookback.classifier import load_classifier, score
from lookback.corpus import SEEDS, load_json, load_jsonl, save_json
from lookback.passages import changed_passages

STORED = {"known": "results/known_scores.json", "external": "results/ext_scores.json"}
KINDS = ("one", "two", "one+rewrite")
DRAWS = 2000


def macro_f1(y: np.ndarray, found: np.ndarray) -> float:
    return f1_score(y, found, average="macro")


def single_passages(pairs: list[dict]) -> tuple[list[dict], np.ndarray]:
    """One pair per changed passage, and the index of the pair that it comes from."""
    passages, owner = [], []
    for j, p in enumerate(pairs):
        for old, new in changed_passages(p["docb"], p["doc"]):
            passages.append({**p, "before": old or "(no text)", "after": new or "(deleted)"})
            owner.append(j)
    return passages, np.array(owner)


def bootstrap_gain(y: np.ndarray, source: np.ndarray, together: list, alone: list) -> list[float]:
    """Mean gain in macro-F1 over the runs, with a 95% interval over the source texts."""

    def gain(chosen) -> float:
        return np.mean(
            [
                macro_f1(y[chosen], b[chosen]) - macro_f1(y[chosen], a[chosen])
                for a, b in zip(together, alone, strict=True)
            ]
        )

    members = [np.where(source == s)[0] for s in np.unique(source)]
    rng = np.random.default_rng(7)
    drawn = [
        gain(np.concatenate([members[k] for k in rng.integers(0, len(members), len(members))]))
        for _ in range(DRAWS)
    ]
    return [float(gain(slice(None))), *map(float, np.quantile(drawn, [0.025, 0.975]))]


def main() -> None:
    results = {}
    for name, stored_file in STORED.items():
        pairs, stored = load_jsonl(f"data/{name}.jsonl"), load_json(stored_file)
        y = np.array([p["label"] for p in pairs])
        passages, owner = single_passages(pairs)
        print(name, len(pairs), "pairs,", len(passages), "passages")
        results[name], together, alone = {}, [], []
        for seed in SEEDS:
            values = score(*load_classifier(f"main_{seed}"), passages, 32, 512, autocast=False)
            highest = np.zeros(len(pairs))
            np.maximum.at(highest, owner, np.array(values))
            whole = np.array([stored[f"main_{seed}"][p["id"]] for p in pairs])
            run = {}
            for variant, scores in (("together", whole), ("one_by_one", highest)):
                found = (scores > 0.5).astype(int)
                run[variant] = {
                    "f1": float(macro_f1(y, found)),
                    "prec": float(y[found == 1].mean()),
                    "rec": float(found[y == 1].mean()),
                }
            print(name, seed, run, flush=True)
            results[name][seed] = {**run, "p": highest.tolist()}
            together.append(whole > 0.5)
            alone.append(highest > 0.5)
        source = np.array([p["source"] for p in pairs])
        results[name]["diff"] = bootstrap_gain(y, source, together, alone)
        print("one by one minus together", results[name]["diff"])
        if name == "known":
            kind = np.array([p["kind"] for p in pairs])
            results[name]["missed"] = {
                k: [
                    float(np.mean([1 - found[(y == 1) & (kind == k)].mean() for found in runs]))
                    for runs in (together, alone)
                ]
                for k in KINDS
            }
    save_json("results/split_score.json", results)


if __name__ == "__main__":
    main()
