"""Exploratory: does the 256-token limit cause the missed changes? The same models with 512 tokens.

python scripts/long_input.py        # writes results/long_input.json
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score

from lookback.classifier import edit_text, load_classifier, score
from lookback.corpus import SEEDS, load_json, load_jsonl, save_json

STORED = {"known": "results/known_scores.json", "external": "results/ext_scores.json"}
LIMITS = (256, 512)


def quality(y: np.ndarray, found: np.ndarray, chosen: np.ndarray) -> dict[str, float]:
    y, found = y[chosen], found[chosen]
    return {
        "n": len(y),
        "pos": int(y.sum()),
        "f1": round(float(f1_score(y, found, average="macro")), 3),
        "rec": round(float(found[y == 1].mean()), 3),
        "prec": round(float(y[found == 1].mean()), 3),
    }


def main() -> None:
    results = {}
    for name, stored_file in STORED.items():
        pairs, stored = load_jsonl(f"data/{name}.jsonl"), load_json(stored_file)
        y = np.array([p["label"] for p in pairs])
        results[name] = {}
        for seed in SEEDS:
            tokenizer, model = load_classifier(f"main_{seed}")
            tokens = np.array([len(tokenizer(p["question"], edit_text(p))["input_ids"]) for p in pairs])
            cut = tokens > LIMITS[0]
            run = {}
            for limit in LIMITS:
                values = np.array(
                    score(tokenizer, model, pairs, 32, limit, autocast=False, truncation="only_second")
                )
                found = (values > 0.5).astype(int)
                groups = {"all": np.ones(len(y), bool), "cut": cut, "fits": ~cut}
                run[limit] = {group: quality(y, found, chosen) for group, chosen in groups.items()}
                run[f"p{limit}"] = values.tolist()
                print(name, seed, limit, "tokens:", run[limit], flush=True)
            before = np.array([stored[f"main_{seed}"][p["id"]] for p in pairs])
            print("  largest difference to the stored scores", np.abs(np.array(run["p512"]) - before).max())
            results[name][seed] = run
        results[name]["ids"] = [p["id"] for p in pairs]
    save_json("results/long_input.json", results)


if __name__ == "__main__":
    main()
