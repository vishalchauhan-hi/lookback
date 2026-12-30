"""Task scores for the documents of Adaptive LookBack from classifiers that never saw their template.

Five more classifiers per seed, each trained without one template per document type, score the training
documents of those templates. The classifier of train.py scores the new templates of the final test.

    python scripts/train_fold.py 17     # writes results/adaptive_scores_17.json
"""

from __future__ import annotations

import sys

import torch

from lookback.classifier import MAX_TOKENS, Trainer, load_classifier, macro_f1, score
from lookback.corpus import load_jsonl, save_json

FOLDS = 5


def fold_of(family: str) -> int:
    """Templates are numbered within a document type: maintenance-0, maintenance-1, ..."""
    return int(family[-1])


def main() -> None:
    seed = int(sys.argv[1])
    pairs, documents = load_jsonl("data/pairs.jsonl"), load_jsonl("data/adaptive_pairs.jsonl")
    dev = [p for p in pairs if p["split"] == "dev"]
    fresh = [p for p in documents if p["split"] == "fresh"]
    found = score(*load_classifier(f"main_{seed}"), fresh, batch=64, max_tokens=MAX_TOKENS)
    scores = dict(zip([p["id"] for p in fresh], found, strict=True))
    for fold in range(FOLDS):
        train = [p for p in pairs if p["split"] == "train" and fold_of(p["family"]) != fold]
        held_out = [p for p in documents if p["fold"] == fold]
        result = Trainer("small", seed).fit(train, dev, held_out)
        scores.update(zip([p["id"] for p in held_out], result["test"], strict=True))
        print(
            seed, "fold", fold, "held-out macro-F1", round(macro_f1(held_out, result["test"]), 4), flush=True
        )
        torch.cuda.empty_cache()
    if len(scores) != len(documents):
        raise ValueError(f"{len(documents) - len(scores)} pairs have no score")
    save_json(f"results/adaptive_scores_{seed}.json", scores)


if __name__ == "__main__":
    main()
