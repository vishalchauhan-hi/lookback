"""Scores of trained classifiers on one of the three sets.

python scripts/score.py sessions main_17 main_29 main_43            # results/replay_<run>.json
python scripts/score.py free main_17 main_29 main_43 noq_17 base_17     # results/ext_scores.json
python scripts/score.py known main_17 main_29 main_43 noq_17 base_17    # results/known_scores.json
"""

from __future__ import annotations

import sys

from lookback.classifier import load_classifier, score
from lookback.corpus import ROOT, load_json, load_jsonl, save_json

# set -> pairs, batch size, longest input
SETS = {
    "sessions": ("data/replay_pairs.jsonl", 64, 256),
    "free": ("data/external.jsonl", 32, 512),
    "known": ("data/known.jsonl", 32, 512),
}
SHARED_FILE = {"free": "results/ext_scores.json", "known": "results/known_scores.json"}


def main() -> None:
    chosen, runs = sys.argv[1], sys.argv[2:]
    path, batch, longest = SETS[chosen]
    pairs = load_jsonl(path)
    ids = [p["id"] for p in pairs]
    for run in runs:
        values = score(*load_classifier(run), pairs, batch, longest, use_question=not run.startswith("noq"))
        scores = dict(zip(ids, values, strict=True))
        if chosen == "sessions":
            save_json(f"results/replay_{run}.json", scores)
        else:
            file = SHARED_FILE[chosen]
            earlier = load_json(file) if (ROOT / file).exists() else {}
            save_json(file, {**earlier, run: scores})
        print(run, len(scores), "pairs", flush=True)


if __name__ == "__main__":
    main()
