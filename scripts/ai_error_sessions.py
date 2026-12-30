"""The 10,000 sessions with the errors that the classifier makes on text by a language model.

Task scores are drawn from the scores of the same classifier on the test with known answers, from the
pairs with the same true label.

    python scripts/ai_error_sessions.py         # results/ai_error_sessions.json
    python scripts/ai_error_sessions.py large   # results/ai_error_sessions_large.json
"""

from __future__ import annotations

import random
import sys

import numpy as np

from lookback.corpus import SEEDS, Corpus, load_corpus, load_json, load_jsonl, save_json
from lookback.reading import Settings
from lookback.session import Workers
from lookback.stats import mean_and_interval
from replay import TEST_SESSIONS, run

DRAWS = 5  # sets of drawn scores per classifier
POLICIES = ("LookBack", "Paragraph", "Task only")


def add_drawn_scores(corpus: Corpus, known_scores: dict[str, dict[str, float]]) -> None:
    label = {p["id"]: p["label"] for p in load_jsonl("data/known.jsonl")}
    truth = corpus.scores["truth"]
    for model, scores in known_scores.items():
        by_label = {y: [scores[i] for i in label if label[i] == y] for y in (0, 1)}
        for draw in range(DRAWS):
            rng = random.Random(f"{model}-{draw}")
            corpus.scores[f"{model}~{draw}"] = {i: rng.choice(by_label[int(truth[i])]) for i in sorted(truth)}


def main() -> None:
    large = "large" in sys.argv
    models = [f"{'large' if large else 'main'}_{seed}" for seed in SEEDS]
    if large:
        known = {m: load_json(f"results/size_{m}.json")["known"] for m in models}
        thresholds = {m: load_json("results/size.json")["runs"][m]["threshold"] for m in models}
    else:
        stored = load_json("results/known_scores.json")
        known = {m: stored[m] for m in models}
        thresholds = {m: load_json("results/replay.json")["thr"][m] for m in models}
    corpus = load_corpus()
    add_drawn_scores(corpus, known)
    draws = {m: [f"{m}~{draw}" for draw in range(DRAWS)] for m in models}
    every = sum(draws.values(), [])
    thresholds_of_draws = {name: thresholds[name.split("~")[0]] for name in every}
    results = {"thr": thresholds}
    with Workers(corpus) as workers:
        for offset in (0.5, 2):
            settings = Settings(offset=offset)
            found = run(workers, "test", TEST_SESSIONS, settings, thresholds_of_draws)["policies"]

            def recall(policy: str, names: list[str], found=found) -> float:
                return float(np.mean([found[f"{policy}/{name}"]["recall"] for name in names]))

            results[str(offset)] = part = {
                "recall": {p: recall(p, every) for p in POLICIES},
                "by_model": {m: {p: recall(p, draws[m]) for p in POLICIES} for m in models},
            }
            by_template = {p: [found[f"{p}/{name}"]["fam"] for name in every] for p in POLICIES}
            table = {
                p: np.array([[f[t] for t in sorted(f)] for f in rows]) for p, rows in by_template.items()
            }
            for other in POLICIES[1:]:
                gap = (table["LookBack"] - table[other]).mean(0)
                part[f"minus {other}"] = mean_and_interval(gap, draws=10_000, seed=1)
    save_json(f"results/ai_error_sessions{'_large' if large else ''}.json", results, indent=1)
    print(results)


if __name__ == "__main__":
    main()
