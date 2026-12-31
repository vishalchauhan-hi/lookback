"""A ranking rule without gaze, compared with LookBack after the main analysis. Exploratory.

The rule keeps the edits above the ranking threshold, as every policy with task scores does, puts deleted
sentences first and orders the rest by their latest edit. It benefits from the definition of a target: a
needed deletion is always one. Uses the ranked lists in results/session_log.jsonl.gz, so no session is
simulated again. "in the text" and "deleted" give the two kinds of targets separately. Also counts the targets
per session.

    python scripts/no_gaze_rule.py       # writes results/no_gaze_rule.json
"""

from __future__ import annotations

import gzip
import json
from collections import Counter

import numpy as np

from lookback.corpus import MODELS, ROOT, load_corpus, save_json
from lookback.stats import mean_and_interval, template_means

SLOTS = (1, 2, 3)
RULES = ("Deleted, then latest", "Latest", "Deleted, then LookBack")


def ranked(row: dict, model: str, policy: str, deleted: set[int]) -> list[int]:
    """The list of a stored policy, or of one of the rules made from the stored lists."""
    if policy not in RULES:
        return row["ranked"][f"{policy}/{model}"]
    source = "LookBack" if policy.endswith("LookBack") else "No gaze"
    relevant = row["ranked"][f"{source}/{model}"]
    order = relevant if source == "LookBack" else row["ranked"]["Recency"]
    place = {item: number for number, item in enumerate(order)}
    if policy == "Latest":
        return sorted(relevant, key=place.__getitem__)
    return sorted(relevant, key=lambda item: (item not in deleted, place[item]))


def recall_of(rows: list[dict], policy: str, slots: int, deleted: dict[str, set[int]]) -> np.ndarray:
    """Recall per model and template, over the sessions with a target."""
    runs = []
    for model in MODELS:
        means = template_means(
            (
                r["template"],
                r["doc"],
                len(set(ranked(r, model, policy, deleted[r["doc"]])[:slots]) & set(r["targets"]))
                / len(r["targets"]),
            )
            for r in rows
        )
        runs.append([means[t] for t in sorted(means)])
    return np.array(runs)


def compare(rows: list[dict], slots: int, deleted: dict[str, set[int]]) -> dict:
    policies = ("LookBack", "Paragraph", "No gaze", *RULES)
    recall = {policy: recall_of(rows, policy, slots, deleted) for policy in policies}
    result = {"recall": {p: float(v.mean()) for p, v in recall.items()}}
    for ours, other in (("LookBack", RULES[0]), ("LookBack", RULES[1]), (RULES[2], RULES[0])):
        difference = (recall[ours] - recall[other]).mean(0)
        result[f"{ours} - {other}"] = mean_and_interval(difference)
    return result


def only(rows: list[dict], deleted: dict[str, set[int]], wanted: bool) -> list[dict]:
    """The sessions with their deleted targets only, or with the others only."""
    chosen = [{**r, "targets": [i for i in r["targets"] if (i in deleted[r["doc"]]) == wanted]} for r in rows]
    return [r for r in chosen if r["targets"]]


def main() -> None:
    documents = load_corpus().docs
    deleted = {name: {i for i, t in enumerate(d["texts"][-1]) if not t} for name, d in documents.items()}
    with gzip.open(ROOT / "results/session_log.jsonl.gz", "rt") as file:
        rows = [json.loads(line) for line in file]
    first = [r for r in rows if r["offset"] == rows[0]["offset"]]
    counts = Counter(len(r["targets"]) for r in first)
    results = {
        "sessions": len(first),
        "sessions by number of targets": {str(n): counts[n] for n in sorted(counts)},
        "share with more than two targets": sum(v for n, v in counts.items() if n > 2) / len(first),
    }
    for offset in sorted({r["offset"] for r in rows}):
        chosen = [r for r in rows if r["offset"] == offset and r["targets"]]
        for slots in SLOTS:
            name = f"offset {offset:g}, {slots} slot{'s' if slots > 1 else ''}"
            row = results[name] = compare(chosen, slots, deleted)
            lead = [round(100 * v, 2) for v in row[f"LookBack - {RULES[0]}"]]
            print(name, {p: round(100 * v, 2) for p, v in row["recall"].items()}, "LookBack minus rule", lead)
            results[f"{name}, in the text"] = compare(only(chosen, deleted, False), slots, deleted)
            results[f"{name}, deleted"] = compare(only(chosen, deleted, True), slots, deleted)
    save_json("results/no_gaze_rule.json", results, indent=1)
    print(results["sessions by number of targets"], results["share with more than two targets"])


if __name__ == "__main__":
    main()
