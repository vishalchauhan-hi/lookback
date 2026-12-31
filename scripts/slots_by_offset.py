"""Recall with one, two and three slots at gaze offsets of half a line and two lines.

Exploratory, except for two slots with all targets. Uses the ranked lists in results/session_log.jsonl.gz,
so no session is simulated again. A deleted sentence cannot be looked at, so every deletion that matters for
the task is a target; "in the text" and "deleted" give the recall of the two kinds of targets separately.

    python scripts/slots_by_offset.py       # writes results/slots_by_offset.json
"""

from __future__ import annotations

import gzip
import json

import numpy as np

from lookback.corpus import MODELS, ROOT, load_corpus, save_json
from lookback.stats import mean_and_interval, template_means

SLOTS = (1, 2, 3)
POLICIES = ("LookBack", "Paragraph", "No gaze")


def recall_of(rows: list[dict], policy: str, slots: int) -> np.ndarray:
    """Recall per model and template, over the sessions with a target."""
    runs = []
    for model in MODELS:
        means = template_means(
            (
                r["template"],
                r["doc"],
                len(set(r["ranked"][f"{policy}/{model}"][:slots]) & set(r["targets"])) / len(r["targets"]),
            )
            for r in rows
        )
        runs.append([means[t] for t in sorted(means)])
    return np.array(runs)


def compare(rows: list[dict], slots: int) -> dict:
    recall = {policy: recall_of(rows, policy, slots) for policy in POLICIES}
    result = {
        "sessions": len(rows),
        "targets": sum(len(r["targets"]) for r in rows),
        "recall": {p: float(v.mean()) for p, v in recall.items()},
    }
    for other in POLICIES[1:]:
        difference = recall["LookBack"] - recall[other]
        result[f"LookBack - {other}"] = {
            "mean_and_interval": mean_and_interval(difference.mean(0)),
            "ahead_in_pairs_of_template_and_run": int((difference > 0).sum()),
        }
    return result


def only(rows: list[dict], deleted: dict[str, set[int]], wanted: bool) -> list[dict]:
    """The sessions with their deleted targets only, or with the others only."""
    chosen = [{**r, "targets": [i for i in r["targets"] if (i in deleted[r["doc"]]) == wanted]} for r in rows]
    return [r for r in chosen if r["targets"]]


def missed_deletions(rows: list[dict], deleted: dict[str, set[int]]) -> dict:
    """One slot: how often only Paragraph shows a deleted target, and what LookBack shows instead."""
    only_paragraph = another_target = 0
    for row in rows:
        gone = set(row["targets"]) & deleted[row["doc"]]
        for run in MODELS:
            ours, theirs = (set(row["ranked"][f"{p}/{run}"][:1]) for p in ("LookBack", "Paragraph"))
            if theirs & gone and not ours & gone:
                only_paragraph += 1
                another_target += bool(ours & set(row["targets"]))
    return {
        "only Paragraph shows a deleted target": only_paragraph,
        "LookBack shows another target": another_target,
    }


def main() -> None:
    documents = load_corpus().docs
    deleted = {name: {i for i, t in enumerate(d["texts"][-1]) if not t} for name, d in documents.items()}
    with gzip.open(ROOT / "results/session_log.jsonl.gz", "rt") as file:
        rows = [json.loads(line) for line in file]
    results = {}
    for offset in sorted({r["offset"] for r in rows}):
        chosen = [r for r in rows if r["offset"] == offset and r["targets"]]
        results[f"offset {offset:g}, 1 slot, deleted targets missed"] = missed_deletions(chosen, deleted)
        for slots in SLOTS:
            name = f"offset {offset:g}, {slots} slot{'s' if slots > 1 else ''}"
            results[name] = compare(chosen, slots)
            results[f"{name}, in the text"] = compare(only(chosen, deleted, False), slots)
            results[f"{name}, deleted"] = compare(only(chosen, deleted, True), slots)
    save_json("results/slots_by_offset.json", results, indent=1)
    for name, row in results.items():
        if "recall" not in row:
            print(name, row)
            continue
        lead = [round(100 * v, 2) for v in row["LookBack - Paragraph"]["mean_and_interval"]]
        print(name, {p: round(100 * v, 2) for p, v in row["recall"].items()}, "lead over paragraph", lead)


if __name__ == "__main__":
    main()
