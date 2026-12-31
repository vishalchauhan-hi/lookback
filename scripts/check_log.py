"""Second, separate calculation of the main results from results/session_log.jsonl.gz.

Uses none of the code of the simulation. It also counts what is shown in sessions without a target.

    python scripts/check_log.py       # writes results/check_log.json
"""

import gzip
import json
import random
from collections import defaultdict
from statistics import mean

RUNS = ("main_17", "main_29", "main_43")
SLOTS = 2
DRAWS = 10000
WITHOUT_SCORES = ("Recency", "Gaze only")
COMPARISONS = (
    ("LookBack", "Paragraph"),
    ("LookBack", "No gaze"),
    ("Error-aware", "LookBack"),
    ("LookBack, visited hidden", "LookBack"),
    ("LookBack, visited hidden", "Paragraph, visited hidden"),
)


def ranking_names(method: str) -> list[str]:
    """The rankings behind a method: three training runs, or one if no trained model is used."""
    if method in WITHOUT_SCORES or method.endswith("/rules"):
        return [method]
    return [f"{method}/{run}" for run in RUNS]


def recall_by_template(rows: list[dict], name: str) -> dict[str, float]:
    """Mean over sessions of a document, then over the documents of a template."""
    by_template = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if row["targets"]:
            found = set(row["ranked"][name][:SLOTS]) & set(row["targets"])
            by_template[row["template"]][row["doc"]].append(len(found) / len(row["targets"]))
    return {t: mean(mean(values) for values in docs.values()) for t, docs in by_template.items()}


def describe(rows: list[dict], method: str) -> tuple[dict[str, float], dict]:
    """Recall per template, and the figures of one method."""
    names = ranking_names(method)
    per_run = [recall_by_template(rows, name) for name in names]
    recall = {template: mean(run[template] for run in per_run) for template in per_run[0]}
    shown = [[row["ranked"][name][:SLOTS] for row in rows if not row["targets"]] for name in names]
    shows_something = [mean(bool(items) for items in lists) for lists in shown]
    other_items = [
        mean(len(set(row["ranked"][name][:SLOTS]) - set(row["targets"])) for row in rows) for name in names
    ]
    return recall, {
        "recall": mean(recall.values()),
        "other_items": mean(other_items),
        "empty_any": mean(shows_something),
        "empty_any_runs": shows_something,
        "empty_items": mean(mean(map(len, lists)) for lists in shown),
    }


def difference(ours: dict[str, float], other: dict[str, float], generator: random.Random) -> dict:
    """Mean difference with a 95 % bootstrap interval over templates."""
    gaps = [ours[template] - other[template] for template in sorted(ours)]
    draws = sorted(mean(generator.choices(gaps, k=len(gaps))) for _ in range(DRAWS))
    return {"mean": mean(gaps), "ci": [draws[250], draws[9750]]}


def check_against_simulation(result: dict, offset: float) -> None:
    with open("results/replay_more.json") as file:
        expected = json.load(file)["offset"][f"{offset:g}"]["s200"]
    for method in ("No gaze", "Paragraph", "LookBack", "Error-aware"):
        found = result["methods"][method]
        assert abs(found["recall"] - expected["recall"][method][0]) < 1e-9, method
        assert abs(found["other_items"] - expected["false"][method]) < 1e-9, method
    assert result["with_target"] == expected["with_target"]


def main() -> None:
    with gzip.open("results/session_log.jsonl.gz", "rt") as file:
        log = [json.loads(line) for line in file]
    results = {}
    for offset in (0.5, 2):
        rows = [row for row in log if row["offset"] == offset]
        rankings = rows[0]["ranked"]
        methods = [
            *WITHOUT_SCORES,
            *(name.removesuffix("/main_17") for name in rankings if name.endswith("/main_17")),
            *(name for name in rankings if name.endswith("/rules")),
        ]
        described = {method: describe(rows, method) for method in methods}
        generator = random.Random(1)
        result = results[str(offset)] = {
            "sessions": len(rows),
            "with_target": sum(bool(row["targets"]) for row in rows),
            "without_target": sum(not row["targets"] for row in rows),
            "without_target_but_needed_edit": sum(not row["targets"] and bool(row["needed"]) for row in rows),
            "methods": {method: figures for method, (_, figures) in described.items()},
            "diff": {
                f"{a} - {b}": difference(described[a][0], described[b][0], generator) for a, b in COMPARISONS
            },
        }
        check_against_simulation(result, offset)
        print(
            f"\noffset {offset}: {result['with_target']} sessions with a target, agrees with replay_more.json"
        )
        for method, row in result["methods"].items():
            print(
                f"{method:36s} recall {100 * row['recall']:6.2f}  other {row['other_items']:.3f}  "
                f"no target: shows something {100 * row['empty_any']:5.1f}%  items {row['empty_items']:.2f}"
            )
        for name, row in result["diff"].items():
            print(name, round(100 * row["mean"], 2), [round(100 * bound, 2) for bound in row["ci"]])
    with open("results/check_log.json", "w") as file:
        json.dump(results, file, indent=1)


if __name__ == "__main__":
    main()
