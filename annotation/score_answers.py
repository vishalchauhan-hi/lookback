"""Compare a second set of answers with the first labels, and score the models against them.

The sample is stratified: every "changed" pair was drawn, but only some of the
"same" pairs. Sample figures therefore say nothing about all 751 pairs until each
pair is weighted by the inverse of its chance to be drawn.

    python annotation/score_answers.py answers.csv [--second other.csv] [--output FILE]
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from make_sheet import ROOT, SAMPLE, read_pairs

ANSWERS = ("changed", "same", "unclear")
MODELS = ("main_17", "main_29", "main_43")
DRAWS = 5000


def read_answers(path: Path, expected: list[str]) -> dict[str, str]:
    """Answers by pair; stops if a pair is missing, unknown, doubled or still open."""
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    ids = [row["id"] for row in rows]
    if len(ids) != len(set(ids)) or set(ids) != set(expected):
        raise ValueError(f"{path}: the file does not hold each sampled pair exactly once")
    still_open = [row["id"] for row in rows if row["answer"] not in ANSWERS]
    if still_open:
        raise ValueError(f"{path}: {len(still_open)} pairs without an answer, first {still_open[0]}")
    return {row["id"]: row["answer"] for row in rows}


def confusion(first: np.ndarray, second: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """2 x 2 table; rows: first label, columns: second label, index 1 means "changed"."""
    table = np.zeros((2, 2))
    np.add.at(table, (first, second), weight)
    return table


def agreement(table: np.ndarray) -> float:
    return float(np.trace(table) / table.sum())


def cohen_kappa(table: np.ndarray) -> float:
    """Agreement beyond chance; nan when both raters use a single category."""
    share = table / table.sum()
    chance = float(share.sum(1) @ share.sum(0))
    return float("nan") if chance == 1 else (float(np.trace(share)) - chance) / (1 - chance)


def detection_scores(truth: np.ndarray, predicted: np.ndarray, weight: np.ndarray) -> dict[str, float]:
    """Precision, recall and F1 of "changed", and macro-F1."""
    (tn, fp), (fn, tp) = confusion(truth, predicted, weight)
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0
    f1_same = 2 * tn / (2 * tn + fp + fn) if tn + fp + fn else 0.0
    return {
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": f1,
        "macro_f1": (f1 + f1_same) / 2,
    }


def stratified_interval(statistic, strata: np.ndarray, seed: int = 7) -> list[float]:
    """95% bootstrap interval; pairs are redrawn within each stratum, as they were sampled."""
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(strata == value) for value in np.unique(strata)]
    values = [
        statistic(np.concatenate([rng.choice(group, len(group)) for group in groups])) for _ in range(DRAWS)
    ]
    return [float(v) for v in np.nanquantile(values, [0.025, 0.975])]


def compare(answers: dict[str, str], pairs: dict[str, dict], scores: dict[str, dict]) -> dict:
    """Everything that is reported about one annotator."""
    clear = [i for i in answers if answers[i] != "unclear"]
    first = np.array([pairs[i]["label"] for i in clear])
    given = np.array([int(answers[i] == "changed") for i in clear])
    drawn = np.bincount([pairs[i]["label"] for i in answers], minlength=2)
    total = np.bincount([p["label"] for p in pairs.values()], minlength=2)
    weight = (total / np.maximum(drawn, 1))[first]
    ones = np.ones(len(clear))
    sample_table, full_table = confusion(first, given, ones), confusion(first, given, weight)
    report = {
        "pairs": len(answers),
        "unclear": [i for i in answers if answers[i] == "unclear"],
        "drawn_of_total": {"same": [int(drawn[0]), int(total[0])], "changed": [int(drawn[1]), int(total[1])]},
        "confusion_rows_first_label_columns_answers_same_changed": sample_table.astype(int).tolist(),
        "sample": {"agreement": agreement(sample_table), "kappa": cohen_kappa(sample_table)},
        "weighted_to_all_pairs": {
            "agreement": agreement(full_table),
            "agreement_ci": stratified_interval(
                lambda i: agreement(confusion(first[i], given[i], weight[i])), first
            ),
            "kappa": cohen_kappa(full_table),
            "kappa_ci": stratified_interval(
                lambda i: cohen_kappa(confusion(first[i], given[i], weight[i])), first
            ),
        },
        "models_against_answers_weighted": {},
        "differences": [
            {
                "id": i,
                "question": pairs[i]["question"],
                "first": ANSWERS[1 - pairs[i]["label"]],
                "second": answers[i],
            }
            for i in clear
            if pairs[i]["label"] != int(answers[i] == "changed")
        ],
    }
    for name, model in scores.items():
        predicted = np.array([int(model[i] > 0.5) for i in clear])
        report["models_against_answers_weighted"][name] = detection_scores(given, predicted, weight)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("answers", type=Path)
    parser.add_argument("--second", type=Path, help="another file of answers")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "recheck.json")
    args = parser.parse_args()
    sample = json.loads(SAMPLE.read_text())
    pairs = {p["id"]: p for p in read_pairs()}
    stored = json.loads((ROOT / "results" / "ext_scores.json").read_text())
    scores = {name: stored[name] for name in MODELS}
    scores["rules"] = json.loads((ROOT / "results" / "ext_base.json").read_text())["rules"]
    answers = read_answers(args.answers, sample)
    report = {"answers": compare(answers, pairs, scores)}
    if args.second:
        other = read_answers(args.second, sample)
        report["second_answers"] = compare(other, pairs, scores)
        both = [i for i in sample if "unclear" not in (answers[i], other[i])]
        table = confusion(
            *(np.array([int(a[i] == "changed") for i in both]) for a in (answers, other)), np.ones(len(both))
        )
        report["between_answer_files"] = {
            "pairs": len(both),
            "table": table.astype(int).tolist(),
            "agreement": agreement(table),
            "kappa": cohen_kappa(table),
        }
    args.output.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
