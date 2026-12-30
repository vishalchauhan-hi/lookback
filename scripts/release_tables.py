"""One flat table with every prediction, and the documents of every split.

python scripts/release_tables.py    # writes results/predictions.csv and data/splits.json
"""

from __future__ import annotations

import csv

from lookback.corpus import MODELS, ROOT, load_json, load_jsonl, save_json

RUNS = (*MODELS, "noq_17", "base_17")
LONG_NAMES = {"main": "deberta-small", "noq": "deberta-small-no-question", "base": "deberta-base"}
HEADER = "test split id question before after label model seed probability prediction".split()


def result(name: str) -> dict:
    return load_json(f"results/{name}.json")


def row(test: str, split: str, pair: dict, run: str, value: float) -> list:
    model, _, seed = run.partition("_")
    text = [pair[key] for key in ("id", "question", "before", "after", "label")]
    return [test, split, *text, LONG_NAMES.get(model, model), seed, round(float(value), 5), int(value > 0.5)]


def template_rows() -> list[list]:
    trained, baselines = {run: result(f"pred_{run}") for run in RUNS}, result("baselines")["pairs"]
    qwen, rows = result("qwen_sub"), []
    for p in load_jsonl("data/pairs.jsonl"):
        if p["split"] == "train":
            continue
        found = {run: trained[run][p["split"]][p["id"]] for run in RUNS}
        found |= {name: baselines[name][p["id"]] for name in ("rules", "detector", "tfidf")}
        if p["id"] in qwen:
            found["qwen"] = qwen[p["id"]][2]
        rows += [row("templates", p["split"], p, run, value) for run, value in found.items()]
    return rows


def free_text_rows(test: str, data: str, name: str) -> list[list]:
    scores, qwen = {**result(f"{name}_scores"), **result(f"{name}_base")}, result(f"{name}_qwen")
    return [
        row(test, "test", p, run, value)
        for p in load_jsonl(f"data/{data}.jsonl")
        for run, value in [*((run, s[p["id"]]) for run, s in scores.items()), ("qwen", qwen[p["id"]][2])]
    ]


def main() -> None:
    with (ROOT / "results/predictions.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(HEADER)
        writer.writerows(template_rows())
        writer.writerows(free_text_rows("free edits", "external", "ext"))
        writer.writerows(free_text_rows("known answers", "known", "known"))
    splits = {}
    for d in load_json("data/docs.json"):
        splits.setdefault(d["split"], {}).setdefault(d["family"], []).append(d["id"])
    save_json("data/splits.json", splits, indent=1)
    print({name: (len(t), "templates", sum(map(len, t.values())), "documents") for name, t in splits.items()})


if __name__ == "__main__":
    main()
