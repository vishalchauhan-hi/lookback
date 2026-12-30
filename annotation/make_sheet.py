"""Build the page on which a person checks 200 labels of the free-edit test.

The sample holds all pairs labelled "changed" and a random draw from the rest.
The page contains questions and texts only: no labels, no predictions and no
hint of how the sample was drawn.

    python annotation/make_sheet.py label_check.html
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAIRS = ROOT / "data" / "external.jsonl"
SAMPLE = ROOT / "annotation" / "sample.json"
SHEET = ROOT / "annotation" / "sheet.html"
SAMPLE_SIZE = 200
SEED = 20261231
QUESTION_ORDER = "tgpwcnqy"


def read_pairs(path: Path = PAIRS) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def draw_sample(pairs: list[dict], size: int = SAMPLE_SIZE, seed: int = SEED) -> list[dict]:
    """All positives plus random negatives, grouped by text so that each text is read once."""
    rng = random.Random(seed)
    positives = [p for p in pairs if p["label"] == 1]
    negatives = [p for p in pairs if p["label"] == 0]
    if len(positives) > size:
        raise ValueError(f"{len(positives)} positives do not fit into a sample of {size}")
    sample = positives + rng.sample(negatives, size - len(positives))
    events = sorted({p["event"] for p in sample})
    rng.shuffle(events)
    rank = {event: i for i, event in enumerate(events)}
    return sorted(sample, key=lambda p: (rank[p["event"]], QUESTION_ORDER.index(p["slot"])))


def page_items(sample: list[dict]) -> list[dict]:
    """The only fields that reach the page."""
    return [{"id": p["id"], "q": p["question"], "a": p["docb"], "b": p["doc"]} for p in sample]


def render(sample: list[dict]) -> str:
    data = json.dumps(page_items(sample), ensure_ascii=False).replace("</", "<\\/")
    template = SHEET.read_text()
    if template.count("/*DATA*/[]") != 1:
        raise ValueError("the page template needs exactly one data placeholder")
    return template.replace("/*DATA*/[]", data)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    sample = draw_sample(read_pairs())
    SAMPLE.write_text(json.dumps([p["id"] for p in sample], indent=0) + "\n")
    args.output.write_text(render(sample))
    print(f"{len(sample)} pairs from {len({p['event'] for p in sample})} texts -> {args.output}")


if __name__ == "__main__":
    main()
