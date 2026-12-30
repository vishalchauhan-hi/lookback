"""Documents, screen layouts and stored task scores of the simulated sessions."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, replace
from functools import cached_property
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
LINE_PX = 24.0  # height of one line of text; all gaze errors are given in lines
SAMPLE_HZ = 50  # rate of the simulated tracker
SESSION_S = 90  # length of a session
EDITS = 10  # edits per session, so a document has EDITS + 1 versions
FACTS = "tgpwcnqy"  # time, second (derived) time, place, person, code, two amounts, yes/no rule
SEEDS = (17, 29, 43)
MODELS = tuple(f"main_{seed}" for seed in SEEDS)


def load_json(path: str | Path):
    return json.loads((ROOT / path).read_text())


def load_jsonl(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in (ROOT / path).read_text().splitlines()]


def save_json(path: str | Path, value, **options) -> None:
    (ROOT / path).write_text(json.dumps(value, **options))


@dataclass(frozen=True)
class Page:
    """What one version of a document looks like on the screen. Boxes are left, top, right, bottom in px."""

    lines: np.ndarray  # one box per line of each statement
    owner: np.ndarray  # statement of each line box
    paragraphs: np.ndarray  # one box per paragraph
    paragraph_ids: np.ndarray

    @classmethod
    def from_layout(cls, layout: list, paragraph_of: list[int]) -> Page:
        lines, owner = [], []
        for statement, boxes, *_ in layout:
            for left, top, width, height in boxes:
                lines.append((left, top, left + width, top + height))
                owner.append(statement)
        lines, owner = np.array(lines), np.array(owner)
        paragraph = np.array(paragraph_of)[owner]
        ids = np.unique(paragraph)
        boxes = [(*lines[paragraph == p][:, :2].min(0), *lines[paragraph == p][:, 2:].max(0)) for p in ids]
        return cls(lines, owner, np.array(boxes), ids)


@dataclass
class Corpus:
    """Everything a simulated session needs to know about the documents.

    docs: id -> document (split, family, paragraph of each statement, text of every version)
    layouts: id -> measured layout of every version
    candidates: id -> changed statements ("cand") and the facts whose answer each one changes ("rel")
    scores: scorer -> "document|statement|fact" -> probability that the answer has changed
    """

    docs: dict[str, dict]
    layouts: dict[str, list]
    candidates: dict[str, dict]
    scores: dict[str, dict[str, float]] = field(default_factory=dict)
    _pages: dict[str, list[Page]] = field(default_factory=dict, repr=False)

    def pages(self, doc_id: str) -> list[Page]:
        if doc_id not in self._pages:
            paragraphs = self.docs[doc_id]["par"]
            self._pages[doc_id] = [Page.from_layout(v, paragraphs) for v in self.layouts[doc_id]]
        return self._pages[doc_id]

    def in_split(self, split: str) -> list[str]:
        return [i for i, doc in self.docs.items() if doc["split"] == split]

    def with_paragraphs(self, layouts: dict[str, list], grouping: str = "original") -> Corpus:
        """The same texts in another layout; grouping: original, one (paragraph) or two (sentences each)."""
        docs = {}
        for doc_id, doc in self.docs.items():
            size = len(doc["par"])
            par = {"original": doc["par"], "one": [0] * size, "two": [i // 2 for i in range(size)]}[grouping]
            docs[doc_id] = {**doc, "par": par}
        return replace(self, docs=docs, layouts=layouts, _pages={})

    @cached_property
    def changed_phrases(self) -> dict[str, list]:
        """Boxes of the changed words, for the stricter definition of a target."""
        return load_json("data/layout_more.json")["w620"]


def true_scores(candidates: dict[str, dict]) -> dict[str, float]:
    """A perfect scorer: 1 for every fact whose answer the statement changes."""
    return {
        f"{doc_id}|{i}|{fact}": 1.0 if fact in entry["rel"][str(i)] else 0.0
        for doc_id, entry in candidates.items()
        for i in entry["cand"]
        for fact in FACTS
    }


def load_corpus() -> Corpus:
    """Development and test documents with the scores of all models and baselines."""
    docs = {d["id"]: d for d in load_json("data/docs.json") if d["split"] != "train"}
    candidates = load_json("data/replay_meta.json")
    scores = {name: load_json(f"results/replay_{name}.json") for name in MODELS}
    baselines = load_json("results/baselines.json")["replay"]
    scores |= {"rules": baselines["rules"], "tfidf": baselines["tfidf"], "truth": true_scores(candidates)}
    return Corpus(docs, load_json("data/layout.json"), candidates, scores)


def load_adaptive_corpus() -> Corpus:
    """load_corpus() plus the training documents and the ten new templates of Adaptive LookBack."""
    corpus = load_corpus()
    corpus.docs |= {d["id"]: d for d in load_json("data/docs_adaptive.json")}
    corpus.layouts |= load_json("data/layout_adaptive.json")
    corpus.candidates |= load_json("data/adaptive_meta.json")
    for seed in SEEDS:
        path = f"results/adaptive_scores_{seed}.json"
        if os.path.exists(ROOT / path):
            corpus.scores[f"main_{seed}"] |= load_json(path)
    return corpus
