"""The 400 template documents and the 8,000 labelled pairs of an edit and a question.

python scripts/build.py             # writes data/docs.json and data/pairs.jsonl
"""

from __future__ import annotations

import json
import random
from collections import Counter

from lookback.corpus import FACTS, ROOT, save_json
from lookback.documents import VERSIONS, answer, facts_in, full_text, make_document, texts
from templates import Q, T

SPLIT_OF_TEMPLATE = ["train"] * 5 + ["dev"] + ["test"] * 2
DOCUMENTS = 10  # per template


def question(domain: str, fact: str, split: str, rng: random.Random) -> str:
    """The third wording is kept for the test."""
    wordings = Q[domain][fact]
    return wordings[2] if split == "test" else wordings[rng.randrange(2)]


def edit_pairs(document: dict, rng: random.Random) -> list[dict]:
    """Two questions per edit: if an answer changed, one about a changed answer and one about another."""
    pairs = []
    states, domain, split = document["states"], document["domain"], document["split"]
    for number in range(1, VERSIONS):
        old, new = states[number - 1], states[number]
        kind, i = new["last"]
        changed = [f for f in FACTS if answer(old, f) != answer(new, f)]
        same = [f for f in FACTS if f not in changed]
        if changed:
            asked = [(rng.choice(changed), 1), (rng.choice(same), 0)]
        else:
            asked = [(f, 0) for f in rng.sample(same, 2)]
        for fact, label in asked:
            pairs.append(
                {
                    "id": f"{document['id']}-{number}-{fact}",
                    "event": f"{document['id']}-{number}",
                    "split": split,
                    "family": document["family"],
                    "domain": domain,
                    "kind": kind,
                    "slot": fact,
                    # the second time changes although the edited sentence only holds the first
                    "indirect": bool(label and fact == "g" and "g" not in facts_in(new["S"][i]["s"])),
                    "paired": bool(changed),
                    "question": question(domain, fact, split, rng),
                    "before": texts(old)[i] or "(no text)",
                    "after": texts(new)[i] or "(deleted)",
                    "doc": full_text(new),
                    "docb": full_text(old),
                    "label": label,
                }
            )
    return pairs


def build() -> tuple[list[dict], list[dict]]:
    documents, pairs = [], []
    for domain, templates in T.items():
        for t, template in enumerate(templates):
            for number in range(DOCUMENTS):
                rng = random.Random(f"{domain}{t}{number}")
                document = make_document(domain, f"{domain}-{t}", SPLIT_OF_TEMPLATE[t], template, number, rng)
                documents.append(document)
                pairs += edit_pairs(document, rng)
    return documents, pairs


def main() -> None:
    documents, pairs = build()
    save_json("data/docs.json", documents)
    (ROOT / "data/pairs.jsonl").write_text("\n".join(map(json.dumps, pairs)))
    print(len(documents), "documents,", len(pairs), "pairs", Counter((p["split"], p["label"]) for p in pairs))
    seen = {(p["before"], p["after"], p["question"]) for p in pairs if p["split"] != "test"}
    shared = sum((p["before"], p["after"], p["question"]) in seen for p in pairs if p["split"] == "test")
    print("test pairs that also occur in training or development:", shared)


if __name__ == "__main__":
    main()
