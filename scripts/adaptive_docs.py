"""Documents, sentence pairs and layouts for Adaptive LookBack: the training documents, and 100
documents from ten new templates for its final test.

    python scripts/adaptive_docs.py     # needs Chrome; writes four files in data/
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter

from fresh_templates import F as NEW_TEMPLATES
from layout import measure
from lookback.corpus import FACTS, ROOT, load_json, save_json
from lookback.documents import facts_in, make_document, review_pairs

DOCUMENTS = 10  # per template


def new_documents() -> list[dict]:
    documents = []
    for domain, templates in NEW_TEMPLATES.items():
        for t, template in enumerate(templates):
            held = Counter(f for sentence in re.split(r"\|+", template) for f in facts_in(sentence))
            if held != Counter(FACTS):
                raise ValueError(f"{domain} {t}: every fact must occur once, found {held}")
            for number in range(DOCUMENTS):
                rng = random.Random(f"fresh{domain}{t}{number}")
                documents.append(make_document(domain, f"{domain}-new{t}", "fresh", template, number, rng))
    return documents


def main() -> None:
    fresh = new_documents()
    for document in fresh:
        del document["edits"]
    documents = [d for d in load_json("data/docs.json") if d["split"] == "train"] + fresh
    pairs, candidates = [], {}
    for document in documents:
        found, candidates[document["id"]] = review_pairs(document)
        # training pairs are scored by the classifier that never saw their template
        fold = int(document["family"][-1]) if document["split"] == "train" else None
        for p in found:
            head = {"id": p.pop("id"), "split": p.pop("split"), "fold": fold}
            question, slot, label = p.pop("question"), p.pop("slot"), p.pop("label")
            pairs.append({**head, "question": question, **p, "slot": slot, "label": label})
    layouts = measure(documents)
    for document in documents:
        del document["states"]
    save_json("data/docs_adaptive.json", documents)
    save_json("data/adaptive_meta.json", candidates)
    save_json("data/layout_adaptive.json", layouts)
    (ROOT / "data/adaptive_pairs.jsonl").write_text("\n".join(map(json.dumps, pairs)))
    print(len(documents), "documents,", len(fresh), "of them new,", len(pairs), "pairs")


if __name__ == "__main__":
    main()
