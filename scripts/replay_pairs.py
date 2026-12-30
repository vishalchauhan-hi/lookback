"""Sentence pairs of the simulated sessions: first against last version, for all eight facts.

python scripts/replay_pairs.py      # writes data/replay_pairs.jsonl and data/replay_meta.json
"""

from __future__ import annotations

import json

from lookback.corpus import ROOT, load_json, save_json
from lookback.documents import review_pairs


def main() -> None:
    pairs, candidates = [], {}
    for document in load_json("data/docs.json"):
        if document["split"] == "train":
            continue
        found, candidates[document["id"]] = review_pairs(document)
        pairs += found
    (ROOT / "data/replay_pairs.jsonl").write_text("\n".join(map(json.dumps, pairs)))
    save_json("data/replay_meta.json", candidates)
    print(len(pairs), "pairs, share that changes an answer:", sum(p["label"] for p in pairs) / len(pairs))


if __name__ == "__main__":
    main()
