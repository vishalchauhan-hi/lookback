"""Baseline: Qwen2.5-7B answers each question on both versions; a different answer counts as changed.

python scripts/qwen.py templates    # 500 test pairs, results/qwen_sub.json
python scripts/qwen.py free         # results/ext_qwen.json
python scripts/qwen.py known        # results/known_qwen.json
"""

from __future__ import annotations

import random
import re
import sys

from lookback.corpus import load_jsonl, save_json
from lookback.qwen import ANSWER_TOKENS, Qwen, answer_request

SETS = {
    "templates": ("data/pairs.jsonl", "results/qwen_sub.json"),
    "free": ("data/external.jsonl", "results/ext_qwen.json"),
    "known": ("data/known.jsonl", "results/known_qwen.json"),
}
TEMPLATE_PAIRS = 500


def normalized(answer: str) -> str:
    """First line in lower case, letters, digits and colons only."""
    return re.sub(r"[^\w:]", "", answer.lower().split("\n")[0])


def main() -> None:
    source, target = SETS[sys.argv[1]]
    pairs = load_jsonl(source)
    if sys.argv[1] == "templates":
        pairs = random.Random(3).sample([p for p in pairs if p["split"] == "test"], TEMPLATE_PAIRS)
    # every text is asked once per question, sorted by length to limit the padding
    asked = sorted(
        {(p[text], p["question"]) for p in pairs for text in ("doc", "docb")}, key=lambda a: len(a[0])
    )
    replies = Qwen().reply([answer_request(*a) for a in asked], ANSWER_TOKENS, batch=48)
    answers = dict(zip(asked, replies, strict=True))
    results = {}
    for p in pairs:
        before, after = answers[p["docb"], p["question"]], answers[p["doc"], p["question"]]
        results[p["id"]] = [before, after, int(normalized(before) != normalized(after))]
    save_json(target, results)
    print(len(results), "pairs ->", target)


if __name__ == "__main__":
    main()
