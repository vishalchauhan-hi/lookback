"""Labels of the free edits, given by a language model (Claude, 2026-12-29) from the text before and
after each edit, before any prediction was made. The letters name the answers that changed.

    python scripts/external_labels.py   # writes data/external.jsonl
"""

from __future__ import annotations

import json

from lookback.corpus import FACTS, ROOT, load_json
from lookback.passages import changed_passages
from templates import Q

CHANGED = dict(
    x0="tg",
    x1="gqy",
    x4="w",
    x5="n",
    x6="c",
    x10="g",
    x11="y",
    x14="w",
    x15="n",
    x16="c",
    x23="t",
    x24="y",
    x26="q",
    x28="q",
    x29="c",
    x33="t",
    x34="yw",
    x36="y",
    x37="w",
    x38="n",
    x39="c",
    x41="n",
    x42="c",
    x46="t",
    x47="y",
    x49="y",
    x50="w",
    x51="n",
    x56="tg",
    x57="y",
    x59="y",
    x60="q",
    x64="n",
    x65="p",
    x70="q",
    x73="wp",
    x74="n",
    x75="p",
    x77="c",
    x79="t",
    x82="t",
    x83="y",
    x86="w",
    x87="n",
    x88="c",
    x92="t",
    x93="y",
    x96="wp",
    x97="n",
    x98="c",
    x99="pc",
)
UNASKED = dict(
    x1="gq", x10="g", x34="w", x60="q", x65="p", x70="q", x73="p", x75="p", x77="c", x96="p", x99="pc"
)
SKIP = {("x52", "c")}  # "Order No." became "Batch No." with the same number: unclear


def main() -> None:
    pairs, edits = [], 0
    for number, edit in enumerate(load_json("results/external_raw.json")):
        passages = changed_passages(edit["before"], edit["after"])
        if not passages:
            continue
        edits += 1
        for fact in FACTS:
            if (edit["id"], fact) in SKIP:
                continue
            pairs.append(
                {
                    "id": f"{edit['id']}-{fact}",
                    "event": edit["id"],
                    "source": number // 4,
                    "domain": edit["domain"],
                    "slot": fact,
                    "question": Q[edit["domain"]][fact][2],
                    "before": " ".join(old for old, _ in passages) or "(no text)",
                    "after": " ".join(new for _, new in passages) or "(deleted)",
                    "doc": edit["after"],
                    "docb": edit["before"],
                    "label": int(fact in CHANGED.get(edit["id"], "")),
                }
            )
    (ROOT / "data/external.jsonl").write_text("\n".join(map(json.dumps, pairs)))
    print(edits, "edits,", len(pairs), "pairs,", sum(p["label"] for p in pairs), "positive;")
    print(len(CHANGED), "edits change an answer,", len(UNASKED), "change one that was not asked for")


if __name__ == "__main__":
    main()
