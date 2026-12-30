"""Puts one document of each test template and its task scores into the demo page.

python scripts/build_demo.py        # demo/template.html -> demo/index.html
"""

from __future__ import annotations

from layout import as_script
from lookback.corpus import FACTS, ROOT, load_json
from templates import Q

DOMAIN_NAMES = {
    "maintenance": "Maintenance order",
    "handover": "Shift handover",
    "delivery": "Delivery notice",
    "booking": "Robot cell booking",
    "production": "Production plan",
}
SHOWN = "-4"  # the fifth document of every template


def main() -> None:
    candidates, scores = load_json("data/replay_meta.json"), load_json("results/replay_main_17.json")
    shown, count = [], dict.fromkeys(DOMAIN_NAMES, 0)
    for document in load_json("data/docs.json"):
        doc_id, domain = document["id"], document["domain"]
        if document["split"] != "test" or not doc_id.endswith(SHOWN):
            continue
        count[domain] += 1
        shown.append(
            {
                "id": doc_id,
                "name": f"{DOMAIN_NAMES[domain]} {count[domain]}",
                "par": document["par"],
                "texts": document["texts"],
                "slots": ["".join(facts) for facts in document["slots"]],
                "rel": candidates[doc_id]["rel"],
                "score": {
                    i: {fact: round(scores[f"{doc_id}|{i}|{fact}"], 7) for fact in FACTS}
                    for i in candidates[doc_id]["cand"]
                },
                "q": {fact: Q[domain][fact][2] for fact in FACTS},
            }
        )
    data = {
        "thr": load_json("results/replay.json")["thr"]["main_17"],
        "docs": shown,
        "net": load_json("results/adaptive_net_17.json"),
    }
    page = (ROOT / "demo/template.html").read_text()
    (ROOT / "demo/index.html").write_text(page.replace("/*DATA*/", as_script(data)))
    print(len(shown), "documents")


if __name__ == "__main__":
    main()
