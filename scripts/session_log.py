"""For every test session, the targets and the full ranked list of every method, at two gaze offsets.

python scripts/session_log.py       # writes results/session_log.jsonl.gz; check_log.py reads it
"""

from __future__ import annotations

import gzip
import json

from lookback.corpus import MODELS, ROOT, Corpus, load_corpus, load_json
from lookback.reading import Settings
from lookback.record import VISIT_S
from lookback.session import Session, Workers, simulate

SCORERS = (*MODELS, "rules")
OFFSETS = (0.5, 2)


def rank_everything(session: Session, thresholds: dict[str, float], tau: float) -> dict[str, list[int]]:
    """Ranked statement numbers per method, not cut to the number of slots."""
    items, latest = session.candidates, session.history.statement
    seen = session.by_statement
    ranked = {
        "Recency": session.rank(items, lambda i: latest[i]),
        "Gaze only": session.rank(items, lambda i: (seen[i] < VISIT_S, latest[i])),
    }
    records = {name: session.records[name] for name in ("LookBack", "Paragraph", "Position")}
    expected = session.expected()
    for scorer in SCORERS:
        scores = session.task_scores(scorer)
        relevant = [i for i in items if scores[i] >= thresholds[scorer]]
        by_task = session.rank_by_task(scores, relevant)
        ranked[f"No gaze/{scorer}"] = by_task
        for name, seconds in records.items():
            ranked[f"{name}/{scorer}"] = session.rank_unvisited_first(scores, relevant, seconds)
            ranked[f"{name}, visited hidden/{scorer}"] = [i for i in by_task if seconds[i] < VISIT_S]
        ranked[f"Error-aware/{scorer}"] = session.rank_error_aware(scores, relevant, expected, tau)
    return ranked


def describe(
    corpus: Corpus, doc_id: str, number: int, offset: float, thresholds: dict[str, float], tau: float
) -> dict:
    session = simulate(corpus, doc_id, number, Settings(offset=offset))
    return {
        "doc": doc_id,
        "template": session.family,
        "session": number,
        "offset": offset,
        "questions": "".join(session.facts),
        "needed": session.needed,
        "targets": session.targets(),
        "ranked": rank_everything(session, thresholds, tau),
    }


def main() -> None:
    fixed = load_json("results/replay.json")
    with (
        Workers(load_corpus()) as workers,
        gzip.open(ROOT / "results/session_log.jsonl.gz", "wt") as file,
    ):
        for offset in OFFSETS:
            rows = workers.sessions(describe, "test", 100, offset, fixed["thr"], fixed["tau"])
            file.writelines(json.dumps(row) + "\n" for row in rows)
            print(f"offset {offset}: {len(rows)} sessions", flush=True)


if __name__ == "__main__":
    main()
