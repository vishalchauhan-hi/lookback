"""Exploratory checks added on 2026-12-31, with the main results known. Nothing was tuned on test sessions.

delay: how much is lost if gaze is matched to the text by its arrival instead of its capture time?
    All samples are used, also those that arrive after the review at 90 s; this isolates the matching error.
paragraph: is the paragraph baseline weak only because it uses the visit time of LookBack? It gets its
own visit time, chosen on development documents, for the whole paragraph or per sentence in it.

    python scripts/exploratory.py       # writes results/exploratory.json
"""

from __future__ import annotations

import numpy as np

from lookback.corpus import MODELS, load_corpus, load_json, save_json
from lookback.reading import Settings
from lookback.session import Workers, simulate
from lookback.stats import mean_and_interval, template_means
from replay import DEV_SESSIONS, TEST_SESSIONS, run
from summary import recall_table

DELAYS = (0.1, 0.5, 1, 2, 5)
VISIT_TIMES = (0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 1, 1.5, 2, 3)
SLOTS = (1, 2, 3)


def delay_table(workers: Workers, thresholds: dict[str, float], tau: float) -> dict:
    results = {}
    for delay in DELAYS:
        settings = Settings(delay=delay)
        found = run(workers, "test", TEST_SESSIONS, settings, thresholds, tau=tau, extra=True)
        row = {"wrong_visits": {name: found["visits"][name]["wrong"] for name in ("LookBack", "Arrival")}}
        for label, ending in (("lowered", ""), ("hidden", " strict")):
            capture, arrival = (
                recall_table(found["policies"], name + ending, MODELS) for name in ("LookBack", "Arrival")
            )
            row[label] = {
                "capture": float(capture.mean()),
                "arrival": float(arrival.mean()),
                "difference": mean_and_interval((capture - arrival).mean(0)),
            }
        results[delay] = row
        print("delay", delay, row, flush=True)
    return results


def recall_per_rule(corpus, doc_id: str, number: int, thresholds: dict[str, float]) -> dict:
    """Recall of one session for every record, visit time, number of slots and classifier."""
    session = simulate(corpus, doc_id, number, Settings())
    targets = session.targets()
    if not targets:
        return {}
    paragraph_of = np.array(corpus.docs[doc_id]["par"])
    in_paragraph = np.array([((paragraph_of == p) & ~session.history.deleted).sum() for p in paragraph_of])
    records = {
        "LookBack": session.by_statement,
        "paragraph": session.by_paragraph,
        "paragraph per sentence": session.by_paragraph / np.maximum(in_paragraph, 1),
    }
    recall = {}
    for model, threshold in thresholds.items():
        scores = session.task_scores(model)
        relevant = [i for i in session.candidates if scores[i] >= threshold]
        for name, seconds in records.items():
            for visit in VISIT_TIMES:
                ranked = session.rank_unvisited_first(scores, relevant, seconds, visit)
                for slots in SLOTS:
                    share = len(set(ranked[:slots]) & set(targets)) / len(targets)
                    recall.setdefault((name, visit, slots), []).append(share)
    return {
        "family": session.family,
        "doc": doc_id,
        "recall": {rule: float(np.mean(values)) for rule, values in recall.items()},
    }


def paragraph_table(workers: Workers, thresholds: dict[str, float]) -> dict:
    def by_template(split: str, repeats: int) -> dict:
        rows = [r for r in workers.sessions(recall_per_rule, split, repeats, thresholds) if r]
        means = {}
        for rule in rows[0]["recall"]:
            found = template_means((r["family"], r["doc"], r["recall"][rule]) for r in rows)
            means[rule] = np.array([found[t] for t in sorted(found)])
        return means

    dev, test = by_template("dev", DEV_SESSIONS), by_template("test", TEST_SESSIONS)
    results = {}
    for slots in SLOTS:
        ours = test["LookBack", 0.2, slots]
        results[slots] = {"LookBack": float(ours.mean())}
        for name in ("paragraph", "paragraph per sentence"):
            best = max(VISIT_TIMES, key=lambda v: dev[name, v, slots].mean())  # noqa: B023
            theirs = test[name, best, slots]
            results[slots][name] = {
                "visit_s": best,
                "recall": float(theirs.mean()),
                "lead_of_LookBack": mean_and_interval(ours - theirs),
            }
        print("slots", slots, results[slots], flush=True)
    return results


def main() -> None:
    fixed = load_json("results/replay.json")
    thresholds = {name: fixed["thr"][name] for name in MODELS}
    with Workers(load_corpus()) as workers:
        results = {
            "delay": delay_table(workers, thresholds, fixed["tau"]),
            "paragraph": paragraph_table(workers, thresholds),
        }
    save_json("results/exploratory.json", results, indent=1)


if __name__ == "__main__":
    main()
