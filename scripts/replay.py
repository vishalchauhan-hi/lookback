"""Main experiment: 10,000 simulated sessions, every ranking policy with the same scores and slots.

python scripts/replay.py            # writes results/replay.json
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from lookback.corpus import MODELS, Corpus, load_corpus, save_json
from lookback.reading import Settings
from lookback.record import VISIT_S
from lookback.session import Session, Workers, simulate
from lookback.stats import template_means

SCORERS = (*MODELS, "rules", "tfidf", "truth")
THRESHOLDS = (0.05, 0.1, 0.2, 0.3, 0.5, 0.7)
TAUS = (0.1, 0.2, 0.4, 0.8, 1.6)
DEV_SESSIONS, TEST_SESSIONS, SWEEP_SESSIONS = 30, 100, 20  # per document
# name in the results file -> field of Settings (dwell is a setting of the record, not of the session)
SWEEPS = {
    "err": ("offset", [0, 0.25, 0.5, 0.75, 1, 1.5, 2, 3]),
    "glance": ("glances", [0, 0.25, 0.5, 0.75, 1]),
    "delay": ("delay", [0, 0.1, 0.2, 0.3, 0.5]),
    "dwell": (None, [0.1, 0.2, 0.3]),
}


def outcome(shown: list[int], targets: list[int]) -> tuple[float | None, int, int]:
    """Recall (None without a target), items that are no targets, items shown."""
    hits = len(set(shown) & set(targets))
    return hits / len(targets) if targets else None, len(shown) - hits, len(shown)


def rank_all(
    session: Session, thresholds: dict[str, float], tau: float, visit_s: float, extra: bool
) -> dict[str, list[int]]:
    """The slots of every policy. "Task only" uses no gaze. `extra` adds the exploratory variants:
    budgets of one and three slots (B1, B3), and visited statements hidden instead of lowered (strict)."""
    items, latest, targets = session.candidates, session.history.statement, session.targets()
    records = session.records
    expected = session.expected()
    shown = {
        "Recency": session.rank(items, lambda i: latest[i])[:2],
        "Gaze only": session.rank(items, lambda i: (session.by_statement[i] < visit_s, latest[i]))[:2],
        "Oracle": targets[:2],
    }
    for scorer, threshold in thresholds.items():
        scores = session.task_scores(scorer)
        relevant = [i for i in items if scores[i] >= threshold]
        by_task = session.rank_by_task(scores, relevant)
        by_gaze = {
            name: session.rank_unvisited_first(scores, relevant, seconds, visit_s)
            for name, seconds in records.items()
        }
        shown[f"Task only/{scorer}"] = by_task[:2]
        shown |= {f"{name}/{scorer}": ranked[:2] for name, ranked in by_gaze.items()}
        shown[f"Error-aware/{scorer}"] = session.rank_error_aware(scores, relevant, expected, tau)[:2]
        if extra:
            for name, seconds in records.items():
                shown[f"{name} strict/{scorer}"] = [i for i in by_task if seconds[i] < visit_s][:2]
            for slots in (1, 3):
                shown[f"Task only B{slots}/{scorer}"] = by_task[:slots]
                for name in ("LookBack", "Paragraph"):
                    shown[f"{name} B{slots}/{scorer}"] = by_gaze[name][:slots]
    return shown


def review(
    corpus: Corpus,
    doc_id: str,
    number: int,
    settings: Settings,
    thresholds: dict[str, float],
    tau: float = 0.4,
    visit_s: float = VISIT_S,
    extra: bool = False,
) -> dict:
    """Outcome of one session for every policy."""
    session = simulate(corpus, doc_id, number, settings)
    targets = session.targets()
    shown = rank_all(session, thresholds, tau, visit_s, extra)
    return {
        "doc": doc_id,
        "fam": session.family,
        "nt": len(targets),
        "nc": len(session.candidates),
        "r": {name: outcome(items, targets) for name, items in shown.items()},
        "v": {name: session.visit_errors(seconds, visit_s) for name, seconds in session.records.items()},
    }


def summarize(results: list[dict]) -> dict:
    """Recall per policy (sessions, then documents, then templates) and errors of the visit records."""
    without_target = [r for r in results if not r["nt"]]
    policies = {}
    for name in results[0]["r"]:
        by_template = template_means((r["fam"], r["doc"], r["r"][name][0]) for r in results if r["nt"])
        policies[name] = {
            "recall": float(np.mean(list(by_template.values()))),
            "fam": by_template,
            "false": float(np.mean([r["r"][name][1] for r in results])),
            "shown": float(np.mean([r["r"][name][2] for r in results])),
            # share of the sessions without a target whose list is not empty
            "empty": float(np.mean([r["r"][name][2] > 0 for r in without_target])) if without_target else 0.0,
        }
    visits = {}
    for name in results[0]["v"]:
        wrong, only_before, missed, after = np.sum([r["v"][name] for r in results], axis=0).tolist()
        visits[name] = {
            "wrong": wrong / max(1, only_before),
            "missed": missed / max(1, after),
            "n": [only_before, after],
        }
    counts = [r["nt"] for r in results]
    return {
        "policies": policies,
        "visits": visits,
        "nt": [counts.count(0), counts.count(1), counts.count(2), sum(n > 2 for n in counts)],
        "cand": float(np.mean([r["nc"] for r in results])),
        "n": len(results),
    }


def run(workers: Workers, split: str, repeats: int, settings: Settings, thresholds: dict, **options) -> dict:
    """Summary over `repeats` sessions of every document of a split; options go to review()."""
    return summarize(workers.sessions(call_review, split, repeats, settings, thresholds, options))


def call_review(corpus, doc_id, number, settings, thresholds, options) -> dict:
    return review(corpus, doc_id, number, settings, thresholds, **options)


def choose_thresholds(workers: Workers, scorers: tuple[str, ...], grid=THRESHOLDS) -> dict[str, float]:
    """Per scorer, the threshold with the best recall of LookBack on development documents.
    Every policy uses it. Equal recall: the higher threshold."""
    recall = {
        value: run(workers, "dev", DEV_SESSIONS, Settings(), dict.fromkeys(scorers, value))["policies"]
        for value in grid
    }
    return {
        s: max(grid, key=lambda v: (round(recall[v][f"LookBack/{s}"]["recall"], 4), v))  # noqa: B023
        for s in scorers
    }


def choose_tau(workers: Workers, thresholds: dict[str, float]) -> float:
    """Decay time of the error-aware variant, chosen on development documents."""
    chosen = {name: thresholds[name] for name in MODELS}

    def recall(tau: float) -> float:
        policies = run(workers, "dev", DEV_SESSIONS, Settings(), chosen, tau=tau)["policies"]
        return np.mean([policies[f"Error-aware/{name}"]["recall"] for name in MODELS])

    return max(TAUS, key=recall)


def main() -> None:
    with Workers(load_corpus()) as workers:
        thresholds = choose_thresholds(workers, SCORERS)
        tau = choose_tau(workers, thresholds)
        results = {
            "thr": thresholds,
            "tau": tau,
            "main": run(workers, "test", TEST_SESSIONS, Settings(), thresholds, tau=tau, extra=True),
        }
        fewer = {name: thresholds[name] for name in (*MODELS, "rules")}
        for name, (setting, values) in SWEEPS.items():
            results[name] = {}
            for value in values:
                settings = replace(Settings(), **{setting: value}) if setting else Settings()
                options = {} if setting else {"visit_s": value}
                results[name][value] = run(
                    workers, "test", SWEEP_SESSIONS, settings, fewer, tau=tau, **options
                )
    save_json("results/replay.json", results)
    print("thresholds", thresholds, "tau", tau, "sessions with 0, 1, 2, more targets", results["main"]["nt"])
    for name, policy in results["main"]["policies"].items():
        print(f"{name:28} recall {policy['recall']:.3f}  other items {policy['false']:.2f}")
    print(results["main"]["visits"])


if __name__ == "__main__":
    main()
