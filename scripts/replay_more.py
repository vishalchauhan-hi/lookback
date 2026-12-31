"""Sensitivity of the main result: gaze error, drift, target definition, reader and page layout.

Exploratory analyses planned in PROTOCOL.md. The reader takes the same path as in replay.py wherever
only the tracker or the target changes.

    python scripts/replay_more.py       # writes results/replay_more.json
"""

from __future__ import annotations

import numpy as np

from lookback.corpus import MODELS, SAMPLE_HZ, Corpus, load_corpus, load_json, save_json
from lookback.reading import Settings
from lookback.record import VISIT_S
from lookback.session import Session, Workers, simulate
from lookback.stats import interval, mean_and_interval, template_means

SCORERS = (*MODELS, "rules")
POLICIES = ("No gaze", "Paragraph", "LookBack", "Error-aware")
PAIRS = (
    ("LookBack", "Paragraph"),
    ("LookBack", "No gaze"),
    ("Error-aware", "LookBack"),
    ("Error-aware", "No gaze"),
    ("Paragraph", "No gaze"),
)
PHRASE_MARGIN_PX = 40.0  # about 1 degree at 60 cm
VISIT_OF_TARGET = {"s100": 0.1, "s200": 0.2, "s300": 0.3}
# name in the results file -> field of Settings
CONDITIONS = {
    "offset": ("offset", (0, 0.5, 1, 1.5, 2, 3)),
    "drift": ("drift", (0, 1, 2, 3)),
    "task": ("task_looks", (0, 0.25, 0.5, 0.75)),
}
LAYOUTS = ("w360", "orig", "w900", "one", "two")


def phrase_seconds(session: Session) -> np.ndarray:
    """True gaze on the changed words themselves, after the last edit of their statement."""
    gaze, changed_at = session.true_gaze, session.history.statement
    samples = np.zeros(len(changed_at))
    layouts = session.corpus.changed_phrases[session.doc_id]
    for version in np.unique(gaze.version):
        x, y, t = (a[gaze.version == version] for a in (gaze.x, gaze.y, gaze.t))
        for statement, _, *phrase in layouts[version]:
            if not phrase:
                continue
            inside = np.zeros(len(t), bool)
            for left, top, width, height in phrase[0]:
                across = (x >= left - PHRASE_MARGIN_PX) & (x <= left + width + PHRASE_MARGIN_PX)
                inside |= across & (y >= top) & (y < top + height)
            samples[statement] += (inside & (t >= changed_at[statement])).sum()
    return samples / SAMPLE_HZ


def targets_by_definition(session: Session, definitions: tuple[str, ...]) -> dict[str, list[int]]:
    """Targets if a true visit takes 100, 200 or 300 ms, or 200 ms on the changed words ("phrase")."""
    targets = {}
    for name in definitions:
        if name == "phrase":
            seconds = phrase_seconds(session)
            targets[name] = [i for i in session.needed if seconds[i] < VISIT_S]
        else:
            targets[name] = session.targets(VISIT_OF_TARGET[name])
    return targets


def review(
    corpus: Corpus,
    doc_id: str,
    number: int,
    settings: Settings,
    thresholds: dict[str, float],
    tau: float,
    definitions: tuple[str, ...] = ("s200",),
) -> dict:
    """Hits and other items among the two slots, for every policy, scorer and definition of a target."""
    session = simulate(corpus, doc_id, number, settings)
    targets = targets_by_definition(session, definitions)
    expected = session.expected()
    outcomes = {}
    for scorer in SCORERS:
        scores = session.task_scores(scorer)
        relevant = [i for i in session.candidates if scores[i] >= thresholds[scorer]]
        ranked = {
            "No gaze": session.rank_by_task(scores, relevant),
            "Paragraph": session.rank_unvisited_first(scores, relevant, session.by_paragraph),
            "LookBack": session.rank_unvisited_first(scores, relevant, session.by_statement),
            "Error-aware": session.rank_error_aware(scores, relevant, expected, tau),
        }
        for policy, items in ranked.items():
            shown = items[:2]
            hits = {name: len(set(shown) & set(wanted)) for name, wanted in targets.items()}
            outcomes[f"{policy}/{scorer}"] = {n: (h, len(shown) - h) for n, h in hits.items()}
    records = {"LookBack": session.by_statement, "Paragraph": session.by_paragraph}
    return {
        "doc": doc_id,
        "fam": session.family,
        "k": number,
        "nt": {name: len(wanted) for name, wanted in targets.items()},
        "r": outcomes,
        "v": {name: session.visit_errors(seconds) for name, seconds in records.items()},
    }


def summarize_definition(results: list[dict], name: str) -> dict:
    """Recall, its intervals and the differences between the policies for one definition of a target."""
    with_target = [r for r in results if r["nt"][name]]
    recall = {}
    for key in results[0]["r"]:
        means = template_means(
            (r["fam"], r["doc"], r["r"][key][name][0] / r["nt"][name]) for r in with_target
        )
        recall[key] = np.array([means[t] for t in sorted(means)])
    runs = {p: np.array([recall[f"{p}/{m}"] for m in MODELS]) for p in POLICIES}  # model x template
    summary = {
        "sessions": len(results),
        "with_target": len(with_target),
        "recall": {},
        "false": {},
        "seeds": {},
        "diff": {},
    }
    for policy in POLICIES:
        summary["recall"][policy] = mean_and_interval(runs[policy].mean(0))
        summary["recall"][f"{policy} (rules)"] = float(recall[f"{policy}/rules"].mean())
        summary["seeds"][policy] = [float(v) for v in runs[policy].mean(1)]
        summary["false"][policy] = float(
            np.mean([r["r"][f"{policy}/{m}"][name][1] for r in results for m in MODELS])
        )
    for a, b in PAIRS:
        difference = runs[a] - runs[b]
        summary["diff"][f"{a} - {b}"] = {
            "mean": float(difference.mean(0).mean()),
            "ci": interval(difference.mean(0)),
            "families_positive": int((difference.mean(0) > 0).sum()),
            "family_seed_positive": int((difference > 0).sum()),
        }
    best_other = np.maximum(runs["Paragraph"], runs["No gaze"])
    summary["order_lookback_first_of_three"] = int((runs["LookBack"] > best_other).sum())
    return summary


def summarize(results: list[dict]) -> dict:
    summary = {name: summarize_definition(results, name) for name in results[0]["nt"]}
    summary["visits"] = {}
    for name in results[0]["v"]:
        wrong, only_before, lost, after = np.sum([r["v"][name] for r in results], axis=0).tolist()
        summary["visits"][name] = {"false": wrong / max(1, only_before), "lost": lost / max(1, after)}
    return summary


def corpus_with_layout(corpus: Corpus, name: str) -> Corpus:
    """orig: the main page; w360, w900: column width in px; one, two: other paragraphs."""
    layouts = load_json("data/layout_more.json")["w620" if name == "orig" else name]
    return corpus.with_paragraphs(layouts, name if name in ("one", "two") else "original")


def main() -> None:
    corpus, earlier = load_corpus(), load_json("results/replay.json")
    fixed = (earlier["thr"], earlier["tau"])
    results = {}
    with Workers(corpus_with_layout(corpus, "orig")) as workers:

        def run(settings: Settings, *definitions: tuple) -> dict:
            return summarize(workers.sessions(review, "test", 100, settings, *fixed, *definitions))

        results["target"] = run(Settings(), (*VISIT_OF_TARGET, "phrase"))
        check_against_main(results["target"], earlier["main"]["policies"])
        for name, (setting, values) in CONDITIONS.items():
            results[name] = {value: run(Settings(**{setting: value})) for value in values}
            print(name, "done", flush=True)
    results["layout"] = {}
    for name in LAYOUTS:
        with Workers(corpus_with_layout(corpus, name)) as workers:
            results["layout"][name] = summarize(workers.sessions(review, "test", 100, Settings(), *fixed))
    save_json("results/replay_more.json", results)
    print("written: results/replay_more.json")


def check_against_main(summary: dict, policies: dict) -> None:
    """The first condition repeats the main experiment, so it must give the same recall."""
    for name in POLICIES:
        stored = np.mean(
            [policies[f"{'Task only' if name == 'No gaze' else name}/{m}"]["recall"] for m in MODELS]
        )
        if abs(summary["s200"]["recall"][name][0] - stored) > 1e-9:
            raise ValueError(f"{name}: {summary['s200']['recall'][name][0]} here, {stored} in replay.json")


if __name__ == "__main__":
    main()
