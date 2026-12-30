"""Simulated sessions for Adaptive LookBack: the observable inputs of every changed statement, and
whether it is a target.

    python scripts/adaptive_sim.py train dev test
    python scripts/adaptive_sim.py fresh            # the final test, run once when all settings are fixed
    python scripts/adaptive_sim.py test +drift      # one condition only
"""

from __future__ import annotations

import sys

import numpy as np

from lookback.corpus import MODELS, ROOT, Corpus, load_adaptive_corpus
from lookback.inputs import observed_inputs
from lookback.reading import MIX_STREAM, Settings, stream
from lookback.session import Session, Workers, simulate

CONDITIONS = {
    "0": Settings(offset=0),
    "0.5": Settings(),
    "1": Settings(offset=1),
    "2": Settings(offset=2),
    "3": Settings(offset=3),
    "drift": Settings(drift=2),
    "loss": Settings(lost_blocks=0.3),
    "task": Settings(task_looks=0.5),
    "away": Settings(away=0.25),
}
TRAIN_SESSIONS, SESSIONS = 200, 100  # per document


def random_settings(doc_id: str, number: int) -> Settings:
    """Training sees a new mixture of errors in every session."""
    rng = stream(doc_id, number, MIX_STREAM)
    return Settings(
        offset=rng.uniform(0, 3),
        drift=rng.uniform(0, 3) * (rng.random() < 0.3),
        jitter=rng.uniform(0.1, 0.3),
        lost=rng.uniform(0, 0.2),
        lost_blocks=rng.uniform(0.1, 0.5) * (rng.random() < 0.3),
        task_looks=rng.uniform(0, 0.75) * (rng.random() < 0.5),
    )


def labels(session: Session) -> dict[str, np.ndarray]:
    """Per candidate: task score of each classifier, target or not, and time of the last edit."""
    targets = set(session.targets())
    scores = [session.task_scores(model) for model in MODELS]
    return {
        "p": np.array([[s[i] for s in scores] for i in session.candidates], "f8").reshape(-1, len(MODELS)),
        "y": np.array([i in targets for i in session.candidates], bool),
        "last": session.history.statement[session.candidates],
    }


def observe(corpus: Corpus, doc_id: str, number: int, condition: str) -> dict[str, np.ndarray]:
    settings = random_settings(doc_id, number) if condition == "mix" else CONDITIONS[condition]
    session = simulate(corpus, doc_id, number, settings)
    return {"X": observed_inputs(session, session.recording.gaze), **labels(session)}


def positions(corpus: Corpus, split: str, sessions: int, rows: list[dict]) -> dict[str, np.ndarray]:
    """Where each row comes from: session of every candidate, document and template of every session."""
    documents = corpus.in_split(split)
    families = sorted({corpus.docs[d]["family"] for d in documents})
    family = np.array([families.index(corpus.docs[d]["family"]) for d in documents])
    return {
        "session": np.repeat(np.arange(len(rows)), [len(r["y"]) for r in rows]),
        "doc": np.repeat(np.arange(len(documents)), sessions),
        "fam": family.repeat(sessions),
        "docs": np.array(documents),
        "fams": np.array(families),
    }


def write(workers: Workers, split: str, condition: str) -> None:
    sessions = TRAIN_SESSIONS if split == "train" else SESSIONS
    rows = workers.sessions(observe, split, sessions, condition)
    arrays = {name: np.concatenate([r[name] for r in rows]) for name in rows[0]}
    arrays |= positions(workers.corpus, split, sessions, rows)
    np.savez_compressed(ROOT / f"data/adaptive_{split}_{condition}.npz", **arrays)
    print(
        split, condition, len(rows), "sessions,", sum(r["y"].any() for r in rows), "with a target", flush=True
    )


def main() -> None:
    chosen = [a[1:] for a in sys.argv[1:] if a.startswith("+")]
    with Workers(load_adaptive_corpus()) as workers:
        for split in (a for a in sys.argv[1:] if not a.startswith("+")):
            if split == "train":
                write(workers, "train", "mix")
                continue
            conditions = chosen or [*(["mix"] if split == "dev" else []), *CONDITIONS]
            for condition in conditions:
                write(workers, split, condition)


if __name__ == "__main__":
    main()
