"""One simulated review: what the reader saw, what the tracker recorded, and which edits matter."""

from __future__ import annotations

import multiprocessing as mp
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from lookback.corpus import LINE_PX, Corpus
from lookback.reading import Gaze, Recording, Settings, read, record
from lookback.record import (
    VISIT_S,
    EditHistory,
    expected_seconds,
    paragraph_seconds,
    statement_seconds,
)

LATEST = 1e-6  # weight of the edit time in seconds: only orders nearly equal scores


@dataclass
class Session:
    corpus: Corpus
    doc_id: str
    number: int
    settings: Settings
    edit_times: np.ndarray
    history: EditHistory
    true_gaze: Gaze
    recording: Recording
    facts: list[str]

    @property
    def family(self) -> str:
        return self.corpus.docs[self.doc_id]["family"]

    @property
    def candidates(self) -> list[int]:
        """Statements whose final text differs from the first one."""
        return self.corpus.candidates[self.doc_id]["cand"]

    @cached_property
    def needed(self) -> list[int]:
        """Candidates that change the answer to at least one of the worker's questions."""
        changes = self.corpus.candidates[self.doc_id]["rel"]
        return [i for i in self.candidates if set(changes[str(i)]) & set(self.facts)]

    @cached_property
    def true_seconds(self) -> np.ndarray:
        """True gaze on the current text of each statement."""
        return statement_seconds(self.corpus, self.doc_id, self.true_gaze, self.history.statement)

    @cached_property
    def true_seconds_ever(self) -> np.ndarray:
        """True gaze on each statement in any version."""
        never = np.zeros(len(self.history.statement))
        return statement_seconds(self.corpus, self.doc_id, self.true_gaze, never)

    def targets(self, visit_s: float = VISIT_S) -> list[int]:
        """Needed edits whose current text was looked at for less than visit_s."""
        return [i for i in self.needed if self.true_seconds[i] < visit_s]

    def _without_deleted(self, seconds: np.ndarray) -> np.ndarray:
        """A deleted statement counts as not visited, for every policy."""
        return np.where(self.history.deleted, 0.0, seconds)

    @cached_property
    def by_statement(self) -> np.ndarray:
        """The record of LookBack."""
        gaze = self.recording.gaze
        return self._without_deleted(
            statement_seconds(self.corpus, self.doc_id, gaze, self.history.statement)
        )

    @cached_property
    def by_paragraph(self) -> np.ndarray:
        gaze = self.recording.gaze
        return self._without_deleted(
            paragraph_seconds(self.corpus, self.doc_id, gaze, self.history.paragraph)
        )

    @cached_property
    def by_position(self) -> np.ndarray:
        """Ignores edits: gaze on an old text of a statement counts for the new one."""
        never = np.zeros(len(self.history.statement))
        return self._without_deleted(statement_seconds(self.corpus, self.doc_id, self.recording.gaze, never))

    @cached_property
    def by_arrival(self) -> np.ndarray:
        """LookBack, but each sample is matched to the version on the screen when the sample arrives."""
        gaze, arrival = self.recording.gaze, self.recording.arrival
        late = Gaze(arrival, gaze.x, gaze.y, np.searchsorted(self.edit_times, arrival, side="right"))
        return self._without_deleted(
            statement_seconds(self.corpus, self.doc_id, late, self.history.statement)
        )

    @property
    def records(self) -> dict[str, np.ndarray]:
        """Recorded seconds per statement, by tracking method."""
        return {
            "LookBack": self.by_statement,
            "Paragraph": self.by_paragraph,
            "Position": self.by_position,
            "Arrival": self.by_arrival,
        }

    def expected(self, spread_lines: float | None = None) -> np.ndarray:
        """Gaze shared among near statements; by default with the true size of offset and jitter."""
        if spread_lines is None:
            spread_lines = max(self.settings.offset / 2**0.5, 0.05) + self.settings.jitter
        gaze, since = self.recording.gaze, self.history.statement
        return expected_seconds(self.corpus, self.doc_id, gaze, since, spread_lines * LINE_PX)

    def task_scores(self, scorer: str) -> dict[int, float]:
        """Highest score of each candidate over the worker's questions."""
        scores = self.corpus.scores[scorer]
        return {i: max(scores[f"{self.doc_id}|{i}|{fact}"] for fact in self.facts) for i in self.candidates}

    def rank(self, items: Iterable[int], key: Callable[[int], object]) -> list[int]:
        return sorted(items, key=key, reverse=True)

    def rank_by_task(self, scores: dict[int, float], items: Iterable[int]) -> list[int]:
        """The gaze-free policy: by score, nearly equal scores by the latest edit."""
        latest = self.history.statement * LATEST
        return self.rank(items, lambda i: scores[i] + latest[i])

    def rank_unvisited_first(
        self, scores: dict[int, float], items: Iterable[int], seconds: np.ndarray, visit_s: float = VISIT_S
    ) -> list[int]:
        """Statements without a recorded visit first; within both groups by score."""
        latest = self.history.statement * LATEST
        return self.rank(items, lambda i: (seconds[i] < visit_s, scores[i] + latest[i]))

    def rank_error_aware(
        self, scores: dict[int, float], items: Iterable[int], expected: np.ndarray, tau: float
    ) -> list[int]:
        """Score lowered gradually by the expected gaze time instead of a visit threshold."""
        latest = self.history.statement * LATEST
        return self.rank(items, lambda i: scores[i] * np.exp(-expected[i] / tau) + latest[i])

    def visit_errors(self, seconds: np.ndarray, visit_s: float = VISIT_S) -> tuple[int, int, int, int]:
        """Wrong visits out of the statements seen only before their last edit, and
        lost visits out of the edited statements seen after it."""
        edited = self.history.statement > 0
        seen = self.true_seconds >= VISIT_S
        only_before = (self.true_seconds_ever >= VISIT_S) & ~seen & edited & ~self.history.deleted
        recorded = seconds >= visit_s
        return (
            int((only_before & recorded).sum()),
            int(only_before.sum()),
            int((seen & edited & ~recorded).sum()),
            int((seen & edited).sum()),
        )


def simulate(corpus: Corpus, doc_id: str, number: int, settings: Settings) -> Session:
    rng, edit_times, gaze, facts = read(corpus, doc_id, number, settings)
    history = EditHistory.from_versions(corpus.docs[doc_id], edit_times)
    recording = record(rng, gaze, edit_times, doc_id, number, settings)
    return Session(corpus, doc_id, number, settings, edit_times, history, gaze, recording, facts)


_corpus: Corpus | None = None


def _set_corpus(corpus: Corpus) -> None:
    global _corpus
    _corpus = corpus


def _call(job: tuple) -> object:
    function, arguments = job
    return function(_corpus, *arguments)


class Workers:
    """A pool of processes that hold one corpus. Results come back in the order of the jobs."""

    def __init__(self, corpus: Corpus, processes: int | None = None):
        self.corpus = corpus
        self._pool = mp.Pool(processes, initializer=_set_corpus, initargs=(corpus,))

    def __enter__(self) -> Workers:
        return self

    def __exit__(self, *_) -> None:
        self._pool.terminate()
        self._pool.join()

    def map(self, function: Callable, jobs: Iterable[tuple], chunksize: int = 25) -> list:
        """function(corpus, *job) for every job; function must be defined at the top of a module."""
        return self._pool.map(_call, [(function, job) for job in jobs], chunksize)

    def sessions(self, function: Callable, split: str, repeats: int, *arguments) -> list:
        """function(corpus, document, session number, *arguments) for all sessions of a split."""
        documents = self.corpus.in_split(split)
        return self.map(function, [(d, k, *arguments) for d in documents for k in range(repeats)])
