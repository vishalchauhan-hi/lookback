"""The simulated reader and the errors of the simulated eye tracker.

Every random stream is seeded with the document and the session number, so a session has the same
edit times and the same true gaze in every experiment that leaves the reader unchanged.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass, replace

import numpy as np

from lookback.corpus import EDITS, FACTS, LINE_PX, SAMPLE_HZ, SESSION_S, Corpus

DRIFT_STREAM, BLOCK_STREAM, MIX_STREAM, AWAY_STREAM, TASK_STREAM = 7, 11, 13, 17, 99
TEXT_AREA = (660, 330)  # px, region of the page in which looks beside the text fall


@dataclass(frozen=True)
class Settings:
    """One condition of the simulation. Distances are in lines, times in seconds, the rest are shares."""

    offset: float = 0.5  # constant gaze error, in a random direction
    jitter: float = 0.15  # SD of the error of single samples
    lost: float = 0.05  # samples lost one by one
    delay: float = 0.1  # mean time between taking a sample and its arrival
    glances: float = 0.5  # looks at one statement; the others read on from the top of a paragraph
    task_looks: float = 0.0  # looks aimed at a statement with one of the facts that the worker needs
    drift: float = 0.0  # second error that grows linearly to this size at the end
    away: float = 0.0  # extra looks beside the text, relative to the number of samples on it
    lost_blocks: float = 0.0  # share of the session lost in blocks of 1 to 4 s
    upper_half: bool = False  # the reader never looks below the middle of the page


@dataclass(frozen=True)
class Gaze:
    """Gaze samples with the text version that was on the screen when each sample was taken."""

    t: np.ndarray
    x: np.ndarray
    y: np.ndarray
    version: np.ndarray

    def __len__(self) -> int:
        return len(self.t)

    def __getitem__(self, chosen: np.ndarray) -> Gaze:
        return Gaze(self.t[chosen], self.x[chosen], self.y[chosen], self.version[chosen])


def stream(doc_id: str, session: int, *extra: int) -> np.random.Generator:
    return np.random.default_rng([zlib.crc32(doc_id.encode()), session, *extra])


def draw_facts(rng: np.random.Generator) -> list[str]:
    return [str(fact) for fact in rng.choice(list(FACTS), 3, replace=False)]


def read(
    corpus: Corpus, doc_id: str, session: int, settings: Settings
) -> tuple[np.random.Generator, np.ndarray, Gaze, list[str]]:
    """One simulated reading.

    Returns the random stream (the tracker continues it), the edit times, the true gaze and the
    three facts that the worker needs.
    """
    doc, pages = corpus.docs[doc_id], corpus.pages(doc_id)
    facts = draw_facts(stream(doc_id, session, TASK_STREAM)) if settings.task_looks else None
    wanted = []
    if facts:
        # the derived time also needs the sentence with the time it builds on
        sources = set(facts) | ({"t"} if "g" in facts else set())
        wanted = [i for i, held in enumerate(doc["slots"]) if set(held) & sources]
    rng = stream(doc_id, session)
    edit_times = np.sort(rng.uniform(5, 85, EDITS))
    now = rng.uniform(0, 2)
    times, xs, ys = [], [], []

    def shown() -> int:
        return np.searchsorted(edit_times, now, side="right")

    def fixate(statement: int, along: float, duration: float) -> None:
        """Look at one point of a statement; `along` is the share of its text to the left of the point."""
        nonlocal now
        page = pages[shown()]
        boxes = np.flatnonzero(page.owner == statement)
        if len(boxes):
            width = page.lines[boxes, 2] - page.lines[boxes, 0]
            target = along * width.sum()
            line = min(np.searchsorted(np.cumsum(width), target), len(boxes) - 1)
            left, top, right, bottom = page.lines[boxes[line]]
            x = min(left + target - (np.cumsum(width)[line] - width[line]), right)
            count = int(duration * SAMPLE_HZ)
            times.append(now + np.arange(count) / SAMPLE_HZ)
            xs.append(np.full(count, x))
            ys.append(np.full(count, (top + bottom) / 2))
        now += duration + 0.03

    def read_statement(statement: int, page) -> None:
        boxes = page.lines[page.owner == statement]
        count = max(2, int((boxes[:, 2] - boxes[:, 0]).sum() // 60))
        for i in range(count):
            fixate(statement, (i + 0.5) / count, 0.22)

    while now < SESSION_S:
        if rng.random() < 0.35:  # the worker looks away from the page
            now += rng.uniform(3, 8)
            continue
        page = pages[shown()]
        visible = np.unique(page.owner)
        wanted_here = [i for i in wanted if i in visible]
        if wanted_here and rng.random() < settings.task_looks:
            read_statement(rng.choice(wanted_here), page)
        elif rng.random() < settings.glances:
            statement = rng.choice(visible)
            for _ in range(2):
                fixate(statement, rng.uniform(0.1, 0.9), 0.25)
        else:
            paragraph = rng.choice(doc["par"])
            statements = [i for i in visible if doc["par"][i] == paragraph]
            if not statements:
                continue
            for statement in statements[: rng.integers(1, len(statements) + 1)]:
                read_statement(statement, page)
        now += rng.uniform(0.2, 1.5)

    t, x, y = map(np.concatenate, (times, xs, ys))
    inside = t < SESSION_S
    gaze = Gaze(t[inside], x[inside], y[inside], np.searchsorted(edit_times, t[inside], side="right"))
    if settings.upper_half:
        middle = np.array([text_middle(corpus, doc_id, v)[1] for v in range(EDITS + 1)])
        gaze = gaze[gaze.y <= middle[gaze.version]]
    return rng, edit_times, gaze, facts or draw_facts(rng)


def text_middle(corpus: Corpus, doc_id: str, version: int) -> tuple[float, float]:
    """Middle of the text of one version: between the outer edges, and between first and last line."""
    lines = corpus.pages(doc_id)[version].lines
    centers = (lines[:, 1] + lines[:, 3]) / 2
    return (lines[:, 0].min() + lines[:, 2].max()) / 2, (centers.min() + centers.max()) / 2


@dataclass(frozen=True)
class Recording:
    """What the tracker delivers, and the constant error it had (dx, dy in lines; no system sees this)."""

    gaze: Gaze
    arrival: (
        np.ndarray | None
    )  # arrival time of each sample; not modelled together with looks beside the text
    true_offset: tuple[float, float]


def record(
    rng: np.random.Generator,
    gaze: Gaze,
    edit_times: np.ndarray,
    doc_id: str,
    session: int,
    settings: Settings,
) -> Recording:
    """Add the errors of the tracker to the true gaze.

    The order of the draws is part of the experiment: changing it would change every stored result.
    """
    size = len(gaze)
    angle = rng.uniform(0, 2 * np.pi)
    offset, jitter = settings.offset * LINE_PX, settings.jitter * LINE_PX
    kept = rng.random(size) > settings.lost
    x = gaze.x + offset * np.cos(angle) + rng.normal(0, jitter, size)
    y = gaze.y + offset * np.sin(angle) + rng.normal(0, jitter, size)
    arrival = gaze.t + settings.delay * rng.uniform(0.5, 1.5, size)
    if settings.drift:
        direction = stream(doc_id, session, DRIFT_STREAM).uniform(0, 2 * np.pi)
        x = x + settings.drift * LINE_PX * gaze.t / SESSION_S * np.cos(direction)
        y = y + settings.drift * LINE_PX * gaze.t / SESSION_S * np.sin(direction)
    noisy = replace(gaze, x=x, y=y)
    if settings.away:
        noisy, kept = _look_beside_text(noisy, kept, edit_times, doc_id, session, settings)
        arrival = None
    if settings.lost_blocks:
        kept = kept & ~_lost_blocks(noisy.t, doc_id, session, settings.lost_blocks)
    return Recording(
        noisy[kept],
        None if arrival is None else arrival[kept],
        (settings.offset * np.cos(angle), settings.offset * np.sin(angle)),
    )


def _slot(t: np.ndarray) -> np.ndarray:
    """Index of the sampling interval that a time falls into."""
    return np.minimum((t * SAMPLE_HZ).astype(int), SESSION_S * SAMPLE_HZ - 1)


def _look_beside_text(
    gaze: Gaze, kept: np.ndarray, edit_times: np.ndarray, doc_id: str, session: int, settings: Settings
) -> tuple[Gaze, np.ndarray]:
    """Looks of 0.3 s at random places of the page, in moments without a look at the text."""
    rng = stream(doc_id, session, AWAY_STREAM)
    length = 15  # samples per look
    slots = SESSION_S * SAMPLE_HZ
    taken = np.zeros(slots, bool)
    taken[_slot(gaze.t)] = True
    needed, looks = int(settings.away * len(gaze)), []
    for _ in range(5000):
        if length * len(looks) >= needed:
            break
        start = int(rng.uniform(0, slots - length))
        if not taken[start : start + length].any():
            taken[start : start + length] = True
            looks.append((start, rng.uniform(0, TEXT_AREA[0]), rng.uniform(0, TEXT_AREA[1])))
    if not looks:
        return gaze, kept
    t = np.concatenate([np.arange(start, start + length) / SAMPLE_HZ for start, _, _ in looks])
    jitter = rng.normal(0, settings.jitter * LINE_PX, (2, len(t)))
    x = np.concatenate([gaze.x, np.repeat([look[1] for look in looks], length) + jitter[0]])
    y = np.concatenate([gaze.y, np.repeat([look[2] for look in looks], length) + jitter[1]])
    kept = np.concatenate([kept, rng.random(len(t)) > settings.lost])
    t = np.concatenate([gaze.t, t])
    order = np.argsort(t, kind="stable")
    version = np.searchsorted(edit_times, t[order], side="right")
    return Gaze(t[order], x[order], y[order], version), kept[order]


def _lost_blocks(t: np.ndarray, doc_id: str, session: int, share: float) -> np.ndarray:
    """Marks the samples in blocks of 1 to 4 s, drawn until the wanted share of the session is lost."""
    rng = stream(doc_id, session, BLOCK_STREAM)
    lost = np.zeros(SESSION_S * SAMPLE_HZ, bool)
    while lost.mean() < share:
        start = int(rng.uniform(0, len(lost)))
        lost[start : start + int(rng.uniform(SAMPLE_HZ, 4 * SAMPLE_HZ))] = True
    return lost[_slot(t)]
