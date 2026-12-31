"""The gaze record of LookBack: how long was each statement looked at since its text last changed?"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lookback.corpus import LINE_PX, SAMPLE_HZ, Corpus, Page
from lookback.reading import Gaze

VISIT_S = 0.2  # gaze time that counts as a visit


@dataclass(frozen=True)
class EditHistory:
    """When the text of each statement and paragraph last changed (0: never), from the versions alone."""

    statement: np.ndarray
    paragraph: dict[int, float]
    count: np.ndarray  # edits per statement
    deleted: np.ndarray  # statements that are gone in the last version

    @classmethod
    def from_versions(cls, doc: dict, edit_times: np.ndarray) -> EditHistory:
        size = len(doc["par"])
        statement, count = np.zeros(size), np.zeros(size)
        paragraph = dict.fromkeys(set(doc["par"]), 0.0)
        for before, after, time in zip(doc["texts"], doc["texts"][1:], edit_times, strict=False):
            for i in range(size):
                if before[i] != after[i]:
                    statement[i] = paragraph[doc["par"][i]] = time
                    count[i] += 1
        return cls(statement, paragraph, count, np.array([text is None for text in doc["texts"][-1]]))


def distance(gaze_x: np.ndarray, gaze_y: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Distance of every sample (rows) to every box (columns) in px; 0 inside a box."""
    x, y = gaze_x[:, None], gaze_y[:, None]
    dx = np.maximum(np.maximum(boxes[None, :, 0] - x, x - boxes[None, :, 2]), 0)
    dy = np.maximum(np.maximum(boxes[None, :, 1] - y, y - boxes[None, :, 3]), 0)
    return np.hypot(dx, dy)


def by_version(corpus: Corpus, doc_id: str, gaze: Gaze) -> list[tuple[Page, np.ndarray]]:
    """The layouts that were looked at, each with a mask of its samples."""
    return [(corpus.pages(doc_id)[v], gaze.version == v) for v in np.unique(gaze.version)]


def statement_seconds(corpus: Corpus, doc_id: str, gaze: Gaze, since: np.ndarray) -> np.ndarray:
    """Seconds of gaze per statement after `since`; a sample goes to the nearest one within a line."""
    samples = np.zeros(len(since))  # whole samples are added, so ten of them are exactly 0.2 s
    for page, chosen in by_version(corpus, doc_id, gaze):
        gap = distance(gaze.x[chosen], gaze.y[chosen], page.lines)
        nearest = page.owner[gap.argmin(1)]
        counted = (gap.min(1) <= LINE_PX) & (gaze.t[chosen] >= since[nearest])
        samples += np.bincount(nearest[counted], minlength=len(since))
    return samples / SAMPLE_HZ


def paragraph_seconds(corpus: Corpus, doc_id: str, gaze: Gaze, since: dict[int, float]) -> np.ndarray:
    """Seconds of gaze on the paragraph of each statement after the last edit anywhere in it."""
    paragraph_of = np.array(corpus.docs[doc_id]["par"])
    samples = np.zeros(len(paragraph_of))
    for page, chosen in by_version(corpus, doc_id, gaze):
        gap = distance(gaze.x[chosen], gaze.y[chosen], page.paragraphs)
        nearest = page.paragraph_ids[gap.argmin(1)]
        close = gap.min(1) <= LINE_PX
        for p in page.paragraph_ids:
            counted = (nearest == p) & close & (gaze.t[chosen] >= since[p])
            samples[paragraph_of == p] += counted.sum()
    return samples / SAMPLE_HZ


def expected_seconds(
    corpus: Corpus, doc_id: str, gaze: Gaze, since: np.ndarray, spread_px: float
) -> np.ndarray:
    """Like statement_seconds, but each sample is shared among near lines by a Gaussian of the gaze error."""
    seconds = np.zeros(len(since))
    for page, chosen in by_version(corpus, doc_id, gaze):
        weight = np.exp(-(distance(gaze.x[chosen], gaze.y[chosen], page.lines) ** 2) / 2 / spread_px**2)
        weight /= weight.sum(1, keepdims=True) + np.exp(-4.5)  # a sample 3 SD from all text counts half
        weight *= gaze.t[chosen][:, None] >= since[page.owner][None, :]
        np.add.at(seconds, page.owner, weight.sum(0) / SAMPLE_HZ)
    return seconds
