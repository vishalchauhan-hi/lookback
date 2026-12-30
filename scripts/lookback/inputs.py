"""Inputs of Adaptive LookBack: what a running system can observe about each changed statement."""

from __future__ import annotations

import numpy as np

from lookback.corpus import EDITS, LINE_PX, SAMPLE_HZ, SESSION_S
from lookback.reading import Gaze
from lookback.record import by_version, distance, expected_seconds, paragraph_seconds, statement_seconds
from lookback.session import Session

COLUMN_PX, MARGIN_PX = 620, 20
FAR = 99.0  # lines; no gaze sample near the statement
# The task score is added per classifier by adaptive.py. Times in seconds, distances in lines.
NAMES = (
    "sentence_s",  # gaze on the statement since its last edit
    "paragraph_s",  # gaze on its paragraph since the last edit there
    "soft_s",  # gaze shared among near statements
    "near1_s",  # gaze within one, two and three lines
    "near2_s",
    "near3_s",
    "nearest",  # distance of the closest sample since the edit
    "before_s",  # gaze before the last edit
    "since_edit",
    "n_edits",
    "deleted",
    "length",  # of the text, in columns
    "line",  # position on the page
    "in_paragraph",  # statements in the paragraph
    "n_changed",  # candidates in the document
    "cover_since",  # share of the time with samples, since the edit and in the whole session
    "cover_all",
    "spread",  # median vertical step between samples
    "off_text",  # share of samples more than half a line from all text
)


def observed_inputs(session: Session, gaze: Gaze) -> np.ndarray:
    """One row per candidate, one column per name in NAMES. Uses no true gaze and no label."""
    corpus, doc_id, history = session.corpus, session.doc_id, session.history
    paragraph_of = corpus.docs[doc_id]["par"]
    candidates, size = session.candidates, len(paragraph_of)
    since = history.statement
    on_statement = statement_seconds(corpus, doc_id, gaze, since)
    on_paragraph = paragraph_seconds(corpus, doc_id, gaze, history.paragraph)
    on_statement[history.deleted] = on_paragraph[history.deleted] = 0
    ever = statement_seconds(corpus, doc_id, gaze, np.zeros(size))
    shared = expected_seconds(corpus, doc_id, gaze, since, LINE_PX)

    nearest, near = np.full(size, FAR), np.zeros((3, size))
    beside_text = 0
    for page, chosen in by_version(corpus, doc_id, gaze):
        gap = distance(gaze.x[chosen], gaze.y[chosen], page.lines) / LINE_PX
        beside_text += (gap.min(1) > 0.5).sum()
        for i in candidates:
            own = page.owner == i
            after = gap[gaze.t[chosen] >= since[i]][:, own]
            if after.size:
                closest = after.min(1)
                nearest[i] = min(nearest[i], closest.min())
                for j in range(3):
                    near[j, i] += (closest <= j + 1).sum() / SAMPLE_HZ
    steps = np.abs(np.diff(gaze.y))[np.diff(gaze.t) < 0.03] / LINE_PX
    spread = np.median(steps) if len(steps) else 1.0

    final, rows = corpus.pages(doc_id)[EDITS], []
    for i in candidates:
        length = line = 0.0
        if not history.deleted[i]:
            boxes = final.lines[final.owner == i]
            length = (boxes[:, 2] - boxes[:, 0]).sum() / COLUMN_PX
            line = (boxes[0, 1] - MARGIN_PX) / LINE_PX
        remaining = SESSION_S - since[i]
        rows.append(
            (
                on_statement[i],
                on_paragraph[i],
                shared[i],
                *near[:, i],
                min(nearest[i], 10),
                max(ever[i] - on_statement[i], 0),
                remaining,
                history.count[i],
                history.deleted[i],
                length,
                line,
                paragraph_of.count(paragraph_of[i]),
                len(candidates),
                (gaze.t >= since[i]).sum() / SAMPLE_HZ / remaining,
                len(gaze) / (SESSION_S * SAMPLE_HZ),
                spread,
                beside_text / max(1, len(gaze)),
            )
        )
    return np.array(rows, "f4").reshape(-1, len(NAMES))


def transform(raw: np.ndarray, task_score: np.ndarray, leave_out: tuple[str, ...] = ()) -> np.ndarray:
    """Inputs as the network gets them: times and distances on a log scale, the score with its log odds."""
    on_log_scale = NAMES[:9]
    values = raw.astype("f8")
    for name in on_log_scale:
        column = NAMES.index(name)
        values[:, column] = np.log1p(5 * values[:, column])
    p = np.clip(task_score, 1e-5, 1 - 1e-5)
    values = np.column_stack([values, np.log(p / (1 - p)), task_score])
    return values[:, [name not in leave_out for name in (*NAMES, "task", "task")]]
