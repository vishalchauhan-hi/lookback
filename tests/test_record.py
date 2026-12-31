"""Edge cases of the gaze record on a small page with known boxes."""

import numpy as np
import pytest

from lookback.corpus import Corpus
from lookback.reading import Gaze, Recording, Settings
from lookback.record import VISIT_S, EditHistory, paragraph_seconds, statement_seconds
from lookback.session import Session

EDIT_TIMES = np.arange(10, 101, 10) * 0.8  # 8, 16, ... 80 s
LINE_Y = (32, 56, 96)  # middle of the three statements; the first two share a paragraph


def page(shown):
    return [[i, [[20, LINE_Y[i] - 12, 300, 24]]] for i in shown]


@pytest.fixture
def small():
    """Statement 0 changes at 8 s, statement 2 is deleted at 16 s."""
    texts = [["a", "b", "c"], ["A", "b", "c"]] + [["A", "b", None]] * 9
    layout = [page([0, 1, 2])] * 2 + [page([0, 1])] * 9
    doc = {"id": "d", "split": "test", "family": "f", "par": [0, 0, 1], "texts": texts}
    candidates = {"d": {"cand": [0, 2], "rel": {"0": ["t"], "2": ["p"]}}}
    return Corpus({"d": doc}, {"d": layout}, candidates)


def look(statement, start, samples, dy=0.0):
    t = start + np.arange(samples) / 50
    y = np.full(samples, LINE_Y[statement] + dy, float)
    return Gaze(t, np.full(samples, 100.0), y, np.searchsorted(EDIT_TIMES, t, side="right"))


def session(corpus, gaze):
    history = EditHistory.from_versions(corpus.docs["d"], EDIT_TIMES)
    return Session(
        corpus,
        "d",
        0,
        Settings(),
        EDIT_TIMES,
        history,
        gaze,
        Recording(gaze, gaze.t, (0, 0)),
        ["t", "p", "w"],
    )


def test_gaze_before_the_edit_does_not_count(small):
    early = session(small, look(0, 2, 50))
    assert early.by_statement[0] == 0 and early.by_position[0] == 1
    assert early.targets() == [0, 2]


def test_gaze_after_the_edit_counts(small):
    late = session(small, look(0, 20, 50))
    assert late.by_statement[0] == 1
    assert late.targets() == [2]


@pytest.mark.parametrize("samples, visited", [(9, False), (10, True)])
def test_visit_needs_exactly_200_ms(small, samples, visited):
    assert (0 not in session(small, look(0, 20, samples)).targets()) == visited


def test_ten_samples_are_a_visit_across_an_edit_elsewhere(small):
    """One sample before the edit at 16 s and nine after it; 1/50 + 9/50 is just below 0.2 as a float."""
    seen = session(small, look(1, 16 - 1 / 50, 10))
    assert len(np.unique(seen.true_gaze.version)) == 2
    assert seen.by_statement[1] == seen.by_paragraph[1] == VISIT_S


def test_paragraph_record_mixes_neighbours(small):
    """A look at the unchanged neighbour is a visit for the paragraph record, but not for LookBack."""
    neighbour = session(small, look(1, 20, 50))
    assert neighbour.by_statement[0] == 0 and neighbour.by_paragraph[0] == 1


def test_deleted_statement_is_never_visited(small):
    seen = session(small, look(2, 9, 50))
    assert seen.by_position[2] == 0 and seen.by_statement[2] == 0


def test_no_gaze_at_all(small):
    empty = session(small, look(0, 20, 0))
    assert not empty.by_statement.any() and not empty.by_paragraph.any() and not empty.by_arrival.any()
    assert empty.targets() == [0, 2]


@pytest.mark.parametrize("dy, seconds", [(-36, 1), (-36.1, 0)])
def test_gaze_beyond_one_line_is_dropped(small, dy, seconds):
    gaze, since = look(0, 20, 50, dy), np.zeros(3)
    assert statement_seconds(small, "d", gaze, since)[0] == seconds
    assert paragraph_seconds(small, "d", gaze, {0: 0.0, 1: 0.0})[0] == seconds


def test_arrival_time_moves_old_gaze_to_the_new_version(small):
    """Samples taken just before an edit and delivered after it are wrong visits without capture times."""
    gaze = look(0, 7.5, 20)
    late = session(small, gaze)
    late.recording = Recording(gaze, gaze.t + 0.6, (0, 0))
    assert late.by_statement[0] == 0 and late.by_arrival[0] == pytest.approx(0.4)
    assert late.visit_errors(late.by_arrival)[:2] == (1, 1)
