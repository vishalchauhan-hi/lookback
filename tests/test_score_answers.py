"""The scoring of the label check, on invented answers. These are test inputs, not annotations."""

import numpy as np
import pytest

import score_answers as s


def fixture_pairs():
    return {f"p{i}": {"label": int(i < 4), "question": "?"} for i in range(24)}


def test_kappa_by_hand():
    table = np.array([[20, 5], [10, 15]])
    assert s.agreement(table) == pytest.approx(0.7)
    assert s.cohen_kappa(table) == pytest.approx(0.4)
    assert np.isnan(s.cohen_kappa(np.array([[5, 0], [0, 0]])))


def test_rare_stratum_is_weighted_back():
    """All 4 "changed" and 5 of 20 "same" pairs drawn; one "same" pair is judged "changed"."""
    pairs = fixture_pairs()
    drawn = [f"p{i}" for i in range(9)]
    answers = {i: "changed" if pairs[i]["label"] else "same" for i in drawn} | {"p8": "changed"}
    report = s.compare(answers, pairs, {"first": {i: float(pairs[i]["label"]) for i in pairs}})
    assert report["sample"]["agreement"] == pytest.approx(8 / 9)
    assert report["weighted_to_all_pairs"]["agreement"] == pytest.approx(20 / 24)
    # the pair stands for four pairs, so the model misses 4 of 8 changes
    assert report["models_against_answers_weighted"]["first"]["recall"] == pytest.approx(0.5)
    assert [d["id"] for d in report["differences"]] == ["p8"]


def test_unclear_pairs_are_left_out():
    pairs = fixture_pairs()
    answers = {"p0": "unclear", "p1": "changed", "p5": "same"}
    report = s.compare(answers, pairs, {})
    assert report["unclear"] == ["p0"] and report["sample"]["agreement"] == 1


@pytest.mark.parametrize(
    "text", ["id,answer\na,same\n", "id,answer\na,same\na,same\n", "id,answer\na,same\nb,\n"]
)
def test_incomplete_files_are_refused(tmp_path, text):
    file = tmp_path / "answers.csv"
    file.write_text(text)
    with pytest.raises(ValueError):
        s.read_answers(file, ["a", "b"])
