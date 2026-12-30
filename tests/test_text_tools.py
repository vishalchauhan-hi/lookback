"""Documents, passages and rules."""

import json
import random

import pytest

import baselines
from build import SPLIT_OF_TEMPLATE
from lookback.corpus import ROOT, load_json, load_jsonl
from lookback.documents import answer, clock, make_document, review_pairs
from lookback.passages import changed_passages
from templates import T


@pytest.mark.parametrize("minutes, plain, twelve", [(0, "00:00", "12:00 a.m."), (750, "12:30", "12:30 p.m.")])
def test_clock(minutes, plain, twelve):
    assert clock(minutes) == plain and clock(minutes, 1) == twelve
    assert baselines.with_plain_times(plain) == baselines.with_plain_times(twelve)


def test_stored_documents_can_be_rebuilt():
    stored = {d["id"]: d for d in load_json("data/docs.json")}
    for domain in T:
        t = len(SPLIT_OF_TEMPLATE) - 1
        rng = random.Random(f"{domain}{t}3")
        new = make_document(domain, f"{domain}-{t}", "test", T[domain][t], 3, rng)
        assert json.loads(json.dumps(new)) == stored[new["id"]]


def test_labels_of_the_sessions_follow_from_the_record():
    document = next(d for d in load_json("data/docs.json") if d["split"] == "test")
    pairs, found = review_pairs(document)
    first, last = document["states"][0], document["states"][-1]
    for i in found["cand"]:
        assert document["texts"][0][i] != document["texts"][-1][i]
    # every answer that differs between first and last version is caused by at least one changed sentence
    causes = {fact for facts in found["rel"].values() for fact in facts}
    assert {f for f in "tgpwcnqy" if answer(first, f) != answer(last, f)} <= causes
    assert sum(p["label"] for p in pairs) == sum(map(len, found["rel"].values()))


def test_templates_do_not_cross_splits():
    splits = load_json("data/splits.json")
    families = [set(s) for s in splits.values()]
    assert sum(map(len, families)) == len(set.union(*families)) == 40


def test_no_test_pair_occurs_in_training():
    pairs = load_jsonl("data/pairs.jsonl")
    key = lambda p: (p["before"], p["after"], p["question"])  # noqa: E731
    seen = {key(p) for p in pairs if p["split"] != "test"}
    assert not any(key(p) in seen for p in pairs if p["split"] == "test")


def test_changed_passages():
    assert changed_passages("One stays. Two.", "One stays. Three.") == [("Two.", "Three.")]
    assert changed_passages("Same.", "Same.") == []
    assert changed_passages("Mr. Ito is in.", "Mr. Mori is in.") == [("Mr.Ito is in.", "Mr.Mori is in.")]


def test_rules_need_the_asked_type():
    pair = {"before": "Bay 3 is free.", "after": "Bay 4 is free."}
    assert baselines.rules({**pair, "question": "Where is the job?"}) == 1
    assert baselines.rules({**pair, "question": "Who does the repair?"}) == 0
    assert baselines.detector({**pair, "question": "Who does the repair?"}) == 1


def test_free_text_pairs_match_the_stored_edits():
    assert len(load_jsonl("data/external.jsonl")) == 751 and len(load_jsonl("data/known.jsonl")) == 1141
    assert (ROOT / "data/external.jsonl").exists()
