"""Numbers that are stored in more than one result file have to agree."""

import csv
import json
from collections import defaultdict

import pytest

from lookback.corpus import ROOT


def load(name: str) -> dict:
    return json.loads((ROOT / "results" / name).read_text())


@pytest.mark.parametrize("offset", ["0.5", "2"])
def test_two_slots_agree_with_the_second_calculation(offset):
    row = load("slots_by_offset.json")[f"offset {offset}, 2 slots"]
    methods = load("check_log.json")[offset]["methods"]
    for policy, recall in row["recall"].items():
        assert recall == pytest.approx(methods[policy]["recall"], abs=1e-9)


def test_one_slot_agrees_with_the_simulation():
    row = load("slots_by_offset.json")["offset 0.5, 1 slot"]
    summary = load("summary.json")
    assert row["LookBack - Paragraph"]["mean_and_interval"] == pytest.approx(
        summary["model|LookBack B1|Paragraph B1"]
    )


def test_network_rows_agree_with_the_summary():
    targets, wrong = defaultdict(int), defaultdict(int)
    with open(ROOT / "results/network_per_session.csv") as file:
        for row in csv.DictReader(file):
            targets[row["link"]] += int(row["targets"]) > 0
            wrong[row["link"]] += int(row["wrong visits own clock"])
    for link, summary in load("network_summary.json").items():
        assert targets[link] == summary["with_target"]
        assert wrong[link] == summary["wrong_visit_counts"]["own clock"][0]


@pytest.mark.parametrize("offset", ["0.5", "2"])
@pytest.mark.parametrize("slots", ["1 slot", "2 slots", "3 slots"])
def test_rule_without_gaze_uses_the_same_sessions(offset, slots):
    name = f"offset {offset}, {slots}"
    rule, stored = load("no_gaze_rule.json")[name], load("slots_by_offset.json")[name]
    for policy, recall in stored["recall"].items():
        assert rule["recall"][policy] == pytest.approx(recall, abs=1e-9)
