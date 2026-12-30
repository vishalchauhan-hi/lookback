"""The simulation must keep giving the sessions behind the published results.

data/reference_sessions.json was written by the code of commit 97539b3, before the shared modules in
scripts/lookback existed.
"""

import json
from pathlib import Path

import numpy as np
import pytest

import adaptive_sim
import recenter_sim
import replay
import replay_more
import session_log
from lookback.corpus import load_json
from lookback.reading import Settings

REFERENCE = json.loads((Path(__file__).parent / "data" / "reference_sessions.json").read_text())
OLD_NAMES = {"err": "offset", "glance": "glances", "delay": "delay", "drift": "drift", "task": "task_looks"}


def settings_from(old: dict) -> Settings:
    return Settings(**{OLD_NAMES[k]: v for k, v in old.items() if k in OLD_NAMES})


def label(case: dict) -> str:
    return " ".join(str(a) for a in case["args"])


@pytest.fixture(scope="module")
def fixed():
    stored = load_json("results/replay.json")
    return stored["thr"], stored["tau"]


@pytest.mark.parametrize("case", REFERENCE["replay"], ids=label)
def test_main_experiment(corpus, fixed, case):
    doc_id, number, old = case["args"]
    thresholds = {s: fixed[0][s] for s in ("main_17", "rules", "truth")}
    result = replay.review(
        corpus, doc_id, number, settings_from(old), thresholds,
        tau=old.get("tau", 0.4), visit_s=old.get("dwell", 0.2), extra="strict" in old,
    )  # fmt: skip
    result["r"] = {name: list(v) for name, v in result["r"].items()}
    result["v"] = {name: list(v) for name, v in result["v"].items()}
    assert result == case["out"]


@pytest.mark.parametrize("case", REFERENCE["more"], ids=label)
def test_sensitivity_analyses(corpus, fixed, case):
    doc_id, number, old, layout = case["args"]
    definitions = old.get("targets", ("s200",))
    pages = replay_more.corpus_with_layout(corpus, layout)
    result = replay_more.review(pages, doc_id, number, settings_from(old), *fixed, definitions)
    assert json.loads(json.dumps({k: result[k] for k in ("nt", "r", "v")})) == case["out"]


@pytest.mark.parametrize("case", REFERENCE["log"], ids=label)
def test_session_log(corpus, fixed, case):
    assert session_log.describe(corpus, *case["args"], *fixed) == case["out"]


@pytest.mark.parametrize("case", REFERENCE["inputs"], ids=label)
def test_inputs_of_the_adaptive_policy(adaptive_corpus, case):
    row = adaptive_sim.observe(adaptive_corpus, *case["args"])
    np.testing.assert_allclose(row["X"], case["x"], atol=1e-6)
    np.testing.assert_allclose(row["p"], case["p"], atol=1e-8)
    np.testing.assert_allclose(row["last"], case["last"], atol=1e-8)
    assert row["y"].tolist() == case["y"]


@pytest.mark.parametrize("case", REFERENCE["recentred"], ids=label)
def test_recentered_inputs(adaptive_corpus, case):
    row = recenter_sim.observe(adaptive_corpus, *case["args"])
    np.testing.assert_allclose(np.concatenate([row["X"][None], row["XR"]]), case["x"], atol=2e-5)
    np.testing.assert_allclose(row["shift"], case["shift"], atol=1e-8)
    np.testing.assert_allclose(row["true"], case["true"], atol=1e-8)
    assert row["y"].tolist() == case["y"]
