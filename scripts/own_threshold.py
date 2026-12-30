"""Check: does the lead of LookBack depend on the threshold that all policies share?

Here every policy gets the threshold that is best for itself on the development documents.

    python scripts/own_threshold.py     # writes results/own_threshold.json
"""

from __future__ import annotations

import numpy as np

from lookback.corpus import MODELS, load_corpus, load_json, save_json
from lookback.reading import Settings
from lookback.session import Workers
from lookback.stats import mean_and_interval
from replay import DEV_SESSIONS, TEST_SESSIONS, run

POLICIES = ("Task only", "Position", "Paragraph", "LookBack", "Error-aware")
GRID = (0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7)


def main() -> None:
    tau = load_json("results/replay.json")["tau"]
    with Workers(load_corpus()) as workers:

        def policies(split: str, sessions: int, threshold: float) -> dict:
            same = dict.fromkeys(MODELS, threshold)
            return run(workers, split, sessions, Settings(), same, tau=tau)["policies"]

        dev = {value: policies("dev", DEV_SESSIONS, value) for value in GRID}
        chosen = {}
        for name in (f"{policy}/{model}" for policy in POLICIES for model in MODELS):
            chosen[name] = max((round(dev[value][name]["recall"], 4), value) for value in GRID)[1]
        test = {value: policies("test", TEST_SESSIONS, value) for value in sorted(set(chosen.values()))}
    recall = {}
    for policy in POLICIES:
        runs = [test[chosen[f"{policy}/{model}"]][f"{policy}/{model}"]["fam"] for model in MODELS]
        recall[policy] = np.mean([[run_[t] for t in sorted(run_)] for run_ in runs], 0)
    results = {
        "thr": chosen,
        "recall": {policy: float(values.mean()) for policy, values in recall.items()},
        "lead": mean_and_interval(recall["LookBack"] - recall["Paragraph"]),
    }
    save_json("results/own_threshold.json", results, indent=1)
    print(results)


if __name__ == "__main__":
    main()
