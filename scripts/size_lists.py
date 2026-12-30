"""How often a list appears in sessions without a target, for the three model sizes, when visited edits
are lowered or hidden.

    python scripts/size_lists.py        # writes results/size_lists.json
"""

from __future__ import annotations

import numpy as np

from lookback.corpus import load_json, save_json
from lookback.reading import Settings
from lookback.session import Workers
from replay import TEST_SESSIONS, run
from size_table import ALL_RUNS, OFFSETS, RUNS, corpus_with_sizes

POLICIES = ("Task only", "LookBack", "LookBack strict")


def main() -> None:
    thresholds = {
        name: values["threshold"] for name, values in load_json("results/size.json")["runs"].items()
    }
    measured, results = {name: load_json(f"results/size_{name}.json") for name in ALL_RUNS}, {}
    with Workers(corpus_with_sizes(measured)) as workers:
        for offset in OFFSETS:
            settings = Settings(offset=offset)
            found = run(workers, "test", TEST_SESSIONS, settings, thresholds, extra=True)["policies"]

            def mean(policy: str, names: tuple[str, ...], measure: str, found=found) -> float:
                return float(np.mean([found[f"{policy}/{name}"][measure] for name in names]))

            results[str(offset)] = {
                size: {
                    p: {"recall": mean(p, names, "recall"), "lists": mean(p, names, "empty")}
                    for p in POLICIES
                }
                for size, names in RUNS.items()
            }
            if offset == 0.5:
                recall = [list(found[f"LookBack/{name}"]["fam"].values()) for name in RUNS["small"]]
                by_template = np.mean(recall, 0)
                spread = [float(by_template.min()), float(by_template.max())]
                results["template range, small, LookBack"] = spread
    save_json("results/size_lists.json", results, indent=1)
    print(results)


if __name__ == "__main__":
    main()
