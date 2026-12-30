"""Differences between the policies of the main experiment, with intervals over the ten test templates.

python scripts/summary.py           # reads results/replay.json, writes results/summary.json
"""

from __future__ import annotations

import numpy as np

from lookback.corpus import MODELS, load_json, save_json
from lookback.stats import mean_and_interval

SCORERS = {"model": MODELS, "rules": ("rules",), "truth": ("truth",)}
# B1, B3: one and three slots instead of two; strict: visited statements hidden instead of lowered
PAIRS = (
    ("LookBack", "Paragraph"),
    ("LookBack", "Task only"),
    ("LookBack", "Error-aware"),
    ("LookBack", "Arrival"),
    ("LookBack strict", "Paragraph strict"),
    ("LookBack strict", "Task only"),
    ("LookBack strict", "Arrival strict"),
    ("LookBack B1", "Paragraph B1"),
    ("LookBack B1", "Task only B1"),
    ("LookBack B3", "Paragraph B3"),
    ("LookBack B3", "Task only B3"),
)


def recall_table(policies: dict, policy: str, scorers: tuple[str, ...]) -> np.ndarray:
    """Recall by run (rows) and template (columns, sorted by name)."""
    runs = [policies[f"{policy}/{scorer}"]["fam"] for scorer in scorers]
    return np.array([[run[template] for template in sorted(run)] for run in runs])


def main() -> None:
    policies, results = load_json("results/replay.json")["main"]["policies"], {}
    for name, scorers in SCORERS.items():
        print("task scores:", name)
        for a, b in PAIRS:
            gap = recall_table(policies, a, scorers) - recall_table(policies, b, scorers)
            by_template = gap.mean(0)
            results[f"{name}|{a}|{b}"] = values = mean_and_interval(by_template)
            left_out = [np.delete(by_template, i).mean() for i in range(len(by_template))]
            print(
                f"  {a} - {b}: {100 * values[0]:.2f} [{100 * values[1]:.2f}, {100 * values[2]:.2f}], "
                f"positive in {(gap > 0).sum()} of {gap.size} pairs of template and run, "
                f"without one template {100 * min(left_out):.1f} to {100 * max(left_out):.1f}"
            )
    save_json("results/summary.json", results)


if __name__ == "__main__":
    main()
