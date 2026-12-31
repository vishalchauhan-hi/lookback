"""Adaptive LookBack, the simple rule and LookBack on the same sessions of the final test.
Nothing is trained or tuned here.

    python scripts/adaptive_compare.py  # writes results/adaptive_compare.json and .csv
"""

from __future__ import annotations

import csv

import numpy as np

from adaptive import all_policies, interval_95, load, load_models, measures, per_template
from lookback.corpus import ROOT, SEEDS, load_json, save_json
from lookback.stats import resamples

POLICIES = ("LookBack", "Rule", "Adaptive")
PAIRS = (("Adaptive", "Rule"), ("Adaptive", "LookBack"), ("Rule", "LookBack"))
MEASURES = ("recall", "unnecessary")
HEADER = (
    "gaze_error_lines policy compared_with measure policy_% compared_% difference_points ci_low ci_high "
    "seed17 seed29 seed43 templates_with_positive_difference"
)


def by_template(counts: dict[str, np.ndarray], measure: str) -> np.ndarray:
    return counts["rec"] if measure == "recall" else counts["empty"] / counts["none"]


def main() -> None:
    models, draws, stored = load_models(), resamples(10), load_json("results/adaptive_fresh.json")
    results, rows = {}, []
    for condition in ("0.5", "2"):
        data = load("fresh", condition)
        counts = {name: [] for name in POLICIES}
        for run in range(len(SEEDS)):
            shown = all_policies(models, data, run, ablations=False)
            for name in POLICIES:
                counts[name].append(per_template(data, *shown[name]))
        seeds = {n: {k: np.array([measures(c)[k][0] for c in counts[n]]) for k in MEASURES} for n in POLICIES}
        sampled = {
            n: {k: np.mean([measures(c, draws)[k] for c in counts[n]], 0) for k in MEASURES} for n in POLICIES
        }
        for n in POLICIES:
            for k in MEASURES:
                if not np.allclose(seeds[n][k], stored[condition]["policy"][n][k]["seeds"], atol=1e-6):
                    raise ValueError(f"{condition}, {n}, {k}: not the numbers of adaptive.py")
        differences = {}
        for a, b in PAIRS:
            differences[f"{a} - {b}"] = {}
            for k in MEASURES:
                gap = seeds[a][k] - seeds[b][k]
                templates = np.mean([by_template(c, k) for c in counts[a]], 0)
                templates = templates - np.mean([by_template(c, k) for c in counts[b]], 0)
                interval = interval_95(sampled[a][k] - sampled[b][k])
                differences[f"{a} - {b}"][k] = {
                    "mean": float(gap.mean()), "ci": interval,
                    "seeds": gap.tolist(), "templates": templates.tolist(),
                }  # fmt: skip
                values = (seeds[a][k].mean(), seeds[b][k].mean(), gap.mean(), *interval, *gap)
                row = [condition, a, b, k, *(round(100 * float(v), 3) for v in values)]
                rows.append([*row, int((templates > 0).sum())])
        results[condition] = {
            "sessions": int(data["S"]),
            "with_target": int((data["nt"] > 0).sum()),
            "value": {
                n: {
                    k: {"mean": float(seeds[n][k].mean()), "ci": interval_95(sampled[n][k])} for k in MEASURES
                }
                for n in POLICIES
            },
            "diff": differences,
        }
    cutoffs = {
        "adaptive": [tuned[1] for tuned in models["theta"]["net"]],
        "rule": [tuned[1] for tuned in models["rule"]],
    }
    save_json("results/adaptive_compare.json", {"cutoffs": cutoffs, **results}, indent=1)
    with (ROOT / "results/adaptive_compare.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(HEADER.split())
        writer.writerows(rows)
    print("cutoffs", cutoffs)
    for row in rows:
        print(*row)


if __name__ == "__main__":
    main()
