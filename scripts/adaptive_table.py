"""All results of adaptive.py as one table (results/adaptive_results.csv)."""

from __future__ import annotations

import csv

from lookback.corpus import ROOT, load_json


def main() -> None:
    with (ROOT / "results/adaptive_results.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow("test_set condition policy measure mean ci_low ci_high seed17 seed29 seed43".split())
        for split in ("test", "fresh"):
            for condition, found in load_json(f"results/adaptive_{split}.json").items():
                if condition == "cutoffs":
                    continue
                for policy, values in found["policy"].items():
                    for measure, value in values.items():
                        # an ablation without a valid cutoff has fewer than three runs
                        runs = (value["seeds"] + ["", ""])[:3]
                        writer.writerow(
                            [split, condition, policy, measure, value["mean"], *value["ci"], *runs]
                        )
                for policy, error in found["calibration"].items():
                    writer.writerow(
                        [split, condition, policy, "calibration_error", error, "", "", "", "", ""]
                    )


if __name__ == "__main__":
    main()
