"""Recentering against the other policies. Their weights, cutoffs and rule settings are the saved ones.

python scripts/recenter.py dev      # results/recenter_settings.json, only for the tuned variant
python scripts/recenter.py test     # or fresh; writes results/recenter_<split>.json and .csv
"""

from __future__ import annotations

import csv
import sys

import numpy as np

from adaptive import (
    HIDE_AFTER_S,
    MAX_BESIDE_TEXT,
    TUNING,
    Data,
    all_policies,
    cut,
    fill_slots,
    fixed_policy,
    interval_95,
    load,
    load_models,
    measures,
    network_probability,
    per_template,
    recall_of_lookback,
    tune,
)
from lookback.corpus import ROOT, SEEDS, load_json, save_json
from lookback.stats import resamples
from recenter_sim import CONDITIONS, VARIANTS

SETTINGS = "results/recenter_settings.json"
MEASURES = ("recall", "unnecessary")
NAME = "Recentered"
KEPT = ("No gaze", "Paragraph", "LookBack", "Visited hidden", "Rule", "Logistic", "Adaptive")
PAIRS = (
    (NAME, "Rule"),
    (NAME, "Adaptive"),
    (NAME, "LookBack"),
    ("Recentered, tuned", "Adaptive"),
    ("Adaptive, recentered", "Adaptive"),
    ("LookBack, recentered", "LookBack"),
    ("LookBack, recentered", "Paragraph"),
    ("LookBack, recentered", "Paragraph, recentered"),
    ("LookBack", "Paragraph"),
)


def recentered(data: Data, variant: str = "y_mm") -> Data:
    return {**data, "X": data["XR"][VARIANTS.index(variant)]}


def choose_settings() -> None:
    """Variant, hiding time and limit for gaze beside the text, chosen like those of the simple rule."""
    dev = {c: load("dev", c, "recenter") for c in TUNING}
    chosen = []
    for run, seed in enumerate(SEEDS):
        options = (
            (
                (variant, h, u),
                lambda data, _, run=run, v=variant, h=h, u=u: fixed_policy(
                    recentered(data, v), run, "Rule", h, u
                ),
            )
            for variant in VARIANTS
            for h in HIDE_AFTER_S
            for u in MAX_BESIDE_TEXT
        )
        best = tune(options, dev, recall_of_lookback(dev, run))
        chosen.append(best[1])
        print(seed, best)
    save_json(SETTINGS, chosen)


def policies_in(models: dict, data: Data, run: int, tuned: list) -> dict[str, tuple]:
    """The saved policies on the recorded gaze, and the ones that use recentered gaze."""
    saved = all_policies(models, data, run, ablations=False)
    results = {name: saved[name] for name in KEPT}
    moved = recentered(data)
    variant, hide_after, max_beside = tuned[run]
    results[NAME] = fixed_policy(moved, run, "Rule")  # hides after 200 ms; no setting is tuned
    results["Recentered, tuned"] = fixed_policy(
        recentered(data, variant), run, "Rule", hide_after, max_beside
    )
    results["LookBack, recentered"] = fixed_policy(moved, run, "LookBack")
    results["Paragraph, recentered"] = fixed_policy(moved, run, "Paragraph")
    probability = network_probability(models["net"][run], moved, run)
    slots = fill_slots(moved, probability, np.ones(len(moved["y"]), bool))
    results["Adaptive, recentered"] = cut(slots, models["theta"]["net"][run][1])
    return results


def matches_saved(seeds: dict, stored: dict | None) -> bool:
    """Conditions shared with adaptive.py must give its numbers again."""
    if stored is None:
        return False
    for name in ("LookBack", "Rule", "Adaptive", "Paragraph"):
        for k in MEASURES:
            if not np.allclose(seeds[name][k], stored["policy"][name][k]["seeds"], atol=1e-6):
                raise ValueError(f"{name}, {k}: not the numbers of adaptive.py")
    return True


def evaluate(models: dict, data: Data, tuned: list, stored: dict | None, draws: np.ndarray) -> dict:
    counts = {}
    for run in range(len(SEEDS)):
        for name, slots in policies_in(models, data, run, tuned).items():
            counts.setdefault(name, []).append(per_template(data, *slots))
    seeds = {
        name: {k: np.array([measures(c)[k][0] for c in runs]) for k in MEASURES}
        for name, runs in counts.items()
    }
    sampled = {
        name: {k: np.mean([measures(c, draws)[k] for c in runs], 0) for k in MEASURES}
        for name, runs in counts.items()
    }

    def difference(a: str, b: str) -> dict:
        gaps = {k: seeds[a][k] - seeds[b][k] for k in MEASURES}
        return {
            k: {
                "mean": float(g.mean()),
                "ci": interval_95(sampled[a][k] - sampled[b][k]),
                "seeds": g.tolist(),
            }
            for k, g in gaps.items()
        }

    error_left = np.abs(data["shift"][:, 0, 1] - data["true"][:, 1])
    return {
        "sessions": int(data["S"]),
        "with_target": int((data["nt"] > 0).sum()),
        "same_as_saved": matches_saved(seeds, stored),
        "vertical_error_left": [float(v) for v in np.quantile(error_left, [0.5, 0.9])],
        "policy": {
            name: {
                k: {"mean": float(v.mean()), "seeds": v.tolist(), "ci": interval_95(sampled[name][k])}
                for k, v in values.items()
            }
            for name, values in seeds.items()
        },
        "diff": {f"{a} - {b}": difference(a, b) for a, b in PAIRS},
    }


def test(split: str) -> None:
    models, tuned, draws = load_models(), load_json(SETTINGS), resamples(10)
    stored = load_json(f"results/adaptive_{split}.json")
    results, rows = {}, []
    for condition in CONDITIONS:
        data = load(split, condition, "recenter")
        results[condition] = found = evaluate(models, data, tuned, stored.get(condition), draws)
        for name, m in found["policy"].items():
            values = [round(100 * v, 2) for k in MEASURES for v in (m[k]["mean"], *m[k]["ci"])]
            rows.append([split, condition, found["with_target"], name, *values])
        print(
            split, condition, "same as adaptive.py" if found["same_as_saved"] else "new condition", flush=True
        )
    save_json(f"results/recenter_{split}.json", results, indent=1)
    header = "test_set condition sessions_with_target policy recall recall_low recall_high"
    header += " unnecessary unnecessary_low unnecessary_high"
    with (ROOT / f"results/recenter_{split}.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header.split())
        writer.writerows(rows)


if __name__ == "__main__":
    choose_settings() if sys.argv[1] == "dev" else test(sys.argv[1])
