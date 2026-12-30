"""Weights of the adaptive network of seed 17 for the browser page (results/adaptive_net_17.json)."""

from __future__ import annotations

import numpy as np

from adaptive import load_models
from lookback.corpus import save_json


def rounded(values) -> list:
    return np.asarray(values, float).round(5).tolist()


def main() -> None:
    models = load_models()
    network = models["net"][0]
    layers = [(network["w"][f"f.{i}.weight"], network["w"][f"f.{i}.bias"]) for i in (0, 3, 6)]
    page = {
        "mu": [float(v) for v in network["mu"]],
        "sd": [float(v) for v in network["sd"]],
        "cut": models["theta"]["net"][0][1],
        "w": [[rounded(weight), rounded(bias)] for weight, bias in layers],
    }
    save_json("results/adaptive_net_17.json", page)


if __name__ == "__main__":
    main()
