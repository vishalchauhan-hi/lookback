"""Averages over documents and templates, and bootstrap intervals over templates."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

DRAWS = 5000
SEED = 7


def template_means(values: Iterable[tuple[str, str, float]]) -> dict[str, float]:
    """(template, document, value) -> mean per template of the document means."""
    tree: dict[str, dict[str, list[float]]] = {}
    for template, document, value in values:
        tree.setdefault(template, {}).setdefault(document, []).append(value)
    return {t: float(np.mean([np.mean(v) for v in docs.values()])) for t, docs in tree.items()}


def resamples(size: int, draws: int = DRAWS, seed: int = SEED) -> np.ndarray:
    """Row i holds the templates of bootstrap sample i. The same rows are used for every method."""
    return np.random.default_rng(seed).integers(0, size, (draws, size))


def interval(values: np.ndarray, draws: int = DRAWS, seed: int = SEED) -> list[float]:
    """95% percentile interval of the mean over templates."""
    means = np.asarray(values)[resamples(len(values), draws, seed)].mean(1)
    return [float(v) for v in np.quantile(means, [0.025, 0.975])]


def mean_and_interval(values: np.ndarray, draws: int = DRAWS, seed: int = SEED) -> list[float]:
    return [float(np.mean(values)), *interval(values, draws, seed)]
