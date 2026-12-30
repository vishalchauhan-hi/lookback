"""The sessions of adaptive_sim.py once more, seen after the gaze has been recentered: moved so that the
middle of its observed range lies on the middle of the text. This uses only what is known at the review.

    python scripts/recenter_sim.py dev test fresh
"""

from __future__ import annotations

import sys
from dataclasses import replace

import numpy as np

import adaptive_sim
from adaptive_sim import SESSIONS, labels, positions
from lookback.corpus import EDITS, LINE_PX, ROOT, Corpus, load_adaptive_corpus
from lookback.inputs import observed_inputs
from lookback.reading import Gaze, Settings, text_middle
from lookback.session import Workers, simulate

# y: vertical shift only (as in the paper), xy: both directions
# mm: middle between lowest and highest sample, q: between the 5% and 95% quantiles
VARIANTS = ("y_mm", "y_q", "xy_mm", "xy_q")
CONDITIONS = {
    **{k: v for k, v in adaptive_sim.CONDITIONS.items() if k != "task"},
    "part": Settings(upper_half=True),
    "2drift": Settings(offset=2, drift=2),
    "2part": Settings(offset=2, upper_half=True),
    "2away": Settings(offset=2, away=0.25),
    "2loss": Settings(offset=2, lost_blocks=0.3),
}


def shift(corpus: Corpus, doc_id: str, gaze: Gaze, variant: str) -> tuple[float, float]:
    """How far the middle of the gaze is from the middle of the text that was on the screen, in px."""
    if not len(gaze):
        return 0.0, 0.0
    middle = np.array([text_middle(corpus, doc_id, v) for v in range(EDITS + 1)])[gaze.version]
    low, high = (0, 1) if variant.endswith("mm") else (0.05, 0.95)

    def center(values: np.ndarray) -> float:
        return (np.quantile(values, low) + np.quantile(values, high)) / 2

    across = center(gaze.x - middle[:, 0]) if variant.startswith("xy") else 0.0
    return across, center(gaze.y - middle[:, 1])


def observe(corpus: Corpus, doc_id: str, number: int, condition: str) -> dict[str, np.ndarray]:
    session = simulate(corpus, doc_id, number, CONDITIONS[condition])
    gaze = session.recording.gaze
    shifts = [shift(corpus, doc_id, gaze, v) for v in VARIANTS]
    recentered = [observed_inputs(session, replace(gaze, x=gaze.x - dx, y=gaze.y - dy)) for dx, dy in shifts]
    return {
        "X": observed_inputs(session, gaze),
        "XR": np.stack(recentered),
        **labels(session),
        "shift": np.array(shifts) / LINE_PX,
        "true": np.array(session.recording.true_offset),
    }


def write(workers: Workers, split: str, condition: str) -> None:
    rows = workers.sessions(observe, split, SESSIONS, condition)
    arrays = {name: np.concatenate([r[name] for r in rows]) for name in ("X", "p", "y", "last")}
    arrays["XR"] = np.concatenate([r["XR"] for r in rows], axis=1)
    arrays |= {name: np.array([r[name] for r in rows]) for name in ("shift", "true")}
    arrays |= positions(workers.corpus, split, SESSIONS, rows)
    earlier = ROOT / f"data/adaptive_{split}_{condition}.npz"
    if earlier.exists():
        stored = np.load(earlier)
        if not all(np.array_equal(stored[name], arrays[name]) for name in ("X", "y", "p")):
            raise ValueError(f"{split} {condition}: not the sessions of adaptive_sim.py")
    np.savez_compressed(ROOT / f"data/recenter_{split}_{condition}.npz", **arrays)
    left = np.abs(arrays["shift"][:, 0, 1] - arrays["true"][:, 1])
    print(
        split,
        condition,
        len(rows),
        "sessions, vertical error left, median and 90%, in lines:",
        np.round(np.quantile(left, [0.5, 0.9]), 2),
        flush=True,
    )


def main() -> None:
    with Workers(load_adaptive_corpus()) as workers:
        for split in sys.argv[1:]:
            for condition in ("0.5", "2") if split == "dev" else CONDITIONS:
                write(workers, split, condition)


if __name__ == "__main__":
    main()
