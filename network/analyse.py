"""What delay and loss on the link do to the list of LookBack.

    python network/analyse.py          # reads results/network_sessions.json.gz

Writes results/network_summary.json, and one row per session and link to results/network_per_session.csv.

The edge can match a gaze sample to a text version in three ways:
  stamped   the glasses write the version on the screen into the packet
  confirmed the version whose "shown" message has reached the edge when the packet arrives
  own clock the version that the edge has sent out last when the packet arrives

The time from request to list is not taken from these sessions: hundreds of them end in the same second, and
their rankings wait for the processor. list_requests.py measures it.
"""

from __future__ import annotations

import csv
import gzip
import json
from collections import defaultdict

import numpy as np

from lookback.corpus import MODELS, ROOT, Corpus, load_corpus, load_json, save_json
from lookback.reading import Gaze, Settings
from lookback.record import VISIT_S, EditHistory
from lookback.session import Session, Workers, simulate
from lookback.stats import mean_and_interval, template_means
from sessions import PER_PACKET, seconds_on_statements, stream_of

MATCHINGS = ("stamped", "confirmed", "own clock")
SLOTS = 2


def last_edit_number(session: Session) -> np.ndarray:
    """Number of the version in which each statement last changed; 0 if it never did."""
    texts = session.corpus.docs[session.doc_id]["texts"]
    numbers = np.zeros(len(texts[0]))
    for k, (old, new) in enumerate(zip(texts, texts[1:], strict=False)):
        for i, (a, b) in enumerate(zip(old, new, strict=True)):
            if a != b:
                numbers[i] = k + 1
    return numbers


def packets_of(stream: np.ndarray, shown: np.ndarray) -> list[np.ndarray]:
    """The same split into packets as in sessions.glasses()."""
    version = np.searchsorted(shown, stream["t"].astype("i8"), side="right")
    packets = []
    for first in range(0, len(stream), PER_PACKET):
        rows = np.arange(first, min(first + PER_PACKET, len(stream)))
        packets += [rows[version[rows] == v] for v in np.unique(version[rows])]
    return packets


def evaluate(corpus: Corpus, row: dict, thresholds: dict[str, float]) -> dict:
    session = simulate(corpus, row["doc"], row["session"], Settings())
    shown, stream = np.array(row["shown"]), stream_of(session)
    packets = packets_of(stream, shown)
    if len(packets) != len(row["sent_at"]):
        raise ValueError(f"{row['doc']} {row['session']}: the packets cannot be rebuilt")

    # what the reader really saw, with the times at which the versions really appeared
    session.edit_times = shown / 1e9
    session.history = EditHistory.from_versions(corpus.docs[row["doc"]], session.edit_times)
    true = session.true_gaze
    version = np.searchsorted(session.edit_times, true.t, side="right")
    session.true_gaze = Gaze(true.t, true.x, true.y, version)
    targets = session.targets()

    order = np.argsort(row["arrival"], kind="stable")
    arrival, number = np.array(row["arrival"])[order], np.array(row["number"])[order]
    in_time = arrival <= 90 * 10**9 + int(1e6 * row["list_ms"] / 2)  # before the request arrives
    arrival, number = arrival[in_time], number[in_time]
    rows = np.concatenate([packets[n] for n in number])
    per_packet = np.array([len(packets[n]) for n in number])
    stamps = np.searchsorted(shown, stream["t"][rows].astype("i8"), side="right")
    versions = {
        "stamped": stamps,
        "confirmed": np.repeat(np.searchsorted(row["shown_arrival"], arrival, side="right"), per_packet),
        "own clock": np.repeat(np.searchsorted(row["sent"], arrival, side="right"), per_packet),
    }
    since = last_edit_number(session)
    result = {
        "doc": row["doc"],
        "session": row["session"],
        "family": session.family,
        "link": row["link"],
        "targets": len(targets),
    }
    seconds = {
        name: seconds_on_statements(
            session, Gaze(v.astype(float), stream["x"][rows] * 1.0, stream["y"][rows] * 1.0, v), since
        )
        for name, v in versions.items()
    }
    shares = defaultdict(list)
    for model, threshold in thresholds.items():
        scores = session.task_scores(model)
        relevant = [i for i in session.candidates if scores[i] >= threshold]
        lists = {"no gaze": session.rank_by_task(scores, relevant)}
        for name, s in seconds.items():
            lists[name] = session.rank_unvisited_first(scores, relevant, s)
            lists[f"{name}, hidden"] = [i for i in lists["no gaze"] if s[i] < VISIT_S]
        if model == "main_17" and lists["stamped"][:SLOTS] != row["list"]:
            result["list_differs"] = True  # packets that arrived in the same moment as the request
        if targets:
            for name, items in lists.items():
                shares[name].append(len(set(items[:SLOTS]) & set(targets)) / len(targets))
    result["recall"] = {name: float(np.mean(v)) for name, v in shares.items()}
    result["visits"] = {name: session.visit_errors(s) for name, s in seconds.items()}
    sent = np.array(row["sent_at"])
    result["loss"] = [len(sent) - len(row["number"]), len(sent)]
    result["delay_ms"] = ((np.array(row["arrival"]) - sent[row["number"]]) / 1e6).round(2).tolist()
    result["late_ms"] = float(
        np.abs(shown / 1e6 - 1000 * simulate(corpus, row["doc"], row["session"], Settings()).edit_times).max()
    )
    return result


def quantiles(values) -> dict[str, float]:
    found = np.quantile(values, (0.5, 0.95, 0.99))
    return dict(zip(("median", "p95", "p99"), map(float, found), strict=True))


def by_template(rows: list[dict], name: str) -> np.ndarray:
    means = template_means((r["family"], r["doc"], r["recall"][name]) for r in rows if r["targets"])
    return np.array([means[t] for t in sorted(means)])


def summarize(rows: list[dict], reference: list[dict]) -> dict:
    # an edit that appears a little later can give a session a target or take it away, so the losses are
    # calculated over the sessions that have a target on both links
    with_target = [
        {(r["doc"], r["session"]): r for r in group if r["targets"]} for group in (rows, reference)
    ]
    both = sorted(with_target[0].keys() & with_target[1].keys())
    same_rows, same_reference = ([group[key] for key in both] for group in with_target)
    lost, sent = np.sum([r["loss"] for r in rows], 0).tolist()
    summary = {
        "sessions": len(rows),
        "with_target": sum(r["targets"] > 0 for r in rows),
        "with_target_on_both_links": len(both),
        "measured_loss": lost / sent,
        "one_way_ms": quantiles(np.concatenate([r["delay_ms"] for r in rows])),
        "edit_shown_late_ms_max": max(r["late_ms"] for r in rows),
        "live_list_differs": sum(r.get("list_differs", False) for r in rows),
        "recall": {}, "loss_of_recall": {}, "sessions_changed": {}, "wrong_visit_counts": {}, "wrong_visits": {}, "missed_visits": {},
    }  # fmt: skip
    for name in rows[0]["recall"] or reference[0]["recall"]:
        summary["recall"][name] = float(by_template(rows, name).mean())
    for name in MATCHINGS:
        for ending in ("", ", hidden"):
            gap = by_template(same_reference, f"stamped{ending}") - by_template(same_rows, name + ending)
            changed = sum(
                a["recall"][f"stamped{ending}"] != b["recall"][name + ending]
                for a, b in zip(same_reference, same_rows, strict=True)
            )
            summary["loss_of_recall"][name + ending] = mean_and_interval(gap)
            summary["sessions_changed"][name + ending] = changed
        wrong, only_before, missed, after = np.sum([r["visits"][name] for r in rows], 0).tolist()
        summary["wrong_visits"][name] = wrong / only_before
        summary["wrong_visit_counts"][name] = [wrong, only_before]
        summary["missed_visits"][name] = missed / after
    return summary


def save_rows(results: list[dict]) -> None:
    """Per session: targets, packets, recall with two slots and [wrong, only before] visits per matching."""
    methods = ["no gaze", *(m + ending for m in MATCHINGS for ending in ("", ", hidden"))]
    with open(ROOT / "results/network_per_session.csv", "w", newline="") as file:
        table = csv.writer(file)
        table.writerow(
            ["link", "document", "session", "targets", "packets_lost", "packets_sent"]
            + [f"recall {m}" for m in methods]
            + [f"{what} {m}" for m in MATCHINGS for what in ("wrong visits", "seen only before")]
        )
        for r in results:
            table.writerow(
                [r["link"], r["doc"], r["session"], r["targets"], *r["loss"]]
                + [round(r["recall"][m], 4) if r["targets"] else "" for m in methods]
                + [count for m in MATCHINGS for count in r["visits"][m][:2]]
            )


def main() -> None:
    fixed = load_json("results/replay.json")["thr"]
    thresholds = {name: fixed[name] for name in MODELS}
    with gzip.open(ROOT / "results/network_sessions.json.gz", "rt") as file:
        rows = [json.loads(line) for line in file]
    corpus = load_corpus()
    with Workers(corpus) as workers:
        found = workers.map(evaluate, [(row, thresholds) for row in rows])
    save_rows(found)
    groups = defaultdict(list)
    for result in found:
        groups[result["link"]].append(result)
    reference = groups["0ms"]
    summary = {name: summarize(group, reference) for name, group in groups.items()}
    save_json("results/network_summary.json", summary, indent=1)
    for name, s in summary.items():
        cells = [f"{k} {100 * s['recall'][k]:.1f}/{100 * s['recall'][k + ', hidden']:.1f}" for k in MATCHINGS]
        wrong = [f"{100 * s['wrong_visits'][k]:.1f}" for k in MATCHINGS]
        print(
            f"{name:18} loss {100 * s['measured_loss']:.1f}% ",
            *cells,
            "wrong visits",
            *wrong,
        )


if __name__ == "__main__":
    main()
