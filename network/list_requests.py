"""Time from asking for the list to receiving it, with the classifier running on the edge computer.

    python network/list_requests.py [requests per condition]    # Linux with a GPU; results/network_requests.json

The glasses keep the gaze record and send it with three questions. The edge scores every changed
sentence for each question, ranks, and answers with two edits. Loss acts on this connection as well.
"""

from __future__ import annotations

import socket
import sys
import time

import numpy as np

from link import Link
from lookback.corpus import Corpus, load_corpus, load_json, load_jsonl, save_json
from lookback.reading import Settings
from lookback.session import Session, simulate
from messages import connect, open_edge, receive, send
from sessions import SLOTS, in_child, ranked, result_of

MODELS = {"small": "main_17", "base": "base_17", "large": "large_17"}
LINKS = (
    Link(0),
    Link(50),
    Link(50, 0.05, loss_on_tcp=True),
    Link(50, 0.05, burst_s=1, loss_on_tcp=True),
)
WARM_UP = 10


def edge(corpus: Corpus, model: str, threshold: float, listener, requests: int) -> dict:
    """Answers requests; returns the computing time of each one in ms, with tokenizer and ranking."""
    import torch

    from lookback.classifier import load_classifier, score

    pairs = {p["id"]: p for p in load_jsonl("data/replay_pairs.jsonl") if p["split"] == "test"}
    classifier = load_classifier(model, dtype=torch.float32)
    connection, _ = listener.accept()
    connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    send(connection, {"ready": True})
    computing, sizes = [], []
    for _ in range(requests):
        message = receive(connection)
        start = time.perf_counter()
        doc_id, facts = message["doc"], message["questions"]
        candidates = corpus.candidates[doc_id]["cand"]
        asked = [pairs[f"{doc_id}|{i}|{fact}"] for i in candidates for fact in facts]
        values = score(*classifier, asked, batch=64, max_tokens=256)
        found = dict(zip([p["id"] for p in asked], values, strict=True))
        latest = message["latest"]
        highest = {i: max(found[f"{doc_id}|{i}|{fact}"] for fact in facts) for i in candidates}
        seconds = {int(i): s for i, s in message["seconds"].items()}
        relevant = [i for i in candidates if highest[i] >= threshold]
        order = sorted(
            relevant, key=lambda i: (seconds[i] < 0.2, highest[i] + 1e-6 * latest[str(i)]), reverse=True
        )
        texts = corpus.docs[doc_id]["texts"][-1]
        send(connection, {"list": order[:SLOTS], "text": [texts[i] for i in order[:SLOTS]]})
        computing.append(1000 * (time.perf_counter() - start))
        sizes.append(len(asked))
    return {"compute_ms": computing, "pairs": sizes}


def glasses(sessions: list[Session], address: tuple, requests: int) -> dict:
    connection = connect(address)
    receive(connection)
    waiting, lists = [], []
    for number in range(requests):
        session = sessions[number % len(sessions)]
        record = {i: round(float(session.by_statement[i]), 3) for i in session.candidates}
        latest = {i: round(float(session.history.statement[i]), 3) for i in session.candidates}
        start = time.perf_counter()
        send(
            connection,
            {"doc": session.doc_id, "questions": session.facts, "seconds": record, "latest": latest},
        )
        lists.append(receive(connection)["list"])
        waiting.append(1000 * (time.perf_counter() - start))
        time.sleep(0.02)
    return {"wait_ms": waiting, "list": lists}


def measure(corpus: Corpus, sessions: list, model: str, threshold: float, link: Link, requests: int) -> dict:
    link.enter()
    listener, _, address = open_edge()
    server = in_child(lambda: edge(corpus, model, threshold, listener, requests))
    client = in_child(lambda: glasses(sessions, address, requests))
    seen, computed = result_of(client), result_of(server)
    return {**seen, **computed}


def quantiles(values: list[float]) -> dict[str, float]:
    chosen = np.quantile(values, (0.5, 0.95, 0.99))
    return dict(zip(("median", "p95", "p99"), map(float, chosen), strict=True))


def main() -> None:
    requests = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    corpus = load_corpus()
    thresholds = {name: run["threshold"] for name, run in load_json("results/size.json")["runs"].items()}
    sessions = [simulate(corpus, doc_id, 0, Settings()) for doc_id in corpus.in_split("test")]
    for name in MODELS.values():
        if name not in corpus.scores:
            corpus.scores[name] = load_json(f"results/size_{name}.json")["replay"]
    results = {"requests": requests, "runs": []}
    for size, model in MODELS.items():
        expected = [ranked(s, s.by_statement, thresholds[model], model)[:SLOTS] for s in sessions]
        for link in LINKS:
            child = in_child(
                lambda m=model, link=link: measure(
                    corpus, sessions, m, thresholds[m], link, requests + WARM_UP
                )
            )
            found = result_of(child)
            if "error" in found:
                raise RuntimeError(found["error"])
            same = sum(x == expected[n % len(sessions)] for n, x in enumerate(found["list"]))
            row = {
                "model": size,
                "link": link.name,
                "wait_ms": quantiles(found["wait_ms"][WARM_UP:]),
                "compute_ms": quantiles(found["compute_ms"][WARM_UP:]),
                "median_pairs": float(np.median(found["pairs"])),
                "same_list_as_simulation": same / len(found["list"]),
            }
            results["runs"].append(row)
            print(row, flush=True)
    import torch

    results["gpu"] = torch.cuda.get_device_name(0)
    save_json("results/network_requests.json", results, indent=1)


if __name__ == "__main__":
    main()
