"""Time from asking for the list to receiving it, with the classifier running on the edge computer.

    python network/list_requests.py link          # Linux; writes results/network_link_alone.json
    python network/list_requests.py classifier    # also needs a GPU; writes results/network_requests.json

link: 40 links side by side, where the edge answers at once with the known list. classifier: the complete
request with each model, one after the other. Every single time is stored. Lost packets are independent.
Bursts are not tested here: netem counts their length in packets, and a request has only a few.

The glasses keep the gaze record and send it with three questions. The edge scores every changed
sentence for each question, ranks, and answers with two edits. Loss acts on this connection as well.
"""

from __future__ import annotations

import argparse
import socket
import time

import numpy as np

from link import Link
from lookback.corpus import Corpus, load_corpus, load_json, load_jsonl, save_json
from lookback.reading import Settings
from lookback.record import VISIT_S
from lookback.session import LATEST, Session, simulate
from messages import connect, open_edge, receive, send
from sessions import SLOTS, in_child, list_request, questions_by_document, ranked, result_of

MODELS = {"small": "main_17", "base": "base_17", "large": "large_17"}
LINKS = (
    Link(0),
    Link(50),
    Link(50, 0.05, loss_on_tcp=True),
)
LINKS_ALONE = (
    *(Link(delay) for delay in (0, 50, 100, 250, 500)),
    *(Link(50, loss, loss_on_tcp=True) for loss in (0.05, 0.1, 0.2)),
)
SIDE_BY_SIDE = 40
REQUESTS_ALONE = 120  # on each link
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
    computing, sizes, scores = [], [], []
    for _ in range(requests):
        message = receive(connection)
        start = time.perf_counter()
        doc_id, facts = message["doc"], list(message["questions"])
        candidates = corpus.candidates[doc_id]["cand"]
        asked = [pairs[f"{doc_id}|{i}|{fact}"] for i in candidates for fact in facts]
        values = score(*classifier, asked, batch=64, max_tokens=256)
        found = dict(zip([p["id"] for p in asked], values, strict=True))
        latest = message["latest"]
        highest = {i: max(found[f"{doc_id}|{i}|{fact}"] for fact in facts) for i in candidates}
        seconds = {int(i): s for i, s in message["seconds"].items()}
        relevant = [i for i in candidates if highest[i] >= threshold]
        order = sorted(
            relevant, key=lambda i: (seconds[i] < VISIT_S, highest[i] + LATEST * latest[str(i)]), reverse=True
        )
        texts = corpus.docs[doc_id]["texts"][-1]
        send(connection, {"list": order[:SLOTS], "text": [texts[i] for i in order[:SLOTS]]})
        computing.append(1000 * (time.perf_counter() - start))
        sizes.append(len(asked))
        scores.append(highest)
    return {"compute_ms": computing, "pairs": sizes, "scores": scores}


def edge_without_classifier(corpus: Corpus, expected: dict[str, list], listener, requests: int) -> dict:
    """Answers with the known list, so that only the link takes time."""
    connection, _ = listener.accept()
    connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    send(connection, {"ready": True})
    for _ in range(requests):
        doc_id = receive(connection)["doc"]
        texts = corpus.docs[doc_id]["texts"][-1]
        send(connection, {"list": expected[doc_id], "text": [texts[i] for i in expected[doc_id]]})
    return {}


def glasses(sessions: list[Session], address: tuple, requests: int, pause_s: float = 0.02) -> dict:
    connection = connect(address)
    receive(connection)
    questions = questions_by_document()
    waiting, lists = [], []
    for number in range(requests):
        session = sessions[number % len(sessions)]
        message = list_request(session, questions[session.doc_id])
        start = time.perf_counter()
        send(connection, message)
        lists.append(receive(connection)["list"])
        waiting.append(1000 * (time.perf_counter() - start))
        time.sleep(pause_s)
    return {"wait_ms": waiting, "list": lists}


def measure(corpus: Corpus, sessions: list, model: str, threshold: float, link: Link, requests: int) -> dict:
    link.enter()
    listener, _, address = open_edge()
    server = in_child(lambda: edge(corpus, model, threshold, listener, requests))
    client = in_child(lambda: glasses(sessions, address, requests))
    seen, computed = result_of(client), result_of(server)
    return {**seen, **computed}


def measure_alone(corpus: Corpus, sessions: list, expected: dict, link: Link) -> dict:
    link.enter()
    listener, _, address = open_edge()
    server = in_child(lambda: edge_without_classifier(corpus, expected, listener, REQUESTS_ALONE))
    client = in_child(lambda: glasses(sessions, address, REQUESTS_ALONE, pause_s=0.2))
    seen = result_of(client)
    result_of(server)
    return seen


def links_alone(corpus: Corpus, sessions: list, threshold: float) -> list[dict]:
    known = {s.doc_id: ranked(s, s.by_statement, threshold, MODELS["small"])[:SLOTS] for s in sessions}
    rows = []
    for link in LINKS_ALONE:
        children = [
            in_child(lambda link=link, n=n: measure_alone(corpus, sessions[n:] + sessions[:n], known, link))
            for n in range(SIDE_BY_SIDE)
        ]
        found = [result_of(child) for child in children]
        if any("error" in f for f in found):
            raise RuntimeError([f["error"] for f in found if "error" in f][0])
        waits = [w for f in found for w in f["wait_ms"]]
        rows.append(
            {
                "link": link.name,
                "requests": len(waits),
                "wait_ms": quantiles(waits),
                "each_ms": rounded(waits),
            }
        )
        print(link.name, rows[-1]["wait_ms"], flush=True)
    return rows


def quantiles(values: list[float]) -> dict[str, float]:
    chosen = np.quantile(values, (0.5, 0.95, 0.99))
    return dict(zip(("median", "p95", "p99"), map(float, chosen), strict=True))


def rounded(values: list[float]) -> list[float]:
    return [round(v, 2) for v in values]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=("link", "classifier"))
    parser.add_argument("--requests", type=int, default=500, help="per model and link")
    options = parser.parse_args()
    requests = options.requests
    corpus = load_corpus()
    thresholds = {name: run["threshold"] for name, run in load_json("results/size.json")["runs"].items()}
    sessions = [simulate(corpus, doc_id, 0, Settings()) for doc_id in corpus.in_split("test")]
    for name in MODELS.values():
        if name not in corpus.scores:
            corpus.scores[name] = load_json(f"results/size_{name}.json")["replay"]
    if options.part == "link":
        rows = links_alone(corpus, sessions, thresholds[MODELS["small"]])
        save_json("results/network_link_alone.json", rows, indent=None)
        return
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
            shift = max(
                abs(score - sessions[n % len(sessions)].task_scores(model)[int(i)])
                for n, scores in enumerate(found["scores"])
                for i, score in scores.items()
            )
            row = {
                "model": size,
                "link": link.name,
                "wait_ms": quantiles(found["wait_ms"][WARM_UP:]),
                "compute_ms": quantiles(found["compute_ms"][WARM_UP:]),
                "each_wait_ms": rounded(found["wait_ms"][WARM_UP:]),
                "each_compute_ms": rounded(found["compute_ms"][WARM_UP:]),
                "median_pairs": float(np.median(found["pairs"])),
                "same_list_as_simulation": same / len(found["list"]),
                "largest_score_difference": shift,
            }
            results["runs"].append(row)
            print(size, link.name, row["wait_ms"], row["compute_ms"], flush=True)
    import torch

    results["gpu"] = torch.cuda.get_device_name(0)
    save_json("results/network_requests.json", results, indent=1)


if __name__ == "__main__":
    main()
