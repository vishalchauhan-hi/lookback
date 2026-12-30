"""Simulated reading sessions sent in real time over an emulated link.

One process plays the glasses and the display, a second one the edge computer. The gaze is that of the
simulation (50 samples per second, each sent four times to give the 200 Hz of the glasses; "not on the
page" is sent as well). The network between the two processes is emulated, the programs are real.

    python network/sessions.py [sessions per document]     # Linux; writes results/network_sessions.json.gz

Each condition takes 95 s. Sessions run at the same time, each with its own link.
"""

from __future__ import annotations

import gzip
import json
import os
import socket
import sys
import threading
import time
import traceback
from functools import partial

import numpy as np

from link import Link, device_bytes
from lookback.corpus import ROOT, SAMPLE_HZ, SESSION_S, Corpus, load_corpus, load_json, load_jsonl
from lookback.reading import Gaze, Settings
from lookback.record import EditHistory, statement_seconds
from lookback.session import Session, simulate
from messages import SAMPLE, connect, open_edge, pack_gaze, receive, send, unpack_gaze

COPIES = 4  # 50 Hz -> 200 Hz
RATE = SAMPLE_HZ * COPIES
PER_PACKET = 10
MODEL, SLOTS = "main_17", 2
CONDITIONS = (
    *(Link(delay) for delay in (0, 50, 100, 250, 500)),
    *(Link(50, loss) for loss in (0.05, 0.1, 0.2, 0.3)),
    *(Link(50, loss, burst_s=1) for loss in (0.05, 0.1, 0.2, 0.3)),
)
AT_ONCE = 2  # conditions


def stream_of(session: Session) -> np.ndarray:
    """The recorded gaze as a steady stream; t holds ns since the start, x and y are nan off the page."""
    stream = np.zeros(SESSION_S * RATE, SAMPLE)
    stream["t"] = np.arange(len(stream)) * (10**9 // RATE)
    stream["x"] = stream["y"] = np.nan
    gaze = session.recording.gaze
    first = np.round(gaze.t * SAMPLE_HZ).astype(int) * COPIES
    for copy in range(COPIES):
        inside = first + copy < len(stream)
        stream["x"][first[inside] + copy], stream["y"][first[inside] + copy] = gaze.x[inside], gaze.y[inside]
    return stream


def sleep_until(moment: int) -> None:
    pause = moment - time.monotonic_ns()
    if pause > 0:
        time.sleep(pause / 1e9)


def glasses(session: Session, address: tuple, start: int) -> dict:
    """Sends gaze, shows every version as it arrives, and asks for the list at the end."""
    messages = connect(address)
    gaze = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    stream, shown, answer = stream_of(session), [], {}

    def listen() -> None:
        while "list" not in answer:
            message = receive(messages)
            now = time.monotonic_ns() - start
            if "version" in message:
                shown.append(now)
                send(messages, {"shown": message["version"], "t": now})
            else:
                answer.update(message, received=now)

    listener = threading.Thread(target=listen)
    listener.start()
    number, sent_at = 0, []
    for first in range(0, len(stream), PER_PACKET):
        samples = stream[first : first + PER_PACKET]
        sleep_until(start + int(samples["t"][-1]))
        versions = np.searchsorted(np.array(shown, "i8"), samples["t"].astype("i8"), side="right")
        for version in np.unique(versions):  # a packet never mixes two versions
            sent_at.append(time.monotonic_ns() - start)
            gaze.sendto(pack_gaze(number, int(version), samples[versions == version]), address)
            number += 1
    asked = time.monotonic_ns() - start
    send(messages, {"questions": session.facts})
    listener.join()
    return {
        "shown": shown,
        "sent_at": sent_at,
        "list_ms": (answer["received"] - asked) / 1e6,
        "list": answer["list"],
    }


def seconds_on_statements(session: Session, gaze: Gaze, since: np.ndarray) -> np.ndarray:
    on_page = ~np.isnan(gaze.x)
    seconds = statement_seconds(session.corpus, session.doc_id, gaze[on_page], since) / COPIES
    return np.where(session.history.deleted, 0.0, seconds)


def ranked(session: Session, seconds: np.ndarray, threshold: float, model: str = MODEL) -> list[int]:
    scores = session.task_scores(model)
    relevant = [i for i in session.candidates if scores[i] >= threshold]
    return session.rank_unvisited_first(scores, relevant, seconds)


def edge(session: Session, listener, gaze, start: int, lead: float, threshold: float) -> dict:
    """Sends the edits, stores the gaze, and answers with the list.

    `lead` is the expected delay: an edit is sent earlier by this time, so that it appears when the
    simulated reader expects it.
    """
    messages, _ = listener.accept()
    messages.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    packets, shown, shown_arrival = [], [], []
    done = threading.Event()
    gaze.settimeout(0.5)

    def store() -> None:
        while not done.is_set():
            try:
                packet = gaze.recv(2048)
            except TimeoutError:
                continue
            packets.append((time.monotonic_ns() - start, packet))

    storing = threading.Thread(target=store)
    storing.start()
    texts, sent = session.corpus.docs[session.doc_id]["texts"], []

    def edit() -> None:
        for k, moment in enumerate(session.edit_times):
            sleep_until(start + int((moment - lead) * 1e9))
            changed = {
                i: new for i, (old, new) in enumerate(zip(texts[k], texts[k + 1], strict=True)) if old != new
            }
            sent.append(time.monotonic_ns() - start)
            send(messages, {"version": k + 1, "text": changed})

    threading.Thread(target=edit).start()
    while True:
        message = receive(messages)
        if "shown" in message:
            shown.append(message["t"])
            shown_arrival.append(time.monotonic_ns() - start)
            continue
        break
    asked = time.monotonic_ns()
    arrived = list(packets)
    samples, versions, times, numbers = unpack_all(arrived)
    history = EditHistory.from_versions(session.corpus.docs[session.doc_id], np.array(shown) / 1e9)
    seen = Gaze(samples["t"] / 1e9, samples["x"] * 1.0, samples["y"] * 1.0, versions)
    top = ranked(session, seconds_on_statements(session, seen, history.statement), threshold)[:SLOTS]
    send(messages, {"list": top, "text": [texts[-1][i] for i in top]})
    compute_ms = (time.monotonic_ns() - asked) / 1e6
    time.sleep(1.5)  # packets that are still on the way
    done.set()
    storing.join()
    return {
        "sent": sent,
        "shown_arrival": shown_arrival,
        "compute_ms": compute_ms,
        "arrival": [moment for moment, _ in packets],
        "number": [unpack_gaze(p)[0] for _, p in packets],
        "before_list": len(arrived),
    }


def unpack_all(packets: list[tuple[int, bytes]]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Samples of all packets with version, arrival time (s) and packet number of each sample."""
    parts = [(moment, *unpack_gaze(packet)) for moment, packet in packets]
    if not parts:
        return np.zeros(0, SAMPLE), np.zeros(0, int), np.zeros(0), np.zeros(0, int)
    sizes = [len(p[3]) for p in parts]
    return (
        np.concatenate([p[3] for p in parts]),
        np.repeat([p[2] for p in parts], sizes),
        np.repeat([p[0] / 1e9 for p in parts], sizes),
        np.repeat([p[1] for p in parts], sizes),
    )


def list_request(session: Session, questions: dict[str, str]) -> dict:
    """What the glasses send for a list if they keep the record: the questions of the worker, and gaze time
    and last edit of every changed statement."""
    return {
        "doc": session.doc_id,
        "questions": {fact: questions[fact] for fact in session.facts},
        "seconds": {i: round(float(session.by_statement[i]), 3) for i in session.candidates},
        "latest": {i: round(float(session.history.statement[i]), 3) for i in session.candidates},
    }


def questions_by_document() -> dict[str, dict[str, str]]:
    questions: dict[str, dict[str, str]] = {}
    for pair in load_jsonl("data/replay_pairs.jsonl"):
        doc_id, _, fact = pair["id"].split("|")
        questions.setdefault(doc_id, {})[fact] = pair["question"]
    return questions


def in_child(function) -> tuple[int, int]:
    """Run a function in a forked process; returns its id and a pipe with the result as JSON."""
    reading, writing = os.pipe()
    child = os.fork()
    if child:
        os.close(writing)
        return child, reading
    os.close(reading)
    try:
        result = function()
    except BaseException:  # a child must never return into the loop of its parent
        result = {"error": traceback.format_exc()}
    with os.fdopen(writing, "w") as pipe:
        json.dump(result, pipe)
    os._exit(0)


def result_of(child: tuple[int, int]) -> dict:
    with os.fdopen(child[1]) as pipe:
        result = json.load(pipe)
    os.waitpid(child[0], 0)
    return result


def run_session(corpus: Corpus, doc_id: str, number: int, link: Link, threshold: float, start: int) -> dict:
    """One session in its own namespace; the glasses and the edge are two processes."""
    session = simulate(corpus, doc_id, number, Settings())
    link.enter()
    listener, gaze, address = open_edge()
    lead = link.delay_ms / 1000
    server = in_child(lambda: edge(session, listener, gaze, start, lead, threshold))
    client = in_child(lambda: glasses(session, address, start))
    seen, stored = result_of(client), result_of(server)
    if "error" in seen or "error" in stored:
        return {"error": [seen.get("error"), stored.get("error")]}
    total, packets = device_bytes()
    return {
        "doc": doc_id,
        "session": number,
        "link": link.name,
        "link_bytes": total,
        "link_packets": packets,
        **seen,
        **stored,
    }


def main() -> None:
    each = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    corpus = load_corpus()
    threshold = load_json("results/replay.json")["thr"][MODEL]
    documents = corpus.in_split("test")
    for doc_id in documents:
        corpus.pages(doc_id)  # before the processes split, so that they share the memory
    with gzip.open(ROOT / "results/network_sessions.json.gz", "wt") as file:
        for first in range(0, len(CONDITIONS), AT_ONCE):
            start = time.monotonic_ns() + 15 * 10**9  # time to set up all links
            children = [
                in_child(partial(run_session, corpus, d, k, link, threshold, start))
                for link in CONDITIONS[first : first + AT_ONCE]
                for d in documents
                for k in range(each)
            ]
            ready = (start - time.monotonic_ns()) / 1e9
            rows = [result_of(child) for child in children]
            failed = [row for row in rows if "error" in row]
            file.writelines(json.dumps(row) + "\n" for row in rows if "error" not in row)
            names = [link.name for link in CONDITIONS[first : first + AT_ONCE]]
            print(
                names,
                len(rows) - len(failed),
                "sessions,",
                len(failed),
                "failed, spare start",
                round(ready, 1),
                flush=True,
            )
            if failed:
                print(failed[0]["error"], flush=True)


if __name__ == "__main__":
    main()
