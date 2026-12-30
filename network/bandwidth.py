"""Bytes of the gaze stream on the link, for several packet sizes, and of the alternatives to it.

    python network/bandwidth.py         # Linux; writes results/network_bandwidth.json

The stream of one session is sent at 200 samples per second for 20 s and counted at the network device.
"""

from __future__ import annotations

import json
import socket
import time

import numpy as np

from link import Link, device_bytes
from lookback.corpus import SESSION_S, load_corpus, save_json
from lookback.reading import Settings
from lookback.session import simulate
from messages import connect, open_edge, pack_gaze, receive, send
from sessions import (
    RATE,
    in_child,
    list_request,
    questions_by_document,
    result_of,
    sleep_until,
    stream_of,
)

SECONDS = 20
AT_ONCE = 20  # messages measured side by side, each on its own link
ETHERNET_ON_WIRE = 38  # header, checksum, preamble and gap per packet on a cable; not on the loopback device


def stream(samples: np.ndarray, per_packet: int) -> dict:
    Link().enter()
    _, receiver, address = open_edge()
    sender = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    before, start = device_bytes(), time.monotonic_ns()
    for number, first in enumerate(range(0, len(samples), per_packet)):
        part = samples[first : first + per_packet]
        sleep_until(start + int(part["t"][-1]))
        sender.sendto(pack_gaze(number, 0, part), address)
        receiver.recv(4096)
    duration = (time.monotonic_ns() - start) / 1e9
    total, packets = np.subtract(device_bytes(), before).tolist()
    return {
        "packets_per_s": packets / duration,
        "ip_kbit_s": 8 * total / duration / 1000,
        "ethernet_kbit_s_calculated": 8 * (total + packets * ETHERNET_ON_WIRE) / duration / 1000,
        "payload_kbit_s": 8 * RATE * samples.itemsize / 1000,
        "longest_wait_ms": 1000 * (per_packet - 1) / RATE,
    }


def one_message(message: dict) -> int:
    """IP bytes of one message on an open connection, with its acknowledgement."""
    Link().enter()
    listener, _, address = open_edge()
    sender = connect(address)
    receiver, _ = listener.accept()
    time.sleep(0.2)
    before = device_bytes()[0]
    send(sender, message)
    receive(receiver)
    time.sleep(0.3)
    return device_bytes()[0] - before


def main() -> None:
    corpus = load_corpus()
    documents = corpus.in_split("test")
    session = simulate(corpus, documents[0], 0, Settings())
    samples = stream_of(session)[: SECONDS * RATE]
    children = {n: in_child(lambda n=n: stream(samples, n)) for n in (1, 10, 20, 40)}
    results = {"stream_by_samples_per_packet": {n: result_of(c) for n, c in children.items()}}
    edits, records, lists = [], [], []
    questions = questions_by_document()
    for doc_id in documents:
        session = simulate(corpus, doc_id, 0, Settings())
        texts = corpus.docs[doc_id]["texts"]
        for k, (old, new) in enumerate(zip(texts, texts[1:], strict=False)):
            changed = {i: b for i, (a, b) in enumerate(zip(old, new, strict=True)) if a != b}
            edits.append({"version": k + 1, "text": changed})
        records.append(list_request(session, questions[doc_id]))
        top = session.candidates[:2]
        lists.append({"list": top, "text": [texts[-1][i] for i in top]})
    for name, messages in (("edit", edits[::10]), ("request_with_record", records), ("list", lists)):
        sizes = []
        for first in range(0, len(messages), AT_ONCE):
            batch = [in_child(lambda m=m: one_message(m)) for m in messages[first : first + AT_ONCE]]
            sizes += [result_of(child) for child in batch]
        results[f"{name}_ip_bytes"] = {
            "median": float(np.median(sizes)),
            "max": max(sizes),
            "messages": len(sizes),
        }
    ten = results["stream_by_samples_per_packet"][10]["ip_kbit_s"]
    results["gaze_kbyte_per_session"] = ten * SESSION_S / 8
    save_json("results/network_bandwidth.json", results, indent=1)
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
