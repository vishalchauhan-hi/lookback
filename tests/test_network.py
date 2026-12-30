"""The messages of the network experiment, and its link where the system allows one."""

import shutil
import socket
import sys

import numpy as np
import pytest

from link import Link, device_bytes
from messages import HEADER, SAMPLE, connect, open_edge, pack_gaze, receive, send, unpack_gaze


def some_samples(count: int) -> np.ndarray:
    samples = np.zeros(count, SAMPLE)
    samples["t"] = np.arange(count) * 5_000_000
    samples["x"], samples["y"] = 12.5, np.arange(count)
    return samples


def test_gaze_packet_keeps_number_version_and_samples():
    samples = some_samples(10)
    packet = pack_gaze(70_000, 7, samples)
    assert len(packet) == HEADER.size + 10 * 16 == 166
    number, version, back = unpack_gaze(packet)
    assert (number, version) == (70_000, 7)
    assert np.array_equal(back, samples)


def test_messages_arrive_whole_and_in_order():
    listener, gaze, address = open_edge()
    with listener, gaze, connect(address) as glasses, listener.accept()[0] as edge:
        size = send(glasses, {"text": "ä" * 5000})
        send(glasses, {"list": [3, 1]})
        assert size > 5000
        assert receive(edge) == {"text": "ä" * 5000}
        assert receive(edge) == {"list": [3, 1]}


def test_closed_connection_is_reported():
    listener, gaze, address = open_edge()
    with listener, gaze:
        glasses = connect(address)
        edge, _ = listener.accept()
        glasses.close()
        with pytest.raises(ConnectionError):
            receive(edge)
        edge.close()


def test_link_names():
    assert Link(50).name == "50ms"
    assert Link(50, 0.05).name == "50ms_random_5%"
    assert Link(50, 0.2, burst_s=1).name == "50ms_burst1s_20%"


@pytest.mark.skipif(sys.platform != "linux" or not shutil.which("tc"), reason="needs Linux with tc")
def test_link_counts_ip_bytes():
    from sessions import in_child, result_of

    def count():
        Link().enter()
        receiver = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        receiver.bind(("127.0.0.1", 0))
        before = device_bytes()
        receiver.sendto(pack_gaze(0, 0, some_samples(10)), receiver.getsockname())
        receiver.recv(4096)
        return np.subtract(device_bytes(), before).tolist()

    found = result_of(in_child(count))
    if isinstance(found, dict) and "error" in found:
        pytest.skip("this system allows no network namespace without root rights")
    assert found == [20 + 8 + 166, 1]


def test_request_carries_questions_and_record(corpus):
    from lookback.reading import Settings
    from lookback.session import simulate
    from sessions import list_request, questions_by_document

    session = simulate(corpus, corpus.in_split("test")[0], 0, Settings())
    message = list_request(session, questions_by_document()[session.doc_id])
    assert list(message["questions"]) == session.facts
    assert all(text.endswith("?") for text in message["questions"].values())
    assert list(message["seconds"]) == list(message["latest"]) == session.candidates
