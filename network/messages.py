"""What the glasses and the edge computer send to each other.

Gaze goes by UDP, because a sample that comes late is of no use. A packet holds a sequence number, the
document version on the screen and up to a few dozen samples of 16 bytes: capture time in ns, x and y.
Edits, questions and lists go by TCP as JSON with a length in front.
"""

from __future__ import annotations

import json
import socket
import struct

import numpy as np

SAMPLE = np.dtype([("t", "<u8"), ("x", "<f4"), ("y", "<f4")])
HEADER = struct.Struct("<IH")  # sequence number, version


def pack_gaze(number: int, version: int, samples: np.ndarray) -> bytes:
    return HEADER.pack(number, version) + samples.tobytes()


def unpack_gaze(packet: bytes) -> tuple[int, int, np.ndarray]:
    number, version = HEADER.unpack_from(packet)
    return number, version, np.frombuffer(packet, SAMPLE, offset=HEADER.size)


def send(connection: socket.socket, message: dict) -> int:
    """Send a message; returns its size in bytes."""
    data = json.dumps(message, separators=(",", ":")).encode()
    connection.sendall(struct.pack("<I", len(data)) + data)
    return len(data) + 4


def _receive_exactly(connection: socket.socket, size: int) -> bytes:
    data = b""
    while len(data) < size:
        part = connection.recv(size - len(data))
        if not part:
            raise ConnectionError("the other side closed the connection")
        data += part
    return data


def receive(connection: socket.socket) -> dict:
    (size,) = struct.unpack("<I", _receive_exactly(connection, 4))
    return json.loads(_receive_exactly(connection, size))


def open_edge(host: str = "127.0.0.1", port: int = 0) -> tuple[socket.socket, socket.socket, tuple]:
    """TCP socket for messages and UDP socket for gaze, both on the same port, and their address."""
    listener = socket.create_server((host, port))
    gaze = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    gaze.bind(listener.getsockname())
    return listener, gaze, listener.getsockname()


def connect(address: tuple[str, int]) -> socket.socket:
    connection = socket.create_connection(address)
    connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    return connection
