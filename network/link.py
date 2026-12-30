"""An emulated link between two processes on one Linux computer, without root rights.

Every link is the loopback device of its own network namespace, shaped with tc netem. A packet passes
the device once, so the delay is the one-way delay and holds in both directions.
"""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

ETHERNET = 14  # bytes per packet that the loopback counter adds to the IP packet
PACKETS_PER_S = 20  # of the gaze stream; sets the length of a burst


@dataclass(frozen=True)
class Link:
    delay_ms: float = 0  # one way; the jitter has an SD of 10%
    loss: float = 0  # share of lost packets
    burst_s: float = 0  # mean length of a loss burst, 0: packets are lost independently
    loss_on_tcp: bool = False  # by default only the gaze packets (UDP) are lost

    @property
    def name(self) -> str:
        kind = f"burst{self.burst_s:g}s" if self.burst_s else "random"
        return f"{self.delay_ms:g}ms" + (f"_{kind}_{100 * self.loss:g}%" if self.loss else "")

    def _netem(self, with_loss: bool) -> list[str]:
        options = []
        if self.delay_ms:
            options += ["delay", f"{self.delay_ms}ms", f"{self.delay_ms / 10}ms", "distribution", "normal"]
        if with_loss and self.burst_s:
            # Gilbert model: r ends a burst, p starts one so that the wanted share is lost
            r = 1 / (self.burst_s * PACKETS_PER_S)
            p = r * self.loss / (1 - self.loss)
            options += ["loss", "gemodel", f"{100 * p:.4f}%", f"{100 * r:.4f}%"]
        elif with_loss and self.loss:
            options += ["loss", "random", f"{100 * self.loss}%"]
        return ["netem", "limit", "10000", *options]

    def enter(self) -> None:
        """Move this process into a new namespace that has only this link."""
        user, group = os.getuid(), os.getgid()
        os.unshare(os.CLONE_NEWUSER | os.CLONE_NEWNET)
        Path("/proc/self/setgroups").write_text("deny")
        Path("/proc/self/uid_map").write_text(f"0 {user} 1")
        Path("/proc/self/gid_map").write_text(f"0 {group} 1")
        tcp, udp = self._netem(self.loss_on_tcp), self._netem(True)
        for command in (
            "ip link set lo mtu 1500 up",
            "tc qdisc add dev lo root handle 1: prio bands 2 priomap 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0",
            f"tc qdisc add dev lo parent 1:1 {' '.join(tcp)}",
            f"tc qdisc add dev lo parent 1:2 {' '.join(udp)}",
            "tc filter add dev lo parent 1: protocol ip u32 match ip protocol 17 0xff flowid 1:2",
        ):
            subprocess.run(command.split(), check=True)


def device_bytes() -> tuple[int, int]:
    """Bytes (IP level) and packets that the link has delivered so far."""
    line = next(row for row in Path("/proc/net/dev").read_text().splitlines() if "lo:" in row)
    total, packets = map(int, line.split(":")[1].split()[:2])
    return total - ETHERNET * packets, packets
