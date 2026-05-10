"""Background monitor for xArm Gripper G2 telemetry.

Two telemetry sources are exposed:

1. Synchronous SDK calls — `get_gripper_g2_position()`. Always
   available, polled on demand.
2. Real-time TCP stream on port 30000 — emitted after
   `set_external_device_monitor_params(2, freq)` (firmware ≥ V2.7.100,
   SDK ≥ 1.17). Carries position, speed and **gripper current draw in
   mA**, which is the strongest "is the object actually held?" signal.

This module is locked: it defines what counts as a sensor reading. The
engine should not touch it. If port-30000 telemetry is unavailable the
detector falls back gracefully to position-only readings.
"""

from __future__ import annotations

import socket
import struct
import threading
import time
from dataclasses import dataclass, field
from typing import Optional

# Per UFACTORY support note: bytes 743-744 of the port-30000 packet carry
# the external-device current as INT16 (little-endian) in milliamps when
# `dev_type=2` (xArm Gripper G2) monitoring is enabled.
#
# Format details may vary across firmware/SDK versions; this module reads
# the latest packet from the stream and decodes only the offsets we need.
_CURRENT_BYTE_OFFSET = 743
_CURRENT_DTYPE = "<h"  # int16 little-endian, 2 bytes

# Generous packet ceiling — we read whatever the stream sends and look at
# our offset; we don't depend on knowing the exact packet length.
_RECV_BUFSIZE = 4096
_DEFAULT_FREQ_HZ = 100


@dataclass
class GripperReading:
    """A single multi-sensor read of the gripper state."""

    timestamp: float
    position_mm: float
    current_mA: Optional[float]  # None if port-30000 monitor unavailable
    raw_packet_size: Optional[int] = None


@dataclass
class GripperTrace:
    """Time-series record between two harness checkpoints."""

    samples: list[GripperReading] = field(default_factory=list)

    def add(self, reading: GripperReading) -> None:
        self.samples.append(reading)

    @property
    def positions_mm(self) -> list[float]:
        return [s.position_mm for s in self.samples]

    @property
    def currents_mA(self) -> list[float]:
        return [s.current_mA for s in self.samples if s.current_mA is not None]

    def position_mean(self) -> Optional[float]:
        return float(sum(self.positions_mm) / len(self.positions_mm)) if self.samples else None

    def position_std(self) -> Optional[float]:
        if len(self.positions_mm) < 2:
            return 0.0
        m = self.position_mean()
        return float((sum((x - m) ** 2 for x in self.positions_mm) / len(self.positions_mm)) ** 0.5)

    def current_mean(self) -> Optional[float]:
        cs = self.currents_mA
        if not cs:
            return None
        return float(sum(cs) / len(cs))

    def current_max(self) -> Optional[float]:
        cs = self.currents_mA
        return float(max(cs)) if cs else None


class GripperMonitor:
    """Polls jaw width via SDK; optionally streams current via TCP:30000.

    Usage:
        monitor = GripperMonitor(arm, ip="192.168.10.214")
        monitor.start()
        ...
        with monitor.trace() as t:
            arm.set_gripper_position(0, wait=True)
        print("close trace:", t.position_mean(), t.current_mean())
        monitor.stop()
    """

    def __init__(
        self,
        arm,
        ip: str,
        enable_current_stream: bool = True,
        stream_freq_hz: int = _DEFAULT_FREQ_HZ,
    ) -> None:
        self.arm = arm
        self.ip = ip
        self.enable_current_stream = enable_current_stream
        self.stream_freq_hz = stream_freq_hz

        self._sock: Optional[socket.socket] = None
        self._latest_current_mA: Optional[float] = None
        self._stream_running = False
        self._stream_thread: Optional[threading.Thread] = None

        self._traces: list[GripperTrace] = []
        self._sample_thread: Optional[threading.Thread] = None
        self._sampling = False
        self._sample_period_s = 1.0 / 50.0  # 50 Hz default

    # ----- lifecycle -------------------------------------------------------

    def start(self) -> None:
        if self.enable_current_stream:
            try:
                self._enable_external_monitor()
                self._open_stream_socket()
                self._stream_running = True
                self._stream_thread = threading.Thread(
                    target=self._stream_loop, name="gripper-stream", daemon=True
                )
                self._stream_thread.start()
            except Exception as e:  # noqa: BLE001 — fall back to SDK-only mode
                print(f"[gripper_monitor] port-30000 stream unavailable: {e}. "
                      "Falling back to position-only telemetry.")
                self._latest_current_mA = None

        self._sampling = True
        self._sample_thread = threading.Thread(
            target=self._sample_loop, name="gripper-sampler", daemon=True
        )
        self._sample_thread.start()

    def stop(self) -> None:
        self._sampling = False
        self._stream_running = False
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
        # Threads are daemons; they'll exit when sampling/stream flags flip.

    # ----- public read API -------------------------------------------------

    def read(self) -> GripperReading:
        """One synchronous read of the latest known gripper state."""
        return GripperReading(
            timestamp=time.monotonic(),
            position_mm=self._read_position_mm(),
            current_mA=self._latest_current_mA,
        )

    def trace(self) -> "_TraceContext":
        """Context manager: collects samples between __enter__ and __exit__."""
        return _TraceContext(self)

    # ----- internals -------------------------------------------------------

    def _enable_external_monitor(self) -> None:
        if not hasattr(self.arm, "set_external_device_monitor_params"):
            raise RuntimeError(
                "xarm-python-sdk too old; need ≥ 1.17 for "
                "set_external_device_monitor_params"
            )
        # dev_type=2 → xArm Gripper G2.
        ret = self.arm.set_external_device_monitor_params(2, self.stream_freq_hz)
        if ret != 0:
            raise RuntimeError(f"set_external_device_monitor_params returned {ret}")

    def _open_stream_socket(self) -> None:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.settimeout(2.0)
        s.connect((self.ip, 30000))
        s.settimeout(0.1)  # short read timeout; loop will retry
        self._sock = s

    def _stream_loop(self) -> None:
        assert self._sock is not None
        while self._stream_running:
            try:
                pkt = self._sock.recv(_RECV_BUFSIZE)
            except socket.timeout:
                continue
            except OSError:
                self._stream_running = False
                return
            if pkt and len(pkt) > _CURRENT_BYTE_OFFSET + 2:
                try:
                    raw = struct.unpack_from(
                        _CURRENT_DTYPE, pkt, _CURRENT_BYTE_OFFSET
                    )[0]
                    # Some firmwares report unsigned current; if the int16
                    # decodes to a large negative number while the gripper
                    # is closing, the unsigned interpretation is correct.
                    self._latest_current_mA = float(raw if raw >= 0 else raw + 65536)
                except struct.error:
                    pass

    def _read_position_mm(self) -> float:
        # Prefer the G2-specific call when available.
        if hasattr(self.arm, "get_gripper_g2_position"):
            ret = self.arm.get_gripper_g2_position()
        else:
            ret = self.arm.get_gripper_position()
        if isinstance(ret, tuple):
            code, pos = ret[0], ret[1]
            if code != 0 or pos is None:
                return float("nan")
            return float(pos)
        return float(ret) if ret is not None else float("nan")

    def _sample_loop(self) -> None:
        next_t = time.monotonic()
        while self._sampling:
            r = self.read()
            for trace in self._traces:
                trace.add(r)
            next_t += self._sample_period_s
            sleep = next_t - time.monotonic()
            if sleep > 0:
                time.sleep(sleep)
            else:
                next_t = time.monotonic()


class _TraceContext:
    def __init__(self, monitor: GripperMonitor) -> None:
        self.monitor = monitor
        self.trace = GripperTrace()

    def __enter__(self) -> GripperTrace:
        self.monitor._traces.append(self.trace)
        return self.trace

    def __exit__(self, exc_type, exc, tb) -> None:
        try:
            self.monitor._traces.remove(self.trace)
        except ValueError:
            pass
