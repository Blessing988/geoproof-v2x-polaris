"""Opt-in, production-neutral timing for physical model-input payloads.

The collector is intentionally outside every model-input schema and canonical
payload.  It observes wall-clock work without changing decoder inputs,
outputs, provenance, caching, or error policy.  Durations are *exclusive
self-time*: time spent in a nested timing stage is subtracted from its parent.
That makes ``canonical_collation`` the remaining cooperative-batch assembly
time after the explicitly measured payload work.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass, replace
from threading import Lock
from time import perf_counter_ns
from typing import Iterator


PAYLOAD_TIMING_FORMAT = "geoproof-payload-timing-v0.1"
PAYLOAD_TIMING_CLOCK = "time.perf_counter_ns"
PAYLOAD_TIMING_DURATION_SEMANTICS = "exclusive_self_time_ns"

CANONICAL_COLLATION = "canonical_collation"
CAMERA_SENSOR_PATH_OPEN = "camera_sensor_path_open"
LIDAR_SENSOR_PATH_OPEN = "lidar_sensor_path_open"
OTHER_FILE_PATH_OPEN = "other_file_path_open"
CAMERA_RAW_FILE_HASH_READ = "camera_raw_file_hash_read"
LIDAR_RAW_FILE_HASH_READ = "lidar_raw_file_hash_read"
OTHER_RAW_FILE_HASH_READ = "other_raw_file_hash_read"
CAMERA_VERIFY = "camera_verify"
CAMERA_DECODE = "camera_decode"
CAMERA_PREPROCESS = "camera_preprocess"
LIDAR_PCD_DECODE = "lidar_pcd_decode"
LIDAR_BIN_DECODE = "lidar_bin_decode"

PAYLOAD_TIMING_STAGES = (
    CANONICAL_COLLATION,
    CAMERA_SENSOR_PATH_OPEN,
    LIDAR_SENSOR_PATH_OPEN,
    OTHER_FILE_PATH_OPEN,
    CAMERA_RAW_FILE_HASH_READ,
    LIDAR_RAW_FILE_HASH_READ,
    OTHER_RAW_FILE_HASH_READ,
    CAMERA_VERIFY,
    CAMERA_DECODE,
    CAMERA_PREPROCESS,
    LIDAR_PCD_DECODE,
    LIDAR_BIN_DECODE,
)


@dataclass(frozen=True, slots=True)
class PayloadStageTiming:
    """One bounded aggregate; paths and exception text are never retained."""

    calls: int = 0
    succeeded: int = 0
    failed: int = 0
    duration_ns: int = 0
    bytes_read: int = 0

    def to_dict(self) -> dict[str, int]:
        return {
            "calls": self.calls,
            "succeeded": self.succeeded,
            "failed": self.failed,
            "duration_ns": self.duration_ns,
            "bytes_read": self.bytes_read,
        }


@dataclass(frozen=True, slots=True)
class PayloadTimingSnapshot:
    """Immutable, deterministic snapshot suitable for a run artifact."""

    stages: tuple[tuple[str, PayloadStageTiming], ...]
    decoded_camera_count: int
    decoded_lidar_count: int
    camera_raw_file_hash_bytes_read: int
    lidar_raw_file_hash_bytes_read: int

    def stage(self, name: str) -> PayloadStageTiming:
        if name not in PAYLOAD_TIMING_STAGES:
            raise KeyError(name)
        return dict(self.stages)[name]

    def to_dict(self) -> dict[str, object]:
        return {
            "format": PAYLOAD_TIMING_FORMAT,
            "clock": PAYLOAD_TIMING_CLOCK,
            "duration_semantics": PAYLOAD_TIMING_DURATION_SEMANTICS,
            "stages": {name: metric.to_dict() for name, metric in self.stages},
            "decoded_payload_count": {
                "camera": self.decoded_camera_count,
                "lidar": self.decoded_lidar_count,
            },
            "raw_file_hash_bytes_read": {
                "camera": self.camera_raw_file_hash_bytes_read,
                "lidar": self.lidar_raw_file_hash_bytes_read,
            },
        }


@dataclass(frozen=True, slots=True)
class _StageFrame:
    name: str
    started_ns: int
    child_duration_ns: int = 0


@dataclass(slots=True)
class _StageMeasurement:
    bytes_read: int = 0
    enabled: bool = True

    def add_bytes_read(self, count: int) -> None:
        if count < 0:
            raise ValueError("Timing byte counts cannot be negative")
        if self.enabled:
            self.bytes_read += count


_DISABLED_MEASUREMENT = _StageMeasurement(enabled=False)
_ACTIVE_COLLECTOR: ContextVar[PayloadTimingCollector | None] = ContextVar(
    "geoproof_payload_timing_collector", default=None
)
_ACTIVE_STAGE_STACK: ContextVar[tuple[_StageFrame, ...]] = ContextVar(
    "geoproof_payload_timing_stage_stack", default=()
)


class PayloadTimingCollector:
    """Thread-safe aggregates activated only by :func:`collect_payload_timing`."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._stages = {name: PayloadStageTiming() for name in PAYLOAD_TIMING_STAGES}
        self._decoded_camera_count = 0
        self._decoded_lidar_count = 0
        self._camera_raw_file_hash_bytes_read = 0
        self._lidar_raw_file_hash_bytes_read = 0

    def _record_stage(
        self,
        name: str,
        *,
        succeeded: bool,
        duration_ns: int,
        bytes_read: int,
    ) -> None:
        with self._lock:
            current = self._stages[name]
            self._stages[name] = PayloadStageTiming(
                calls=current.calls + 1,
                succeeded=current.succeeded + int(succeeded),
                failed=current.failed + int(not succeeded),
                duration_ns=current.duration_ns + max(0, duration_ns),
                bytes_read=current.bytes_read + bytes_read,
            )
            if name == CAMERA_RAW_FILE_HASH_READ:
                self._camera_raw_file_hash_bytes_read += bytes_read
            elif name == LIDAR_RAW_FILE_HASH_READ:
                self._lidar_raw_file_hash_bytes_read += bytes_read

    def _record_decoded_payload(self, kind: str) -> None:
        with self._lock:
            if kind == "camera":
                self._decoded_camera_count += 1
            elif kind == "lidar":
                self._decoded_lidar_count += 1
            else:  # pragma: no cover - private caller contract
                raise ValueError(f"Unsupported decoded payload kind {kind!r}")

    def snapshot(self) -> PayloadTimingSnapshot:
        with self._lock:
            return PayloadTimingSnapshot(
                stages=tuple((name, self._stages[name]) for name in PAYLOAD_TIMING_STAGES),
                decoded_camera_count=self._decoded_camera_count,
                decoded_lidar_count=self._decoded_lidar_count,
                camera_raw_file_hash_bytes_read=(
                    self._camera_raw_file_hash_bytes_read
                ),
                lidar_raw_file_hash_bytes_read=self._lidar_raw_file_hash_bytes_read,
            )


@contextmanager
def collect_payload_timing() -> Iterator[PayloadTimingCollector]:
    """Activate one context-local collector.

    Nested collectors are rejected rather than ambiguously splitting or
    duplicating measurements.  The context variable is reset even when the
    measured decoder raises, and the original exception propagates unchanged.
    """

    if _ACTIVE_COLLECTOR.get() is not None:
        raise RuntimeError("Nested payload timing collectors are not supported")
    collector = PayloadTimingCollector()
    collector_token = _ACTIVE_COLLECTOR.set(collector)
    stack_token = _ACTIVE_STAGE_STACK.set(())
    try:
        yield collector
    finally:
        _ACTIVE_STAGE_STACK.reset(stack_token)
        _ACTIVE_COLLECTOR.reset(collector_token)


@contextmanager
def record_payload_stage(name: str) -> Iterator[_StageMeasurement]:
    """Internal zero-work fast path plus exclusive-stage accounting."""

    collector = _ACTIVE_COLLECTOR.get()
    if collector is None:
        yield _DISABLED_MEASUREMENT
        return
    if name not in PAYLOAD_TIMING_STAGES:
        raise ValueError(f"Unknown payload timing stage {name!r}")

    parent_stack = _ACTIVE_STAGE_STACK.get()
    frame = _StageFrame(name=name, started_ns=perf_counter_ns())
    token: Token[tuple[_StageFrame, ...]] = _ACTIVE_STAGE_STACK.set(
        parent_stack + (frame,)
    )
    measurement = _StageMeasurement()
    succeeded = False
    try:
        yield measurement
        succeeded = True
    finally:
        finished_ns = perf_counter_ns()
        current_stack = _ACTIVE_STAGE_STACK.get()
        current_frame = current_stack[-1]
        workload_inclusive_ns = max(0, finished_ns - current_frame.started_ns)
        exclusive_ns = max(
            0, workload_inclusive_ns - current_frame.child_duration_ns
        )
        collector._record_stage(
            name,
            succeeded=succeeded,
            duration_ns=exclusive_ns,
            bytes_read=measurement.bytes_read,
        )
        # Return to the parent context before taking the child boundary used
        # for parent subtraction.  This includes aggregation/locking and stack
        # reset overhead in the child's parent-visible interval instead of
        # mislabeling that instrumentation work as canonical collation.
        _ACTIVE_STAGE_STACK.reset(token)
        if parent_stack:
            returned_to_parent_ns = perf_counter_ns()
            parent_visible_ns = max(
                0, returned_to_parent_ns - current_frame.started_ns
            )
            current_parent_stack = _ACTIVE_STAGE_STACK.get()
            parent = current_parent_stack[-1]
            _ACTIVE_STAGE_STACK.set(
                current_parent_stack[:-1]
                + (
                    replace(
                        parent,
                        child_duration_ns=(
                            parent.child_duration_ns + parent_visible_ns
                        ),
                    ),
                )
            )


def record_decoded_payload(kind: str) -> None:
    """Record a successful physical decode without work when disabled."""

    collector = _ACTIVE_COLLECTOR.get()
    if collector is not None:
        collector._record_decoded_payload(kind)


__all__ = [
    "CANONICAL_COLLATION",
    "CAMERA_DECODE",
    "CAMERA_PREPROCESS",
    "CAMERA_RAW_FILE_HASH_READ",
    "CAMERA_SENSOR_PATH_OPEN",
    "CAMERA_VERIFY",
    "LIDAR_BIN_DECODE",
    "LIDAR_PCD_DECODE",
    "LIDAR_RAW_FILE_HASH_READ",
    "LIDAR_SENSOR_PATH_OPEN",
    "OTHER_FILE_PATH_OPEN",
    "OTHER_RAW_FILE_HASH_READ",
    "PAYLOAD_TIMING_CLOCK",
    "PAYLOAD_TIMING_DURATION_SEMANTICS",
    "PAYLOAD_TIMING_FORMAT",
    "PAYLOAD_TIMING_STAGES",
    "PayloadStageTiming",
    "PayloadTimingCollector",
    "PayloadTimingSnapshot",
    "collect_payload_timing",
]
