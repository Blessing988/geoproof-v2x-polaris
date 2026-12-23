"""Portable, bounded training-readiness profiling for Milestone 2D.

This module is instrumentation and planning infrastructure.  It does not start
distributed workers or a training campaign.  A caller owns the real model step
and marks its stages with :class:`StageRecorder`; this keeps the profiler from
duplicating or subtly changing the production model graph.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum, StrEnum
import json
import math
import statistics
import time
from typing import Any, TypeVar

import torch
from torch import nn

from geoproof.exceptions import ContractValidationError


TRAINING_READINESS_PROFILE_VERSION = "geoproof.m2d.training_readiness_profile.v1"
BOUNDED_BATCH_SIZES = (1, 2, 4)
AURORA_XPUS_PER_NODE = 12
PROJECTION_NODE_COUNTS = (1, 2, 4, 8, 16)

# These serialized names are frozen by the M2D latency-accounting requirement.
TRAINING_STAGE_NAMES = (
    "input_preparation",
    "M2A",
    "M2B",
    "M2C",
    "task_heads",
    "objectives",
    "backward",
    "optimizer_step",
    "validation_provenance",
)

PARAMETER_COMPONENT_NAMES = ("M2A", "M2B", "M2C", "task_heads", "objectives")


class MemoryMeasurementKind(StrEnum):
    MEASURED = "measured"
    SIMULATED = "simulated"
    ESTIMATED = "estimated"


class ThroughputKind(StrEnum):
    MEASURED = "measured"
    PROJECTED = "projected"


class ParallelStrategy(StrEnum):
    DDP = "ddp"
    FSDP_FULL_SHARD = "fsdp_full_shard"


def _finite_nonnegative(value: float, field: str) -> float:
    result = float(value)
    if not math.isfinite(result) or result < 0.0:
        raise ContractValidationError(f"{field} must be finite and non-negative")
    return result


def validate_profile_device(device: str | torch.device) -> torch.device:
    """Validate the portable profiler device boundary (CPU or Intel XPU)."""

    result = torch.device(device)
    if result.type not in {"cpu", "xpu"}:
        raise ContractValidationError("M2D readiness profiling supports CPU/XPU only")
    if result.type == "xpu" and (
        not hasattr(torch, "xpu") or not torch.xpu.is_available()
    ):
        raise ContractValidationError("The requested XPU device is not available")
    return result


def validate_bounded_batch_sizes(batch_sizes: Sequence[int]) -> tuple[int, ...]:
    result = tuple(int(value) for value in batch_sizes)
    if result != BOUNDED_BATCH_SIZES:
        raise ContractValidationError("M2D readiness profiles require B=1/2/4")
    return result


@dataclass(frozen=True, slots=True)
class TimingSummary:
    samples_seconds: tuple[float, ...]
    mean_seconds: float
    median_seconds: float
    p95_seconds: float
    minimum_seconds: float
    maximum_seconds: float

    @classmethod
    def from_samples(cls, values: Sequence[float]) -> "TimingSummary":
        samples = tuple(_finite_nonnegative(value, "timing sample") for value in values)
        if not samples:
            raise ContractValidationError("A timing summary needs at least one sample")
        ordered = sorted(samples)
        p95_index = max(0, math.ceil(0.95 * len(ordered)) - 1)
        return cls(
            samples_seconds=samples,
            mean_seconds=float(statistics.fmean(samples)),
            median_seconds=float(statistics.median(samples)),
            p95_seconds=float(ordered[p95_index]),
            minimum_seconds=float(ordered[0]),
            maximum_seconds=float(ordered[-1]),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "samples_seconds": list(self.samples_seconds),
            "mean_seconds": self.mean_seconds,
            "median_seconds": self.median_seconds,
            "p95_seconds": self.p95_seconds,
            "minimum_seconds": self.minimum_seconds,
            "maximum_seconds": self.maximum_seconds,
        }


@dataclass(frozen=True, slots=True)
class StageTimingProfile:
    stages: Mapping[str, TimingSummary]
    callback_wall: TimingSummary
    accounted_stage_total: TimingSummary
    unattributed_wall: TimingSummary

    def __post_init__(self) -> None:
        if tuple(self.stages) != TRAINING_STAGE_NAMES:
            raise ContractValidationError("Training timing stages are incomplete or unordered")
        repeats = len(self.callback_wall.samples_seconds)
        if any(len(value.samples_seconds) != repeats for value in self.stages.values()):
            raise ContractValidationError("Training stage timing repeat counts disagree")
        if len(self.accounted_stage_total.samples_seconds) != repeats or len(
            self.unattributed_wall.samples_seconds
        ) != repeats:
            raise ContractValidationError("Training wall-time accounting is incomplete")

    @classmethod
    def from_samples(
        cls,
        stage_samples: Mapping[str, Sequence[float]],
        callback_wall_seconds: Sequence[float],
    ) -> "StageTimingProfile":
        if tuple(stage_samples) != TRAINING_STAGE_NAMES:
            raise ContractValidationError("Training timing stages are incomplete or unordered")
        wall = tuple(
            _finite_nonnegative(value, "callback wall sample")
            for value in callback_wall_seconds
        )
        if not wall:
            raise ContractValidationError("Training profile needs callback wall samples")
        normalized: dict[str, tuple[float, ...]] = {}
        for stage in TRAINING_STAGE_NAMES:
            values = tuple(
                _finite_nonnegative(value, f"{stage} timing sample")
                for value in stage_samples[stage]
            )
            if len(values) != len(wall):
                raise ContractValidationError("Training stage timing repeat counts disagree")
            normalized[stage] = values
        accounted = tuple(
            sum(normalized[stage][index] for stage in TRAINING_STAGE_NAMES)
            for index in range(len(wall))
        )
        # Synchronization and callback overhead remain explicit.  A tiny negative
        # difference from timer resolution is clamped rather than mislabelled as
        # model compute.
        unattributed = tuple(
            max(wall[index] - accounted[index], 0.0) for index in range(len(wall))
        )
        return cls(
            stages={
                stage: TimingSummary.from_samples(normalized[stage])
                for stage in TRAINING_STAGE_NAMES
            },
            callback_wall=TimingSummary.from_samples(wall),
            accounted_stage_total=TimingSummary.from_samples(accounted),
            unattributed_wall=TimingSummary.from_samples(unattributed),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "stages": {key: value.to_dict() for key, value in self.stages.items()},
            "callback_wall": self.callback_wall.to_dict(),
            "accounted_stage_total": self.accounted_stage_total.to_dict(),
            "unattributed_wall": self.unattributed_wall.to_dict(),
            "wall_time_is_not_pure_model_compute": True,
        }


class StageRecorder:
    """Record one ordered occurrence of every required stage per callback.

    The caller executes its ordinary step and surrounds each existing stage
    with ``with recorder.stage(name):``.  Device synchronization is injected at
    timing boundaries without imposing any model implementation on the caller.
    """

    def __init__(
        self,
        device: str | torch.device,
        *,
        clock: Callable[[], float] = time.perf_counter,
        synchronize: Callable[[], None] | None = None,
        enabled: bool = True,
    ) -> None:
        self.device = validate_profile_device(device)
        self._clock = clock
        self._enabled = bool(enabled)
        if synchronize is not None:
            self._synchronize = synchronize
        elif self.device.type == "xpu":
            self._synchronize = lambda: torch.xpu.synchronize(self.device)
        else:
            self._synchronize = lambda: None
        self._samples: dict[str, list[float]] = {
            stage: [] for stage in TRAINING_STAGE_NAMES
        }
        self._repeat_seen: list[str] | None = None
        self._active_stage: str | None = None

    def begin_repeat(self) -> None:
        if not self._enabled:
            return
        if self._repeat_seen is not None:
            raise ContractValidationError("A timing repeat is already active")
        self._repeat_seen = []

    def end_repeat(self) -> None:
        if not self._enabled:
            return
        if self._active_stage is not None:
            raise ContractValidationError("A training timing stage is still active")
        if self._repeat_seen is None:
            raise ContractValidationError("No timing repeat is active")
        if tuple(self._repeat_seen) != TRAINING_STAGE_NAMES:
            raise ContractValidationError("A timing repeat omitted or reordered stages")
        self._repeat_seen = None

    @contextmanager
    def stage(self, name: str):
        if name not in TRAINING_STAGE_NAMES:
            raise ContractValidationError(f"Unknown M2D timing stage {name!r}")
        if not self._enabled:
            yield
            return
        if self._repeat_seen is None:
            raise ContractValidationError("begin_repeat() must precede stage timing")
        if self._active_stage is not None:
            raise ContractValidationError("Training timing stages cannot be nested")
        expected = TRAINING_STAGE_NAMES[len(self._repeat_seen)] if len(
            self._repeat_seen
        ) < len(TRAINING_STAGE_NAMES) else None
        if name != expected:
            raise ContractValidationError(
                f"Expected timing stage {expected!r}, received {name!r}"
            )
        self._active_stage = name
        self._synchronize()
        started = self._clock()
        try:
            yield
        finally:
            self._synchronize()
            elapsed = _finite_nonnegative(self._clock() - started, f"{name} elapsed")
            self._samples[name].append(elapsed)
            self._repeat_seen.append(name)
            self._active_stage = None

    def record_callback(self, name: str, callback: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        with self.stage(name):
            return callback(*args, **kwargs)

    @property
    def samples(self) -> Mapping[str, tuple[float, ...]]:
        return {stage: tuple(self._samples[stage]) for stage in TRAINING_STAGE_NAMES}


_T = TypeVar("_T")


def profile_staged_callback(
    callback: Callable[[StageRecorder], _T],
    *,
    device: str | torch.device,
    warmup: int = 1,
    repeats: int = 3,
    clock: Callable[[], float] = time.perf_counter,
    synchronize: Callable[[], None] | None = None,
) -> tuple[StageTimingProfile, tuple[_T, ...]]:
    """Profile a bounded callback without knowing or reproducing model internals."""

    if warmup < 0 or repeats <= 0:
        raise ContractValidationError("warmup must be non-negative and repeats positive")
    resolved = validate_profile_device(device)
    disabled = StageRecorder(
        resolved, clock=clock, synchronize=synchronize, enabled=False
    )
    for _ in range(warmup):
        callback(disabled)
    recorder = StageRecorder(
        resolved, clock=clock, synchronize=synchronize, enabled=True
    )
    sync = recorder._synchronize
    wall_samples: list[float] = []
    outputs: list[_T] = []
    for _ in range(repeats):
        recorder.begin_repeat()
        sync()
        started = clock()
        outputs.append(callback(recorder))
        sync()
        wall_samples.append(
            _finite_nonnegative(clock() - started, "training callback wall elapsed")
        )
        recorder.end_repeat()
    return StageTimingProfile.from_samples(recorder.samples, wall_samples), tuple(outputs)


@dataclass(frozen=True, slots=True)
class MemoryValue:
    bytes: int
    measurement_kind: MemoryMeasurementKind
    basis: str

    def __post_init__(self) -> None:
        if self.bytes < 0 or not self.basis:
            raise ContractValidationError("Memory value is invalid")

    def to_dict(self) -> dict[str, object]:
        return {
            "bytes": self.bytes,
            "measurement_kind": self.measurement_kind.value,
            "basis": self.basis,
        }


@dataclass(frozen=True, slots=True)
class ParameterMemory:
    total_bytes: int
    trainable_bytes: int
    frozen_bytes: int
    measurement_kind: MemoryMeasurementKind = MemoryMeasurementKind.MEASURED

    def __post_init__(self) -> None:
        if min(self.total_bytes, self.trainable_bytes, self.frozen_bytes) < 0:
            raise ContractValidationError("Parameter memory contains a negative count")
        if self.trainable_bytes + self.frozen_bytes != self.total_bytes:
            raise ContractValidationError("Parameter memory totals disagree")

    def to_dict(self) -> dict[str, object]:
        return {
            "total_bytes": self.total_bytes,
            "trainable_bytes": self.trainable_bytes,
            "frozen_bytes": self.frozen_bytes,
            "measurement_kind": self.measurement_kind.value,
            "basis": "parameter tensor numel multiplied by element size",
        }


@dataclass(frozen=True, slots=True)
class TrainingMemoryProfile:
    batch_size: int
    inputs: MemoryValue
    provenance_support_metadata: MemoryValue
    parameters: Mapping[str, ParameterMemory]
    gradients: MemoryValue
    optimizer: MemoryValue
    device_peak_allocated: MemoryValue | None = None
    activation_peak_residual: MemoryValue | None = None
    checkpoint_payload: MemoryValue | None = None

    def __post_init__(self) -> None:
        if self.batch_size not in BOUNDED_BATCH_SIZES:
            raise ContractValidationError("Training memory profile requires B=1/2/4")
        if tuple(self.parameters) != PARAMETER_COMPONENT_NAMES:
            raise ContractValidationError("Parameter memory components are incomplete or unordered")

    @property
    def trainable_parameter_bytes(self) -> int:
        return sum(value.trainable_bytes for value in self.parameters.values())

    @property
    def total_parameter_bytes(self) -> int:
        return sum(value.total_bytes for value in self.parameters.values())

    def to_dict(self) -> dict[str, object]:
        return {
            "batch_size": self.batch_size,
            "inputs": self.inputs.to_dict(),
            "provenance_support_metadata": self.provenance_support_metadata.to_dict(),
            "parameters": {
                key: value.to_dict() for key, value in self.parameters.items()
            },
            "gradients": self.gradients.to_dict(),
            "optimizer": self.optimizer.to_dict(),
            "device_peak_allocated": (
                None
                if self.device_peak_allocated is None
                else self.device_peak_allocated.to_dict()
            ),
            "activation_peak_residual": (
                None
                if self.activation_peak_residual is None
                else self.activation_peak_residual.to_dict()
            ),
            "checkpoint_payload": (
                None if self.checkpoint_payload is None else self.checkpoint_payload.to_dict()
            ),
            "trainable_parameter_bytes": self.trainable_parameter_bytes,
            "total_parameter_bytes": self.total_parameter_bytes,
        }


def _tensor_bytes(value: torch.Tensor) -> int:
    if value.is_sparse:
        coalesced = value.coalesce()
        return _tensor_bytes(coalesced.indices()) + _tensor_bytes(coalesced.values())
    return int(value.numel() * value.element_size())


def tensor_storage_bytes(value: Any) -> int:
    """Count tensor payload storage recursively without counting Python metadata."""

    if isinstance(value, torch.Tensor):
        return _tensor_bytes(value)
    if isinstance(value, Mapping):
        return sum(tensor_storage_bytes(item) for item in value.values())
    if isinstance(value, (tuple, list)):
        return sum(tensor_storage_bytes(item) for item in value)
    if hasattr(value, "__dataclass_fields__") and not isinstance(value, type):
        return sum(
            tensor_storage_bytes(getattr(value, field))
            for field in value.__dataclass_fields__
        )
    return 0


def _metadata_safe(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        raise ContractValidationError(
            "Tensor payloads must be accounted as inputs, not provenance metadata"
        )
    if isinstance(value, Enum):
        return value.value
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Mapping):
        return {str(key): _metadata_safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_metadata_safe(item) for item in value]
    if hasattr(value, "__dataclass_fields__") and not isinstance(value, type):
        return {
            field: _metadata_safe(getattr(value, field))
            for field in value.__dataclass_fields__
        }
    raise ContractValidationError(
        f"Unsupported provenance/support metadata value {type(value).__name__}"
    )


def serialized_metadata_bytes(value: Any) -> int:
    """Return a portable canonical UTF-8 size for provenance/support metadata."""

    payload = json.dumps(
        _metadata_safe(value),
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return len(payload)


def measure_parameter_memory(
    modules: Mapping[str, nn.Module],
) -> Mapping[str, ParameterMemory]:
    if tuple(modules) != PARAMETER_COMPONENT_NAMES:
        raise ContractValidationError("Parameter modules are incomplete or unordered")
    seen: set[int] = set()
    result: dict[str, ParameterMemory] = {}
    for component, module in modules.items():
        if not isinstance(module, nn.Module):
            raise ContractValidationError("A parameter-memory component is not a module")
        total = 0
        trainable = 0
        for parameter in module.parameters():
            identity = id(parameter)
            if identity in seen:
                raise ContractValidationError("Parameter-memory components overlap")
            seen.add(identity)
            size = _tensor_bytes(parameter)
            total += size
            if parameter.requires_grad:
                trainable += size
        result[component] = ParameterMemory(
            total_bytes=total,
            trainable_bytes=trainable,
            frozen_bytes=total - trainable,
        )
    return result


def measure_gradient_bytes(modules: Mapping[str, nn.Module]) -> int:
    seen: set[int] = set()
    total = 0
    for module in modules.values():
        for parameter in module.parameters():
            identity = id(parameter)
            if identity in seen:
                raise ContractValidationError("Gradient-memory components overlap")
            seen.add(identity)
            if parameter.grad is not None:
                total += _tensor_bytes(parameter.grad)
    return total


def measure_optimizer_state_bytes(optimizer: torch.optim.Optimizer) -> int:
    if not isinstance(optimizer, torch.optim.Optimizer):
        raise ContractValidationError("Optimizer memory requires a torch optimizer")
    return tensor_storage_bytes(optimizer.state)


def build_training_memory_profile(
    *,
    batch_size: int,
    input_tensor_objects: Any,
    provenance_support_metadata: Any,
    modules: Mapping[str, nn.Module],
    optimizer: torch.optim.Optimizer,
    input_kind: MemoryMeasurementKind = MemoryMeasurementKind.MEASURED,
    metadata_kind: MemoryMeasurementKind = MemoryMeasurementKind.MEASURED,
    device_peak_allocated_bytes: int | None = None,
    device_peak_kind: MemoryMeasurementKind = MemoryMeasurementKind.MEASURED,
    checkpoint_payload_bytes: int | None = None,
    checkpoint_kind: MemoryMeasurementKind = MemoryMeasurementKind.MEASURED,
) -> TrainingMemoryProfile:
    """Build disjoint training-memory accounting from a completed step."""

    parameter_memory = measure_parameter_memory(modules)
    inputs = MemoryValue(
        tensor_storage_bytes(input_tensor_objects),
        input_kind,
        "recursive tensor numel multiplied by element size",
    )
    metadata = MemoryValue(
        serialized_metadata_bytes(provenance_support_metadata),
        metadata_kind,
        "canonical compact JSON UTF-8 bytes (host-side identity/support records)",
    )
    gradients = MemoryValue(
        measure_gradient_bytes(modules),
        MemoryMeasurementKind.MEASURED,
        "materialized gradient tensor storage after backward",
    )
    optimizer_memory = MemoryValue(
        measure_optimizer_state_bytes(optimizer),
        MemoryMeasurementKind.MEASURED,
        "materialized optimizer-state tensor storage after optimizer step",
    )
    peak: MemoryValue | None = None
    activation: MemoryValue | None = None
    if device_peak_allocated_bytes is not None:
        if device_peak_allocated_bytes < 0:
            raise ContractValidationError("Device peak memory cannot be negative")
        peak = MemoryValue(
            int(device_peak_allocated_bytes),
            device_peak_kind,
            "device allocator peak reported for the bounded callback",
        )
        known_device_bytes = (
            inputs.bytes
            + sum(value.total_bytes for value in parameter_memory.values())
            + gradients.bytes
            + optimizer_memory.bytes
        )
        activation = MemoryValue(
            max(peak.bytes - known_device_bytes, 0),
            MemoryMeasurementKind.ESTIMATED,
            "residual peak after subtracting input, parameter, gradient, and optimizer tensor bytes; includes activations and allocator/runtime overhead",
        )
    checkpoint: MemoryValue | None = None
    if checkpoint_payload_bytes is not None:
        if checkpoint_payload_bytes < 0:
            raise ContractValidationError("Checkpoint payload size cannot be negative")
        checkpoint = MemoryValue(
            int(checkpoint_payload_bytes),
            checkpoint_kind,
            "serialized checkpoint artifact byte size",
        )
    return TrainingMemoryProfile(
        batch_size=batch_size,
        inputs=inputs,
        provenance_support_metadata=metadata,
        parameters=parameter_memory,
        gradients=gradients,
        optimizer=optimizer_memory,
        device_peak_allocated=peak,
        activation_peak_residual=activation,
        checkpoint_payload=checkpoint,
    )


@dataclass(frozen=True, slots=True)
class ThroughputRecord:
    measurement_kind: ThroughputKind
    batch_size_per_xpu: int
    nodes: int
    xpus_per_node: int
    global_xpus: int
    samples_per_second: float
    step_seconds: float | None
    ideal_linear_samples_per_second: float | None
    assumed_scaling_efficiency: float | None
    projected_training_seconds: float | None
    basis: str

    def __post_init__(self) -> None:
        if self.batch_size_per_xpu <= 0 or self.nodes <= 0 or self.xpus_per_node <= 0:
            raise ContractValidationError("Throughput topology/batch values must be positive")
        if self.global_xpus != self.nodes * self.xpus_per_node:
            raise ContractValidationError("Throughput global XPU count is inconsistent")
        if not math.isfinite(self.samples_per_second) or self.samples_per_second <= 0.0:
            raise ContractValidationError("Throughput must be finite and positive")
        if not self.basis:
            raise ContractValidationError("Throughput basis is empty")
        if self.measurement_kind is ThroughputKind.MEASURED:
            if self.step_seconds is None or self.step_seconds <= 0.0:
                raise ContractValidationError("Measured throughput needs measured step time")
            if self.ideal_linear_samples_per_second is not None or self.assumed_scaling_efficiency is not None:
                raise ContractValidationError("Measured throughput cannot contain projections")
        else:
            if self.step_seconds is not None:
                raise ContractValidationError("Projected throughput cannot claim measured step time")
            if self.ideal_linear_samples_per_second is None or self.assumed_scaling_efficiency is None:
                raise ContractValidationError("Projected throughput needs explicit scaling assumptions")
            if not 0.0 < self.assumed_scaling_efficiency <= 1.0:
                raise ContractValidationError("Projected scaling efficiency is invalid")

    def to_dict(self) -> dict[str, object]:
        return {
            "measurement_kind": self.measurement_kind.value,
            "batch_size_per_xpu": self.batch_size_per_xpu,
            "nodes": self.nodes,
            "xpus_per_node": self.xpus_per_node,
            "global_xpus": self.global_xpus,
            "samples_per_second": self.samples_per_second,
            "step_seconds": self.step_seconds,
            "ideal_linear_samples_per_second": self.ideal_linear_samples_per_second,
            "assumed_scaling_efficiency": self.assumed_scaling_efficiency,
            "projected_training_seconds": self.projected_training_seconds,
            "basis": self.basis,
        }


def measured_throughput(
    *,
    batch_size_per_xpu: int,
    timing: StageTimingProfile,
    measured_nodes: int = 1,
    measured_xpus_per_node: int = 1,
) -> ThroughputRecord:
    wall = timing.callback_wall.mean_seconds
    if wall <= 0.0:
        raise ContractValidationError("Measured callback wall time must be positive")
    global_xpus = measured_nodes * measured_xpus_per_node
    return ThroughputRecord(
        measurement_kind=ThroughputKind.MEASURED,
        batch_size_per_xpu=batch_size_per_xpu,
        nodes=measured_nodes,
        xpus_per_node=measured_xpus_per_node,
        global_xpus=global_xpus,
        samples_per_second=batch_size_per_xpu * global_xpus / wall,
        step_seconds=wall,
        ideal_linear_samples_per_second=None,
        assumed_scaling_efficiency=None,
        projected_training_seconds=None,
        basis="measured callback wall time; wall includes all recorded stages and unattributed overhead",
    )


@dataclass(frozen=True, slots=True)
class ScalingAssumption:
    efficiency_by_node: Mapping[int, float]
    node_counts: tuple[int, ...] = PROJECTION_NODE_COUNTS
    xpus_per_node: int = AURORA_XPUS_PER_NODE
    assumption_id: str = "owner-or-study-supplied-parallel-efficiency-v1"

    def __post_init__(self) -> None:
        if self.node_counts != PROJECTION_NODE_COUNTS or self.xpus_per_node != 12:
            raise ContractValidationError("Scaling plan must cover 1/2/4/8/16 nodes at 12 XPUs/node")
        if tuple(self.efficiency_by_node) != self.node_counts:
            raise ContractValidationError("Scaling efficiencies are incomplete or unordered")
        if not self.assumption_id:
            raise ContractValidationError("Scaling assumption identity is empty")
        if any(
            not math.isfinite(float(value)) or not 0.0 < float(value) <= 1.0
            for value in self.efficiency_by_node.values()
        ):
            raise ContractValidationError("Scaling efficiency must lie in (0, 1]")

    def to_dict(self) -> dict[str, object]:
        return {
            "assumption_id": self.assumption_id,
            "node_counts": list(self.node_counts),
            "xpus_per_node": self.xpus_per_node,
            "efficiency_by_node": {
                str(key): float(value) for key, value in self.efficiency_by_node.items()
            },
            "efficiency_is_assumed_not_measured": True,
        }


def project_throughput(
    baseline: ThroughputRecord,
    assumption: ScalingAssumption,
    *,
    total_training_samples: int | None = None,
) -> tuple[ThroughputRecord, ...]:
    if baseline.measurement_kind is not ThroughputKind.MEASURED:
        raise ContractValidationError("Throughput projection needs a measured baseline")
    if total_training_samples is not None and total_training_samples <= 0:
        raise ContractValidationError("Projected training sample count must be positive")
    result: list[ThroughputRecord] = []
    for nodes in assumption.node_counts:
        global_xpus = nodes * assumption.xpus_per_node
        ideal = baseline.samples_per_second * global_xpus / baseline.global_xpus
        efficiency = float(assumption.efficiency_by_node[nodes])
        projected = ideal * efficiency
        result.append(
            ThroughputRecord(
                measurement_kind=ThroughputKind.PROJECTED,
                batch_size_per_xpu=baseline.batch_size_per_xpu,
                nodes=nodes,
                xpus_per_node=assumption.xpus_per_node,
                global_xpus=global_xpus,
                samples_per_second=projected,
                step_seconds=None,
                ideal_linear_samples_per_second=ideal,
                assumed_scaling_efficiency=efficiency,
                projected_training_seconds=(
                    None
                    if total_training_samples is None
                    else total_training_samples / projected
                ),
                basis=(
                    "extrapolated from measured throughput by global-XPU ratio and "
                    f"explicit efficiency assumption {assumption.assumption_id}; not measured"
                ),
            )
        )
    return tuple(result)


@dataclass(frozen=True, slots=True)
class CommunicationProjection:
    measurement_kind: ThroughputKind
    strategy: ParallelStrategy
    nodes: int
    xpus_per_node: int
    global_xpus: int
    trainable_model_bytes: int
    gradient_bytes: int
    initial_model_sync_bytes_per_rank: float
    gradient_collective_bytes_per_rank_per_step: float
    model_collective_bytes_per_rank_per_step: float
    total_collective_bytes_per_rank_per_step: float
    aggregate_rank_injected_bytes_per_step: float
    resident_trainable_model_bytes_per_rank: int
    resident_optimizer_bytes_per_rank: int | None
    formula: str
    planning_only: bool = True

    def __post_init__(self) -> None:
        if self.measurement_kind is not ThroughputKind.PROJECTED or not self.planning_only:
            raise ContractValidationError("Communication volume is a planning projection only")
        if self.nodes <= 0 or self.xpus_per_node <= 0 or self.global_xpus != self.nodes * self.xpus_per_node:
            raise ContractValidationError("Communication projection topology is invalid")
        numeric = (
            self.trainable_model_bytes,
            self.gradient_bytes,
            self.initial_model_sync_bytes_per_rank,
            self.gradient_collective_bytes_per_rank_per_step,
            self.model_collective_bytes_per_rank_per_step,
            self.total_collective_bytes_per_rank_per_step,
            self.aggregate_rank_injected_bytes_per_step,
            self.resident_trainable_model_bytes_per_rank,
        )
        if any(not math.isfinite(float(value)) or value < 0 for value in numeric):
            raise ContractValidationError("Communication projection contains an invalid volume")
        if self.resident_optimizer_bytes_per_rank is not None and self.resident_optimizer_bytes_per_rank < 0:
            raise ContractValidationError("Communication optimizer residency is invalid")
        if not self.formula:
            raise ContractValidationError("Communication projection formula is empty")

    def to_dict(self) -> dict[str, object]:
        return {
            "measurement_kind": self.measurement_kind.value,
            "strategy": self.strategy.value,
            "nodes": self.nodes,
            "xpus_per_node": self.xpus_per_node,
            "global_xpus": self.global_xpus,
            "trainable_model_bytes": self.trainable_model_bytes,
            "gradient_bytes": self.gradient_bytes,
            "initial_model_sync_bytes_per_rank": self.initial_model_sync_bytes_per_rank,
            "gradient_collective_bytes_per_rank_per_step": self.gradient_collective_bytes_per_rank_per_step,
            "model_collective_bytes_per_rank_per_step": self.model_collective_bytes_per_rank_per_step,
            "total_collective_bytes_per_rank_per_step": self.total_collective_bytes_per_rank_per_step,
            "aggregate_rank_injected_bytes_per_step": self.aggregate_rank_injected_bytes_per_step,
            "resident_trainable_model_bytes_per_rank": self.resident_trainable_model_bytes_per_rank,
            "resident_optimizer_bytes_per_rank": self.resident_optimizer_bytes_per_rank,
            "formula": self.formula,
            "planning_only": self.planning_only,
        }


def project_communication_volumes(
    *,
    trainable_model_bytes: int,
    gradient_bytes: int,
    optimizer_state_bytes: int | None = None,
    node_counts: tuple[int, ...] = PROJECTION_NODE_COUNTS,
    xpus_per_node: int = AURORA_XPUS_PER_NODE,
) -> tuple[CommunicationProjection, ...]:
    """Estimate ring-collective traffic for DDP and full-shard FSDP planning."""

    if trainable_model_bytes < 0 or gradient_bytes < 0:
        raise ContractValidationError("Communication source byte counts cannot be negative")
    if optimizer_state_bytes is not None and optimizer_state_bytes < 0:
        raise ContractValidationError("Optimizer-state bytes cannot be negative")
    if node_counts != PROJECTION_NODE_COUNTS or xpus_per_node != 12:
        raise ContractValidationError("Communication plan must cover 1/2/4/8/16 nodes at 12 XPUs/node")
    rows: list[CommunicationProjection] = []
    for nodes in node_counts:
        world = nodes * xpus_per_node
        ring_one_way = (world - 1) / world
        ddp_gradient = 2.0 * ring_one_way * gradient_bytes
        rows.append(
            CommunicationProjection(
                measurement_kind=ThroughputKind.PROJECTED,
                strategy=ParallelStrategy.DDP,
                nodes=nodes,
                xpus_per_node=xpus_per_node,
                global_xpus=world,
                trainable_model_bytes=trainable_model_bytes,
                gradient_bytes=gradient_bytes,
                initial_model_sync_bytes_per_rank=float(trainable_model_bytes),
                gradient_collective_bytes_per_rank_per_step=ddp_gradient,
                model_collective_bytes_per_rank_per_step=0.0,
                total_collective_bytes_per_rank_per_step=ddp_gradient,
                aggregate_rank_injected_bytes_per_step=ddp_gradient * world,
                resident_trainable_model_bytes_per_rank=trainable_model_bytes,
                resident_optimizer_bytes_per_rank=optimizer_state_bytes,
                formula="ring all-reduce: 2*(world-1)/world*gradient bytes per rank; replicated model",
            )
        )
        # Planning approximation: one forward and one backward parameter
        # all-gather, plus one gradient reduce-scatter per optimizer step.
        fsdp_gradient = ring_one_way * gradient_bytes
        fsdp_model = 2.0 * ring_one_way * trainable_model_bytes
        fsdp_total = fsdp_gradient + fsdp_model
        rows.append(
            CommunicationProjection(
                measurement_kind=ThroughputKind.PROJECTED,
                strategy=ParallelStrategy.FSDP_FULL_SHARD,
                nodes=nodes,
                xpus_per_node=xpus_per_node,
                global_xpus=world,
                trainable_model_bytes=trainable_model_bytes,
                gradient_bytes=gradient_bytes,
                initial_model_sync_bytes_per_rank=float(trainable_model_bytes),
                gradient_collective_bytes_per_rank_per_step=fsdp_gradient,
                model_collective_bytes_per_rank_per_step=fsdp_model,
                total_collective_bytes_per_rank_per_step=fsdp_total,
                aggregate_rank_injected_bytes_per_step=fsdp_total * world,
                resident_trainable_model_bytes_per_rank=math.ceil(trainable_model_bytes / world),
                resident_optimizer_bytes_per_rank=(
                    None
                    if optimizer_state_bytes is None
                    else math.ceil(optimizer_state_bytes / world)
                ),
                formula="planning approximation: 2 parameter all-gathers plus 1 gradient reduce-scatter using (world-1)/world ring factor; full-shard residency",
            )
        )
    return tuple(rows)


@dataclass(frozen=True, slots=True)
class BatchReadinessMeasurement:
    batch_size: int
    timing: StageTimingProfile
    memory: TrainingMemoryProfile
    throughput: ThroughputRecord

    def __post_init__(self) -> None:
        if self.batch_size != self.memory.batch_size or self.batch_size != self.throughput.batch_size_per_xpu:
            raise ContractValidationError("Batch readiness records disagree on batch size")
        if self.throughput.measurement_kind is not ThroughputKind.MEASURED:
            raise ContractValidationError("A batch readiness record requires measured throughput")

    def to_dict(self) -> dict[str, object]:
        return {
            "batch_size": self.batch_size,
            "timing": self.timing.to_dict(),
            "memory": self.memory.to_dict(),
            "throughput": self.throughput.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class TrainingReadinessReport:
    device_type: str
    device_name: str
    measurements: tuple[BatchReadinessMeasurement, ...]
    projection_baseline_batch_size: int
    scaling_assumption: ScalingAssumption
    throughput_projections: tuple[ThroughputRecord, ...]
    communication_projections: tuple[CommunicationProjection, ...]
    schema_version: str = TRAINING_READINESS_PROFILE_VERSION
    scope: str = "bounded_training_readiness_only_no_training_campaign"

    def __post_init__(self) -> None:
        if self.device_type not in {"cpu", "xpu"}:
            raise ContractValidationError("Training-readiness records support CPU/XPU only")
        if not self.device_name:
            raise ContractValidationError("Training-readiness device name is empty")
        validate_bounded_batch_sizes(tuple(value.batch_size for value in self.measurements))
        if self.projection_baseline_batch_size not in BOUNDED_BATCH_SIZES:
            raise ContractValidationError("Projection baseline batch size is invalid")
        if len(self.throughput_projections) != len(PROJECTION_NODE_COUNTS):
            raise ContractValidationError("Throughput projection table is incomplete")
        if len(self.communication_projections) != 2 * len(PROJECTION_NODE_COUNTS):
            raise ContractValidationError("Communication projection table is incomplete")
        if self.schema_version != TRAINING_READINESS_PROFILE_VERSION:
            raise ContractValidationError("Training-readiness schema version mismatch")
        if self.scope != "bounded_training_readiness_only_no_training_campaign":
            raise ContractValidationError("Training-readiness scope cannot authorize a campaign")

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "scope": self.scope,
            "device": {"type": self.device_type, "name": self.device_name},
            "batch_sizes": list(BOUNDED_BATCH_SIZES),
            "measurements": [value.to_dict() for value in self.measurements],
            "projection_baseline_batch_size": self.projection_baseline_batch_size,
            "scaling_assumption": self.scaling_assumption.to_dict(),
            "throughput_projections": [
                value.to_dict() for value in self.throughput_projections
            ],
            "communication_projections": [
                value.to_dict() for value in self.communication_projections
            ],
            "large_scale_training_started": False,
        }


def build_training_readiness_report(
    *,
    device_type: str,
    device_name: str,
    measurements: Sequence[BatchReadinessMeasurement],
    projection_baseline_batch_size: int,
    scaling_assumption: ScalingAssumption,
    total_training_samples: int | None = None,
) -> TrainingReadinessReport:
    values = tuple(measurements)
    validate_bounded_batch_sizes(tuple(value.batch_size for value in values))
    baselines = [
        value for value in values if value.batch_size == projection_baseline_batch_size
    ]
    if len(baselines) != 1:
        raise ContractValidationError("Projection baseline must identify exactly one batch")
    baseline = baselines[0]
    throughput = project_throughput(
        baseline.throughput,
        scaling_assumption,
        total_training_samples=total_training_samples,
    )
    communication = project_communication_volumes(
        trainable_model_bytes=baseline.memory.trainable_parameter_bytes,
        gradient_bytes=baseline.memory.gradients.bytes,
        optimizer_state_bytes=baseline.memory.optimizer.bytes,
    )
    return TrainingReadinessReport(
        device_type=device_type,
        device_name=device_name,
        measurements=values,
        projection_baseline_batch_size=projection_baseline_batch_size,
        scaling_assumption=scaling_assumption,
        throughput_projections=throughput,
        communication_projections=communication,
    )


__all__ = [
    "AURORA_XPUS_PER_NODE",
    "BOUNDED_BATCH_SIZES",
    "PARAMETER_COMPONENT_NAMES",
    "PROJECTION_NODE_COUNTS",
    "TRAINING_READINESS_PROFILE_VERSION",
    "TRAINING_STAGE_NAMES",
    "BatchReadinessMeasurement",
    "CommunicationProjection",
    "MemoryMeasurementKind",
    "MemoryValue",
    "ParallelStrategy",
    "ParameterMemory",
    "ScalingAssumption",
    "StageRecorder",
    "StageTimingProfile",
    "ThroughputKind",
    "ThroughputRecord",
    "TimingSummary",
    "TrainingMemoryProfile",
    "TrainingReadinessReport",
    "build_training_memory_profile",
    "build_training_readiness_report",
    "measure_gradient_bytes",
    "measure_optimizer_state_bytes",
    "measure_parameter_memory",
    "measured_throughput",
    "profile_staged_callback",
    "project_communication_volumes",
    "project_throughput",
    "serialized_metadata_bytes",
    "tensor_storage_bytes",
    "validate_bounded_batch_sizes",
    "validate_profile_device",
]
