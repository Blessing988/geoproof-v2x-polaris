"""Backend-neutral process-group and rank-diagnostic utilities for M2E.

Aurora launches one PALS/MPI process per visible XPU tile and uses XCCL.
NVIDIA clusters launch one process per visible CUDA device and use NCCL.  CPU
tests use Gloo.  This module owns no scientific model or sampler policy; it
only validates topology, device placement, synchronization, and bounded
diagnostic identities.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import timedelta
import hashlib
import json
import math
import os
from pathlib import Path
import socket
import time
from typing import Any, Callable, Mapping, Sequence

import torch
from torch import distributed as dist
from torch import nn

from geoproof.exceptions import ContractValidationError


DISTRIBUTED_RUNTIME_VERSION = "0.1.0"
TOPOLOGY_POLICY_ID = "geoproof-m2e-contiguous-ranks-one-process-per-device-v1"
PARAMETER_SAMPLE_POLICY_ID = "geoproof-m2e-sorted-parameter-prefix-suffix-v1"
CANONICAL_JSON_COMPACT_SHA256_SCHEME = "canonical_json_compact_utf8_v1"
MAX_GATHER_JSON_BYTES = 1_048_576
# Aurora oneCCL has exhibited two distinct failures when arbitrary JSON bytes
# are transported as uint8: a ~63 KiB launch can exceed the tile work-item
# bound, and smaller chunks have arrived with silently corrupted bytes.  Keep
# the logical diagnostic bound unchanged, but transport authenticated byte
# streams through the signed-int64 dtype already used successfully by the
# length collective.  Every rank executes the same number and shape of
# collectives because the maximum authenticated-wire length is gathered first.
MAX_GATHER_JSON_CHUNK_BYTES = 32_768
GATHER_JSON_DIGEST_BYTES = hashlib.sha256().digest_size
GATHER_JSON_WIRE_LANE_BYTES = torch.tensor([], dtype=torch.int64).element_size()
GATHER_JSON_TRANSPORT_PROBE_BYTES = 2 * MAX_GATHER_JSON_CHUNK_BYTES + 257


def _env_int(names: Sequence[str], *, field: str) -> int:
    values = [(name, os.environ[name]) for name in names if name in os.environ]
    if not values:
        raise ContractValidationError(
            f"Distributed {field} is absent; checked {tuple(names)!r}"
        )
    parsed: list[tuple[str, int]] = []
    for name, raw in values:
        try:
            value = int(raw)
        except ValueError as error:
            raise ContractValidationError(
                f"Distributed {field} environment {name} is not an integer"
            ) from error
        parsed.append((name, value))
    if len({value for _, value in parsed}) != 1:
        raise ContractValidationError(
            f"Distributed {field} environment variables disagree: {parsed!r}"
        )
    return parsed[0][1]


def _canonical_bytes(value: object) -> bytes:
    try:
        return json.dumps(
            value,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        ).encode("utf-8")
    except (TypeError, ValueError) as error:
        raise ContractValidationError(
            "Distributed diagnostic is not finite canonical JSON"
        ) from error


def canonical_sha256(value: object) -> str:
    """Hash deterministic compact UTF-8 JSON without a trailing newline."""

    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


def _bytes_to_signed_int64_lanes(
    value: bytes, *, lane_count: int
) -> tuple[int, ...]:
    capacity = lane_count * GATHER_JSON_WIRE_LANE_BYTES
    if lane_count <= 0 or len(value) > capacity:
        raise ContractValidationError("Distributed diagnostic wire packing is invalid")
    padded = value + bytes(capacity - len(value))
    lanes: list[int] = []
    for offset in range(0, capacity, GATHER_JSON_WIRE_LANE_BYTES):
        unsigned = int.from_bytes(
            padded[offset : offset + GATHER_JSON_WIRE_LANE_BYTES],
            "little",
            signed=False,
        )
        lanes.append(unsigned if unsigned < (1 << 63) else unsigned - (1 << 64))
    return tuple(lanes)


def _signed_int64_lanes_to_bytes(
    values: Sequence[int], *, size: int
) -> bytes:
    capacity = len(values) * GATHER_JSON_WIRE_LANE_BYTES
    if size < 0 or size > capacity:
        raise ContractValidationError("Distributed diagnostic wire unpacking is invalid")
    decoded = bytearray()
    for signed in values:
        decoded.extend(
            (int(signed) & ((1 << 64) - 1)).to_bytes(
                GATHER_JSON_WIRE_LANE_BYTES,
                "little",
                signed=False,
            )
        )
    return bytes(decoded[:size])


@dataclass(frozen=True, slots=True)
class DistributedEnvironmentTopology:
    """Rank topology derived without constructing a process group or XPU state."""

    rank: int
    world_size: int
    local_rank: int
    local_world_size: int
    hostname: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class DistributedTopology:
    runtime_version: str
    topology_policy_id: str
    backend: str
    rank: int
    world_size: int
    local_rank: int
    local_world_size: int
    hostname: str
    device_type: str
    device_index: int | None
    device_name: str
    device_uuid: str | None
    ze_flat_device_hierarchy: str | None
    oneapi_device_selector: str | None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class DistributedRuntime:
    topology: DistributedTopology
    device: torch.device
    initialized_here: bool
    gathered_topology: tuple[Mapping[str, object], ...]

    def barrier(self) -> float:
        synchronize_device(self.device)
        started = time.perf_counter()
        dist.barrier()
        synchronize_device(self.device)
        return time.perf_counter() - started

    def close(self) -> None:
        if self.initialized_here and dist.is_initialized():
            dist.destroy_process_group()


def synchronize_device(device: torch.device) -> None:
    if device.type == "xpu":
        torch.xpu.synchronize(device)
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


def _accelerator_uuid(properties: object) -> str | None:
    value = getattr(properties, "uuid", None)
    return None if value is None else str(value)


def _local_world_size(*, world_size: int, hostname: str) -> int:
    declared: list[tuple[str, int]] = []
    for name in ("LOCAL_WORLD_SIZE", "GEOPROOF_LOCAL_WORLD_SIZE"):
        raw = os.environ.get(name)
        if raw is None:
            continue
        try:
            value = int(raw)
        except ValueError as error:
            raise ContractValidationError(f"{name} is not an integer") from error
        if value <= 0:
            raise ContractValidationError(f"{name} must be positive")
        declared.append((name, value))
    if declared:
        if len({value for _, value in declared}) != 1:
            raise ContractValidationError(
                f"Distributed local world-size environment variables disagree: {declared!r}"
            )
        value = declared[0][1]
        if value > world_size:
            raise ContractValidationError(
                "Distributed local world size is outside the process group"
            )
        return value
    # PALS does not publish LOCAL_WORLD_SIZE.  The PBS launcher supplies the
    # GeoProof-specific explicit bound so local-rank validation does not infer
    # node topology.
    if world_size == 1:
        return 1
    raise ContractValidationError(
        f"Local world size is absent on host {hostname!r}; launcher must declare it"
    )


def distributed_environment_topology(
    *, expected_world_size: int | None = None
) -> DistributedEnvironmentTopology:
    """Authenticate launcher topology before any XPU/XCCL operation."""

    rank = _env_int(("RANK", "PALS_RANKID", "PMI_RANK"), field="rank")
    world_size = _env_int(
        ("WORLD_SIZE", "PALS_SIZE", "PMI_SIZE"), field="world size"
    )
    local_rank = _env_int(
        ("LOCAL_RANK", "PALS_LOCAL_RANKID", "MPI_LOCALRANKID"),
        field="local rank",
    )
    if expected_world_size is not None and world_size != expected_world_size:
        raise ContractValidationError(
            f"Expected world size {expected_world_size}, got {world_size}"
        )
    if world_size <= 0 or rank not in range(world_size) or local_rank < 0:
        raise ContractValidationError("Distributed rank topology is out of range")
    hostname = socket.gethostname().split(".", 1)[0]
    local_world_size = _local_world_size(
        world_size=world_size,
        hostname=hostname,
    )
    if local_rank >= local_world_size:
        raise ContractValidationError(
            "Distributed local rank exceeds local world size"
        )
    return DistributedEnvironmentTopology(
        rank=rank,
        world_size=world_size,
        local_rank=local_rank,
        local_world_size=local_world_size,
        hostname=hostname,
    )


def all_gather_canonical_json(
    value: Mapping[str, object], *, device: torch.device
) -> tuple[Mapping[str, object], ...]:
    """Gather authenticated bounded JSON without backend object collectives.

    The wire prefix is the full SHA-256 of the canonical payload.  Payload and
    digest bytes are packed into signed int64 lanes, gathered in bounded
    chunks, reconstructed exactly, and authenticated before JSON decoding.
    Explicit device synchronization makes both the collective completion and
    the following device-to-host read unambiguous on XCCL.
    """

    if not dist.is_initialized():
        raise ContractValidationError("Process group is not initialized")
    payload = _canonical_bytes(value)
    if len(payload) > MAX_GATHER_JSON_BYTES:
        raise ContractValidationError("Distributed diagnostic JSON exceeds the bound")
    wire = hashlib.sha256(payload).digest() + payload
    world_size = dist.get_world_size()
    length = torch.tensor([len(wire)], dtype=torch.int64, device=device)
    lengths = [torch.zeros_like(length) for _ in range(world_size)]
    synchronize_device(device)
    dist.all_gather(lengths, length)
    synchronize_device(device)
    sizes = [int(item.detach().cpu().item()) for item in lengths]
    maximum_wire_bytes = MAX_GATHER_JSON_BYTES + GATHER_JSON_DIGEST_BYTES
    lengths_are_valid = not any(
        size < GATHER_JSON_DIGEST_BYTES or size > maximum_wire_bytes
        for size in sizes
    )
    maximum = max(sizes, default=0)
    maximum_bounds = torch.tensor(
        [maximum, -maximum, 0 if lengths_are_valid else 1],
        dtype=torch.int64,
        device=device,
    )
    synchronize_device(device)
    dist.all_reduce(maximum_bounds, op=dist.ReduceOp.MAX)
    synchronize_device(device)
    global_maximum, negative_global_minimum, any_invalid_length = (
        int(item) for item in maximum_bounds.detach().cpu().tolist()
    )
    maxima_agree = global_maximum == -negative_global_minimum
    if any_invalid_length or not maxima_agree:
        raise ContractValidationError("Gathered diagnostic length is invalid")
    maximum = global_maximum
    gathered_wires = [bytearray() for _ in range(world_size)]
    for offset in range(0, maximum, MAX_GATHER_JSON_CHUNK_BYTES):
        byte_count = min(MAX_GATHER_JSON_CHUNK_BYTES, maximum - offset)
        lane_count = (
            byte_count + GATHER_JSON_WIRE_LANE_BYTES - 1
        ) // GATHER_JSON_WIRE_LANE_BYTES
        source = torch.tensor(
            _bytes_to_signed_int64_lanes(
                wire[offset : offset + byte_count],
                lane_count=lane_count,
            ),
            dtype=torch.int64,
            device=device,
        )
        gathered = [torch.zeros_like(source) for _ in range(world_size)]
        synchronize_device(device)
        dist.all_gather(gathered, source)
        synchronize_device(device)
        for rank, (tensor, size) in enumerate(zip(gathered, sizes, strict=True)):
            rank_size = max(0, min(size - offset, byte_count))
            if not rank_size:
                continue
            gathered_wires[rank].extend(
                _signed_int64_lanes_to_bytes(
                    tensor.detach().cpu().tolist(),
                    size=rank_size,
                )
            )
    result: list[Mapping[str, object]] = []
    local_error: str | None = None
    for gathered_wire, size in zip(gathered_wires, sizes, strict=True):
        if len(gathered_wire) != size:
            local_error = "Gathered distributed diagnostic size is inconsistent"
            break
        claimed_digest = bytes(gathered_wire[:GATHER_JSON_DIGEST_BYTES])
        gathered_payload = bytes(gathered_wire[GATHER_JSON_DIGEST_BYTES:])
        if hashlib.sha256(gathered_payload).digest() != claimed_digest:
            local_error = "Gathered distributed diagnostic digest differs"
            break
        try:
            decoded = json.loads(gathered_payload)
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            local_error = (
                "Gathered distributed diagnostic is invalid JSON: "
                f"{type(error).__name__}"
            )
            break
        if not isinstance(decoded, Mapping):
            local_error = "Gathered distributed diagnostic must be a mapping"
            break
        try:
            canonical_decoded = _canonical_bytes(decoded)
        except ContractValidationError:
            local_error = "Gathered distributed diagnostic is not canonical JSON"
            break
        if canonical_decoded != gathered_payload:
            local_error = "Gathered distributed diagnostic is not canonical JSON"
            break
        result.append(decoded)
    local_success = torch.tensor(
        [0 if local_error is not None else 1],
        dtype=torch.int64,
        device=device,
    )
    synchronize_device(device)
    dist.all_reduce(local_success, op=dist.ReduceOp.MIN)
    synchronize_device(device)
    if int(local_success.detach().cpu().item()) != 1:
        raise ContractValidationError(
            local_error
            or "Gathered distributed diagnostic validation failed on another rank"
        )
    return tuple(result)


def _validate_large_json_collective_transport(
    *, rank: int, world_size: int, device: torch.device
) -> None:
    """Exercise multi-chunk authenticated transport before expensive XPU work."""

    token = f"rank-{rank:06d}|"
    value_size = GATHER_JSON_TRANSPORT_PROBE_BYTES + rank
    probe_value = (token * ((value_size + len(token) - 1) // len(token)))[
        :value_size
    ]
    gathered = all_gather_canonical_json(
        {"rank": rank, "transport_probe": probe_value},
        device=device,
    )
    if len(gathered) != world_size:
        raise ContractValidationError(
            "Distributed JSON transport preflight rank count differs"
        )
    for gathered_rank, row in enumerate(gathered):
        expected_token = f"rank-{gathered_rank:06d}|"
        expected_size = GATHER_JSON_TRANSPORT_PROBE_BYTES + gathered_rank
        expected_value = (
            expected_token
            * ((expected_size + len(expected_token) - 1) // len(expected_token))
        )[:expected_size]
        if dict(row) != {
            "rank": gathered_rank,
            "transport_probe": expected_value,
        }:
            raise ContractValidationError(
                "Distributed JSON transport preflight content differs"
            )


def _validate_gathered_topology(
    rows: Sequence[Mapping[str, object]], *, expected_world_size: int
) -> None:
    if len(rows) != expected_world_size:
        raise ContractValidationError("Distributed topology gather is incomplete")
    ranks = sorted(int(row["rank"]) for row in rows)
    if ranks != list(range(expected_world_size)):
        raise ContractValidationError("Distributed global ranks are not contiguous")
    for field in (
        "runtime_version",
        "topology_policy_id",
        "backend",
        "device_type",
    ):
        if len({str(row[field]) for row in rows}) != 1:
            raise ContractValidationError(
                f"Distributed topology ranks disagree on {field}"
            )
    if str(rows[0]["device_type"]) == "xpu":
        if {row.get("ze_flat_device_hierarchy") for row in rows} != {"FLAT"}:
            raise ContractValidationError(
                "XCCL ranks require consistent ZE_FLAT_DEVICE_HIERARCHY=FLAT"
            )
        if {row.get("oneapi_device_selector") for row in rows} != {
            "level_zero:gpu"
        }:
            raise ContractValidationError(
                "XCCL ranks require consistent ONEAPI_DEVICE_SELECTOR=level_zero:gpu"
            )
    by_host: dict[str, list[Mapping[str, object]]] = {}
    for row in rows:
        by_host.setdefault(str(row["hostname"]), []).append(row)
    for hostname, local_rows in by_host.items():
        local_ranks = sorted(int(row["local_rank"]) for row in local_rows)
        declared = {int(row["local_world_size"]) for row in local_rows}
        if len(declared) != 1 or local_ranks != list(range(len(local_rows))):
            raise ContractValidationError(
                f"Distributed local ranks are invalid on host {hostname!r}"
            )
        declared_size = next(iter(declared))
        if declared_size != len(local_rows):
            raise ContractValidationError(
                f"Distributed local world size disagrees on host {hostname!r}"
            )
        devices = [
            (row.get("device_index"), row.get("device_uuid")) for row in local_rows
        ]
        device_type = str(local_rows[0]["device_type"])
        if device_type in {"xpu", "cuda"} and len(set(devices)) != len(devices):
            raise ContractValidationError(
                f"Multiple ranks share one {device_type.upper()} identity on host {hostname!r}"
            )


def prepare_distributed_runtime(
    *,
    backend: str,
    device_type: str,
    expected_world_size: int | None = None,
) -> tuple[DistributedTopology, torch.device]:
    """Bind one rank to its device without creating a process group.

    Resume bootstrap can take many minutes of rank-local filesystem and model
    work.  Keeping XCCL alive during that skew is unsafe on Aurora because
    oneCCL owns background MPI requests that are subject to the global MPI
    progress timeout.  This helper deliberately performs every deterministic
    environment and device check needed to build the eventual runtime while
    leaving ``torch.distributed`` uninitialized.
    """

    supported_pairs = {
        ("gloo", "cpu"),
        ("xccl", "xpu"),
        ("nccl", "cuda"),
    }
    if (backend, device_type) not in supported_pairs:
        raise ContractValidationError("Distributed backend/device pairing is invalid")
    if device_type == "xpu":
        if os.environ.get("ZE_FLAT_DEVICE_HIERARCHY") != "FLAT":
            raise ContractValidationError(
                "XCCL/XPU requires ZE_FLAT_DEVICE_HIERARCHY=FLAT"
            )
        if os.environ.get("ONEAPI_DEVICE_SELECTOR") != "level_zero:gpu":
            raise ContractValidationError(
                "XCCL/XPU requires ONEAPI_DEVICE_SELECTOR=level_zero:gpu"
            )
    environment = distributed_environment_topology(
        expected_world_size=expected_world_size
    )
    if device_type == "xpu":
        if not torch.xpu.is_available():
            raise ContractValidationError("XCCL runtime requires an available XPU")
        if torch.xpu.device_count() < environment.local_world_size:
            raise ContractValidationError(
                "Visible XPU count is smaller than the declared local world size"
            )
        torch.xpu.set_device(environment.local_rank)
        device = torch.device("xpu", environment.local_rank)
        properties = torch.xpu.get_device_properties(environment.local_rank)
        device_name = str(
            getattr(properties, "name", torch.xpu.get_device_name(device))
        )
        device_uuid = _accelerator_uuid(properties)
        device_index: int | None = environment.local_rank
    elif device_type == "cuda":
        if not torch.cuda.is_available():
            raise ContractValidationError("NCCL runtime requires an available CUDA device")
        if torch.cuda.device_count() < environment.local_world_size:
            raise ContractValidationError(
                "Visible CUDA device count is smaller than the declared local world size"
            )
        torch.cuda.set_device(environment.local_rank)
        device = torch.device("cuda", environment.local_rank)
        properties = torch.cuda.get_device_properties(environment.local_rank)
        device_name = str(
            getattr(properties, "name", torch.cuda.get_device_name(device))
        )
        device_uuid = _accelerator_uuid(properties)
        device_index: int | None = environment.local_rank
    else:
        device = torch.device("cpu")
        device_name = "CPU"
        device_uuid = None
        device_index = None
    return (
        DistributedTopology(
            runtime_version=DISTRIBUTED_RUNTIME_VERSION,
            topology_policy_id=TOPOLOGY_POLICY_ID,
            backend=backend,
            rank=environment.rank,
            world_size=environment.world_size,
            local_rank=environment.local_rank,
            local_world_size=environment.local_world_size,
            hostname=environment.hostname,
            device_type=device_type,
            device_index=device_index,
            device_name=device_name,
            device_uuid=device_uuid,
            ze_flat_device_hierarchy=os.environ.get(
                "ZE_FLAT_DEVICE_HIERARCHY"
            ),
            oneapi_device_selector=os.environ.get("ONEAPI_DEVICE_SELECTOR"),
        ),
        device,
    )


def initialize_distributed_runtime(
    *,
    backend: str,
    device_type: str,
    expected_world_size: int | None = None,
    timeout_seconds: float | None = None,
    phase_observer: Callable[[Mapping[str, object]], None] | None = None,
) -> DistributedRuntime:
    """Initialize and fail-close the exact PALS/torch distributed topology."""

    if timeout_seconds is not None and (
        not math.isfinite(timeout_seconds) or timeout_seconds <= 0.0
    ):
        raise ContractValidationError(
            "Distributed process-group timeout must be finite and positive"
        )

    topology, device = prepare_distributed_runtime(
        backend=backend,
        device_type=device_type,
        expected_world_size=expected_world_size,
    )
    rank = topology.rank
    world_size = topology.world_size
    local_rank = topology.local_rank
    hostname = topology.hostname

    def _observe_phase(
        phase: str,
        event: str,
        *,
        duration_seconds: float | None = None,
        error: BaseException | None = None,
    ) -> None:
        if phase_observer is None:
            return
        payload: dict[str, object] = {
            "phase": phase,
            "event": event,
            "rank": rank,
            "local_rank": local_rank,
            "hostname": hostname,
            "unix_time_ns": time.time_ns(),
        }
        if duration_seconds is not None:
            payload["duration_seconds"] = duration_seconds
        if error is not None:
            payload["error_type"] = type(error).__name__
            payload["error"] = str(error)
        phase_observer(payload)

    def _run_phase(phase: str, callback: Callable[[], Any]) -> Any:
        _observe_phase(phase, "start")
        started = time.perf_counter()
        try:
            result = callback()
        except BaseException as error:
            _observe_phase(
                phase,
                "error",
                duration_seconds=time.perf_counter() - started,
                error=error,
            )
            raise
        _observe_phase(
            phase,
            "complete",
            duration_seconds=time.perf_counter() - started,
        )
        return result

    initialized_here = False
    if not dist.is_initialized():
        if not dist.is_available() or not dist.is_backend_available(backend):
            raise ContractValidationError(
                f"PyTorch distributed backend {backend!r} is unavailable"
            )
        initialization: dict[str, Any] = {
            "backend": backend,
            "init_method": "env://",
            "rank": rank,
            "world_size": world_size,
        }
        if timeout_seconds is not None:
            initialization["timeout"] = timedelta(seconds=timeout_seconds)
        if device.type in {"xpu", "cuda"}:
            # Bind communicator creation to the already-selected tile.  This
            # makes accelerator communicator initialization eager and removes
            # barrier's ambiguous device selection path.
            initialization["device_id"] = device
        _run_phase(
            "process_group_initialization",
            lambda: dist.init_process_group(**initialization),
        )
        initialized_here = True
    else:
        observed_backend = str(dist.get_backend()).lower().rsplit(".", 1)[-1]
        if observed_backend != backend:
            raise ContractValidationError(
                "Existing process group backend disagrees with the requested backend"
            )
        if dist.get_rank() != rank or dist.get_world_size() != world_size:
            raise ContractValidationError("Existing process group topology disagrees")

    try:
        gathered = _run_phase(
            "topology_collective",
            lambda: all_gather_canonical_json(topology.to_dict(), device=device),
        )
        _run_phase(
            "topology_validation",
            lambda: _validate_gathered_topology(
                gathered,
                expected_world_size=world_size,
            ),
        )
        if device.type == "xpu":
            _run_phase(
                "large_json_transport_collective",
                lambda: _validate_large_json_collective_transport(
                    rank=rank,
                    world_size=world_size,
                    device=device,
                ),
            )
        _run_phase("initialization_barrier", dist.barrier)
    except Exception:
        if initialized_here and dist.is_initialized():
            dist.destroy_process_group()
        raise
    return DistributedRuntime(
        topology=topology,
        device=device,
        initialized_here=initialized_here,
        gathered_topology=gathered,
    )


def _tensor_bytes(tensor: torch.Tensor) -> bytes:
    raw = tensor.detach().contiguous().view(torch.uint8).cpu()
    return raw.numpy().tobytes()


def sampled_tensor_digest(
    named_tensors: Sequence[tuple[str, torch.Tensor]], *, values_per_tensor: int = 64
) -> Mapping[str, object]:
    """Digest deterministic prefix/suffix samples without serializing full models."""

    if values_per_tensor <= 0:
        raise ContractValidationError("Tensor digest sample size must be positive")
    records: list[dict[str, object]] = []
    aggregate = hashlib.sha256()
    for name, tensor in sorted(named_tensors, key=lambda item: item[0]):
        if not name or not isinstance(tensor, torch.Tensor):
            raise ContractValidationError("Named tensor digest input is invalid")
        flat = tensor.detach().reshape(-1)
        count = min(values_per_tensor, flat.numel())
        if count == 0:
            sample = flat
        elif flat.numel() <= count:
            sample = flat
        else:
            prefix = count // 2
            suffix = count - prefix
            sample = torch.cat((flat[:prefix], flat[-suffix:]))
        payload = _tensor_bytes(sample)
        record = {
            "name": name,
            "shape": list(tensor.shape),
            "dtype": str(tensor.dtype),
            "sampled_value_count": int(sample.numel()),
            "sample_sha256": hashlib.sha256(payload).hexdigest(),
        }
        encoded = _canonical_bytes(record)
        aggregate.update(len(encoded).to_bytes(8, "big"))
        aggregate.update(encoded)
        records.append(record)
    return {
        "policy_id": PARAMETER_SAMPLE_POLICY_ID,
        "values_per_tensor_maximum": values_per_tensor,
        "tensor_count": len(records),
        "digest": aggregate.hexdigest(),
        "records": records,
    }


def sampled_parameter_digest(
    module: nn.Module, *, values_per_tensor: int = 64
) -> Mapping[str, object]:
    return sampled_tensor_digest(
        tuple(module.named_parameters()), values_per_tensor=values_per_tensor
    )


def sampled_gradient_digest(
    module: nn.Module, *, values_per_tensor: int = 64
) -> Mapping[str, object]:
    gradients = tuple(
        (name, parameter.grad)
        for name, parameter in module.named_parameters()
        if parameter.grad is not None
    )
    return sampled_tensor_digest(gradients, values_per_tensor=values_per_tensor)


def assert_rank_digest_consensus(
    digest: str, *, label: str, device: torch.device
) -> tuple[str, ...]:
    if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
        raise ContractValidationError(f"{label} is not a lowercase SHA-256")
    rows = all_gather_canonical_json(
        {"rank": dist.get_rank(), "label": label, "digest": digest}, device=device
    )
    values = tuple(str(row["digest"]) for row in rows)
    if len(set(values)) != 1:
        raise ContractValidationError(f"Rank {label} digests diverged")
    return values


def ddp_logging_data(module: nn.Module) -> Mapping[str, object]:
    getter = getattr(module, "_get_ddp_logging_data", None)
    if getter is None:
        return {"available": False}
    value = getter()
    if not isinstance(value, Mapping):
        raise ContractValidationError("DDP logging data has an invalid type")
    allowed = (str, int, float, bool)
    return {
        "available": True,
        "values": {
            str(key): item
            for key, item in value.items()
            if item is None or isinstance(item, allowed)
        },
    }


def repository_file_identity(path: str | Path) -> Mapping[str, object]:
    source = Path(path)
    digest = hashlib.sha256()
    size = 0
    with source.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
            size += len(block)
    return {
        "path": source.as_posix(),
        "size_bytes": size,
        "sha256": digest.hexdigest(),
        "sha256_scheme": "sha256_raw_checkout_file_bytes_v1",
    }


__all__ = [
    "CANONICAL_JSON_COMPACT_SHA256_SCHEME",
    "DISTRIBUTED_RUNTIME_VERSION",
    "DistributedEnvironmentTopology",
    "DistributedRuntime",
    "DistributedTopology",
    "PARAMETER_SAMPLE_POLICY_ID",
    "TOPOLOGY_POLICY_ID",
    "all_gather_canonical_json",
    "assert_rank_digest_consensus",
    "canonical_sha256",
    "ddp_logging_data",
    "distributed_environment_topology",
    "initialize_distributed_runtime",
    "prepare_distributed_runtime",
    "repository_file_identity",
    "sampled_gradient_digest",
    "sampled_parameter_digest",
    "sampled_tensor_digest",
    "synchronize_device",
]
