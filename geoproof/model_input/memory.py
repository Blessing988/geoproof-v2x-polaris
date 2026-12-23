"""Deterministic tensor and evidence-table memory accounting."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields, is_dataclass
from typing import Any

import torch

from geoproof.contracts.serialization import canonical_json_bytes
from geoproof.model_input.types import CooperativeBatch, GeoProofBatch, TrajectoryBatch


@dataclass(frozen=True, slots=True)
class MemoryAccounting:
    camera_tensor_bytes: int
    lidar_tensor_bytes: int
    transform_and_mask_bytes: int
    annotation_bytes: int
    trajectory_bytes: int
    map_bytes: int
    provenance_and_index_overhead_bytes: int
    total_tensor_bytes: int


def tensor_bytes(value: Any) -> int:
    if isinstance(value, torch.Tensor):
        return value.nelement() * value.element_size()
    if is_dataclass(value) and not isinstance(value, type):
        return sum(tensor_bytes(getattr(value, item.name)) for item in fields(value))
    if isinstance(value, (tuple, list)):
        return sum(tensor_bytes(item) for item in value)
    if isinstance(value, dict):
        return sum(tensor_bytes(item) for item in value.values())
    return 0


def account_batch_memory(batch: GeoProofBatch) -> MemoryAccounting:
    total = tensor_bytes(batch)
    if isinstance(batch, CooperativeBatch):
        camera = tensor_bytes(batch.cameras.images)
        lidar = tensor_bytes(batch.lidars)
        transforms = (
            tensor_bytes(batch.transforms)
            + tensor_bytes(batch.temporal)
            + tensor_bytes(batch.agents)
        )
        annotations = tensor_bytes(batch.objects) + tensor_bytes(batch.signals)
        trajectory = 0
        maps = tensor_bytes(batch.maps)
        evidence = (
            len(canonical_json_bytes(batch.provenance))
            + len(canonical_json_bytes(batch.ontology))
            + len(canonical_json_bytes(batch.observations))
            + len(canonical_json_bytes(batch.cameras.records))
            + len(canonical_json_bytes(batch.lidars.records))
            + len(canonical_json_bytes(batch.identity))
            + len(canonical_json_bytes(batch.coordinate_frames))
        )
    elif isinstance(batch, TrajectoryBatch):
        camera = 0
        lidar = 0
        transforms = 0
        annotations = tensor_bytes(batch.signals)
        trajectory = tensor_bytes(batch.trajectories)
        maps = tensor_bytes(batch.maps)
        evidence = (
            len(canonical_json_bytes(batch.provenance))
            + len(canonical_json_bytes(batch.ontology))
            + len(canonical_json_bytes(batch.identity))
            + len(canonical_json_bytes(batch.trajectories.tracks))
            + len(canonical_json_bytes(batch.coordinate_frames))
        )
    else:  # pragma: no cover - guarded by the public union
        raise TypeError(type(batch).__name__)
    return MemoryAccounting(
        camera_tensor_bytes=camera,
        lidar_tensor_bytes=lidar,
        transform_and_mask_bytes=transforms,
        annotation_bytes=annotations,
        trajectory_bytes=trajectory,
        map_bytes=maps,
        provenance_and_index_overhead_bytes=evidence,
        total_tensor_bytes=total,
    )


__all__ = ["MemoryAccounting", "account_batch_memory", "tensor_bytes"]
