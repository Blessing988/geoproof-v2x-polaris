"""Target-free compatibility view at the neural/inference boundary."""

from __future__ import annotations

from dataclasses import replace

import torch

from geoproof.exceptions import ContractValidationError
from geoproof.model_input.identity import stable_digest
from geoproof.model_input.types import (
    CooperativeBatch,
    CoordinateFrameTable,
    GeoProofBatch,
    ObjectTensors,
    ProvenanceTable,
)


def _target_free_provenance(batch: CooperativeBatch) -> tuple[
    ProvenanceTable,
    dict[int, int],
]:
    """Compact only provenance reachable from inference-side records."""

    routed = (
        *(record.provenance_index for record in batch.observations),
        *(record.provenance_index for record in batch.maps.records),
        *(record.provenance_index for record in batch.signals.records),
    )
    if any(type(index) is not int for index in routed):
        raise ContractValidationError(
            "Inference record provenance index must be an integer"
        )
    referenced = set(routed)
    if any(index < 0 or index >= len(batch.provenance.records) for index in referenced):
        raise ContractValidationError(
            "Inference record has an invalid provenance route"
        )
    ordered = tuple(sorted(referenced))
    old_to_new = {old: new for new, old in enumerate(ordered)}
    records = tuple(batch.provenance.records[index] for index in ordered)
    return (
        ProvenanceTable(
            table_uid=f"geoproof-provenance-v1:{stable_digest(records)}",
            records=records,
        ),
        old_to_new,
    )


def _inference_signal_frame_ids(batch: CooperativeBatch) -> tuple[str, ...]:
    """Resolve signal frames without repairing malformed inference routes."""

    indices = batch.signals.coordinate_frame_index
    signal_count = len(batch.signals.records)
    if indices.dtype != torch.int64:
        raise ContractValidationError(
            "Signal coordinate-frame index must be int64"
        )
    if indices.shape != (signal_count,):
        raise ContractValidationError(
            f"Signal coordinate-frame index must have shape [{signal_count}]"
        )
    if indices.numel() and not bool(
        (
            (indices >= 0)
            & (indices < len(batch.coordinate_frames.frame_ids))
        ).all().item()
    ):
        raise ContractValidationError(
            "Signal coordinate-frame index is out of range"
        )
    return tuple(
        batch.coordinate_frames.resolve(index)
        for index in indices.detach().cpu().tolist()
    )


def target_free_inference_view(batch: GeoProofBatch) -> GeoProofBatch:
    """Return the batch view that M2A/M2B/M2C are allowed to consume.

    Physical object rows are supervision-only.  Model Input v1.0.2 adds their
    exact source-frame route for loss-side geometry, but that addition must not
    widen the frozen v1.0.1 neural input.  The compatibility view therefore
    removes the complete object table and its target-derived observed ontology
    mappings while retaining observed sensors, maps, signals, transforms, and
    their provenance exactly.  The fixed model ontology policy and entries are
    retained; trajectory-native ontology mappings are inference state and are
    not projected away.

    Constructing canonical empty tensors instead of slicing target tensors is
    deliberate: malformed target shapes, devices, routes, or values are not
    inspected before the supervision boundary.  Full target validation remains
    mandatory when the sidecar is built.
    """

    if not isinstance(batch, CooperativeBatch):
        return batch
    device = batch.temporal.valid.device
    # Model Input v1.0.1 interned only authoritative signal frames for a
    # cooperative batch.  v1.0.2 widened the shared table so the loss-side
    # object route (and map provenance) could be represented exactly.  Rebuild
    # the historical neural surface instead of allowing target-only frame IDs
    # or their sort order to become an accidental model input.
    signal_frame_ids = _inference_signal_frame_ids(batch)
    coordinate_frames = CoordinateFrameTable.from_frame_ids(signal_frame_ids)
    signal_frame_index = coordinate_frames.index_by_frame_id()
    remapped_signal_indices = torch.tensor(
        [signal_frame_index[frame_id] for frame_id in signal_frame_ids],
        dtype=torch.int64,
        device=batch.signals.coordinate_frame_index.device,
    )
    provenance, provenance_index = _target_free_provenance(batch)
    objects = ObjectTensors(
        boxes_center_size_quaternion=torch.empty(
            (0, 10), dtype=torch.float32, device=device
        ),
        valid=torch.empty((0,), dtype=torch.bool, device=device),
        index=torch.empty((0, 4), dtype=torch.int64, device=device),
        coordinate_frame_index=torch.empty(
            (0,), dtype=torch.int64, device=device
        ),
        model_class_id=torch.empty((0,), dtype=torch.int64, device=device),
        class_mapping_index=torch.empty((0,), dtype=torch.int64, device=device),
        track_index=torch.empty((0,), dtype=torch.int64, device=device),
        track_valid=torch.empty((0,), dtype=torch.bool, device=device),
        supervision_origin=torch.empty((0,), dtype=torch.int8, device=device),
        provenance_index=torch.empty((0,), dtype=torch.int64, device=device),
        canonical_uid_table=(),
        tracks=(),
    )
    return replace(
        batch,
        coordinate_frames=coordinate_frames,
        signals=replace(
            batch.signals,
            coordinate_frame_index=remapped_signal_indices,
            records=tuple(
                replace(
                    record,
                    provenance_index=provenance_index[record.provenance_index],
                )
                for record in batch.signals.records
            ),
        ),
        maps=replace(
            batch.maps,
            records=tuple(
                replace(
                    record,
                    provenance_index=provenance_index[record.provenance_index],
                )
                for record in batch.maps.records
            ),
        ),
        observations=tuple(
            replace(
                record,
                provenance_index=provenance_index[record.provenance_index],
            )
            for record in batch.observations
        ),
        objects=objects,
        provenance=provenance,
        ontology=replace(batch.ontology, observed_mappings=()),
    )


__all__ = ["target_free_inference_view"]
