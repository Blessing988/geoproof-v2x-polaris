"""Frame/time alignment from frozen M2B evidence into ledger coordinates."""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Callable

import torch

from geoproof.composed_evidence.types import (
    AgentEvidenceSet,
    ComposedEvidenceSet,
    ComposedGeometryKindCode,
    ComposedUncertaintyKindCode,
    ContextEvidenceRootRecord,
    EvidenceTimeKindCode,
    TrackEvidenceRootRecord,
    TrajectoryEvidenceRootRecord,
    TrajectoryEvidenceSet,
)
from geoproof.composed_evidence.validation import (
    validate_agent_evidence_set,
    validate_trajectory_evidence_set,
)
from geoproof.exceptions import ContractValidationError
from geoproof.model_input.identity import stable_digest
from geoproof.model_input.types import CooperativeBatch, TrajectoryBatch
from geoproof.world_ledger.types import (
    AlignedEvidenceSet,
    AlignedWorldUncertainty,
    EvidenceLineageRecord,
    EvidenceOriginCode,
    LeafSourceLineage,
    LedgerFrameTransform,
    LedgerSampleDescriptor,
    TypedWorldGeometry,
    WorldGeometryKindCode,
    WorldUncertaintyKindCode,
)


@dataclass(frozen=True, slots=True)
class AlignedPhysicalEvidence:
    dynamic: tuple[AlignedEvidenceSet, ...]
    context: tuple[AlignedEvidenceSet, ...]


@dataclass(frozen=True, slots=True)
class AlignedTrajectoryEvidence:
    dynamic: tuple[AlignedEvidenceSet, ...]
    context: tuple[AlignedEvidenceSet, ...]
    scene_summary: tuple[AlignedEvidenceSet, ...]


def select_aligned_evidence(
    evidence: AlignedEvidenceSet, indices: list[int] | tuple[int, ...] | torch.Tensor
) -> AlignedEvidenceSet:
    """Packed structural subset preserving stable lineage and frame tables."""

    if isinstance(indices, torch.Tensor):
        index = indices.to(device=evidence.embeddings.device, dtype=torch.int64)
    else:
        index = torch.tensor(
            tuple(indices), dtype=torch.int64, device=evidence.embeddings.device
        )
    geometry_names = ("kind", "parameters", "parameter_valid", "frame_index")
    original = replace(
        evidence.original_geometry,
        **{
            name: getattr(evidence.original_geometry, name)[index]
            for name in geometry_names
        },
    )
    ledger = replace(
        evidence.ledger_geometry,
        **{
            name: getattr(evidence.ledger_geometry, name)[index]
            for name in geometry_names
        },
    )
    uncertainty_names = (
        "kind",
        "source_physical_known",
        "original_source_parameters",
        "original_source_parameter_valid",
        "ledger_source_parameters",
        "ledger_source_parameter_valid",
        "original_learned_parameters",
        "original_learned_parameter_valid",
        "ledger_learned_parameters",
        "ledger_learned_parameter_valid",
        "alignment_covariance_known",
        "alignment_covariance",
    )
    uncertainty = replace(
        evidence.uncertainty,
        **{
            name: getattr(evidence.uncertainty, name)[index]
            for name in uncertainty_names
        },
    )
    vector_names = (
        "embeddings",
        "semantic",
        "evidence_strength",
        "agreement_score",
        "conflict_score",
        "source_modality_mask",
        "source_agent_index",
        "source_agent_valid",
        "source_time_kind",
        "source_time_index",
        "source_time_seconds",
        "source_time_valid",
        "ledger_time_seconds",
        "ledger_time_valid",
        "signed_time_offset_seconds",
        "precise_offset_valid",
        "evidence_age_steps",
        "transform_valid",
    )
    return replace(
        evidence,
        **{name: getattr(evidence, name)[index] for name in vector_names},
        original_geometry=original,
        ledger_geometry=ledger,
        uncertainty=uncertainty,
        lineage=tuple(evidence.lineage[value] for value in index.tolist()),
    )


def _world_geometry_kind(kind: int) -> WorldGeometryKindCode:
    return {
        int(ComposedGeometryKindCode.CAMERA_FRUSTUM): WorldGeometryKindCode.CAMERA_FRUSTUM,
        int(ComposedGeometryKindCode.CARTESIAN_REGION): WorldGeometryKindCode.CARTESIAN_REGION,
        int(ComposedGeometryKindCode.TRAJECTORY_POINT_STATE): WorldGeometryKindCode.TRAJECTORY_POINT_STATE,
        int(ComposedGeometryKindCode.MAP_SPATIAL_REGION): WorldGeometryKindCode.MAP_SPATIAL_REGION,
        int(ComposedGeometryKindCode.SIGNAL_POINT): WorldGeometryKindCode.SIGNAL_POINT,
        int(ComposedGeometryKindCode.REFERENCE_ONLY_CONTEXT): WorldGeometryKindCode.REFERENCE_ONLY_CONTEXT,
    }.get(kind, WorldGeometryKindCode.NONMETRIC_UNRESOLVED)


def _world_uncertainty_kind(kind: int) -> WorldUncertaintyKindCode:
    return {
        int(ComposedUncertaintyKindCode.CAMERA_RAY_DEPTH): WorldUncertaintyKindCode.CAMERA_RAY_DEPTH,
        int(ComposedUncertaintyKindCode.CARTESIAN_GAUSSIAN_3D): WorldUncertaintyKindCode.CARTESIAN_MODEL_COVARIANCE,
        int(ComposedUncertaintyKindCode.TRAJECTORY_STATE_2P5D): WorldUncertaintyKindCode.TRAJECTORY_STATE_2P5D,
    }.get(kind, WorldUncertaintyKindCode.NONMETRIC)


def _route_lookup(
    descriptor: LedgerSampleDescriptor,
) -> dict[tuple[int, str], LedgerFrameTransform]:
    return {(item.time_index, item.source_frame_id): item for item in descriptor.transforms}


def _matrix(record: LedgerFrameTransform, *, device: torch.device) -> torch.Tensor:
    return torch.tensor(record.transform_4x4, dtype=torch.float64, device=device)


def _transform_geometry_row(
    kind: WorldGeometryKindCode,
    parameters: torch.Tensor,
    valid: torch.Tensor,
    transform: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, bool]:
    """Transform typed geometry without manufacturing unavailable dimensions."""

    output = parameters.clone()
    output_valid = valid.clone()
    rotation = transform[:3, :3]
    translation = transform[:3, 3]
    if kind is WorldGeometryKindCode.CAMERA_FRUSTUM:
        if not bool(valid[:6].all().item()):
            return output, output_valid, False
        output[:3] = rotation @ parameters[:3] + translation
        direction = rotation @ parameters[3:6]
        output[3:6] = direction / torch.linalg.vector_norm(direction).clamp_min(1.0e-12)
        return output, output_valid, True
    if kind in (
        WorldGeometryKindCode.CARTESIAN_REGION,
        WorldGeometryKindCode.MAP_SPATIAL_REGION,
    ):
        if not bool(valid[:3].all().item()):
            return output, output_valid, False
        output[:3] = rotation @ parameters[:3] + translation
        if bool(valid[6:12].all().item()):
            basis = parameters[6:12].reshape(3, 2)
            output[6:12] = (rotation @ basis).reshape(-1)
        return output, output_valid, True
    if kind in (
        WorldGeometryKindCode.TRAJECTORY_POINT_STATE,
        WorldGeometryKindCode.SIGNAL_POINT,
    ):
        if not bool(valid[:2].all().item()):
            return output, output_valid, False
        planar_safe = bool(
            (rotation[:2, 2].abs() <= 1.0e-9).all().item()
        )
        if not planar_safe and not bool(valid[2].item()):
            return output, output_valid, False
        source_xyz = parameters[:3].clone()
        source_xyz[~valid[:3]] = 0.0
        transformed = rotation @ source_xyz + translation
        output[:2] = transformed[:2]
        output_valid[:2] = True
        if bool(valid[2].item()):
            output[2] = transformed[2]
            output_valid[2] = True
        else:
            output[2] = 0.0
            output_valid[2] = False
        if kind is WorldGeometryKindCode.TRAJECTORY_POINT_STATE:
            planar_rotation = bool(
                (rotation[2, :2].abs() <= 1.0e-9).all().item()
                and abs(float(rotation[2, 2].item()) - 1.0) <= 1.0e-9
            )
            if bool(valid[3:5].all().item()) and planar_rotation:
                output[3:5] = rotation[:2, :2] @ parameters[3:5]
            elif bool(valid[3:5].any().item()):
                output[3:5] = 0.0
                output_valid[3:5] = False
            if bool(valid[5].item()) and planar_rotation:
                yaw = torch.atan2(rotation[1, 0], rotation[0, 0])
                output[5] = torch.atan2(
                    torch.sin(parameters[5] + yaw), torch.cos(parameters[5] + yaw)
                )
        return output, output_valid, True
    if kind is WorldGeometryKindCode.REFERENCE_ONLY_CONTEXT:
        return output, output_valid, False
    return output, output_valid, False


def _lower3(values: torch.Tensor) -> torch.Tensor:
    lower = values.new_zeros((3, 3), dtype=torch.float32)
    lower[0, 0] = values[0]
    lower[1, 0] = values[1]
    lower[1, 1] = values[2]
    lower[2, 0] = values[3]
    lower[2, 1] = values[4]
    lower[2, 2] = values[5]
    return lower


def _pack_lower3(lower: torch.Tensor) -> torch.Tensor:
    return torch.stack(
        (lower[0, 0], lower[1, 0], lower[1, 1], lower[2, 0], lower[2, 1], lower[2, 2])
    )


def _native_cholesky2(covariance: torch.Tensor) -> torch.Tensor:
    """Analytic 2x2 Cholesky using XPU-native scalar tensor operations.

    The caller constructs ``R L L^T R^T + epsilon I``, which is positive
    definite by construction.  A violated precondition therefore propagates
    non-finite values and is rejected by the batched world-state invariant,
    without a per-row host synchronization here.
    """

    first = covariance[0, 0]
    l00 = torch.sqrt(first)
    l10 = covariance[1, 0] / l00
    second = covariance[1, 1] - l10.square()
    lower = covariance.new_zeros((2, 2), dtype=torch.float32)
    lower[0, 0] = l00
    lower[1, 0] = l10
    lower[1, 1] = torch.sqrt(second)
    return lower


def _native_cholesky3(covariance: torch.Tensor) -> torch.Tensor:
    """Analytic 3x3 Cholesky without backend fallback or row-wise sync."""

    first = covariance[0, 0]
    l00 = torch.sqrt(first)
    l10 = covariance[1, 0] / l00
    l20 = covariance[2, 0] / l00
    second = covariance[1, 1] - l10.square()
    l11 = torch.sqrt(second)
    l21 = (covariance[2, 1] - l20 * l10) / l11
    third = covariance[2, 2] - l20.square() - l21.square()
    lower = covariance.new_zeros((3, 3), dtype=torch.float32)
    lower[0, 0] = l00
    lower[1, 0] = l10
    lower[1, 1] = l11
    lower[2, 0] = l20
    lower[2, 1] = l21
    lower[2, 2] = torch.sqrt(third)
    return lower


def _rotate_uncertainty_row(
    kind: WorldUncertaintyKindCode,
    values: torch.Tensor,
    valid: torch.Tensor,
    rotation: torch.Tensor,
    *,
    epsilon: float = 1.0e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    output = values.clone().to(dtype=torch.float32)
    output_valid = valid.clone()
    with torch.autocast(device_type=values.device.type, enabled=False):
        r32 = rotation.to(dtype=torch.float32)
        if kind is WorldUncertaintyKindCode.CARTESIAN_MODEL_COVARIANCE:
            if not bool(valid[:6].all().item()):
                return output, output_valid
            lower = _lower3(values[:6].to(dtype=torch.float32))
            covariance = lower @ lower.transpose(0, 1)
            rotated = r32 @ covariance @ r32.transpose(0, 1)
            eye = torch.eye(3, dtype=torch.float32, device=values.device)
            chol = _native_cholesky3(rotated + epsilon * eye)
            output[:6] = _pack_lower3(chol)
        elif kind is WorldUncertaintyKindCode.TRAJECTORY_STATE_2P5D:
            if bool(valid[:3].all().item()):
                lower = values.new_zeros((2, 2), dtype=torch.float32)
                lower[0, 0] = values[0]
                lower[1, 0] = values[1]
                lower[1, 1] = values[2]
                covariance = lower @ lower.transpose(0, 1)
                rotated = r32[:2, :2] @ covariance @ r32[:2, :2].transpose(0, 1)
                chol = _native_cholesky2(
                    rotated
                    + epsilon
                    * torch.eye(2, dtype=torch.float32, device=values.device)
                )
                output[:3] = torch.stack((chol[0, 0], chol[1, 0], chol[1, 1]))
    return output, output_valid


def _source_local_ordinal(tokens: object, token_index: int, source_index: int) -> int:
    source_vector = getattr(tokens, "source_index")
    return int((source_vector[: token_index + 1] == source_index).sum().item()) - 1


def _leaf_lineage(
    evidence: ComposedEvidenceSet,
    token_index: int,
    batch: CooperativeBatch | TrajectoryBatch,
) -> tuple[tuple[LeafSourceLineage, ...], tuple[tuple[object, ...], ...]]:
    start = int(evidence.support_offsets[token_index].item())
    end = int(evidence.support_offsets[token_index + 1].item())
    leaves: list[LeafSourceLineage] = []
    stable_keys: list[tuple[object, ...]] = []
    for edge in range(start, end):
        set_index = int(evidence.support_set_index[edge].item())
        upstream_token_index = int(evidence.support_token_index[edge].item())
        upstream = evidence.upstream_sets[set_index]
        source_index = int(upstream.source_index[upstream_token_index].item())
        source = upstream.sources[source_index]
        provenance = upstream.input_provenance.records[source.provenance_index]
        ordinal = _source_local_ordinal(upstream, upstream_token_index, source_index)
        native_state = None
        if int(source.modality) == 5:
            signal_index = source.source_record_index
            native_state = batch.signals.state_table[
                int(batch.signals.state_index[signal_index].item())
            ]
        leaves.append(
            LeafSourceLineage(
                upstream_set_name=evidence.upstream_set_names[set_index],
                m2a_token_uid=upstream.token_uid_table[upstream_token_index],
                canonical_source_uid=source.canonical_source_uid,
                canonical_root_uid=source.canonical_root_uid,
                modality_code=int(source.modality),
                provenance_table_uid=upstream.input_provenance.table_uid,
                canonical_uid=provenance.canonical_uid,
                dataset_id=provenance.dataset_id,
                split=provenance.split,
                time_identity=provenance.time_identity,
                time_seconds=provenance.time_seconds,
                agent_id=provenance.agent_id,
                sensor_id=provenance.sensor_id,
                native_state=native_state,
                raw_artifacts=provenance.raw_artifacts,
                source_ids=provenance.source_ids,
            )
        )
        stable_keys.append(
            (
                evidence.upstream_set_names[set_index],
                source.canonical_source_uid,
                ordinal,
                tuple(
                    upstream.support_element_index[
                        int(upstream.support_offsets[upstream_token_index].item()) :
                        int(upstream.support_offsets[upstream_token_index + 1].item())
                    ].tolist()
                ),
            )
        )
    paired = sorted(zip(stable_keys, leaves, strict=True), key=lambda item: item[0])
    return tuple(item[1] for item in paired), tuple(item[0] for item in paired)


def _empty_aligned(
    *,
    evidence: ComposedEvidenceSet,
    sample_index: int,
    descriptor: LedgerSampleDescriptor,
) -> AlignedEvidenceSet:
    device = evidence.embeddings.device
    empty = lambda shape, dtype: torch.empty(shape, dtype=dtype, device=device)  # noqa: E731
    geometry = TypedWorldGeometry(
        kind=empty((0,), torch.int8),
        parameters=empty((0, evidence.geometry.parameters.shape[1]), torch.float64),
        parameter_valid=empty((0, evidence.geometry.parameter_valid.shape[1]), torch.bool),
        frame_index=empty((0,), torch.int64),
        frame_table=(),
    )
    width = evidence.uncertainty.learned_parameters.shape[1]
    uncertainty = AlignedWorldUncertainty(
        kind=empty((0,), torch.int8),
        source_physical_known=empty((0,), torch.bool),
        original_source_parameters=empty((0, width), torch.float32),
        original_source_parameter_valid=empty((0, width), torch.bool),
        ledger_source_parameters=empty((0, width), torch.float32),
        ledger_source_parameter_valid=empty((0, width), torch.bool),
        original_learned_parameters=empty((0, width), torch.float32),
        original_learned_parameter_valid=empty((0, width), torch.bool),
        ledger_learned_parameters=empty((0, width), torch.float32),
        ledger_learned_parameter_valid=empty((0, width), torch.bool),
        alignment_covariance_known=empty((0,), torch.bool),
        alignment_covariance=empty((0, 6, 6), torch.float64),
    )
    return AlignedEvidenceSet(
        origin=descriptor.origin,
        sample_index=sample_index,
        sequence_uid=descriptor.sequence_uid,
        ledger_frame_id=descriptor.ledger_frame_id,
        embeddings=empty((0, evidence.embedding_dim), evidence.embeddings.dtype),
        semantic=empty((0, evidence.semantic_dim), evidence.semantic.dtype),
        evidence_strength=empty((0,), evidence.evidence_strength.dtype),
        agreement_score=empty((0,), evidence.agreement_score.dtype),
        conflict_score=empty((0,), evidence.conflict_score.dtype),
        source_modality_mask=empty((0,), torch.int16),
        source_agent_index=empty((0,), torch.int64),
        source_agent_valid=empty((0,), torch.bool),
        source_time_kind=empty((0,), torch.int8),
        source_time_index=empty((0,), torch.int64),
        source_time_seconds=empty((0,), torch.float64),
        source_time_valid=empty((0,), torch.bool),
        ledger_time_seconds=empty((0,), torch.float64),
        ledger_time_valid=empty((0,), torch.bool),
        signed_time_offset_seconds=empty((0,), torch.float64),
        precise_offset_valid=empty((0,), torch.bool),
        evidence_age_steps=empty((0,), torch.int64),
        original_geometry=geometry,
        ledger_geometry=geometry,
        uncertainty=uncertainty,
        transform_valid=empty((0,), torch.bool),
        lineage=(),
    )


def _align_set(
    *,
    batch: CooperativeBatch | TrajectoryBatch,
    evidence: ComposedEvidenceSet,
    roots: tuple[object, ...],
    descriptors: tuple[LedgerSampleDescriptor, ...],
    root_sample: Callable[[object], int],
    root_time: Callable[[object, int], int],
    root_agent_uid: Callable[[object], str | None],
    root_native_track_uid: Callable[[object], str | None],
    stable_evidence_role: str,
) -> tuple[AlignedEvidenceSet, ...]:
    if not stable_evidence_role:
        raise ContractValidationError(
            "Aligned evidence requires a stable M2B output role"
        )
    if len(descriptors) != len(batch.identity.sample_uids):
        raise ContractValidationError("Ledger descriptors and batch samples disagree")
    outputs: list[AlignedEvidenceSet] = []
    for sample_index, descriptor in enumerate(descriptors):
        if descriptor.sample_uid != batch.identity.sample_uids[sample_index]:
            raise ContractValidationError("Ledger descriptor order differs from batch")
        selected = [
            index
            for index, root_index in enumerate(evidence.root_index.tolist())
            if root_sample(roots[int(root_index)]) == sample_index
        ]
        if not selected:
            outputs.append(
                _empty_aligned(
                    evidence=evidence, sample_index=sample_index, descriptor=descriptor
                )
            )
            continue
        route_by_key = _route_lookup(descriptor)
        original_frames: list[str] = []
        ledger_frames: list[str] = []
        original_world_kinds: list[int] = []
        ledger_world_kinds: list[int] = []
        transformed_parameters: list[torch.Tensor] = []
        transformed_validity: list[torch.Tensor] = []
        transform_validity: list[bool] = []
        alignment_covariance: list[torch.Tensor] = []
        alignment_covariance_known: list[bool] = []
        source_uncertainty: list[torch.Tensor] = []
        source_uncertainty_valid: list[torch.Tensor] = []
        learned_uncertainty: list[torch.Tensor] = []
        learned_uncertainty_valid: list[torch.Tensor] = []
        lineages: list[EvidenceLineageRecord] = []
        stable_uids: list[str] = []
        root_agents: list[str | None] = []
        source_agent_indices: list[int] = []
        source_agent_valid: list[bool] = []
        ledger_times: list[float] = []
        ledger_time_valid: list[bool] = []
        offsets: list[float] = []
        offset_valid: list[bool] = []
        ages: list[int] = []
        for token_index in selected:
            root_index = int(evidence.root_index[token_index].item())
            root = roots[root_index]
            time_index = root_time(root, token_index)
            frame = evidence.geometry.composition_frame_table[
                int(evidence.geometry.composition_frame_index[token_index].item())
            ]
            route = route_by_key.get((time_index, frame))
            original_kind = _world_geometry_kind(
                int(evidence.geometry.kind[token_index].item())
            )
            original_world_kinds.append(int(original_kind))
            route_valid = route is not None and route.transform_valid
            if route_valid:
                assert route is not None
                matrix = _matrix(route, device=evidence.embeddings.device)
                parameters, valid, transformed = _transform_geometry_row(
                    original_kind,
                    evidence.geometry.parameters[token_index],
                    evidence.geometry.parameter_valid[token_index],
                    matrix,
                )
                usable_transform = (
                    transformed
                    or original_kind is WorldGeometryKindCode.REFERENCE_ONLY_CONTEXT
                )
                ledger_kind = (
                    original_kind
                    if usable_transform
                    else WorldGeometryKindCode.NONMETRIC_UNRESOLVED
                )
                if not usable_transform:
                    parameters = torch.zeros_like(
                        evidence.geometry.parameters[token_index]
                    )
                    valid = torch.zeros_like(
                        evidence.geometry.parameter_valid[token_index]
                    )
                transform_edge_ids = route.edge_ids
                transform_derivation = route.derivation
            else:
                # An incomplete source-local geometry remains recoverable in
                # original_geometry and lineage, but it is not relabelled as
                # ledger-frame geometry.  Association will expose the explicit
                # unmatched route rather than fabricate an identity transform.
                matrix = None
                transformed = False
                usable_transform = False
                ledger_kind = WorldGeometryKindCode.NONMETRIC_UNRESOLVED
                parameters = torch.zeros_like(
                    evidence.geometry.parameters[token_index]
                )
                valid = torch.zeros_like(
                    evidence.geometry.parameter_valid[token_index]
                )
                transform_edge_ids = ()
                transform_derivation = (
                    "unresolved canonical ledger route for "
                    f"time={time_index}, source_frame={frame!r}; "
                    "no identity or inferred transform applied"
                )
            ledger_world_kinds.append(int(ledger_kind))
            transformed_parameters.append(parameters)
            transformed_validity.append(valid)
            transform_validity.append(usable_transform)
            original_frames.append(frame)
            ledger_frames.append(
                frame
                if original_kind is WorldGeometryKindCode.REFERENCE_ONLY_CONTEXT
                else descriptor.ledger_frame_id
            )
            covariance = (
                torch.tensor(
                    route.covariance_6x6,
                    dtype=torch.float64,
                    device=evidence.embeddings.device,
                )
                if route_valid
                and route is not None
                and route.covariance_6x6 is not None
                else torch.zeros((6, 6), dtype=torch.float64, device=evidence.embeddings.device)
            )
            alignment_covariance.append(covariance)
            alignment_covariance_known.append(
                bool(route_valid and route is not None and route.covariance_known)
            )
            uncertainty_kind = _world_uncertainty_kind(
                int(evidence.uncertainty.kind[token_index].item())
            )
            if usable_transform and matrix is not None:
                rotated_source, rotated_source_valid = _rotate_uncertainty_row(
                    uncertainty_kind,
                    evidence.uncertainty.source_parameters[token_index],
                    evidence.uncertainty.source_parameter_valid[token_index],
                    matrix[:3, :3],
                )
                rotated_learned, rotated_learned_valid = _rotate_uncertainty_row(
                    uncertainty_kind,
                    evidence.uncertainty.learned_parameters[token_index],
                    evidence.uncertainty.learned_parameter_valid[token_index],
                    matrix[:3, :3],
                )
            else:
                rotated_source = torch.zeros_like(
                    evidence.uncertainty.source_parameters[token_index]
                )
                rotated_source_valid = torch.zeros_like(
                    evidence.uncertainty.source_parameter_valid[token_index]
                )
                rotated_learned = torch.zeros_like(
                    evidence.uncertainty.learned_parameters[token_index]
                )
                rotated_learned_valid = torch.zeros_like(
                    evidence.uncertainty.learned_parameter_valid[token_index]
                )
            source_uncertainty.append(rotated_source)
            source_uncertainty_valid.append(rotated_source_valid)
            learned_uncertainty.append(rotated_learned)
            learned_uncertainty_valid.append(rotated_learned_valid)

            leaves, stable_leaf_keys = _leaf_lineage(evidence, token_index, batch)
            scene_uid = (
                descriptor.scene_uid_table[time_index]
                if 0 <= time_index < len(descriptor.scene_uid_table)
                else descriptor.scene_uid_table[0]
            )
            if scene_uid is None:
                raise ContractValidationError("A valid evidence root lacks canonical scene identity")
            root_local_index = token_index - int(getattr(root, "token_start"))
            agent_uid = root_agent_uid(root)
            native_track_uid = root_native_track_uid(root)
            stable_uid = "geoproof-m2c-evidence-v1.1:" + stable_digest(
                (
                    "source-lineage-role-local-identity-v1",
                    descriptor.sequence_uid,
                    scene_uid,
                    stable_evidence_role,
                    agent_uid,
                    native_track_uid,
                    root_local_index,
                    int(original_kind),
                    stable_leaf_keys,
                )
            )
            stable_uids.append(stable_uid)
            lineages.append(
                EvidenceLineageRecord(
                    stable_evidence_uid=stable_uid,
                    execution_evidence_uid=evidence.token_uid_table[token_index],
                    origin=descriptor.origin,
                    scene_uid=scene_uid,
                    m2b_root_uid=str(getattr(root, "root_uid")),
                    m2b_root_local_index=root_local_index,
                    time_index=time_index,
                    source_time_seconds=(
                        float(evidence.time_seconds[token_index].item())
                        if bool(evidence.time_valid[token_index].item())
                        else None
                    ),
                    source_agent_uid=agent_uid,
                    native_track_uid=native_track_uid,
                    source_modality_mask=int(evidence.source_modality_mask[token_index].item()),
                    original_frame_id=frame,
                    ledger_frame_id=descriptor.ledger_frame_id,
                    original_geometry_kind=int(original_kind),
                    original_geometry_parameters=tuple(
                        float(value) for value in evidence.geometry.parameters[token_index].tolist()
                    ),
                    original_geometry_parameter_valid=tuple(
                        bool(value) for value in evidence.geometry.parameter_valid[token_index].tolist()
                    ),
                    ledger_geometry_kind=int(ledger_kind),
                    ledger_geometry_parameters=tuple(float(value) for value in parameters.tolist()),
                    ledger_geometry_parameter_valid=tuple(bool(value) for value in valid.tolist()),
                    source_physical_uncertainty_known=bool(
                        evidence.uncertainty.source_physical_known[token_index].item()
                    ),
                    original_source_uncertainty_parameters=tuple(
                        float(value)
                        for value in evidence.uncertainty.source_parameters[token_index].tolist()
                    ),
                    original_source_uncertainty_valid=tuple(
                        bool(value)
                        for value in evidence.uncertainty.source_parameter_valid[token_index].tolist()
                    ),
                    ledger_source_uncertainty_parameters=tuple(
                        float(value) for value in rotated_source.tolist()
                    ),
                    ledger_source_uncertainty_valid=tuple(
                        bool(value) for value in rotated_source_valid.tolist()
                    ),
                    original_learned_uncertainty_parameters=tuple(
                        float(value)
                        for value in evidence.uncertainty.learned_parameters[token_index].tolist()
                    ),
                    original_learned_uncertainty_valid=tuple(
                        bool(value)
                        for value in evidence.uncertainty.learned_parameter_valid[token_index].tolist()
                    ),
                    ledger_learned_uncertainty_parameters=tuple(
                        float(value) for value in rotated_learned.tolist()
                    ),
                    ledger_learned_uncertainty_valid=tuple(
                        bool(value) for value in rotated_learned_valid.tolist()
                    ),
                    transform_edge_ids=transform_edge_ids,
                    transform_derivation=transform_derivation,
                    leaf_sources=leaves,
                )
            )
            root_agents.append(agent_uid)
            source_agent_indices.append(
                int(evidence.physical_agent_index[token_index].item())
                if bool(evidence.physical_agent_valid[token_index].item())
                else -1
            )
            source_agent_valid.append(agent_uid is not None)

            if isinstance(batch, CooperativeBatch):
                precise = bool(
                    0 <= time_index < batch.temporal.precise_time_valid.shape[1]
                    and batch.temporal.precise_time_valid[sample_index, time_index].item()
                )
                ledger_value = (
                    float(batch.temporal.reference_timestamp[sample_index, time_index].item())
                    if precise
                    else 0.0
                )
            else:
                precise = bool(evidence.time_valid[token_index].item())
                ledger_value = (
                    float(evidence.time_seconds[token_index].item()) if precise else 0.0
                )
            source_precise = bool(evidence.time_valid[token_index].item())
            source_value = (
                float(evidence.time_seconds[token_index].item()) if source_precise else 0.0
            )
            ledger_times.append(ledger_value)
            ledger_time_valid.append(precise)
            offset_valid.append(precise and source_precise)
            offsets.append(source_value - ledger_value if precise and source_precise else 0.0)
            ages.append(0)

        if len(stable_uids) != len(set(stable_uids)):
            raise ContractValidationError(
                "Stable M2C evidence identity collision; row-order fallback is forbidden"
            )
        order = sorted(range(len(selected)), key=lambda index: stable_uids[index])
        index = torch.tensor(order, dtype=torch.int64, device=evidence.embeddings.device)
        selected_tensor = torch.tensor(
            selected, dtype=torch.int64, device=evidence.embeddings.device
        )[index]
        original_table = tuple(sorted(set(original_frames)))
        original_index = {frame: value for value, frame in enumerate(original_table)}
        ledger_table = tuple(sorted(set(ledger_frames)))
        ledger_index = {frame: value for value, frame in enumerate(ledger_table)}
        ordered = lambda values: [values[position] for position in order]  # noqa: E731
        source_width = evidence.uncertainty.source_parameters.shape[1]
        output = AlignedEvidenceSet(
            origin=descriptor.origin,
            sample_index=sample_index,
            sequence_uid=descriptor.sequence_uid,
            ledger_frame_id=descriptor.ledger_frame_id,
            embeddings=evidence.embeddings[selected_tensor],
            semantic=evidence.semantic[selected_tensor],
            evidence_strength=evidence.evidence_strength[selected_tensor],
            agreement_score=evidence.agreement_score[selected_tensor],
            conflict_score=evidence.conflict_score[selected_tensor],
            source_modality_mask=evidence.source_modality_mask[selected_tensor],
            source_agent_index=torch.tensor(
                ordered(source_agent_indices), dtype=torch.int64, device=evidence.embeddings.device
            ),
            source_agent_valid=torch.tensor(
                ordered(source_agent_valid), dtype=torch.bool, device=evidence.embeddings.device
            ),
            source_time_kind=evidence.time_kind[selected_tensor],
            source_time_index=evidence.time_index[selected_tensor],
            source_time_seconds=evidence.time_seconds[selected_tensor],
            source_time_valid=evidence.time_valid[selected_tensor],
            ledger_time_seconds=torch.tensor(
                ordered(ledger_times), dtype=torch.float64, device=evidence.embeddings.device
            ),
            ledger_time_valid=torch.tensor(
                ordered(ledger_time_valid), dtype=torch.bool, device=evidence.embeddings.device
            ),
            signed_time_offset_seconds=torch.tensor(
                ordered(offsets), dtype=torch.float64, device=evidence.embeddings.device
            ),
            precise_offset_valid=torch.tensor(
                ordered(offset_valid), dtype=torch.bool, device=evidence.embeddings.device
            ),
            evidence_age_steps=torch.tensor(
                ordered(ages), dtype=torch.int64, device=evidence.embeddings.device
            ),
            original_geometry=TypedWorldGeometry(
                kind=torch.tensor(
                    [original_world_kinds[position] for position in order],
                    dtype=torch.int8,
                    device=evidence.embeddings.device,
                ),
                parameters=evidence.geometry.parameters[selected_tensor],
                parameter_valid=evidence.geometry.parameter_valid[selected_tensor],
                frame_index=torch.tensor(
                    [original_index[original_frames[position]] for position in order],
                    dtype=torch.int64,
                    device=evidence.embeddings.device,
                ),
                frame_table=original_table,
            ),
            ledger_geometry=TypedWorldGeometry(
                kind=torch.tensor(
                    [ledger_world_kinds[position] for position in order],
                    dtype=torch.int8,
                    device=evidence.embeddings.device,
                ),
                parameters=torch.stack(ordered(transformed_parameters)),
                parameter_valid=torch.stack(ordered(transformed_validity)),
                frame_index=torch.tensor(
                    [ledger_index[ledger_frames[position]] for position in order],
                    dtype=torch.int64,
                    device=evidence.embeddings.device,
                ),
                frame_table=ledger_table,
            ),
            uncertainty=AlignedWorldUncertainty(
                kind=torch.tensor(
                    [
                        int(
                            _world_uncertainty_kind(
                                int(evidence.uncertainty.kind[selected[position]].item())
                            )
                        )
                        for position in order
                    ],
                    dtype=torch.int8,
                    device=evidence.embeddings.device,
                ),
                source_physical_known=evidence.uncertainty.source_physical_known[selected_tensor],
                original_source_parameters=evidence.uncertainty.source_parameters[selected_tensor],
                original_source_parameter_valid=evidence.uncertainty.source_parameter_valid[selected_tensor],
                ledger_source_parameters=(
                    torch.stack(ordered(source_uncertainty))
                    if source_uncertainty
                    else torch.empty((0, source_width), dtype=torch.float32, device=evidence.embeddings.device)
                ),
                ledger_source_parameter_valid=(
                    torch.stack(ordered(source_uncertainty_valid))
                    if source_uncertainty_valid
                    else torch.empty((0, source_width), dtype=torch.bool, device=evidence.embeddings.device)
                ),
                original_learned_parameters=evidence.uncertainty.learned_parameters[selected_tensor],
                original_learned_parameter_valid=evidence.uncertainty.learned_parameter_valid[selected_tensor],
                ledger_learned_parameters=torch.stack(ordered(learned_uncertainty)),
                ledger_learned_parameter_valid=torch.stack(ordered(learned_uncertainty_valid)),
                alignment_covariance_known=torch.tensor(
                    ordered(alignment_covariance_known), dtype=torch.bool, device=evidence.embeddings.device
                ),
                alignment_covariance=torch.stack(ordered(alignment_covariance)),
            ),
            transform_valid=torch.tensor(
                ordered(transform_validity), dtype=torch.bool, device=evidence.embeddings.device
            ),
            lineage=tuple(ordered(lineages)),
        )
        outputs.append(output)
    return tuple(outputs)


def align_physical_evidence(
    batch: CooperativeBatch,
    evidence: AgentEvidenceSet,
    descriptors: tuple[LedgerSampleDescriptor, ...],
) -> AlignedPhysicalEvidence:
    validate_agent_evidence_set(evidence)
    dynamic = _align_set(
        batch=batch,
        evidence=evidence.agent_evidence,
        roots=evidence.agent_roots,
        descriptors=descriptors,
        root_sample=lambda root: int(getattr(root, "sample_index")),
        root_time=lambda root, _token: int(getattr(root, "time_index")),
        root_agent_uid=lambda root: str(getattr(root, "physical_agent_uid")),
        root_native_track_uid=lambda _root: None,
        stable_evidence_role="physical_dynamic",
    )
    context = _align_set(
        batch=batch,
        evidence=evidence.context_evidence,
        roots=evidence.context_roots,
        descriptors=descriptors,
        root_sample=lambda root: int(getattr(root, "sample_index")),
        root_time=lambda root, _token: int(getattr(root, "time_index")),
        root_agent_uid=lambda _root: None,
        root_native_track_uid=lambda _root: None,
        stable_evidence_role="physical_context",
    )
    return AlignedPhysicalEvidence(dynamic=dynamic, context=context)


def align_trajectory_evidence(
    batch: TrajectoryBatch,
    evidence: TrajectoryEvidenceSet,
    descriptors: tuple[LedgerSampleDescriptor, ...],
) -> AlignedTrajectoryEvidence:
    validate_trajectory_evidence_set(evidence)
    dynamic = _align_set(
        batch=batch,
        evidence=evidence.track_evidence,
        roots=evidence.track_roots,
        descriptors=descriptors,
        root_sample=lambda root: int(getattr(root, "sample_index")),
        root_time=lambda _root, token: int(evidence.track_evidence.time_index[token].item()),
        root_agent_uid=lambda _root: None,
        root_native_track_uid=lambda root: str(getattr(root, "native_track_uid")),
        stable_evidence_role="trajectory_dynamic",
    )
    context = _align_set(
        batch=batch,
        evidence=evidence.context_evidence,
        roots=evidence.context_roots,
        descriptors=descriptors,
        root_sample=lambda root: int(getattr(root, "sample_index")),
        root_time=lambda root, _token: int(getattr(root, "time_index")),
        root_agent_uid=lambda _root: None,
        root_native_track_uid=lambda _root: None,
        stable_evidence_role="trajectory_context",
    )
    summary = _align_set(
        batch=batch,
        evidence=evidence.scene_evidence,
        roots=evidence.scene_roots,
        descriptors=descriptors,
        root_sample=lambda root: int(getattr(root, "sample_index")),
        root_time=lambda _root, token: (
            int(evidence.scene_evidence.time_index[token].item())
            if bool(evidence.scene_evidence.time_index_valid[token].item())
            else int(batch.trajectories.timestamp_axis_offsets[0].item())
        ),
        root_agent_uid=lambda _root: None,
        root_native_track_uid=lambda _root: None,
        stable_evidence_role="trajectory_scene_summary",
    )
    return AlignedTrajectoryEvidence(
        dynamic=dynamic, context=context, scene_summary=summary
    )


__all__ = [
    "AlignedPhysicalEvidence",
    "AlignedTrajectoryEvidence",
    "align_physical_evidence",
    "align_trajectory_evidence",
    "select_aligned_evidence",
]
