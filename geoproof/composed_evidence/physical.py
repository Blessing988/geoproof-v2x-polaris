"""Same-agent geometry-aware evidence composition for cooperative batches."""

from __future__ import annotations

from dataclasses import dataclass, replace
import math

import torch
from torch import nn

from geoproof.composed_evidence.common import (
    CONDITION_NUMERIC_WIDTH,
    QUALITY_STRUCTURAL_WIDTH,
    ComposedOutputHeads,
    GeometryTimeConditioner,
    RoutedEvidenceComposer,
    checkpoint_tensor_module,
    empty_composed_evidence,
    parameterize_typed_uncertainty,
)
from geoproof.composed_evidence.routing import build_geometry_candidate_plan
from geoproof.composed_evidence.types import (
    COMPOSED_EVIDENCE_INTERFACE_VERSION,
    GEOMETRY_PARAMETER_WIDTH,
    UNCERTAINTY_PARAMETER_WIDTH,
    AgentEvidenceRootRecord,
    AgentEvidenceSet,
    CandidateSupportRelationCode,
    ComposedEvidenceConfig,
    ComposedEvidenceSet,
    ComposedEvidenceTypeCode,
    ComposedGeometryBelief,
    ComposedGeometryKindCode,
    ComposedUncertainty,
    ComposedUncertaintyKindCode,
    ContextEvidenceRootRecord,
    EvidenceTimeKindCode,
)
from geoproof.exceptions import ContractValidationError
from geoproof.model_input.types import AgentRoleCode, CooperativeBatch
from geoproof.model_input.validation import validated_inference_view
from geoproof.neural.common import StableStringEncoder
from geoproof.neural.types import (
    CooperativeLocalEvidence,
    EvidenceModalityCode,
    EvidenceTokenSet,
    GeometryKindCode,
)
from geoproof.neural.validation import validate_local_evidence


_UPSTREAM_NAMES = ("camera", "lidar", "map", "traffic_signal")


@dataclass(frozen=True, slots=True)
class _PreparedToken:
    set_index: int
    token_index: int
    source_key: int
    canonical_source_uid: str
    token_uid: str
    frame: str
    embedding: torch.Tensor
    modality: int
    token_type: int
    geometry_kind: int
    geometry_parameters: torch.Tensor
    geometry_parameter_valid: torch.Tensor
    uncertainty_kind: int
    transformed: bool
    calibration_transform_valid: bool
    numeric: torch.Tensor
    time_seconds: float
    time_valid: bool
    relative_time_seconds: float
    relative_time_valid: bool


@dataclass(frozen=True, slots=True)
class _RootResult:
    embeddings: torch.Tensor
    semantic: torch.Tensor
    evidence_type: torch.Tensor
    source_modality_mask: torch.Tensor
    geometry_kind: torch.Tensor
    geometry_parameters: torch.Tensor
    geometry_parameter_valid: torch.Tensor
    geometry_frames: tuple[str, ...]
    geometry_transformed: torch.Tensor
    uncertainty_kind: torch.Tensor
    learned_uncertainty: torch.Tensor
    learned_uncertainty_valid: torch.Tensor
    calibration_transform_valid: torch.Tensor
    quality: torch.Tensor
    support_count: torch.Tensor
    source_diversity: torch.Tensor
    support_offsets: torch.Tensor
    support_set_index: torch.Tensor
    support_token_index: torch.Tensor
    support_relation: torch.Tensor
    attention_weight: torch.Tensor
    token_uids: tuple[str, ...]

    @property
    def token_count(self) -> int:
        return int(self.embeddings.shape[0])


def _time_metadata(
    batch: CooperativeBatch, sample_index: int, time_index: int
) -> tuple[EvidenceTimeKindCode, float | None]:
    if time_index < 0 or not bool(batch.temporal.valid[sample_index, time_index].item()):
        return EvidenceTimeKindCode.MISSING, None
    if bool(batch.temporal.precise_time_valid[sample_index, time_index].item()):
        value = float(batch.temporal.reference_timestamp[sample_index, time_index].item())
        if not math.isfinite(value):
            raise ContractValidationError("Valid cooperative reference time must be finite")
        return EvidenceTimeKindCode.PRECISE_SECONDS, value
    if bool(batch.temporal.ordinal_valid[sample_index, time_index].item()):
        return EvidenceTimeKindCode.ORDINAL_ONLY, None
    return EvidenceTimeKindCode.MISSING, None


def _agent_frame_id(
    batch: CooperativeBatch, sample_index: int, time_index: int, agent_index: int
) -> str:
    agent_uid = batch.agents.uid_table[sample_index][agent_index]
    if agent_uid is None:
        raise ContractValidationError("A valid physical agent requires an exact UID")
    # Model Input v1.0.1 carries source->agent transforms but does not intern the
    # destination agent-frame string.  This URI names the explicit model-space
    # transform destination; it is never substituted for a missing transform.
    return (
        "geoproof-agent-local://"
        f"{batch.identity.sample_uids[sample_index]}/time/{time_index}/agent/{agent_uid}"
    )


def _frame_for_token(tokens: EvidenceTokenSet, token_index: int) -> str:
    return tokens.geometry.coordinate_frame_table[
        int(tokens.geometry.coordinate_frame_index[token_index].item())
    ]


def _source_numeric(
    batch: CooperativeBatch,
    tokens: EvidenceTokenSet,
    *,
    set_index: int,
    token_index: int,
) -> tuple[torch.Tensor, float, bool]:
    device = tokens.embeddings.device
    numeric = torch.zeros((CONDITION_NUMERIC_WIDTH,), dtype=torch.float32, device=device)
    descriptor = tokens.geometry.descriptor[token_index]
    descriptor_valid = tokens.geometry.descriptor_valid[token_index]
    safe_descriptor = torch.where(
        descriptor_valid, descriptor, torch.zeros_like(descriptor)
    ).to(dtype=torch.float32)
    numeric[:8] = torch.sign(safe_descriptor) * torch.log1p(torch.abs(safe_descriptor))
    numeric[8:16] = descriptor_valid.to(dtype=torch.float32)
    source_index = int(tokens.source_index[token_index].item())
    source_geometry = tokens.source_geometry
    agent_transform_valid = bool(source_geometry.source_to_agent_valid[source_index].item())
    if agent_transform_valid:
        transform = source_geometry.source_to_agent[source_index].to(dtype=torch.float32)
        numeric[16:25] = transform[:3, :3].reshape(-1)
        numeric[25:28] = transform[:3, 3]
    numeric[28] = float(agent_transform_valid)

    source = tokens.sources[source_index]
    relative_seconds = 0.0
    relative_valid = False
    if source.observation_index >= 0:
        observation = batch.observations[source.observation_index]
        if observation.signed_sensor_reference_delta is not None:
            relative_seconds = float(observation.signed_sensor_reference_delta)
            relative_valid = math.isfinite(relative_seconds)
        if set_index == 0:
            camera_index = source.source_record_index
            camera_record = batch.cameras.records[camera_index]
            intrinsic_valid = bool(batch.cameras.intrinsic_valid[camera_index].item())
            if intrinsic_valid:
                intrinsic = batch.cameras.model_intrinsics[camera_index].to(dtype=torch.float32)
                width = max(camera_record.output_width, 1)
                height = max(camera_record.output_height, 1)
                numeric[29:33] = torch.stack(
                    (
                        intrinsic[0, 0] / width,
                        intrinsic[1, 1] / height,
                        intrinsic[0, 2] / width,
                        intrinsic[1, 2] / height,
                    )
                )
            numeric[33] = float(intrinsic_valid)
    world_transform_valid = bool(source_geometry.source_to_world_valid[source_index].item())
    if world_transform_valid:
        transform = source_geometry.source_to_world[source_index].to(dtype=torch.float32)
        numeric[34:43] = transform[:3, :3].reshape(-1)
        numeric[43:46] = transform[:3, 3]
    numeric[46] = float(world_transform_valid)
    numeric[47] = 1.0  # M2A emits only status-validated authoritative sources.
    return numeric, relative_seconds, relative_valid


def _camera_geometry(
    batch: CooperativeBatch,
    tokens: EvidenceTokenSet,
    token_index: int,
    *,
    target_agent_frame: str,
) -> tuple[torch.Tensor, torch.Tensor, str, bool, bool]:
    device = tokens.embeddings.device
    parameters = torch.zeros(
        (GEOMETRY_PARAMETER_WIDTH,), dtype=torch.float64, device=device
    )
    valid = torch.zeros((GEOMETRY_PARAMETER_WIDTH,), dtype=torch.bool, device=device)
    descriptor = tokens.geometry.descriptor[token_index]
    descriptor_valid = tokens.geometry.descriptor_valid[token_index]
    if bool(descriptor_valid[:4].all().item()):
        parameters[8:12] = descriptor[:4]
        valid[8:12] = True
    source_index = int(tokens.source_index[token_index].item())
    source = tokens.sources[source_index]
    camera_index = source.source_record_index
    intrinsic_valid = bool(batch.cameras.intrinsic_valid[camera_index].item())
    optical_basis_valid = bool(
        batch.cameras.optical_to_sensor_basis_valid[camera_index].item()
    )
    transform_valid = bool(tokens.source_geometry.source_to_agent_valid[source_index].item())
    center_valid = bool(descriptor_valid[4:6].all().item())
    if not (
        intrinsic_valid
        and optical_basis_valid
        and transform_valid
        and center_valid
    ):
        return parameters, valid, _frame_for_token(tokens, token_index), False, transform_valid

    intrinsic = batch.cameras.model_intrinsics[camera_index].to(dtype=torch.float64)
    inverse = torch.linalg.inv(intrinsic)
    optical_to_sensor_basis = batch.cameras.optical_to_sensor_basis[
        camera_index
    ].to(device=device, dtype=torch.float64)
    center_pixel = torch.stack(
        (descriptor[4], descriptor[5], descriptor.new_tensor(1.0))
    )
    center_ray = optical_to_sensor_basis @ (inverse @ center_pixel)
    center_ray = center_ray / torch.linalg.vector_norm(center_ray).clamp_min(1.0e-12)
    transform = tokens.source_geometry.source_to_agent[source_index]
    ray_agent = transform[:3, :3] @ center_ray
    ray_agent = ray_agent / torch.linalg.vector_norm(ray_agent).clamp_min(1.0e-12)
    parameters[:3] = transform[:3, 3]
    parameters[3:6] = ray_agent
    valid[:6] = True

    if bool(descriptor_valid[:4].all().item()):
        corner_pixels = torch.stack(
            (
                torch.stack((descriptor[0], descriptor[1], descriptor.new_tensor(1.0))),
                torch.stack((descriptor[2], descriptor[1], descriptor.new_tensor(1.0))),
                torch.stack((descriptor[0], descriptor[3], descriptor.new_tensor(1.0))),
                torch.stack((descriptor[2], descriptor[3], descriptor.new_tensor(1.0))),
            )
        )
        rays = (
            optical_to_sensor_basis
            @ (inverse @ corner_pixels.transpose(0, 1))
        ).transpose(0, 1)
        rays = rays / torch.linalg.vector_norm(rays, dim=-1, keepdim=True).clamp_min(1.0e-12)
        cosines = torch.clamp(rays @ center_ray, -1.0, 1.0)
        half_angle = torch.acos(cosines).amax()
        parameters[6:8] = half_angle
        valid[6:8] = True
    return parameters, valid, target_agent_frame, True, True


def _lidar_geometry(
    tokens: EvidenceTokenSet,
    token_index: int,
    *,
    target_agent_frame: str,
) -> tuple[torch.Tensor, torch.Tensor, str, bool, bool]:
    device = tokens.embeddings.device
    parameters = torch.zeros(
        (GEOMETRY_PARAMETER_WIDTH,), dtype=torch.float64, device=device
    )
    valid = torch.zeros((GEOMETRY_PARAMETER_WIDTH,), dtype=torch.bool, device=device)
    descriptor = tokens.geometry.descriptor[token_index]
    descriptor_valid = tokens.geometry.descriptor_valid[token_index]
    bounds_valid = bool(descriptor_valid[:6].all().item())
    source_index = int(tokens.source_index[token_index].item())
    transform_valid = bool(tokens.source_geometry.source_to_agent_valid[source_index].item())
    if not bounds_valid:
        return parameters, valid, _frame_for_token(tokens, token_index), False, transform_valid
    center = (descriptor[:3] + descriptor[3:6]) / 2.0
    half_extent = (descriptor[3:6] - descriptor[:3]).abs() / 2.0
    if transform_valid:
        transform = tokens.source_geometry.source_to_agent[source_index]
        parameters[:3] = transform[:3, :3] @ center + transform[:3, 3]
        parameters[3:6] = half_extent
        parameters[6:12] = transform[:3, :2].reshape(-1)
        valid[:12] = True
        return parameters, valid, target_agent_frame, True, True
    parameters[:3] = center
    parameters[3:6] = half_extent
    valid[:6] = True
    return parameters, valid, _frame_for_token(tokens, token_index), False, False


def _context_geometry(
    tokens: EvidenceTokenSet, token_index: int
) -> tuple[int, int, torch.Tensor, torch.Tensor, str]:
    device = tokens.embeddings.device
    parameters = torch.zeros(
        (GEOMETRY_PARAMETER_WIDTH,), dtype=torch.float64, device=device
    )
    valid = torch.zeros((GEOMETRY_PARAMETER_WIDTH,), dtype=torch.bool, device=device)
    descriptor = tokens.geometry.descriptor[token_index]
    descriptor_valid = tokens.geometry.descriptor_valid[token_index]
    upstream_kind = int(tokens.geometry.kind[token_index].item())
    if upstream_kind == int(GeometryKindCode.MAP_GEOMETRY_BOUNDS):
        if bool(descriptor_valid[:6].all().item()):
            parameters[:3] = (descriptor[:3] + descriptor[3:6]) / 2.0
            parameters[3:6] = (descriptor[3:6] - descriptor[:3]).abs() / 2.0
            valid[:6] = True
        geometry_kind = int(ComposedGeometryKindCode.MAP_SPATIAL_REGION)
        uncertainty_kind = int(ComposedUncertaintyKindCode.SPATIAL_REGION)
    elif upstream_kind == int(GeometryKindCode.MAP_REFERENCE_ONLY):
        geometry_kind = int(ComposedGeometryKindCode.REFERENCE_ONLY_CONTEXT)
        uncertainty_kind = int(
            ComposedUncertaintyKindCode.CONTEXT_NO_METRIC_GEOMETRY
        )
    elif upstream_kind == int(GeometryKindCode.TRAFFIC_SIGNAL_POINT):
        parameters[:3] = descriptor[:3]
        valid[:3] = descriptor_valid[:3]
        geometry_kind = int(ComposedGeometryKindCode.SIGNAL_POINT)
        uncertainty_kind = int(ComposedUncertaintyKindCode.SIGNAL_POINT_2P5D)
    else:
        raise ContractValidationError("Unsupported physical context geometry kind")
    return (
        geometry_kind,
        uncertainty_kind,
        parameters,
        valid,
        _frame_for_token(tokens, token_index),
    )


class PhysicalEvidenceComposer(nn.Module):
    """Compose only same-agent physical evidence and separate scene context."""

    def __init__(self, config: ComposedEvidenceConfig) -> None:
        super().__init__()
        self.config = config
        self.activation_checkpointing_enabled = False
        self.conditioner = GeometryTimeConditioner(config.evidence_dim)
        self.frame_encoder = StableStringEncoder(config.evidence_dim)
        self.source_encoder = StableStringEncoder(config.evidence_dim)
        self.composer = RoutedEvidenceComposer(
            embedding_dim=config.evidence_dim,
            capacity=config.physical_capacity,
            layer_count=config.local_transformer_layers,
            attention_heads=config.attention_heads,
            ffn_dim=config.attention_ffn_dim,
            dropout=config.attention_dropout,
        )
        self.heads = ComposedOutputHeads(
            embedding_dim=config.evidence_dim, semantic_dim=config.semantic_dim
        )

    def _prepare_tokens(
        self,
        batch: CooperativeBatch,
        upstream_sets: tuple[EvidenceTokenSet, ...],
        routes: list[tuple[int, int]],
        *,
        role_code: int,
        target_agent_frame: str | None,
    ) -> tuple[_PreparedToken, ...]:
        prepared: list[_PreparedToken] = []
        for set_index, token_index in routes:
            tokens = upstream_sets[set_index]
            source_index = int(tokens.source_index[token_index].item())
            source = tokens.sources[source_index]
            numeric, relative_seconds, relative_valid = _source_numeric(
                batch,
                tokens,
                set_index=set_index,
                token_index=token_index,
            )
            modality = int(tokens.source_modality[token_index].item())
            if set_index == 0:
                if target_agent_frame is None:
                    raise ContractValidationError("Camera evidence requires a physical agent root")
                parameters, valid, frame, transformed, calibration_valid = _camera_geometry(
                    batch,
                    tokens,
                    token_index,
                    target_agent_frame=target_agent_frame,
                )
                geometry_kind = int(ComposedGeometryKindCode.CAMERA_FRUSTUM)
                uncertainty_kind = int(ComposedUncertaintyKindCode.CAMERA_RAY_DEPTH)
            elif set_index == 1:
                if target_agent_frame is None:
                    raise ContractValidationError("LiDAR evidence requires a physical agent root")
                parameters, valid, frame, transformed, calibration_valid = _lidar_geometry(
                    tokens,
                    token_index,
                    target_agent_frame=target_agent_frame,
                )
                geometry_kind = int(ComposedGeometryKindCode.CARTESIAN_REGION)
                uncertainty_kind = int(
                    ComposedUncertaintyKindCode.CARTESIAN_GAUSSIAN_3D
                )
            else:
                (
                    geometry_kind,
                    uncertainty_kind,
                    parameters,
                    valid,
                    frame,
                ) = _context_geometry(tokens, token_index)
                transformed = False
                calibration_valid = False
            prepared.append(
                _PreparedToken(
                    set_index=set_index,
                    token_index=token_index,
                    source_key=(set_index << 48) + source_index,
                    # ``source_uid`` deliberately carries the packed-sample
                    # occurrence so provenance remains collision-free when a
                    # canonical sample is repeated in one batch.  It is not a
                    # stable neural identity: the same source is occurrence 1
                    # in W1-B2 and occurrence 0 on its W2-B1 rank.  Conditioning
                    # must therefore use the canonical source identity.
                    canonical_source_uid=source.canonical_source_uid,
                    token_uid=tokens.token_uid_table[token_index],
                    frame=frame,
                    embedding=tokens.embeddings[token_index],
                    modality=modality,
                    token_type=int(tokens.token_type[token_index].item()),
                    geometry_kind=geometry_kind,
                    geometry_parameters=parameters,
                    geometry_parameter_valid=valid,
                    uncertainty_kind=uncertainty_kind,
                    transformed=transformed,
                    calibration_transform_valid=calibration_valid,
                    numeric=numeric,
                    time_seconds=float(tokens.time_seconds[token_index].item()),
                    time_valid=bool(tokens.time_valid[token_index].item()),
                    relative_time_seconds=relative_seconds,
                    relative_time_valid=relative_valid,
                )
            )
        return tuple(prepared)

    def _compose_root(
        self,
        *,
        root_uid: str,
        prepared: tuple[_PreparedToken, ...],
        role_code: int,
        require_calibrated_agent_geometry: bool,
    ) -> _RootResult:
        device = prepared[0].embedding.device
        features = torch.stack([token.embedding for token in prepared])
        if features.shape[1] != self.config.evidence_dim:
            raise ContractValidationError(
                "M2A and composed-evidence embedding dimensions disagree"
            )
        modality = torch.tensor(
            [token.modality for token in prepared], dtype=torch.int64, device=device
        )
        geometry_kind = torch.tensor(
            [token.geometry_kind for token in prepared], dtype=torch.int64, device=device
        )
        token_type = torch.tensor(
            [token.token_type for token in prepared], dtype=torch.int64, device=device
        )
        role = torch.full((len(prepared),), role_code, dtype=torch.int64, device=device)
        numeric = torch.stack([token.numeric for token in prepared])
        time_seconds = torch.tensor(
            [token.time_seconds for token in prepared], dtype=torch.float64, device=device
        )
        time_valid = torch.tensor(
            [token.time_valid for token in prepared], dtype=torch.bool, device=device
        )
        relative_time = torch.tensor(
            [token.relative_time_seconds for token in prepared],
            dtype=torch.float64,
            device=device,
        )
        relative_valid = torch.tensor(
            [token.relative_time_valid for token in prepared],
            dtype=torch.bool,
            device=device,
        )
        conditioned = checkpoint_tensor_module(
            self.conditioner,
            features,
            enabled=self.activation_checkpointing_enabled,
            numeric=numeric,
            modality=modality,
            geometry_kind=geometry_kind,
            token_type=token_type,
            role=role,
            time_seconds=time_seconds,
            time_valid=time_valid,
            relative_time_seconds=relative_time,
            relative_time_valid=relative_valid,
        )
        conditioned = conditioned + self.frame_encoder(
            [token.frame for token in prepared], device=device
        ).to(dtype=conditioned.dtype)
        conditioned = conditioned + self.source_encoder(
            [token.canonical_source_uid for token in prepared], device=device
        ).to(dtype=conditioned.dtype)

        parameters = torch.stack([token.geometry_parameters for token in prepared])
        parameter_valid = torch.stack(
            [token.geometry_parameter_valid for token in prepared]
        )
        calibration_values = torch.tensor(
            [token.calibration_transform_valid for token in prepared],
            dtype=torch.bool,
            device=device,
        )
        source_key = torch.tensor(
            [token.source_key for token in prepared], dtype=torch.int64, device=device
        )
        routing_parameter_valid = parameter_valid
        if require_calibrated_agent_geometry:
            routing_parameter_valid = parameter_valid & calibration_values[:, None]
        plan = build_geometry_candidate_plan(
            modality=modality,
            kind=geometry_kind,
            parameters=parameters,
            # Candidate geometry is comparable only after both leaves have a
            # valid transform into this physical root's composition frame.
            # Preserve source-frame geometry in the published typed evidence,
            # but never use it to create a cross-frame correspondence.
            parameter_valid=routing_parameter_valid,
            source_key=source_key,
            capacity=self.config.physical_capacity,
            strategy=self.config.routing_strategy,
            optional_topk=self.config.routed_optional_topk,
            angular_margin_radians=self.config.camera_lidar_angular_margin_radians,
        )
        embeddings, attention = checkpoint_tensor_module(
            self.composer,
            conditioned,
            enabled=self.activation_checkpointing_enabled,
            anchor_index=plan.anchor_index,
            candidate_allowed=plan.candidate_allowed,
        )
        query_count = embeddings.shape[0]
        support_offsets = [0]
        support_set_index: list[int] = []
        support_token_index: list[int] = []
        support_relation: list[int] = []
        attention_weight: list[torch.Tensor] = []
        support_counts: list[int] = []
        source_diversities: list[int] = []
        modality_masks: list[int] = []
        evidence_types: list[int] = []
        structural_rows: list[torch.Tensor] = []
        for query in range(query_count):
            candidates = torch.nonzero(
                plan.candidate_allowed[query], as_tuple=False
            ).flatten()
            candidate_modalities = modality[candidates]
            candidate_sources = source_key[candidates]
            mask = 0
            for value in torch.unique(candidate_modalities, sorted=True).tolist():
                mask |= 1 << int(value)
            modality_masks.append(mask)
            camera = bool(mask & (1 << int(EvidenceModalityCode.CAMERA)))
            lidar = bool(mask & (1 << int(EvidenceModalityCode.LIDAR)))
            map_context = bool(mask & (1 << int(EvidenceModalityCode.MAP)))
            signal_context = bool(
                mask & (1 << int(EvidenceModalityCode.TRAFFIC_SIGNAL))
            )
            if camera and lidar:
                evidence_type = ComposedEvidenceTypeCode.MULTIMODAL_OBSERVATION
            elif camera:
                evidence_type = ComposedEvidenceTypeCode.CAMERA_OBSERVATION
            elif lidar:
                evidence_type = ComposedEvidenceTypeCode.LIDAR_OBSERVATION
            elif map_context and signal_context:
                evidence_type = ComposedEvidenceTypeCode.MIXED_CONTEXT
            elif map_context:
                evidence_type = ComposedEvidenceTypeCode.MAP_CONTEXT
            elif signal_context:
                evidence_type = ComposedEvidenceTypeCode.SIGNAL_CONTEXT
            else:
                raise ContractValidationError("Composed root has an unknown evidence type")
            evidence_types.append(int(evidence_type))
            support_counts.append(int(candidates.numel()))
            source_diversity = int(torch.unique(candidate_sources).numel())
            source_diversities.append(source_diversity)
            relations = plan.candidate_relation[query, candidates]
            conservative_fraction = (
                relations
                == int(CandidateSupportRelationCode.CONSERVATIVE_GEOMETRIC_CANDIDATE)
            ).to(dtype=torch.float32).mean()
            candidate_features = conditioned[candidates]
            normalized = candidate_features / candidate_features.norm(
                dim=-1, keepdim=True
            ).clamp_min(1.0e-6)
            dispersion = 1.0 - normalized.mean(dim=0).norm().clamp(max=1.0)
            modality_presence = torch.tensor(
                [
                    float(bool(mask & (1 << value)))
                    for value in (
                        int(EvidenceModalityCode.CAMERA),
                        int(EvidenceModalityCode.LIDAR),
                        int(EvidenceModalityCode.TRAJECTORY),
                        int(EvidenceModalityCode.MAP),
                        int(EvidenceModalityCode.TRAFFIC_SIGNAL),
                    )
                ],
                dtype=torch.float32,
                device=device,
            )
            structural_rows.append(
                torch.cat(
                    (
                        torch.tensor(
                            [
                                math.log1p(int(candidates.numel())),
                                math.log1p(source_diversity),
                                float(torch.unique(candidate_modalities).numel()) / 5.0,
                            ],
                            dtype=torch.float32,
                            device=device,
                        ),
                        modality_presence,
                        torch.stack(
                            (
                                conservative_fraction,
                                calibration_values[candidates]
                                .to(dtype=torch.float32)
                                .mean(),
                                time_valid[candidates].to(dtype=torch.float32).mean(),
                                dispersion.to(dtype=torch.float32),
                            )
                        ),
                    )
                )
            )
            for candidate in candidates.tolist():
                token = prepared[candidate]
                support_set_index.append(token.set_index)
                support_token_index.append(token.token_index)
                support_relation.append(
                    int(plan.candidate_relation[query, candidate].item())
                )
                attention_weight.append(attention[query, candidate])
            support_offsets.append(len(support_token_index))

        structural = torch.stack(structural_rows).reshape(
            query_count, QUALITY_STRUCTURAL_WIDTH
        )
        semantic, quality, raw_uncertainty = self.heads(embeddings, structural)
        anchor_geometry_kind = geometry_kind[plan.anchor_index].to(dtype=torch.int8)
        anchor_parameters = parameters[plan.anchor_index]
        anchor_parameter_valid = parameter_valid[plan.anchor_index]
        anchor_uncertainty_kind = torch.tensor(
            [prepared[index].uncertainty_kind for index in plan.anchor_index.tolist()],
            dtype=torch.int8,
            device=device,
        )
        learned_uncertainty, learned_valid = parameterize_typed_uncertainty(
            raw_uncertainty,
            anchor_uncertainty_kind,
            anchor_parameter_valid,
            epsilon=self.config.covariance_epsilon,
        )
        return _RootResult(
            embeddings=embeddings,
            semantic=semantic,
            evidence_type=torch.tensor(
                evidence_types, dtype=torch.int8, device=device
            ),
            source_modality_mask=torch.tensor(
                modality_masks, dtype=torch.int16, device=device
            ),
            geometry_kind=anchor_geometry_kind,
            geometry_parameters=anchor_parameters,
            geometry_parameter_valid=anchor_parameter_valid,
            geometry_frames=tuple(
                prepared[index].frame for index in plan.anchor_index.tolist()
            ),
            geometry_transformed=torch.tensor(
                [prepared[index].transformed for index in plan.anchor_index.tolist()],
                dtype=torch.bool,
                device=device,
            ),
            uncertainty_kind=anchor_uncertainty_kind,
            learned_uncertainty=learned_uncertainty,
            learned_uncertainty_valid=learned_valid,
            calibration_transform_valid=torch.tensor(
                [
                    prepared[index].calibration_transform_valid
                    for index in plan.anchor_index.tolist()
                ],
                dtype=torch.bool,
                device=device,
            ),
            quality=quality,
            support_count=torch.tensor(
                support_counts, dtype=torch.int64, device=device
            ),
            source_diversity=torch.tensor(
                source_diversities, dtype=torch.int64, device=device
            ),
            support_offsets=torch.tensor(
                support_offsets, dtype=torch.int64, device=device
            ),
            support_set_index=torch.tensor(
                support_set_index, dtype=torch.int16, device=device
            ),
            support_token_index=torch.tensor(
                support_token_index, dtype=torch.int64, device=device
            ),
            support_relation=torch.tensor(
                support_relation, dtype=torch.int8, device=device
            ),
            attention_weight=torch.stack(attention_weight).to(dtype=embeddings.dtype),
            token_uids=tuple(
                f"{root_uid}:slot:{slot:03d}:anchor:{prepared[anchor].token_uid}"
                for slot, anchor in enumerate(plan.anchor_index.tolist())
            ),
        )

    def _pack_results(
        self,
        *,
        results: tuple[_RootResult | None, ...],
        time_metadata: tuple[tuple[int, bool, float, bool, int, bool], ...],
        upstream_sets: tuple[EvidenceTokenSet, ...],
    ) -> ComposedEvidenceSet:
        first_tensor = upstream_sets[0].embeddings
        device = first_tensor.device
        dtype = first_tensor.dtype
        nonempty = [result for result in results if result is not None]
        if not nonempty:
            return empty_composed_evidence(
                embedding_dim=self.config.evidence_dim,
                semantic_dim=self.config.semantic_dim,
                upstream_set_names=_UPSTREAM_NAMES,
                upstream_sets=upstream_sets,
                device=device,
                dtype=dtype,
            )
        frame_table = tuple(
            sorted({frame for result in nonempty for frame in result.geometry_frames})
        )
        frame_index = {frame: index for index, frame in enumerate(frame_table)}
        embeddings: list[torch.Tensor] = []
        semantic: list[torch.Tensor] = []
        root_index: list[torch.Tensor] = []
        evidence_type: list[torch.Tensor] = []
        modality_mask: list[torch.Tensor] = []
        geometry_kind: list[torch.Tensor] = []
        geometry_parameters: list[torch.Tensor] = []
        geometry_valid: list[torch.Tensor] = []
        geometry_frame: list[int] = []
        geometry_transformed: list[torch.Tensor] = []
        uncertainty_kind: list[torch.Tensor] = []
        learned_uncertainty: list[torch.Tensor] = []
        learned_uncertainty_valid: list[torch.Tensor] = []
        calibration_valid: list[torch.Tensor] = []
        quality: list[torch.Tensor] = []
        support_count: list[torch.Tensor] = []
        source_diversity: list[torch.Tensor] = []
        support_offsets = [0]
        support_set_index: list[torch.Tensor] = []
        support_token_index: list[torch.Tensor] = []
        support_relation: list[torch.Tensor] = []
        attention_weight: list[torch.Tensor] = []
        token_uids: list[str] = []
        time_kind_values: list[int] = []
        time_indices: list[int] = []
        time_index_valid: list[bool] = []
        time_seconds: list[float] = []
        time_valid: list[bool] = []
        agent_indices: list[int] = []
        agent_valid: list[bool] = []
        for index, result in enumerate(results):
            if result is None:
                continue
            count = result.token_count
            embeddings.append(result.embeddings)
            semantic.append(result.semantic)
            root_index.append(
                torch.full((count,), index, dtype=torch.int64, device=device)
            )
            evidence_type.append(result.evidence_type)
            modality_mask.append(result.source_modality_mask)
            geometry_kind.append(result.geometry_kind)
            geometry_parameters.append(result.geometry_parameters)
            geometry_valid.append(result.geometry_parameter_valid)
            geometry_frame.extend(frame_index[frame] for frame in result.geometry_frames)
            geometry_transformed.append(result.geometry_transformed)
            uncertainty_kind.append(result.uncertainty_kind)
            learned_uncertainty.append(result.learned_uncertainty)
            learned_uncertainty_valid.append(result.learned_uncertainty_valid)
            calibration_valid.append(result.calibration_transform_valid)
            quality.append(result.quality)
            support_count.append(result.support_count)
            source_diversity.append(result.source_diversity)
            support_set_index.append(result.support_set_index)
            support_token_index.append(result.support_token_index)
            support_relation.append(result.support_relation)
            attention_weight.append(result.attention_weight)
            lengths = result.support_offsets[1:] - result.support_offsets[:-1]
            for length in lengths.tolist():
                support_offsets.append(support_offsets[-1] + int(length))
            token_uids.extend(result.token_uids)
            (
                root_time_kind,
                root_time_index_valid,
                root_time_seconds,
                root_time_valid,
                root_agent_index,
                root_agent_valid,
            ) = time_metadata[index]
            time_kind_values.extend([root_time_kind] * count)
            time_indices.extend([index if root_time_index_valid else -1] * count)
            # The actual time index is carried separately in the metadata tuple's
            # first slot only for kind; replace with each root record after pack.
            time_index_valid.extend([root_time_index_valid] * count)
            time_seconds.extend([root_time_seconds if root_time_valid else 0.0] * count)
            time_valid.extend([root_time_valid] * count)
            agent_indices.extend([root_agent_index if root_agent_valid else -1] * count)
            agent_valid.extend([root_agent_valid] * count)

        # Root index is not necessarily the native time index.  Callers patch the
        # packed time-index vector from their exact root records below.
        total = sum(result.token_count for result in nonempty)
        return ComposedEvidenceSet(
            interface_version=COMPOSED_EVIDENCE_INTERFACE_VERSION,
            embedding_dim=self.config.evidence_dim,
            semantic_dim=self.config.semantic_dim,
            embeddings=torch.cat(embeddings),
            semantic=torch.cat(semantic),
            valid=torch.ones((total,), dtype=torch.bool, device=device),
            root_index=torch.cat(root_index),
            evidence_type=torch.cat(evidence_type),
            source_modality_mask=torch.cat(modality_mask),
            time_kind=torch.tensor(time_kind_values, dtype=torch.int8, device=device),
            time_index=torch.tensor(time_indices, dtype=torch.int64, device=device),
            time_index_valid=torch.tensor(
                time_index_valid, dtype=torch.bool, device=device
            ),
            time_seconds=torch.tensor(time_seconds, dtype=torch.float64, device=device),
            time_valid=torch.tensor(time_valid, dtype=torch.bool, device=device),
            physical_agent_index=torch.tensor(
                agent_indices, dtype=torch.int64, device=device
            ),
            physical_agent_valid=torch.tensor(
                agent_valid, dtype=torch.bool, device=device
            ),
            geometry=ComposedGeometryBelief(
                kind=torch.cat(geometry_kind),
                parameters=torch.cat(geometry_parameters),
                parameter_valid=torch.cat(geometry_valid),
                composition_frame_index=torch.tensor(
                    geometry_frame, dtype=torch.int64, device=device
                ),
                transformed_to_composition_frame=torch.cat(geometry_transformed),
                composition_frame_table=frame_table,
            ),
            uncertainty=ComposedUncertainty(
                kind=torch.cat(uncertainty_kind),
                source_physical_known=torch.zeros(
                    (total,), dtype=torch.bool, device=device
                ),
                source_parameters=torch.zeros(
                    (total, UNCERTAINTY_PARAMETER_WIDTH),
                    dtype=torch.float32,
                    device=device,
                ),
                source_parameter_valid=torch.zeros(
                    (total, UNCERTAINTY_PARAMETER_WIDTH),
                    dtype=torch.bool,
                    device=device,
                ),
                learned_parameters=torch.cat(learned_uncertainty),
                learned_parameter_valid=torch.cat(learned_uncertainty_valid),
                calibration_transform_valid=torch.cat(calibration_valid),
            ),
            evidence_strength=torch.cat(quality)[:, 0],
            agreement_score=torch.cat(quality)[:, 1],
            conflict_score=torch.cat(quality)[:, 2],
            support_count=torch.cat(support_count),
            source_diversity=torch.cat(source_diversity),
            support_offsets=torch.tensor(
                support_offsets, dtype=torch.int64, device=device
            ),
            support_set_index=torch.cat(support_set_index),
            support_token_index=torch.cat(support_token_index),
            support_relation=torch.cat(support_relation),
            attention_weight=torch.cat(attention_weight),
            attention_weight_valid=torch.ones(
                (support_offsets[-1],), dtype=torch.bool, device=device
            ),
            token_uid_table=tuple(token_uids),
            upstream_set_names=_UPSTREAM_NAMES,
            upstream_sets=upstream_sets,
        )

    @staticmethod
    def _patch_exact_time_indices(
        evidence: ComposedEvidenceSet,
        native_time_indices: tuple[int, ...],
    ) -> ComposedEvidenceSet:
        if evidence.token_count == 0:
            return evidence
        values = torch.tensor(
            [native_time_indices[int(root)] for root in evidence.root_index.tolist()],
            dtype=torch.int64,
            device=evidence.root_index.device,
        )
        valid = values >= 0
        return replace(
            evidence,
            time_index=torch.where(valid, values, torch.full_like(values, -1)),
            time_index_valid=valid,
        )

    def forward(
        self, batch: CooperativeBatch, evidence: CooperativeLocalEvidence
    ) -> AgentEvidenceSet:
        batch = validated_inference_view(batch)
        validate_local_evidence(evidence)
        upstream_sets = (
            evidence.cameras,
            evidence.lidars,
            evidence.maps,
            evidence.traffic_signals,
        )
        if any(tokens.embedding_dim != self.config.evidence_dim for tokens in upstream_sets):
            raise ContractValidationError(
                "Frozen M2A width and M2B configured width must be identical"
            )

        agent_roots: list[AgentEvidenceRootRecord] = []
        agent_results: list[_RootResult | None] = []
        agent_times: list[tuple[int, bool, float, bool, int, bool]] = []
        token_start = 0
        batch_size, time_count = batch.temporal.valid.shape
        agent_batch_size, agent_time_count, agent_count = batch.agents.valid.shape
        if agent_batch_size != batch_size or agent_time_count != time_count:
            raise ContractValidationError("Agent and temporal batch axes disagree")
        for sample_index in range(batch_size):
            for time_index in range(time_count):
                if not bool(batch.temporal.valid[sample_index, time_index].item()):
                    continue
                time_kind, time_seconds = _time_metadata(
                    batch, sample_index, time_index
                )
                for agent_index in range(agent_count):
                    if not bool(
                        batch.agents.valid[sample_index, time_index, agent_index].item()
                        and batch.agents.physical[
                            sample_index, time_index, agent_index
                        ].item()
                    ):
                        continue
                    agent_uid = batch.agents.uid_table[sample_index][agent_index]
                    if agent_uid is None:
                        raise ContractValidationError("Physical agent UID is missing")
                    role_code = int(batch.agents.role[sample_index, agent_index].item())
                    if role_code not in (
                        int(AgentRoleCode.VEHICLE),
                        int(AgentRoleCode.INFRASTRUCTURE),
                    ):
                        raise ContractValidationError("Physical agent role is invalid")
                    root_uid = (
                        f"agent-root:{batch.identity.batch_uid}:sample:{sample_index}:"
                        f"canonical:{batch.identity.sample_uids[sample_index]}:"
                        f"time:{time_index}:agent:{agent_uid}"
                    )
                    frame = _agent_frame_id(
                        batch, sample_index, time_index, agent_index
                    )
                    routes: list[tuple[int, int]] = []
                    for set_index in (0, 1):
                        tokens = upstream_sets[set_index]
                        selected = torch.nonzero(
                            (tokens.sample_index == sample_index)
                            & tokens.time_index_valid
                            & (tokens.time_index == time_index)
                            & tokens.agent_valid
                            & (tokens.agent_index == agent_index),
                            as_tuple=False,
                        ).flatten()
                        routes.extend((set_index, int(value)) for value in selected.tolist())
                    result = None
                    if routes:
                        prepared = self._prepare_tokens(
                            batch,
                            upstream_sets,
                            routes,
                            role_code=role_code,
                            target_agent_frame=frame,
                        )
                        result = self._compose_root(
                            root_uid=root_uid,
                            prepared=prepared,
                            role_code=role_code,
                            require_calibrated_agent_geometry=True,
                        )
                    count = 0 if result is None else result.token_count
                    agent_roots.append(
                        AgentEvidenceRootRecord(
                            root_uid=root_uid,
                            sample_index=sample_index,
                            time_index=time_index,
                            time_kind=time_kind,
                            time_seconds=time_seconds,
                            agent_index=agent_index,
                            physical_agent_uid=agent_uid,
                            role_code=role_code,
                            receiver=bool(
                                batch.agents.receiver[
                                    sample_index, time_index, agent_index
                                ].item()
                            ),
                            composition_frame=frame,
                            capacity=self.config.physical_capacity,
                            token_start=token_start,
                            token_count=count,
                        )
                    )
                    agent_results.append(result)
                    agent_times.append(
                        (
                            int(time_kind),
                            True,
                            time_seconds if time_seconds is not None else 0.0,
                            time_seconds is not None,
                            agent_index,
                            True,
                        )
                    )
                    token_start += count

        agent_set = self._pack_results(
            results=tuple(agent_results),
            time_metadata=tuple(agent_times),
            upstream_sets=upstream_sets,
        )
        agent_set = self._patch_exact_time_indices(
            agent_set, tuple(root.time_index for root in agent_roots)
        )

        context_routes: dict[tuple[int, int], list[tuple[int, int]]] = {}
        for set_index in (2, 3):
            tokens = upstream_sets[set_index]
            for token_index in range(tokens.token_count):
                sample_index = int(tokens.sample_index[token_index].item())
                time_index = (
                    int(tokens.time_index[token_index].item())
                    if bool(tokens.time_index_valid[token_index].item())
                    else -1
                )
                context_routes.setdefault((sample_index, time_index), []).append(
                    (set_index, token_index)
                )
        context_roots: list[ContextEvidenceRootRecord] = []
        context_results: list[_RootResult | None] = []
        context_times: list[tuple[int, bool, float, bool, int, bool]] = []
        token_start = 0
        for sample_index, time_index in sorted(context_routes):
            time_kind, time_seconds = _time_metadata(batch, sample_index, time_index)
            root_uid = (
                f"context-root:{batch.identity.batch_uid}:sample:{sample_index}:"
                f"canonical:{batch.identity.sample_uids[sample_index]}:time:{time_index}"
            )
            composition_frame = (
                "geoproof-scene-context://"
                f"{batch.identity.sample_uids[sample_index]}/time/{time_index}"
            )
            prepared = self._prepare_tokens(
                batch,
                upstream_sets,
                context_routes[(sample_index, time_index)],
                role_code=int(AgentRoleCode.PADDING),
                target_agent_frame=None,
            )
            result = self._compose_root(
                root_uid=root_uid,
                prepared=prepared,
                role_code=int(AgentRoleCode.PADDING),
                require_calibrated_agent_geometry=False,
            )
            context_roots.append(
                ContextEvidenceRootRecord(
                    root_uid=root_uid,
                    sample_index=sample_index,
                    time_index=time_index,
                    time_kind=time_kind,
                    time_seconds=time_seconds,
                    composition_frame=composition_frame,
                    capacity=self.config.physical_capacity,
                    token_start=token_start,
                    token_count=result.token_count,
                )
            )
            context_results.append(result)
            context_times.append(
                (
                    int(time_kind),
                    time_index >= 0,
                    time_seconds if time_seconds is not None else 0.0,
                    time_seconds is not None,
                    -1,
                    False,
                )
            )
            token_start += result.token_count
        context_set = self._pack_results(
            results=tuple(context_results),
            time_metadata=tuple(context_times),
            upstream_sets=upstream_sets,
        )
        context_set = self._patch_exact_time_indices(
            context_set, tuple(root.time_index for root in context_roots)
        )
        return AgentEvidenceSet(
            interface_version=COMPOSED_EVIDENCE_INTERFACE_VERSION,
            agent_roots=tuple(agent_roots),
            agent_evidence=agent_set,
            context_roots=tuple(context_roots),
            context_evidence=context_set,
        )


__all__ = ["PhysicalEvidenceComposer"]
