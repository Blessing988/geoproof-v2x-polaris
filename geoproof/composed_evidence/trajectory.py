"""Track-first bounded hierarchy for trajectory-native evidence products."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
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
    TrackEvidenceRootRecord,
    TrajectoryEvidenceRootRecord,
    TrajectoryEvidenceSet,
    TrajectoryHierarchySupport,
)
from geoproof.exceptions import ContractValidationError
from geoproof.model_input.types import TrajectoryBatch
from geoproof.model_input.validation import validate_trajectory_batch
from geoproof.neural.common import StableStringEncoder
from geoproof.neural.types import (
    EvidenceModalityCode,
    EvidenceTokenSet,
    EvidenceTokenTypeCode,
    GeometryKindCode,
    TrajectoryLocalEvidence,
)
from geoproof.neural.validation import validate_local_evidence


_UPSTREAM_NAMES = ("trajectory", "map", "traffic_signal")
_NEURAL_SOURCE_IDENTITY_VERSION = "geoproof-trajectory-neural-source-v1"


class _NeuralSourceRoleCode(IntEnum):
    """Closed semantic roles allowed to condition trajectory-root M2B."""

    TRAJECTORY_STATE = 1
    MAP_CONTEXT = 2
    TRAFFIC_SIGNAL_CONTEXT = 3


@dataclass(frozen=True, slots=True)
class _NeuralSourceIdentity:
    """A learned-safe source identity with no dataset/provenance identifiers."""

    role: _NeuralSourceRoleCode
    modality: EvidenceModalityCode
    token_type: EvidenceTokenTypeCode
    geometry_kind: ComposedGeometryKindCode

    @classmethod
    def from_codes(
        cls,
        *,
        set_index: int,
        modality: int,
        token_type: int,
        geometry_kind: int,
    ) -> "_NeuralSourceIdentity":
        expected = {
            0: (
                _NeuralSourceRoleCode.TRAJECTORY_STATE,
                EvidenceModalityCode.TRAJECTORY,
                EvidenceTokenTypeCode.TRAJECTORY_STATE,
            ),
            1: (
                _NeuralSourceRoleCode.MAP_CONTEXT,
                EvidenceModalityCode.MAP,
                EvidenceTokenTypeCode.MAP_FEATURE,
            ),
            2: (
                _NeuralSourceRoleCode.TRAFFIC_SIGNAL_CONTEXT,
                EvidenceModalityCode.TRAFFIC_SIGNAL,
                EvidenceTokenTypeCode.TRAFFIC_SIGNAL_STATE,
            ),
        }.get(set_index)
        if expected is None:
            raise ContractValidationError(
                "Trajectory neural source identity received an unknown upstream set"
            )
        role, expected_modality, expected_token_type = expected
        try:
            observed_modality = EvidenceModalityCode(modality)
            observed_token_type = EvidenceTokenTypeCode(token_type)
            observed_geometry = ComposedGeometryKindCode(geometry_kind)
        except ValueError as error:
            raise ContractValidationError(
                "Trajectory neural source identity received an unknown typed code"
            ) from error
        if (
            observed_modality is not expected_modality
            or observed_token_type is not expected_token_type
        ):
            raise ContractValidationError(
                "Trajectory neural source role disagrees with its typed M2A channel"
            )
        return cls(
            role=role,
            modality=observed_modality,
            token_type=observed_token_type,
            geometry_kind=observed_geometry,
        )

    def stable_key(self) -> str:
        """Return only closed-vocabulary semantics, never a source identifier."""

        return (
            f"{_NEURAL_SOURCE_IDENTITY_VERSION}:"
            f"role:{self.role.name.lower()}:"
            f"modality:{self.modality.name.lower()}:"
            f"token_type:{self.token_type.name.lower()}:"
            f"geometry:{self.geometry_kind.name.lower()}"
        )


@dataclass(frozen=True, slots=True)
class _PreparedToken:
    set_index: int
    token_index: int
    source_index: int
    source_uid: str
    neural_source_identity: _NeuralSourceIdentity
    token_uid: str
    sample_index: int
    time_index: int
    time_index_valid: bool
    time_seconds: float
    time_valid: bool
    frame: str
    modality: int
    token_type: int
    evidence_type: int
    geometry_kind: int
    geometry_parameters: torch.Tensor
    geometry_parameter_valid: torch.Tensor
    uncertainty_kind: int
    conditioned_embedding: torch.Tensor


@dataclass(frozen=True, slots=True)
class _LevelResult:
    embeddings: torch.Tensor
    semantic: torch.Tensor
    evidence_type: torch.Tensor
    source_modality_mask: torch.Tensor
    time_kind: torch.Tensor
    time_index: torch.Tensor
    time_index_valid: torch.Tensor
    time_seconds: torch.Tensor
    time_valid: torch.Tensor
    geometry_kind: torch.Tensor
    geometry_parameters: torch.Tensor
    geometry_parameter_valid: torch.Tensor
    geometry_frames: tuple[str, ...]
    uncertainty_kind: torch.Tensor
    learned_uncertainty: torch.Tensor
    learned_uncertainty_valid: torch.Tensor
    quality: torch.Tensor
    support_count: torch.Tensor
    source_diversity: torch.Tensor
    support_offsets: torch.Tensor
    support_set_index: torch.Tensor
    support_token_index: torch.Tensor
    support_relation: torch.Tensor
    attention_weight: torch.Tensor
    attention_weight_valid: torch.Tensor
    token_uids: tuple[str, ...]
    hierarchy_parent_set_index: torch.Tensor | None = None
    hierarchy_parent_token_index: torch.Tensor | None = None
    hierarchy_attention_weight: torch.Tensor | None = None
    hierarchy_offsets: torch.Tensor | None = None

    @property
    def token_count(self) -> int:
        return int(self.embeddings.shape[0])


def _typed_geometry_batch(
    tokens: EvidenceTokenSet,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    device = tokens.embeddings.device
    count = tokens.token_count
    parameters = torch.zeros(
        (count, GEOMETRY_PARAMETER_WIDTH), dtype=torch.float64, device=device
    )
    valid = torch.zeros(
        (count, GEOMETRY_PARAMETER_WIDTH), dtype=torch.bool, device=device
    )
    kind = tokens.geometry.kind.to(dtype=torch.int64)
    output_kind = torch.zeros((count,), dtype=torch.int64, device=device)
    uncertainty_kind = torch.zeros((count,), dtype=torch.int64, device=device)
    trajectory = kind == int(GeometryKindCode.TRAJECTORY_POINT_STATE)
    parameters[trajectory, :6] = tokens.geometry.descriptor[trajectory, :6]
    valid[trajectory, :6] = tokens.geometry.descriptor_valid[trajectory, :6]
    output_kind[trajectory] = int(ComposedGeometryKindCode.TRAJECTORY_POINT_STATE)
    uncertainty_kind[trajectory] = int(
        ComposedUncertaintyKindCode.TRAJECTORY_STATE_2P5D
    )

    map_bounds = kind == int(GeometryKindCode.MAP_GEOMETRY_BOUNDS)
    if bool(map_bounds.any().item()):
        descriptor = tokens.geometry.descriptor[map_bounds]
        descriptor_valid = tokens.geometry.descriptor_valid[map_bounds, :6].all(dim=1)
        center = (descriptor[:, :3] + descriptor[:, 3:6]) / 2.0
        extent = (descriptor[:, 3:6] - descriptor[:, :3]).abs() / 2.0
        parameters[map_bounds, :6] = torch.cat((center, extent), dim=-1)
        valid[map_bounds, :6] = descriptor_valid.unsqueeze(-1).expand(-1, 6)
        parameters[map_bounds, :6] *= valid[map_bounds, :6].to(
            dtype=parameters.dtype
        )
    output_kind[map_bounds] = int(ComposedGeometryKindCode.MAP_SPATIAL_REGION)
    uncertainty_kind[map_bounds] = int(ComposedUncertaintyKindCode.SPATIAL_REGION)

    map_reference = kind == int(GeometryKindCode.MAP_REFERENCE_ONLY)
    output_kind[map_reference] = int(
        ComposedGeometryKindCode.REFERENCE_ONLY_CONTEXT
    )
    uncertainty_kind[map_reference] = int(
        ComposedUncertaintyKindCode.CONTEXT_NO_METRIC_GEOMETRY
    )

    signal = kind == int(GeometryKindCode.TRAFFIC_SIGNAL_POINT)
    parameters[signal, :3] = tokens.geometry.descriptor[signal, :3]
    valid[signal, :3] = tokens.geometry.descriptor_valid[signal, :3]
    output_kind[signal] = int(ComposedGeometryKindCode.SIGNAL_POINT)
    uncertainty_kind[signal] = int(
        ComposedUncertaintyKindCode.SIGNAL_POINT_2P5D
    )
    recognized = trajectory | map_bounds | map_reference | signal
    if not bool(recognized.all().item()):
        raise ContractValidationError("Unsupported trajectory-root M2A geometry kind")
    return output_kind, uncertainty_kind, parameters, valid


def _contiguous_temporal_plan(
    count: int, capacity: int, *, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    query_count = min(count, capacity)
    anchors: list[int] = []
    allowed = torch.zeros((query_count, count), dtype=torch.bool, device=device)
    relation = torch.zeros((query_count, count), dtype=torch.int8, device=device)
    for query in range(query_count):
        start = math.floor(query * count / query_count)
        end = math.floor((query + 1) * count / query_count)
        if end <= start:
            end = start + 1
        anchor = (start + end - 1) // 2
        anchors.append(anchor)
        allowed[query, start:end] = True
        relation[query, start:end] = int(
            CandidateSupportRelationCode.EXACT_ROUTED_CANDIDATE
        )
    return (
        torch.tensor(anchors, dtype=torch.int64, device=device),
        allowed,
        relation,
    )


def _modality_mask(modalities: torch.Tensor) -> int:
    result = 0
    for value in torch.unique(modalities, sorted=True).tolist():
        result |= 1 << int(value)
    return result


def _quality_structural(
    embeddings: torch.Tensor,
    modalities: torch.Tensor,
    source_diversity: int,
    *,
    precise_time_fraction: float,
    conservative_fraction: float,
) -> torch.Tensor:
    device = embeddings.device
    normalized = embeddings / embeddings.norm(dim=-1, keepdim=True).clamp_min(1.0e-6)
    dispersion = 1.0 - normalized.mean(dim=0).norm().clamp(max=1.0)
    mask = _modality_mask(modalities)
    presence = torch.tensor(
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
    return torch.cat(
        (
            torch.tensor(
                [
                    math.log1p(embeddings.shape[0]),
                    math.log1p(source_diversity),
                    float(torch.unique(modalities).numel()) / 5.0,
                ],
                dtype=torch.float32,
                device=device,
            ),
            presence,
            torch.tensor(
                [
                    conservative_fraction,
                    0.0,  # trajectory-native products do not claim calibration routes
                    precise_time_fraction,
                    float(dispersion.item()),
                ],
                dtype=torch.float32,
                device=device,
            ),
        )
    )


class TrajectoryEvidenceComposer(nn.Module):
    """Compose native tracks before bounded trajectory-scene interaction."""

    def __init__(self, config: ComposedEvidenceConfig) -> None:
        super().__init__()
        self.config = config
        self.activation_checkpointing_enabled = False
        temporal_capacity = max(config.max_track_segments, config.max_signal_segments)
        self.conditioner = GeometryTimeConditioner(config.evidence_dim)
        self.scene_conditioner = GeometryTimeConditioner(config.evidence_dim)
        self.frame_encoder = StableStringEncoder(config.evidence_dim)
        # This encoder consumes only _NeuralSourceIdentity.stable_key(); raw,
        # canonical, track, row, sample, and provenance identities stay in the
        # parallel support/provenance structures below.
        self.source_encoder = StableStringEncoder(config.evidence_dim)
        self.temporal_composer = RoutedEvidenceComposer(
            embedding_dim=config.evidence_dim,
            capacity=temporal_capacity,
            layer_count=config.trajectory_transformer_layers,
            attention_heads=config.attention_heads,
            ffn_dim=config.attention_ffn_dim,
            dropout=config.attention_dropout,
        )
        self.scene_composer = RoutedEvidenceComposer(
            embedding_dim=config.evidence_dim,
            capacity=config.trajectory_capacity,
            layer_count=config.trajectory_transformer_layers,
            attention_heads=config.attention_heads,
            ffn_dim=config.attention_ffn_dim,
            dropout=config.attention_dropout,
        )
        self.temporal_heads = ComposedOutputHeads(
            embedding_dim=config.evidence_dim, semantic_dim=config.semantic_dim
        )
        self.scene_heads = ComposedOutputHeads(
            embedding_dim=config.evidence_dim, semantic_dim=config.semantic_dim
        )

    def _prepare_all(
        self,
        upstream_sets: tuple[EvidenceTokenSet, ...],
    ) -> tuple[tuple[_PreparedToken, ...], ...]:
        sample_latest: dict[int, float] = {}
        for tokens in upstream_sets:
            sample_values = tokens.sample_index.detach().cpu().tolist()
            time_valid_values = tokens.time_valid.detach().cpu().tolist()
            time_values = tokens.time_seconds.detach().cpu().tolist()
            for sample_index, time_valid, value in zip(
                sample_values, time_valid_values, time_values, strict=True
            ):
                if time_valid:
                    sample_latest[sample_index] = max(
                        sample_latest.get(sample_index, -math.inf), value
                    )
        result: list[tuple[_PreparedToken, ...]] = []
        for set_index, tokens in enumerate(upstream_sets):
            count = tokens.token_count
            if count == 0:
                result.append(())
                continue
            device = tokens.embeddings.device
            (
                geometry_kind,
                uncertainty_kind,
                geometry_parameters,
                geometry_valid,
            ) = _typed_geometry_batch(tokens)
            sample_values = tokens.sample_index.detach().cpu().tolist()
            source_values = tokens.source_index.detach().cpu().tolist()
            time_index_values = tokens.time_index.detach().cpu().tolist()
            time_index_valid_values = (
                tokens.time_index_valid.detach().cpu().tolist()
            )
            time_values = tokens.time_seconds.detach().cpu().tolist()
            time_valid_values = tokens.time_valid.detach().cpu().tolist()
            modality_values = tokens.source_modality.detach().cpu().tolist()
            token_type_values = tokens.token_type.detach().cpu().tolist()
            frame_route_values = (
                tokens.geometry.coordinate_frame_index.detach().cpu().tolist()
            )
            relative_valid_values = [
                bool(valid and sample in sample_latest)
                for sample, valid in zip(
                    sample_values, time_valid_values, strict=True
                )
            ]
            relative_values = [
                value - sample_latest[sample] if valid else 0.0
                for sample, value, valid in zip(
                    sample_values,
                    time_values,
                    relative_valid_values,
                    strict=True,
                )
            ]
            numeric = torch.zeros(
                (count, CONDITION_NUMERIC_WIDTH),
                dtype=torch.float32,
                device=device,
            )
            descriptor = tokens.geometry.descriptor
            descriptor_valid = tokens.geometry.descriptor_valid
            safe = torch.where(
                descriptor_valid, descriptor, torch.zeros_like(descriptor)
            )
            numeric[:, :8] = (
                torch.sign(safe) * torch.log1p(torch.abs(safe))
            ).to(dtype=torch.float32)
            numeric[:, 8:16] = descriptor_valid.to(dtype=torch.float32)
            safe_geometry = torch.where(
                geometry_valid,
                geometry_parameters,
                torch.zeros_like(geometry_parameters),
            )
            numeric[:, 16:32] = (
                torch.sign(safe_geometry) * torch.log1p(torch.abs(safe_geometry))
            ).to(dtype=torch.float32)
            numeric[:, 32:48] = geometry_valid.to(dtype=torch.float32)
            conditioned = checkpoint_tensor_module(
                self.conditioner,
                tokens.embeddings,
                enabled=self.activation_checkpointing_enabled,
                numeric=numeric,
                modality=tokens.source_modality.to(dtype=torch.int64),
                geometry_kind=geometry_kind,
                token_type=tokens.token_type.to(dtype=torch.int64),
                role=torch.zeros((count,), dtype=torch.int64, device=device),
                time_seconds=tokens.time_seconds,
                time_valid=tokens.time_valid,
                relative_time_seconds=torch.tensor(
                    relative_values,
                    dtype=torch.float64,
                    device=device,
                ),
                relative_time_valid=torch.tensor(
                    relative_valid_values,
                    dtype=torch.bool,
                    device=device,
                ),
            )
            frames = [
                tokens.geometry.coordinate_frame_table[index]
                for index in frame_route_values
            ]
            source_uids = [tokens.sources[index].source_uid for index in source_values]
            geometry_kind_values = geometry_kind.detach().cpu().tolist()
            neural_source_identities = [
                _NeuralSourceIdentity.from_codes(
                    set_index=set_index,
                    modality=int(modality_values[index]),
                    token_type=int(token_type_values[index]),
                    geometry_kind=int(geometry_kind_values[index]),
                )
                for index in range(count)
            ]
            conditioned = conditioned + self.frame_encoder(
                frames, device=device
            ).to(dtype=conditioned.dtype)
            conditioned = conditioned + self.source_encoder(
                [identity.stable_key() for identity in neural_source_identities],
                device=device,
            ).to(dtype=conditioned.dtype)
            evidence_type = (
                int(ComposedEvidenceTypeCode.TRACK_TEMPORAL)
                if set_index == 0
                else (
                    int(ComposedEvidenceTypeCode.MAP_CONTEXT)
                    if set_index == 1
                    else int(ComposedEvidenceTypeCode.SIGNAL_CONTEXT)
                )
            )
            uncertainty_kind_values = uncertainty_kind.detach().cpu().tolist()
            prepared_rows = []
            for index in range(count):
                source_index = int(source_values[index])
                prepared_rows.append(
                    _PreparedToken(
                        set_index=set_index,
                        token_index=index,
                        source_index=source_index,
                        source_uid=source_uids[index],
                        neural_source_identity=neural_source_identities[index],
                        token_uid=tokens.token_uid_table[index],
                        sample_index=int(sample_values[index]),
                        time_index=int(time_index_values[index]),
                        time_index_valid=bool(time_index_valid_values[index]),
                        time_seconds=float(time_values[index]),
                        time_valid=bool(time_valid_values[index]),
                        frame=frames[index],
                        modality=int(modality_values[index]),
                        token_type=int(token_type_values[index]),
                        evidence_type=evidence_type,
                        geometry_kind=int(geometry_kind_values[index]),
                        geometry_parameters=geometry_parameters[index],
                        geometry_parameter_valid=geometry_valid[index],
                        uncertainty_kind=int(uncertainty_kind_values[index]),
                        conditioned_embedding=conditioned[index],
                    )
                )
            result.append(tuple(prepared_rows))
        return tuple(result)

    def _compose_direct_group(
        self,
        *,
        root_uid: str,
        tokens: tuple[_PreparedToken, ...],
        capacity: int,
    ) -> _LevelResult:
        device = tokens[0].conditioned_embedding.device
        keys = torch.stack([token.conditioned_embedding for token in tokens])
        anchors, allowed, relation = _contiguous_temporal_plan(
            len(tokens), capacity, device=device
        )
        embeddings, attention = checkpoint_tensor_module(
            self.temporal_composer,
            keys,
            enabled=self.activation_checkpointing_enabled,
            anchor_index=anchors,
            candidate_allowed=allowed,
        )
        support_offsets = [0]
        support_set_index: list[int] = []
        support_token_index: list[int] = []
        support_relation: list[int] = []
        attention_weight: list[torch.Tensor] = []
        support_count: list[int] = []
        source_diversity: list[int] = []
        modality_masks: list[int] = []
        structural: list[torch.Tensor] = []
        for query in range(embeddings.shape[0]):
            candidates = torch.nonzero(allowed[query], as_tuple=False).flatten()
            modalities = torch.tensor(
                [tokens[index].modality for index in candidates.tolist()],
                dtype=torch.int64,
                device=device,
            )
            diversity = len(
                {
                    (tokens[index].set_index, tokens[index].source_index)
                    for index in candidates.tolist()
                }
            )
            support_count.append(int(candidates.numel()))
            source_diversity.append(diversity)
            modality_masks.append(_modality_mask(modalities))
            structural.append(
                _quality_structural(
                    keys[candidates],
                    modalities,
                    diversity,
                    precise_time_fraction=sum(
                        tokens[index].time_valid for index in candidates.tolist()
                    )
                    / int(candidates.numel()),
                    conservative_fraction=0.0,
                )
            )
            for candidate in candidates.tolist():
                support_set_index.append(tokens[candidate].set_index)
                support_token_index.append(tokens[candidate].token_index)
                support_relation.append(int(relation[query, candidate].item()))
                attention_weight.append(attention[query, candidate])
            support_offsets.append(len(support_token_index))
        semantic, quality, raw_uncertainty = self.temporal_heads(
            embeddings, torch.stack(structural).reshape(-1, QUALITY_STRUCTURAL_WIDTH)
        )
        anchor_uncertainty = torch.tensor(
            [tokens[index].uncertainty_kind for index in anchors.tolist()],
            dtype=torch.int8,
            device=device,
        )
        anchor_geometry_valid = torch.stack(
            [tokens[index].geometry_parameter_valid for index in anchors.tolist()]
        )
        learned, learned_valid = parameterize_typed_uncertainty(
            raw_uncertainty,
            anchor_uncertainty,
            anchor_geometry_valid,
            epsilon=self.config.covariance_epsilon,
        )
        return _LevelResult(
            embeddings=embeddings,
            semantic=semantic,
            evidence_type=torch.tensor(
                [tokens[index].evidence_type for index in anchors.tolist()],
                dtype=torch.int8,
                device=device,
            ),
            source_modality_mask=torch.tensor(
                modality_masks, dtype=torch.int16, device=device
            ),
            time_kind=torch.tensor(
                [
                    int(
                        EvidenceTimeKindCode.PRECISE_SECONDS
                        if tokens[index].time_valid
                        else EvidenceTimeKindCode.MISSING
                    )
                    for index in anchors.tolist()
                ],
                dtype=torch.int8,
                device=device,
            ),
            time_index=torch.tensor(
                [
                    tokens[index].time_index
                    if tokens[index].time_index_valid
                    else -1
                    for index in anchors.tolist()
                ],
                dtype=torch.int64,
                device=device,
            ),
            time_index_valid=torch.tensor(
                [tokens[index].time_index_valid for index in anchors.tolist()],
                dtype=torch.bool,
                device=device,
            ),
            time_seconds=torch.tensor(
                [
                    tokens[index].time_seconds if tokens[index].time_valid else 0.0
                    for index in anchors.tolist()
                ],
                dtype=torch.float64,
                device=device,
            ),
            time_valid=torch.tensor(
                [tokens[index].time_valid for index in anchors.tolist()],
                dtype=torch.bool,
                device=device,
            ),
            geometry_kind=torch.tensor(
                [tokens[index].geometry_kind for index in anchors.tolist()],
                dtype=torch.int8,
                device=device,
            ),
            geometry_parameters=torch.stack(
                [tokens[index].geometry_parameters for index in anchors.tolist()]
            ),
            geometry_parameter_valid=anchor_geometry_valid,
            geometry_frames=tuple(tokens[index].frame for index in anchors.tolist()),
            uncertainty_kind=anchor_uncertainty,
            learned_uncertainty=learned,
            learned_uncertainty_valid=learned_valid,
            quality=quality,
            support_count=torch.tensor(
                support_count, dtype=torch.int64, device=device
            ),
            source_diversity=torch.tensor(
                source_diversity, dtype=torch.int64, device=device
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
            attention_weight_valid=torch.ones(
                (len(attention_weight),), dtype=torch.bool, device=device
            ),
            token_uids=tuple(
                f"{root_uid}:slot:{slot:03d}:anchor:{tokens[anchor].token_uid}"
                for slot, anchor in enumerate(anchors.tolist())
            ),
        )

    def _pack_level(
        self,
        results: tuple[_LevelResult | None, ...],
        upstream_sets: tuple[EvidenceTokenSet, ...],
    ) -> ComposedEvidenceSet:
        reference = upstream_sets[0].embeddings
        device = reference.device
        dtype = reference.dtype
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
        frames = tuple(
            sorted({frame for result in nonempty for frame in result.geometry_frames})
        )
        frame_index = {frame: index for index, frame in enumerate(frames)}
        support_offsets = [0]
        root_indices: list[torch.Tensor] = []
        geometry_frames: list[int] = []
        token_uids: list[str] = []
        for root_index, result in enumerate(results):
            if result is None:
                continue
            root_indices.append(
                torch.full(
                    (result.token_count,), root_index, dtype=torch.int64, device=device
                )
            )
            geometry_frames.extend(frame_index[frame] for frame in result.geometry_frames)
            token_uids.extend(result.token_uids)
            lengths = result.support_offsets[1:] - result.support_offsets[:-1]
            for length in lengths.tolist():
                support_offsets.append(support_offsets[-1] + int(length))
        total = sum(result.token_count for result in nonempty)
        concatenate = lambda name: torch.cat(  # noqa: E731
            [getattr(result, name) for result in nonempty]
        )
        return ComposedEvidenceSet(
            interface_version=COMPOSED_EVIDENCE_INTERFACE_VERSION,
            embedding_dim=self.config.evidence_dim,
            semantic_dim=self.config.semantic_dim,
            embeddings=concatenate("embeddings"),
            semantic=concatenate("semantic"),
            valid=torch.ones((total,), dtype=torch.bool, device=device),
            root_index=torch.cat(root_indices),
            evidence_type=concatenate("evidence_type"),
            source_modality_mask=concatenate("source_modality_mask"),
            time_kind=concatenate("time_kind"),
            time_index=concatenate("time_index"),
            time_index_valid=concatenate("time_index_valid"),
            time_seconds=concatenate("time_seconds"),
            time_valid=concatenate("time_valid"),
            physical_agent_index=torch.full(
                (total,), -1, dtype=torch.int64, device=device
            ),
            physical_agent_valid=torch.zeros(
                (total,), dtype=torch.bool, device=device
            ),
            geometry=ComposedGeometryBelief(
                kind=concatenate("geometry_kind"),
                parameters=concatenate("geometry_parameters"),
                parameter_valid=concatenate("geometry_parameter_valid"),
                composition_frame_index=torch.tensor(
                    geometry_frames, dtype=torch.int64, device=device
                ),
                transformed_to_composition_frame=torch.zeros(
                    (total,), dtype=torch.bool, device=device
                ),
                composition_frame_table=frames,
            ),
            uncertainty=ComposedUncertainty(
                kind=concatenate("uncertainty_kind"),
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
                learned_parameters=concatenate("learned_uncertainty"),
                learned_parameter_valid=concatenate("learned_uncertainty_valid"),
                calibration_transform_valid=torch.zeros(
                    (total,), dtype=torch.bool, device=device
                ),
            ),
            evidence_strength=concatenate("quality")[:, 0],
            agreement_score=concatenate("quality")[:, 1],
            conflict_score=concatenate("quality")[:, 2],
            support_count=concatenate("support_count"),
            source_diversity=concatenate("source_diversity"),
            support_offsets=torch.tensor(
                support_offsets, dtype=torch.int64, device=device
            ),
            support_set_index=concatenate("support_set_index"),
            support_token_index=concatenate("support_token_index"),
            support_relation=concatenate("support_relation"),
            attention_weight=concatenate("attention_weight"),
            attention_weight_valid=concatenate("attention_weight_valid"),
            token_uid_table=tuple(token_uids),
            upstream_set_names=_UPSTREAM_NAMES,
            upstream_sets=upstream_sets,
        )

    @staticmethod
    def _leaf_edges(
        evidence: ComposedEvidenceSet, token_index: int
    ) -> tuple[tuple[int, int], ...]:
        start = int(evidence.support_offsets[token_index].item())
        end = int(evidence.support_offsets[token_index + 1].item())
        return tuple(
            (
                int(evidence.support_set_index[edge].item()),
                int(evidence.support_token_index[edge].item()),
            )
            for edge in range(start, end)
        )

    def _compose_scene(
        self,
        *,
        root_uid: str,
        sample_index: int,
        track_evidence: ComposedEvidenceSet,
        context_evidence: ComposedEvidenceSet,
    ) -> _LevelResult | None:
        parent_routes: list[tuple[int, int]] = []
        for parent_set, parent in enumerate((track_evidence, context_evidence)):
            for token_index in range(parent.token_count):
                leaves = self._leaf_edges(parent, token_index)
                if any(
                    int(parent.upstream_sets[set_index].sample_index[leaf].item())
                    == sample_index
                    for set_index, leaf in leaves
                ):
                    if not all(
                        int(parent.upstream_sets[set_index].sample_index[leaf].item())
                        == sample_index
                        for set_index, leaf in leaves
                    ):
                        raise ContractValidationError(
                            "An intermediate trajectory token crosses canonical roots"
                        )
                    parent_routes.append((parent_set, token_index))
        if not parent_routes:
            return None
        device = track_evidence.embeddings.device
        parents = (track_evidence, context_evidence)
        keys = torch.stack(
            [parents[parent_set].embeddings[index] for parent_set, index in parent_routes]
        )
        geometry_kind = torch.tensor(
            [
                int(parents[parent_set].geometry.kind[index].item())
                for parent_set, index in parent_routes
            ],
            dtype=torch.int64,
            device=device,
        )
        geometry_parameters = torch.stack(
            [
                parents[parent_set].geometry.parameters[index]
                for parent_set, index in parent_routes
            ]
        )
        geometry_valid = torch.stack(
            [
                parents[parent_set].geometry.parameter_valid[index]
                for parent_set, index in parent_routes
            ]
        )
        modality = torch.tensor(
            [
                int(EvidenceModalityCode.TRAJECTORY)
                if parent_set == 0
                else (
                    int(EvidenceModalityCode.MAP)
                    if int(parents[parent_set].evidence_type[index].item())
                    == int(ComposedEvidenceTypeCode.MAP_CONTEXT)
                    else int(EvidenceModalityCode.TRAFFIC_SIGNAL)
                )
                for parent_set, index in parent_routes
            ],
            dtype=torch.int64,
            device=device,
        )
        time_seconds = torch.tensor(
            [
                float(parents[parent_set].time_seconds[index].item())
                for parent_set, index in parent_routes
            ],
            dtype=torch.float64,
            device=device,
        )
        time_valid = torch.tensor(
            [
                bool(parents[parent_set].time_valid[index].item())
                for parent_set, index in parent_routes
            ],
            dtype=torch.bool,
            device=device,
        )
        latest = (
            time_seconds[time_valid].max()
            if bool(time_valid.any().item())
            else time_seconds.new_tensor(0.0)
        )
        relative = torch.where(time_valid, time_seconds - latest, torch.zeros_like(time_seconds))
        numeric = torch.zeros(
            (len(parent_routes), CONDITION_NUMERIC_WIDTH),
            dtype=torch.float32,
            device=device,
        )
        safe = torch.where(geometry_valid, geometry_parameters, torch.zeros_like(geometry_parameters))
        numeric[:, :16] = (
            torch.sign(safe) * torch.log1p(torch.abs(safe))
        ).to(dtype=torch.float32)
        numeric[:, 16:32] = geometry_valid.to(dtype=torch.float32)
        numeric[:, 32] = torch.tensor(
            [
                math.log1p(int(parents[parent_set].support_count[index].item()))
                for parent_set, index in parent_routes
            ],
            dtype=torch.float32,
            device=device,
        )
        frames = [
            parents[parent_set].geometry.composition_frame_table[
                int(parents[parent_set].geometry.composition_frame_index[index].item())
            ]
            for parent_set, index in parent_routes
        ]
        conditioned = checkpoint_tensor_module(
            self.scene_conditioner,
            keys,
            enabled=self.activation_checkpointing_enabled,
            numeric=numeric,
            modality=modality,
            geometry_kind=geometry_kind,
            token_type=torch.tensor(
                [
                    int(parents[parent_set].evidence_type[index].item())
                    for parent_set, index in parent_routes
                ],
                dtype=torch.int64,
                device=device,
            ),
            role=torch.zeros((len(parent_routes),), dtype=torch.int64, device=device),
            time_seconds=time_seconds,
            time_valid=time_valid,
            relative_time_seconds=relative,
            relative_time_valid=time_valid,
        )
        conditioned = conditioned + self.frame_encoder(frames, device=device).to(
            dtype=conditioned.dtype
        )
        source_key = torch.tensor(
            [
                (parent_set << 48)
                + int(parents[parent_set].root_index[index].item())
                for parent_set, index in parent_routes
            ],
            dtype=torch.int64,
            device=device,
        )
        plan = build_geometry_candidate_plan(
            modality=modality,
            kind=geometry_kind,
            parameters=geometry_parameters,
            parameter_valid=geometry_valid,
            source_key=source_key,
            capacity=self.config.trajectory_capacity,
            strategy=self.config.routing_strategy,
            optional_topk=self.config.routed_optional_topk,
            angular_margin_radians=self.config.camera_lidar_angular_margin_radians,
        )
        embeddings, hierarchy_attention = checkpoint_tensor_module(
            self.scene_composer,
            conditioned,
            enabled=self.activation_checkpointing_enabled,
            anchor_index=plan.anchor_index,
            candidate_allowed=plan.candidate_allowed,
        )

        support_offsets = [0]
        leaf_set: list[int] = []
        leaf_token: list[int] = []
        support_count: list[int] = []
        source_diversity: list[int] = []
        modality_masks: list[int] = []
        structural: list[torch.Tensor] = []
        hierarchy_parent_set: list[int] = []
        hierarchy_parent_token: list[int] = []
        hierarchy_weights: list[torch.Tensor] = []
        hierarchy_offsets = [0]
        for query in range(embeddings.shape[0]):
            candidates = torch.nonzero(
                plan.candidate_allowed[query], as_tuple=False
            ).flatten()
            leaves: set[tuple[int, int]] = set()
            for candidate in candidates.tolist():
                parent_set, parent_token = parent_routes[candidate]
                hierarchy_parent_set.append(parent_set)
                hierarchy_parent_token.append(parent_token)
                hierarchy_weights.append(hierarchy_attention[query, candidate])
                leaves.update(self._leaf_edges(parents[parent_set], parent_token))
            hierarchy_offsets.append(len(hierarchy_parent_token))
            ordered_leaves = sorted(leaves)
            leaf_set.extend(value[0] for value in ordered_leaves)
            leaf_token.extend(value[1] for value in ordered_leaves)
            support_offsets.append(len(leaf_token))
            support_count.append(len(ordered_leaves))
            modalities = torch.tensor(
                [
                    int(
                        track_evidence.upstream_sets[set_index].source_modality[
                            token_index
                        ].item()
                    )
                    for set_index, token_index in ordered_leaves
                ],
                dtype=torch.int64,
                device=device,
            )
            modality_masks.append(_modality_mask(modalities))
            source_diversity_value = len(
                {
                    (
                        set_index,
                        int(
                            track_evidence.upstream_sets[set_index].source_index[
                                token_index
                            ].item()
                        ),
                    )
                    for set_index, token_index in ordered_leaves
                }
            )
            source_diversity.append(source_diversity_value)
            relations = plan.candidate_relation[query, candidates]
            structural.append(
                _quality_structural(
                    conditioned[candidates],
                    modality[candidates],
                    source_diversity_value,
                    precise_time_fraction=float(
                        time_valid[candidates].to(dtype=torch.float32).mean().item()
                    ),
                    conservative_fraction=float(
                        (
                            relations
                            == int(
                                CandidateSupportRelationCode.CONSERVATIVE_GEOMETRIC_CANDIDATE
                            )
                        )
                        .to(dtype=torch.float32)
                        .mean()
                        .item()
                    ),
                )
            )
        semantic, quality, raw_uncertainty = self.scene_heads(
            embeddings, torch.stack(structural).reshape(-1, QUALITY_STRUCTURAL_WIDTH)
        )
        anchor_uncertainty_kind = torch.tensor(
            [
                int(parents[parent_routes[index][0]].uncertainty.kind[parent_routes[index][1]].item())
                for index in plan.anchor_index.tolist()
            ],
            dtype=torch.int8,
            device=device,
        )
        anchor_geometry_valid = geometry_valid[plan.anchor_index]
        learned, learned_valid = parameterize_typed_uncertainty(
            raw_uncertainty,
            anchor_uncertainty_kind,
            anchor_geometry_valid,
            epsilon=self.config.covariance_epsilon,
        )
        edge_count = len(leaf_token)
        return _LevelResult(
            embeddings=embeddings,
            semantic=semantic,
            evidence_type=torch.full(
                (embeddings.shape[0],),
                int(ComposedEvidenceTypeCode.TRAJECTORY_SCENE),
                dtype=torch.int8,
                device=device,
            ),
            source_modality_mask=torch.tensor(
                modality_masks, dtype=torch.int16, device=device
            ),
            time_kind=torch.tensor(
                [
                    int(
                        EvidenceTimeKindCode.PRECISE_SECONDS
                        if bool(time_valid[index].item())
                        else EvidenceTimeKindCode.MISSING
                    )
                    for index in plan.anchor_index.tolist()
                ],
                dtype=torch.int8,
                device=device,
            ),
            time_index=torch.tensor(
                [
                    int(parents[parent_routes[index][0]].time_index[parent_routes[index][1]].item())
                    if bool(
                        parents[parent_routes[index][0]].time_index_valid[
                            parent_routes[index][1]
                        ].item()
                    )
                    else -1
                    for index in plan.anchor_index.tolist()
                ],
                dtype=torch.int64,
                device=device,
            ),
            time_index_valid=torch.tensor(
                [
                    bool(
                        parents[parent_routes[index][0]].time_index_valid[
                            parent_routes[index][1]
                        ].item()
                    )
                    for index in plan.anchor_index.tolist()
                ],
                dtype=torch.bool,
                device=device,
            ),
            time_seconds=time_seconds[plan.anchor_index],
            time_valid=time_valid[plan.anchor_index],
            geometry_kind=geometry_kind[plan.anchor_index].to(dtype=torch.int8),
            geometry_parameters=geometry_parameters[plan.anchor_index],
            geometry_parameter_valid=anchor_geometry_valid,
            geometry_frames=tuple(frames[index] for index in plan.anchor_index.tolist()),
            uncertainty_kind=anchor_uncertainty_kind,
            learned_uncertainty=learned,
            learned_uncertainty_valid=learned_valid,
            quality=quality,
            support_count=torch.tensor(
                support_count, dtype=torch.int64, device=device
            ),
            source_diversity=torch.tensor(
                source_diversity, dtype=torch.int64, device=device
            ),
            support_offsets=torch.tensor(
                support_offsets, dtype=torch.int64, device=device
            ),
            support_set_index=torch.tensor(leaf_set, dtype=torch.int16, device=device),
            support_token_index=torch.tensor(
                leaf_token, dtype=torch.int64, device=device
            ),
            support_relation=torch.full(
                (edge_count,),
                int(CandidateSupportRelationCode.TRANSITIVE_EXACT_COMPUTATIONAL),
                dtype=torch.int8,
                device=device,
            ),
            attention_weight=torch.zeros(
                (edge_count,), dtype=embeddings.dtype, device=device
            ),
            attention_weight_valid=torch.zeros(
                (edge_count,), dtype=torch.bool, device=device
            ),
            token_uids=tuple(
                f"{root_uid}:slot:{slot:03d}:anchor-parent:"
                f"{parent_routes[anchor][0]}:{parent_routes[anchor][1]}"
                for slot, anchor in enumerate(plan.anchor_index.tolist())
            ),
            hierarchy_parent_set_index=torch.tensor(
                hierarchy_parent_set, dtype=torch.int8, device=device
            ),
            hierarchy_parent_token_index=torch.tensor(
                hierarchy_parent_token, dtype=torch.int64, device=device
            ),
            hierarchy_attention_weight=torch.stack(hierarchy_weights).to(
                dtype=embeddings.dtype
            ),
            hierarchy_offsets=torch.tensor(
                hierarchy_offsets, dtype=torch.int64, device=device
            ),
        )

    def forward(
        self, batch: TrajectoryBatch, evidence: TrajectoryLocalEvidence
    ) -> TrajectoryEvidenceSet:
        validate_trajectory_batch(batch)
        validate_local_evidence(evidence)
        upstream_sets = (evidence.trajectories, evidence.maps, evidence.traffic_signals)
        if any(tokens.embedding_dim != self.config.evidence_dim for tokens in upstream_sets):
            raise ContractValidationError(
                "Frozen M2A width and M2B configured width must be identical"
            )
        prepared = self._prepare_all(upstream_sets)

        trajectory_token_by_state: dict[int, int] = {}
        for token_index, source_index in enumerate(evidence.trajectories.source_index.tolist()):
            state_index = evidence.trajectories.sources[source_index].source_record_index
            if state_index in trajectory_token_by_state:
                raise ContractValidationError("A trajectory state emitted duplicate M2A tokens")
            trajectory_token_by_state[state_index] = token_index
        track_roots: list[TrackEvidenceRootRecord] = []
        track_results: list[_LevelResult | None] = []
        token_start = 0
        state_groups: dict[tuple[int, int], list[int]] = {}
        for state_index, (scene_index, track_index) in enumerate(
            zip(
                batch.trajectories.state_scene_index.detach().cpu().tolist(),
                batch.trajectories.state_track_index.detach().cpu().tolist(),
                strict=True,
            )
        ):
            state_groups.setdefault((scene_index, track_index), []).append(state_index)
        for track in batch.trajectories.tracks:
            state_indices = state_groups.get(
                (track.batch_index, track.packed_track_index), []
            )
            if not state_indices:
                raise ContractValidationError(
                    "A declared native track has no authoritative states"
                )
            routes = [trajectory_token_by_state[index] for index in state_indices]
            track_tokens = tuple(prepared[0][index] for index in routes)
            frames = {token.frame for token in track_tokens}
            if len(frames) != 1:
                raise ContractValidationError(
                    "A native track spans untransformable coordinate frames"
                )
            root_uid = (
                f"track-root:{batch.identity.batch_uid}:sample:{track.batch_index}:"
                f"canonical:{batch.identity.sample_uids[track.batch_index]}:"
                f"track:{track.canonical_track_uid}"
            )
            result = self._compose_direct_group(
                root_uid=root_uid,
                tokens=track_tokens,
                capacity=self.config.max_track_segments,
            )
            track_roots.append(
                TrackEvidenceRootRecord(
                    root_uid=root_uid,
                    sample_index=track.batch_index,
                    packed_track_index=track.packed_track_index,
                    canonical_track_uid=track.canonical_track_uid,
                    native_track_uid=track.native_track_uid,
                    authoritative=track.authoritative,
                    coordinate_frame=next(iter(frames)),
                    capacity=self.config.max_track_segments,
                    token_start=token_start,
                    token_count=result.token_count,
                )
            )
            track_results.append(result)
            token_start += result.token_count
        track_evidence = self._pack_level(tuple(track_results), upstream_sets)

        context_roots: list[ContextEvidenceRootRecord] = []
        context_results: list[_LevelResult | None] = []
        token_start = 0
        for token_index, token in enumerate(prepared[1]):
            root_uid = (
                f"map-context-root:{batch.identity.batch_uid}:sample:{token.sample_index}:"
                f"source:{token.source_uid}"
            )
            result = self._compose_direct_group(
                root_uid=root_uid, tokens=(token,), capacity=1
            )
            context_roots.append(
                ContextEvidenceRootRecord(
                    root_uid=root_uid,
                    sample_index=token.sample_index,
                    time_index=token.time_index if token.time_index_valid else -1,
                    time_kind=(
                        EvidenceTimeKindCode.PRECISE_SECONDS
                        if token.time_valid
                        else EvidenceTimeKindCode.MISSING
                    ),
                    time_seconds=token.time_seconds if token.time_valid else None,
                    composition_frame=token.frame,
                    capacity=1,
                    token_start=token_start,
                    token_count=result.token_count,
                )
            )
            context_results.append(result)
            token_start += result.token_count

        signal_groups: dict[tuple[int, str], list[int]] = {}
        for token_index, token in enumerate(prepared[2]):
            source = evidence.traffic_signals.sources[token.source_index]
            signal_record = batch.signals.records[source.source_record_index]
            signal_groups.setdefault(
                (signal_record.batch_index, signal_record.signal_uid), []
            ).append(token_index)
        for (sample_index, signal_uid), token_indices in sorted(signal_groups.items()):
            signal_tokens = tuple(prepared[2][index] for index in token_indices)
            frames = {token.frame for token in signal_tokens}
            if len(frames) != 1:
                raise ContractValidationError(
                    "A native signal identity spans untransformable coordinate frames"
                )
            root_uid = (
                f"signal-context-root:{batch.identity.batch_uid}:sample:{sample_index}:"
                f"canonical:{batch.identity.sample_uids[sample_index]}:"
                f"signal:{signal_uid}"
            )
            result = self._compose_direct_group(
                root_uid=root_uid,
                tokens=signal_tokens,
                capacity=self.config.max_signal_segments,
            )
            shared_time_index = {
                token.time_index for token in signal_tokens if token.time_index_valid
            }
            root_time_index = (
                next(iter(shared_time_index)) if len(shared_time_index) == 1 else -1
            )
            context_roots.append(
                ContextEvidenceRootRecord(
                    root_uid=root_uid,
                    sample_index=sample_index,
                    time_index=root_time_index,
                    time_kind=EvidenceTimeKindCode.MISSING,
                    time_seconds=None,
                    composition_frame=next(iter(frames)),
                    capacity=self.config.max_signal_segments,
                    token_start=token_start,
                    token_count=result.token_count,
                )
            )
            context_results.append(result)
            token_start += result.token_count
        context_evidence = self._pack_level(tuple(context_results), upstream_sets)

        scene_roots: list[TrajectoryEvidenceRootRecord] = []
        scene_results: list[_LevelResult | None] = []
        token_start = 0
        hierarchy_offsets = [0]
        hierarchy_parent_set: list[torch.Tensor] = []
        hierarchy_parent_token: list[torch.Tensor] = []
        hierarchy_relation: list[torch.Tensor] = []
        hierarchy_attention: list[torch.Tensor] = []
        for sample_index, source_root_uid in enumerate(batch.identity.source_root_uids):
            root_uid = (
                f"trajectory-scene-root:{batch.identity.batch_uid}:sample:{sample_index}:"
                f"canonical:{source_root_uid}"
            )
            result = self._compose_scene(
                root_uid=root_uid,
                sample_index=sample_index,
                track_evidence=track_evidence,
                context_evidence=context_evidence,
            )
            count = 0 if result is None else result.token_count
            scene_roots.append(
                TrajectoryEvidenceRootRecord(
                    root_uid=root_uid,
                    sample_index=sample_index,
                    source_root_uid=source_root_uid,
                    composition_frame=f"geoproof-trajectory-scene://{source_root_uid}",
                    capacity=self.config.trajectory_capacity,
                    token_start=token_start,
                    token_count=count,
                )
            )
            scene_results.append(result)
            if result is not None:
                if (
                    result.hierarchy_parent_set_index is None
                    or result.hierarchy_parent_token_index is None
                    or result.hierarchy_attention_weight is None
                    or result.hierarchy_offsets is None
                ):
                    raise ContractValidationError("Trajectory hierarchy routes are missing")
                hierarchy_parent_set.append(result.hierarchy_parent_set_index)
                hierarchy_parent_token.append(result.hierarchy_parent_token_index)
                hierarchy_attention.append(result.hierarchy_attention_weight)
                lengths = result.hierarchy_offsets[1:] - result.hierarchy_offsets[:-1]
                for length in lengths.tolist():
                    hierarchy_offsets.append(hierarchy_offsets[-1] + int(length))
                hierarchy_relation.append(
                    torch.full(
                        result.hierarchy_parent_set_index.shape,
                        int(CandidateSupportRelationCode.EXACT_ROUTED_CANDIDATE),
                        dtype=torch.int8,
                        device=track_evidence.embeddings.device,
                    )
                )
            token_start += count
        scene_evidence = self._pack_level(tuple(scene_results), upstream_sets)
        device = track_evidence.embeddings.device
        dtype = track_evidence.embeddings.dtype
        hierarchy = TrajectoryHierarchySupport(
            offsets=torch.tensor(hierarchy_offsets, dtype=torch.int64, device=device),
            parent_set_index=(
                torch.cat(hierarchy_parent_set)
                if hierarchy_parent_set
                else torch.empty((0,), dtype=torch.int8, device=device)
            ),
            parent_token_index=(
                torch.cat(hierarchy_parent_token)
                if hierarchy_parent_token
                else torch.empty((0,), dtype=torch.int64, device=device)
            ),
            relation=(
                torch.cat(hierarchy_relation)
                if hierarchy_relation
                else torch.empty((0,), dtype=torch.int8, device=device)
            ),
            attention_weight=(
                torch.cat(hierarchy_attention)
                if hierarchy_attention
                else torch.empty((0,), dtype=dtype, device=device)
            ),
        )
        return TrajectoryEvidenceSet(
            interface_version=COMPOSED_EVIDENCE_INTERFACE_VERSION,
            track_roots=tuple(track_roots),
            track_evidence=track_evidence,
            context_roots=tuple(context_roots),
            context_evidence=context_evidence,
            scene_roots=tuple(scene_roots),
            scene_evidence=scene_evidence,
            scene_intermediate_support=hierarchy,
        )


__all__ = ["TrajectoryEvidenceComposer"]
