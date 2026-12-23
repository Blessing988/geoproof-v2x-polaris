"""Portable neural and tensor utilities for Milestone 2B composition."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as activation_checkpoint

from geoproof.neural.common import FourierTimeEncoder
from geoproof.neural.types import EvidenceTokenSet
from geoproof.composed_evidence.types import (
    COMPOSED_EVIDENCE_INTERFACE_VERSION,
    GEOMETRY_PARAMETER_WIDTH,
    UNCERTAINTY_PARAMETER_WIDTH,
    ComposedEvidenceSet,
    ComposedGeometryBelief,
    ComposedGeometryKindCode,
    ComposedUncertainty,
    ComposedUncertaintyKindCode,
)


CONDITION_NUMERIC_WIDTH = 48
QUALITY_STRUCTURAL_WIDTH = 12


def checkpoint_tensor_module(
    module: nn.Module,
    *args: Any,
    enabled: bool,
    **kwargs: Any,
) -> Any:
    """Checkpoint a pure tensor module without crossing stateful model logic."""

    if not enabled or not module.training or not torch.is_grad_enabled():
        return module(*args, **kwargs)
    return activation_checkpoint(
        module,
        *args,
        use_reentrant=False,
        preserve_rng_state=True,
        determinism_check="default",
        **kwargs,
    )


class GeometryTimeConditioner(nn.Module):
    """Condition M2A features on typed geometry/time/role without dataset IDs."""

    def __init__(self, embedding_dim: int) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim
        categorical_dim = max(8, embedding_dim // 16)
        self.modality_embedding = nn.Embedding(16, categorical_dim)
        self.geometry_embedding = nn.Embedding(16, categorical_dim)
        self.token_type_embedding = nn.Embedding(16, categorical_dim)
        self.role_embedding = nn.Embedding(8, categorical_dim)
        self.time_encoder = FourierTimeEncoder()
        input_dim = (
            CONDITION_NUMERIC_WIDTH
            + 4 * categorical_dim
            + 2 * self.time_encoder.output_dim
        )
        self.projection = nn.Sequential(
            nn.Linear(input_dim, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.GELU(),
            nn.Linear(embedding_dim, embedding_dim),
            nn.LayerNorm(embedding_dim),
        )
        self.feature_norm = nn.LayerNorm(embedding_dim)

    def forward(
        self,
        features: torch.Tensor,
        *,
        numeric: torch.Tensor,
        modality: torch.Tensor,
        geometry_kind: torch.Tensor,
        token_type: torch.Tensor,
        role: torch.Tensor,
        time_seconds: torch.Tensor,
        time_valid: torch.Tensor,
        relative_time_seconds: torch.Tensor,
        relative_time_valid: torch.Tensor,
    ) -> torch.Tensor:
        count = features.shape[0]
        if features.ndim != 2 or features.shape[1] != self.embedding_dim:
            raise ValueError("Conditioner features must be [N,D_e]")
        if numeric.shape != (count, CONDITION_NUMERIC_WIDTH):
            raise ValueError("Conditioner numeric features have an invalid shape")
        categorical = (
            self.modality_embedding(modality.to(dtype=torch.long)),
            self.geometry_embedding(geometry_kind.to(dtype=torch.long)),
            self.token_type_embedding(token_type.to(dtype=torch.long)),
            self.role_embedding(role.to(dtype=torch.long)),
        )
        conditioning = self.projection(
            torch.cat(
                (
                    numeric.to(dtype=features.dtype),
                    *(value.to(dtype=features.dtype) for value in categorical),
                    self.time_encoder(time_seconds, time_valid).to(dtype=features.dtype),
                    self.time_encoder(relative_time_seconds, relative_time_valid).to(
                        dtype=features.dtype
                    ),
                ),
                dim=-1,
            )
        )
        return self.feature_norm(features) + conditioning


class _RoutedCrossAttentionBlock(nn.Module):
    def __init__(
        self,
        *,
        embedding_dim: int,
        attention_heads: int,
        ffn_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.query_norm = nn.LayerNorm(embedding_dim)
        self.key_norm = nn.LayerNorm(embedding_dim)
        self.attention = nn.MultiheadAttention(
            embedding_dim,
            attention_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.ffn_norm = nn.LayerNorm(embedding_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embedding_dim, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, embedding_dim),
            nn.Dropout(dropout),
        )

    def forward(
        self, queries: torch.Tensor, keys: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        normalized_query = self.query_norm(queries)
        normalized_key = self.key_norm(keys)
        attended, weights = self.attention(
            normalized_query,
            normalized_key,
            normalized_key,
            attn_mask=mask,
            need_weights=True,
            average_attn_weights=True,
        )
        queries = queries + self.dropout(attended)
        queries = queries + self.ffn(self.ffn_norm(queries))
        return queries, weights


class RoutedEvidenceComposer(nn.Module):
    """Anchor-backed learned queries over a deterministic candidate graph."""

    def __init__(
        self,
        *,
        embedding_dim: int,
        capacity: int,
        layer_count: int,
        attention_heads: int,
        ffn_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim
        self.capacity = capacity
        self.slot_queries = nn.Parameter(torch.empty((capacity, embedding_dim)))
        nn.init.normal_(self.slot_queries, mean=0.0, std=0.02)
        self.blocks = nn.ModuleList(
            _RoutedCrossAttentionBlock(
                embedding_dim=embedding_dim,
                attention_heads=attention_heads,
                ffn_dim=ffn_dim,
                dropout=dropout,
            )
            for _ in range(layer_count)
        )
        self.output_norm = nn.LayerNorm(embedding_dim)

    def forward(
        self,
        keys: torch.Tensor,
        *,
        anchor_index: torch.Tensor,
        candidate_allowed: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if keys.ndim != 2 or keys.shape[1] != self.embedding_dim:
            raise ValueError("Composer keys must be [N,D_e]")
        query_count = int(anchor_index.numel())
        if not 0 < query_count <= self.capacity:
            raise ValueError("Composer requires one to capacity anchor-backed queries")
        if candidate_allowed.shape != (query_count, keys.shape[0]):
            raise ValueError("Candidate graph shape disagrees with queries and keys")
        if not bool(candidate_allowed.any(dim=1).all().item()):
            raise ValueError("Every emitted query requires authoritative candidates")
        if not bool(candidate_allowed[
            torch.arange(query_count, device=keys.device), anchor_index
        ].all().item()):
            raise ValueError("Every emitted query must retain its authoritative anchor")
        queries = (
            keys[anchor_index] + self.slot_queries[:query_count].to(dtype=keys.dtype)
        ).unsqueeze(0)
        batched_keys = keys.unsqueeze(0)
        mask = ~candidate_allowed
        weights = keys.new_zeros((1, query_count, keys.shape[0]))
        for block in self.blocks:
            queries, weights = block(queries, batched_keys, mask)
        return self.output_norm(queries.squeeze(0)), weights.squeeze(0)


class ComposedOutputHeads(nn.Module):
    """Semantic, evidence-strength/conflict, and typed uncertainty heads."""

    def __init__(self, *, embedding_dim: int, semantic_dim: int) -> None:
        super().__init__()
        self.structural_projection = nn.Sequential(
            nn.Linear(QUALITY_STRUCTURAL_WIDTH, embedding_dim),
            nn.GELU(),
            nn.Linear(embedding_dim, embedding_dim),
            nn.LayerNorm(embedding_dim),
        )
        self.semantic = nn.Linear(embedding_dim, semantic_dim)
        self.quality = nn.Sequential(
            nn.Linear(2 * embedding_dim, embedding_dim // 2),
            nn.GELU(),
            nn.Linear(embedding_dim // 2, 3),
        )
        self.uncertainty = nn.Sequential(
            nn.Linear(2 * embedding_dim, embedding_dim // 2),
            nn.GELU(),
            nn.Linear(embedding_dim // 2, UNCERTAINTY_PARAMETER_WIDTH),
        )

    def forward(
        self, embeddings: torch.Tensor, structural: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if structural.shape != (embeddings.shape[0], QUALITY_STRUCTURAL_WIDTH):
            raise ValueError("Composed structural features have an invalid shape")
        conditioned = torch.cat(
            (embeddings, self.structural_projection(structural.to(dtype=embeddings.dtype))),
            dim=-1,
        )
        semantic = self.semantic(embeddings)
        quality = torch.sigmoid(self.quality(conditioned))
        uncertainty_raw = self.uncertainty(conditioned).to(dtype=torch.float32)
        return semantic, quality, uncertainty_raw


def parameterize_typed_uncertainty(
    raw: torch.Tensor,
    kind: torch.Tensor,
    geometry_parameter_valid: torch.Tensor,
    *,
    epsilon: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return stable typed parameters; Cholesky diagonal math remains FP32."""

    count = raw.shape[0]
    if raw.shape != (count, UNCERTAINTY_PARAMETER_WIDTH):
        raise ValueError("Uncertainty head width is invalid")
    # XPU/CPU autocast may otherwise recast softplus/stack operations to BF16.
    # Source/learned uncertainty storage and all positive parameterization math
    # are a deliberate FP32 numerical island.
    with torch.autocast(device_type=raw.device.type, enabled=False):
        values = torch.zeros_like(raw, dtype=torch.float32)
        valid = torch.zeros_like(raw, dtype=torch.bool)
        raw32 = raw.to(dtype=torch.float32)

        cartesian = kind == int(ComposedUncertaintyKindCode.CARTESIAN_GAUSSIAN_3D)
        if bool(cartesian.any().item()):
            selected_raw = raw32[cartesian, :6]
            selected = torch.stack(
                (
                    F.softplus(selected_raw[:, 0]) + epsilon,
                    selected_raw[:, 1],
                    F.softplus(selected_raw[:, 2]) + epsilon,
                    selected_raw[:, 3],
                    selected_raw[:, 4],
                    F.softplus(selected_raw[:, 5]) + epsilon,
                ),
                dim=-1,
            )
            values[cartesian, :6] = selected
            valid[cartesian, :6] = True

        ray = kind == int(ComposedUncertaintyKindCode.CAMERA_RAY_DEPTH)
        values[ray, :3] = F.softplus(raw32[ray, :3]) + epsilon
        valid[ray, :3] = True

        trajectory = kind == int(ComposedUncertaintyKindCode.TRAJECTORY_STATE_2P5D)
        if bool(trajectory.any().item()):
            selected_raw = raw32[trajectory, :4]
            selected = torch.stack(
                (
                    F.softplus(selected_raw[:, 0]) + epsilon,
                    selected_raw[:, 1],
                    F.softplus(selected_raw[:, 2]) + epsilon,
                    F.softplus(selected_raw[:, 3]) + epsilon,
                ),
                dim=-1,
            )
            z_valid = geometry_parameter_valid[trajectory, 2]
            selected = torch.cat(
                (
                    selected[:, :3],
                    (selected[:, 3] * z_valid.to(selected.dtype)).unsqueeze(-1),
                ),
                dim=-1,
            )
            values[trajectory, :4] = selected
            valid[trajectory, :3] = True
            valid[trajectory, 3] = z_valid

        spatial = kind == int(ComposedUncertaintyKindCode.SPATIAL_REGION)
        values[spatial, :3] = F.softplus(raw32[spatial, :3]) + epsilon
        valid[spatial, :3] = True

        signal = kind == int(ComposedUncertaintyKindCode.SIGNAL_POINT_2P5D)
        if bool(signal.any().item()):
            selected_raw = raw32[signal, :4]
            selected = torch.stack(
                (
                    F.softplus(selected_raw[:, 0]) + epsilon,
                    selected_raw[:, 1],
                    F.softplus(selected_raw[:, 2]) + epsilon,
                    F.softplus(selected_raw[:, 3]) + epsilon,
                ),
                dim=-1,
            )
            z_valid = geometry_parameter_valid[signal, 2]
            selected = torch.cat(
                (
                    selected[:, :3],
                    (selected[:, 3] * z_valid.to(selected.dtype)).unsqueeze(-1),
                ),
                dim=-1,
            )
            values[signal, :4] = selected
            valid[signal, :3] = True
            valid[signal, 3] = z_valid

    return values, valid


def cholesky6_to_covariance(cholesky: torch.Tensor) -> torch.Tensor:
    """Expand ``[l11,l21,l22,l31,l32,l33]`` and return ``L L^T`` in FP32."""

    if cholesky.ndim != 2 or cholesky.shape[1] != 6:
        raise ValueError("Cholesky tensor must be [N,6]")
    with torch.autocast(device_type=cholesky.device.type, enabled=False):
        values = cholesky.to(dtype=torch.float32)
        lower = values.new_zeros((values.shape[0], 3, 3))
        lower[:, 0, 0] = values[:, 0]
        lower[:, 1, 0] = values[:, 1]
        lower[:, 1, 1] = values[:, 2]
        lower[:, 2, 0] = values[:, 3]
        lower[:, 2, 1] = values[:, 4]
        lower[:, 2, 2] = values[:, 5]
        return lower @ lower.transpose(-1, -2)


def empty_composed_evidence(
    *,
    embedding_dim: int,
    semantic_dim: int,
    upstream_set_names: tuple[str, ...],
    upstream_sets: tuple[EvidenceTokenSet, ...],
    device: torch.device,
    dtype: torch.dtype,
) -> ComposedEvidenceSet:
    empty = lambda shape, tensor_dtype: torch.empty(  # noqa: E731
        shape, dtype=tensor_dtype, device=device
    )
    return ComposedEvidenceSet(
        interface_version=COMPOSED_EVIDENCE_INTERFACE_VERSION,
        embedding_dim=embedding_dim,
        semantic_dim=semantic_dim,
        embeddings=empty((0, embedding_dim), dtype),
        semantic=empty((0, semantic_dim), dtype),
        valid=empty((0,), torch.bool),
        root_index=empty((0,), torch.int64),
        evidence_type=empty((0,), torch.int8),
        source_modality_mask=empty((0,), torch.int16),
        time_kind=empty((0,), torch.int8),
        time_index=empty((0,), torch.int64),
        time_index_valid=empty((0,), torch.bool),
        time_seconds=empty((0,), torch.float64),
        time_valid=empty((0,), torch.bool),
        physical_agent_index=empty((0,), torch.int64),
        physical_agent_valid=empty((0,), torch.bool),
        geometry=ComposedGeometryBelief(
            kind=empty((0,), torch.int8),
            parameters=empty((0, GEOMETRY_PARAMETER_WIDTH), torch.float64),
            parameter_valid=empty((0, GEOMETRY_PARAMETER_WIDTH), torch.bool),
            composition_frame_index=empty((0,), torch.int64),
            transformed_to_composition_frame=empty((0,), torch.bool),
            composition_frame_table=(),
        ),
        uncertainty=ComposedUncertainty(
            kind=empty((0,), torch.int8),
            source_physical_known=empty((0,), torch.bool),
            source_parameters=empty(
                (0, UNCERTAINTY_PARAMETER_WIDTH), torch.float32
            ),
            source_parameter_valid=empty(
                (0, UNCERTAINTY_PARAMETER_WIDTH), torch.bool
            ),
            learned_parameters=empty(
                (0, UNCERTAINTY_PARAMETER_WIDTH), torch.float32
            ),
            learned_parameter_valid=empty(
                (0, UNCERTAINTY_PARAMETER_WIDTH), torch.bool
            ),
            calibration_transform_valid=empty((0,), torch.bool),
        ),
        evidence_strength=empty((0,), dtype),
        agreement_score=empty((0,), dtype),
        conflict_score=empty((0,), dtype),
        support_count=empty((0,), torch.int64),
        source_diversity=empty((0,), torch.int64),
        support_offsets=torch.zeros((1,), dtype=torch.int64, device=device),
        support_set_index=empty((0,), torch.int16),
        support_token_index=empty((0,), torch.int64),
        support_relation=empty((0,), torch.int8),
        attention_weight=empty((0,), dtype),
        attention_weight_valid=empty((0,), torch.bool),
        token_uid_table=(),
        upstream_set_names=upstream_set_names,
        upstream_sets=upstream_sets,
    )


__all__ = [
    "CONDITION_NUMERIC_WIDTH",
    "QUALITY_STRUCTURAL_WIDTH",
    "ComposedOutputHeads",
    "GeometryTimeConditioner",
    "RoutedEvidenceComposer",
    "cholesky6_to_covariance",
    "empty_composed_evidence",
    "parameterize_typed_uncertainty",
]
