"""Portable neural primitives shared by independent Milestone 2A encoders."""

from __future__ import annotations

from dataclasses import replace
import math
from collections.abc import Sequence
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from geoproof.exceptions import ContractValidationError
from geoproof.model_input.identity import stable_digest
from geoproof.model_input.types import ProvenanceTable
from geoproof.neural.types import (
    EVIDENCE_TOKEN_INTERFACE_VERSION,
    EvidenceGeometry,
    EvidenceSourceRecord,
    EvidenceSourceGeometry,
    EvidenceTokenSet,
)


GEOMETRY_DESCRIPTOR_WIDTH = 8

# Bound the largest temporary ``[strings, bytes, embedding]`` tensor created by
# ``StableStringEncoder``.  The default M2E embedding width is 512 and source
# identifiers may be repeated once per evidence token, so materializing the
# complete rectangular embedding at once can consume many GiB for a dense
# cooperative scene.  Eight million FP32 elements are 32 MiB per temporary.
_STABLE_STRING_ENCODER_MAX_FEATURE_ELEMENTS = 8 * 1024 * 1024


def signed_log1p(values: torch.Tensor) -> torch.Tensor:
    return torch.sign(values) * torch.log1p(torch.abs(values))


class StableStringEncoder(nn.Module):
    """Trainable UTF-8 byte encoder whose IDs do not depend on batch-local tables."""

    def __init__(self, output_dim: int, *, max_bytes: int = 96) -> None:
        super().__init__()
        if output_dim <= 0 or max_bytes <= 0:
            raise ValueError("String encoder dimensions must be positive")
        self.output_dim = output_dim
        self.max_bytes = max_bytes
        self.byte_embedding = nn.Embedding(257, output_dim, padding_idx=0)
        self.position_embedding = nn.Embedding(max_bytes, output_dim)
        self.normalization = nn.LayerNorm(output_dim)

    def forward(
        self, values: Sequence[str], *, device: torch.device | None = None
    ) -> torch.Tensor:
        if device is None:
            device = self.byte_embedding.weight.device
        if not values:
            return self.byte_embedding.weight.new_empty((0, self.output_dim), device=device)
        encoded = [value.encode("utf-8")[: self.max_bytes] for value in values]
        width = max(1, max(len(value) for value in encoded))

        # A source or frame identifier is commonly repeated for every spatial
        # token emitted by that source.  Encode each distinct truncated byte
        # sequence once, then use a differentiable gather to restore the
        # original row layout.  This is mathematically identical to encoding
        # repeated strings independently and preserves the accumulated gradient
        # for every occurrence.
        unique_index: dict[bytes, int] = {}
        unique_encoded: list[bytes] = []
        inverse: list[int] = []
        for value in encoded:
            index = unique_index.get(value)
            if index is None:
                index = len(unique_encoded)
                unique_index[value] = index
                unique_encoded.append(value)
            inverse.append(index)

        # Even a scene with many genuinely distinct identifiers must not create
        # an unbounded ``N x max_bytes x output_dim`` XPU intermediate.  Chunk
        # by feature elements rather than rows so the same bound applies to all
        # supported embedding widths and observed string lengths.
        feature_elements_per_row = width * self.output_dim
        rows_per_chunk = max(
            1,
            _STABLE_STRING_ENCODER_MAX_FEATURE_ELEMENTS
            // feature_elements_per_row,
        )
        positions = torch.arange(width, device=device).unsqueeze(0)
        position_features = self.position_embedding(positions)
        unique_features: list[torch.Tensor] = []
        for start in range(0, len(unique_encoded), rows_per_chunk):
            chunk = unique_encoded[start : start + rows_per_chunk]
            token_rows = [
                [item + 1 for item in value] + [0] * (width - len(value))
                for value in chunk
            ]
            tokens = torch.tensor(token_rows, dtype=torch.long, device=device)
            mask = tokens != 0
            features = self.byte_embedding(tokens) + position_features
            weights = mask.unsqueeze(-1).to(dtype=features.dtype)
            pooled = (features * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
            unique_features.append(self.normalization(pooled))

        encoded_unique = torch.cat(unique_features, dim=0)
        inverse_index = torch.tensor(inverse, dtype=torch.long, device=device)
        return encoded_unique.index_select(0, inverse_index)


class FourierTimeEncoder(nn.Module):
    """Encode real-valued time without assuming a fixed sampling cadence."""

    def __init__(self, frequency_count: int = 8) -> None:
        super().__init__()
        if frequency_count <= 0:
            raise ValueError("At least one time frequency is required")
        frequencies = torch.logspace(-2, 2, frequency_count)
        self.register_buffer("frequencies", frequencies, persistent=True)
        self.output_dim = 2 * frequency_count + 2

    def forward(self, values: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        safe = torch.where(valid, values, torch.zeros_like(values)).to(dtype=torch.float32)
        phase = safe.unsqueeze(-1) * self.frequencies.to(device=safe.device)
        encoded = torch.cat(
            (
                torch.sin(phase),
                torch.cos(phase),
                signed_log1p(safe).unsqueeze(-1),
                valid.to(dtype=safe.dtype).unsqueeze(-1),
            ),
            dim=-1,
        )
        return encoded * valid.to(dtype=encoded.dtype).unsqueeze(-1)


def camera_grid_shape(token_budget: int) -> tuple[int, int]:
    layouts = {16: (4, 4), 32: (4, 8), 64: (8, 8)}
    return layouts[token_budget]


def lidar_grid_shape(token_budget: int) -> tuple[int, int]:
    layouts = {64: (8, 8), 128: (8, 16), 256: (16, 16)}
    return layouts[token_budget]


def adaptive_region_bounds(input_size: int, output_size: int) -> tuple[tuple[int, int], ...]:
    """Return the exact regions used by adaptive average pooling."""

    return tuple(
        (
            math.floor(index * input_size / output_size),
            math.ceil((index + 1) * input_size / output_size),
        )
        for index in range(output_size)
    )


def _adaptive_average_weights(
    input_size: int,
    output_size: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    weights = torch.zeros((output_size, input_size), device=device, dtype=dtype)
    for output_index, (start, end) in enumerate(
        adaptive_region_bounds(input_size, output_size)
    ):
        weights[output_index, start:end] = 1.0 / float(end - start)
    return weights


class _DeterministicAdaptiveAveragePool2d(torch.autograd.Function):
    """Keep native adaptive-pool forward and use a deterministic linear backward."""

    @staticmethod
    def forward(
        context: Any,
        values: torch.Tensor,
        output_rows: int,
        output_columns: int,
    ) -> torch.Tensor:
        context.input_rows = int(values.shape[-2])
        context.input_columns = int(values.shape[-1])
        context.output_rows = output_rows
        context.output_columns = output_columns
        return F.adaptive_avg_pool2d(values, (output_rows, output_columns))

    @staticmethod
    def backward(
        context: Any,
        gradient: torch.Tensor,
    ) -> tuple[torch.Tensor, None, None]:
        row_weights = _adaptive_average_weights(
            context.input_rows,
            context.output_rows,
            device=gradient.device,
            dtype=gradient.dtype,
        )
        column_weights = _adaptive_average_weights(
            context.input_columns,
            context.output_columns,
            device=gradient.device,
            dtype=gradient.dtype,
        )
        input_gradient = torch.matmul(row_weights.transpose(0, 1), gradient)
        input_gradient = torch.matmul(input_gradient, column_weights)
        return input_gradient, None, None


def deterministic_adaptive_average_pool2d(
    values: torch.Tensor,
    output_size: tuple[int, int],
) -> torch.Tensor:
    """Adaptive average pool with an XPU-portable deterministic backward."""

    if values.ndim != 4:
        raise ContractValidationError("Adaptive average pooling requires [N,C,H,W]")
    output_rows, output_columns = output_size
    if min(values.shape[-2], values.shape[-1], output_rows, output_columns) <= 0:
        raise ContractValidationError(
            "Adaptive average pooling dimensions must be positive"
        )
    return _DeterministicAdaptiveAveragePool2d.apply(
        values, output_rows, output_columns
    )


def regional_supports(
    *,
    input_rows: int,
    input_columns: int,
    output_rows: int,
    output_columns: int,
) -> tuple[tuple[int, ...], ...]:
    """Deterministic flattened supports for geometry-preserving learned queries."""

    if min(input_rows, input_columns, output_rows, output_columns) <= 0:
        raise ValueError("Regional support dimensions must be positive")
    supports: list[tuple[int, ...]] = []
    for row_start, row_end in adaptive_region_bounds(input_rows, output_rows):
        for column_start, column_end in adaptive_region_bounds(
            input_columns, output_columns
        ):
            supports.append(
                tuple(
                    row * input_columns + column
                    for row in range(row_start, row_end)
                    for column in range(column_start, column_end)
                )
            )
    return tuple(supports)


def regional_attention_mask(
    *,
    input_rows: int,
    input_columns: int,
    output_rows: int,
    output_columns: int,
    device: torch.device,
) -> torch.Tensor:
    """Return a MultiheadAttention boolean mask; each query sees its spatial support."""

    supports = regional_supports(
        input_rows=input_rows,
        input_columns=input_columns,
        output_rows=output_rows,
        output_columns=output_columns,
    )
    mask = torch.ones(
        (len(supports), input_rows * input_columns), dtype=torch.bool, device=device
    )
    for query_index, support in enumerate(supports):
        mask[query_index, list(support)] = False
    return mask


class _CrossAttentionBlock(nn.Module):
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

    def forward(self, queries: torch.Tensor, keys: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        normalized_query = self.query_norm(queries)
        normalized_key = self.key_norm(keys)
        # Keep the portable explicit-MHA math path.  Aurora's CPU build of
        # PyTorch 2.10 alpha produced NaN for finite inputs when
        # ``need_weights=False`` dispatched this structured boolean mask to
        # its optimized SDPA backend (discovery job 8746588).  Requesting the
        # weights selects the mathematically equivalent bmm/softmax path; the
        # weights are discarded and no evidence semantics change.
        attended, _ = self.attention(
            normalized_query,
            normalized_key,
            normalized_key,
            attn_mask=mask,
            need_weights=True,
            average_attn_weights=False,
        )
        queries = queries + self.dropout(attended)
        return queries + self.ffn(self.ffn_norm(queries))


class RegionalQueryResampler(nn.Module):
    """Portable multi-layer cross-attention with explicit non-global spatial supports."""

    def __init__(
        self,
        *,
        embedding_dim: int,
        query_count: int,
        layer_count: int,
        attention_heads: int,
        ffn_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        if query_count <= 0 or layer_count <= 0:
            raise ValueError("Query-resampler dimensions must be positive")
        self.embedding_dim = embedding_dim
        self.query_count = query_count
        self.queries = nn.Parameter(torch.empty((query_count, embedding_dim)))
        nn.init.normal_(self.queries, mean=0.0, std=0.02)
        self.blocks = nn.ModuleList(
            _CrossAttentionBlock(
                embedding_dim=embedding_dim,
                attention_heads=attention_heads,
                ffn_dim=ffn_dim,
                dropout=dropout,
            )
            for _ in range(layer_count)
        )

    def forward(self, keys: torch.Tensor, *, attention_mask: torch.Tensor) -> torch.Tensor:
        if keys.ndim != 3 or keys.shape[-1] != self.embedding_dim:
            raise ValueError("Resampler keys must be [batch, elements, embedding_dim]")
        if attention_mask.shape != (self.query_count, keys.shape[1]):
            raise ValueError("Resampler spatial mask shape does not match keys/queries")
        if bool(attention_mask.all(dim=1).any().item()):
            raise ValueError("Every regional query requires at least one spatial key")
        queries = self.queries.unsqueeze(0).expand(keys.shape[0], -1, -1)
        for block in self.blocks:
            queries = block(queries, keys, attention_mask)
        return queries


def exact_coordinate_frame_table(frames: Sequence[str]) -> tuple[str, ...]:
    """Intern exact frame strings without aliases, defaults, or traversal ordering."""

    if any(not isinstance(frame, str) or not frame for frame in frames):
        raise ValueError("Every evidence source requires a non-empty canonical frame")
    return tuple(sorted(set(frames)))


def retain_inference_provenance(tokens: EvidenceTokenSet) -> EvidenceTokenSet:
    """Retain and honestly re-index only provenance referenced by inference.

    The packed Model Input table also contains supervision-only annotation
    records.  Evidence Token v0.1.1 permits its own immutable provenance table;
    production token sets therefore carry the deterministic subset referenced
    by every emitted source record (including provenance-only/zero-token
    sources) and token row, never unrelated targets.
    """

    original = tokens.input_provenance
    old_to_new: dict[int, int] = {}
    ordered_old_indices: list[int] = []

    def retain(index: int) -> None:
        if index < 0 or index >= len(original.records):
            raise ContractValidationError(
                "Evidence inference provenance index is out of range"
            )
        if index not in old_to_new:
            old_to_new[index] = len(ordered_old_indices)
            ordered_old_indices.append(index)

    for source in tokens.sources:
        retain(source.provenance_index)
    token_old_indices = tuple(
        int(index) for index in tokens.provenance_index.detach().cpu().tolist()
    )
    for index in token_old_indices:
        retain(index)
    records = tuple(original.records[index] for index in ordered_old_indices)
    provenance = ProvenanceTable(
        table_uid=f"geoproof-provenance-v1:{stable_digest(records)}",
        records=records,
    )
    remapped_sources = tuple(
        replace(source, provenance_index=old_to_new[source.provenance_index])
        for source in tokens.sources
    )
    remapped_tokens = torch.tensor(
        [old_to_new[index] for index in token_old_indices],
        dtype=tokens.provenance_index.dtype,
        device=tokens.provenance_index.device,
    )
    return replace(
        tokens,
        provenance_index=remapped_tokens,
        sources=remapped_sources,
        input_provenance=provenance,
    )


def empty_token_set(
    *,
    embedding_dim: int,
    source_root_uids: tuple[str, ...],
    provenance: ProvenanceTable,
    device: torch.device,
    dtype: torch.dtype,
    sources: tuple[EvidenceSourceRecord, ...] = (),
    source_geometry: EvidenceSourceGeometry | None = None,
) -> EvidenceTokenSet:
    if source_geometry is None:
        source_geometry = EvidenceSourceGeometry(
            source_to_agent=torch.empty((0, 4, 4), dtype=torch.float64, device=device),
            source_to_agent_valid=torch.empty((0,), dtype=torch.bool, device=device),
            source_to_world=torch.empty((0, 4, 4), dtype=torch.float64, device=device),
            source_to_world_valid=torch.empty((0,), dtype=torch.bool, device=device),
            calibration_id_table=(),
        )
    return retain_inference_provenance(EvidenceTokenSet(
        interface_version=EVIDENCE_TOKEN_INTERFACE_VERSION,
        embedding_dim=embedding_dim,
        embeddings=torch.empty((0, embedding_dim), dtype=dtype, device=device),
        valid=torch.empty((0,), dtype=torch.bool, device=device),
        sample_index=torch.empty((0,), dtype=torch.int64, device=device),
        source_root_index=torch.empty((0,), dtype=torch.int64, device=device),
        time_index=torch.empty((0,), dtype=torch.int64, device=device),
        time_index_valid=torch.empty((0,), dtype=torch.bool, device=device),
        time_seconds=torch.empty((0,), dtype=torch.float64, device=device),
        time_valid=torch.empty((0,), dtype=torch.bool, device=device),
        agent_index=torch.empty((0,), dtype=torch.int64, device=device),
        agent_valid=torch.empty((0,), dtype=torch.bool, device=device),
        source_index=torch.empty((0,), dtype=torch.int64, device=device),
        source_modality=torch.empty((0,), dtype=torch.int8, device=device),
        token_type=torch.empty((0,), dtype=torch.int8, device=device),
        source_availability=torch.empty((0,), dtype=torch.int8, device=device),
        provenance_index=torch.empty((0,), dtype=torch.int64, device=device),
        geometry=EvidenceGeometry(
            kind=torch.empty((0,), dtype=torch.int8, device=device),
            coordinate_frame_index=torch.empty((0,), dtype=torch.int64, device=device),
            descriptor=torch.empty(
                (0, GEOMETRY_DESCRIPTOR_WIDTH), dtype=torch.float64, device=device
            ),
            descriptor_valid=torch.empty(
                (0, GEOMETRY_DESCRIPTOR_WIDTH), dtype=torch.bool, device=device
            ),
            coordinate_frame_table=(),
        ),
        source_geometry=source_geometry,
        support_offsets=torch.zeros((1,), dtype=torch.int64, device=device),
        support_element_index=torch.empty((0,), dtype=torch.int64, device=device),
        token_uid_table=(),
        source_root_uid_table=source_root_uids,
        sources=sources,
        input_provenance=provenance,
    ))


__all__ = [
    "FourierTimeEncoder",
    "GEOMETRY_DESCRIPTOR_WIDTH",
    "StableStringEncoder",
    "adaptive_region_bounds",
    "camera_grid_shape",
    "exact_coordinate_frame_table",
    "empty_token_set",
    "lidar_grid_shape",
    "retain_inference_provenance",
    "regional_attention_mask",
    "regional_supports",
    "RegionalQueryResampler",
    "signed_log1p",
]
