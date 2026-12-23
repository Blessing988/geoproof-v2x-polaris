"""Fail-closed validation for GeoProof Evidence Token Interface v0.1."""

from __future__ import annotations

import math

import torch

from geoproof.exceptions import ContractValidationError
from geoproof.neural.common import GEOMETRY_DESCRIPTOR_WIDTH
from geoproof.neural.types import (
    EVIDENCE_TOKEN_INTERFACE_VERSION,
    CooperativeLocalEvidence,
    EvidenceEffectiveSupportScopeCode,
    EvidenceSourceAvailabilityCode,
    EvidenceModalityCode,
    EvidenceTokenSet,
    EvidenceTokenTypeCode,
    GeoProofLocalEvidence,
    TrajectoryLocalEvidence,
)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ContractValidationError(message)


def _indices_in_range(values: torch.Tensor, upper: int) -> bool:
    if values.numel() == 0:
        return True
    return bool(((values >= 0) & (values < upper)).all().item())


def validate_evidence_token_set(tokens: EvidenceTokenSet) -> None:
    _require(
        tokens.interface_version == EVIDENCE_TOKEN_INTERFACE_VERSION,
        "Evidence-token interface version mismatch",
    )
    count = tokens.token_count
    _require(
        tokens.embeddings.ndim == 2
        and tokens.embeddings.shape == (count, tokens.embedding_dim),
        "Evidence embedding shape mismatch",
    )
    _require(
        bool(torch.isfinite(tokens.embeddings).all().item()),
        "Evidence embeddings contain NaN/Inf",
    )
    vectors = (
        tokens.valid,
        tokens.sample_index,
        tokens.source_root_index,
        tokens.time_index,
        tokens.time_index_valid,
        tokens.time_seconds,
        tokens.time_valid,
        tokens.agent_index,
        tokens.agent_valid,
        tokens.source_index,
        tokens.source_modality,
        tokens.token_type,
        tokens.source_availability,
        tokens.provenance_index,
        tokens.geometry.kind,
        tokens.geometry.coordinate_frame_index,
    )
    _require(all(value.shape == (count,) for value in vectors), "Token vector shape mismatch")
    _require(tokens.valid.dtype is torch.bool, "Token validity must be bool")
    _require(bool(tokens.valid.all().item()), "Milestone 2A may emit only valid evidence tokens")
    _require(
        bool(
            (
                tokens.source_availability
                == int(EvidenceSourceAvailabilityCode.VALID)
            ).all().item()
        ),
        "Non-valid canonical sources must not emit evidence tokens",
    )
    _require(
        tokens.geometry.descriptor.shape == (count, GEOMETRY_DESCRIPTOR_WIDTH)
        and tokens.geometry.descriptor_valid.shape
        == (count, GEOMETRY_DESCRIPTOR_WIDTH),
        "Geometry descriptor shape mismatch",
    )
    invalid_geometry = ~tokens.geometry.descriptor_valid
    _require(
        bool((tokens.geometry.descriptor[invalid_geometry] == 0).all().item()),
        "Invalid geometry fields must use masked zero storage",
    )
    _require(
        bool(
            torch.isfinite(
                tokens.geometry.descriptor[tokens.geometry.descriptor_valid]
            ).all().item()
        ),
        "Valid geometry descriptors contain NaN/Inf",
    )
    _require(
        len(tokens.token_uid_table) == count
        and len(set(tokens.token_uid_table)) == count,
        "Evidence token identities must be unique and complete",
    )
    _require(
        _indices_in_range(tokens.sample_index, len(tokens.source_root_uid_table)),
        "Evidence sample index is out of range",
    )
    _require(
        _indices_in_range(tokens.source_root_index, len(tokens.source_root_uid_table)),
        "Evidence root index is out of range",
    )
    _require(
        _indices_in_range(tokens.source_index, len(tokens.sources)),
        "Evidence source route is out of range",
    )
    _require(
        _indices_in_range(tokens.provenance_index, len(tokens.input_provenance.records)),
        "Evidence provenance route is out of range",
    )
    _require(
        _indices_in_range(
            tokens.geometry.coordinate_frame_index,
            len(tokens.geometry.coordinate_frame_table),
        ),
        "Evidence coordinate-frame route is out of range",
    )
    _require(
        tokens.geometry.coordinate_frame_table
        == tuple(sorted(set(tokens.geometry.coordinate_frame_table))),
        "Evidence coordinate-frame identities must be deterministic",
    )
    source_count = len(tokens.sources)
    source_geometry = tokens.source_geometry
    _require(
        source_geometry.source_to_agent.shape == (source_count, 4, 4)
        and source_geometry.source_to_world.shape == (source_count, 4, 4),
        "Evidence source transform table shape mismatch",
    )
    _require(
        source_geometry.source_to_agent_valid.shape == (source_count,)
        and source_geometry.source_to_world_valid.shape == (source_count,),
        "Evidence source transform validity shape mismatch",
    )
    _require(
        source_geometry.source_to_agent_valid.dtype is torch.bool
        and source_geometry.source_to_world_valid.dtype is torch.bool,
        "Evidence source transform validity must be bool",
    )
    _require(
        len(source_geometry.calibration_id_table) == source_count,
        "Evidence calibration table must align with sources",
    )
    for values, valid, label in (
        (
            source_geometry.source_to_agent,
            source_geometry.source_to_agent_valid,
            "source-to-agent",
        ),
        (
            source_geometry.source_to_world,
            source_geometry.source_to_world_valid,
            "source-to-world",
        ),
    ):
        _require(
            bool((values[~valid] == 0).all().item()),
            f"Invalid {label} transforms must use zero storage",
        )
        _require(
            bool(torch.isfinite(values[valid]).all().item()),
            f"Valid {label} transforms contain NaN/Inf",
        )
    _require(
        tokens.support_offsets.shape == (count + 1,)
        and int(tokens.support_offsets[0].item()) == 0
        and int(tokens.support_offsets[-1].item())
        == tokens.support_element_index.numel(),
        "Evidence support offsets are malformed",
    )
    _require(
        bool((tokens.support_offsets[1:] >= tokens.support_offsets[:-1]).all().item()),
        "Evidence support offsets must be monotonic",
    )
    _require(
        bool((tokens.support_element_index >= 0).all().item()),
        "Evidence support element indices must be non-negative",
    )
    _require(
        bool((tokens.time_index[~tokens.time_index_valid] == -1).all().item()),
        "Invalid token time indices must use -1",
    )
    _require(
        bool((tokens.time_seconds[~tokens.time_valid] == 0).all().item()),
        "Invalid token timestamps must use masked zero storage",
    )
    _require(
        bool((tokens.agent_index[~tokens.agent_valid] == -1).all().item()),
        "Non-agent evidence must use agent index -1",
    )
    token_types_by_modality = {
        EvidenceModalityCode.CAMERA: EvidenceTokenTypeCode.CAMERA_SPATIAL_REGION,
        EvidenceModalityCode.LIDAR: EvidenceTokenTypeCode.LIDAR_BEV_REGION,
        EvidenceModalityCode.TRAJECTORY: EvidenceTokenTypeCode.TRAJECTORY_STATE,
        EvidenceModalityCode.MAP: EvidenceTokenTypeCode.MAP_FEATURE,
        EvidenceModalityCode.TRAFFIC_SIGNAL: EvidenceTokenTypeCode.TRAFFIC_SIGNAL_STATE,
    }
    _require(
        len({source.source_uid for source in tokens.sources}) == len(tokens.sources),
        "Evidence source identities must be unique",
    )
    frame_index_by_name = {
        frame: index for index, frame in enumerate(tokens.geometry.coordinate_frame_table)
    }
    for source in tokens.sources:
        _require(
            source.availability is EvidenceSourceAvailabilityCode.VALID,
            "Only valid sources may be tokenized",
        )
        _require(
            source.sample_index < len(tokens.source_root_uid_table),
            "Evidence source sample route is out of range",
        )
        _require(
            source.canonical_root_uid
            == tokens.source_root_uid_table[source.sample_index],
            "Evidence source root identity disagrees with its sample",
        )
        _require(
            0 <= source.provenance_index < len(tokens.input_provenance.records),
            "Evidence source provenance is out of range",
        )
        _require(
            source.coordinate_frame in frame_index_by_name
            or (
                source.encoded_element_count == 0
                and source.effective_support_scope
                is EvidenceEffectiveSupportScopeCode.PROVENANCE_ONLY
            ),
            "Token/source coordinate-frame routes disagree",
        )

    # Build source expectations once and gather them by token route.  The previous
    # source-by-source boolean masking was O(source_count * token_count) and forced
    # hundreds of thousands of device synchronizations on high-cardinality TFD
    # scenes.  This table/gather form validates the same relations in O(S + N + E),
    # where E is the direct-support CSR element count.
    device = tokens.source_index.device
    source_route = tokens.source_index.to(dtype=torch.int64)
    _require(
        bool((tokens.source_index == source_route).all().item()),
        "Evidence source route is out of range",
    )

    def source_table(values: list[int | float | bool], *, dtype: torch.dtype) -> torch.Tensor:
        return torch.tensor(values, dtype=dtype, device=device)

    source_counts = torch.bincount(source_route, minlength=source_count)
    zero_token_provenance_only = source_table(
        [
            source.encoded_element_count == 0
            and source.effective_support_scope
            is EvidenceEffectiveSupportScopeCode.PROVENANCE_ONLY
            for source in tokens.sources
        ],
        dtype=torch.bool,
    )
    _require(
        bool(((source_counts > 0) | zero_token_provenance_only).all().item()),
        "A zero-token source must be retained as provenance-only",
    )
    expected_provenance = source_table(
        [source.provenance_index for source in tokens.sources],
        dtype=tokens.provenance_index.dtype,
    )
    expected_sample = source_table(
        [source.sample_index for source in tokens.sources],
        dtype=tokens.sample_index.dtype,
    )
    expected_modality = source_table(
        [int(source.modality) for source in tokens.sources],
        dtype=tokens.source_modality.dtype,
    )
    expected_availability = source_table(
        [int(source.availability) for source in tokens.sources],
        dtype=tokens.source_availability.dtype,
    )
    expected_token_type = source_table(
        [int(token_types_by_modality[source.modality]) for source in tokens.sources],
        dtype=tokens.token_type.dtype,
    )
    expected_frame = source_table(
        [frame_index_by_name.get(source.coordinate_frame, 0) for source in tokens.sources],
        dtype=tokens.geometry.coordinate_frame_index.dtype,
    )
    expected_time_index = source_table(
        [source.time_index for source in tokens.sources],
        dtype=tokens.time_index.dtype,
    )
    expected_agent = source_table(
        [source.agent_index for source in tokens.sources],
        dtype=tokens.agent_index.dtype,
    )
    expected_time_index_valid = source_table(
        [source.time_index >= 0 for source in tokens.sources],
        dtype=torch.bool,
    )
    expected_time_valid = source_table(
        [source.time_seconds is not None for source in tokens.sources],
        dtype=torch.bool,
    )
    expected_agent_valid = source_table(
        [source.agent_index >= 0 for source in tokens.sources],
        dtype=torch.bool,
    )
    expected_time_seconds = source_table(
        [source.time_seconds if source.time_seconds is not None else 0.0 for source in tokens.sources],
        dtype=tokens.time_seconds.dtype,
    )

    route_checks = (
        (
            tokens.provenance_index,
            expected_provenance,
            "Token/source provenance routes disagree",
        ),
        (tokens.sample_index, expected_sample, "Token/source sample routes disagree"),
        (
            tokens.source_modality,
            expected_modality,
            "Token/source modality routes disagree",
        ),
        (
            tokens.source_availability,
            expected_availability,
            "Token/source availability routes disagree",
        ),
        (tokens.token_type, expected_token_type, "Token/source type routes disagree"),
        (
            tokens.geometry.coordinate_frame_index,
            expected_frame,
            "Token/source coordinate-frame routes disagree",
        ),
        (tokens.source_root_index, expected_sample, "Token/source root routes disagree"),
        (
            tokens.time_index,
            expected_time_index,
            "Token/source time-index routes disagree",
        ),
        (tokens.agent_index, expected_agent, "Token/source agent routes disagree"),
        (
            tokens.time_index_valid,
            expected_time_index_valid,
            "Token/source time-index validity routes disagree",
        ),
        (
            tokens.time_valid,
            expected_time_valid,
            "Token/source time validity routes disagree",
        ),
        (
            tokens.agent_valid,
            expected_agent_valid,
            "Token/source agent validity routes disagree",
        ),
    )
    for actual, expected, message in route_checks:
        _require(bool((actual == expected[source_route]).all().item()), message)
    timestamp_routes = expected_time_valid[source_route]
    _require(
        bool(
            (
                tokens.time_seconds[timestamp_routes]
                == expected_time_seconds[source_route][timestamp_routes]
            ).all().item()
        ),
        "Token/source timestamp routes disagree",
    )

    support_lengths = tokens.support_offsets[1:] - tokens.support_offsets[:-1]
    support_lengths_long = support_lengths.to(dtype=torch.int64)
    _require(
        bool((support_lengths == support_lengths_long).all().item()),
        "Evidence support offsets are malformed",
    )
    support_element_long = tokens.support_element_index.to(dtype=torch.int64)
    _require(
        bool((tokens.support_element_index == support_element_long).all().item()),
        "Evidence support element indices must be integral",
    )
    support_token_index = torch.repeat_interleave(
        torch.arange(count, dtype=torch.int64, device=device), support_lengths_long
    )
    support_source = source_route[support_token_index]
    source_element_count = source_table(
        [source.source_element_count for source in tokens.sources], dtype=torch.int64
    )
    _require(
        bool(
            (
                support_element_long
                < source_element_count[support_source]
            ).all().item()
        ),
        "Evidence support index exceeds its canonical source element range",
    )

    source_scope = source_table(
        [int(source.effective_support_scope) for source in tokens.sources],
        dtype=torch.int64,
    )
    token_scope = source_scope[source_route]
    direct_scope = token_scope == int(EvidenceEffectiveSupportScopeCode.DIRECT_CSR_EXACT)
    _require(
        bool((support_lengths_long[direct_scope] > 0).all().item()),
        "Direct-CSR evidence tokens require non-empty authoritative support",
    )

    stride = max((source.source_element_count for source in tokens.sources), default=0) + 1
    if support_element_long.numel():
        support_keys = support_source * stride + support_element_long
        unique_support_keys = torch.unique(support_keys)
        unique_support_sources = torch.div(
            unique_support_keys, stride, rounding_mode="floor"
        )
        direct_union_count = torch.bincount(
            unique_support_sources, minlength=source_count
        )
    else:
        direct_union_count = torch.zeros(
            (source_count,), dtype=torch.int64, device=device
        )
    encoded_element_count = source_table(
        [source.encoded_element_count for source in tokens.sources], dtype=torch.int64
    )
    source_wide_scope = (
        (source_scope == int(EvidenceEffectiveSupportScopeCode.SOURCE_ENCODED_UNION_EXACT))
        | (
            source_scope
            == int(EvidenceEffectiveSupportScopeCode.SOURCE_ENCODED_UNION_CONSERVATIVE)
        )
    )
    _require(
        bool(
            (
                (encoded_element_count[source_wide_scope] > 0)
                & (
                    direct_union_count[source_wide_scope]
                    == encoded_element_count[source_wide_scope]
                )
            ).all().item()
        ),
        "Source-wide effective support must resolve the complete encoded-element union",
    )
    provenance_only_scope = (
        source_scope == int(EvidenceEffectiveSupportScopeCode.PROVENANCE_ONLY)
    )
    _require(
        bool((direct_union_count[provenance_only_scope] == 0).all().item()),
        "Provenance-only evidence cannot claim direct element support",
    )
    lidar_scope = expected_modality.to(dtype=torch.int64) == int(EvidenceModalityCode.LIDAR)
    _require(
        bool(
            (
                (
                    source_scope[lidar_scope]
                    == int(
                        EvidenceEffectiveSupportScopeCode.SOURCE_ENCODED_UNION_EXACT
                    )
                )
                | (
                    (
                        source_scope[lidar_scope]
                        == int(EvidenceEffectiveSupportScopeCode.PROVENANCE_ONLY)
                    )
                    & (encoded_element_count[lidar_scope] == 0)
                )
            ).all().item()
        ),
        "LiDAR evidence requires exact source-wide support or zero-token provenance-only retention",
    )
    _require(
        all(math.isfinite(source.time_seconds) for source in tokens.sources if source.time_seconds is not None),
        "Evidence source timestamp must be finite",
    )


def validate_local_evidence(evidence: GeoProofLocalEvidence) -> None:
    if isinstance(evidence, CooperativeLocalEvidence):
        groups = (
            evidence.cameras,
            evidence.lidars,
            evidence.maps,
            evidence.traffic_signals,
        )
    elif isinstance(evidence, TrajectoryLocalEvidence):
        groups = (
            evidence.trajectories,
            evidence.maps,
            evidence.traffic_signals,
        )
    else:
        raise ContractValidationError(f"Unsupported local evidence type {type(evidence)!r}")
    for group in groups:
        validate_evidence_token_set(group)
    dimensions = {group.embedding_dim for group in groups}
    _require(len(dimensions) == 1, "All local evidence families must share D_e")


__all__ = ["validate_evidence_token_set", "validate_local_evidence"]
