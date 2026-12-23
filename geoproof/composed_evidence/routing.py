"""Deterministic candidate-support routing before learned evidence weighting."""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from geoproof.composed_evidence.types import (
    CandidateRoutingStrategyCode,
    CandidateSupportRelationCode,
    ComposedGeometryKindCode,
)


@dataclass(frozen=True, slots=True)
class CandidateRoutingPlan:
    anchor_index: torch.Tensor
    candidate_allowed: torch.Tensor
    candidate_relation: torch.Tensor


def _evenly_spaced_indices(indices: torch.Tensor, count: int) -> torch.Tensor:
    if count >= indices.numel():
        return indices
    # Midpoint sampling avoids systematically preferring the beginning of a
    # source while remaining deterministic and independent of tensor values.
    positions = torch.floor(
        (torch.arange(count, device=indices.device, dtype=torch.float64) + 0.5)
        * indices.numel()
        / count
    ).to(dtype=torch.int64)
    return indices[positions]


def stratified_anchor_indices(modality: torch.Tensor, capacity: int) -> torch.Tensor:
    """Allocate bounded anchors across all present source modalities."""

    count = int(modality.numel())
    if count == 0:
        return torch.empty((0,), dtype=torch.int64, device=modality.device)
    if count <= capacity:
        return torch.arange(count, dtype=torch.int64, device=modality.device)
    unique, counts = torch.unique(modality.to(dtype=torch.int64), sorted=True, return_counts=True)
    if unique.numel() > capacity:
        raise ValueError("Evidence capacity cannot represent every present modality")
    exact = counts.to(dtype=torch.float64) * capacity / count
    quotas = torch.floor(exact).to(dtype=torch.int64).clamp_min(1)
    while int(quotas.sum().item()) > capacity:
        reducible = quotas > 1
        if not bool(reducible.any().item()):
            raise ValueError("Cannot satisfy deterministic modality anchor allocation")
        penalties = torch.where(reducible, quotas.to(torch.float64) - exact, -torch.inf)
        quotas[int(torch.argmax(penalties).item())] -= 1
    while int(quotas.sum().item()) < capacity:
        remaining = counts - quotas
        scores = torch.where(
            remaining > 0,
            exact - quotas.to(dtype=torch.float64),
            -torch.inf,
        )
        index = int(torch.argmax(scores).item())
        if not math.isfinite(float(scores[index].item())):
            break
        quotas[index] += 1
    anchors = []
    for value, quota in zip(unique.tolist(), quotas.tolist(), strict=True):
        indices = torch.nonzero(modality == value, as_tuple=False).flatten()
        anchors.append(_evenly_spaced_indices(indices, int(quota)))
    return torch.sort(torch.cat(anchors))[0]


def _geometry_feature(
    kind: torch.Tensor,
    parameters: torch.Tensor,
    parameter_valid: torch.Tensor,
) -> torch.Tensor:
    """Comparable within-kind features; never converts a camera ray to a point."""

    count = parameters.shape[0]
    masked_parameters = torch.where(
        parameter_valid,
        parameters,
        torch.zeros_like(parameters),
    )
    feature = parameters.new_zeros((count, 8), dtype=torch.float64)
    cartesian = kind == int(ComposedGeometryKindCode.CARTESIAN_REGION)
    feature[cartesian, :6] = masked_parameters[cartesian, :6]
    camera = kind == int(ComposedGeometryKindCode.CAMERA_FRUSTUM)
    feature[camera, :3] = masked_parameters[camera, 3:6]
    feature[camera, 3:5] = masked_parameters[camera, 6:8]
    trajectory = kind == int(ComposedGeometryKindCode.TRAJECTORY_POINT_STATE)
    feature[trajectory, :3] = masked_parameters[trajectory, :3]
    map_region = kind == int(ComposedGeometryKindCode.MAP_SPATIAL_REGION)
    feature[map_region, :6] = masked_parameters[map_region, :6]
    signal = kind == int(ComposedGeometryKindCode.SIGNAL_POINT)
    feature[signal, :3] = masked_parameters[signal, :3]
    # A validity signature prevents absent values from becoming geometrically
    # equivalent to observed numeric zero.
    feature[:, 6] = parameter_valid[:, :3].sum(dim=1).to(dtype=torch.float64)
    feature[:, 7] = kind.to(dtype=torch.float64)
    scale = feature.abs().amax(dim=0, keepdim=True).clamp_min(1.0)
    return feature / scale


def _compatibility_matrices(
    anchors: torch.Tensor,
    *,
    kind: torch.Tensor,
    parameters: torch.Tensor,
    parameter_valid: torch.Tensor,
    source_key: torch.Tensor,
    angular_margin_radians: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized optional compatibility, relation, and deterministic score."""

    query_kind = kind[anchors].to(dtype=torch.int64)
    candidate_kind = kind.to(dtype=torch.int64)
    query_parameters = parameters[anchors]
    query_valid = parameter_valid[anchors]
    query_count = anchors.numel()
    count = kind.numel()
    allowed = torch.zeros((query_count, count), dtype=torch.bool, device=kind.device)
    relation = torch.zeros((query_count, count), dtype=torch.int8, device=kind.device)
    score = torch.full(
        (query_count, count), torch.inf, dtype=torch.float64, device=kind.device
    )
    same_source = source_key[anchors, None] == source_key[None, :]
    same_kind = query_kind[:, None] == candidate_kind[None, :]
    exact_code = int(CandidateSupportRelationCode.EXACT_ROUTED_CANDIDATE)
    conservative_code = int(
        CandidateSupportRelationCode.CONSERVATIVE_GEOMETRIC_CANDIDATE
    )

    camera_code = int(ComposedGeometryKindCode.CAMERA_FRUSTUM)
    camera_pairs = (
        (query_kind[:, None] == camera_code)
        & (candidate_kind[None, :] == camera_code)
    )
    camera_valid = query_valid[:, 3:8].all(dim=1)[:, None] & parameter_valid[
        :, 3:8
    ].all(dim=1)[None, :]
    cosine = torch.clamp(
        query_parameters[:, 3:6] @ parameters[:, 3:6].transpose(0, 1),
        -1.0,
        1.0,
    )
    camera_angle = torch.acos(cosine)
    camera_threshold = (
        query_parameters[:, 6:8].abs().amax(dim=1)[:, None]
        + parameters[:, 6:8].abs().amax(dim=1)[None, :]
        + angular_margin_radians
    )
    camera_allowed = camera_pairs & (
        (camera_valid & (camera_angle <= camera_threshold))
        | (~camera_valid & same_source)
    )
    allowed |= camera_allowed
    relation[camera_allowed] = exact_code
    score = torch.where(camera_allowed, camera_angle, score)

    for geometry_code in (
        int(ComposedGeometryKindCode.CARTESIAN_REGION),
        int(ComposedGeometryKindCode.MAP_SPATIAL_REGION),
    ):
        pairs = (
            (query_kind[:, None] == geometry_code)
            & (candidate_kind[None, :] == geometry_code)
        )
        values_valid = query_valid[:, :6].all(dim=1)[:, None] & parameter_valid[
            :, :6
        ].all(dim=1)[None, :]
        distance = torch.cdist(
            query_parameters[:, :3].to(dtype=torch.float64),
            parameters[:, :3].to(dtype=torch.float64),
        )
        reach = torch.linalg.vector_norm(
            query_parameters[:, None, 3:6].abs()
            + parameters[None, :, 3:6].abs(),
            dim=-1,
        )
        pair_allowed = pairs & (
            (values_valid & (distance <= torch.clamp(2.0 * reach, min=1.0)))
            | (~values_valid & same_source)
        )
        allowed |= pair_allowed
        relation[pair_allowed] = exact_code
        score = torch.where(pair_allowed, distance, score)

    other_same_kind = same_kind & ~(
        camera_pairs
        | (
            (query_kind[:, None] == int(ComposedGeometryKindCode.CARTESIAN_REGION))
            & (
                candidate_kind[None, :]
                == int(ComposedGeometryKindCode.CARTESIAN_REGION)
            )
        )
        | (
            (query_kind[:, None] == int(ComposedGeometryKindCode.MAP_SPATIAL_REGION))
            & (
                candidate_kind[None, :]
                == int(ComposedGeometryKindCode.MAP_SPATIAL_REGION)
            )
        )
    )
    other_allowed = other_same_kind & same_source
    other_distance = torch.cdist(
        query_parameters[:, :3].to(dtype=torch.float64),
        parameters[:, :3].to(dtype=torch.float64),
    )
    allowed |= other_allowed
    relation[other_allowed] = exact_code
    score = torch.where(other_allowed, other_distance, score)

    lidar_code = int(ComposedGeometryKindCode.CARTESIAN_REGION)
    # Camera-query -> LiDAR-candidate conservative ray/metric-region gate.
    camera_to_lidar_pairs = (
        (query_kind[:, None] == camera_code)
        & (candidate_kind[None, :] == lidar_code)
    )
    delta = parameters[None, :, :3] - query_parameters[:, None, :3]
    distance = torch.linalg.vector_norm(delta, dim=-1)
    direction = delta / distance.clamp_min(1.0e-12).unsqueeze(-1)
    ray_cosine = torch.clamp(
        (direction * query_parameters[:, None, 3:6]).sum(dim=-1), -1.0, 1.0
    )
    angle = torch.acos(ray_cosine)
    region_radius = torch.linalg.vector_norm(parameters[:, 3:6].abs(), dim=-1)[
        None, :
    ]
    threshold = (
        query_parameters[:, 6:8].abs().amax(dim=1)[:, None]
        + torch.atan2(region_radius, distance.clamp_min(1.0e-12))
        + angular_margin_radians
    )
    cross_valid = query_valid[:, :8].all(dim=1)[:, None] & parameter_valid[
        :, :6
    ].all(dim=1)[None, :]
    camera_lidar_allowed = camera_to_lidar_pairs & cross_valid & (
        (distance <= 1.0e-8) | (angle <= threshold)
    )
    allowed |= camera_lidar_allowed
    relation[camera_lidar_allowed] = conservative_code
    score = torch.where(camera_lidar_allowed, angle, score)

    # LiDAR-query -> camera-candidate uses the candidate ray and query region.
    lidar_to_camera_pairs = (
        (query_kind[:, None] == lidar_code)
        & (candidate_kind[None, :] == camera_code)
    )
    reverse_delta = query_parameters[:, None, :3] - parameters[None, :, :3]
    reverse_distance = torch.linalg.vector_norm(reverse_delta, dim=-1)
    reverse_direction = reverse_delta / reverse_distance.clamp_min(1.0e-12).unsqueeze(-1)
    reverse_cosine = torch.clamp(
        (reverse_direction * parameters[None, :, 3:6]).sum(dim=-1), -1.0, 1.0
    )
    reverse_angle = torch.acos(reverse_cosine)
    query_radius = torch.linalg.vector_norm(
        query_parameters[:, 3:6].abs(), dim=-1
    )[:, None]
    reverse_threshold = (
        parameters[:, 6:8].abs().amax(dim=1)[None, :]
        + torch.atan2(query_radius, reverse_distance.clamp_min(1.0e-12))
        + angular_margin_radians
    )
    reverse_valid = query_valid[:, :6].all(dim=1)[:, None] & parameter_valid[
        :, :8
    ].all(dim=1)[None, :]
    lidar_camera_allowed = lidar_to_camera_pairs & reverse_valid & (
        (reverse_distance <= 1.0e-8) | (reverse_angle <= reverse_threshold)
    )
    allowed |= lidar_camera_allowed
    relation[lidar_camera_allowed] = conservative_code
    score = torch.where(lidar_camera_allowed, reverse_angle, score)
    return allowed, relation, score


def build_geometry_candidate_plan(
    *,
    modality: torch.Tensor,
    kind: torch.Tensor,
    parameters: torch.Tensor,
    parameter_valid: torch.Tensor,
    source_key: torch.Tensor,
    capacity: int,
    strategy: CandidateRoutingStrategyCode,
    optional_topk: int,
    angular_margin_radians: float,
) -> CandidateRoutingPlan:
    """Build a complete deterministic candidate set with no unsupported query."""

    count = int(modality.numel())
    if count == 0:
        raise ValueError("Cannot route an empty evidence root")
    anchors = stratified_anchor_indices(modality, capacity)
    query_count = int(anchors.numel())
    allowed = torch.zeros((query_count, count), dtype=torch.bool, device=modality.device)
    relation = torch.zeros((query_count, count), dtype=torch.int8, device=modality.device)

    if strategy is CandidateRoutingStrategyCode.ALL_LOCAL:
        allowed[:] = True
        same_kind = kind[anchors, None] == kind[None, :]
        relation = torch.where(
            same_kind,
            torch.full_like(
                relation,
                int(CandidateSupportRelationCode.EXACT_ROUTED_CANDIDATE),
            ),
            torch.full_like(
                relation,
                int(
                    CandidateSupportRelationCode.CONSERVATIVE_GEOMETRIC_CANDIDATE
                ),
            ),
        )
        return CandidateRoutingPlan(anchors, allowed, relation)

    # Every source token is first assigned to a same-modality anchor.  This
    # mandatory partition guarantees 100% M2A-token support coverage even when
    # optional geometric edges are sparse or top-k bounded.
    features = _geometry_feature(kind, parameters, parameter_valid)
    for modality_value in torch.unique(modality, sorted=True).tolist():
        token_indices = torch.nonzero(modality == modality_value, as_tuple=False).flatten()
        anchor_rows = torch.nonzero(
            modality[anchors] == modality_value, as_tuple=False
        ).flatten()
        distances = torch.cdist(features[anchors[anchor_rows]], features[token_indices])
        assignment = torch.argmin(distances, dim=0)
        # An emitted query is semantically rooted at its own anchor token.
        # Invalid/equal geometry can otherwise tie every anchor token to the
        # first row, causing later query rows to omit their named anchor.
        own_anchor_matches = (
            token_indices[:, None] == anchors[anchor_rows][None, :]
        ).to(dtype=torch.bool)
        anchor_token_positions, local_anchor_rows = torch.nonzero(
            own_anchor_matches, as_tuple=True
        )
        assignment[anchor_token_positions] = local_anchor_rows
        rows = anchor_rows[assignment]
        allowed[rows, token_indices] = True
        relation[rows, token_indices] = int(
            CandidateSupportRelationCode.EXACT_ROUTED_CANDIDATE
        )

    optional_allowed, optional_relation, optional_score = _compatibility_matrices(
        anchors,
        kind=kind,
        parameters=parameters,
        parameter_valid=parameter_valid,
        source_key=source_key,
        angular_margin_radians=angular_margin_radians,
    )
    optional_allowed &= ~allowed
    if strategy is CandidateRoutingStrategyCode.GEOMETRY_GATED:
        allowed |= optional_allowed
        relation = torch.where(optional_allowed, optional_relation, relation)
    else:
        k = min(optional_topk, count)
        ranked_score = torch.where(
            optional_allowed, optional_score, torch.full_like(optional_score, torch.inf)
        )
        values, columns = torch.topk(
            ranked_score, k=k, dim=1, largest=False, sorted=True
        )
        selected = torch.isfinite(values)
        rows = torch.arange(query_count, device=modality.device)[:, None].expand_as(columns)
        selected_rows = rows[selected]
        selected_columns = columns[selected]
        allowed[selected_rows, selected_columns] = True
        relation[selected_rows, selected_columns] = optional_relation[
            selected_rows, selected_columns
        ]

    if not bool(allowed.any(dim=1).all().item()) or not bool(allowed.any(dim=0).all().item()):
        raise ValueError("Candidate routing lost an emitted query or M2A source token")
    return CandidateRoutingPlan(anchors, allowed, relation)


def build_partition_candidate_plan(
    *,
    features: torch.Tensor,
    capacity: int,
) -> CandidateRoutingPlan:
    """Bound a hierarchy level while assigning every input to one anchor."""

    count = features.shape[0]
    if count == 0:
        raise ValueError("Cannot partition an empty hierarchy level")
    pseudo_modality = torch.zeros((count,), dtype=torch.int64, device=features.device)
    anchors = stratified_anchor_indices(pseudo_modality, capacity)
    normalized = features.to(dtype=torch.float32)
    normalized = normalized / normalized.norm(dim=-1, keepdim=True).clamp_min(1.0e-6)
    distances = torch.cdist(normalized[anchors], normalized)
    assignment = torch.argmin(distances, dim=0)
    allowed = torch.zeros(
        (anchors.numel(), count), dtype=torch.bool, device=features.device
    )
    allowed[assignment, torch.arange(count, device=features.device)] = True
    relation = torch.where(
        allowed,
        torch.full_like(allowed, int(CandidateSupportRelationCode.EXACT_ROUTED_CANDIDATE), dtype=torch.int8),
        torch.zeros_like(allowed, dtype=torch.int8),
    )
    return CandidateRoutingPlan(anchors, allowed, relation)


__all__ = [
    "CandidateRoutingPlan",
    "build_geometry_candidate_plan",
    "build_partition_candidate_plan",
    "stratified_anchor_indices",
]
