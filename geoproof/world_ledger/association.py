"""Typed sparse candidate construction and unbalanced Sinkhorn association.

Production association consumes only aligned M2B evidence and prior public
world state.  Dataset annotations, object identities, and tracking labels are
not part of this module's input surface.
"""

from __future__ import annotations

import math
import time

import torch
from torch import nn

from geoproof.exceptions import ContractValidationError
from geoproof.neural.functional import vector_dot
from geoproof.world_ledger.types import (
    AlignedEvidenceSet,
    AssignmentRouteCode,
    AssociationEdgeRecord,
    AssociationResult,
    CandidateGraph,
    CandidateRelationCode,
    CandidateStrategyCode,
    EvidenceOriginCode,
    HypothesisLifecycleCode,
    WorldGeometryKindCode,
    WorldLedgerConfig,
    WorldLedgerState,
)


def _flatten_hypotheses(
    state: WorldLedgerState,
) -> tuple[tuple[int, int, str], ...]:
    values: list[tuple[int, int, str]] = []
    for slot in range(state.hypothesis_valid.shape[0]):
        for local in range(state.hypothesis_valid.shape[1]):
            if not bool(state.hypothesis_valid[slot, local].item()):
                continue
            if int(state.lifecycle[slot, local].item()) == int(
                HypothesisLifecycleCode.TERMINATED
            ):
                continue
            uid = state.hypothesis_uid_table[slot][local]
            if uid is None:
                raise ContractValidationError("Valid hypothesis is missing persistent identity")
            values.append((slot, local, uid))
    return tuple(sorted(values, key=lambda item: item[2]))


def _time_compatible(
    evidence: AlignedEvidenceSet,
    evidence_index: int,
    state: WorldLedgerState,
    slot: int,
    local: int,
    config: WorldLedgerConfig,
) -> tuple[bool, float, bool]:
    precise = bool(
        evidence.ledger_time_valid[evidence_index].item()
        and state.last_update_time_valid[slot, local].item()
    )
    if not precise:
        return True, 0.0, False
    delta = abs(
        float(evidence.ledger_time_seconds[evidence_index].item())
        - float(state.last_update_time_seconds[slot, local].item())
    )
    return delta <= config.precise_time_gate_seconds, delta, True


def _cartesian_model_scale(
    state: WorldLedgerState, slot: int, local: int
) -> float:
    if not bool(state.model_covariance_valid[slot, local].item()):
        return 0.0
    covariance = state.model_covariance[slot, local]
    return math.sqrt(max(float(torch.trace(covariance).detach().item()), 0.0))


def _overlapping_cartesian_region_cost(
    evidence_parameters: torch.Tensor,
    evidence_valid: torch.Tensor,
    hypothesis_parameters: torch.Tensor,
    hypothesis_valid: torch.Tensor,
) -> float | None:
    """Return a bounded footprint-overlap cost for two typed regions.

    ``CARTESIAN_REGION`` stores center, half extents, and the first two
    orientation-basis columns.  Treating the center as a point fabricates a
    conflict when a moving sensor region shifts by more than the point-match
    radius while its physical footprint still overlaps the prior region.  A
    planar separating-axis test plus the vertical interval is sufficient for
    this 2.5-D contract.  ``None`` means the typed regions do not overlap or
    do not expose the complete region geometry needed to prove overlap.
    """

    if not bool(
        evidence_valid[:12].all().item()
        and hypothesis_valid[:12].all().item()
    ):
        return None

    evidence_basis = evidence_parameters[6:12].reshape(3, 2)[:2].transpose(0, 1)
    hypothesis_basis = (
        hypothesis_parameters[6:12].reshape(3, 2)[:2].transpose(0, 1)
    )
    evidence_norms = torch.linalg.vector_norm(evidence_basis, dim=1)
    hypothesis_norms = torch.linalg.vector_norm(hypothesis_basis, dim=1)
    if not bool(
        torch.isfinite(evidence_norms).all().item()
        and torch.isfinite(hypothesis_norms).all().item()
        and (evidence_norms > 1.0e-9).all().item()
        and (hypothesis_norms > 1.0e-9).all().item()
    ):
        return None
    evidence_axes = evidence_basis / evidence_norms[:, None]
    hypothesis_axes = hypothesis_basis / hypothesis_norms[:, None]
    separating_axes = torch.cat((evidence_axes, hypothesis_axes), dim=0)
    center_delta = evidence_parameters[:2] - hypothesis_parameters[:2]
    evidence_half_extent = evidence_parameters[3:5].abs()
    hypothesis_half_extent = hypothesis_parameters[3:5].abs()
    planar_separation = torch.abs(separating_axes @ center_delta)
    planar_reach = (
        torch.abs(separating_axes @ evidence_axes.transpose(0, 1))
        @ evidence_half_extent
        + torch.abs(separating_axes @ hypothesis_axes.transpose(0, 1))
        @ hypothesis_half_extent
    )
    separation = torch.cat(
        (
            planar_separation,
            torch.abs(evidence_parameters[2] - hypothesis_parameters[2]).reshape(1),
        )
    )
    reach = torch.cat(
        (
            planar_reach,
            (
                evidence_parameters[5].abs()
                + hypothesis_parameters[5].abs()
            ).reshape(1),
        )
    )
    if not bool(
        torch.isfinite(separation).all().item()
        and torch.isfinite(reach).all().item()
        and (separation <= reach + 1.0e-9).all().item()
    ):
        return None
    maximum_ratio = float(
        (separation / reach.clamp_min(1.0e-9)).amax().detach().item()
    )
    return min(max(maximum_ratio, 0.0), 1.0)


def _candidate_relation(
    evidence: AlignedEvidenceSet,
    evidence_index: int,
    state: WorldLedgerState,
    slot: int,
    local: int,
    config: WorldLedgerConfig,
) -> tuple[CandidateRelationCode, float, bool, float] | None:
    if not bool(evidence.transform_valid[evidence_index].item()):
        return None
    evidence_kind = WorldGeometryKindCode(
        int(evidence.ledger_geometry.kind[evidence_index].item())
    )
    hypothesis_kind = WorldGeometryKindCode(
        int(state.geometry.kind[slot, local].item())
    )
    time_ok, delta, delta_valid = _time_compatible(
        evidence, evidence_index, state, slot, local, config
    )
    native_track_uid = evidence.lineage[evidence_index].native_track_uid
    if (
        evidence.origin is EvidenceOriginCode.TRAJECTORY_NATIVE
        and native_track_uid is not None
    ):
        if state.native_track_uid_table[slot][local] == native_track_uid:
            return (
                CandidateRelationCode.TRAJECTORY_NATIVE_IDENTITY,
                0.0,
                delta_valid,
                0.0,
            )
        # Published trajectory identity is authoritative for this root.  It
        # must never be reassigned to a different native track through learned
        # geometry/semantic scores.  This branch is unreachable for physical
        # sensor evidence, whose identity inputs remain forbidden.
        return None

    if (
        config.candidate_strategy is not CandidateStrategyCode.ALL_TYPE_COMPATIBLE
        and not time_ok
    ):
        return None

    cartesian_evidence = evidence_kind in (
        WorldGeometryKindCode.CARTESIAN_REGION,
        WorldGeometryKindCode.TRAJECTORY_POINT_STATE,
    )
    cartesian_hypothesis = hypothesis_kind in (
        WorldGeometryKindCode.CARTESIAN_REGION,
        WorldGeometryKindCode.TRAJECTORY_POINT_STATE,
    )
    if cartesian_evidence and cartesian_hypothesis:
        if not bool(
            evidence.ledger_geometry.parameter_valid[evidence_index, :2].all().item()
            and state.geometry.parameter_valid[slot, local, :2].all().item()
        ):
            return None
        dimensions = 3 if bool(
            evidence.ledger_geometry.parameter_valid[evidence_index, 2].item()
            and state.geometry.parameter_valid[slot, local, 2].item()
        ) else 2
        distance = float(
            torch.linalg.vector_norm(
                evidence.ledger_geometry.parameters[evidence_index, :dimensions]
                - state.geometry.parameters[slot, local, :dimensions]
            ).detach().item()
        )
        expansion = 0.0
        if config.candidate_strategy in (
            CandidateStrategyCode.GEOMETRY_TIME_UNCERTAINTY_GATED,
            CandidateStrategyCode.TYPED_SPARSE,
        ):
            expansion = _cartesian_model_scale(state, slot, local)
        compatible_radius = config.cartesian_match_radius_m + expansion
        conflict_radius = config.cartesian_conflict_radius_m + expansion
        conflict_span = max(conflict_radius - compatible_radius, 1.0e-9)
        region_overlap_cost = None
        if (
            evidence_kind is WorldGeometryKindCode.CARTESIAN_REGION
            and hypothesis_kind is WorldGeometryKindCode.CARTESIAN_REGION
            and distance > compatible_radius
            and distance <= conflict_radius
        ):
            region_overlap_cost = _overlapping_cartesian_region_cost(
                evidence.ledger_geometry.parameters[evidence_index],
                evidence.ledger_geometry.parameter_valid[evidence_index],
                state.geometry.parameters[slot, local],
                state.geometry.parameter_valid[slot, local],
            )
        if config.candidate_strategy is CandidateStrategyCode.ALL_TYPE_COMPATIBLE:
            relation = (
                CandidateRelationCode.CARTESIAN_COMPATIBLE
                if distance <= compatible_radius or region_overlap_cost is not None
                else CandidateRelationCode.CARTESIAN_CONFLICT
            )
            geometric_cost = (
                (
                    region_overlap_cost
                    if region_overlap_cost is not None
                    else distance / compatible_radius
                )
                if relation is CandidateRelationCode.CARTESIAN_COMPATIBLE
                else 1.0 + (distance - compatible_radius) / conflict_span
            )
            return relation, distance, delta_valid, geometric_cost
        if distance <= compatible_radius:
            return (
                CandidateRelationCode.CARTESIAN_COMPATIBLE,
                distance,
                delta_valid,
                distance / compatible_radius,
            )
        if region_overlap_cost is not None:
            return (
                CandidateRelationCode.CARTESIAN_COMPATIBLE,
                distance,
                delta_valid,
                region_overlap_cost,
            )
        if distance <= conflict_radius:
            return (
                CandidateRelationCode.CARTESIAN_CONFLICT,
                distance,
                delta_valid,
                1.0 + (distance - compatible_radius) / conflict_span,
            )
        return None

    if evidence_kind is WorldGeometryKindCode.CAMERA_FRUSTUM and cartesian_hypothesis:
        if not bool(
            evidence.ledger_geometry.parameter_valid[evidence_index, :6].all().item()
            and state.geometry.parameter_valid[slot, local, :3].all().item()
        ):
            return None
        origin = evidence.ledger_geometry.parameters[evidence_index, :3]
        ray = evidence.ledger_geometry.parameters[evidence_index, 3:6]
        target = state.geometry.parameters[slot, local, :3] - origin
        target = target / torch.linalg.vector_norm(target).clamp_min(1.0e-12)
        cosine = torch.clamp(vector_dot(ray, target), -1.0, 1.0)
        angle = float(torch.acos(cosine).detach().item())
        if (
            config.candidate_strategy is CandidateStrategyCode.ALL_TYPE_COMPATIBLE
            or angle <= config.camera_ray_angle_radians
        ):
            return (
                CandidateRelationCode.CAMERA_CONSTRAINS_CARTESIAN,
                angle,
                delta_valid,
                angle / config.camera_ray_angle_radians,
            )
        return None

    if (
        evidence_kind is WorldGeometryKindCode.CAMERA_FRUSTUM
        and hypothesis_kind is WorldGeometryKindCode.CAMERA_FRUSTUM
    ):
        if not bool(
            evidence.ledger_geometry.parameter_valid[evidence_index, 3:6].all().item()
            and state.geometry.parameter_valid[slot, local, 3:6].all().item()
        ):
            return None
        cosine = torch.clamp(
            vector_dot(
                evidence.ledger_geometry.parameters[evidence_index, 3:6],
                state.geometry.parameters[slot, local, 3:6],
            ),
            -1.0,
            1.0,
        )
        angle = float(torch.acos(cosine).detach().item())
        if (
            config.candidate_strategy is CandidateStrategyCode.ALL_TYPE_COMPATIBLE
            or angle <= config.camera_ray_angle_radians
        ):
            return (
                CandidateRelationCode.FRUSTUM_COMPATIBLE,
                angle,
                delta_valid,
                angle / config.camera_ray_angle_radians,
            )
    return None


def build_candidate_graph(
    evidence: AlignedEvidenceSet,
    state: WorldLedgerState,
    config: WorldLedgerConfig,
) -> CandidateGraph:
    """Build deterministic typed edges before any learned association score."""

    hypotheses = _flatten_hypotheses(state)
    device = evidence.embeddings.device
    offsets = [0]
    candidate_indices: list[int] = []
    relations: list[int] = []
    costs: list[float] = []
    distances: list[float] = []
    distance_valid: list[bool] = []
    deltas: list[float] = []
    delta_valid_values: list[bool] = []
    for evidence_index in range(evidence.evidence_count):
        for hypothesis_index, (slot, local, _uid) in enumerate(hypotheses):
            result = _candidate_relation(
                evidence, evidence_index, state, slot, local, config
            )
            if result is None:
                continue
            relation, geometric_value, delta_valid, geometric_cost = result
            candidate_indices.append(hypothesis_index)
            relations.append(int(relation))
            distances.append(geometric_value)
            distance_valid.append(True)
            time_delta = (
                abs(
                    float(evidence.ledger_time_seconds[evidence_index].item())
                    - float(state.last_update_time_seconds[slot, local].item())
                )
                if delta_valid
                else 0.0
            )
            deltas.append(time_delta)
            delta_valid_values.append(delta_valid)
            # Cartesian cost is continuous across the effective (possibly
            # covariance-expanded) match/conflict boundary: compatible
            # candidates occupy [0, 1], while gated conflicts occupy [1, 2].
            # This prevents a farther conflict from becoming cheaper merely
            # because it was divided by the larger conflict radius.
            costs.append(
                geometric_cost
                + (time_delta / config.precise_time_gate_seconds if delta_valid else 0.0)
            )
        offsets.append(len(candidate_indices))
    return CandidateGraph(
        evidence_count=evidence.evidence_count,
        hypothesis_count=len(hypotheses),
        hypothesis_slot_index=torch.tensor(
            [item[0] for item in hypotheses], dtype=torch.int64, device=device
        ),
        hypothesis_local_index=torch.tensor(
            [item[1] for item in hypotheses], dtype=torch.int64, device=device
        ),
        candidate_offsets=torch.tensor(offsets, dtype=torch.int64, device=device),
        candidate_hypothesis_index=torch.tensor(
            candidate_indices, dtype=torch.int64, device=device
        ),
        candidate_relation=torch.tensor(relations, dtype=torch.int8, device=device),
        deterministic_cost=torch.tensor(costs, dtype=torch.float32, device=device),
        geometry_distance=torch.tensor(distances, dtype=torch.float32, device=device),
        geometry_distance_valid=torch.tensor(
            distance_valid, dtype=torch.bool, device=device
        ),
        time_delta_seconds=torch.tensor(deltas, dtype=torch.float32, device=device),
        time_delta_valid=torch.tensor(
            delta_valid_values, dtype=torch.bool, device=device
        ),
    )


def unbalanced_sinkhorn(
    logits: torch.Tensor,
    candidate_mask: torch.Tensor,
    *,
    real_column_count: int,
    iterations: int,
    temperature: float,
    real_column_capacity_group_index: torch.Tensor | None = None,
) -> torch.Tensor:
    """Rectangular FP32 transport with source-grouped real-column capacity.

    Every evidence row has unit mass.  Existing-hypothesis columns have at most
    unit capacity *within each independent source group*.  This retains
    one-to-one competition among evidence emitted by the same source while
    permitting mutually independent agents to support the same persistent
    hypothesis in one cooperative update.  The final two columns (new and
    dustbin) absorb unbalanced mass and are intentionally not column-normalized.

    Omitting ``real_column_capacity_group_index`` preserves the historical
    single-global-group behavior for explicit compatibility tests.  Production
    association always supplies the authenticated source grouping.
    """

    if logits.ndim != 2 or candidate_mask.shape != logits.shape:
        raise ContractValidationError("Sinkhorn logits/mask shape mismatch")
    if real_column_count < 0 or real_column_count + 2 != logits.shape[1]:
        raise ContractValidationError("Sinkhorn requires exactly new and dustbin slack")
    if logits.shape[0] == 0:
        return logits.to(dtype=torch.float32)
    if not bool(candidate_mask[:, real_column_count:].any(dim=1).all().item()):
        raise ContractValidationError("Every evidence row requires a slack route")
    if real_column_capacity_group_index is None:
        capacity_group_index = torch.zeros(
            (logits.shape[0],), dtype=torch.int64, device=logits.device
        )
    else:
        if (
            real_column_capacity_group_index.ndim != 1
            or real_column_capacity_group_index.shape[0] != logits.shape[0]
            or real_column_capacity_group_index.dtype != torch.int64
            or real_column_capacity_group_index.device != logits.device
        ):
            raise ContractValidationError(
                "Sinkhorn real-column capacity groups are not canonical"
            )
        capacity_group_index = real_column_capacity_group_index
    if bool((capacity_group_index < 0).any().item()):
        raise ContractValidationError(
            "Sinkhorn real-column capacity group indices must be nonnegative"
        )
    capacity_groups = torch.unique(capacity_group_index, sorted=True)
    if not torch.equal(
        capacity_groups,
        torch.arange(
            capacity_groups.numel(), dtype=torch.int64, device=logits.device
        ),
    ):
        raise ContractValidationError(
            "Sinkhorn real-column capacity groups must be dense and canonical"
        )
    with torch.autocast(device_type=logits.device.type, enabled=False):
        values = logits.to(dtype=torch.float32) / temperature
        negative = torch.full_like(values, -torch.inf)
        log_weights = torch.where(candidate_mask, values, negative)
        for _ in range(iterations):
            log_weights = log_weights - torch.logsumexp(
                log_weights, dim=1, keepdim=True
            )
            if real_column_count:
                real = log_weights[:, :real_column_count]
                row_adjustment = torch.zeros_like(real)
                for group_index in range(int(capacity_groups.numel())):
                    group_rows = capacity_group_index == group_index
                    group_candidate_mask = (
                        group_rows[:, None]
                        & candidate_mask[:, :real_column_count]
                    )
                    active_group_columns = group_candidate_mask.any(dim=0)
                    # Calling logsumexp on an all-masked ``-inf`` column has
                    # an undefined (NaN) backward.  Substitute constants only
                    # for inactive columns, then apply the adjustment solely
                    # to rows in this authenticated source group.
                    group_values = torch.where(
                        group_candidate_mask, real, negative[:, :real_column_count]
                    )
                    safe_group_values = torch.where(
                        active_group_columns.unsqueeze(0),
                        group_values,
                        torch.zeros_like(group_values),
                    )
                    group_log_mass = torch.logsumexp(
                        safe_group_values, dim=0, keepdim=True
                    )
                    group_adjustment = torch.where(
                        active_group_columns.unsqueeze(0),
                        torch.clamp(group_log_mass, min=0.0),
                        torch.zeros_like(group_log_mass),
                    )
                    row_adjustment = row_adjustment + (
                        group_rows[:, None].to(real.dtype) * group_adjustment
                    )
                real = real - row_adjustment
                log_weights = torch.cat(
                    (real, log_weights[:, real_column_count:]), dim=1
                )
        weights = torch.exp(log_weights)
        weights = torch.where(candidate_mask, weights, torch.zeros_like(weights))
        if real_column_count:
            real = weights[:, :real_column_count]
            row_scale = torch.zeros_like(real)
            for group_index in range(int(capacity_groups.numel())):
                group_rows = capacity_group_index == group_index
                group_mass = torch.where(
                    group_rows[:, None], real, torch.zeros_like(real)
                ).sum(dim=0, keepdim=True)
                group_scale = torch.clamp(
                    1.0 / group_mass.clamp_min(1.0e-12), max=1.0
                )
                row_scale = row_scale + (
                    group_rows[:, None].to(real.dtype) * group_scale
                )
            real = real * row_scale
        else:
            real = weights[:, :0]
        slack = weights[:, real_column_count:]
        remaining = (1.0 - real.sum(dim=1, keepdim=True)).clamp_min(0.0)
        slack = slack * remaining / slack.sum(dim=1, keepdim=True).clamp_min(1.0e-12)
        result = torch.cat((real, slack), dim=1)
        result = torch.where(candidate_mask, result, torch.zeros_like(result))
    return result


def _association_capacity_groups(
    evidence: AlignedEvidenceSet,
) -> tuple[torch.Tensor, tuple[tuple[str, ...], ...]]:
    """Return canonical source-agent capacity groups for one sequence update.

    Dataset names and adapter routes are intentionally absent.  The grouping
    uses only authenticated M2C lineage.  A declared root agent is the primary
    source boundary; otherwise the exact nonempty leaf-agent set is used.
    Evidence without any authenticated agent identity shares one conservative
    unresolved group, retaining historical one-to-one behavior.
    """

    if len(evidence.lineage) != evidence.evidence_count:
        raise ContractValidationError(
            "Association capacity lineage count differs from evidence"
        )
    keys: list[tuple[str, ...]] = []
    for evidence_index, lineage in enumerate(evidence.lineage):
        declared_agent_valid = bool(
            evidence.source_agent_valid[evidence_index].item()
        )
        declared_agent_index = int(
            evidence.source_agent_index[evidence_index].item()
        )
        if declared_agent_valid != (lineage.source_agent_uid is not None):
            raise ContractValidationError(
                "Association capacity root-agent validity differs from lineage"
            )
        if declared_agent_valid != (declared_agent_index >= 0):
            raise ContractValidationError(
                "Association capacity root-agent index differs from validity"
            )
        if lineage.source_agent_uid is not None:
            if not isinstance(lineage.source_agent_uid, str) or not (
                lineage.source_agent_uid.strip()
            ):
                raise ContractValidationError(
                    "Association capacity root-agent identity is empty"
                )
            key = ("source_agent_uid", lineage.source_agent_uid)
        else:
            if any(
                leaf.agent_id is not None
                and (
                    not isinstance(leaf.agent_id, str)
                    or not leaf.agent_id.strip()
                )
                for leaf in lineage.leaf_sources
            ):
                raise ContractValidationError(
                    "Association capacity leaf-agent identity is empty"
                )
            leaf_agents = tuple(
                sorted(
                    {
                        leaf.agent_id
                        for leaf in lineage.leaf_sources
                        if leaf.agent_id is not None
                    }
                )
            )
            key = (
                ("leaf_agent_set", *leaf_agents)
                if leaf_agents
                else ("unresolved_source_agent",)
            )
        keys.append(key)
    table = tuple(sorted(set(keys)))
    table_index = {key: index for index, key in enumerate(table)}
    return (
        torch.tensor(
            [table_index[key] for key in keys],
            dtype=torch.int64,
            device=evidence.embeddings.device,
        ),
        table,
    )


class EvidenceHypothesisAssociation(nn.Module):
    """Learned residual scoring only inside the deterministic candidate graph."""

    def __init__(self, config: WorldLedgerConfig) -> None:
        super().__init__()
        self.config = config
        hidden = config.association_hidden_dim
        self.evidence_projection = nn.Sequential(
            nn.LayerNorm(config.input_evidence_dim),
            nn.Linear(config.input_evidence_dim, hidden),
            nn.GELU(),
        )
        self.hypothesis_projection = nn.Sequential(
            nn.LayerNorm(config.world_embedding_dim),
            nn.Linear(config.world_embedding_dim, hidden),
            nn.GELU(),
        )
        self.pair_residual = nn.Sequential(
            nn.Linear(2 * hidden + 8, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )
        self.new_head = nn.Linear(hidden, 1)
        self.dustbin_head = nn.Linear(hidden, 1)
        nn.init.zeros_(self.pair_residual[-1].weight)
        nn.init.zeros_(self.pair_residual[-1].bias)
        nn.init.zeros_(self.new_head.weight)
        nn.init.zeros_(self.new_head.bias)
        nn.init.zeros_(self.dustbin_head.weight)
        nn.init.constant_(self.dustbin_head.bias, -1.0)

    def forward(
        self, evidence: AlignedEvidenceSet, state: WorldLedgerState
    ) -> AssociationResult:
        if evidence.embeddings.shape[1] != self.config.input_evidence_dim:
            raise ContractValidationError("M2B evidence width differs from M2C configuration")
        stage_times: list[tuple[str, float]] = []
        stage_start = time.perf_counter()
        graph = build_candidate_graph(evidence, state, self.config)
        stage_times.append(("candidate_construction", time.perf_counter() - stage_start))
        count = evidence.evidence_count
        hypothesis_count = graph.hypothesis_count
        device = evidence.embeddings.device
        if count == 0:
            # Some CPU backends do not accept a zero-row LayerNorm even when
            # its trailing width is valid.  There is also no learned score to
            # compute when a replay step contains only context evidence.  Keep
            # the full active-hypothesis index in the candidate graph, but
            # return contract-shaped empty assignment tensors without entering
            # any projection.  The ledger still executes lifecycle aging,
            # retirement, and context updates for this ordinal step.
            stage_start = time.perf_counter()
            logits = torch.empty(
                (0, hypothesis_count + 2), dtype=torch.float32, device=device
            )
            mask = torch.empty_like(logits, dtype=torch.bool)
            stage_times.append(
                ("association_scoring", time.perf_counter() - stage_start)
            )
            stage_start = time.perf_counter()
            weights = torch.empty_like(logits)
            stage_times.append(
                ("sinkhorn_assignment", time.perf_counter() - stage_start)
            )
            stage_start = time.perf_counter()
            return AssociationResult(
                weights=weights,
                logits=logits,
                candidate_mask=mask,
                selected_route=torch.empty((0,), dtype=torch.int8, device=device),
                selected_hypothesis_index=torch.empty(
                    (0,), dtype=torch.int64, device=device
                ),
                edges=(),
                candidate_graph=graph,
                real_column_capacity_group_index=torch.empty(
                    (0,), dtype=torch.int64, device=device
                ),
                real_column_capacity_group_table=(),
                stage_latency_seconds=(
                    *stage_times,
                    ("association_selection", time.perf_counter() - stage_start),
                ),
            )
        stage_start = time.perf_counter()
        learned_evidence = self.evidence_projection(evidence.embeddings)
        if hypothesis_count:
            slots = graph.hypothesis_slot_index
            locals_ = graph.hypothesis_local_index
            learned_hypotheses = self.hypothesis_projection(
                state.embeddings[slots, locals_]
            )
        else:
            learned_hypotheses = torch.empty(
                (0, self.config.association_hidden_dim),
                dtype=learned_evidence.dtype,
                device=device,
            )
        logits = torch.full(
            (count, hypothesis_count + 2),
            -torch.inf,
            dtype=torch.float32,
            device=device,
        )
        mask = torch.zeros_like(logits, dtype=torch.bool)
        relation_by_pair: dict[tuple[int, int], tuple[int, float]] = {}
        native_identity_available = torch.zeros(
            (count,), dtype=torch.bool, device=device
        )
        for evidence_index in range(count):
            row_start = int(graph.candidate_offsets[evidence_index].item())
            end = int(graph.candidate_offsets[evidence_index + 1].item())
            for edge_index in range(row_start, end):
                hypothesis_index = int(
                    graph.candidate_hypothesis_index[edge_index].item()
                )
                relation = int(graph.candidate_relation[edge_index].item())
                cost = graph.deterministic_cost[edge_index]
                pair_features = torch.stack(
                    (
                        -cost,
                        graph.geometry_distance[edge_index],
                        graph.geometry_distance_valid[edge_index].to(torch.float32),
                        graph.time_delta_seconds[edge_index],
                        graph.time_delta_valid[edge_index].to(torch.float32),
                        evidence.evidence_strength[evidence_index].to(torch.float32),
                        evidence.conflict_score[evidence_index].to(torch.float32),
                        torch.tensor(
                            relation / max(int(value) for value in CandidateRelationCode),
                            dtype=torch.float32,
                            device=device,
                        ),
                    )
                ).to(dtype=learned_evidence.dtype)
                residual = self.pair_residual(
                    torch.cat(
                        (
                            learned_evidence[evidence_index],
                            learned_hypotheses[hypothesis_index],
                            pair_features,
                        )
                    )
                ).squeeze(-1)
                logits[evidence_index, hypothesis_index] = (
                    2.0 - cost + residual.to(torch.float32)
                )
                mask[evidence_index, hypothesis_index] = True
                relation_by_pair[(evidence_index, hypothesis_index)] = (
                    relation,
                    float(cost.detach().item()),
                )
                if relation == int(CandidateRelationCode.TRAJECTORY_NATIVE_IDENTITY):
                    native_identity_available[evidence_index] = True
        logits[:, hypothesis_count] = self.new_head(learned_evidence).squeeze(-1).to(
            torch.float32
        )
        logits[:, hypothesis_count + 1] = self.dustbin_head(
            learned_evidence
        ).squeeze(-1).to(torch.float32)
        # A valid transformed item may instantiate a source-backed birth.  An
        # untransformable item has only the explicit dustbin route.  Likewise,
        # a trajectory-native state with an existing published track identity
        # may update that identity or remain unmatched, but cannot duplicate it
        # as a fresh entity merely because Sinkhorn column capacity is active.
        mask[:, hypothesis_count] = (
            evidence.transform_valid & ~native_identity_available
        )
        mask[:, hypothesis_count + 1] = True
        stage_times.append(("association_scoring", time.perf_counter() - stage_start))
        stage_start = time.perf_counter()
        capacity_group_index, capacity_group_table = _association_capacity_groups(
            evidence
        )
        weights = unbalanced_sinkhorn(
            logits,
            mask,
            real_column_count=hypothesis_count,
            iterations=self.config.sinkhorn_iterations,
            temperature=self.config.sinkhorn_temperature,
            real_column_capacity_group_index=capacity_group_index,
        )
        stage_times.append(("sinkhorn_assignment", time.perf_counter() - stage_start))
        stage_start = time.perf_counter()
        selected = torch.argmax(weights, dim=1)
        routes = torch.full(
            (count,),
            int(AssignmentRouteCode.UNMATCHED_DUSTBIN),
            dtype=torch.int8,
            device=device,
        )
        hypothesis_selection = torch.full(
            (count,), -1, dtype=torch.int64, device=device
        )
        existing = selected < hypothesis_count
        routes[existing] = int(AssignmentRouteCode.EXISTING_HYPOTHESIS)
        hypothesis_selection[existing] = selected[existing]
        routes[selected == hypothesis_count] = int(AssignmentRouteCode.NEW_BIRTH)

        edge_records: list[AssociationEdgeRecord] = []
        hypothesis_uids = tuple(
            state.hypothesis_uid_table[
                int(graph.hypothesis_slot_index[index].item())
            ][int(graph.hypothesis_local_index[index].item())]
            for index in range(hypothesis_count)
        )
        for evidence_index, lineage in enumerate(evidence.lineage):
            selected_column = int(selected[evidence_index].item())
            route = AssignmentRouteCode(int(routes[evidence_index].item()))
            relation_value = relation_by_pair.get((evidence_index, selected_column))
            edge_records.append(
                AssociationEdgeRecord(
                    evidence_uid=lineage.stable_evidence_uid,
                    hypothesis_uid=(
                        hypothesis_uids[selected_column]
                        if selected_column < hypothesis_count
                        else None
                    ),
                    relation=(
                        CandidateRelationCode(relation_value[0])
                        if relation_value is not None
                        else None
                    ),
                    deterministic_cost=(
                        relation_value[1] if relation_value is not None else None
                    ),
                    learned_logit=float(logits[evidence_index, selected_column].detach().item()),
                    assignment_weight=float(weights[evidence_index, selected_column].detach().item()),
                    selected_route=route,
                )
            )
        return AssociationResult(
            weights=weights,
            logits=logits,
            candidate_mask=mask,
            selected_route=routes,
            selected_hypothesis_index=hypothesis_selection,
            edges=tuple(edge_records),
            candidate_graph=graph,
            real_column_capacity_group_index=capacity_group_index,
            real_column_capacity_group_table=capacity_group_table,
            stage_latency_seconds=(
                *stage_times,
                ("association_selection", time.perf_counter() - stage_start),
            ),
        )


__all__ = [
    "EvidenceHypothesisAssociation",
    "build_candidate_graph",
    "unbalanced_sinkhorn",
]
