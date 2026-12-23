"""World-ledger state construction and native-device invariants."""

from __future__ import annotations

import torch

from geoproof.exceptions import ContractValidationError
from geoproof.world_ledger.types import (
    WORLD_LEDGER_INTERFACE_VERSION,
    ConflictStateCode,
    EvidenceOriginCode,
    HypothesisLifecycleCode,
    LedgerSampleDescriptor,
    MotionOriginCode,
    MotionTimeBasisCode,
    TypedWorldGeometry,
    WorldContextMemory,
    WorldEntityReference,
    WorldHypothesisReference,
    WorldLedgerConfig,
    WorldLedgerState,
    WorldSupportGraph,
)


def empty_world_ledger_state(
    descriptor: LedgerSampleDescriptor,
    config: WorldLedgerConfig,
    *,
    device: torch.device | str,
    dtype: torch.dtype = torch.float32,
) -> WorldLedgerState:
    if descriptor.origin not in (
        EvidenceOriginCode.SENSOR_OBSERVATION,
        EvidenceOriginCode.TRAJECTORY_NATIVE,
    ):
        raise ContractValidationError("Unknown ledger input origin")
    target = torch.device(device)
    m = config.world_slot_capacity
    k = config.hypothesis_capacity
    shape = (m, k)
    zeros_bool = torch.zeros(shape, dtype=torch.bool, device=target)
    zeros_float = torch.zeros(shape, dtype=torch.float32, device=target)
    geometry = TypedWorldGeometry(
        kind=torch.zeros(shape, dtype=torch.int8, device=target),
        parameters=torch.zeros(
            (m, k, 16), dtype=torch.float64, device=target
        ),
        parameter_valid=torch.zeros(
            (m, k, 16), dtype=torch.bool, device=target
        ),
        frame_index=torch.zeros(shape, dtype=torch.int64, device=target),
        frame_table=(descriptor.ledger_frame_id,),
    )
    support_graph = WorldSupportGraph(
        offsets=torch.zeros((m * k + 1,), dtype=torch.int64, device=target),
        evidence_lineage_index=torch.empty((0,), dtype=torch.int64, device=target),
        association_edge_index=torch.empty((0,), dtype=torch.int64, device=target),
        evidence_lineage=(),
        association_edges=(),
        update_events=(),
    )
    context = WorldContextMemory(
        embeddings=torch.empty(
            (0, config.world_embedding_dim), dtype=dtype, device=target
        ),
        semantic=torch.empty((0, config.semantic_dim), dtype=dtype, device=target),
        records=(),
        entity_key_table=(),
        current_record_index=torch.empty((0,), dtype=torch.int64, device=target),
        consumed_evidence_uids=(),
    )
    return WorldLedgerState(
        interface_version=WORLD_LEDGER_INTERFACE_VERSION,
        sequence_uid=descriptor.sequence_uid,
        dataset_id=descriptor.dataset_id,
        split=descriptor.split,
        origin=descriptor.origin,
        ledger_frame_id=descriptor.ledger_frame_id,
        ledger_frame_source=descriptor.ledger_frame_source,
        frame_derivation=descriptor.frame_derivation,
        step_index=-1,
        latest_time_seconds=0.0,
        latest_time_valid=False,
        latest_ordinal_index=-1,
        slot_uid_table=(None,) * m,
        slot_generation=torch.zeros((m,), dtype=torch.int64, device=target),
        slot_birth_step=torch.full((m,), -1, dtype=torch.int64, device=target),
        slot_birth_time_seconds=torch.zeros((m,), dtype=torch.float64, device=target),
        slot_birth_time_valid=torch.zeros((m,), dtype=torch.bool, device=target),
        hypothesis_uid_table=tuple((None,) * k for _ in range(m)),
        native_track_uid_table=tuple((None,) * k for _ in range(m)),
        slot_valid=torch.zeros((m,), dtype=torch.bool, device=target),
        hypothesis_valid=zeros_bool.clone(),
        lifecycle=torch.zeros(shape, dtype=torch.int8, device=target),
        belief_logits=zeros_float.clone(),
        embeddings=torch.zeros(
            (m, k, config.world_embedding_dim), dtype=dtype, device=target
        ),
        semantic=torch.zeros(
            (m, k, config.semantic_dim), dtype=dtype, device=target
        ),
        geometry=geometry,
        uncertainty_kind=torch.zeros(shape, dtype=torch.int8, device=target),
        model_uncertainty_parameters=torch.zeros(
            (m, k, 12), dtype=torch.float32, device=target
        ),
        model_uncertainty_parameter_valid=torch.zeros(
            (m, k, 12), dtype=torch.bool, device=target
        ),
        model_covariance=torch.zeros(
            (m, k, 3, 3), dtype=torch.float32, device=target
        ),
        model_covariance_valid=zeros_bool.clone(),
        source_physical_covariance=torch.zeros(
            (m, k, 3, 3), dtype=torch.float32, device=target
        ),
        source_physical_covariance_known=zeros_bool.clone(),
        motion=torch.zeros((m, k, 3), dtype=torch.float32, device=target),
        motion_valid=torch.zeros((m, k, 3), dtype=torch.bool, device=target),
        motion_origin=torch.full(
            shape, int(MotionOriginCode.UNKNOWN), dtype=torch.int8, device=target
        ),
        motion_time_basis=torch.full(
            shape, int(MotionTimeBasisCode.UNKNOWN), dtype=torch.int8, device=target
        ),
        last_update_time_seconds=torch.zeros(
            shape, dtype=torch.float64, device=target
        ),
        last_update_time_valid=zeros_bool.clone(),
        last_update_step=torch.full(
            shape, -1, dtype=torch.int64, device=target
        ),
        age_steps=torch.zeros(shape, dtype=torch.int64, device=target),
        conflict_state=torch.full(
            shape, int(ConflictStateCode.NONE), dtype=torch.int8, device=target
        ),
        support_count=torch.zeros(shape, dtype=torch.int64, device=target),
        supporting_agent_count=torch.zeros(
            shape, dtype=torch.int64, device=target
        ),
        supporting_modality_mask=torch.zeros(
            shape, dtype=torch.int16, device=target
        ),
        temporal_support_span_seconds=torch.zeros(
            shape, dtype=torch.float64, device=target
        ),
        temporal_support_span_valid=zeros_bool.clone(),
        support_graph=support_graph,
        context_memory=context,
        consumed_evidence_uids=(),
        retired_generation_count=0,
        slot_reuse_count=0,
        retired_entities=(),
    )


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ContractValidationError(message)


def _positive_definite_3x3(matrices: torch.Tensor) -> torch.Tensor:
    """Batched Sylvester criterion using only native elementwise operations.

    Aurora's current XPU backend host-falls back for ``linalg.cholesky_ex``.
    World covariance is exactly 3x3, so symmetry plus positive leading
    principal minors is an equivalent positive-definite invariant and avoids
    copying a covariance population to the CPU.
    """

    values = matrices.to(torch.float32)
    transpose = values.transpose(-1, -2)
    symmetry_tolerance = 1.0e-7 + 1.0e-5 * torch.maximum(
        values.abs(), transpose.abs()
    )
    symmetric = ((values - transpose).abs() <= symmetry_tolerance).all(
        dim=(-2, -1)
    )
    a = values[:, 0, 0]
    b = values[:, 0, 1]
    c = values[:, 0, 2]
    d = values[:, 1, 0]
    e = values[:, 1, 1]
    f = values[:, 1, 2]
    g = values[:, 2, 0]
    h = values[:, 2, 1]
    i = values[:, 2, 2]
    leading_two = a * e - b * d
    determinant = a * (e * i - f * h) - b * (d * i - f * g) + c * (
        d * h - e * g
    )
    return (
        torch.isfinite(values).all(dim=(-2, -1))
        & symmetric
        & (a > 0.0)
        & (leading_two > 0.0)
        & (determinant > 0.0)
    )


def validate_world_ledger_state(
    state: WorldLedgerState, config: WorldLedgerConfig
) -> None:
    _require(
        state.interface_version == WORLD_LEDGER_INTERFACE_VERSION,
        "World-ledger interface version mismatch",
    )
    _require(
        bool(state.sequence_uid and state.dataset_id and state.split and state.ledger_frame_id),
        "World-ledger identity is incomplete",
    )
    m = int(state.slot_valid.shape[0])
    ceiling = config.effective_world_slot_capacity_ceiling
    _require(
        config.world_slot_capacity <= m <= ceiling
        and m % config.world_slot_capacity == 0
        and not (
            (m // config.world_slot_capacity)
            & (m // config.world_slot_capacity - 1)
        ),
        "World-slot state capacity is outside the deterministic strict tiers",
    )
    _require(
        state.hypothesis_valid.ndim == 2,
        "World-hypothesis validity rank mismatch",
    )
    k = int(state.hypothesis_valid.shape[1])
    hypothesis_ceiling = config.effective_hypothesis_capacity_ceiling
    _require(
        config.hypothesis_capacity <= k <= hypothesis_ceiling
        and k in (1, 3, 5),
        "Hypothesis state capacity is outside the deterministic strict tiers",
    )
    shape = (m, k)
    _require(state.slot_valid.shape == (m,), "World-slot validity shape mismatch")
    _require(
        state.slot_generation.shape == (m,)
        and state.slot_generation.dtype == torch.int64
        and bool((state.slot_generation >= 0).all().item()),
        "World-slot generation shape/type/value mismatch",
    )
    _require(
        state.slot_birth_step.shape == (m,)
        and state.slot_birth_step.dtype == torch.int64
        and state.slot_birth_time_seconds.shape == (m,)
        and state.slot_birth_time_valid.shape == (m,),
        "World-slot birth metadata shape mismatch",
    )
    _require(
        state.hypothesis_valid.shape == shape,
        "World-hypothesis validity shape mismatch",
    )
    _require(
        state.embeddings.shape == (m, k, config.world_embedding_dim)
        and state.semantic.shape == (m, k, config.semantic_dim),
        "World feature shape mismatch",
    )
    _require(
        state.geometry.kind.shape == shape
        and state.geometry.parameters.shape == (m, k, 16)
        and state.geometry.parameter_valid.shape == (m, k, 16)
        and state.geometry.frame_index.shape == shape,
        "World geometry shape mismatch",
    )
    _require(
        state.uncertainty_kind.shape == shape
        and state.model_uncertainty_parameters.shape == (m, k, 12)
        and state.model_uncertainty_parameter_valid.shape == (m, k, 12)
        and state.model_covariance.shape == (m, k, 3, 3)
        and state.model_covariance_valid.shape == shape,
        "World uncertainty shape mismatch",
    )
    _require(
        len(state.slot_uid_table) == m
        and len(state.hypothesis_uid_table) == m
        and all(len(row) == k for row in state.hypothesis_uid_table)
        and len(state.native_track_uid_table) == m
        and all(len(row) == k for row in state.native_track_uid_table),
        "World identity table shape mismatch",
    )
    valid_slot_uids = [
        state.slot_uid_table[index]
        for index in range(m)
        if bool(state.slot_valid[index].item())
    ]
    _require(
        all(uid is not None for uid in valid_slot_uids)
        and len(valid_slot_uids) == len(set(valid_slot_uids)),
        "Valid world-slot identities are missing or duplicated",
    )
    _require(
        all(
            (state.slot_uid_table[index] is not None)
            == bool(state.slot_valid[index].item())
            for index in range(m)
        ),
        "World-slot identity remains attached to invalid storage",
    )
    _require(
        bool((state.slot_birth_step[state.slot_valid] >= 0).all().item())
        and bool((state.slot_birth_step[~state.slot_valid] == -1).all().item())
        and bool((state.slot_birth_time_seconds[~state.slot_valid] == 0).all().item())
        and bool((~state.slot_birth_time_valid | state.slot_valid).all().item()),
        "World-slot birth metadata disagrees with active storage",
    )
    valid_hypothesis_uids = [
        state.hypothesis_uid_table[slot][local]
        for slot in range(m)
        for local in range(k)
        if bool(state.hypothesis_valid[slot, local].item())
    ]
    _require(
        all(uid is not None for uid in valid_hypothesis_uids)
        and len(valid_hypothesis_uids) == len(set(valid_hypothesis_uids)),
        "Valid world-hypothesis identities are missing or duplicated",
    )
    _require(
        all(
            (state.hypothesis_uid_table[slot][local] is not None)
            == bool(state.hypothesis_valid[slot, local].item())
            and (
                bool(state.hypothesis_valid[slot, local].item())
                or state.native_track_uid_table[slot][local] is None
            )
            for slot in range(m)
            for local in range(k)
        ),
        "Hypothesis identity remains attached to invalid storage",
    )
    _require(
        bool((state.slot_valid == state.hypothesis_valid.any(dim=1)).all().item()),
        "Slot validity disagrees with hypothesis validity",
    )
    valid = state.hypothesis_valid
    invalid = ~valid
    invalid_zero_tensors = (
        state.lifecycle,
        state.belief_logits,
        state.embeddings,
        state.semantic,
        state.geometry.kind,
        state.geometry.parameters,
        state.geometry.parameter_valid,
        state.geometry.frame_index,
        state.uncertainty_kind,
        state.model_uncertainty_parameters,
        state.model_uncertainty_parameter_valid,
        state.model_covariance,
        state.model_covariance_valid,
        state.source_physical_covariance,
        state.source_physical_covariance_known,
        state.motion,
        state.motion_valid,
        state.last_update_time_seconds,
        state.last_update_time_valid,
        state.age_steps,
        state.conflict_state,
        state.support_count,
        state.supporting_agent_count,
        state.supporting_modality_mask,
        state.temporal_support_span_seconds,
        state.temporal_support_span_valid,
    )
    _require(
        all(bool((value[invalid] == 0).all().item()) for value in invalid_zero_tensors)
        and bool((state.last_update_step[invalid] == -1).all().item())
        and bool(
            (
                state.motion_origin[invalid] == int(MotionOriginCode.UNKNOWN)
            ).all().item()
        )
        and bool(
            (
                state.motion_time_basis[invalid]
                == int(MotionTimeBasisCode.UNKNOWN)
            ).all().item()
        ),
        "Invalid world-hypothesis storage is not at canonical reset defaults",
    )
    _require(
        bool(torch.isfinite(state.embeddings[valid]).all().item())
        and bool(torch.isfinite(state.semantic[valid]).all().item())
        and bool(torch.isfinite(state.belief_logits[valid]).all().item()),
        "Valid world learned state contains NaN/Inf",
    )
    _require(
        bool(torch.isfinite(state.geometry.parameters[valid]).all().item()),
        "World geometry contains NaN/Inf",
    )
    lifecycle_values = torch.tensor(
        [int(value) for value in HypothesisLifecycleCode],
        dtype=state.lifecycle.dtype,
        device=state.lifecycle.device,
    )
    if bool(valid.any().item()):
        _require(
            bool(
                (
                    state.lifecycle[valid].unsqueeze(1)
                    == lifecycle_values.unsqueeze(0)
                )
                .any(dim=1)
                .all()
                .item()
            ),
            "Valid hypothesis has unknown lifecycle",
        )
        _require(
            bool((state.support_count[valid] > 0).all().item()),
            "A public world hypothesis has no authoritative evidence support",
        )
    covariance_selected = state.model_covariance[state.model_covariance_valid]
    if covariance_selected.numel():
        _require(
            bool(torch.isfinite(covariance_selected).all().item()),
            "World model covariance contains NaN/Inf",
        )
        _require(
            bool(_positive_definite_3x3(covariance_selected).all().item()),
            "World model covariance is not positive definite",
        )
    physical_selected = state.source_physical_covariance[
        state.source_physical_covariance_known
    ]
    if physical_selected.numel():
        _require(
            bool(torch.isfinite(physical_selected).all().item()),
            "Known source physical covariance contains NaN/Inf",
        )
        _require(
            bool(_positive_definite_3x3(physical_selected).all().item()),
            "Known source physical covariance is not positive definite",
        )
    _require(
        bool(
            (~state.source_physical_covariance_known | state.hypothesis_valid).all().item()
        ),
        "Physical covariance cannot be attached to invalid storage",
    )
    graph = state.support_graph
    edge_count = graph.evidence_lineage_index.numel()
    _require(
        graph.offsets.shape == (m * k + 1,)
        and int(graph.offsets[0].item()) == 0
        and int(graph.offsets[-1].item()) == edge_count
        and bool((graph.offsets[1:] >= graph.offsets[:-1]).all().item()),
        "World support CSR is malformed",
    )
    _require(
        graph.association_edge_index.shape == (edge_count,),
        "World support association routes are malformed",
    )
    if edge_count:
        _require(
            int(graph.evidence_lineage_index.min().item()) >= 0
            and int(graph.evidence_lineage_index.max().item()) < len(graph.evidence_lineage),
            "World support lineage index is out of range",
        )
        _require(
            int(graph.association_edge_index.min().item()) >= 0
            and int(graph.association_edge_index.max().item()) < len(graph.association_edges),
            "World support association index is out of range",
        )
    lengths = (graph.offsets[1:] - graph.offsets[:-1]).reshape(m, k)
    _require(
        bool((lengths == state.support_count).all().item()),
        "World support counts disagree with CSR",
    )
    _require(
        state.consumed_evidence_uids == tuple(sorted(set(state.consumed_evidence_uids))),
        "Consumed evidence identities are not deterministic and unique",
    )
    _require(
        all(
            record.evidence_uid in state.context_memory.consumed_evidence_uids
            for record in state.context_memory.records
        ),
        "Context memory contains unconsumed evidence",
    )
    context = state.context_memory
    _require(
        context.embeddings.shape == (len(context.records), config.world_embedding_dim)
        and context.semantic.shape == (len(context.records), config.semantic_dim),
        "Context-memory tensors and records disagree",
    )
    _require(
        context.entity_key_table == tuple(sorted(set(context.entity_key_table)))
        and context.current_record_index.shape == (len(context.entity_key_table),),
        "Context current-entity table is not canonical",
    )
    if context.current_record_index.numel():
        _require(
            int(context.current_record_index.min().item()) >= 0
            and int(context.current_record_index.max().item()) < len(context.records),
            "Context current-record route is out of range",
        )
        _require(
            all(
                context.records[int(context.current_record_index[index].item())].entity_key
                == key
                for index, key in enumerate(context.entity_key_table)
            ),
            "Context current-record route changes entity identity",
        )
    _require(
        context.consumed_evidence_uids
        == tuple(sorted(set(context.consumed_evidence_uids))),
        "Context consumed-evidence identity is not canonical",
    )
    _require(
        all(0 <= record.lineage_index < len(graph.evidence_lineage) for record in context.records),
        "Context lineage route is out of range",
    )
    _require(
        state.retired_generation_count >= 0 and state.slot_reuse_count >= 0,
        "World-slot archive/reuse count is negative",
    )
    _require(
        state.retired_generation_count == len(state.retired_entities)
        and state.slot_reuse_count <= state.retired_generation_count,
        "World-slot archive/reuse count disagrees with retirement history",
    )
    archive_keys = tuple(
        (
            item.termination_step,
            item.dense_slot_index,
            item.slot_generation,
            item.entity_uid,
        )
        for item in state.retired_entities
    )
    _require(
        archive_keys == tuple(sorted(archive_keys))
        and len(archive_keys) == len(set(archive_keys)),
        "Retired world entities are not deterministic and unique",
    )
    retired_entity_uids = tuple(item.entity_uid for item in state.retired_entities)
    retired_hypothesis_uids = tuple(
        hypothesis.hypothesis_uid
        for item in state.retired_entities
        for hypothesis in item.hypotheses
    )
    _require(
        len(retired_entity_uids) == len(set(retired_entity_uids))
        and len(retired_hypothesis_uids) == len(set(retired_hypothesis_uids)),
        "Retired world identities are duplicated",
    )
    _require(
        set(valid_slot_uids).isdisjoint(retired_entity_uids)
        and set(valid_hypothesis_uids).isdisjoint(retired_hypothesis_uids),
        "An active world identity aliases a retired generation",
    )
    evidence_uids = {item.stable_evidence_uid for item in graph.evidence_lineage}
    event_uids = {item.event_uid for item in graph.update_events}
    for item in state.retired_entities:
        _require(
            item.sequence_uid == state.sequence_uid
            and 0 <= item.dense_slot_index < m
            and item.slot_generation
            < int(state.slot_generation[item.dense_slot_index].item()),
            "Retired entity generation is not older than reusable storage",
        )
        _require(
            set(item.supporting_evidence_uids).issubset(evidence_uids)
            and set(item.supporting_evidence_uids).issubset(
                state.consumed_evidence_uids
            )
            and set(item.update_event_uids).issubset(event_uids),
            "Retired entity provenance does not resolve in sequence history",
        )
        for hypothesis in item.hypotheses:
            _require(
                set(hypothesis.supporting_evidence_uids).issubset(evidence_uids)
                and set(hypothesis.update_event_uids).issubset(event_uids),
                "Retired hypothesis provenance does not resolve in sequence history",
            )


def world_entity_reference(
    state: WorldLedgerState, dense_slot_index: int
) -> WorldEntityReference:
    """Return the generation-safe reference for one active entity."""

    if dense_slot_index < 0 or dense_slot_index >= len(state.slot_uid_table):
        raise ContractValidationError("World-entity slot reference is out of range")
    if not bool(state.slot_valid[dense_slot_index].item()):
        raise ContractValidationError("World-entity reference targets free storage")
    entity_uid = state.slot_uid_table[dense_slot_index]
    if entity_uid is None:
        raise ContractValidationError("Active world entity has no stable identity")
    return WorldEntityReference(
        entity_uid=entity_uid,
        dense_slot_index=dense_slot_index,
        slot_generation=int(state.slot_generation[dense_slot_index].item()),
    )


def resolve_world_entity_reference(
    state: WorldLedgerState, reference: WorldEntityReference
) -> int:
    """Resolve a current handle and fail closed for stale recycled generations."""

    slot = reference.dense_slot_index
    if slot < 0 or slot >= len(state.slot_uid_table):
        raise ContractValidationError("World-entity slot reference is out of range")
    if (
        not bool(state.slot_valid[slot].item())
        or int(state.slot_generation[slot].item()) != reference.slot_generation
        or state.slot_uid_table[slot] != reference.entity_uid
    ):
        raise ContractValidationError(
            "Stale or mismatched generation-qualified world-entity reference"
        )
    return slot


def world_hypothesis_reference(
    state: WorldLedgerState, dense_slot_index: int, local_hypothesis_index: int
) -> WorldHypothesisReference:
    """Return a generation-safe reference for one active hypothesis."""

    entity = world_entity_reference(state, dense_slot_index)
    if (
        local_hypothesis_index < 0
        or local_hypothesis_index >= state.hypothesis_valid.shape[1]
        or not bool(
            state.hypothesis_valid[
                dense_slot_index, local_hypothesis_index
            ].item()
        )
    ):
        raise ContractValidationError(
            "World-hypothesis reference targets invalid storage"
        )
    hypothesis_uid = state.hypothesis_uid_table[dense_slot_index][
        local_hypothesis_index
    ]
    if hypothesis_uid is None:
        raise ContractValidationError("Active hypothesis has no stable identity")
    return WorldHypothesisReference(
        entity_uid=entity.entity_uid,
        hypothesis_uid=hypothesis_uid,
        dense_slot_index=dense_slot_index,
        local_hypothesis_index=local_hypothesis_index,
        slot_generation=entity.slot_generation,
    )


def resolve_world_hypothesis_reference(
    state: WorldLedgerState, reference: WorldHypothesisReference
) -> tuple[int, int]:
    """Resolve a hypothesis handle, rejecting entity or local generation drift."""

    slot = resolve_world_entity_reference(
        state,
        WorldEntityReference(
            entity_uid=reference.entity_uid,
            dense_slot_index=reference.dense_slot_index,
            slot_generation=reference.slot_generation,
        ),
    )
    local = reference.local_hypothesis_index
    if (
        local < 0
        or local >= state.hypothesis_valid.shape[1]
        or not bool(state.hypothesis_valid[slot, local].item())
        or state.hypothesis_uid_table[slot][local] != reference.hypothesis_uid
    ):
        raise ContractValidationError(
            "Stale or mismatched generation-qualified world-hypothesis reference"
        )
    return slot, local


__all__ = [
    "empty_world_ledger_state",
    "resolve_world_entity_reference",
    "resolve_world_hypothesis_reference",
    "validate_world_ledger_state",
    "world_entity_reference",
    "world_hypothesis_reference",
]
