"""Persistent multi-hypothesis world-ledger update engine."""

from __future__ import annotations

from dataclasses import replace
import json
import math
import time

import torch
from torch import nn
import torch.nn.functional as F

from geoproof.composed_evidence.types import AgentEvidenceSet, TrajectoryEvidenceSet
from geoproof.exceptions import ContractValidationError
from geoproof.model_input.identity import stable_digest
from geoproof.model_input.types import CooperativeBatch, TrajectoryBatch
from geoproof.neural.functional import vector_dot
from geoproof.world_ledger.alignment import (
    AlignedPhysicalEvidence,
    AlignedTrajectoryEvidence,
    align_physical_evidence,
    align_trajectory_evidence,
    select_aligned_evidence,
)
from geoproof.world_ledger.association import EvidenceHypothesisAssociation
from geoproof.world_ledger.state import (
    empty_world_ledger_state,
    validate_world_ledger_state,
)
from geoproof.world_ledger.types import (
    WORLD_LEDGER_INTERFACE_VERSION,
    AlignedEvidenceSet,
    AssignmentRouteCode,
    AssociationEdgeRecord,
    AssociationResult,
    CandidateRelationCode,
    ConflictStateCode,
    ContextKindCode,
    ContextMemoryRecord,
    EvidenceLineageRecord,
    EvidenceOriginCode,
    HypothesisLifecycleCode,
    LedgerSampleDescriptor,
    MotionOriginCode,
    MotionTimeBasisCode,
    RetiredWorldEntity,
    RetiredWorldHypothesis,
    TypedWorldGeometry,
    UpdateEventCode,
    UpdateLineageRecord,
    WorldContextMemory,
    WorldGeometryKindCode,
    WorldLedgerBatchState,
    WorldLedgerConfig,
    WorldLedgerState,
    WorldLedgerStepDiagnostics,
    WorldSupportGraph,
)
from geoproof.world_ledger.update import HypothesisValues, WorldHypothesisUpdater


_TOP_LEVEL_TENSORS = (
    "slot_valid",
    "slot_generation",
    "slot_birth_step",
    "slot_birth_time_seconds",
    "slot_birth_time_valid",
    "hypothesis_valid",
    "lifecycle",
    "belief_logits",
    "embeddings",
    "semantic",
    "uncertainty_kind",
    "model_uncertainty_parameters",
    "model_uncertainty_parameter_valid",
    "model_covariance",
    "model_covariance_valid",
    "source_physical_covariance",
    "source_physical_covariance_known",
    "motion",
    "motion_valid",
    "motion_origin",
    "motion_time_basis",
    "last_update_time_seconds",
    "last_update_time_valid",
    "last_update_step",
    "age_steps",
    "conflict_state",
    "support_count",
    "supporting_agent_count",
    "supporting_modality_mask",
    "temporal_support_span_seconds",
    "temporal_support_span_valid",
)

# The first five tensors are world-slot metadata. Every remaining top-level
# tensor has the canonical ``(M, K_h, ...)`` hypothesis prefix.
_HYPOTHESIS_TENSORS = _TOP_LEVEL_TENSORS[5:]


def _tensor_storage_bytes(value: object) -> int:
    if isinstance(value, torch.Tensor):
        return value.numel() * value.element_size()
    return 0


class _StateBuilder:
    """Mutable implementation detail that always freezes to a validated state."""

    def __init__(self, state: WorldLedgerState, config: WorldLedgerConfig) -> None:
        self.state = state
        self.config = config
        self.capacity = int(state.slot_valid.shape[0])
        self.hypothesis_capacity = int(state.hypothesis_valid.shape[1])
        self.tensors = {name: getattr(state, name).clone() for name in _TOP_LEVEL_TENSORS}
        self.geometry_kind = state.geometry.kind.clone()
        self.geometry_parameters = state.geometry.parameters.clone()
        self.geometry_valid = state.geometry.parameter_valid.clone()
        self.geometry_frame_index = state.geometry.frame_index.clone()
        self.slot_uids = list(state.slot_uid_table)
        self.hypothesis_uids = [list(row) for row in state.hypothesis_uid_table]
        self.native_track_uids = [list(row) for row in state.native_track_uid_table]
        self.lineages = list(state.support_graph.evidence_lineage)
        self.lineage_index = {
            item.stable_evidence_uid: index for index, item in enumerate(self.lineages)
        }
        self.association_edges = list(state.support_graph.association_edges)
        self.events = list(state.support_graph.update_events)
        self.support: list[list[tuple[int, int]]] = []
        flat_size = self.capacity * self.hypothesis_capacity
        for flat_index in range(flat_size):
            start = int(state.support_graph.offsets[flat_index].item())
            end = int(state.support_graph.offsets[flat_index + 1].item())
            self.support.append(
                list(
                    zip(
                        state.support_graph.evidence_lineage_index[start:end].tolist(),
                        state.support_graph.association_edge_index[start:end].tolist(),
                        strict=True,
                    )
                )
            )
        self.consumed = set(state.consumed_evidence_uids)
        self.context_records = list(state.context_memory.records)
        self.context_embeddings = [row for row in state.context_memory.embeddings]
        self.context_semantic = [row for row in state.context_memory.semantic]
        self.context_current = {
            key: int(state.context_memory.current_record_index[index].item())
            for index, key in enumerate(state.context_memory.entity_key_table)
        }
        self.context_consumed = set(state.context_memory.consumed_evidence_uids)
        self.retired_entities = list(state.retired_entities)
        self.retired_generation_count = state.retired_generation_count
        self.slot_reuse_count = state.slot_reuse_count
        self.step_index = state.step_index
        self.latest_time_seconds = state.latest_time_seconds
        self.latest_time_valid = state.latest_time_valid
        self.latest_ordinal_index = state.latest_ordinal_index

    def flat(self, slot: int, local: int) -> int:
        return slot * self.hypothesis_capacity + local

    @staticmethod
    def _append_rows(
        value: torch.Tensor, row_count: int, *, fill_value: int | float | bool = 0
    ) -> torch.Tensor:
        tail = torch.full(
            (row_count, *value.shape[1:]),
            fill_value,
            dtype=value.dtype,
            device=value.device,
        )
        return torch.cat((value, tail), dim=0)

    @staticmethod
    def _append_hypothesis_columns(
        value: torch.Tensor,
        column_count: int,
        *,
        fill_value: int | float | bool = 0,
    ) -> torch.Tensor:
        tail = torch.full(
            (value.shape[0], column_count, *value.shape[2:]),
            fill_value,
            dtype=value.dtype,
            device=value.device,
        )
        return torch.cat((value, tail), dim=1)

    def expand_capacity(self) -> tuple[int, int]:
        """Grow one full state to the next authenticated strict capacity tier.

        Existing rows are retained as the exact tensor prefixes. New rows use
        the same canonical reset values as ``empty_world_ledger_state``. Growth
        is deterministic, power-of-two, and remains fail-loud at the configured
        ceiling; it never evicts, truncates, or renames an entity.
        """

        ceiling = self.config.effective_world_slot_capacity_ceiling
        if self.capacity >= ceiling:
            return self.capacity, self.capacity
        prior = self.capacity
        target = min(prior * 2, ceiling)
        added = target - prior
        fill_values: dict[str, int | float | bool] = {
            "slot_birth_step": -1,
            "last_update_step": -1,
            "motion_origin": int(MotionOriginCode.UNKNOWN),
            "motion_time_basis": int(MotionTimeBasisCode.UNKNOWN),
        }
        self.tensors = {
            name: self._append_rows(
                value, added, fill_value=fill_values.get(name, 0)
            )
            for name, value in self.tensors.items()
        }
        self.geometry_kind = self._append_rows(self.geometry_kind, added)
        self.geometry_parameters = self._append_rows(
            self.geometry_parameters, added
        )
        self.geometry_valid = self._append_rows(self.geometry_valid, added)
        self.geometry_frame_index = self._append_rows(
            self.geometry_frame_index, added
        )
        k = self.hypothesis_capacity
        self.slot_uids.extend([None] * added)
        self.hypothesis_uids.extend([[None] * k for _ in range(added)])
        self.native_track_uids.extend([[None] * k for _ in range(added)])
        self.support.extend([] for _ in range(added * k))
        self.capacity = target
        return prior, target

    def expand_hypothesis_capacity(self) -> tuple[int, int]:
        """Grow every entity to the next approved strict hypothesis tier.

        Existing ``(slot, local)`` identities remain at the same indices and
        every tensor row keeps its exact existing-column prefix. The support
        CSR staging rows are reshaped without dropping or merging provenance.
        """

        ceiling = self.config.effective_hypothesis_capacity_ceiling
        if self.hypothesis_capacity >= ceiling:
            return self.hypothesis_capacity, self.hypothesis_capacity
        prior = self.hypothesis_capacity
        target = next(
            (
                tier
                for tier in (1, 3, 5)
                if prior < tier <= ceiling
            ),
            prior,
        )
        if target == prior:
            return prior, prior
        added = target - prior
        fill_values: dict[str, int | float | bool] = {
            "last_update_step": -1,
            "motion_origin": int(MotionOriginCode.UNKNOWN),
            "motion_time_basis": int(MotionTimeBasisCode.UNKNOWN),
        }
        for name in _HYPOTHESIS_TENSORS:
            self.tensors[name] = self._append_hypothesis_columns(
                self.tensors[name],
                added,
                fill_value=fill_values.get(name, 0),
            )
        self.geometry_kind = self._append_hypothesis_columns(
            self.geometry_kind, added
        )
        self.geometry_parameters = self._append_hypothesis_columns(
            self.geometry_parameters, added
        )
        self.geometry_valid = self._append_hypothesis_columns(
            self.geometry_valid, added
        )
        self.geometry_frame_index = self._append_hypothesis_columns(
            self.geometry_frame_index, added
        )
        for row in self.hypothesis_uids:
            row.extend([None] * added)
        for row in self.native_track_uids:
            row.extend([None] * added)
        prior_support = self.support
        expanded_support: list[list[tuple[int, int]]] = []
        for slot in range(self.capacity):
            start = slot * prior
            expanded_support.extend(prior_support[start : start + prior])
            expanded_support.extend([] for _ in range(added))
        self.support = expanded_support
        self.hypothesis_capacity = target
        return prior, target

    def _hypothesis_event_uids(self, hypothesis_uid: str) -> tuple[str, ...]:
        return tuple(
            sorted(
                event.event_uid
                for event in self.events
                if hypothesis_uid in event.prior_hypothesis_uids
                or hypothesis_uid in event.result_hypothesis_uids
            )
        )

    def _archive_hypothesis(
        self, slot: int, local: int
    ) -> RetiredWorldHypothesis:
        hypothesis_uid = self.hypothesis_uids[slot][local]
        if hypothesis_uid is None:
            raise ContractValidationError(
                "A terminated hypothesis lost its stable identity before archival"
            )
        support = self.support[self.flat(slot, local)]
        records = [self.lineages[index] for index, _edge in support]
        evidence_uids = tuple(sorted({item.stable_evidence_uid for item in records}))
        source_agents = tuple(
            sorted(
                {
                    item.source_agent_uid
                    for item in records
                    if item.source_agent_uid is not None
                }
            )
        )
        modality_mask = 0
        for record in records:
            modality_mask |= record.source_modality_mask
        return RetiredWorldHypothesis(
            hypothesis_uid=hypothesis_uid,
            native_track_uid=self.native_track_uids[slot][local],
            final_lifecycle=HypothesisLifecycleCode.TERMINATED,
            belief_logit=float(
                self.tensors["belief_logits"][slot, local].detach().item()
            ),
            semantic_belief=tuple(
                float(value)
                for value in self.tensors["semantic"][slot, local]
                .detach()
                .to(torch.float32)
                .cpu()
                .tolist()
            ),
            geometry_kind=int(self.geometry_kind[slot, local].item()),
            geometry_parameters=tuple(
                float(value)
                for value in self.geometry_parameters[slot, local]
                .detach()
                .cpu()
                .tolist()
            ),
            geometry_parameter_valid=tuple(
                bool(value)
                for value in self.geometry_valid[slot, local].detach().cpu().tolist()
            ),
            uncertainty_kind=int(
                self.tensors["uncertainty_kind"][slot, local].item()
            ),
            model_uncertainty_parameters=tuple(
                float(value)
                for value in self.tensors["model_uncertainty_parameters"][slot, local]
                .detach()
                .to(torch.float32)
                .cpu()
                .tolist()
            ),
            model_uncertainty_parameter_valid=tuple(
                bool(value)
                for value in self.tensors[
                    "model_uncertainty_parameter_valid"
                ][slot, local]
                .detach()
                .cpu()
                .tolist()
            ),
            model_covariance=tuple(
                float(value)
                for value in self.tensors["model_covariance"][slot, local]
                .detach()
                .to(torch.float32)
                .cpu()
                .reshape(-1)
                .tolist()
            ),
            model_covariance_valid=bool(
                self.tensors["model_covariance_valid"][slot, local].item()
            ),
            source_physical_covariance=tuple(
                float(value)
                for value in self.tensors["source_physical_covariance"][slot, local]
                .detach()
                .to(torch.float32)
                .cpu()
                .reshape(-1)
                .tolist()
            ),
            source_physical_covariance_known=bool(
                self.tensors["source_physical_covariance_known"][slot, local].item()
            ),
            motion=tuple(
                float(value)
                for value in self.tensors["motion"][slot, local]
                .detach()
                .to(torch.float32)
                .cpu()
                .tolist()
            ),
            motion_valid=tuple(
                bool(value)
                for value in self.tensors["motion_valid"][slot, local]
                .detach()
                .cpu()
                .tolist()
            ),
            motion_origin=MotionOriginCode(
                int(self.tensors["motion_origin"][slot, local].item())
            ),
            motion_time_basis=MotionTimeBasisCode(
                int(self.tensors["motion_time_basis"][slot, local].item())
            ),
            last_update_step=int(
                self.tensors["last_update_step"][slot, local].item()
            ),
            last_update_time_seconds=float(
                self.tensors["last_update_time_seconds"][slot, local].item()
            ),
            last_update_time_valid=bool(
                self.tensors["last_update_time_valid"][slot, local].item()
            ),
            supporting_evidence_uids=evidence_uids,
            source_agent_uids=source_agents,
            supporting_modality_mask=modality_mask,
            update_event_uids=self._hypothesis_event_uids(hypothesis_uid),
        )

    @staticmethod
    def _zero_slot_row_out_of_place(
        tensor: torch.Tensor, slot: int
    ) -> torch.Tensor:
        """Replace one row without a writable alias to the retired row."""

        replacement = torch.zeros_like(tensor[slot]).detach().unsqueeze(0)
        return torch.cat(
            (tensor[:slot], replacement, tensor[slot + 1 :]), dim=0
        )

    def _reset_slot(self, slot: int) -> None:
        """Clear every generation-local value while retaining global history."""

        self.slot_uids[slot] = None
        for local in range(self.hypothesis_capacity):
            self.hypothesis_uids[slot][local] = None
            self.native_track_uids[slot][local] = None
            self.support[self.flat(slot, local)] = []
        for name, tensor in list(self.tensors.items()):
            if name == "slot_generation":
                continue
            if tensor.is_floating_point():
                self.tensors[name] = self._zero_slot_row_out_of_place(tensor, slot)
            else:
                tensor[slot].zero_()
        self.tensors["slot_birth_step"][slot] = -1
        self.tensors["last_update_step"][slot].fill_(-1)
        self.tensors["motion_origin"][slot].fill_(int(MotionOriginCode.UNKNOWN))
        self.tensors["motion_time_basis"][slot].fill_(
            int(MotionTimeBasisCode.UNKNOWN)
        )
        self.geometry_kind[slot].zero_()
        self.geometry_parameters = self._zero_slot_row_out_of_place(
            self.geometry_parameters, slot
        )
        self.geometry_valid[slot].zero_()
        self.geometry_frame_index[slot].zero_()

    def archive_fully_terminated_slots(self) -> int:
        """Archive and release only complete, resolved terminated entities."""

        archived = 0
        for slot in range(self.capacity):
            valid_locals = [
                local
                for local in range(self.hypothesis_capacity)
                if bool(self.tensors["hypothesis_valid"][slot, local].item())
            ]
            if not valid_locals:
                continue
            if any(
                int(self.tensors["lifecycle"][slot, local].item())
                != int(HypothesisLifecycleCode.TERMINATED)
                for local in valid_locals
            ):
                continue
            # An unresolved conflict must remain visible and consume capacity;
            # termination alone cannot silently dispose of it.
            if any(
                int(self.tensors["conflict_state"][slot, local].item())
                == int(ConflictStateCode.UNRESOLVED)
                for local in valid_locals
            ):
                continue
            entity_uid = self.slot_uids[slot]
            if entity_uid is None:
                raise ContractValidationError(
                    "A terminated entity lost its stable identity before archival"
                )
            hypotheses = tuple(
                sorted(
                    (self._archive_hypothesis(slot, local) for local in valid_locals),
                    key=lambda item: item.hypothesis_uid,
                )
            )
            evidence_uids = tuple(
                sorted(
                    {
                        uid
                        for hypothesis in hypotheses
                        for uid in hypothesis.supporting_evidence_uids
                    }
                )
            )
            source_agents = tuple(
                sorted(
                    {
                        uid
                        for hypothesis in hypotheses
                        for uid in hypothesis.source_agent_uids
                    }
                )
            )
            event_uids = tuple(
                sorted(
                    {
                        uid
                        for hypothesis in hypotheses
                        for uid in hypothesis.update_event_uids
                    }
                )
            )
            modality_mask = 0
            for hypothesis in hypotheses:
                modality_mask |= hypothesis.supporting_modality_mask
            generation = int(self.tensors["slot_generation"][slot].item())
            record = RetiredWorldEntity(
                entity_uid=entity_uid,
                dense_slot_index=slot,
                slot_generation=generation,
                sequence_uid=self.state.sequence_uid,
                birth_step=int(self.tensors["slot_birth_step"][slot].item()),
                birth_time_seconds=float(
                    self.tensors["slot_birth_time_seconds"][slot].item()
                ),
                birth_time_valid=bool(
                    self.tensors["slot_birth_time_valid"][slot].item()
                ),
                termination_step=self.step_index,
                termination_time_seconds=self.latest_time_seconds,
                termination_time_valid=self.latest_time_valid,
                final_lifecycle=HypothesisLifecycleCode.TERMINATED,
                hypotheses=hypotheses,
                supporting_evidence_uids=evidence_uids,
                source_agent_uids=source_agents,
                supporting_modality_mask=modality_mask,
                update_event_uids=event_uids,
            )
            self.retired_entities.append(record)
            self._reset_slot(slot)
            self.tensors["slot_generation"][slot] = generation + 1
            self.retired_generation_count += 1
            archived += 1
        return archived

    def append_evidence(
        self, lineage: EvidenceLineageRecord, edge: AssociationEdgeRecord
    ) -> tuple[int, int]:
        if lineage.stable_evidence_uid in self.lineage_index:
            raise ContractValidationError("Fresh evidence duplicated an existing lineage")
        lineage_index = len(self.lineages)
        self.lineages.append(lineage)
        self.lineage_index[lineage.stable_evidence_uid] = lineage_index
        edge_index = len(self.association_edges)
        self.association_edges.append(edge)
        self.consumed.add(lineage.stable_evidence_uid)
        return lineage_index, edge_index

    def add_support(
        self, slot: int, local: int, lineage_index: int, edge_index: int
    ) -> None:
        target = self.support[self.flat(slot, local)]
        if lineage_index not in {item[0] for item in target}:
            target.append((lineage_index, edge_index))
            target.sort(key=lambda item: self.lineages[item[0]].stable_evidence_uid)

    def add_event(
        self,
        event: UpdateEventCode,
        *,
        prior: tuple[str, ...],
        evidence: tuple[str, ...],
        result: tuple[str, ...],
    ) -> None:
        uid = "geoproof-m2c-update-v1:" + stable_digest(
            (self.state.sequence_uid, self.step_index, int(event), prior, evidence, result)
        )
        self.events.append(
            UpdateLineageRecord(
                event_uid=uid,
                event=event,
                step_index=self.step_index,
                prior_hypothesis_uids=prior,
                evidence_uids=evidence,
                result_hypothesis_uids=result,
            )
        )

    def write_values(
        self, slot: int, local: int, values: HypothesisValues
    ) -> None:
        self.tensors["embeddings"][slot, local] = values.embedding
        self.tensors["semantic"][slot, local] = values.semantic
        self.tensors["belief_logits"][slot, local] = values.belief_logit
        self.geometry_kind[slot, local] = values.geometry_kind
        self.geometry_parameters[slot, local] = values.geometry_parameters
        self.geometry_valid[slot, local] = values.geometry_parameter_valid
        self.geometry_frame_index[slot, local] = 0
        self.tensors["uncertainty_kind"][slot, local] = values.uncertainty_kind
        self.tensors["model_uncertainty_parameters"][slot, local] = (
            values.uncertainty_parameters
        )
        self.tensors["model_uncertainty_parameter_valid"][slot, local] = (
            values.uncertainty_parameter_valid
        )
        self.tensors["model_covariance"][slot, local] = values.model_covariance
        self.tensors["model_covariance_valid"][slot, local] = (
            values.model_covariance_valid
        )
        self.tensors["source_physical_covariance"][slot, local] = (
            values.source_physical_covariance
        )
        self.tensors["source_physical_covariance_known"][slot, local] = (
            values.source_physical_covariance_known
        )
        self.tensors["motion"][slot, local] = values.motion
        self.tensors["motion_valid"][slot, local] = values.motion_valid
        self.tensors["motion_origin"][slot, local] = int(values.motion_origin)
        self.tensors["motion_time_basis"][slot, local] = int(
            values.motion_time_basis
        )

    def values(self, slot: int, local: int) -> HypothesisValues:
        # The builder updates one hypothesis more than once when several
        # compatible agents support the same same-step birth.  Return owned
        # tensor values rather than views into the mutable slot buffers.  The
        # views make a later write bump the autograd version of an earlier GRU
        # input; XPU correctly rejects that alias during backward.
        return HypothesisValues(
            embedding=self.tensors["embeddings"][slot, local].clone(),
            semantic=self.tensors["semantic"][slot, local].clone(),
            belief_logit=self.tensors["belief_logits"][slot, local].clone(),
            geometry_kind=int(self.geometry_kind[slot, local].item()),
            geometry_parameters=self.geometry_parameters[slot, local].clone(),
            geometry_parameter_valid=self.geometry_valid[slot, local].clone(),
            uncertainty_kind=int(self.tensors["uncertainty_kind"][slot, local].item()),
            uncertainty_parameters=self.tensors["model_uncertainty_parameters"][
                slot, local
            ].clone(),
            uncertainty_parameter_valid=self.tensors[
                "model_uncertainty_parameter_valid"
            ][slot, local].clone(),
            model_covariance=self.tensors["model_covariance"][slot, local].clone(),
            model_covariance_valid=bool(
                self.tensors["model_covariance_valid"][slot, local].item()
            ),
            source_physical_covariance=self.tensors[
                "source_physical_covariance"
            ][slot, local].clone(),
            source_physical_covariance_known=bool(
                self.tensors["source_physical_covariance_known"][slot, local].item()
            ),
            motion=self.tensors["motion"][slot, local].clone(),
            motion_valid=self.tensors["motion_valid"][slot, local].clone(),
            motion_origin=MotionOriginCode(
                int(self.tensors["motion_origin"][slot, local].item())
            ),
            motion_time_basis=MotionTimeBasisCode(
                int(self.tensors["motion_time_basis"][slot, local].item())
            ),
        )

    def touch_time(
        self, slot: int, local: int, evidence: AlignedEvidenceSet, index: int
    ) -> None:
        self.tensors["last_update_step"][slot, local] = self.step_index
        self.tensors["age_steps"][slot, local] = 0
        self.tensors["lifecycle"][slot, local] = int(HypothesisLifecycleCode.ACTIVE)
        if bool(evidence.ledger_time_valid[index].item()):
            self.tensors["last_update_time_seconds"][slot, local] = (
                evidence.ledger_time_seconds[index]
            )
            self.tensors["last_update_time_valid"][slot, local] = True

    def _support_metrics(self) -> tuple[torch.Tensor, torch.Tensor]:
        offsets = [0]
        lineage_indices: list[int] = []
        association_indices: list[int] = []
        m = self.capacity
        k = self.hypothesis_capacity
        for slot in range(m):
            for local in range(k):
                values = self.support[self.flat(slot, local)]
                lineage_indices.extend(item[0] for item in values)
                association_indices.extend(item[1] for item in values)
                offsets.append(len(lineage_indices))
                self.tensors["support_count"][slot, local] = len(values)
                records = [self.lineages[item[0]] for item in values]
                agents = {
                    item.source_agent_uid
                    for item in records
                    if item.source_agent_uid is not None
                }
                self.tensors["supporting_agent_count"][slot, local] = len(agents)
                modality_mask = 0
                times: list[float] = []
                for record in records:
                    modality_mask |= record.source_modality_mask
                    if record.source_time_seconds is not None:
                        times.append(record.source_time_seconds)
                self.tensors["supporting_modality_mask"][slot, local] = modality_mask
                if len(times) >= 2:
                    self.tensors["temporal_support_span_seconds"][slot, local] = (
                        max(times) - min(times)
                    )
                    self.tensors["temporal_support_span_valid"][slot, local] = True
                else:
                    self.tensors["temporal_support_span_seconds"][slot, local] = 0.0
                    self.tensors["temporal_support_span_valid"][slot, local] = False
        device = self.tensors["embeddings"].device
        return (
            torch.tensor(offsets, dtype=torch.int64, device=device),
            torch.tensor(lineage_indices, dtype=torch.int64, device=device),
            torch.tensor(association_indices, dtype=torch.int64, device=device),
        )

    def freeze(self) -> WorldLedgerState:
        offsets, lineage_indices, association_indices = self._support_metrics()
        self.tensors["slot_valid"] = self.tensors["hypothesis_valid"].any(dim=1)
        device = self.tensors["embeddings"].device
        dtype = self.tensors["embeddings"].dtype
        context_embeddings = (
            torch.stack(self.context_embeddings)
            if self.context_embeddings
            else torch.empty(
                (0, self.config.world_embedding_dim), dtype=dtype, device=device
            )
        )
        context_semantic = (
            torch.stack(self.context_semantic)
            if self.context_semantic
            else torch.empty((0, self.config.semantic_dim), dtype=dtype, device=device)
        )
        entity_keys = tuple(sorted(self.context_current))
        context = WorldContextMemory(
            embeddings=context_embeddings,
            semantic=context_semantic,
            records=tuple(self.context_records),
            entity_key_table=entity_keys,
            current_record_index=torch.tensor(
                [self.context_current[key] for key in entity_keys],
                dtype=torch.int64,
                device=device,
            ),
            consumed_evidence_uids=tuple(sorted(self.context_consumed)),
        )
        graph = WorldSupportGraph(
            offsets=offsets,
            evidence_lineage_index=lineage_indices,
            association_edge_index=association_indices,
            evidence_lineage=tuple(self.lineages),
            association_edges=tuple(self.association_edges),
            update_events=tuple(self.events),
        )
        geometry = TypedWorldGeometry(
            kind=self.geometry_kind,
            parameters=self.geometry_parameters,
            parameter_valid=self.geometry_valid,
            frame_index=self.geometry_frame_index,
            frame_table=(self.state.ledger_frame_id,),
        )
        return replace(
            self.state,
            step_index=self.step_index,
            latest_time_seconds=self.latest_time_seconds,
            latest_time_valid=self.latest_time_valid,
            latest_ordinal_index=self.latest_ordinal_index,
            slot_uid_table=tuple(self.slot_uids),
            hypothesis_uid_table=tuple(tuple(row) for row in self.hypothesis_uids),
            native_track_uid_table=tuple(tuple(row) for row in self.native_track_uids),
            geometry=geometry,
            support_graph=graph,
            context_memory=context,
            consumed_evidence_uids=tuple(sorted(self.consumed)),
            retired_generation_count=self.retired_generation_count,
            slot_reuse_count=self.slot_reuse_count,
            retired_entities=tuple(self.retired_entities),
            **self.tensors,
        )


def _semantic_conflict(
    evidence: AlignedEvidenceSet,
    evidence_index: int,
    state: WorldLedgerState,
    slot: int,
    local: int,
    config: WorldLedgerConfig,
) -> bool:
    cosine = F.cosine_similarity(
        evidence.semantic[evidence_index].to(torch.float32).unsqueeze(0),
        state.semantic[slot, local].to(torch.float32).unsqueeze(0),
    )[0]
    return float(cosine.detach().item()) < config.semantic_conflict_cosine


def _birth_pair_compatible(
    evidence: AlignedEvidenceSet,
    left: int,
    right: int,
    config: WorldLedgerConfig,
) -> bool:
    left_lineage = evidence.lineage[left]
    right_lineage = evidence.lineage[right]
    if (
        left_lineage.native_track_uid is not None
        or right_lineage.native_track_uid is not None
    ):
        return (
            left_lineage.native_track_uid is not None
            and left_lineage.native_track_uid == right_lineage.native_track_uid
        )
    if (
        left_lineage.source_agent_uid is not None
        and left_lineage.source_agent_uid == right_lineage.source_agent_uid
    ):
        return False
    cosine = F.cosine_similarity(
        evidence.semantic[left].to(torch.float32).unsqueeze(0),
        evidence.semantic[right].to(torch.float32).unsqueeze(0),
    )[0]
    if float(cosine.detach().item()) < config.semantic_conflict_cosine:
        return False
    left_kind = WorldGeometryKindCode(int(evidence.ledger_geometry.kind[left].item()))
    right_kind = WorldGeometryKindCode(int(evidence.ledger_geometry.kind[right].item()))
    cartesian = {
        WorldGeometryKindCode.CARTESIAN_REGION,
        WorldGeometryKindCode.TRAJECTORY_POINT_STATE,
    }
    if left_kind in cartesian and right_kind in cartesian:
        dimensions = 3 if bool(
            evidence.ledger_geometry.parameter_valid[left, :3].all().item()
            and evidence.ledger_geometry.parameter_valid[right, :3].all().item()
        ) else 2
        if not bool(
            evidence.ledger_geometry.parameter_valid[left, :dimensions].all().item()
            and evidence.ledger_geometry.parameter_valid[right, :dimensions].all().item()
        ):
            return False
        distance = torch.linalg.vector_norm(
            evidence.ledger_geometry.parameters[left, :dimensions]
            - evidence.ledger_geometry.parameters[right, :dimensions]
        )
        return float(distance.detach().item()) <= config.cartesian_match_radius_m
    if left_kind is WorldGeometryKindCode.CAMERA_FRUSTUM and right_kind in cartesian:
        camera, target = left, right
    elif right_kind is WorldGeometryKindCode.CAMERA_FRUSTUM and left_kind in cartesian:
        camera, target = right, left
    else:
        camera = target = -1
    if camera >= 0:
        if not bool(
            evidence.ledger_geometry.parameter_valid[camera, :6].all().item()
            and evidence.ledger_geometry.parameter_valid[target, :3].all().item()
        ):
            return False
        origin = evidence.ledger_geometry.parameters[camera, :3]
        ray = evidence.ledger_geometry.parameters[camera, 3:6]
        direction = evidence.ledger_geometry.parameters[target, :3] - origin
        direction = direction / torch.linalg.vector_norm(direction).clamp_min(1.0e-12)
        angle = torch.acos(torch.clamp(vector_dot(ray, direction), -1.0, 1.0))
        return float(angle.detach().item()) <= config.camera_ray_angle_radians
    if (
        left_kind is WorldGeometryKindCode.CAMERA_FRUSTUM
        and right_kind is WorldGeometryKindCode.CAMERA_FRUSTUM
        and bool(
            evidence.ledger_geometry.parameter_valid[left, 3:6].all().item()
            and evidence.ledger_geometry.parameter_valid[right, 3:6].all().item()
        )
    ):
        angle = torch.acos(
            torch.clamp(
                vector_dot(
                    evidence.ledger_geometry.parameters[left, 3:6],
                    evidence.ledger_geometry.parameters[right, 3:6],
                ),
                -1.0,
                1.0,
            )
        )
        return float(angle.detach().item()) <= config.camera_ray_angle_radians
    return False


def _birth_components(
    evidence: AlignedEvidenceSet,
    indices: list[int],
    config: WorldLedgerConfig,
) -> tuple[tuple[int, ...], ...]:
    parent = {value: value for value in indices}

    def find(value: int) -> int:
        while parent[value] != value:
            parent[value] = parent[parent[value]]
            value = parent[value]
        return value

    def union(left: int, right: int) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            keep, move = sorted((left_root, right_root))
            parent[move] = keep

    for offset, left in enumerate(indices):
        for right in indices[offset + 1 :]:
            if _birth_pair_compatible(evidence, left, right, config):
                union(left, right)
    groups: dict[int, list[int]] = {}
    for value in indices:
        groups.setdefault(find(value), []).append(value)
    result = [
        tuple(sorted(values, key=lambda item: evidence.lineage[item].stable_evidence_uid))
        for values in groups.values()
    ]
    return tuple(
        sorted(
            result,
            key=lambda values: tuple(
                evidence.lineage[index].stable_evidence_uid for index in values
            ),
        )
    )


def _diagnostic_float(value: torch.Tensor | float) -> float | str:
    result = float(value.detach().item()) if isinstance(value, torch.Tensor) else float(value)
    return result if math.isfinite(result) else repr(result)


def _diagnostic_geometry(
    *,
    kind: torch.Tensor,
    parameters: torch.Tensor,
    parameter_valid: torch.Tensor,
) -> dict[str, object]:
    valid_indices = tuple(
        index
        for index in range(int(parameter_valid.numel()))
        if bool(parameter_valid[index].item())
    )
    return {
        "kind": WorldGeometryKindCode(int(kind.item())).name,
        "valid_parameters": [
            [index, _diagnostic_float(parameters[index])] for index in valid_indices
        ],
    }


def _association_birth_component_diagnostics(
    *,
    dynamic: AlignedEvidenceSet,
    state: WorldLedgerState,
    association: AssociationResult,
    birth_components: tuple[tuple[int, ...], ...],
    allocated_component_count: int,
) -> tuple[dict[str, object], ...]:
    """Describe candidate-bearing births without changing assignment semantics."""

    graph = association.candidate_graph
    hypothesis_count = graph.hypothesis_count
    new_column = hypothesis_count
    dustbin_column = hypothesis_count + 1
    selected_columns = torch.argmax(association.weights, dim=1)
    candidate_row_counts: dict[int, int] = {}
    selected_existing_row_counts: dict[int, int] = {}
    for evidence_index in range(dynamic.evidence_count):
        start = int(graph.candidate_offsets[evidence_index].item())
        end = int(graph.candidate_offsets[evidence_index + 1].item())
        for edge_index in range(start, end):
            hypothesis_index = int(
                graph.candidate_hypothesis_index[edge_index].item()
            )
            candidate_row_counts[hypothesis_index] = (
                candidate_row_counts.get(hypothesis_index, 0) + 1
            )
        selected = int(selected_columns[evidence_index].item())
        if selected < hypothesis_count:
            selected_existing_row_counts[selected] = (
                selected_existing_row_counts.get(selected, 0) + 1
            )

    result: list[dict[str, object]] = []
    for component_index, component in enumerate(birth_components):
        member_candidate_counts = []
        for evidence_index in component:
            start = int(graph.candidate_offsets[evidence_index].item())
            end = int(graph.candidate_offsets[evidence_index + 1].item())
            member_candidate_counts.append(end - start)
        if not any(member_candidate_counts):
            continue

        component_relations: dict[str, int] = {}
        component_candidate_hypotheses: set[int] = set()
        member_rows: list[dict[str, object]] = []
        raw_existing_preferred_count = 0
        sinkhorn_redirected_to_new_count = 0
        for evidence_index in component:
            lineage = dynamic.lineage[evidence_index]
            start = int(graph.candidate_offsets[evidence_index].item())
            end = int(graph.candidate_offsets[evidence_index + 1].item())
            candidates: list[dict[str, object]] = []
            for edge_index in range(start, end):
                hypothesis_index = int(
                    graph.candidate_hypothesis_index[edge_index].item()
                )
                component_candidate_hypotheses.add(hypothesis_index)
                slot = int(graph.hypothesis_slot_index[hypothesis_index].item())
                local = int(graph.hypothesis_local_index[hypothesis_index].item())
                relation = CandidateRelationCode(
                    int(graph.candidate_relation[edge_index].item())
                ).name
                component_relations[relation] = component_relations.get(relation, 0) + 1
                candidates.append(
                    {
                        "hypothesis_index": hypothesis_index,
                        "slot_index": slot,
                        "local_index": local,
                        "slot_uid": state.slot_uid_table[slot],
                        "hypothesis_uid": state.hypothesis_uid_table[slot][local],
                        "relation": relation,
                        "deterministic_cost": _diagnostic_float(
                            graph.deterministic_cost[edge_index]
                        ),
                        "geometry_distance": (
                            _diagnostic_float(graph.geometry_distance[edge_index])
                            if bool(graph.geometry_distance_valid[edge_index].item())
                            else None
                        ),
                        "time_delta_seconds": (
                            _diagnostic_float(graph.time_delta_seconds[edge_index])
                            if bool(graph.time_delta_valid[edge_index].item())
                            else None
                        ),
                        "raw_logit": _diagnostic_float(
                            association.logits[evidence_index, hypothesis_index]
                        ),
                        "sinkhorn_weight": _diagnostic_float(
                            association.weights[evidence_index, hypothesis_index]
                        ),
                        "sinkhorn_column_mass": _diagnostic_float(
                            association.weights[:, hypothesis_index].sum()
                        ),
                        "candidate_evidence_row_count": candidate_row_counts.get(
                            hypothesis_index, 0
                        ),
                        "selected_existing_row_count": selected_existing_row_counts.get(
                            hypothesis_index, 0
                        ),
                        "lifecycle": HypothesisLifecycleCode(
                            int(state.lifecycle[slot, local].item())
                        ).name,
                        "age_steps": int(state.age_steps[slot, local].item()),
                        "last_update_step": int(
                            state.last_update_step[slot, local].item()
                        ),
                        "slot_birth_step": int(state.slot_birth_step[slot].item()),
                        "support_count": int(state.support_count[slot, local].item()),
                        "supporting_agent_count": int(
                            state.supporting_agent_count[slot, local].item()
                        ),
                        "supporting_modality_mask": int(
                            state.supporting_modality_mask[slot, local].item()
                        ),
                        "geometry": _diagnostic_geometry(
                            kind=state.geometry.kind[slot, local],
                            parameters=state.geometry.parameters[slot, local],
                            parameter_valid=state.geometry.parameter_valid[slot, local],
                        ),
                    }
                )
            new_logit = _diagnostic_float(
                association.logits[evidence_index, new_column]
            )
            new_weight = _diagnostic_float(
                association.weights[evidence_index, new_column]
            )
            dustbin_logit = _diagnostic_float(
                association.logits[evidence_index, dustbin_column]
            )
            dustbin_weight = _diagnostic_float(
                association.weights[evidence_index, dustbin_column]
            )
            best_existing = (
                max(candidates, key=lambda item: float(item["raw_logit"]))
                if candidates
                else None
            )
            raw_preferred_route = "NEW_BIRTH"
            if best_existing is not None and float(best_existing["raw_logit"]) > max(
                float(new_logit), float(dustbin_logit)
            ):
                raw_preferred_route = "EXISTING_HYPOTHESIS"
                raw_existing_preferred_count += 1
                sinkhorn_redirected_to_new_count += 1
            elif float(dustbin_logit) > float(new_logit):
                raw_preferred_route = "UNMATCHED_DUSTBIN"
            member_rows.append(
                {
                    "evidence_index": evidence_index,
                    "stable_evidence_uid": lineage.stable_evidence_uid,
                    "m2b_root_uid": lineage.m2b_root_uid,
                    "m2b_root_local_index": lineage.m2b_root_local_index,
                    "source_agent_uid": lineage.source_agent_uid,
                    "source_modality_mask": lineage.source_modality_mask,
                    "leaf_sources": [
                        {
                            "agent_id": leaf.agent_id,
                            "sensor_id": leaf.sensor_id,
                            "modality_code": leaf.modality_code,
                            "canonical_root_uid": leaf.canonical_root_uid,
                            "canonical_source_uid": leaf.canonical_source_uid,
                        }
                        for leaf in lineage.leaf_sources
                    ],
                    "geometry": _diagnostic_geometry(
                        kind=dynamic.ledger_geometry.kind[evidence_index],
                        parameters=dynamic.ledger_geometry.parameters[evidence_index],
                        parameter_valid=dynamic.ledger_geometry.parameter_valid[
                            evidence_index
                        ],
                    ),
                    "new_logit": new_logit,
                    "new_sinkhorn_weight": new_weight,
                    "dustbin_logit": dustbin_logit,
                    "dustbin_sinkhorn_weight": dustbin_weight,
                    "raw_preferred_route": raw_preferred_route,
                    "candidate_count": len(candidates),
                    "candidates": candidates,
                }
            )
        evidence_uids = tuple(
            dynamic.lineage[index].stable_evidence_uid for index in component
        )
        result.append(
            {
                "component_index": component_index,
                "allocated_before_overflow": component_index
                < allocated_component_count,
                "member_count": len(component),
                "evidence_uids_sha256": stable_digest(evidence_uids),
                "candidate_free_member_count": sum(
                    count == 0 for count in member_candidate_counts
                ),
                "candidate_bearing_member_count": sum(
                    count > 0 for count in member_candidate_counts
                ),
                "unique_candidate_hypothesis_count": len(
                    component_candidate_hypotheses
                ),
                "raw_existing_preferred_member_count": raw_existing_preferred_count,
                "sinkhorn_redirected_to_new_member_count": (
                    sinkhorn_redirected_to_new_count
                ),
                "candidate_relation_counts": dict(sorted(component_relations.items())),
                "members": member_rows,
            }
        )
    return tuple(result)


def _free_slot(builder: _StateBuilder) -> int | None:
    for slot, uid in enumerate(builder.slot_uids):
        if uid is None:
            return slot
    return None


def _free_hypothesis(builder: _StateBuilder, slot: int) -> int | None:
    for local, uid in enumerate(builder.hypothesis_uids[slot]):
        if uid is None:
            return local
    return None


def _birth_ids(
    sequence_uid: str, generation: int, evidence_uids: tuple[str, ...]
) -> tuple[str, str]:
    if generation < 0:
        raise ContractValidationError("World-slot generation cannot be negative")
    slot = "geoproof-world-entity-v1.1:" + stable_digest(
        (sequence_uid, generation, evidence_uids)
    )
    hypothesis = "geoproof-world-hypothesis-v1.1:" + stable_digest(
        (slot, generation, evidence_uids)
    )
    return slot, hypothesis


def _context_kind(kind: WorldGeometryKindCode) -> ContextKindCode:
    if kind in (
        WorldGeometryKindCode.MAP_SPATIAL_REGION,
        WorldGeometryKindCode.REFERENCE_ONLY_CONTEXT,
    ):
        return ContextKindCode.MAP
    if kind is WorldGeometryKindCode.SIGNAL_POINT:
        return ContextKindCode.TRAFFIC_SIGNAL
    return ContextKindCode.TRAJECTORY_SCENE_SUMMARY


class PersistentWorldLedger(nn.Module):
    """State-in/state-out M2C architecture with no hidden Python sequence state."""

    def __init__(self, config: WorldLedgerConfig = WorldLedgerConfig()) -> None:
        super().__init__()
        self.config = config
        self.association = EvidenceHypothesisAssociation(config)
        self.hypothesis_update = WorldHypothesisUpdater(config)
        self.context_memory_update = nn.Sequential(
            nn.LayerNorm(config.input_evidence_dim),
            nn.Linear(config.input_evidence_dim, config.world_embedding_dim),
            nn.GELU(),
            nn.LayerNorm(config.world_embedding_dim),
        )

    @staticmethod
    def _parameter_count(module: nn.Module) -> int:
        return sum(parameter.numel() for parameter in module.parameters())

    def parameter_accounting(self) -> dict[str, object]:
        """Non-overlapping M2C parameter counts, excluding frozen M2A/M2B."""

        components = {
            "cross_agent_alignment": 0,
            "association_evidence_projection": self._parameter_count(
                self.association.evidence_projection
            ),
            "association_hypothesis_projection": self._parameter_count(
                self.association.hypothesis_projection
            ),
            "association_pair_residual": self._parameter_count(
                self.association.pair_residual
            ),
            "association_new_unmatched_heads": (
                self._parameter_count(self.association.new_head)
                + self._parameter_count(self.association.dustbin_head)
            ),
            "sinkhorn_assignment": 0,
            "hypothesis_evidence_projection": self._parameter_count(
                self.hypothesis_update.evidence_projection
            ),
            "slot_initialization": self._parameter_count(
                self.hypothesis_update.slot_initialization
            ),
            "temporal_persistence": self._parameter_count(
                self.hypothesis_update.temporal_persistence
            ),
            "semantic_belief_update": self._parameter_count(
                self.hypothesis_update.semantic_gate
            ),
            "existence_belief_update": self._parameter_count(
                self.hypothesis_update.belief_update
            ),
            "context_memory_update": self._parameter_count(
                self.context_memory_update
            ),
            "typed_geometry_uncertainty_update": 0,
        }
        total = self._parameter_count(self)
        if sum(components.values()) != total:
            raise AssertionError("M2C parameter accounting is not exhaustive")
        return {"components": components, "total": total}

    def _assert_prior_boundary(
        self, state: WorldLedgerState, descriptor: LedgerSampleDescriptor
    ) -> None:
        expected = (
            descriptor.sequence_uid,
            descriptor.dataset_id,
            descriptor.split,
            descriptor.origin,
            descriptor.ledger_frame_id,
        )
        observed = (
            state.sequence_uid,
            state.dataset_id,
            state.split,
            state.origin,
            state.ledger_frame_id,
        )
        if observed != expected:
            raise ContractValidationError(
                "Prior ledger crosses sequence/dataset/split/origin/frame boundary; reset required"
            )

    def update_aligned(
        self,
        descriptor: LedgerSampleDescriptor,
        dynamic: AlignedEvidenceSet,
        context: AlignedEvidenceSet,
        *,
        summary: AlignedEvidenceSet | None = None,
        prior: WorldLedgerState | None = None,
    ) -> tuple[WorldLedgerState, tuple[WorldLedgerStepDiagnostics, ...]]:
        """Public state-in/state-out boundary for controlled and streaming use."""

        for item in (dynamic, context, summary):
            if item is None:
                continue
            if (
                item.sequence_uid != descriptor.sequence_uid
                or item.ledger_frame_id != descriptor.ledger_frame_id
                or item.origin is not descriptor.origin
            ):
                raise ContractValidationError(
                    "Aligned evidence and canonical ledger descriptor disagree"
                )
        dynamic = select_aligned_evidence(
            dynamic,
            sorted(
                range(dynamic.evidence_count),
                key=lambda index: dynamic.lineage[index].stable_evidence_uid,
            ),
        )
        context = select_aligned_evidence(
            context,
            sorted(
                range(context.evidence_count),
                key=lambda index: context.lineage[index].stable_evidence_uid,
            ),
        )
        if summary is not None:
            summary = select_aligned_evidence(
                summary,
                sorted(
                    range(summary.evidence_count),
                    key=lambda index: summary.lineage[index].stable_evidence_uid,
                ),
            )
        if prior is None:
            reference = dynamic if dynamic.evidence_count else context
            state = empty_world_ledger_state(
                descriptor,
                self.config,
                device=reference.embeddings.device,
                dtype=reference.embeddings.dtype,
            )
        else:
            self._assert_prior_boundary(prior, descriptor)
            validate_world_ledger_state(prior, self.config)
            state = prior
        state, diagnostics = self._replay_sample(
            state, dynamic, context, summary
        )
        validate_world_ledger_state(state, self.config)
        return state, diagnostics

    def _append_context(
        self,
        builder: _StateBuilder,
        evidence: AlignedEvidenceSet,
        *,
        summary: bool,
    ) -> int:
        updates = 0
        for index, lineage in enumerate(evidence.lineage):
            if lineage.stable_evidence_uid in builder.context_consumed:
                continue
            kind = (
                ContextKindCode.TRAJECTORY_SCENE_SUMMARY
                if summary
                else _context_kind(
                    WorldGeometryKindCode(
                        int(evidence.original_geometry.kind[index].item())
                    )
                )
            )
            entity_parts = tuple(
                sorted(
                    (
                        leaf.dataset_id,
                        leaf.modality_code,
                        leaf.canonical_uid,
                    )
                    for leaf in lineage.leaf_sources
                )
            )
            entity_key = "geoproof-context-entity-v1:" + stable_digest(
                (builder.state.sequence_uid, int(kind), entity_parts)
            )
            edge = AssociationEdgeRecord(
                evidence_uid=lineage.stable_evidence_uid,
                hypothesis_uid=None,
                relation=None,
                deterministic_cost=None,
                learned_logit=0.0,
                assignment_weight=1.0,
                selected_route=AssignmentRouteCode.CONTEXT_ONLY,
            )
            lineage_index, _edge_index = builder.append_evidence(lineage, edge)
            builder.context_consumed.add(lineage.stable_evidence_uid)
            if kind is ContextKindCode.MAP and entity_key in builder.context_current:
                # Static feature already exists.  Consume the repeated observation
                # without treating it as a new map object or extra support vote.
                continue
            native_states = tuple(
                sorted(
                    {
                        leaf.native_state
                        for leaf in lineage.leaf_sources
                        if leaf.native_state is not None
                    }
                )
            )
            state_identity = (
                native_states[0]
                if len(native_states) == 1
                else ("MULTI[" + "|".join(native_states) + "]" if native_states else None)
            )
            context_uid = "geoproof-context-state-v1:" + stable_digest(
                (entity_key, lineage.stable_evidence_uid, state_identity)
            )
            record = ContextMemoryRecord(
                context_uid=context_uid,
                entity_key=entity_key,
                kind=kind,
                state_identity=state_identity,
                source_time_seconds=lineage.source_time_seconds,
                source_time_valid=lineage.source_time_seconds is not None,
                geometry_kind=int(evidence.ledger_geometry.kind[index].item()),
                geometry_parameters=tuple(
                    float(value)
                    for value in evidence.ledger_geometry.parameters[index].tolist()
                ),
                geometry_parameter_valid=tuple(
                    bool(value)
                    for value in evidence.ledger_geometry.parameter_valid[index].tolist()
                ),
                frame_id=(
                    evidence.ledger_geometry.frame_table[
                        int(evidence.ledger_geometry.frame_index[index].item())
                    ]
                ),
                evidence_uid=lineage.stable_evidence_uid,
                lineage_index=lineage_index,
            )
            record_index = len(builder.context_records)
            builder.context_records.append(record)
            builder.context_embeddings.append(
                self.context_memory_update(evidence.embeddings[index])
            )
            builder.context_semantic.append(evidence.semantic[index])
            builder.context_current[entity_key] = record_index
            builder.add_event(
                UpdateEventCode.CONTEXT_UPDATE,
                prior=(),
                evidence=(lineage.stable_evidence_uid,),
                result=(context_uid,),
            )
            updates += 1
        return updates

    def _mark_missed(
        self, builder: _StateBuilder, touched: set[tuple[int, int]]
    ) -> None:
        for slot in range(builder.capacity):
            for local in range(builder.hypothesis_capacity):
                if not bool(builder.tensors["hypothesis_valid"][slot, local].item()):
                    continue
                lifecycle = HypothesisLifecycleCode(
                    int(builder.tensors["lifecycle"][slot, local].item())
                )
                if lifecycle is HypothesisLifecycleCode.TERMINATED:
                    continue
                if (slot, local) in touched:
                    continue
                age = int(builder.tensors["age_steps"][slot, local].item()) + 1
                builder.tensors["age_steps"][slot, local] = age
                uid = builder.hypothesis_uids[slot][local]
                assert uid is not None
                if age >= self.config.terminate_after_steps:
                    next_lifecycle = HypothesisLifecycleCode.TERMINATED
                    event = UpdateEventCode.TERMINATED
                elif age >= self.config.dormant_after_steps:
                    next_lifecycle = HypothesisLifecycleCode.DORMANT
                    event = UpdateEventCode.DORMANT
                else:
                    next_lifecycle = HypothesisLifecycleCode.TEMPORARILY_UNOBSERVED
                    event = UpdateEventCode.MISSED
                if next_lifecycle is not lifecycle:
                    builder.tensors["lifecycle"][slot, local] = int(next_lifecycle)
                    builder.add_event(event, prior=(uid,), evidence=(), result=(uid,))

    def _merge_compatible(
        self, builder: _StateBuilder
    ) -> int:
        merges = 0
        for slot in range(builder.capacity):
            active = [
                local
                for local in range(builder.hypothesis_capacity)
                if bool(builder.tensors["hypothesis_valid"][slot, local].item())
                and int(builder.tensors["lifecycle"][slot, local].item())
                != int(HypothesisLifecycleCode.TERMINATED)
            ]
            for left_offset, left in enumerate(active):
                if int(builder.tensors["lifecycle"][slot, left].item()) == int(
                    HypothesisLifecycleCode.TERMINATED
                ):
                    continue
                for right in active[left_offset + 1 :]:
                    if int(builder.tensors["lifecycle"][slot, right].item()) == int(
                        HypothesisLifecycleCode.TERMINATED
                    ):
                        continue
                    left_kind = int(builder.geometry_kind[slot, left].item())
                    right_kind = int(builder.geometry_kind[slot, right].item())
                    if left_kind != right_kind or left_kind not in (
                        int(WorldGeometryKindCode.CARTESIAN_REGION),
                        int(WorldGeometryKindCode.TRAJECTORY_POINT_STATE),
                    ):
                        continue
                    if not bool(
                        builder.geometry_valid[slot, left, :2].all().item()
                        and builder.geometry_valid[slot, right, :2].all().item()
                    ):
                        continue
                    distance = torch.linalg.vector_norm(
                        builder.geometry_parameters[slot, left, :2]
                        - builder.geometry_parameters[slot, right, :2]
                    )
                    if float(distance.detach().item()) > self.config.cartesian_merge_radius_m:
                        continue
                    cosine = F.cosine_similarity(
                        builder.tensors["semantic"][slot, left]
                        .to(torch.float32)
                        .unsqueeze(0),
                        builder.tensors["semantic"][slot, right]
                        .to(torch.float32)
                        .unsqueeze(0),
                    )[0]
                    if float(cosine.detach().item()) < self.config.semantic_merge_cosine:
                        continue
                    left_uid = builder.hypothesis_uids[slot][left]
                    right_uid = builder.hypothesis_uids[slot][right]
                    assert left_uid is not None and right_uid is not None
                    keep, retire = (
                        (left, right) if left_uid < right_uid else (right, left)
                    )
                    support_union = {
                        item[0]: item
                        for item in (
                            builder.support[builder.flat(slot, keep)]
                            + builder.support[builder.flat(slot, retire)]
                        )
                    }
                    builder.support[builder.flat(slot, keep)] = sorted(
                        support_union.values(),
                        key=lambda item: builder.lineages[item[0]].stable_evidence_uid,
                    )
                    # Hypothesis weights are uncalibrated; a symmetric model-state
                    # merge does not claim probability averaging.
                    builder.tensors["embeddings"][slot, keep] = (
                        builder.tensors["embeddings"][slot, keep]
                        + builder.tensors["embeddings"][slot, retire]
                    ) / 2
                    builder.tensors["semantic"][slot, keep] = (
                        builder.tensors["semantic"][slot, keep]
                        + builder.tensors["semantic"][slot, retire]
                    ) / 2
                    builder.tensors["belief_logits"][slot, keep] = torch.maximum(
                        builder.tensors["belief_logits"][slot, keep],
                        builder.tensors["belief_logits"][slot, retire],
                    )
                    builder.tensors["conflict_state"][slot, keep] = int(
                        ConflictStateCode.MERGED_COMPATIBLE
                    )
                    builder.tensors["lifecycle"][slot, retire] = int(
                        HypothesisLifecycleCode.TERMINATED
                    )
                    builder.add_event(
                        UpdateEventCode.MERGE,
                        prior=(left_uid, right_uid),
                        evidence=tuple(
                            builder.lineages[index].stable_evidence_uid
                            for index in support_union
                        ),
                        result=(builder.hypothesis_uids[slot][keep],),  # type: ignore[arg-type]
                    )
                    merges += 1
        return merges

    def _step(
        self,
        state: WorldLedgerState,
        dynamic: AlignedEvidenceSet,
        context: AlignedEvidenceSet,
        summary: AlignedEvidenceSet | None,
        *,
        ordinal_index: int,
        duplicate_count: int,
    ) -> tuple[WorldLedgerState, WorldLedgerStepDiagnostics]:
        stage_times: list[tuple[str, float]] = []
        stage_start = time.perf_counter()
        builder = _StateBuilder(state, self.config)
        builder.step_index += 1
        builder.latest_ordinal_index = ordinal_index
        precise_values = [
            float(dynamic.ledger_time_seconds[index].item())
            for index in range(dynamic.evidence_count)
            if bool(dynamic.ledger_time_valid[index].item())
        ]
        if not precise_values:
            precise_values = [
                float(context.ledger_time_seconds[index].item())
                for index in range(context.evidence_count)
                if bool(context.ledger_time_valid[index].item())
            ]
        if precise_values:
            if max(precise_values) - min(precise_values) > 1.0e-9:
                raise ContractValidationError(
                    "One ordinal update has incompatible ledger reference timestamps"
                )
            builder.latest_time_seconds = precise_values[0]
            builder.latest_time_valid = True
        stage_times.append(("state_prepare", time.perf_counter() - stage_start))

        association_start = time.perf_counter()
        association = self.association(dynamic, state)
        association_total = time.perf_counter() - association_start
        stage_times.extend(association.stage_latency_seconds)
        measured = sum(value for _name, value in association.stage_latency_seconds)
        stage_times.append(("association_overhead", max(0.0, association_total - measured)))
        append_start = time.perf_counter()
        lineage_routes: list[tuple[int, int]] = []
        for index, lineage in enumerate(dynamic.lineage):
            lineage_routes.append(
                builder.append_evidence(lineage, association.edges[index])
            )
        stage_times.append(("provenance_prepare", time.perf_counter() - append_start))

        touched: set[tuple[int, int]] = set()
        birth_count = 0
        update_count = 0
        split_count = 0
        dustbin_count = 0
        existing_indices: list[int] = []
        new_indices: list[int] = []
        for index in range(dynamic.evidence_count):
            route = AssignmentRouteCode(int(association.selected_route[index].item()))
            if route is AssignmentRouteCode.EXISTING_HYPOTHESIS:
                existing_indices.append(index)
            elif route is AssignmentRouteCode.NEW_BIRTH:
                new_indices.append(index)
            else:
                dustbin_count += 1

        def selected_assignment_weight(index: int) -> torch.Tensor:
            if not 0 <= index < association.weights.shape[0]:
                raise ContractValidationError(
                    "Selected association row is outside the assignment tensor"
                )
            selected_column = int(torch.argmax(association.weights[index]).item())
            return association.weights[index, selected_column]

        update_start = time.perf_counter()
        for index in existing_indices:
            hypothesis_index = int(
                association.selected_hypothesis_index[index].item()
            )
            slot = int(
                association.candidate_graph.hypothesis_slot_index[
                    hypothesis_index
                ].item()
            )
            local = int(
                association.candidate_graph.hypothesis_local_index[
                    hypothesis_index
                ].item()
            )
            edge = association.edges[index]
            # A published native track identity is authoritative trajectory
            # structure.  Learned semantic drift or physical displacement over
            # time must update that track, not fabricate alternatives until K
            # overflows.  This exception is scoped to the trajectory-native
            # relation produced only by the approved native route.
            native_track_continuation = (
                edge.relation is CandidateRelationCode.TRAJECTORY_NATIVE_IDENTITY
            )
            conflict = not native_track_continuation and (
                edge.relation is CandidateRelationCode.CARTESIAN_CONFLICT
                or _semantic_conflict(dynamic, index, state, slot, local, self.config)
            )
            prior_uid = builder.hypothesis_uids[slot][local]
            assert prior_uid is not None
            if conflict:
                free = _free_hypothesis(builder, slot)
                if free is None:
                    prior_hypothesis_capacity, expanded_hypothesis_capacity = (
                        builder.expand_hypothesis_capacity()
                    )
                    if expanded_hypothesis_capacity > prior_hypothesis_capacity:
                        free = _free_hypothesis(builder, slot)
                if free is None:
                    builder.tensors["conflict_state"][slot, local] = int(
                        ConflictStateCode.UNRESOLVED
                    )
                    raise ContractValidationError(
                        "Hypothesis-capacity overflow would discard unresolved "
                        "conflict; no alternative was silently dropped; "
                        f"dataset_id={state.dataset_id!r}; "
                        f"sequence_uid={state.sequence_uid!r}; "
                        f"ordinal_index={ordinal_index}; "
                        f"ledger_step_index={builder.step_index}; "
                        f"slot_index={slot}; "
                        f"slot_uid={builder.slot_uids[slot]!r}; "
                        f"prior_hypothesis_uid={prior_uid!r}; "
                        f"evidence_uid="
                        f"{dynamic.lineage[index].stable_evidence_uid!r}; "
                        f"hypothesis_capacity={builder.hypothesis_capacity}; "
                        f"hypothesis_capacity_ceiling="
                        f"{self.config.effective_hypothesis_capacity_ceiling}; "
                        f"hypothesis_capacity_growth_policy="
                        f"{self.config.hypothesis_capacity_growth_policy!r}"
                    )
                values = self.hypothesis_update.birth(
                    dynamic,
                    index,
                    assignment_weight=selected_assignment_weight(index),
                )
                result_uid = "geoproof-world-hypothesis-split-v1.1:" + stable_digest(
                    (
                        builder.slot_uids[slot],
                        int(builder.tensors["slot_generation"][slot].item()),
                        prior_uid,
                        dynamic.lineage[index].stable_evidence_uid,
                    )
                )
                builder.hypothesis_uids[slot][free] = result_uid
                builder.native_track_uids[slot][free] = dynamic.lineage[index].native_track_uid
                builder.tensors["hypothesis_valid"][slot, free] = True
                builder.tensors["lifecycle"][slot, free] = int(
                    HypothesisLifecycleCode.NEW
                )
                builder.tensors["conflict_state"][slot, free] = int(
                    ConflictStateCode.SPLIT_ALTERNATIVE
                )
                builder.tensors["conflict_state"][slot, local] = int(
                    ConflictStateCode.UNRESOLVED
                )
                builder.write_values(slot, free, values)
                builder.touch_time(slot, free, dynamic, index)
                builder.add_support(slot, free, *lineage_routes[index])
                builder.add_event(
                    UpdateEventCode.SPLIT,
                    prior=(prior_uid,),
                    evidence=(dynamic.lineage[index].stable_evidence_uid,),
                    result=(prior_uid, result_uid),
                )
                touched.add((slot, free))
                split_count += 1
            else:
                values = self.hypothesis_update.update_values(
                    builder.values(slot, local),
                    dynamic,
                    index,
                    assignment_weight=selected_assignment_weight(index),
                )
                builder.write_values(slot, local, values)
                builder.touch_time(slot, local, dynamic, index)
                builder.tensors["conflict_state"][slot, local] = int(
                    ConflictStateCode.COMPATIBLE_MULTI_SOURCE
                )
                builder.add_support(slot, local, *lineage_routes[index])
                builder.add_event(
                    UpdateEventCode.UPDATE,
                    prior=(prior_uid,),
                    evidence=(dynamic.lineage[index].stable_evidence_uid,),
                    result=(prior_uid,),
                )
                touched.add((slot, local))
                update_count += 1

        lifecycle_start = time.perf_counter()
        self._mark_missed(builder, touched)
        builder.archive_fully_terminated_slots()
        reuse_count = 0
        stage_times.append(
            ("lifecycle_retirement", time.perf_counter() - lifecycle_start)
        )

        birth_components = _birth_components(dynamic, new_indices, self.config)
        preexisting_slot_indices = {
            slot for slot, uid in enumerate(builder.slot_uids) if uid is not None
        }
        preexisting_active_slot_count = len(preexisting_slot_indices)
        touched_preexisting_slots = {
            touched_slot
            for touched_slot, _local in touched
            if touched_slot in preexisting_slot_indices
        }
        preexisting_lifecycle_counts: dict[str, int] = {}
        preexisting_age_step_counts: dict[int, int] = {}
        preexisting_slot_birth_step_counts: dict[int, int] = {}
        preexisting_unresolved_conflict_slot_count = 0
        for occupied_slot in sorted(preexisting_slot_indices):
            birth_step = int(builder.tensors["slot_birth_step"][occupied_slot].item())
            preexisting_slot_birth_step_counts[birth_step] = (
                preexisting_slot_birth_step_counts.get(birth_step, 0) + 1
            )
            if bool(
                (
                    builder.tensors["conflict_state"][occupied_slot]
                    == int(ConflictStateCode.UNRESOLVED)
                ).any().item()
            ):
                preexisting_unresolved_conflict_slot_count += 1
            for local in range(builder.hypothesis_capacity):
                if not bool(
                    builder.tensors["hypothesis_valid"][occupied_slot, local].item()
                ):
                    continue
                lifecycle = HypothesisLifecycleCode(
                    int(builder.tensors["lifecycle"][occupied_slot, local].item())
                ).name
                preexisting_lifecycle_counts[lifecycle] = (
                    preexisting_lifecycle_counts.get(lifecycle, 0) + 1
                )
                age = int(builder.tensors["age_steps"][occupied_slot, local].item())
                preexisting_age_step_counts[age] = (
                    preexisting_age_step_counts.get(age, 0) + 1
                )
        birth_geometry_kind_counts: dict[str, int] = {}
        birth_leaf_modality_counts: dict[int, int] = {}
        for index in new_indices:
            geometry_kind = WorldGeometryKindCode(
                int(dynamic.ledger_geometry.kind[index].item())
            ).name
            birth_geometry_kind_counts[geometry_kind] = (
                birth_geometry_kind_counts.get(geometry_kind, 0) + 1
            )
            for modality_code in {
                int(leaf.modality_code)
                for leaf in dynamic.lineage[index].leaf_sources
            }:
                birth_leaf_modality_counts[modality_code] = (
                    birth_leaf_modality_counts.get(modality_code, 0) + 1
                )

        for component_index, component in enumerate(birth_components):
            slot = _free_slot(builder)
            if slot is None:
                _prior_capacity, expanded_capacity = builder.expand_capacity()
                if expanded_capacity > _prior_capacity:
                    slot = _free_slot(builder)
            if slot is None:
                component_sizes = tuple(
                    sorted((len(item) for item in birth_components), reverse=True)
                )
                candidate_graph = association.candidate_graph
                new_candidate_counts: dict[int, int] = {}
                new_candidate_relation_counts: dict[str, int] = {}
                new_best_existing_weights: list[float] = []
                selected_new_weights: list[float] = []
                for evidence_index in new_indices:
                    start = int(
                        candidate_graph.candidate_offsets[evidence_index].item()
                    )
                    end = int(
                        candidate_graph.candidate_offsets[evidence_index + 1].item()
                    )
                    new_candidate_counts[evidence_index] = end - start
                    for edge_index in range(start, end):
                        relation = CandidateRelationCode(
                            int(candidate_graph.candidate_relation[edge_index].item())
                        ).name
                        new_candidate_relation_counts[relation] = (
                            new_candidate_relation_counts.get(relation, 0) + 1
                        )
                    if candidate_graph.hypothesis_count:
                        new_best_existing_weights.append(
                            float(
                                association.weights[
                                    evidence_index,
                                    : candidate_graph.hypothesis_count,
                                ]
                                .max()
                                .detach()
                                .item()
                            )
                        )
                    selected_new_weights.append(
                        float(association.edges[evidence_index].assignment_weight)
                    )
                component_has_candidate = tuple(
                    any(new_candidate_counts[index] > 0 for index in item)
                    for item in birth_components
                )
                best_existing_weight_min = (
                    min(new_best_existing_weights)
                    if new_best_existing_weights
                    else 0.0
                )
                best_existing_weight_max = (
                    max(new_best_existing_weights)
                    if new_best_existing_weights
                    else 0.0
                )
                component_diagnostics = _association_birth_component_diagnostics(
                    dynamic=dynamic,
                    state=state,
                    association=association,
                    birth_components=birth_components,
                    allocated_component_count=component_index,
                )
                component_diagnostics_json = json.dumps(
                    component_diagnostics,
                    sort_keys=True,
                    separators=(",", ":"),
                    allow_nan=False,
                )
                raise ContractValidationError(
                    "World-slot capacity overflow; no entity was silently dropped; "
                    f"dataset_id={state.dataset_id!r}; "
                    f"sequence_uid={state.sequence_uid!r}; "
                    f"ledger_frame_id={state.ledger_frame_id!r}; "
                    f"ordinal_index={ordinal_index}; "
                    f"ledger_step_index={builder.step_index}; "
                    f"world_slot_capacity={builder.capacity}; "
                    f"world_slot_capacity_ceiling="
                    f"{self.config.effective_world_slot_capacity_ceiling}; "
                    f"capacity_growth_policy={self.config.capacity_growth_policy!r}; "
                    f"preexisting_active_slot_count={preexisting_active_slot_count}; "
                    f"touched_preexisting_slot_count="
                    f"{len(touched_preexisting_slots)}; "
                    f"untouched_preexisting_slot_count="
                    f"{preexisting_active_slot_count - len(touched_preexisting_slots)}; "
                    f"terminate_after_steps={self.config.terminate_after_steps}; "
                    f"preexisting_lifecycle_counts="
                    f"{tuple(sorted(preexisting_lifecycle_counts.items()))!r}; "
                    f"preexisting_hypothesis_age_step_counts="
                    f"{tuple(sorted(preexisting_age_step_counts.items()))!r}; "
                    f"occupied_slot_birth_step_counts="
                    f"{tuple(sorted(preexisting_slot_birth_step_counts.items()))!r}; "
                    f"unresolved_conflict_slot_count="
                    f"{preexisting_unresolved_conflict_slot_count}; "
                    f"input_evidence_count={dynamic.evidence_count}; "
                    f"duplicate_evidence_count={duplicate_count}; "
                    f"existing_route_count={len(existing_indices)}; "
                    f"new_birth_evidence_count={len(new_indices)}; "
                    f"dustbin_route_count={dustbin_count}; "
                    f"birth_component_count={len(birth_components)}; "
                    f"allocated_birth_component_count={component_index}; "
                    f"remaining_birth_component_count="
                    f"{len(birth_components) - component_index}; "
                    f"birth_component_size_min={min(component_sizes)}; "
                    f"birth_component_size_max={max(component_sizes)}; "
                    f"new_birth_evidence_without_existing_candidate_count="
                    f"{sum(count == 0 for count in new_candidate_counts.values())}; "
                    f"new_birth_evidence_with_existing_candidate_count="
                    f"{sum(count > 0 for count in new_candidate_counts.values())}; "
                    f"new_birth_candidate_count_min="
                    f"{min(new_candidate_counts.values())}; "
                    f"new_birth_candidate_count_max="
                    f"{max(new_candidate_counts.values())}; "
                    f"birth_component_without_existing_candidate_count="
                    f"{sum(not value for value in component_has_candidate)}; "
                    f"birth_component_with_existing_candidate_count="
                    f"{sum(component_has_candidate)}; "
                    f"new_birth_candidate_relation_counts="
                    f"{tuple(sorted(new_candidate_relation_counts.items()))!r}; "
                    f"selected_new_assignment_weight_min="
                    f"{min(selected_new_weights):.9g}; "
                    f"selected_new_assignment_weight_max="
                    f"{max(selected_new_weights):.9g}; "
                    f"best_existing_assignment_weight_min="
                    f"{best_existing_weight_min:.9g}; "
                    f"best_existing_assignment_weight_max="
                    f"{best_existing_weight_max:.9g}; "
                    f"birth_geometry_kind_counts="
                    f"{tuple(sorted(birth_geometry_kind_counts.items()))!r}; "
                    f"birth_leaf_modality_counts="
                    f"{tuple(sorted(birth_leaf_modality_counts.items()))!r}; "
                    f"association_candidate_bearing_component_diagnostic_count="
                    f"{len(component_diagnostics)}; "
                    f"association_component_diagnostics_json="
                    f"{component_diagnostics_json}"
                )
            # Do not trust free storage merely because its UID is absent.  The
            # public validator rejects poison, and this second boundary keeps
            # internal/future allocation paths from inheriting any stale
            # lifecycle, conflict, time, uncertainty, support, or autograd row.
            builder._reset_slot(slot)
            evidence_uids = tuple(
                dynamic.lineage[index].stable_evidence_uid for index in component
            )
            generation = int(builder.tensors["slot_generation"][slot].item())
            if generation > 0:
                builder.slot_reuse_count += 1
                reuse_count += 1
            slot_uid, hypothesis_uid = _birth_ids(
                state.sequence_uid, generation, evidence_uids
            )
            builder.slot_uids[slot] = slot_uid
            builder.tensors["slot_birth_step"][slot] = builder.step_index
            first = component[0]
            if bool(dynamic.ledger_time_valid[first].item()):
                builder.tensors["slot_birth_time_seconds"][slot] = (
                    dynamic.ledger_time_seconds[first]
                )
                builder.tensors["slot_birth_time_valid"][slot] = True
            builder.hypothesis_uids[slot][0] = hypothesis_uid
            native_ids = {
                dynamic.lineage[index].native_track_uid
                for index in component
                if dynamic.lineage[index].native_track_uid is not None
            }
            if len(native_ids) > 1:
                raise ContractValidationError(
                    "One trajectory birth component crossed native track identities"
                )
            builder.native_track_uids[slot][0] = (
                next(iter(native_ids)) if native_ids else None
            )
            builder.tensors["hypothesis_valid"][slot, 0] = True
            builder.tensors["lifecycle"][slot, 0] = int(HypothesisLifecycleCode.NEW)
            values = self.hypothesis_update.birth(
                dynamic,
                first,
                assignment_weight=selected_assignment_weight(first),
            )
            builder.write_values(slot, 0, values)
            builder.touch_time(slot, 0, dynamic, first)
            builder.add_support(slot, 0, *lineage_routes[first])
            for additional in component[1:]:
                values = self.hypothesis_update.update_values(
                    builder.values(slot, 0),
                    dynamic,
                    additional,
                    assignment_weight=selected_assignment_weight(additional),
                )
                builder.write_values(slot, 0, values)
                builder.touch_time(slot, 0, dynamic, additional)
                builder.add_support(slot, 0, *lineage_routes[additional])
            builder.add_event(
                UpdateEventCode.BIRTH,
                prior=(),
                evidence=evidence_uids,
                result=(hypothesis_uid,),
            )
            touched.add((slot, 0))
            birth_count += 1
        stage_times.append(("hypothesis_world_slot_update", time.perf_counter() - update_start))

        context_start = time.perf_counter()
        self._append_context(builder, context, summary=False)
        if summary is not None:
            self._append_context(builder, summary, summary=True)
        stage_times.append(("context_update", time.perf_counter() - context_start))

        lifecycle_start = time.perf_counter()
        merge_count = self._merge_compatible(builder)
        stage_times.append(("hypothesis_merge", time.perf_counter() - lifecycle_start))
        provenance_start = time.perf_counter()
        next_state = builder.freeze()
        # ``_step`` is private and ``update_aligned`` validates the complete
        # replay result before it can cross the public boundary. Re-scanning the
        # entire growing support/context graph after every trajectory timestamp
        # made one high-cardinality native window pay the invariant repeatedly. The
        # builder keeps typed construction invariants during replay; the final
        # fail-closed scan remains mandatory and unchanged.
        stage_times.append(("provenance_validation", time.perf_counter() - provenance_start))
        valid_active = next_state.hypothesis_valid & (
            next_state.lifecycle != int(HypothesisLifecycleCode.TERMINATED)
        )
        diagnostics = WorldLedgerStepDiagnostics(
            sequence_uid=state.sequence_uid,
            input_evidence_count=dynamic.evidence_count,
            duplicate_evidence_count=duplicate_count,
            candidate_edge_count=int(
                association.candidate_graph.candidate_hypothesis_index.numel()
            ),
            candidate_graph_bytes=sum(
                _tensor_storage_bytes(getattr(association.candidate_graph, name))
                for name in (
                    "hypothesis_slot_index",
                    "hypothesis_local_index",
                    "candidate_offsets",
                    "candidate_hypothesis_index",
                    "candidate_relation",
                    "deterministic_cost",
                    "geometry_distance",
                    "geometry_distance_valid",
                    "time_delta_seconds",
                    "time_delta_valid",
                )
            ),
            assignment_bytes=(
                association.weights.numel() * association.weights.element_size()
            ),
            birth_count=birth_count,
            update_count=update_count,
            split_count=split_count,
            merge_count=merge_count,
            reuse_count=reuse_count,
            dustbin_count=dustbin_count,
            valid_slot_count=int(next_state.slot_valid.sum().item()),
            valid_hypothesis_count=int(valid_active.sum().item()),
            unresolved_conflict_count=int(
                (
                    next_state.hypothesis_valid
                    & (next_state.conflict_state == int(ConflictStateCode.UNRESOLVED))
                ).sum().item()
            ),
            stage_latency_seconds=tuple(stage_times),
        )
        return next_state, diagnostics

    @staticmethod
    def _group_indices(evidence: AlignedEvidenceSet) -> dict[int, list[int]]:
        groups: dict[int, list[int]] = {}
        for index in range(evidence.evidence_count):
            time_index = int(evidence.source_time_index[index].item())
            groups.setdefault(time_index, []).append(index)
        return groups

    def _replay_sample(
        self,
        state: WorldLedgerState,
        dynamic: AlignedEvidenceSet,
        context: AlignedEvidenceSet,
        summary: AlignedEvidenceSet | None,
    ) -> tuple[WorldLedgerState, tuple[WorldLedgerStepDiagnostics, ...]]:
        dynamic_groups = self._group_indices(dynamic)
        context_groups = self._group_indices(context)
        summary_groups = self._group_indices(summary) if summary is not None else {}
        valid_keys = sorted(
            {
                key
                for key in (*dynamic_groups, *context_groups, *summary_groups)
                if key >= 0
            }
        )
        fallback = valid_keys[-1] if valid_keys else 0
        for groups in (dynamic_groups, context_groups, summary_groups):
            if -1 in groups:
                groups.setdefault(fallback, []).extend(groups.pop(-1))
        keys = sorted(set(dynamic_groups) | set(context_groups) | set(summary_groups))
        diagnostics: list[WorldLedgerStepDiagnostics] = []
        current = state
        for key in keys:
            consumed = set(current.consumed_evidence_uids)
            dynamic_indices = dynamic_groups.get(key, [])
            duplicate_count = sum(
                dynamic.lineage[index].stable_evidence_uid in consumed
                for index in dynamic_indices
            )
            dynamic_fresh = [
                index
                for index in dynamic_indices
                if dynamic.lineage[index].stable_evidence_uid not in consumed
            ]
            context_fresh = [
                index
                for index in context_groups.get(key, [])
                if context.lineage[index].stable_evidence_uid not in consumed
            ]
            summary_fresh = (
                [
                    index
                    for index in summary_groups.get(key, [])
                    if summary is not None
                    and summary.lineage[index].stable_evidence_uid not in consumed
                ]
                if summary is not None
                else []
            )
            if not dynamic_fresh and not context_fresh and not summary_fresh:
                continue
            dynamic_step = select_aligned_evidence(dynamic, dynamic_fresh)
            context_step = select_aligned_evidence(context, context_fresh)
            summary_step = (
                select_aligned_evidence(summary, summary_fresh)
                if summary is not None
                else None
            )
            current, item = self._step(
                current,
                dynamic_step,
                context_step,
                summary_step,
                ordinal_index=key,
                duplicate_count=duplicate_count,
            )
            diagnostics.append(item)
        return current, tuple(diagnostics)

    def forward(
        self,
        batch: CooperativeBatch | TrajectoryBatch,
        evidence: AgentEvidenceSet | TrajectoryEvidenceSet,
        descriptors: tuple[LedgerSampleDescriptor, ...],
        prior: WorldLedgerBatchState | None = None,
    ) -> tuple[WorldLedgerBatchState, tuple[WorldLedgerStepDiagnostics, ...]]:
        if len({descriptor.sequence_uid for descriptor in descriptors}) != len(descriptors):
            raise ContractValidationError("One M2C batch contains duplicate sequence state")
        prior_by_sequence = (
            {state.sequence_uid: state for state in prior.states}
            if prior is not None
            else {}
        )
        if prior is not None and prior.interface_version != WORLD_LEDGER_INTERFACE_VERSION:
            raise ContractValidationError("Prior world-ledger batch version mismatch")
        if isinstance(batch, CooperativeBatch) and isinstance(evidence, AgentEvidenceSet):
            aligned: AlignedPhysicalEvidence | AlignedTrajectoryEvidence = (
                align_physical_evidence(batch, evidence, descriptors)
            )
            summaries: tuple[AlignedEvidenceSet | None, ...] = (None,) * len(descriptors)
        elif isinstance(batch, TrajectoryBatch) and isinstance(
            evidence, TrajectoryEvidenceSet
        ):
            aligned = align_trajectory_evidence(batch, evidence, descriptors)
            summaries = tuple(aligned.scene_summary)
        else:
            raise ContractValidationError("M2C batch and composed-evidence roots disagree")
        states: list[WorldLedgerState] = []
        all_diagnostics: list[WorldLedgerStepDiagnostics] = []
        for index, descriptor in enumerate(descriptors):
            state, diagnostics = self.update_aligned(
                descriptor,
                aligned.dynamic[index],
                aligned.context[index],
                summary=summaries[index],
                prior=prior_by_sequence.get(descriptor.sequence_uid),
            )
            states.append(state)
            all_diagnostics.extend(diagnostics)
        return (
            WorldLedgerBatchState(
                interface_version=WORLD_LEDGER_INTERFACE_VERSION,
                states=tuple(states),
            ),
            tuple(all_diagnostics),
        )


__all__ = ["PersistentWorldLedger"]
