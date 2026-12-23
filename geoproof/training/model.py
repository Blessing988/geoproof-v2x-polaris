"""Complete dataset-independent M2A -> M2B -> M2C -> M2D training graph."""

from __future__ import annotations

from collections.abc import Mapping
import math

import torch
from torch import nn

from geoproof.composed_evidence.encoder import LocalComposedEvidenceEncoder
from geoproof.composed_evidence.types import (
    AgentEvidenceSet,
    CandidateRoutingStrategyCode,
    TrajectoryEvidenceSet,
)
from geoproof.exceptions import ContractValidationError
from geoproof.model_input.types import CooperativeBatch, GeoProofBatch, TrajectoryBatch
from geoproof.model_input.validation import validated_inference_view
from geoproof.neural.encoder import LocalEvidenceEncoders
from geoproof.neural.types import EvidenceModalityCode
from geoproof.task_heads.heads import WorldStateTaskHeads
from geoproof.task_heads.matching import (
    match_detection_supervision,
    match_semantic_supervision,
)
from geoproof.task_heads.types import (
    ForecastQuery,
    HistoryOnlyTrajectoryInput,
    TaskSupervision,
    TrainingMaskCode,
    WorldTaskHeadOutput,
)
from geoproof.task_heads.validation import (
    validate_task_head_output,
    validate_task_supervision,
)
from geoproof.training.masking import build_training_mask
from geoproof.training.forensics import training_step_forensics
from geoproof.training.objectives.registry import ObjectiveRegistry
from geoproof.training.precision import general_autocast
from geoproof.training.types import (
    TRAINING_INTERFACE_VERSION,
    ObjectiveContext,
    OrdinalCrossCallMonotoneProof,
    SyntheticInterventionRecord,
    TemporalTransitionDescriptor,
    TrainingMaskUnit,
    TrainingStepResult,
    TransitionTimingBasis,
    WorldTrainingView,
)
from geoproof.world_ledger.alignment import (
    align_physical_evidence,
    align_trajectory_evidence,
)
from geoproof.world_ledger.ledger import PersistentWorldLedger
from geoproof.world_ledger.types import (
    WORLD_LEDGER_INTERFACE_VERSION,
    AlignedEvidenceSet,
    EvidenceLineageRecord,
    LedgerSampleDescriptor,
    LeafSourceLineage,
    WorldLedgerBatchState,
    WorldLedgerState,
)


class GeoProofFoundationModel(nn.Module):
    """End-to-end trainable perception/world model with separate target sidecars."""

    def __init__(
        self,
        local_encoders: LocalEvidenceEncoders,
        evidence_composer: LocalComposedEvidenceEncoder,
        world_ledger: PersistentWorldLedger,
        task_heads: WorldStateTaskHeads,
        objectives: ObjectiveRegistry,
    ) -> None:
        super().__init__()
        if (
            "cross_modal_local_consistency" in objectives.declarations
            and evidence_composer.config.routing_strategy
            not in {
                CandidateRoutingStrategyCode.GEOMETRY_GATED,
                CandidateRoutingStrategyCode.GEOMETRY_GATED_TOPK_AUGMENTED,
            }
        ):
            raise ContractValidationError(
                "Cross-modal training requires geometry-gated M2B routing"
            )
        self.local_encoders = local_encoders
        self.evidence_composer = evidence_composer
        self.world_ledger = world_ledger
        self.task_heads = task_heads
        self.objectives = objectives
        self._training_forensics_enabled = False

    def enable_training_forensics(self, enabled: bool = True) -> None:
        """Opt in to detached training diagnostics without changing the graph."""

        self._training_forensics_enabled = enabled
        for objective_id in (
            "masked_evidence_reconstruction",
            "world_state_denoising",
        ):
            objective = self.objectives.objectives[objective_id]
            enable = getattr(objective, "enable_diagnostics", None)
            if not callable(enable):
                raise ContractValidationError(
                    f"Training-forensics objective {objective_id!r} lacks telemetry"
                )
            enable(enabled)

    @staticmethod
    def _canonical_inference_batch(
        batch: CooperativeBatch | HistoryOnlyTrajectoryInput | TrajectoryBatch,
    ) -> GeoProofBatch:
        if isinstance(batch, HistoryOnlyTrajectoryInput):
            return batch.batch
        if isinstance(batch, TrajectoryBatch):
            raise ContractValidationError(
                "Raw TrajectoryBatch is forbidden at the production model boundary; "
                "supply an explicit history-only trajectory input"
            )
        return batch

    @staticmethod
    def _device(batch: GeoProofBatch) -> torch.device:
        if isinstance(batch, CooperativeBatch):
            return batch.temporal.valid.device
        return batch.trajectories.xy.device

    @staticmethod
    def _prior_by_sequence(
        prior: WorldLedgerBatchState | None,
    ) -> dict[str, WorldLedgerState]:
        if prior is None:
            return {}
        if prior.interface_version != WORLD_LEDGER_INTERFACE_VERSION:
            raise ContractValidationError("Prior world-ledger version mismatch")
        result = {state.sequence_uid: state for state in prior.states}
        if len(result) != len(prior.states):
            raise ContractValidationError(
                "Prior world-ledger batch contains duplicate sequence states"
            )
        return result

    @staticmethod
    def _ordinal_proof_by_sequence(
        descriptors: tuple[LedgerSampleDescriptor, ...],
        prior_by_sequence: Mapping[str, WorldLedgerState],
        proofs: tuple[OrdinalCrossCallMonotoneProof, ...],
    ) -> dict[str, OrdinalCrossCallMonotoneProof]:
        if not isinstance(proofs, tuple):
            raise ContractValidationError(
                "Ordinal cross-call proofs must be an immutable tuple"
            )
        descriptors_by_sample = {
            descriptor.sample_uid: descriptor for descriptor in descriptors
        }
        if len(descriptors_by_sample) != len(descriptors):
            raise ContractValidationError(
                "Ledger descriptors contain duplicate current sample identities"
            )
        result: dict[str, OrdinalCrossCallMonotoneProof] = {}
        for proof in proofs:
            if not isinstance(proof, OrdinalCrossCallMonotoneProof):
                raise ContractValidationError(
                    "Ordinal cross-call proof has an invalid typed envelope"
                )
            descriptor = descriptors_by_sample.get(proof.sample_uid)
            if descriptor is None:
                raise ContractValidationError(
                    "Ordinal cross-call proof names a foreign current sample"
                )
            if (
                proof.dataset_id,
                proof.split,
                proof.native_sequence_uid,
            ) != (
                descriptor.dataset_id,
                descriptor.split,
                descriptor.sequence_uid,
            ):
                raise ContractValidationError(
                    "Ordinal cross-call proof native provenance differs"
                )
            prior = prior_by_sequence.get(descriptor.sequence_uid)
            if prior is None:
                raise ContractValidationError(
                    "Ordinal cross-call proof lacks its exact prior ledger state"
                )
            if proof.prior_state_step_index != prior.step_index:
                raise ContractValidationError(
                    "Ordinal cross-call proof prior state step differs"
                )
            if descriptor.sequence_uid in result:
                raise ContractValidationError(
                    "Ordinal cross-call proofs duplicate one current sequence"
                )
            result[descriptor.sequence_uid] = proof
        return result

    @staticmethod
    def _leaf_source_identity(leaf: LeafSourceLineage) -> tuple[object, ...]:
        """Return the immutable native observation identity of one M2A leaf.

        M2B may legitimately regroup the same native leaves after an optimizer
        update or when a rolling window changes its surrounding support.  Those
        learned composition identities are not new source observations and must
        not be mistaken for delayed data at the persistent-world boundary.

        A native vector map is an immutable artifact, not a frame-time
        observation.  Model Input repeats its features under each rolling
        window's root, provenance table, and timestamp.  Once that exact raw
        map artifact/source has been observed, any later feature selection from
        it is source replay.  The nonempty artifact/source requirement keeps
        unproven or dynamic context on the strict observation-identity path.
        """

        if (
            leaf.upstream_set_name == "map"
            and leaf.modality_code == int(EvidenceModalityCode.MAP)
            and leaf.agent_id is None
            and leaf.sensor_id is None
            and leaf.native_state is None
            and leaf.raw_artifacts
            and leaf.source_ids
        ):
            return (
                "immutable-static-map-artifact-v1",
                leaf.upstream_set_name,
                leaf.modality_code,
                leaf.dataset_id,
                leaf.split,
                leaf.raw_artifacts,
                leaf.source_ids,
            )
        return (
            "native-timed-observation-v1",
            leaf.canonical_source_uid,
            leaf.canonical_root_uid,
            leaf.modality_code,
            leaf.canonical_uid,
            leaf.dataset_id,
            leaf.split,
            leaf.time_identity,
            None if leaf.time_seconds is None else float(leaf.time_seconds).hex(),
            leaf.agent_id,
            leaf.sensor_id,
            leaf.native_state,
            leaf.raw_artifacts,
            leaf.source_ids,
        )

    @classmethod
    def _lineage_has_fresh_source(
        cls,
        lineage: EvidenceLineageRecord,
        *,
        consumed_evidence_uids: set[str],
        consumed_leaf_source_identities: set[tuple[object, ...]],
    ) -> bool:
        if lineage.stable_evidence_uid in consumed_evidence_uids:
            return False
        if not lineage.leaf_sources:
            # Fail closed for controlled or legacy evidence that has no typed
            # native-leaf provenance from which source replay can be proven.
            return True
        return any(
            cls._leaf_source_identity(leaf)
            not in consumed_leaf_source_identities
            for leaf in lineage.leaf_sources
        )

    @staticmethod
    def _assert_temporal_prior_boundary(
        prior: WorldLedgerState | None,
        dynamic: AlignedEvidenceSet,
        context: AlignedEvidenceSet,
        summary: AlignedEvidenceSet | None,
        proof: OrdinalCrossCallMonotoneProof | None,
    ) -> None:
        """Reject regressing current time and future/ambiguous state-in."""

        groups: dict[int, dict[str, object]] = {}
        consumed = (
            set(prior.consumed_evidence_uids) if prior is not None else set()
        )
        consumed_leaf_sources = (
            {
                GeoProofFoundationModel._leaf_source_identity(leaf)
                for lineage in prior.support_graph.evidence_lineage
                for leaf in lineage.leaf_sources
            }
            if prior is not None
            else set()
        )
        for role, evidence in (("dynamic", dynamic), ("context", context)):
            for index in range(evidence.evidence_count):
                key = int(evidence.source_time_index[index].item())
                group = groups.setdefault(
                    key, {"dynamic": [], "context": [], "fresh": False}
                )
                group["fresh"] = bool(group["fresh"]) or (
                    GeoProofFoundationModel._lineage_has_fresh_source(
                        evidence.lineage[index],
                        consumed_evidence_uids=consumed,
                        consumed_leaf_source_identities=consumed_leaf_sources,
                    )
                )
                if bool(evidence.ledger_time_valid[index].item()):
                    values = group[role]
                    assert isinstance(values, list)
                    values.append(
                        float(evidence.ledger_time_seconds[index].item())
                    )
        if summary is not None:
            for index in range(summary.evidence_count):
                key = int(summary.source_time_index[index].item())
                group = groups.setdefault(
                    key, {"dynamic": [], "context": [], "fresh": False}
                )
                group["fresh"] = bool(group["fresh"]) or (
                    GeoProofFoundationModel._lineage_has_fresh_source(
                        summary.lineage[index],
                        consumed_evidence_uids=consumed,
                        consumed_leaf_source_identities=consumed_leaf_sources,
                    )
                )
        nonnegative = sorted(key for key in groups if key >= 0)
        fallback = nonnegative[-1] if nonnegative else 0
        if -1 in groups:
            fallback_group = groups.setdefault(
                fallback, {"dynamic": [], "context": [], "fresh": False}
            )
            for role in ("dynamic", "context"):
                fallback_values = fallback_group[role]
                source_values = groups[-1][role]
                assert isinstance(fallback_values, list)
                assert isinstance(source_values, list)
                fallback_values.extend(source_values)
            fallback_group["fresh"] = bool(fallback_group["fresh"]) or bool(
                groups[-1]["fresh"]
            )
            del groups[-1]

        has_fresh_source = any(bool(group["fresh"]) for group in groups.values())
        reference_times: list[float] = []
        fresh_reference_times: list[float] = []
        missing_precise_time = False
        for key in sorted(groups):
            dynamic_values = groups[key]["dynamic"]
            context_values = groups[key]["context"]
            assert isinstance(dynamic_values, list)
            assert isinstance(context_values, list)
            values = dynamic_values or context_values
            if not values:
                if (
                    prior is not None
                    and proof is None
                    and bool(groups[key]["fresh"])
                ):
                    raise ContractValidationError(
                        "Prior recurrence has an ordinal-only fresh update without a "
                        "versioned cross-call monotone-time proof"
                    )
                missing_precise_time = True
                continue
            if any(not math.isfinite(value) for value in values):
                raise ContractValidationError(
                    "Prior recurrence has a non-finite reference timestamp"
                )
            if max(values) - min(values) > 1.0e-9:
                raise ContractValidationError(
                    "Prior recurrence update has incompatible reference timestamps"
                )
            reference_times.append(values[0])
            if bool(groups[key]["fresh"]):
                fresh_reference_times.append(values[0])
        if any(
            right + 1.0e-9 < left
            for left, right in zip(reference_times, reference_times[1:])
        ):
            raise ContractValidationError(
                "Incoming ledger reference time regresses within the current batch"
            )
        if prior is None:
            if reference_times and missing_precise_time:
                raise ContractValidationError(
                    "Incoming ledger batch mixes precise and ordinal-only time groups"
                )
            # A wholly ordinal initial window remains valid.  Cross-call
            # ordinal recurrence is authorized only by the typed proof below.
            return
        if reference_times and missing_precise_time:
            raise ContractValidationError(
                "Incoming ledger batch mixes precise and ordinal-only time groups"
            )
        if not reference_times:
            if missing_precise_time and proof is not None:
                # The typed proof establishes only strict native ordinal order.
                # It never fabricates a duration or SI timestamp.
                return
            raise ContractValidationError(
                "Prior recurrence has no authoritative current reference time"
            )
        if not prior.latest_time_valid:
            raise ContractValidationError(
                "Prior recurrence cannot prove temporal order from an ordinal-only prior"
            )
        if (
            reference_times[-1] + 1.0e-9 < prior.latest_time_seconds
            and (has_fresh_source or proof is None)
        ):
            raise ContractValidationError(
                "Incoming ledger reference time precedes the supplied prior state"
            )
        # A deterministic masked partial view can contain only stable evidence
        # UIDs that the exact prior already consumed.  Its surviving frame time
        # may therefore trail the prior's latest fresh update even though the
        # enclosing profile-scoped stream cursor is strictly consecutive.  The
        # ledger's replay boundary skips such duplicate-only groups and returns
        # the prior state unchanged.  Authorize that no-op only with the typed
        # cross-call proof above; any fresh source remains subject to the strict
        # delayed-evidence rejection below.
        if any(
            value + 1.0e-9 < prior.latest_time_seconds
            for value in fresh_reference_times
        ):
            raise ContractValidationError(
                "Fresh incoming evidence precedes the supplied prior state; a delayed-"
                "evidence policy is not authorized"
            )

    @staticmethod
    def _temporal_transition_descriptors(
        current: WorldLedgerBatchState,
        previous: WorldLedgerBatchState | None,
    ) -> tuple[TemporalTransitionDescriptor, ...]:
        if previous is None:
            return ()
        prior_by_sequence = {
            state.sequence_uid: state for state in previous.states
        }
        descriptors: list[TemporalTransitionDescriptor] = []
        for state in current.states:
            prior = prior_by_sequence.get(state.sequence_uid)
            if prior is None:
                continue
            if state.latest_time_valid and prior.latest_time_valid:
                delta_seconds = state.latest_time_seconds - prior.latest_time_seconds
                if delta_seconds > 0.0:
                    descriptors.append(
                        TemporalTransitionDescriptor(
                            sequence_uid=state.sequence_uid,
                            timing_basis=TransitionTimingBasis.PRECISE_SECONDS,
                            delta_seconds=delta_seconds,
                        )
                    )
                # Authoritative precise time that is non-increasing is invalid
                # for this future-observation objective.  Never relabel it as
                # an ordinal transition merely to obtain a usable target.
                continue
            # A ledger update index is an ordinal transition only.  It is not
            # assigned an inferred duration when source seconds are unavailable.
            delta_steps = state.step_index - prior.step_index
            if delta_steps > 0:
                descriptors.append(
                    TemporalTransitionDescriptor(
                        sequence_uid=state.sequence_uid,
                        timing_basis=TransitionTimingBasis.ORDINAL_STEPS,
                        delta_steps=delta_steps,
                    )
                )
        return tuple(descriptors)

    def _run_aligned(
        self,
        descriptors: tuple[LedgerSampleDescriptor, ...],
        dynamic: tuple[AlignedEvidenceSet, ...],
        context: tuple[AlignedEvidenceSet, ...],
        summary: tuple[AlignedEvidenceSet | None, ...],
        *,
        prior: WorldLedgerBatchState | None,
        ordinal_cross_call_proofs: tuple[
            OrdinalCrossCallMonotoneProof, ...
        ] = (),
    ) -> WorldLedgerBatchState:
        if not (
            len(descriptors) == len(dynamic) == len(context) == len(summary)
        ):
            raise ContractValidationError("Aligned training view sample counts disagree")
        sequence_uids = tuple(descriptor.sequence_uid for descriptor in descriptors)
        if len(set(sequence_uids)) != len(sequence_uids):
            raise ContractValidationError(
                "A GeoProof batch may contain at most one world state per sequence"
            )
        prior_by_sequence = self._prior_by_sequence(prior)
        proof_by_sequence = self._ordinal_proof_by_sequence(
            descriptors, prior_by_sequence, ordinal_cross_call_proofs
        )
        states: list[WorldLedgerState] = []
        for sample, descriptor in enumerate(descriptors):
            sample_prior = prior_by_sequence.get(descriptor.sequence_uid)
            self._assert_temporal_prior_boundary(
                sample_prior,
                dynamic[sample],
                context[sample],
                summary[sample],
                proof_by_sequence.get(descriptor.sequence_uid),
            )
            state, _ = self.world_ledger.update_aligned(
                descriptor,
                dynamic[sample],
                context[sample],
                summary=summary[sample],
                prior=sample_prior,
            )
            states.append(state)
        return WorldLedgerBatchState(
            interface_version=WORLD_LEDGER_INTERFACE_VERSION,
            states=tuple(states),
        )

    def _encode_and_align(
        self,
        batch: GeoProofBatch,
        descriptors: tuple[LedgerSampleDescriptor, ...],
    ) -> tuple[
        tuple[AlignedEvidenceSet, ...],
        tuple[AlignedEvidenceSet, ...],
        tuple[AlignedEvidenceSet | None, ...],
        AgentEvidenceSet | TrajectoryEvidenceSet,
    ]:
        inference_batch = validated_inference_view(batch)
        local = self.local_encoders(inference_batch)
        composed = self.evidence_composer(inference_batch, local)
        if isinstance(inference_batch, CooperativeBatch) and isinstance(
            composed, AgentEvidenceSet
        ):
            aligned = align_physical_evidence(
                inference_batch, composed, descriptors
            )
            return (
                aligned.dynamic,
                aligned.context,
                (None,) * len(descriptors),
                composed,
            )
        if isinstance(inference_batch, TrajectoryBatch) and isinstance(
            composed, TrajectoryEvidenceSet
        ):
            aligned = align_trajectory_evidence(
                inference_batch, composed, descriptors
            )
            return (
                aligned.dynamic,
                aligned.context,
                tuple(aligned.scene_summary),
                composed,
            )
        raise ContractValidationError("Typed model batch and composed evidence disagree")

    def infer(
        self,
        batch: CooperativeBatch | HistoryOnlyTrajectoryInput,
        descriptors: tuple[LedgerSampleDescriptor, ...],
        forecast_query: ForecastQuery,
        *,
        prior: WorldLedgerBatchState | None = None,
        ordinal_cross_call_proofs: tuple[
            OrdinalCrossCallMonotoneProof, ...
        ] = (),
        bf16: bool = False,
    ) -> tuple[WorldLedgerBatchState, WorldTaskHeadOutput, WorldTrainingView]:
        """Target-free production graph used by both inference and training."""

        canonical_batch = self._canonical_inference_batch(batch)
        if (
            tuple(descriptor.sample_uid for descriptor in descriptors)
            != canonical_batch.identity.sample_uids
        ):
            raise ContractValidationError("Ledger descriptors and inference batch disagree")
        device = self._device(canonical_batch)
        with general_autocast(device, enabled=bf16):
            dynamic, context, summary, composed = self._encode_and_align(
                canonical_batch, descriptors
            )
            world = self._run_aligned(
                descriptors,
                dynamic,
                context,
                summary,
                prior=prior,
                ordinal_cross_call_proofs=ordinal_cross_call_proofs,
            )
            predictions = self.task_heads(world, forecast_query)
        validate_task_head_output(predictions, self.task_heads.config)
        return (
            world,
            predictions,
            WorldTrainingView(
                dynamic=dynamic,
                context=context,
                summary=summary,
                world=world,
                composed_evidence=composed,
            ),
        )

    def forward(
        self,
        batch: CooperativeBatch | HistoryOnlyTrajectoryInput,
        descriptors: tuple[LedgerSampleDescriptor, ...],
        supervision: TaskSupervision,
        forecast_query: ForecastQuery,
        *,
        prior: WorldLedgerBatchState | None = None,
        ordinal_cross_call_proofs: tuple[
            OrdinalCrossCallMonotoneProof, ...
        ] = (),
        mask_unit: TrainingMaskUnit = TrainingMaskUnit.EVIDENCE_TOKEN,
        mask_fraction: float = 0.25,
        deterministic_seed: int = 2026,
        bf16: bool = False,
    ) -> TrainingStepResult:
        validate_task_supervision(
            supervision,
            canonical_class_count=self.task_heads.config.canonical_class_count,
        )
        canonical_batch = self._canonical_inference_batch(batch)
        if supervision.sample_uids != canonical_batch.identity.sample_uids:
            raise ContractValidationError("Supervision and inference sample identities differ")
        full_world, predictions, full_view = self.infer(
            batch,
            descriptors,
            forecast_query,
            prior=prior,
            ordinal_cross_call_proofs=ordinal_cross_call_proofs,
            bf16=bf16,
        )

        needs_partial = any(
            bool(
                (
                    values
                    == int(TrainingMaskCode.MASKED_FOR_PRETRAINING)
                ).any().item()
            )
            for values in supervision.training_mask.values()
        )
        partial_view: WorldTrainingView | None = None
        mask_records = ()
        if needs_partial:
            masked = build_training_mask(
                full_view.dynamic,
                full_view.context,
                full_view.summary,
                unit=mask_unit,
                fraction=mask_fraction,
                deterministic_seed=deterministic_seed,
            )
            device = self._device(canonical_batch)
            with general_autocast(device, enabled=bf16):
                partial_world = self._run_aligned(
                    descriptors,
                    masked.dynamic,
                    masked.context,
                    masked.summary,
                    prior=prior,
                    ordinal_cross_call_proofs=ordinal_cross_call_proofs,
                )
            partial_view = WorldTrainingView(
                dynamic=masked.dynamic,
                context=masked.context,
                summary=masked.summary,
                world=partial_world,
            )
            mask_records = masked.records

        detection_matches = (
            match_detection_supervision(predictions, supervision.detection)
            if supervision.detection is not None
            else None
        )
        semantic_matches = (
            match_semantic_supervision(predictions, supervision.semantic)
            if supervision.detection is None and supervision.semantic is not None
            else detection_matches
        )
        interventions = tuple(
            SyntheticInterventionRecord(
                sequence_uid=state.sequence_uid,
                intervention_type="deterministic_embedding_denoising",
                target_uid="all_valid_world_hypotheses",
                magnitude=0.05,
                deterministic_seed=deterministic_seed,
            )
            for state in full_world.states
        )
        objective_context = ObjectiveContext(
            full_view=full_view,
            partial_view=partial_view,
            previous_world=prior,
            predictions=predictions,
            supervision=supervision,
            detection_matches=detection_matches,
            semantic_matches=semantic_matches,
            mask_records=mask_records,
            interventions=interventions,
            temporal_transitions=self._temporal_transition_descriptors(
                full_world, prior
            ),
        )
        results = self.objectives(objective_context)
        weighted = {
            objective_id: result.normalized_loss
            * self.objectives.declarations[objective_id].default_weight
            for objective_id, result in results.items()
        }
        total = predictions.center_xyz.sum().to(torch.float32) * 0.0
        for value in weighted.values():
            total = total + value.to(torch.float32)
        training_forensics: Mapping[str, object] | None = None
        if self._training_forensics_enabled:
            objective_diagnostics: dict[str, object] = {}
            for objective_id in (
                "learned_uncertainty_nll",
                "masked_evidence_reconstruction",
                "world_state_denoising",
            ):
                objective = self.objectives.objectives[objective_id]
                diagnostics = getattr(objective, "last_diagnostics", None)
                if not isinstance(diagnostics, Mapping):
                    raise ContractValidationError(
                        f"Training-forensics objective {objective_id!r} lacks evidence"
                    )
                objective_diagnostics[objective_id] = dict(diagnostics)
            training_forensics = training_step_forensics(
                objective_context,
                results,
                objective_diagnostics=objective_diagnostics,
            )
        return TrainingStepResult(
            interface_version=TRAINING_INTERFACE_VERSION,
            full_world=full_world,
            partial_world=None if partial_view is None else partial_view.world,
            predictions=predictions,
            objective_results=results,
            weighted_losses=weighted,
            total_loss=total,
            mask_records=mask_records,
            interventions=interventions,
            dynamic_evidence_count=sum(
                evidence.evidence_count for evidence in full_view.dynamic
            ),
            training_forensics=training_forensics,
        )

    @staticmethod
    def _count(module: nn.Module) -> dict[str, int]:
        return {
            "parameters": sum(parameter.numel() for parameter in module.parameters()),
            "trainable_parameters": sum(
                parameter.numel()
                for parameter in module.parameters()
                if parameter.requires_grad
            ),
        }

    def parameter_accounting(self) -> Mapping[str, object]:
        return {
            "m2a": self.local_encoders.parameter_accounting(),
            "m2b": self.evidence_composer.parameter_accounting(),
            "m2c": self.world_ledger.parameter_accounting(),
            "task_heads": self.task_heads.parameter_accounting(),
            "objectives": self.objectives.parameter_accounting(),
            "complete_model": self._count(self),
        }


__all__ = ["GeoProofFoundationModel"]
