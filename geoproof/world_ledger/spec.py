"""Machine-readable Milestone 2C interface and snapshot specifications."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from typing import Any

from geoproof.model_input.types import (
    MODEL_INPUT_VERSION_V1_0_1,
    MODEL_INPUT_VERSION_V1_0_2,
    MODEL_INPUT_VERSION_V1_1_0,
)
from geoproof.world_ledger.types import (
    DEFAULT_HYPOTHESIS_CAPACITY,
    DEFAULT_WORLD_EMBEDDING_DIM,
    DEFAULT_WORLD_SEMANTIC_DIM,
    DEFAULT_WORLD_SLOT_CAPACITY,
    WORLD_LEDGER_GENERATION_SAFE_INTERFACE_VERSION,
    WORLD_LEDGER_GENERATION_SAFE_SNAPSHOT_VERSION,
    WORLD_LEDGER_INTERFACE_VERSION,
    WORLD_LEDGER_LEGACY_INTERFACE_VERSION,
    WORLD_LEDGER_LEGACY_SNAPSHOT_VERSION,
    WORLD_LEDGER_SNAPSHOT_VERSION,
    AssignmentRouteCode,
    CandidateRelationCode,
    CandidateStrategyCode,
    ConflictStateCode,
    ContextKindCode,
    EvidenceOriginCode,
    HypothesisLifecycleCode,
    LedgerFrameSource,
    MotionOriginCode,
    MotionTimeBasisCode,
    UpdateEventCode,
    WorldGeometryKindCode,
    WorldUncertaintyKindCode,
)


WORLD_LEDGER_SCHEMA_ID = "urn:geoproof-v2x:world-ledger:0.1.0"
WORLD_LEDGER_SNAPSHOT_SCHEMA_ID = "urn:geoproof-v2x:world-ledger-snapshot:0.1.0"
WORLD_LEDGER_GENERATION_SAFE_SCHEMA_ID = (
    "urn:geoproof-v2x:world-ledger:0.1.1"
)
WORLD_LEDGER_GENERATION_SAFE_SNAPSHOT_SCHEMA_ID = (
    "urn:geoproof-v2x:world-ledger-snapshot:0.1.1"
)
WORLD_LEDGER_SOURCE_GROUPED_SCHEMA_ID = (
    "urn:geoproof-v2x:world-ledger:0.1.2"
)
WORLD_LEDGER_SOURCE_GROUPED_SNAPSHOT_SCHEMA_ID = (
    "urn:geoproof-v2x:world-ledger-snapshot:0.1.2"
)


def _codes(enum: type) -> dict[str, Any]:
    return {item.name.lower(): item.value for item in enum}


def world_ledger_spec() -> dict[str, Any]:
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": WORLD_LEDGER_SCHEMA_ID,
        "title": "GeoProof-V2X World Ledger Interface v0.1.0",
        "type": "object",
        "interface_version": WORLD_LEDGER_LEGACY_INTERFACE_VERSION,
        "requires": {
            "dataset_contract_version": "1.5",
            "model_input_interface_version": "1.0.1",
            "evidence_token_interface_version": "0.1.1",
            "composed_evidence_interface_version": "0.1.0",
            "canonical_ledger_sample_descriptor": True,
        },
        "defaults": {
            "M": DEFAULT_WORLD_SLOT_CAPACITY,
            "K_h": DEFAULT_HYPOTHESIS_CAPACITY,
            "D_w": DEFAULT_WORLD_EMBEDDING_DIM,
            "semantic_dim": DEFAULT_WORLD_SEMANTIC_DIM,
            "slot_capacity_study": [128, 256, 512],
            "hypothesis_capacity_study": [1, 3, 5],
            "candidate_strategy": CandidateStrategyCode.TYPED_SPARSE.name,
            "sinkhorn_iterations": 64,
            "sinkhorn_temperature": 0.2,
            "association_normalization_dtype": "float32",
        },
        "codes": {
            "ledger_frame_source": _codes(LedgerFrameSource),
            "evidence_origin": _codes(EvidenceOriginCode),
            "geometry_kind": _codes(WorldGeometryKindCode),
            "uncertainty_kind": _codes(WorldUncertaintyKindCode),
            "candidate_relation": _codes(CandidateRelationCode),
            "assignment_route": _codes(AssignmentRouteCode),
            "candidate_strategy": _codes(CandidateStrategyCode),
            "lifecycle": _codes(HypothesisLifecycleCode),
            "conflict_state": _codes(ConflictStateCode),
            "motion_origin": _codes(MotionOriginCode),
            "motion_time_basis": _codes(MotionTimeBasisCode),
            "context_kind": _codes(ContextKindCode),
            "update_event": _codes(UpdateEventCode),
        },
        "interfaces": {
            "LedgerSampleDescriptor": {
                "identity": ["sample_uid", "sequence_uid", "dataset_id", "split"],
                "frame": [
                    "ledger_frame_id",
                    "ledger_frame_source",
                    "ledger_frame_valid",
                    "frame_derivation",
                    "transforms",
                ],
                "transform_lineage": [
                    "scene_uid",
                    "time_index",
                    "source_frame_id",
                    "canonical_source_frame_id",
                    "target_frame_id",
                    "transform_4x4",
                    "covariance_6x6",
                    "covariance_known",
                    "edge_ids",
                    "derivation",
                ],
            },
            "AlignedEvidenceSet": {
                "learned": ["embeddings", "semantic", "evidence_strength"],
                "time": [
                    "source_time_kind",
                    "source_time_index",
                    "source_time_seconds",
                    "ledger_time_seconds",
                    "signed_time_offset_seconds",
                    "precise_offset_valid",
                    "evidence_age_steps",
                ],
                "geometry": ["original_geometry", "ledger_geometry", "transform_valid"],
                "uncertainty": [
                    "source_physical_known",
                    "original_source_parameters",
                    "ledger_source_parameters",
                    "original_learned_parameters",
                    "ledger_learned_parameters",
                    "alignment_covariance",
                    "alignment_covariance_known",
                ],
                "lineage": "one exact EvidenceLineageRecord per aligned M2B token",
            },
            "CandidateGraph": {
                "storage": "CSR evidence rows to persistent-hypothesis identities",
                "inputs": ["typed geometry", "time", "uncertainty", "modality/type"],
                "diagnostics": [
                    "candidate_relation",
                    "deterministic_cost",
                    "geometry_distance",
                    "time_delta_seconds",
                ],
            },
            "AssociationResult": {
                "transport": "rectangular unbalanced FP32 Sinkhorn",
                "slack": ["new_birth", "unmatched_dustbin"],
                "column_behavior": "existing-hypothesis mass <= 1; slack unbounded",
                "diagnostics": [
                    "learned_logit",
                    "assignment_weight",
                    "selected_route",
                    "candidate_construction_latency",
                    "association_scoring_latency",
                    "sinkhorn_assignment_latency",
                ],
            },
            "WorldLedgerState": {
                "shape": {
                    "slot_valid": ["M"],
                    "hypothesis_valid": ["M", "K_h"],
                    "embeddings": ["M", "K_h", "D_w"],
                    "geometry.parameters": ["M", "K_h", "16"],
                    "model_uncertainty_parameters": ["M", "K_h", "12"],
                    "model_covariance": ["M", "K_h", "3", "3"],
                    "motion": ["M", "K_h", "3"],
                },
                "identity": [
                    "sequence_uid",
                    "ledger_frame_id",
                    "slot_uid_table",
                    "hypothesis_uid_table",
                ],
                "belief": [
                    "belief_logits",
                    "semantic",
                    "geometry",
                    "uncertainty_kind",
                    "motion",
                    "lifecycle",
                    "conflict_state",
                ],
                "structural_support": [
                    "support_count",
                    "supporting_agent_count",
                    "supporting_modality_mask",
                    "temporal_support_span_seconds",
                    "support_graph",
                ],
                "persistence": [
                    "last_update_time_seconds",
                    "last_update_step",
                    "age_steps",
                    "consumed_evidence_uids",
                ],
                "context": "typed WorldContextMemory separate from dynamic entity slots",
            },
        },
        "normative_rules": {
            "frame": "No public ledger without an exact stable canonical-derived frame route; receiver designation is not a persistent frame.",
            "untransformable_evidence": "Evidence lacking a valid ledger transform retains its exact original geometry/frame and lineage, exposes transform_valid=false plus NONMETRIC_UNRESOLVED ledger geometry, and is eligible only for unmatched_dustbin, never public birth.",
            "identity": "Array position is storage only; world identities are sequence-qualified stable strings.",
            "association_inputs": "Physical association uses aligned M2B embeddings/geometry/time/type/uncertainty/source descriptors, never annotation object or track identities.",
            "trajectory_exception": "Published TFD native track identity is allowed only for the trajectory_native route and hard-constrains continuation away from different published track identities.",
            "birth": "Every public birth has at least one authoritative M2B support edge; learned empty queries cannot become entities.",
            "conflict": "Incompatible evidence splits, births separately, or remains unresolved; it is not blindly averaged.",
            "uncertainty": "Learned model uncertainty and source physical covariance remain non-interchangeable; unknown physical covariance remains unknown.",
            "camera": "Camera evidence remains frustum/ray typed until metric evidence supports a Cartesian belief.",
            "deduplication": "Stable canonical evidence identity prevents overlapping-window double counting.",
            "context": "Map and signal evidence never occupies ordinary dynamic entity slots.",
            "overflow": "Slot or hypothesis overflow fails closed; v0.1 has no approved non-strict discard policy.",
            "terminology": "belief_logit, existence score, and assignment weight are uncalibrated model quantities.",
            "device": "Portable PyTorch only; association uses native-device FP32 normalization, 3x3 covariance validation uses the equivalent symmetric Sylvester criterion, and covariance rotation uses analytic 2x2/3x3 Cholesky scalar tensor operations without backend host-fallback or CUDA-only APIs.",
            "scope": "No task head, task training, VLM, language claim, or verifier is part of v0.1.0.",
        },
    }


def world_ledger_generation_safe_spec() -> dict[str, Any]:
    """Return the additive v0.1.1 generation-safe lifecycle contract.

    The closed v0.1.0 payload remains the source template so every unchanged
    scientific default and upstream interface requirement is visibly
    preserved.  All mutations below are applied to a deep copy only.
    """

    payload = deepcopy(world_ledger_spec())
    payload.update(
        {
            "$id": WORLD_LEDGER_GENERATION_SAFE_SCHEMA_ID,
            "title": "GeoProof-V2X World Ledger Interface v0.1.1",
            "interface_version": WORLD_LEDGER_GENERATION_SAFE_INTERFACE_VERSION,
            "compatibility_revision": {
                "supersedes_world_ledger_interface": (
                    WORLD_LEDGER_LEGACY_INTERFACE_VERSION
                ),
                "reason": "generation-safe reuse of fully terminated dense world-entity storage while retaining strict M=512 active-state capacity",
                "historical_schema_repository_relative_path": (
                    "schemas/geoproof_world_ledger_interface_v0_1.schema.json"
                ),
                "dataset_contract_changed": False,
                "model_input_interface_changed": True,
                "model_input_change_scope": {
                    "from_version": MODEL_INPUT_VERSION_V1_0_1,
                    "to_version": MODEL_INPUT_VERSION_V1_0_2,
                    "added_tensor": (
                        "CooperativeBatch.tensors.objects.coordinate_frame_index"
                    ),
                    "role": "target_side_only",
                    "target_free_inference_projection": "v1.0.1-compatible",
                    "prohibited_inference_uses": [
                        "evidence encoding",
                        "association",
                        "world-state update",
                        "prediction feature",
                    ],
                },
                "m2a_interface_changed": False,
                "m2b_interface_changed": False,
            },
        }
    )
    payload["requires"]["model_input_interface_version"] = (
        MODEL_INPUT_VERSION_V1_0_2
    )

    state = payload["interfaces"]["WorldLedgerState"]
    state["shape"]["slot_generation"] = ["M"]
    state["shape"]["slot_birth_step"] = ["M"]
    state["shape"]["slot_birth_time_seconds"] = ["M"]
    state["shape"]["slot_birth_time_valid"] = ["M"]
    state["identity"].extend(
        [
            "slot_generation",
            "slot_birth_step",
            "slot_birth_time_seconds",
            "slot_birth_time_valid",
        ]
    )
    state["lifecycle_storage"] = {
        "reusable_free_state": (
            "slot_valid=false and every hypothesis_valid=false after the complete "
            "logical entity is terminated, archived, and slot-local state is reset"
        ),
        "slot_generation": (
            "int64 [M]; generation 0 is the initial allocation generation, the "
            "counter increments after every archive, and its nonnegative value is "
            "retained while the dense row is free"
        ),
        "slot_birth_step": "int64 [M]; reset and rewritten for each allocated generation",
        "slot_birth_time_seconds": (
            "float64 [M] storage paired with slot_birth_time_valid"
        ),
        "slot_birth_time_valid": "bool [M]",
        "retired_generation_count": (
            "nonnegative sequence-scoped count exactly equal to len(retired_entities)"
        ),
        "slot_reuse_count": (
            "nonnegative sequence-scoped count incremented only when a free dense row "
            "whose generation is greater than zero receives a new birth"
        ),
        "retired_entities": (
            "immutable compact RetiredWorldEntity records ordered by retirement event"
        ),
    }
    state["persistence"].extend(
        ["retired_generation_count", "slot_reuse_count", "retired_entities"]
    )

    payload["interfaces"].update(
        {
            "WorldEntityReference": {
                "fields": [
                    "entity_uid",
                    "dense_slot_index",
                    "slot_generation",
                ],
                "durability": (
                    "long-lived reference; entity UID and generation must both match "
                    "the current dense-row occupant"
                ),
                "validation": (
                    "fail closed on an invalid slot, free slot, stale generation, or "
                    "logical-entity UID mismatch"
                ),
            },
            "WorldHypothesisReference": {
                "fields": [
                    "entity_uid",
                    "hypothesis_uid",
                    "dense_slot_index",
                    "local_hypothesis_index",
                    "slot_generation",
                ],
                "durability": (
                    "long-lived hypothesis reference qualified by both stable logical "
                    "UIDs and the exact dense-row generation"
                ),
                "validation": (
                    "fail closed on an invalid slot/local index, free slot, stale "
                    "generation, entity UID mismatch, or hypothesis UID mismatch"
                ),
            },
            "RetiredWorldHypothesis": {
                "identity": [
                    "hypothesis_uid",
                    "native_track_uid",
                ],
                "final_state": [
                    "final_lifecycle",
                    "belief_logit",
                    "semantic_belief",
                    "geometry_kind",
                    "geometry_parameters",
                    "geometry_parameter_valid",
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
                    "last_update_step",
                    "last_update_time_seconds",
                    "last_update_time_valid",
                ],
                "lineage": [
                    "supporting_evidence_uids",
                    "source_agent_uids",
                    "supporting_modality_mask",
                    "update_event_uids",
                ],
                "storage": (
                    "immutable compact values and stable provenance identities only; "
                    "no live dense tensor or autograd graph"
                ),
            },
            "RetiredWorldEntity": {
                "identity": [
                    "entity_uid",
                    "dense_slot_index",
                    "slot_generation",
                    "sequence_uid",
                ],
                "lifecycle": [
                    "birth_step",
                    "birth_time_seconds",
                    "birth_time_valid",
                    "termination_step",
                    "termination_time_seconds",
                    "termination_time_valid",
                    "final_lifecycle",
                ],
                "hypotheses": "complete immutable RetiredWorldHypothesis tuple",
                "lineage": [
                    "supporting_evidence_uids",
                    "source_agent_uids",
                    "supporting_modality_mask",
                    "update_event_uids",
                ],
                "ordering": (
                    "canonical retirement order; ties use ascending dense slot then "
                    "generation and stable entity UID"
                ),
            },
        }
    )

    payload["reference_lifetimes"] = {
        "durable": (
            "Persist stable entity/hypothesis UIDs, a validated WorldEntityReference, "
            "or a validated WorldHypothesisReference; a bare dense slot or local "
            "hypothesis index is never an identity."
        ),
        "ephemeral_step_local": [
            "CandidateGraph.hypothesis_slot_index",
            "CandidateGraph.hypothesis_local_index",
            "CandidateGraph.candidate_hypothesis_index",
            "AssociationResult.selected_hypothesis_index",
            "SupervisionMatches.slot_index",
            "SupervisionMatches.hypothesis_index",
        ],
        "ephemeral_scope": (
            "valid only against the exact immutable state used to construct the same "
            "association or supervision operation; never cache across recycle"
        ),
        "stale_reference_behavior": "fail_closed_generation_or_uid_mismatch",
    }

    rules = payload["normative_rules"]
    rules.update(
        {
            "identity": (
                "Dense array position is reusable storage only. Stable sequence-scoped "
                "logical entity and hypothesis UIDs plus monotonic slot generation "
                "prevent ABA identity collisions."
            ),
            "hypothesis_identity": (
                "Every hypothesis UID is generation safe and cannot collide with a "
                "hypothesis later stored at the same dense slot/local coordinates."
            ),
            "generation_reuse": (
                "A dense slot is reusable only after every hypothesis of its complete "
                "logical entity is fully terminated; active, temporarily unobserved, "
                "dormant, partially terminated, and unresolved entities are never recycled."
            ),
            "archive_before_reuse": (
                "The complete retiring generation and its evidence/update lineage is "
                "serialized as an immutable RetiredWorldEntity before slot reset or reuse."
            ),
            "archive_traceability": (
                "Retired entity and hypothesis records resolve by update_event_uids and "
                "supporting_evidence_uids through the retained WorldSupportGraph and "
                "EvidenceLineageRecord route to M2B, M2A, canonical source, and raw "
                "artifact provenance without storing execution-machine paths."
            ),
            "archived_inactive": (
                "Retired generations are queryable historical provenance but are never "
                "association candidates, neural world-state participants, update targets, "
                "or implicit resurrection targets."
            ),
            "complete_reset": (
                "Reuse clears every current-occupant UID, slot- and hypothesis-local "
                "tensor, lifecycle, support, conflict, timing, uncertainty, motion, "
                "lineage pointer, cache, and autograd reference before a new generation "
                "is born; only the monotonic slot-generation counter is retained."
            ),
            "deduplication": (
                "Sequence-global consumed_evidence_uids survive slot retirement and reuse; "
                "overlapping windows cannot recreate evidence as a false birth."
            ),
            "deterministic_reuse": (
                "Canonical birth-component order is allocated to eligible free rows in "
                "ascending dense-slot order, independent of agent/evidence/filesystem order."
            ),
            "overflow": (
                "M=512 remains a strict bound on simultaneously retained nonterminated "
                "logical entities. Reuse is not eviction; genuine active-state overflow "
                "fails closed and entities are never terminated early to create capacity."
            ),
            "gradient_boundary": (
                "Retired generations retain no live tensor view or autograd graph; a new "
                "generation cannot receive numerical or gradient influence from the prior "
                "dense-row occupant."
            ),
            "scope": (
                "No VLM, language claim, physical/causal verifier, resurrection/re-ID "
                "mechanism, or large-scale pretraining campaign is part of v0.1.1."
            ),
        }
    )
    return payload


def world_ledger_source_grouped_spec() -> dict[str, Any]:
    """Return the dataset-neutral source-grouped association contract v0.1.2.

    The v0.1.1 generation-safe state layout remains byte-for-byte unchanged.
    This revision corrects only the association capacity invariant: independent
    authenticated agents may support the same persistent hypothesis during one
    cooperative update, while evidence from the same source still competes for
    unit hypothesis-column capacity.
    """

    payload = deepcopy(world_ledger_generation_safe_spec())
    payload.update(
        {
            "$id": WORLD_LEDGER_SOURCE_GROUPED_SCHEMA_ID,
            "title": "GeoProof-V2X World Ledger Interface v0.1.2",
            "interface_version": WORLD_LEDGER_INTERFACE_VERSION,
            "compatibility_revision": {
                "supersedes_world_ledger_interface": (
                    WORLD_LEDGER_GENERATION_SAFE_INTERFACE_VERSION
                ),
                "reason": (
                    "source-grouped real-hypothesis transport capacity permits "
                    "many-agent-to-one cooperative fusion without weakening "
                    "same-source competition or strict world-slot capacity"
                ),
                "historical_schema_repository_relative_path": (
                    "schemas/geoproof_world_ledger_interface_v0_1_1.schema.json"
                ),
                "state_tensor_layout_changed": False,
                "association_semantics_changed": True,
                "checkpoint_resume_compatible": False,
                "dataset_contract_changed": False,
                "model_input_change_scope": {
                    "from_version": MODEL_INPUT_VERSION_V1_0_2,
                    "to_version": MODEL_INPUT_VERSION_V1_1_0,
                    "role": "post-M2E.1 camera-geometry-qualified input boundary",
                },
                "m2a_interface_changed": False,
                "m2b_interface_changed": False,
                "task_head_interface_changed": False,
                "objective_registry_interface_changed": False,
                "downstream_compatibility_basis": (
                    "WorldLedgerState fields and tensor layout are unchanged; task heads "
                    "and objectives consume the resulting state, while the complete "
                    "M2E.1 scientific ladder must be rerun under the new association "
                    "and snapshot identities"
                ),
                "distributed_checkpoint_identity_changed": True,
            },
        }
    )
    payload["requires"]["model_input_interface_version"] = (
        MODEL_INPUT_VERSION_V1_1_0
    )
    payload["defaults"]["association_capacity_policy"] = (
        "authenticated-source-grouped-real-column-capacity-v1"
    )

    association = payload["interfaces"]["AssociationResult"]
    association["transport"] = (
        "rectangular source-grouped unbalanced FP32 Sinkhorn"
    )
    association["column_behavior"] = (
        "for each authenticated source group and existing hypothesis, real-column "
        "mass <= 1; independent groups may jointly support one hypothesis; slack "
        "is unbounded"
    )
    association["capacity_group_identity"] = {
        "primary": "EvidenceLineageRecord.source_agent_uid",
        "fallback": (
            "exact sorted nonempty LeafSourceLineage.agent_id set when the M2B root "
            "has no source_agent_uid"
        ),
        "unresolved": (
            "all evidence with no authenticated root or leaf agent identity shares "
            "one conservative unresolved group"
        ),
        "forbidden_inputs": [
            "dataset_id",
            "adapter_id",
            "component_id",
            "sensor brand or dataset-specific branch",
        ],
    }
    association["diagnostics"].extend(
        [
            "real_column_capacity_group_index",
            "real_column_capacity_group_table",
        ]
    )

    payload["normative_rules"].update(
        {
            "association_capacity": (
                "One authenticated source group contributes at most unit transport "
                "mass to each existing hypothesis per update. Distinct agents may "
                "jointly update that hypothesis, matching cooperative fusion semantics."
            ),
            "same_source_competition": (
                "Rows from the same authenticated source group retain one-to-one "
                "competition for each existing hypothesis and cannot multiply support "
                "by emitting duplicate or fragmented evidence."
            ),
            "unresolved_source_capacity": (
                "Evidence without authenticated root or leaf agent identity is never "
                "granted independent capacity; it shares one conservative group."
            ),
            "dataset_neutrality": (
                "Capacity grouping is derived only from authenticated M2C lineage and "
                "must not branch on dataset, adapter, cooperative mode, or modality."
            ),
            "capacity_non_solution": (
                "World-slot capacity M remains 512 and strict. This revision neither "
                "raises M nor skips, truncates, substitutes, or migrates evidence."
            ),
            "checkpoint_boundary": (
                "A v0.1.1 checkpoint cannot resume under v0.1.2 association semantics; "
                "the interface and snapshot identities must differ and fail closed."
            ),
            "scope": (
                "No VLM, language claim, physical/causal verifier, resurrection/re-ID "
                "mechanism, or large-scale pretraining campaign is part of v0.1.2."
            ),
        }
    )
    return payload


def world_ledger_snapshot_spec() -> dict[str, Any]:
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": WORLD_LEDGER_SNAPSHOT_SCHEMA_ID,
        "title": "GeoProof-V2X World Ledger Snapshot v0.1.0",
        "type": "object",
        "snapshot_version": WORLD_LEDGER_LEGACY_SNAPSHOT_VERSION,
        "requires_world_ledger_interface": WORLD_LEDGER_LEGACY_INTERFACE_VERSION,
        "encoding": {
            "character_encoding": "UTF-8",
            "byte_order_mark": False,
            "line_ending": "LF",
            "json_keys": "Unicode code-point sorted",
            "tensor_encoding": "dtype + shape + exact contiguous bytes in base64",
        },
        "required_state": [
            "sequence/dataset/split identity",
            "ledger frame and derivation",
            "timestep/time identity",
            "slot/hypothesis identities",
            "typed belief tensors",
            "source-support and update graph",
            "evidence-consumption identities",
            "typed context history/current index",
        ],
        "rules": {
            "continuation": "Reloaded state is sufficient for deterministic same-sequence continuation without hidden Python state.",
            "paths": "Machine-specific absolute filesystem paths are forbidden.",
            "canonical_bytes": "Decode followed by encode must reproduce identical bytes.",
            "versioning": "Snapshot version is independent of Dataset, Model Input, M2A, M2B, and ledger interface versions.",
        },
    }


def world_ledger_generation_safe_snapshot_spec() -> dict[str, Any]:
    """Return the v0.1.1 reload-safe snapshot contract."""

    payload = deepcopy(world_ledger_snapshot_spec())
    payload.update(
        {
            "$id": WORLD_LEDGER_GENERATION_SAFE_SNAPSHOT_SCHEMA_ID,
            "title": "GeoProof-V2X World Ledger Snapshot v0.1.1",
            "snapshot_version": WORLD_LEDGER_GENERATION_SAFE_SNAPSHOT_VERSION,
            "requires_world_ledger_interface": (
                WORLD_LEDGER_GENERATION_SAFE_INTERFACE_VERSION
            ),
            "compatibility_revision": {
                "supersedes_world_ledger_snapshot": (
                    WORLD_LEDGER_LEGACY_SNAPSHOT_VERSION
                ),
                "historical_schema_repository_relative_path": (
                    "schemas/geoproof_world_ledger_snapshot_v0_1.schema.json"
                ),
            },
        }
    )
    payload["required_state"].extend(
        [
            "slot generation and per-generation birth time identity",
            "deterministic reusable/free dense-slot state",
            "stable logical entity and hypothesis UIDs",
            "immutable retired entity generations",
            "retired generation count",
            "slot reuse counter",
        ]
    )
    payload["exact_v0_1_1_bindings"] = {
        "active_generation_state": [
            "WorldLedgerState.slot_generation",
            "WorldLedgerState.slot_birth_step",
            "WorldLedgerState.slot_birth_time_seconds",
            "WorldLedgerState.slot_birth_time_valid",
            "WorldLedgerState.slot_uid_table",
            "WorldLedgerState.hypothesis_uid_table",
            "WorldLedgerState.native_track_uid_table",
        ],
        "reusable_free_state": [
            "WorldLedgerState.slot_valid",
            "WorldLedgerState.hypothesis_valid",
            "WorldLedgerState.slot_generation",
        ],
        "archive": [
            "WorldLedgerState.retired_generation_count",
            "WorldLedgerState.slot_reuse_count",
            "WorldLedgerState.retired_entities",
        ],
        "generation_safe_reference_types": [
            "WorldEntityReference",
            "WorldHypothesisReference",
        ],
        "sequence_global_deduplication": (
            "WorldLedgerState.consumed_evidence_uids"
        ),
        "lineage": "WorldLedgerState.support_graph",
        "context": "WorldLedgerState.context_memory",
        "lifecycle_and_time": [
            "WorldLedgerState.lifecycle",
            "WorldLedgerState.last_update_time_seconds",
            "WorldLedgerState.last_update_time_valid",
            "WorldLedgerState.last_update_step",
            "WorldLedgerState.age_steps",
            "WorldLedgerState.step_index",
            "WorldLedgerState.latest_time_seconds",
            "WorldLedgerState.latest_time_valid",
            "WorldLedgerState.latest_ordinal_index",
        ],
    }
    payload["rules"].update(
        {
            "generation_safety": (
                "Reload restores generation counters and stable UIDs exactly; a stale "
                "WorldEntityReference fails rather than resolving to a recycled occupant."
            ),
            "archive": (
                "RetiredWorldEntity records remain immutable, canonically ordered, "
                "queryable, and excluded from active neural tensors."
            ),
            "deduplication": (
                "Sequence-global consumed evidence is restored unchanged across archive, "
                "reuse, snapshot, and continuation."
            ),
            "paths": (
                "Machine-specific absolute filesystem paths are forbidden; canonical "
                "provenance references use stable repository-relative POSIX paths or "
                "path-independent canonical source identities."
            ),
            "versioning": (
                "v0.1.1 is independently versioned and supersedes Snapshot v0.1.0 for "
                "generation-safe training. It binds World Ledger v0.1.1 to Model Input "
                "v1.0.2 through the explicit v1.0.1-compatible target-free inference "
                "projection without modifying Dataset, M2A, or M2B interfaces."
            ),
        }
    )
    payload["memory_accounting"] = {
        "active_state_bytes": "dense active tensor state only",
        "archive_bytes": "immutable retired-generation history only",
        "snapshot_bytes": "complete canonical serialized payload",
        "growth_semantics": (
            "active neural state is bounded by M and K_h; lossless archive metadata may "
            "grow with sequence history and must not be described as constant-size"
        ),
    }
    return payload


def world_ledger_source_grouped_snapshot_spec() -> dict[str, Any]:
    """Return the v0.1.2 snapshot boundary for corrected association semantics."""

    payload = deepcopy(world_ledger_generation_safe_snapshot_spec())
    payload.update(
        {
            "$id": WORLD_LEDGER_SOURCE_GROUPED_SNAPSHOT_SCHEMA_ID,
            "title": "GeoProof-V2X World Ledger Snapshot v0.1.2",
            "snapshot_version": WORLD_LEDGER_SNAPSHOT_VERSION,
            "requires_world_ledger_interface": WORLD_LEDGER_INTERFACE_VERSION,
            "compatibility_revision": {
                "supersedes_world_ledger_snapshot": (
                    WORLD_LEDGER_GENERATION_SAFE_SNAPSHOT_VERSION
                ),
                "historical_schema_repository_relative_path": (
                    "schemas/geoproof_world_ledger_snapshot_v0_1_1.schema.json"
                ),
                "state_tensor_layout_changed": False,
                "association_semantics_changed": True,
                "cross_version_resume_allowed": False,
            },
        }
    )
    payload["exact_v0_1_2_bindings"] = {
        **deepcopy(payload["exact_v0_1_1_bindings"]),
        "association_capacity_policy": (
            "authenticated-source-grouped-real-column-capacity-v1"
        ),
        "association_capacity_identity": (
            "EvidenceLineageRecord.source_agent_uid with exact leaf-agent-set "
            "fallback and conservative unresolved group"
        ),
    }
    payload["rules"].update(
        {
            "association_semantics": (
                "The snapshot interface identity binds source-grouped hypothesis-column "
                "capacity even though the dense state tensor layout is unchanged."
            ),
            "cross_version_resume": (
                "v0.1.0 and v0.1.1 snapshots fail closed under v0.1.2; changing "
                "association semantics across a persisted recurrence is forbidden."
            ),
            "versioning": (
                "v0.1.2 supersedes Snapshot v0.1.1 for source-grouped cooperative "
                "association and binds World Ledger v0.1.2 to Model Input v1.1.0."
            ),
        }
    )
    return payload


def _write_spec(path: str | Path, payload: dict[str, Any]) -> None:
    """Write stable repository schema bytes on Windows and Linux checkouts."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False)
    destination.write_bytes((encoded.replace("\n", "\r\n") + "\r\n").encode("utf-8"))


def write_world_ledger_spec(path: str | Path) -> None:
    _write_spec(path, world_ledger_spec())


def write_world_ledger_snapshot_spec(path: str | Path) -> None:
    _write_spec(path, world_ledger_snapshot_spec())


def write_world_ledger_generation_safe_spec(path: str | Path) -> None:
    _write_spec(path, world_ledger_generation_safe_spec())


def write_world_ledger_generation_safe_snapshot_spec(path: str | Path) -> None:
    _write_spec(path, world_ledger_generation_safe_snapshot_spec())


def write_world_ledger_source_grouped_spec(path: str | Path) -> None:
    _write_spec(path, world_ledger_source_grouped_spec())


def write_world_ledger_source_grouped_snapshot_spec(path: str | Path) -> None:
    _write_spec(path, world_ledger_source_grouped_snapshot_spec())


__all__ = [
    "WORLD_LEDGER_SCHEMA_ID",
    "WORLD_LEDGER_SNAPSHOT_SCHEMA_ID",
    "WORLD_LEDGER_GENERATION_SAFE_SCHEMA_ID",
    "WORLD_LEDGER_GENERATION_SAFE_SNAPSHOT_SCHEMA_ID",
    "WORLD_LEDGER_GENERATION_SAFE_INTERFACE_VERSION",
    "WORLD_LEDGER_GENERATION_SAFE_SNAPSHOT_VERSION",
    "WORLD_LEDGER_SOURCE_GROUPED_SCHEMA_ID",
    "WORLD_LEDGER_SOURCE_GROUPED_SNAPSHOT_SCHEMA_ID",
    "world_ledger_spec",
    "world_ledger_snapshot_spec",
    "world_ledger_generation_safe_spec",
    "world_ledger_generation_safe_snapshot_spec",
    "world_ledger_source_grouped_spec",
    "world_ledger_source_grouped_snapshot_spec",
    "write_world_ledger_spec",
    "write_world_ledger_snapshot_spec",
    "write_world_ledger_generation_safe_spec",
    "write_world_ledger_generation_safe_snapshot_spec",
    "write_world_ledger_source_grouped_spec",
    "write_world_ledger_source_grouped_snapshot_spec",
]
