"""Machine-readable GeoProof Composed Evidence Interface v0.1 specification."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from geoproof.composed_evidence.types import (
    COMPOSED_EVIDENCE_INTERFACE_VERSION,
    DEFAULT_COMPOSED_EVIDENCE_DIM,
    DEFAULT_PHYSICAL_EVIDENCE_CAPACITY,
    DEFAULT_SEMANTIC_DIM,
    DEFAULT_TRAJECTORY_EVIDENCE_CAPACITY,
    GEOMETRY_PARAMETER_WIDTH,
    UNCERTAINTY_PARAMETER_WIDTH,
    CandidateRoutingStrategyCode,
    CandidateSupportRelationCode,
    ComposedEvidenceTypeCode,
    ComposedGeometryKindCode,
    ComposedUncertaintyKindCode,
    EvidenceTimeKindCode,
)


COMPOSED_EVIDENCE_SCHEMA_ID = "urn:geoproof-v2x:composed-evidence:0.1.0"


def _tensor(
    dtype: str, shape: list[str], meaning: str, *, mask: str | None = None
) -> dict[str, Any]:
    result: dict[str, Any] = {"dtype": dtype, "shape": shape, "meaning": meaning}
    if mask is not None:
        result["validity_mask"] = mask
    return result


def composed_evidence_spec() -> dict[str, Any]:
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": COMPOSED_EVIDENCE_SCHEMA_ID,
        "title": "GeoProof-V2X Composed Evidence Interface v0.1.0",
        "type": "object",
        "interface_version": COMPOSED_EVIDENCE_INTERFACE_VERSION,
        "requires": {
            "dataset_contract_version": "1.5",
            "model_input_interface_version": "1.0.1",
            "evidence_token_interface_version": "0.1.1",
        },
        "byte_serialization": {
            "encoding": "UTF-8",
            "byte_order_mark": False,
            "line_ending": "CRLF",
        },
        "defaults": {
            "D_e": DEFAULT_COMPOSED_EVIDENCE_DIM,
            "semantic_dim": DEFAULT_SEMANTIC_DIM,
            "N_e_physical": DEFAULT_PHYSICAL_EVIDENCE_CAPACITY,
            "N_e_trajectory": DEFAULT_TRAJECTORY_EVIDENCE_CAPACITY,
            "physical_capacity_study": [64, 128, 256],
            "trajectory_capacity_study": [128, 256, 512],
            "local_transformer_layers": 6,
            "trajectory_transformer_layers": 2,
            "attention_heads": 8,
            "attention_ffn_dim": 2048,
            "attention_dropout": 0.1,
            "routing_strategy": CandidateRoutingStrategyCode.GEOMETRY_GATED.name,
            "routed_optional_topk": 64,
            "max_track_segments": 4,
            "max_signal_segments": 2,
            "covariance_epsilon": 1.0e-4,
            "geometry_parameter_width": GEOMETRY_PARAMETER_WIDTH,
            "uncertainty_parameter_width": UNCERTAINTY_PARAMETER_WIDTH,
        },
        "codes": {
            "evidence_type": {
                item.name.lower(): int(item) for item in ComposedEvidenceTypeCode
            },
            "geometry_kind": {
                item.name.lower(): int(item) for item in ComposedGeometryKindCode
            },
            "uncertainty_kind": {
                item.name.lower(): int(item) for item in ComposedUncertaintyKindCode
            },
            "time_kind": {item.name.lower(): int(item) for item in EvidenceTimeKindCode},
            "candidate_support_relation": {
                item.name.lower(): int(item) for item in CandidateSupportRelationCode
            },
            "candidate_routing_strategy": {
                item.name.lower(): int(item) for item in CandidateRoutingStrategyCode
            },
        },
        "ComposedEvidenceSet": {
            "tensors": {
                "embeddings": _tensor(
                    "float32_or_bfloat16",
                    ["N_valid", "D_e"],
                    "learned composed feature; never the sole semantic representation",
                ),
                "semantic": _tensor(
                    "float32_or_bfloat16",
                    ["N_valid", "semantic_dim"],
                    "open-vocabulary semantic feature",
                ),
                "valid": _tensor(
                    "bool", ["N_valid"], "packed output contains supported valid tokens only"
                ),
                "root_index": _tensor(
                    "int64", ["N_valid"], "route to typed agent/context/track/scene root"
                ),
                "evidence_type": _tensor(
                    "int8", ["N_valid"], "ComposedEvidenceTypeCode"
                ),
                "source_modality_mask": _tensor(
                    "int16",
                    ["N_valid"],
                    "bit mask recomputed from complete upstream M2A support",
                ),
                "time_kind": _tensor(
                    "int8", ["N_valid"], "precise seconds, ordinal-only, or missing"
                ),
                "time_index": _tensor(
                    "int64", ["N_valid"], "native/model-input time index or -1", mask="time_index_valid"
                ),
                "time_seconds": _tensor(
                    "float64", ["N_valid"], "authoritative SI time or zero storage", mask="time_valid"
                ),
                "physical_agent_index": _tensor(
                    "int64", ["N_valid"], "physical agent slot or -1", mask="physical_agent_valid"
                ),
                "geometry.kind": _tensor(
                    "int8", ["N_valid"], "typed geometry belief; no forced common 3D point"
                ),
                "geometry.parameters": _tensor(
                    "float64",
                    ["N_valid", str(GEOMETRY_PARAMETER_WIDTH)],
                    "kind-specific explicit geometry parameters",
                    mask="geometry.parameter_valid",
                ),
                "geometry.composition_frame_index": _tensor(
                    "int64", ["N_valid"], "route to exact composition-frame table"
                ),
                "geometry.transformed_to_composition_frame": _tensor(
                    "bool", ["N_valid"], "true only when an authoritative valid route was applied"
                ),
                "uncertainty.kind": _tensor(
                    "int8", ["N_valid"], "typed uncertainty semantics"
                ),
                "uncertainty.source_physical_known": _tensor(
                    "bool",
                    ["N_valid"],
                    "whether source-published physical uncertainty parameters are actually known",
                ),
                "uncertainty.source_parameters": _tensor(
                    "float32",
                    ["N_valid", str(UNCERTAINTY_PARAMETER_WIDTH)],
                    "source-published uncertainty only; unknown is never zero certainty",
                    mask="uncertainty.source_parameter_valid",
                ),
                "uncertainty.learned_parameters": _tensor(
                    "float32",
                    ["N_valid", str(UNCERTAINTY_PARAMETER_WIDTH)],
                    "separate learned residual/epistemic parameterization",
                    mask="uncertainty.learned_parameter_valid",
                ),
                "evidence_strength": _tensor(
                    "float32_or_bfloat16", ["N_valid"], "bounded learned score; not a calibrated probability"
                ),
                "agreement_score": _tensor(
                    "float32_or_bfloat16", ["N_valid"], "bounded learned local agreement score; uncalibrated"
                ),
                "conflict_score": _tensor(
                    "float32_or_bfloat16", ["N_valid"], "bounded learned local conflict score; uncalibrated"
                ),
                "support_count": _tensor(
                    "int64", ["N_valid"], "complete M2A leaf support cardinality"
                ),
                "source_diversity": _tensor(
                    "int64", ["N_valid"], "distinct M2A canonical-source occurrence count"
                ),
                "support_offsets": _tensor(
                    "int64", ["N_valid+1"], "CSR offsets into complete M2A token support"
                ),
                "support_set_index": _tensor(
                    "int16", ["N_support"], "route to frozen upstream EvidenceTokenSet"
                ),
                "support_token_index": _tensor(
                    "int64", ["N_support"], "route to frozen M2A token and its direct/effective support"
                ),
                "support_relation": _tensor(
                    "int8", ["N_support"], "exact, conservative-geometric, or transitive support relation"
                ),
                "attention_weight": _tensor(
                    "float32_or_bfloat16",
                    ["N_support"],
                    "last-layer learned diagnostic only; never provenance",
                    mask="attention_weight_valid",
                ),
            },
            "tables": {
                "token_uid_table": "unique deterministic composed-token identities",
                "geometry.composition_frame_table": "exact source or explicit model-space destination identities",
                "upstream_set_names": "stable M2A family names",
                "upstream_sets": "complete frozen EvidenceTokenSet v0.1.1 values; source support is not copied or collapsed",
            },
        },
        "root_forms": {
            "AgentEvidenceSet": {
                "agent_roots": "one bounded root for every valid physical batch/time/agent",
                "agent_evidence": "camera/LiDAR only; no cross-agent candidates",
                "context_roots": "separate non-agent scene/time map/signal roots",
                "context_evidence": "typed contextual evidence without fabricated sensor identity",
            },
            "TrajectoryEvidenceSet": {
                "track_roots": "authoritative native-track-first temporal roots",
                "track_evidence": "bounded contiguous native-state segments",
                "context_roots": "signal-identity temporal roots and typed map roots",
                "scene_roots": "bounded trajectory-scene roots; no physical agent",
                "scene_intermediate_support": "exact CSR from final scene token to track/context intermediate candidates and diagnostic attention",
                "scene_evidence": "transitive complete M2A leaf support for every final token",
            },
        },
        "rules": {
            "valid_queries": "A learned slot with no authoritative effective support is omitted; query-only state is never evidence.",
            "physical_scope": "Physical candidates share exact sample, model-input time index, and physical agent. Cross-agent access is forbidden.",
            "context_scope": "Map/signal context remains non-agent evidence unless canonical semantics explicitly associate it with an agent.",
            "geometry": "Camera regions remain ray/frustum beliefs; LiDAR metric regions transform only through valid source-to-agent routes; identity never substitutes for an unknown transform.",
            "time": "Precise SI time, ordinal-only time, and missing time remain distinct. Ordinal values are never converted to fictitious seconds.",
            "support": "Deterministic candidates are constructed before learned weighting. CSR retains every M2A token capable of influencing a final token and every upstream effective-support scope remains available.",
            "attention": "Attention weights are model diagnostics, not provenance and not the definition of source support.",
            "uncertainty": "Source-known, source-unknown, and learned uncertainty are separate. Cholesky covariance construction uses FP32 and positive softplus diagonals.",
            "source_covariance_boundary": "Frozen Model Input v1.0.1/Evidence Token v0.1.1 do not tensorize source covariance values. Current audited sources therefore remain explicitly unknown; a future published covariance requires fail-closed predecessor interface extension.",
            "trajectory": "Native states compose only within exact native track before any scene interaction. No cadence, receiver, sensor, or physical agent is fabricated.",
            "causal_readiness": "Removing any source observation, modality, camera, LiDAR, map, signal, or native track remains resolvable through indexed support routes.",
            "dataset_independence": "Dataset identity remains provenance only and cannot select M2B architecture branches.",
            "scope_stop": "No cross-agent attention, communication, association, world slot, ledger, task head, VLM, verifier, or training campaign is part of v0.1.0.",
        },
    }


def write_composed_evidence_spec(path: str | Path) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(
        composed_evidence_spec(), indent=2, sort_keys=True, ensure_ascii=False
    )
    destination.write_bytes((payload.replace("\n", "\r\n") + "\r\n").encode("utf-8"))


__all__ = [
    "COMPOSED_EVIDENCE_SCHEMA_ID",
    "composed_evidence_spec",
    "write_composed_evidence_spec",
]
