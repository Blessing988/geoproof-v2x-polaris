"""Machine-readable schema for GeoProof Evidence Token Interface v0.1."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from geoproof.neural.lidar import LIDAR_POINT_SELECTION_POLICY_ID
from geoproof.neural.types import (
    DEFAULT_CAMERA_TOKEN_BUDGET,
    DEFAULT_EVIDENCE_DIM,
    DEFAULT_LIDAR_TOKEN_BUDGET,
    DEFAULT_SENSOR_DESCRIPTOR_DIM,
    EVIDENCE_TOKEN_INTERFACE_VERSION,
    EvidenceEffectiveSupportScopeCode,
    EvidenceModalityCode,
    EvidenceSourceAvailabilityCode,
    EvidenceTokenTypeCode,
    GeometryKindCode,
)


EVIDENCE_TOKEN_SCHEMA_ID = "urn:geoproof-v2x:evidence-token:0.1.1"


def _tensor(dtype: str, shape: list[str], meaning: str, *, mask: str | None = None) -> dict[str, Any]:
    result: dict[str, Any] = {"dtype": dtype, "shape": shape, "meaning": meaning}
    if mask is not None:
        result["validity_mask"] = mask
    return result


def evidence_token_spec() -> dict[str, Any]:
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": EVIDENCE_TOKEN_SCHEMA_ID,
        "title": "GeoProof-V2X Evidence Token Interface v0.1.1",
        "type": "object",
        "interface_version": EVIDENCE_TOKEN_INTERFACE_VERSION,
        "requires": {
            "dataset_contract_version": "1.5",
            "model_input_interface_version": "1.0.1",
        },
        "byte_serialization": {
            "encoding": "UTF-8",
            "byte_order_mark": False,
            "line_ending": "CRLF",
        },
        "defaults": {
            "D_e": DEFAULT_EVIDENCE_DIM,
            "D_s": DEFAULT_SENSOR_DESCRIPTOR_DIM,
            "N_cam_q": DEFAULT_CAMERA_TOKEN_BUDGET,
            "N_lidar_q": DEFAULT_LIDAR_TOKEN_BUDGET,
            "camera_resampler_layers": 4,
            "lidar_query_layers": 4,
            "attention_heads": 8,
            "attention_ffn_dim": 2048,
            "lidar_roi_xyzxyz": [-128.0, -128.0, -5.0, 128.0, 128.0, 5.0],
            "lidar_pillar_size_xy": [0.5, 0.5],
            "lidar_max_points_per_pillar": 32,
            "max_nonempty_pillars": 32_768,
        },
        "source_modalities": {
            item.name.lower(): int(item) for item in EvidenceModalityCode
        },
        "token_types": {item.name.lower(): int(item) for item in EvidenceTokenTypeCode},
        "source_availability_codes": {
            item.name.lower(): int(item) for item in EvidenceSourceAvailabilityCode
        },
        "effective_support_scope_codes": {
            item.name.lower(): int(item)
            for item in EvidenceEffectiveSupportScopeCode
        },
        "geometry_kinds": {item.name.lower(): int(item) for item in GeometryKindCode},
        "EvidenceTokenSet": {
            "tensors": {
                "embeddings": _tensor("float32_or_bfloat16", ["N_token", "D_e"], "unfused learned local feature"),
                "valid": _tensor("bool", ["N_token"], "all emitted Milestone 2A tokens are valid"),
                "sample_index": _tensor("int64", ["N_token"], "token to packed batch sample"),
                "source_root_index": _tensor("int64", ["N_token"], "token to source_root_uid_table"),
                "time_index": _tensor("int64", ["N_token"], "native/model-input time index or -1", mask="time_index_valid"),
                "time_seconds": _tensor("float64", ["N_token"], "authoritative source timestamp or zero storage", mask="time_valid"),
                "agent_index": _tensor("int64", ["N_token"], "physical source agent or -1", mask="agent_valid"),
                "source_index": _tensor("int64", ["N_token"], "token to source record / source geometry table"),
                "source_modality": _tensor("int8", ["N_token"], "EvidenceModalityCode"),
                "token_type": _tensor("int8", ["N_token"], "EvidenceTokenTypeCode"),
                "source_availability": _tensor("int8", ["N_token"], "EvidenceSourceAvailabilityCode"),
                "provenance_index": _tensor("int64", ["N_token"], "token to retained canonical provenance table"),
                "geometry.kind": _tensor("int8", ["N_token"], "GeometryKindCode"),
                "geometry.coordinate_frame_index": _tensor("int64", ["N_token"], "token to exact geometry.coordinate_frame_table"),
                "geometry.descriptor": _tensor("float64", ["N_token", "8"], "typed spatial descriptor; invalid entries are zero storage", mask="geometry.descriptor_valid"),
                "geometry.descriptor_valid": _tensor("bool", ["N_token", "8"], "descriptor component availability"),
                "support_offsets": _tensor("int64", ["N_token+1"], "CSR offsets into exact direct geometric/atomic support; never effective neural receptive-field support"),
                "support_element_index": _tensor("int64", ["N_direct_support"], "exact direct source-local patch, point, or atomic-record index"),
            },
            "tables": {
                "token_uid_table": "unique context-specific evidence-token identities",
                "source_root_uid_table": "canonical roots indexed by packed sample",
                "sources": [
                    "source_uid",
                    "canonical_source_uid",
                    "canonical_root_uid",
                    "sample_index",
                    "time_index",
                    "time_seconds",
                    "agent_index",
                    "source_record_index",
                    "observation_index",
                    "modality",
                    "availability",
                    "effective_support_scope",
                    "observation_status",
                    "coordinate_frame",
                    "provenance_index",
                    "source_element_count",
                    "encoded_element_count",
                    "selection_policy_id",
                ],
                "geometry.coordinate_frame_table": "unique exact canonical strings in Unicode code-point order",
                "source_geometry.calibration_id_table": "exact source calibration ID or null",
            },
            "source_geometry": {
                "source_to_agent": _tensor("float64", ["N_source", "4", "4"], "source calibration transform", mask="source_to_agent_valid"),
                "source_to_agent_valid": _tensor("bool", ["N_source"], "source-to-agent calibration availability"),
                "source_to_world": _tensor("float64", ["N_source", "4", "4"], "source/world geometry reference", mask="source_to_world_valid"),
                "source_to_world_valid": _tensor("bool", ["N_source"], "source-to-world geometry availability"),
            },
        },
        "rules": {
            "source_independence": "No token output may depend on an unrelated source before Milestone 2B composition/fusion.",
            "source_identity": "canonical_source_uid is stable canonical source identity; source_uid and token_uid_table include the explicit packed-sample occurrence so duplicate batch samples cannot collide.",
            "coordinate_frames": "Use exact authoritative model-input routes; never infer world, map, modality, dataset, agent-slot, or receiver frames.",
            "provenance": "Every token resolves through source_index and provenance_index to canonical source evidence; large strings remain table-compressed.",
            "nullable_values": "Missing native trajectory/signal values stay zero storage plus false validity masks and remain distinguishable from observed numeric zero.",
            "map_reference_only": "A reference-backed map record is not fabricated as geometric map evidence.",
            "lidar_native_channels": "Non-XYZ native channels retain exact field names and generic semantics; channel position is never assumed to be intensity or time.",
            "lidar_point_cap": "The bounded per-pillar selection uses the named deterministic policy and its encoded_element_count is retained in source provenance.",
            "lidar_point_cap_policy": LIDAR_POINT_SELECTION_POLICY_ID,
            "direct_support": "support_offsets/support_element_index mean only exact direct geometric or atomic attribution. Empty direct support does not imply absent neural influence.",
            "effective_support": "Every emitted token resolves effective authoritative support through its source effective_support_scope. DIRECT_CSR_EXACT uses that token's non-empty direct CSR. SOURCE_ENCODED_UNION_EXACT uses the exact union of direct CSR elements across all tokens routed to the source. SOURCE_ENCODED_UNION_CONSERVATIVE uses that same source union as an explicitly conservative superset. PROVENANCE_ONLY makes no element-support claim and resolves only to the canonical source artifact/provenance.",
            "lidar_effective_support": "PointPillar BEV/FPN spatial GroupNorm makes every non-empty source token structurally dependent on the complete selected-point union. LiDAR therefore uses SOURCE_ENCODED_UNION_EXACT; an observation with zero encoded points emits no valid evidence tokens.",
            "learned_queries": "Learned parameters, biases, and positional encodings are model state, never authoritative evidence support. Query-only states are internal and cannot be emitted as valid evidence.",
            "device": "Use portable PyTorch device movement only; no CUDA-only dependency or hard-coded torch.cuda API.",
            "scope": "No cross-modality/cross-agent fusion, final N_e composition, uncertainty head, world ledger, global task head, VLM, verifier, or training loop exists in v0.1.",
        },
    }


def write_evidence_token_spec(path: str | Path) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(evidence_token_spec(), indent=2, sort_keys=True, ensure_ascii=False)
    destination.write_bytes((payload.replace("\n", "\r\n") + "\r\n").encode("utf-8"))


__all__ = [
    "EVIDENCE_TOKEN_SCHEMA_ID",
    "evidence_token_spec",
    "write_evidence_token_spec",
]
