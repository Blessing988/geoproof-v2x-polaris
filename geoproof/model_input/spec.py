"""Machine-readable specification for GeoProof model-input interface v1."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from geoproof.contracts.camera_distortion import (
    CAMERA_DISTORTION_DESCRIPTOR_VERSION,
    CAMERA_DISTORTION_SCHEMA_ID,
)
from geoproof.contracts.camera_geometry import (
    CAMERA_GEOMETRY_DESCRIPTOR_VERSION,
    CAMERA_GEOMETRY_SCHEMA_ID,
)
from geoproof.model_input.types import (
    DEFAULT_A_MAX,
    DEFAULT_C_MAX,
    DEFAULT_T_HIST,
    COORDINATE_FRAME_ORDERING_POLICY_ID,
    MODEL_INPUT_VERSION,
    MODEL_INPUT_VERSION_V1_0_0,
    MODEL_INPUT_VERSION_V1_0_1,
    MODEL_INPUT_VERSION_V1_0_2,
    MODEL_INPUT_VERSION_V1_1_0,
    ObservationStatus,
    PCD_ZERO_TAIL_POLICY_ID,
)


MODEL_INPUT_SCHEMA_ID_V1_0_0 = "urn:geoproof-v2x:model-input:1.0.0"
MODEL_INPUT_SCHEMA_ID_V1_0_1 = "urn:geoproof-v2x:model-input:1.0.1"
MODEL_INPUT_SCHEMA_ID_V1_0_2 = "urn:geoproof-v2x:model-input:1.0.2"
MODEL_INPUT_SCHEMA_ID_V1_1_0 = "urn:geoproof-v2x:model-input:1.1.0"
MODEL_INPUT_SCHEMA_ID = MODEL_INPUT_SCHEMA_ID_V1_1_0


def _tensor(dtype: str, shape: list[str], meaning: str, *, mask: str | None = None) -> dict[str, Any]:
    result: dict[str, Any] = {"dtype": dtype, "shape": shape, "meaning": meaning}
    if mask is not None:
        result["validity_mask"] = mask
    return result


def model_input_spec(
    interface_version: str = MODEL_INPUT_VERSION,
) -> dict[str, Any]:
    if interface_version not in {
        MODEL_INPUT_VERSION_V1_0_0,
        MODEL_INPUT_VERSION_V1_0_1,
        MODEL_INPUT_VERSION_V1_0_2,
        MODEL_INPUT_VERSION_V1_1_0,
    }:
        raise ValueError(f"Unsupported model-input specification {interface_version!r}")
    cooperative = {
        "temporal.valid": _tensor("bool", ["B", "T"], "real canonical scene versus left padding"),
        "temporal.precise_time_valid": _tensor("bool", ["B", "T"], "numeric timestamp has authoritative SI-time semantics"),
        "temporal.reference_timestamp": _tensor("float64", ["B", "T"], "canonical reference time; placeholder when invalid", mask="temporal.precise_time_valid"),
        "temporal.ordinal_position": _tensor("int64", ["B", "T"], "authoritative ordinal position only", mask="temporal.ordinal_valid"),
        "agents.valid": _tensor("bool", ["B", "T", "A"], "canonical agent is available at this time"),
        "agents.role": _tensor("int8", ["B", "A"], "AgentRoleCode; never receiver-by-order"),
        "agents.receiver": _tensor("bool", ["B", "T", "A"], "canonical receiver provenance"),
        "agents.physical": _tensor("bool", ["B", "T", "A"], "physical canonical agent, excluding derived observations"),
        "agents.intentional_absence": _tensor("bool", ["B", "T", "A", "4 modalities"], "intentional canonical modality absence"),
        "transforms.agent_to_world": _tensor("float64", ["B", "T", "A", "4", "4"], "canonical agent-frame to world-frame column-vector transform", mask="transforms.agent_to_world_valid"),
        "transforms.world_to_agent": _tensor("float64", ["B", "T", "A", "4", "4"], "world-frame to canonical agent-frame transform", mask="transforms.world_to_agent_valid"),
        "transforms.pairwise_transform": _tensor("float64", ["B", "T", "A_source", "A_target", "4", "4"], "T[i,j] maps canonical agent i into canonical agent j", mask="transforms.pairwise_transform_valid"),
        "cameras.images": _tensor("uint8", ["N_camera", "3", "H_policy", "W_policy"], "packed deterministic RGB decode and versioned letterbox"),
        "cameras.index": _tensor("int64", ["N_camera", "4"], "row to [batch,time,agent,camera_slot]"),
        "cameras.raw_intrinsics": _tensor("float64", ["N_camera", "3", "3"], "native image-coordinate calibration", mask="cameras.intrinsic_valid"),
        "cameras.model_intrinsics": _tensor("float64", ["N_camera", "3", "3"], "intrinsics adjusted only by recorded deterministic preprocessing", mask="cameras.intrinsic_valid"),
        "lidars.xyz": _tensor("float32", ["N_points", "3"], "packed canonical XYZ retaining every decoded row", mask="lidars.point_valid"),
        "lidars.point_observation_index": _tensor("int64", ["N_points"], "point row to packed LiDAR observation"),
        "lidars.native_feature_values": _tensor("float64", ["N_native_scalars"], "packed non-XYZ native channels without semantic renaming"),
        "lidars.native_feature_point_index": _tensor("int64", ["N_native_scalars"], "native scalar to point row"),
        "lidars.native_feature_name_index": _tensor("int64", ["N_native_scalars"], "native scalar to exact header/schema field name"),
        "objects.boxes_center_size_quaternion": _tensor("float32", ["N_objects", "10"], "center xyz, size lwh, quaternion xyzw; only valid canonical boxes"),
        "objects.index": _tensor("int64", ["N_objects", "4"], "row to [batch,time,source_agent_or_-1,world0_local1]"),
        "objects.track_index": _tensor("int64", ["N_objects"], "per-sample authoritative packed track index only", mask="objects.track_valid"),
        "maps.geometry_xyz": _tensor("float32", ["N_map_points", "3"], "packed native map geometry"),
        "maps.point_feature_index": _tensor("int64", ["N_map_points"], "map point to typed feature record"),
        "signals.position_xyz": _tensor("float32", ["N_signals", "3"], "signal position placeholder", mask="signals.xy_valid and signals.z_valid"),
    }
    trajectory = {
        "trajectories.scene_offsets": _tensor("int64", ["B+1"], "packed state offsets by TrajectoryScene/task window"),
        "trajectories.timestamp_axis_offsets": _tensor("int64", ["B+1"], "selected native timestamp-axis offsets"),
        "trajectories.timestamp_axis_seconds": _tensor("float64", ["N_axis_times"], "deterministically parsed native timestamp identities"),
        "trajectories.state_scene_index": _tensor("int64", ["N_states"], "state to batch scene"),
        "trajectories.state_track_index": _tensor("int64", ["N_states"], "state to authoritative per-scene packed track"),
        "trajectories.xy": _tensor("float64", ["N_states", "2"], "required finite native x/y"),
        "trajectories.z": _tensor("float64", ["N_states"], "zero storage placeholder is never semantic missing data", mask="trajectories.z_valid"),
        "trajectories.dimensions_lwh": _tensor("float32", ["N_states", "3"], "complete native dimensions only", mask="trajectories.dimensions_valid"),
        "trajectories.heading": _tensor("float32", ["N_states"], "native observed heading", mask="trajectories.heading_valid"),
        "trajectories.velocity_xy": _tensor("float32", ["N_states", "2"], "complete native planar velocity only", mask="trajectories.velocity_valid"),
        "trajectories.acceleration_xyz": _tensor("float32", ["N_states", "3"], "complete native acceleration only", mask="trajectories.acceleration_valid"),
        "signals.position_xyz": _tensor("float64", ["N_signals", "3"], "trajectory-native signal x/y and nullable z", mask="signals.xy_valid and signals.z_valid"),
        "maps.reference_only": _tensor("bool", ["B"], "canonical map is provenance-backed reference rather than inline geometry"),
    }
    if interface_version in {
        MODEL_INPUT_VERSION_V1_0_2,
        MODEL_INPUT_VERSION_V1_1_0,
    }:
        cooperative["objects.coordinate_frame_index"] = _tensor(
            "int64",
            ["N_objects"],
            "object row to exact source Box3D.frame_id in coordinate_frames.frame_ids",
        )
    if interface_version in {
        MODEL_INPUT_VERSION_V1_0_1,
        MODEL_INPUT_VERSION_V1_0_2,
        MODEL_INPUT_VERSION_V1_1_0,
    }:
        cooperative["signals.coordinate_frame_index"] = _tensor(
            "int64",
            ["N_signals"],
            "signal row to exact authoritative canonical frame in coordinate_frames.frame_ids",
        )
        trajectory["trajectories.coordinate_frame_index"] = _tensor(
            "int64",
            ["N_states"],
            "state row to corresponding native track coordinate_frame_id interned in coordinate_frames.frame_ids",
        )
        trajectory["signals.coordinate_frame_index"] = _tensor(
            "int64",
            ["N_signals"],
            "trajectory-native signal row to exact signal.frame_id interned in coordinate_frames.frame_ids",
        )
    if interface_version == MODEL_INPUT_VERSION_V1_1_0:
        cooperative["cameras.optical_to_sensor_basis"] = _tensor(
            "float64",
            ["N_camera", "3", "3"],
            (
                "authenticated O(3) basis mapping normalized optical rays into "
                "the physical camera sensor frame; never a TransformGraph edge"
            ),
            mask="cameras.optical_to_sensor_basis_valid",
        )
        cooperative["cameras.optical_to_sensor_basis_valid"] = _tensor(
            "bool",
            ["N_camera"],
            "must be true for every packed camera; legacy bare cameras fail closed",
        )
    schema_id = {
        MODEL_INPUT_VERSION_V1_0_0: MODEL_INPUT_SCHEMA_ID_V1_0_0,
        MODEL_INPUT_VERSION_V1_0_1: MODEL_INPUT_SCHEMA_ID_V1_0_1,
        MODEL_INPUT_VERSION_V1_0_2: MODEL_INPUT_SCHEMA_ID_V1_0_2,
        MODEL_INPUT_VERSION_V1_1_0: MODEL_INPUT_SCHEMA_ID_V1_1_0,
    }[interface_version]
    batches: dict[str, Any] = {
        "CooperativeBatch": {"tensors": cooperative},
        "TrajectoryBatch": {"tensors": trajectory},
    }
    if interface_version in {
        MODEL_INPUT_VERSION_V1_0_1,
        MODEL_INPUT_VERSION_V1_0_2,
        MODEL_INPUT_VERSION_V1_1_0,
    }:
        coordinate_frame_table = {
            "field": "coordinate_frames.frame_ids",
            "value_type": "exact non-empty canonical string",
            "ordering_policy_id": COORDINATE_FRAME_ORDERING_POLICY_ID,
            "ordering": "unique exact strings sorted by Unicode code-point order",
            "sentinel": None,
        }
        batches = {
            name: {
                "coordinate_frame_table": coordinate_frame_table,
                **definition,
            }
            for name, definition in batches.items()
        }
    result: dict[str, Any] = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": schema_id,
        "title": "GeoProof-V2X Model Input Interface v1",
        "type": "object",
        "interface_version": interface_version,
        "dataset_contract_version": "1.5",
        "byte_serialization": {
            "encoding": "UTF-8",
            "byte_order_mark": False,
            "line_ending": "CRLF",
        },
        "root_union": ["CooperativeBatch", "TrajectoryBatch"],
        "defaults": {"T_hist": DEFAULT_T_HIST, "A_max": DEFAULT_A_MAX, "C_max": DEFAULT_C_MAX},
        "observation_status_codes": {
            item.name.lower(): int(item) for item in ObservationStatus
        },
        "rules": {
            "padding": "left history only; never duplicate current scene or fabricate timestamps",
            "capacity": "exceeding A_max or C_max fails closed; silent truncation forbidden",
            "unknown_transforms": "identity storage placeholder permitted only with false validity mask",
            "unknown_classes": "explicit class id 0; never background",
            "provenance": "every major packed row resolves by stable integer into a batch-level provenance table",
            "payloads": "strict deterministic decode; no raw rewrite, inferred repair, random augmentation, voxelization, or encoder; binary_compressed PCD obeys its declared compressed slice and only the versioned all-zero undeclared-tail exception",
            "nullable_trajectory_fields": "zero placeholder is valid only with the corresponding false validity mask",
            "device": "portable torch.Tensor.to(device); no CUDA-only API",
        },
        "batches": batches,
        "provenance_record_fields": [
            "canonical_uid",
            "dataset_id",
            "split",
            "root_uid",
            "time_identity",
            "time_seconds",
            "agent_id",
            "sensor_id",
            "source_annotation_id",
            "raw_artifacts",
            "source_ids",
            "integrity_dispositions",
            "supervision_origin",
            "payload_compatibility",
        ],
        "payload_compatibility_fields": [
            "policy_id",
            "storage_format",
            "disposition",
            "raw_data_ref",
            "raw_sha256",
            "raw_file_size_bytes",
            "declared_compressed_size",
            "declared_uncompressed_size",
            "tail_length",
        ],
        "payload_compatibility_policies": {
            PCD_ZERO_TAIL_POLICY_ID: {
                "declared_payload_only": True,
                "accepted_trailing_bytes": "all bytes must equal 0x00",
                "terminology": "undeclared zero-valued transport tail",
                "raw_rewrite": False,
                "nonzero_tail": "fail_closed",
            }
        },
    }
    if interface_version == MODEL_INPUT_VERSION_V1_1_0:
        result["rules"]["camera_geometry"] = (
            "Model Input 1.1.0 requires exactly one authenticated camera-geometry "
            "descriptor and one authenticated pinhole-ready distortion/pixel-domain "
            "descriptor per camera; optical_to_sensor_basis is applied to every "
            "pinhole ray and is never inserted into the proper-SE(3) transform graph; "
            "unknown, raw-distorted, and legacy bare cameras fail closed"
        )
        result["camera_geometry_descriptor"] = {
            "descriptor_version": CAMERA_GEOMETRY_DESCRIPTOR_VERSION,
            "schema_id": CAMERA_GEOMETRY_SCHEMA_ID,
            "cardinality": "exactly_one_per_camera_observation",
            "legacy_bare_camera": "fail_closed",
        }
        result["camera_distortion_descriptor"] = {
            "descriptor_version": CAMERA_DISTORTION_DESCRIPTOR_VERSION,
            "schema_id": CAMERA_DISTORTION_SCHEMA_ID,
            "cardinality": "exactly_one_per_camera_observation",
            "required_projection_disposition": "pinhole_projection_ready",
            "unknown_pixel_domain": "fail_closed",
        }
        result["camera_record_sidecar_binding"] = {
            "carrier": "cameras.records[N_camera]",
            "geometry_payload_field": "camera_geometry_payload_json",
            "geometry_digest_field": "camera_geometry_sha256",
            "distortion_payload_field": "camera_distortion_payload_json",
            "distortion_digest_field": "camera_distortion_sha256",
            "payload_encoding": "canonical_json_utf8_exact_bytes",
            "validation": (
                "recompute both SHA-256 digests; parse under the routed observation "
                "identity and physical frame; require exact equality with the packed "
                "basis, convention, descriptor versions, distortion model, pixel "
                "domain, and pinhole-readiness disposition; require both sidecar "
                "digests in the cooperative sample identity commitment"
            ),
            "hostile_mutation_disposition": "fail_closed",
        }
        result["downstream_compatibility"] = {
            "world_ledger_interface_0_1_1_requiring_model_input_1_0_2": (
                "incompatible_new_downstream_interface_required"
            ),
            "m2e_frozen_science_and_checkpoints_requiring_model_input_1_0_2": (
                "incompatible_fresh_scientific_validation_required"
            ),
            "legacy_checkpoint_resume_into_1_1_0": "forbidden",
        }
    return result


def write_model_input_spec(
    path: str | Path,
    *,
    interface_version: str = MODEL_INPUT_VERSION,
) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(
        model_input_spec(interface_version), indent=2, sort_keys=True, ensure_ascii=False
    )
    destination.write_bytes((text.replace("\n", "\r\n") + "\r\n").encode("utf-8"))


__all__ = [
    "MODEL_INPUT_SCHEMA_ID",
    "MODEL_INPUT_SCHEMA_ID_V1_0_0",
    "MODEL_INPUT_SCHEMA_ID_V1_0_1",
    "MODEL_INPUT_SCHEMA_ID_V1_0_2",
    "MODEL_INPUT_SCHEMA_ID_V1_1_0",
    "model_input_spec",
    "write_model_input_spec",
]
