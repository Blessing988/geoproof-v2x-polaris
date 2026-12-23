"""Verified, model-free primitives shared by OpenCOOD-family adapters.

This module deliberately contains only behavior whose semantics are common
across the audited releases.  Dataset-specific receiver protocols, integrity
rules, sensor inventories, tracking claims, and box policies remain in the
individual adapters.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from geoproof.contracts.serialization import file_sha256
from geoproof.contracts.v1_4_1 import (
    AgentFrame,
    AgentRole,
    CapabilityMask,
    CooperationMode,
    LocalObjectAnnotation,
    MetadataEncodingDescriptor,
    ProvenanceRef,
    SensorDescriptor,
    SensorModality,
    SensorObservation,
    SupervisionOrigin,
    SynchronizationDescriptor,
    TemporalRegime,
    WorldObject,
)
from geoproof.exceptions import AdapterValidationError, MissingAssetError
from geoproof.metadata.safe_yaml import DecodedYaml, load_bounded_yaml


@dataclass(frozen=True, slots=True)
class FamilyFrameKey:
    """A native frame selected from a dataset's authoritative reference agent."""

    split: str
    scenario_id: str
    frame_token: str


@dataclass(frozen=True, slots=True)
class DecodedAgentRecord:
    agent_id: str
    metadata_path: Path
    decoded: DecodedYaml


def validate_split_request(
    requested: Iterable[str] | None, supported: Sequence[str], *, dataset_id: str
) -> tuple[str, ...]:
    result = tuple(requested) if requested is not None else tuple(supported)
    unknown = set(result) - set(supported)
    if unknown:
        raise AdapterValidationError(
            f"Unknown requested {dataset_id} splits: {sorted(unknown)}"
        )
    return result


def sorted_scenario_roots(dataset_root: Path, split: str) -> tuple[Path, ...]:
    split_root = dataset_root / split
    if not split_root.exists():
        return ()
    return tuple(sorted(path for path in split_root.iterdir() if path.is_dir()))


def sorted_agent_roots(scenario_root: Path) -> tuple[Path, ...]:
    result = tuple(sorted(path for path in scenario_root.iterdir() if path.is_dir()))
    if not result:
        raise AdapterValidationError(f"Scenario has no agents: {scenario_root}")
    return result


def reference_frame_tokens(
    scenario_root: Path,
    reference_agent_id: str,
    *,
    metadata_suffix: str = ".yaml",
) -> tuple[str, ...]:
    """Mirror OpenCOOD's scenario-length rule without assuming agent parity."""

    reference_root = scenario_root / reference_agent_id
    if not reference_root.is_dir():
        raise AdapterValidationError(
            f"Reference agent {reference_agent_id!r} is absent from {scenario_root}"
        )
    return tuple(
        path.stem
        for path in sorted(reference_root.glob(f"*{metadata_suffix}"))
        if not path.name.endswith(f"_additional{metadata_suffix}")
    )


def decode_synchronized_agent_records(
    scenario_root: Path,
    frame_token: str,
    *,
    agent_ids: Iterable[str] | None = None,
) -> tuple[DecodedAgentRecord, ...]:
    roots_by_id = {path.name: path for path in sorted_agent_roots(scenario_root)}
    selected = tuple(sorted(agent_ids)) if agent_ids is not None else tuple(roots_by_id)
    result: list[DecodedAgentRecord] = []
    for agent_id in selected:
        agent_root = roots_by_id.get(agent_id)
        if agent_root is None:
            raise MissingAssetError(
                f"Agent {agent_id!r} is absent from synchronized scene {scenario_root}"
            )
        metadata_path = agent_root / f"{frame_token}.yaml"
        if not metadata_path.is_file() or metadata_path.stat().st_size <= 0:
            raise MissingAssetError(
                f"Agent {agent_id!r} lacks synchronized metadata {metadata_path}"
            )
        decoded = load_bounded_yaml(metadata_path)
        if not isinstance(decoded.value, Mapping):
            raise AdapterValidationError(f"Metadata is not a mapping: {metadata_path}")
        result.append(DecodedAgentRecord(agent_id, metadata_path, decoded))
    return tuple(result)


def opencood_reference_receiver_id(agent_ids: Iterable[str]) -> str:
    """Reproduce pinned OpenCOOD evaluation ordering for signed integer IDs."""

    ordered = sorted(agent_ids)
    if not ordered:
        raise AdapterValidationError("Cannot select an OpenCOOD receiver without agents")
    try:
        numeric = [int(agent_id) for agent_id in ordered]
    except ValueError as error:
        raise AdapterValidationError(
            "Pinned OpenCOOD receiver ordering requires signed integer agent IDs"
        ) from error
    if numeric[0] < 0:
        ordered = ordered[1:] + ordered[:1]
    return ordered[0]


def cooperation_mode(
    roles: Mapping[str, AgentRole], receiver_id: str
) -> CooperationMode:
    role_values = tuple(roles.values())
    receiver_role = roles.get(receiver_id)
    if receiver_role is None:
        raise AdapterValidationError(f"Receiver {receiver_id!r} is not an agent")
    if len(role_values) == 1:
        return (
            CooperationMode.SOLO_I
            if receiver_role is AgentRole.INFRASTRUCTURE
            else CooperationMode.SOLO_V
        )
    if all(role is AgentRole.VEHICLE for role in role_values):
        return CooperationMode.V2V
    if all(role is AgentRole.INFRASTRUCTURE for role in role_values):
        return CooperationMode.I2I
    return CooperationMode.IC if receiver_role is AgentRole.INFRASTRUCTURE else CooperationMode.VC


def signed_agent_role(
    agent_id: str,
    metadata: Mapping[str, Any],
    *,
    declared_key: str | None,
    dataset_id: str,
    infrastructure_when_negative: bool = True,
) -> AgentRole:
    signed_infrastructure = int(agent_id) < 0 if infrastructure_when_negative else False
    if declared_key is not None and declared_key in metadata:
        declared = bool(metadata[declared_key])
        if declared != signed_infrastructure:
            raise AdapterValidationError(
                f"{dataset_id} agent {agent_id!r} has inconsistent "
                f"{declared_key} metadata {metadata[declared_key]!r}"
            )
    return AgentRole.INFRASTRUCTURE if signed_infrastructure else AgentRole.VEHICLE


def require_pose6(metadata: Mapping[str, Any], source: Path) -> tuple[float, ...]:
    pose = np.asarray(metadata.get("lidar_pose"), dtype=np.float64)
    if pose.shape != (6,) or not np.isfinite(pose).all():
        raise AdapterValidationError(f"Invalid lidar_pose in {source}")
    return tuple(float(value) for value in pose)


def require_transform4(metadata: Mapping[str, Any], source: Path) -> np.ndarray:
    pose = np.asarray(metadata.get("lidar_pose"), dtype=np.float64)
    if pose.shape != (4, 4) or not np.isfinite(pose).all():
        raise AdapterValidationError(f"Invalid 4x4 lidar_pose in {source}")
    return pose


def finite_matrix(value: Any, shape: tuple[int, int], name: str) -> np.ndarray:
    matrix = np.asarray(value, dtype=np.float64)
    if matrix.shape != shape or not np.isfinite(matrix).all():
        raise AdapterValidationError(
            f"{name} must be a finite {shape[0]}x{shape[1]} matrix"
        )
    return matrix


def optional_finite_float(value: Any) -> float | None:
    if value is None:
        return None
    result = float(value)
    if not math.isfinite(result):
        raise AdapterValidationError("Timestamp is not finite")
    return result


def raw_ref(root: Path, path: Path, *, dataset_id: str) -> str:
    try:
        relative = path.resolve().relative_to(root.resolve())
    except ValueError as error:
        raise AdapterValidationError(
            f"Raw path escapes declared {dataset_id} root: {path}"
        ) from error
    return relative.as_posix()


def require_payload(path: Path, label: str, *, dataset_id: str) -> None:
    if not path.is_file() or path.stat().st_size <= 0:
        raise MissingAssetError(f"Required {dataset_id} {label} payload is absent/empty: {path}")


def payload_provenance(
    root: Path,
    path: Path,
    source_id: str,
    *,
    dataset_id: str,
    hash_payload: bool,
) -> ProvenanceRef:
    return ProvenanceRef(
        source_id=source_id,
        uri=raw_ref(root, path, dataset_id=dataset_id),
        sha256=file_sha256(path) if hash_payload else None,
    )


def metadata_encoding(
    decoded: DecodedYaml,
    *,
    encoding_id: str,
    decoder_policy_digest: str,
) -> MetadataEncodingDescriptor:
    return MetadataEncodingDescriptor(
        format="YAML",
        encoding_id=encoding_id,
        observed_tags_or_types=decoded.python_tags_seen,
        decoder_id="geoproof.metadata.safe_yaml",
        decoder_version="1.0.0",
        decoder_policy_digest=decoder_policy_digest,
        unknown_tag_behavior="fail",
        source_digest=decoded.source_sha256,
        decoded=True,
    )


def frame_synchronization(
    metadata: Mapping[str, Any],
    *,
    regime: TemporalRegime,
    nominal_rate_hz: float | None,
    precise_timestamp: bool,
) -> SynchronizationDescriptor:
    timestamp = optional_finite_float(metadata.get("timestamp")) if precise_timestamp else None
    return SynchronizationDescriptor(
        reference_clock=None,
        temporal_regime=regime,
        hardware_synced=None,
        posthoc_matched=False,
        nominal_rate_hz=nominal_rate_hz,
        sensor_timestamp=timestamp,
        annotation_timestamp=timestamp,
        reference_timestamp=timestamp,
        delta_t_seconds=0.0 if timestamp is not None else None,
        pairing_time_error_seconds=0.0,
        frame_offset=0,
        sync_quality=1.0,
    )


def lidar_observation(
    *,
    dataset_root: Path,
    dataset_id: str,
    split: str,
    scenario_id: str,
    frame_token: str,
    agent_id: str,
    path: Path,
    frame_id: str,
    point_feature_schema: tuple[str, ...],
    synchronization: SynchronizationDescriptor,
    encoding: MetadataEncodingDescriptor,
    metadata_source: ProvenanceRef,
    source_id: str,
    hash_payloads: bool,
) -> SensorObservation:
    require_payload(path, "LiDAR", dataset_id=dataset_id)
    return SensorObservation(
        observation_id=f"{split}:{scenario_id}:{frame_token}:{agent_id}:lidar",
        sensor_id="lidar",
        agent_id=agent_id,
        modality=SensorModality.LIDAR,
        data_ref=raw_ref(dataset_root, path, dataset_id=dataset_id),
        frame_id=frame_id,
        synchronization=synchronization,
        descriptor=SensorDescriptor(
            point_feature_schema=point_feature_schema,
            metadata_mask={"point_feature_schema": True},
        ),
        intrinsic=None,
        extrinsic_sensor_to_agent=None,
        unsafe_or_opaque_metadata_encoding=encoding,
        provenance=(
            payload_provenance(
                dataset_root,
                path,
                source_id,
                dataset_id=dataset_id,
                hash_payload=hash_payloads,
            ),
            metadata_source,
        ),
    )


def annotation_row_provenance(
    source: ProvenanceRef,
    *,
    source_id: str,
    collection_key: str,
    agent_id: str,
    raw_object_id: str,
    annotation_uid: str,
) -> ProvenanceRef:
    escaped_id = raw_object_id.replace("~", "~0").replace("/", "~1")
    uri = None if source.uri is None else f"{source.uri}#{collection_key}/{escaped_id}"
    return ProvenanceRef(
        source_id=source_id,
        uri=uri,
        revision=source.revision,
        sha256=source.sha256,
        note=(
            f"source_agent_id={agent_id}; source_annotation_id={raw_object_id}; "
            f"annotation_uid={annotation_uid}"
        ),
    )


def local_annotation(
    world_object: WorldObject,
    *,
    annotation_uid: str,
    agent_id: str,
    raw_object_id: str,
    source_sensor_id: str,
    track_id: str | None,
    provenance: ProvenanceRef,
) -> LocalObjectAnnotation:
    return LocalObjectAnnotation(
        annotation_uid=annotation_uid,
        source_agent_id=agent_id,
        object_id=raw_object_id,
        track_id=track_id,
        raw_class=world_object.raw_class,
        canonical_class=world_object.canonical_class,
        box3d=world_object.box3d,
        timestamp=world_object.box_timestamp,
        source_sensor_id=source_sensor_id,
        source_annotation_id=raw_object_id,
        supervision_origin=SupervisionOrigin.NATIVE,
        provenance=(provenance,),
    )


def same_object_geometry(
    left: WorldObject,
    right: WorldObject,
    *,
    center_atol: float = 1e-5,
    size_atol: float = 1e-5,
    orientation_atol: float = 1e-6,
) -> bool:
    return (
        left.canonical_class == right.canonical_class
        and np.allclose(left.box3d.center_xyz, right.box3d.center_xyz, atol=center_atol)
        and np.allclose(left.box3d.size_lwh, right.box3d.size_lwh, atol=size_atol)
        and np.allclose(
            left.box3d.orientation.quaternion_xyzw,
            right.box3d.orientation.quaternion_xyzw,
            atol=orientation_atol,
        )
    )


def associate_frame_local_object(
    destination: dict[str, WorldObject],
    candidate: WorldObject,
    *,
    association_key: str,
    agent_id: str,
    annotation_uid: str,
    frame_token: str,
    association_source_id: str,
    adapter_version: str,
    geometry_equivalent: Callable[[WorldObject, WorldObject], bool] = same_object_geometry,
) -> None:
    """Associate only within a logical frame and fail closed on disagreement."""

    existing = destination.get(association_key)
    if existing is None:
        destination[association_key] = candidate
        return
    if not geometry_equivalent(existing, candidate):
        raise AdapterValidationError(
            f"Conflicting cooperative annotations for object {association_key!r}"
        )
    source_agent_ids = tuple(
        sorted(set(existing.state.get("source_agent_ids", ())) | {agent_id})
    )
    source_annotation_uids = tuple(
        sorted(
            set(existing.state.get("source_annotation_uids", ())) | {annotation_uid}
        )
    )
    association = ProvenanceRef(
        source_id=association_source_id,
        revision=adapter_version,
        note=(
            f"Associated {len(source_annotation_uids)} native rows by exact "
            f"within-frame dataset_object_id={association_key}"
        ),
    )
    native = tuple(
        item for item in existing.provenance if item.source_id != association_source_id
    )
    by_identity = {
        (item.source_id, item.uri or "", item.revision or "", item.sha256 or "", item.note or ""): item
        for item in native + candidate.provenance + (association,)
    }
    destination[association_key] = replace(
        existing,
        state={
            **dict(existing.state),
            "source_agent_ids": source_agent_ids,
            "source_annotation_uids": source_annotation_uids,
            "source_frame_token": frame_token,
            "association_method": "exact_within_frame_dataset_object_id",
        },
        provenance=tuple(by_identity[key] for key in sorted(by_identity)),
        supervision_origin=SupervisionOrigin.DERIVED_MATCHING,
    )


def derive_capabilities(
    *,
    agents: Sequence[AgentFrame],
    world_objects: Sequence[WorldObject],
    roles: Mapping[str, AgentRole],
    has_precise_timestamps: bool,
    has_track_ids: bool,
    has_persistent_dataset_object_ids: bool,
    can_derive_visibility: bool,
) -> CapabilityMask:
    has_camera = any(
        sensor.modality is SensorModality.CAMERA
        for agent in agents
        for sensor in agent.sensors
    )
    local_count = sum(len(agent.local_objects) for agent in agents)
    return CapabilityMask(
        has_camera=has_camera,
        has_lidar=all(
            any(sensor.modality is SensorModality.LIDAR for sensor in agent.sensors)
            for agent in agents
        ),
        has_camera_intrinsics=has_camera
        and all(
            sensor.intrinsic is not None
            for agent in agents
            for sensor in agent.sensors
            if sensor.modality is SensorModality.CAMERA
        ),
        has_sensor_extrinsics=has_camera
        and all(
            sensor.extrinsic_sensor_to_agent is not None
            for agent in agents
            for sensor in agent.sensors
            if sensor.modality is SensorModality.CAMERA
        ),
        has_agent_pose=all(agent.pose_world is not None for agent in agents),
        has_precise_timestamps=has_precise_timestamps,
        has_3d_boxes=bool(world_objects),
        has_local_boxes=local_count > 0,
        has_world_boxes=bool(world_objects),
        has_track_ids=has_track_ids,
        has_persistent_dataset_object_ids=has_persistent_dataset_object_ids,
        has_velocity=bool(world_objects)
        and all(item.velocity is not None for item in world_objects),
        can_derive_visibility=can_derive_visibility,
        can_derive_cross_agent_correspondence=any(
            item.supervision_origin is SupervisionOrigin.DERIVED_MATCHING
            for item in world_objects
        ),
        can_derive_geometric_claims=True,
        supports_v2v=sum(role is AgentRole.VEHICLE for role in roles.values()) >= 2,
        supports_v2i=len(set(roles.values())) > 1,
        supports_i2i=sum(role is AgentRole.INFRASTRUCTURE for role in roles.values()) >= 2,
        supports_mixed_agents=len(set(roles.values())) > 1,
    )
