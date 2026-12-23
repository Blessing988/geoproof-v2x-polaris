"""Tensorize canonical CooperativeScene windows without dataset branches."""

from __future__ import annotations

from collections import defaultdict
import math
from pathlib import Path
from typing import Iterable, Mapping, TypeAlias

import numpy as np
import torch

from geoproof.contracts.camera_distortion import (
    CAMERA_DISTORTION_DESCRIPTOR_VERSION,
    CAMERA_DISTORTION_PROVENANCE_PREFIX,
)
from geoproof.contracts.camera_geometry import (
    CAMERA_GEOMETRY_DESCRIPTOR_VERSION,
    CAMERA_GEOMETRY_PROVENANCE_PREFIX,
)
from geoproof.contracts.camera_readiness import (
    camera_projection_readiness_from_observation,
)
from geoproof.contracts.v1_5 import (
    AgentFrame,
    AgentRole,
    GroundTruthState,
    MapFeature,
    SensorModality,
    SensorObservation,
    SupervisionOrigin,
)
from geoproof.exceptions import ContractValidationError, TransformGraphError
from geoproof.geometry.se3 import (
    as_transform,
    invert_transform,
    rpy_to_rotation,
    rotation_to_quaternion_xyzw,
)
from geoproof.geometry.transform_graph import TransformGraph
from geoproof.model_input.identity import batch_uid
from geoproof.model_input.ontology import OntologyBuilder
from geoproof.model_input.payloads import (
    decode_camera,
    decode_lidar,
    file_sha256,
    PayloadRootKey,
    payload_root_key,
    preprocess_camera,
    resolve_data_ref,
)
from geoproof.model_input.provenance import (
    ProvenanceIndexBuilder,
    cooperative_record,
)
from geoproof.model_input.timing import CANONICAL_COLLATION, record_payload_stage
from geoproof.model_input.types import (
    AgentRoleCode,
    AgentTensors,
    BatchIdentity,
    CameraRecord,
    CameraTensors,
    CooperativeBatch,
    CooperativeWindow,
    CoordinateFrameTable,
    LidarRecord,
    LidarTensors,
    MapFeatureRecord,
    MapTensors,
    MODEL_INPUT_VERSION_V1_1_0,
    ModelInputConfig,
    ModalityCode,
    ObjectTensors,
    ObservationRecord,
    ObservationStatus,
    PayloadCompatibilityProvenance,
    SignalRecord,
    SignalTensors,
    SupervisionOriginCode,
    TemporalTensors,
    TrackRecord,
    TransformTensors,
    validate_capacity,
)


PAIRWISE_DIRECTION = (
    "pairwise_transform[b,t,i,j] maps homogeneous column vectors from "
    "canonical agent index i into canonical agent index j"
)
PayloadRootSelector: TypeAlias = str | PayloadRootKey


def _stack_or_empty(
    values: list[torch.Tensor],
    shape: tuple[int, ...],
    *,
    dtype: torch.dtype,
) -> torch.Tensor:
    if values:
        return torch.stack(values)
    return torch.empty(shape, dtype=dtype)


def _tensor_or_empty(
    values: list[object],
    shape: tuple[int, ...],
    *,
    dtype: torch.dtype,
) -> torch.Tensor:
    if values:
        return torch.tensor(values, dtype=dtype)
    return torch.empty(shape, dtype=dtype)


def _role_code(role: AgentRole) -> AgentRoleCode:
    if role is AgentRole.VEHICLE:
        return AgentRoleCode.VEHICLE
    if role is AgentRole.INFRASTRUCTURE:
        return AgentRoleCode.INFRASTRUCTURE
    raise ContractValidationError(f"Unsupported physical agent role {role!r}")


def _modality_code(modality: SensorModality) -> ModalityCode:
    return {
        SensorModality.CAMERA: ModalityCode.CAMERA,
        SensorModality.LIDAR: ModalityCode.LIDAR,
        SensorModality.RADAR: ModalityCode.RADAR,
        SensorModality.OTHER: ModalityCode.OTHER,
    }[modality]


def _modality_absence_index(modality: SensorModality) -> int:
    return int(_modality_code(modality)) - 1


def _origin_code(origin: SupervisionOrigin) -> SupervisionOriginCode:
    return {
        SupervisionOrigin.NATIVE: SupervisionOriginCode.NATIVE,
        SupervisionOrigin.DERIVED_GEOMETRY: SupervisionOriginCode.DERIVED_GEOMETRY,
        SupervisionOrigin.DERIVED_MATCHING: SupervisionOriginCode.DERIVED_MATCHING,
        SupervisionOrigin.SYNTHETIC_INTERVENTION: SupervisionOriginCode.SYNTHETIC_INTERVENTION,
        SupervisionOrigin.PSEUDO_LABEL: SupervisionOriginCode.PSEUDO_LABEL,
    }[origin]


def _native_time_identity(scene: object) -> str | None:
    raw_ids = getattr(getattr(scene, "provenance"), "raw_record_ids", {})
    timestamp_items = tuple(
        (str(key), str(value))
        for key, value in sorted(raw_ids.items())
        if "timestamp" in str(key).lower()
    )
    if timestamp_items:
        return "|".join(f"{key}={value}" for key, value in timestamp_items)
    return None


def _sync_regimes(scene: object) -> str | None:
    regimes = sorted(
        {
            sensor.synchronization.temporal_regime.value
            for agent in getattr(scene, "agents")
            for sensor in agent.sensors
        }
    )
    return "+".join(regimes) if regimes else None


def _agent_union(window: CooperativeWindow) -> tuple[str, ...]:
    roles: dict[str, AgentRole] = {}
    for scene in window.scenes:
        if scene is None:
            continue
        for agent in scene.agents:
            previous = roles.setdefault(agent.agent_id, agent.role)
            if previous is not agent.role:
                raise ContractValidationError(
                    f"Agent role changes inside one temporal window: {agent.agent_id}"
                )
    return tuple(sorted(roles, key=lambda agent_id: (roles[agent_id].value, agent_id)))


def _sensor_to_agent(
    scene: object,
    agent: AgentFrame,
    sensor: SensorObservation,
) -> tuple[np.ndarray, bool, str | None]:
    explicit = sensor.extrinsic_sensor_to_agent
    if explicit is not None:
        return (
            as_transform(np.asarray(explicit.transform_4x4, dtype=np.float64)),
            True,
            explicit.calibration_id,
        )
    graph = TransformGraph(getattr(scene, "transform_graph"))
    try:
        resolved = graph.resolve(sensor.frame_id, agent.pose_frame_id)
    except TransformGraphError:
        return np.eye(4, dtype=np.float64), False, None
    return resolved.matrix, True, "+".join(resolved.edge_ids) or "same-frame"


def _sensor_transforms(
    scene: object,
    agent: AgentFrame,
    sensor: SensorObservation,
) -> tuple[np.ndarray, bool, np.ndarray, bool, str | None]:
    sensor_to_agent, sensor_to_agent_valid, calibration_id = _sensor_to_agent(
        scene, agent, sensor
    )
    if sensor_to_agent_valid and agent.pose_world is not None:
        agent_to_world = as_transform(np.asarray(agent.pose_world, dtype=np.float64))
        sensor_to_world = agent_to_world @ sensor_to_agent
        return sensor_to_agent, True, sensor_to_world, True, calibration_id
    return (
        sensor_to_agent,
        sensor_to_agent_valid,
        np.eye(4, dtype=np.float64),
        False,
        calibration_id,
    )


def _orientation_quaternion(orientation: object) -> tuple[float, float, float, float]:
    quaternion = getattr(orientation, "quaternion_xyzw")
    if quaternion is not None:
        return tuple(float(value) for value in quaternion)
    rpy = getattr(orientation, "roll_pitch_yaw")
    if rpy is None:
        raise ContractValidationError("Canonical box orientation has no representation")
    return rotation_to_quaternion_xyzw(rpy_to_rotation(*rpy))


def _target_safety(scene: object) -> None:
    hidden_states = {GroundTruthState.HIDDEN, GroundTruthState.UNRELEASED}
    unavailable = any(
        item.state in hidden_states for item in getattr(scene, "ground_truth_availability")
    )
    if (
        getattr(scene, "evaluation_protocol").hidden_test_gt or unavailable
    ) and (
        getattr(scene, "world_objects")
        or any(agent.local_objects for agent in getattr(scene, "agents"))
    ):
        raise ContractValidationError(
            "Hidden or unreleased ground truth cannot emit model targets"
        )


def _validate_payload_root_bindings(
    windows: tuple[CooperativeWindow, ...],
    dataset_roots: Mapping[PayloadRootSelector, Path],
) -> None:
    """Reject ambiguous dataset-family roots before any payload is decoded."""

    keys_by_dataset: dict[str, set[PayloadRootKey]] = defaultdict(set)
    for window in windows:
        for scene in window.scenes:
            if scene is not None:
                key = payload_root_key(scene)
                keys_by_dataset[key[0]].add(key)
    for dataset_id, required in keys_by_dataset.items():
        missing_exact = sorted(key for key in required if key not in dataset_roots)
        if len(required) > 1 and missing_exact:
            raise ContractValidationError(
                "Multiple canonical payload roots for dataset "
                f"{dataset_id!r} require exact bindings; missing {missing_exact}"
            )
        if len(required) == 1 and missing_exact and dataset_id not in dataset_roots:
            raise ContractValidationError(
                "No payload root registered for canonical selector "
                f"{missing_exact[0]}"
            )


def _payload_root_for_scene(
    scene: object,
    dataset_roots: Mapping[PayloadRootSelector, Path],
) -> Path:
    key = payload_root_key(scene)
    root = dataset_roots.get(key)
    if root is None:
        root = dataset_roots.get(key[0])
    if root is None:
        raise ContractValidationError(f"No payload root registered for {key}")
    return root


def _cooperative_coordinate_frame_table(
    windows: tuple[CooperativeWindow, ...],
) -> CoordinateFrameTable:
    """Intern every exact canonical context/annotation geometry frame."""

    return CoordinateFrameTable.from_frame_ids(
        frame_id
        for window in windows
        for scene in window.scenes
        if scene is not None
        for frame_id in (
            *(item.box3d.frame_id for item in scene.world_objects),
            *(
                item.box3d.frame_id
                for agent in scene.agents
                for item in agent.local_objects
            ),
            *(signal.frame_id for signal in scene.traffic_signals),
            *(
                (scene.map_data.coordinate_frame_id,)
                if scene.map_data is not None
                else ()
            ),
        )
    )


def build_cooperative_batch(
    windows: Iterable[CooperativeWindow],
    *,
    dataset_roots: Mapping[PayloadRootSelector, Path],
    config: ModelInputConfig = ModelInputConfig(),
) -> CooperativeBatch:
    """Build the canonical batch, optionally exposing exclusive collation time."""

    with record_payload_stage(CANONICAL_COLLATION):
        return _build_cooperative_batch(
            windows,
            dataset_roots=dataset_roots,
            config=config,
        )


def _build_cooperative_batch(
    windows: Iterable[CooperativeWindow],
    *,
    dataset_roots: Mapping[PayloadRootSelector, Path],
    config: ModelInputConfig = ModelInputConfig(),
) -> CooperativeBatch:
    selected_windows = tuple(windows)
    if not selected_windows:
        raise ContractValidationError("Cannot construct an empty CooperativeBatch")
    if any(len(window.scenes) != config.cooperative_window.t_hist for window in selected_windows):
        raise ContractValidationError("Window length disagrees with configured T_hist")
    if any(
        window.policy_id != config.cooperative_window.policy_id
        for window in selected_windows
    ):
        raise ContractValidationError(
            "Window policy ID disagrees with configured cooperative policy"
        )
    _validate_payload_root_bindings(selected_windows, dataset_roots)
    coordinate_frames = _cooperative_coordinate_frame_table(selected_windows)
    frame_index_by_id = coordinate_frames.index_by_frame_id()

    batch_size = len(selected_windows)
    time_size = config.cooperative_window.t_hist
    agent_size = config.a_max
    temporal_valid = torch.zeros((batch_size, time_size), dtype=torch.bool)
    precise_valid = torch.zeros_like(temporal_valid)
    reference_timestamp = torch.zeros((batch_size, time_size), dtype=torch.float64)
    ordinal_valid = torch.zeros_like(temporal_valid)
    ordinal_position = torch.zeros((batch_size, time_size), dtype=torch.int64)
    scene_uid_table: list[tuple[str | None, ...]] = []
    native_time_table: list[tuple[str | None, ...]] = []
    regime_table: list[tuple[str | None, ...]] = []

    agent_valid = torch.zeros((batch_size, time_size, agent_size), dtype=torch.bool)
    agent_role = torch.zeros((batch_size, agent_size), dtype=torch.int8)
    receiver_mask = torch.zeros_like(agent_valid)
    physical_mask = torch.zeros_like(agent_valid)
    intentional_absence = torch.zeros(
        (batch_size, time_size, agent_size, 4), dtype=torch.bool
    )
    uid_tables: list[tuple[str | None, ...]] = []

    agent_to_world = torch.eye(4, dtype=torch.float64).repeat(
        batch_size, time_size, agent_size, 1, 1
    )
    agent_to_world_valid = torch.zeros_like(agent_valid)
    world_to_agent = agent_to_world.clone()
    world_to_agent_valid = torch.zeros_like(agent_valid)
    pairwise = torch.eye(4, dtype=torch.float64).repeat(
        batch_size, time_size, agent_size, agent_size, 1, 1
    )
    pairwise_valid = torch.zeros(
        (batch_size, time_size, agent_size, agent_size), dtype=torch.bool
    )

    provenance = ProvenanceIndexBuilder()
    ontology = OntologyBuilder(config.ontology_policy_id)
    observations: list[ObservationRecord] = []
    camera_images: list[torch.Tensor] = []
    camera_indices: list[tuple[int, int, int, int]] = []
    camera_raw_intrinsics: list[torch.Tensor] = []
    camera_model_intrinsics: list[torch.Tensor] = []
    camera_intrinsic_valid: list[bool] = []
    camera_optical_to_sensor_basis: list[torch.Tensor] = []
    camera_optical_to_sensor_basis_valid: list[bool] = []
    camera_sensor_to_agent: list[torch.Tensor] = []
    camera_sensor_to_agent_valid: list[bool] = []
    camera_sensor_to_world: list[torch.Tensor] = []
    camera_sensor_to_world_valid: list[bool] = []
    camera_records: list[CameraRecord] = []

    lidar_xyz: list[torch.Tensor] = []
    lidar_point_valid: list[torch.Tensor] = []
    lidar_point_observation_index: list[torch.Tensor] = []
    native_feature_values: list[torch.Tensor] = []
    native_feature_point_index: list[torch.Tensor] = []
    native_feature_name_index: list[torch.Tensor] = []
    native_feature_names: list[str] = []
    native_feature_name_to_index: dict[str, int] = {}
    lidar_observation_indices: list[tuple[int, int, int, int]] = []
    lidar_sensor_to_agent: list[torch.Tensor] = []
    lidar_sensor_to_agent_valid: list[bool] = []
    lidar_sensor_to_world: list[torch.Tensor] = []
    lidar_sensor_to_world_valid: list[bool] = []
    lidar_records: list[LidarRecord] = []
    total_points = 0

    object_boxes: list[tuple[float, ...]] = []
    object_indices: list[tuple[int, int, int, int]] = []
    object_coordinate_frame_indices: list[int] = []
    object_classes: list[int] = []
    object_class_mappings: list[int] = []
    object_track_indices: list[int] = []
    object_track_valid: list[bool] = []
    object_origins: list[int] = []
    object_provenance: list[int] = []
    object_uids: list[str] = []
    track_records: list[TrackRecord] = []
    track_maps: list[dict[str, int]] = [dict() for _ in selected_windows]

    map_geometry: list[tuple[float, float, float]] = []
    map_point_feature_index: list[int] = []
    map_type_names: list[str] = []
    map_type_to_index: dict[str, int] = {}
    map_type_index: list[int] = []
    map_records: list[MapFeatureRecord] = []
    map_reference_only = torch.zeros((batch_size, time_size), dtype=torch.bool)

    signal_positions: list[tuple[float, float, float]] = []
    signal_xy_valid: list[bool] = []
    signal_z_valid: list[bool] = []
    signal_timestamps: list[float] = []
    signal_timestamp_valid: list[bool] = []
    signal_coordinate_frame_indices: list[int] = []
    signal_states: list[str] = []
    signal_state_to_index: dict[str, int] = {}
    signal_state_indices: list[int] = []
    signal_records: list[SignalRecord] = []

    for batch_index, window in enumerate(selected_windows):
        agent_uids = _agent_union(window)
        validate_capacity(
            observed=len(agent_uids), configured=config.a_max, label="physical agent"
        )
        padded_uids = agent_uids + (None,) * (agent_size - len(agent_uids))
        uid_tables.append(padded_uids)
        agent_index = {uid: index for index, uid in enumerate(agent_uids)}
        known_roles: dict[str, AgentRole] = {}
        for scene in window.scenes:
            if scene is not None:
                known_roles.update({agent.agent_id: agent.role for agent in scene.agents})
        for uid, index in agent_index.items():
            agent_role[batch_index, index] = int(_role_code(known_roles[uid]))

        scene_row: list[str | None] = []
        time_row: list[str | None] = []
        regime_row: list[str | None] = []
        for time_index, scene in enumerate(window.scenes):
            if scene is None:
                scene_row.append(None)
                time_row.append(None)
                regime_row.append(None)
                continue
            _target_safety(scene)
            temporal_valid[batch_index, time_index] = True
            scene_row.append(scene.scene_uid)
            time_row.append(_native_time_identity(scene))
            regime_row.append(_sync_regimes(scene))
            if scene.reference_timestamp is not None:
                reference_timestamp[batch_index, time_index] = scene.reference_timestamp
                precise_valid[batch_index, time_index] = bool(
                    scene.capabilities.has_precise_timestamps
                )
            if scene.frame_index is not None:
                ordinal_position[batch_index, time_index] = scene.frame_index
                ordinal_valid[batch_index, time_index] = True

            scene_agents = {agent.agent_id: agent for agent in scene.agents}
            for uid, packed_index in agent_index.items():
                agent = scene_agents.get(uid)
                if agent is None:
                    continue
                agent_valid[batch_index, time_index, packed_index] = agent.availability.available
                physical_mask[batch_index, time_index, packed_index] = True
                receiver_mask[batch_index, time_index, packed_index] = agent.is_receiver
                for modality in agent.availability.intentional_absent_modalities:
                    intentional_absence[
                        batch_index,
                        time_index,
                        packed_index,
                        _modality_absence_index(modality),
                    ] = True
                if agent.pose_world is not None:
                    pose = torch.tensor(agent.pose_world, dtype=torch.float64)
                    agent_to_world[batch_index, time_index, packed_index] = pose
                    agent_to_world_valid[batch_index, time_index, packed_index] = True
                    inverse = torch.linalg.inv(pose)
                    world_to_agent[batch_index, time_index, packed_index] = inverse
                    world_to_agent_valid[batch_index, time_index, packed_index] = True

            for source_index in range(len(agent_uids)):
                for target_index in range(len(agent_uids)):
                    if (
                        agent_to_world_valid[batch_index, time_index, source_index]
                        and world_to_agent_valid[batch_index, time_index, target_index]
                    ):
                        pairwise[batch_index, time_index, source_index, target_index] = (
                            world_to_agent[batch_index, time_index, target_index]
                            @ agent_to_world[batch_index, time_index, source_index]
                        )
                        pairwise_valid[
                            batch_index, time_index, source_index, target_index
                        ] = True

            dataset_id = scene.provenance.dataset.dataset_id
            dataset_root = _payload_root_for_scene(scene, dataset_roots)
            for agent in sorted(scene.agents, key=lambda item: agent_index[item.agent_id]):
                packed_agent = agent_index[agent.agent_id]
                camera_slot = 0
                lidar_slot = 0
                sensors = sorted(
                    agent.sensors,
                    key=lambda item: (item.modality.value, item.sensor_id, item.observation_id),
                )
                camera_count = sum(
                    sensor.modality is SensorModality.CAMERA for sensor in sensors
                )
                validate_capacity(
                    observed=camera_count,
                    configured=config.c_max,
                    label=f"camera per agent {agent.agent_id}",
                )
                for sensor in sensors:
                    if sensor.modality not in {SensorModality.CAMERA, SensorModality.LIDAR}:
                        raise ContractValidationError(
                            f"Model-input v1 has no validated decoder for {sensor.modality.value}"
                        )
                    path = resolve_data_ref(dataset_root, sensor.data_ref)
                    s2a, s2a_valid, s2w, s2w_valid, calibration_id = _sensor_transforms(
                        scene, agent, sensor
                    )
                    raw_sha: str
                    payload_compatibility: PayloadCompatibilityProvenance | None = None
                    observation_index = len(observations)
                    if sensor.modality is SensorModality.CAMERA:
                        if config.interface_version == MODEL_INPUT_VERSION_V1_1_0:
                            projection_readiness = (
                                camera_projection_readiness_from_observation(sensor)
                            )
                            geometry_evidence = projection_readiness.geometry
                            geometry = geometry_evidence.descriptor
                            geometry_sha256 = geometry_evidence.provenance.sha256
                            geometry_payload_json = geometry_evidence.provenance.note
                            distortion = projection_readiness.distortion
                            distortion_sha256 = (
                                projection_readiness.distortion_provenance.sha256
                            )
                            distortion_payload_json = (
                                projection_readiness.distortion_provenance.note
                            )
                            if (
                                geometry_sha256 is None
                                or geometry_payload_json is None
                                or distortion_sha256 is None
                                or distortion_payload_json is None
                            ):
                                raise ContractValidationError(
                                    "Authenticated camera projection sidecar has no "
                                    "digest or canonical payload"
                                )
                            optical_basis = geometry.optical_to_sensor_basis
                            optical_basis_valid = True
                            optical_convention = geometry.optical_convention.value
                            geometry_version = geometry.descriptor_version
                            distortion_model = distortion.distortion_model.value
                            pixel_domain_state = distortion.pixel_domain_state.value
                            distortion_version = distortion.descriptor_version
                        else:
                            # Historical builders retain their original field-level
                            # semantics.  These placeholders live only in additive
                            # v1.1 dataclass fields and are excluded from frozen
                            # v1.0.x serialization/compatibility evidence.
                            optical_basis = (
                                (1.0, 0.0, 0.0),
                                (0.0, 1.0, 0.0),
                                (0.0, 0.0, 1.0),
                            )
                            optical_basis_valid = False
                            optical_convention = ""
                            geometry_version = ""
                            geometry_sha256 = ""
                            geometry_payload_json = ""
                            distortion_model = ""
                            pixel_domain_state = ""
                            distortion_version = ""
                            distortion_sha256 = ""
                            distortion_payload_json = ""
                        decoded = decode_camera(path)
                        processed = preprocess_camera(
                            decoded, config.camera_preprocessing
                        )
                        raw_sha = decoded.raw_sha256
                        intrinsic = torch.tensor(sensor.intrinsic, dtype=torch.float64)
                        model_intrinsic = intrinsic.clone()
                        model_intrinsic[0] *= processed.resize_scale_x
                        model_intrinsic[1] *= processed.resize_scale_y
                        model_intrinsic[0, 2] += processed.pad_left
                        model_intrinsic[1, 2] += processed.pad_top
                        camera_images.append(processed.rgb_chw)
                        camera_indices.append(
                            (batch_index, time_index, packed_agent, camera_slot)
                        )
                        camera_raw_intrinsics.append(intrinsic)
                        camera_model_intrinsics.append(model_intrinsic)
                        camera_intrinsic_valid.append(True)
                        camera_optical_to_sensor_basis.append(
                            torch.tensor(
                                optical_basis,
                                dtype=torch.float64,
                            )
                        )
                        camera_optical_to_sensor_basis_valid.append(
                            optical_basis_valid
                        )
                        camera_sensor_to_agent.append(torch.tensor(s2a, dtype=torch.float64))
                        camera_sensor_to_agent_valid.append(s2a_valid)
                        camera_sensor_to_world.append(torch.tensor(s2w, dtype=torch.float64))
                        camera_sensor_to_world_valid.append(s2w_valid)
                        camera_records.append(
                            CameraRecord(
                                observation_index=observation_index,
                                original_height=decoded.original_height,
                                original_width=decoded.original_width,
                                output_height=config.camera_preprocessing.output_height,
                                output_width=config.camera_preprocessing.output_width,
                                resize_scale_y=processed.resize_scale_y,
                                resize_scale_x=processed.resize_scale_x,
                                crop_top=processed.crop_top,
                                crop_left=processed.crop_left,
                                pad_top=processed.pad_top,
                                pad_bottom=processed.pad_bottom,
                                pad_left=processed.pad_left,
                                pad_right=processed.pad_right,
                                preprocessing_policy_id=config.camera_preprocessing.policy_id,
                                optical_convention=optical_convention,
                                camera_geometry_descriptor_version=geometry_version,
                                camera_geometry_sha256=geometry_sha256,
                                camera_geometry_payload_json=geometry_payload_json,
                                distortion_model=distortion_model,
                                pixel_domain_state=pixel_domain_state,
                                camera_distortion_descriptor_version=distortion_version,
                                camera_distortion_sha256=distortion_sha256,
                                camera_distortion_payload_json=distortion_payload_json,
                            )
                        )
                        sensor_slot = camera_slot
                        camera_slot += 1
                    else:
                        decoded_lidar = decode_lidar(
                            path,
                            declared_feature_schema=sensor.descriptor.point_feature_schema,
                        )
                        raw_sha = decoded_lidar.raw_sha256
                        if decoded_lidar.payload_boundary is not None:
                            boundary = decoded_lidar.payload_boundary
                            payload_compatibility = PayloadCompatibilityProvenance(
                                policy_id=boundary.policy_id,
                                storage_format=decoded_lidar.storage_format,
                                disposition=boundary.disposition,
                                raw_data_ref=sensor.data_ref,
                                raw_sha256=decoded_lidar.raw_sha256,
                                raw_file_size_bytes=decoded_lidar.raw_file_size_bytes,
                                declared_compressed_size=boundary.declared_compressed_size,
                                declared_uncompressed_size=boundary.declared_uncompressed_size,
                                tail_length=boundary.tail_length,
                            )
                        point_count = decoded_lidar.values.shape[0]
                        xyz_columns = decoded_lidar.xyz_column_indices
                        xyz = decoded_lidar.values[:, xyz_columns]
                        lidar_xyz.append(torch.tensor(xyz, dtype=torch.float32))
                        lidar_point_valid.append(
                            torch.tensor(decoded_lidar.point_valid, dtype=torch.bool)
                        )
                        lidar_point_observation_index.append(
                            torch.full(
                                (point_count,),
                                len(lidar_records),
                                dtype=torch.int64,
                            )
                        )
                        global_point_indices = torch.arange(
                            total_points, total_points + point_count, dtype=torch.int64
                        )
                        for column, (name, dtype_name) in enumerate(
                            zip(
                                decoded_lidar.feature_names,
                                decoded_lidar.feature_dtypes,
                            )
                        ):
                            if column in xyz_columns:
                                continue
                            if name not in native_feature_name_to_index:
                                native_feature_name_to_index[name] = len(native_feature_names)
                                native_feature_names.append(name)
                            name_index = native_feature_name_to_index[name]
                            native_feature_values.append(
                                torch.tensor(
                                    decoded_lidar.values[:, column], dtype=torch.float64
                                )
                            )
                            native_feature_point_index.append(global_point_indices)
                            native_feature_name_index.append(
                                torch.full((point_count,), name_index, dtype=torch.int64)
                            )
                        lidar_observation_indices.append(
                            (batch_index, time_index, packed_agent, lidar_slot)
                        )
                        lidar_sensor_to_agent.append(torch.tensor(s2a, dtype=torch.float64))
                        lidar_sensor_to_agent_valid.append(s2a_valid)
                        lidar_sensor_to_world.append(torch.tensor(s2w, dtype=torch.float64))
                        lidar_sensor_to_world_valid.append(s2w_valid)
                        lidar_records.append(
                            LidarRecord(
                                observation_index=observation_index,
                                point_start=total_points,
                                point_count=point_count,
                                native_feature_schema=decoded_lidar.feature_names,
                                native_feature_dtypes=decoded_lidar.feature_dtypes,
                                invalid_xyz_count=int(
                                    point_count - decoded_lidar.point_valid.sum()
                                ),
                            )
                        )
                        total_points += point_count
                        sensor_slot = lidar_slot
                        lidar_slot += 1

                    provenance_index = provenance.add(
                        cooperative_record(
                            scene,
                            canonical_uid=sensor.observation_id,
                            time_identity=_native_time_identity(scene),
                            time_seconds=sensor.synchronization.sensor_timestamp,
                            agent_id=agent.agent_id,
                            sensor_id=sensor.sensor_id,
                            source_annotation_id=None,
                            references=(
                                sensor.provenance
                                if config.interface_version
                                == MODEL_INPUT_VERSION_V1_1_0
                                else tuple(
                                    reference
                                    for reference in sensor.provenance
                                    if not reference.source_id.startswith(
                                        (
                                            CAMERA_GEOMETRY_PROVENANCE_PREFIX,
                                            CAMERA_DISTORTION_PROVENANCE_PREFIX,
                                        )
                                    )
                                )
                            ),
                            supervision_origin=SupervisionOrigin.NATIVE,
                            payload_compatibility=payload_compatibility,
                        )
                    )
                    observations.append(
                        ObservationRecord(
                            observation_uid=sensor.observation_id,
                            batch_index=batch_index,
                            time_index=time_index,
                            agent_index=packed_agent,
                            sensor_slot=sensor_slot,
                            sensor_id=sensor.sensor_id,
                            modality=sensor.modality.value,
                            status=ObservationStatus.VALID,
                            data_ref=sensor.data_ref,
                            frame_id=sensor.frame_id,
                            native_timestamp=sensor.synchronization.sensor_timestamp,
                            reference_timestamp=sensor.synchronization.reference_timestamp,
                            signed_sensor_reference_delta=sensor.synchronization.delta_t_seconds,
                            calibration_id=calibration_id,
                            raw_sha256=raw_sha,
                            provenance_index=provenance_index,
                        )
                    )

            # Canonical derived observations remain non-physical evidence. They
            # are indexed and hash-bound here, but never acquire an agent slot.
            for derived in sorted(
                scene.derived_observations, key=lambda item: item.observation_id
            ):
                raw_sha = derived.payload_digest
                if derived.data_ref is not None:
                    derived_path = resolve_data_ref(dataset_root, derived.data_ref)
                    if not derived_path.is_file() or derived_path.stat().st_size <= 0:
                        raise ContractValidationError(
                            f"Derived observation payload is unavailable: {derived.data_ref}"
                        )
                    observed_sha = file_sha256(derived_path)
                    if raw_sha is not None and observed_sha != raw_sha:
                        raise ContractValidationError(
                            f"Derived payload digest mismatch for {derived.observation_id}"
                        )
                    raw_sha = observed_sha
                provenance_index = provenance.add(
                    cooperative_record(
                        scene,
                        canonical_uid=derived.observation_id,
                        time_identity=_native_time_identity(scene),
                        time_seconds=derived.reference_timestamp,
                        agent_id=None,
                        sensor_id=None,
                        source_annotation_id=None,
                        references=(derived.provenance,),
                        supervision_origin=SupervisionOrigin.DERIVED_GEOMETRY,
                    )
                )
                observations.append(
                    ObservationRecord(
                        observation_uid=derived.observation_id,
                        batch_index=batch_index,
                        time_index=time_index,
                        agent_index=-1,
                        sensor_slot=-1,
                        sensor_id=derived.derivation_name,
                        modality=derived.modality,
                        status=ObservationStatus.VALID,
                        data_ref=derived.data_ref or "",
                        frame_id=derived.coordinate_frame_id,
                        native_timestamp=None,
                        reference_timestamp=derived.reference_timestamp,
                        signed_sensor_reference_delta=None,
                        calibration_id="+".join(derived.transform_chain_ids) or None,
                        raw_sha256=raw_sha,
                        provenance_index=provenance_index,
                    )
                )

            for missing in scene.missing_raw_assets:
                status = (
                    ObservationStatus.MISSING_RAW_ASSET
                    if missing.state.value in {"absent", "zero_byte", "unreadable"}
                    else ObservationStatus.DECODER_FAILURE
                )
                provenance_index = provenance.add(
                    cooperative_record(
                        scene,
                        canonical_uid=f"missing:{missing.expected_ref}",
                        time_identity=_native_time_identity(scene),
                        time_seconds=scene.reference_timestamp,
                        agent_id=None,
                        sensor_id=None,
                        source_annotation_id=None,
                        references=(missing.expectation_provenance,),
                        supervision_origin=None,
                    )
                )
                observations.append(
                    ObservationRecord(
                        observation_uid=f"missing:{missing.expected_ref}",
                        batch_index=batch_index,
                        time_index=time_index,
                        agent_index=-1,
                        sensor_slot=-1,
                        sensor_id=missing.asset_kind,
                        modality="other",
                        status=status,
                        data_ref=missing.expected_ref,
                        frame_id="__unknown__",
                        native_timestamp=None,
                        reference_timestamp=scene.reference_timestamp,
                        signed_sensor_reference_delta=None,
                        calibration_id=None,
                        raw_sha256=None,
                        provenance_index=provenance_index,
                    )
                )

            source_policy = scene.annotation_policy.class_mapping_version
            object_sources = [
                (item, -1, 0) for item in scene.world_objects
            ] + [
                (item, agent_index[agent.agent_id], 1)
                for agent in scene.agents
                for item in agent.local_objects
            ]
            for item, source_agent_index, scope_code in object_sources:
                box = item.box3d
                quaternion = _orientation_quaternion(box.orientation)
                canonical_uid = getattr(item, "object_uid", None) or getattr(
                    item, "annotation_uid"
                )
                raw_class = item.raw_class
                canonical_class = item.canonical_class
                model_class, mapping_index = ontology.map(
                    dataset_id=dataset_id,
                    raw_class=raw_class,
                    canonical_class=canonical_class,
                    source_mapping_policy=source_policy,
                )
                native_track = item.track_id
                authoritative = bool(native_track is not None and scene.capabilities.has_track_ids)
                if authoritative:
                    track_map = track_maps[batch_index]
                    if native_track not in track_map:
                        packed_track = len(track_map)
                        track_map[native_track] = packed_track
                        track_records.append(
                            TrackRecord(
                                batch_index=batch_index,
                                packed_track_index=packed_track,
                                canonical_track_uid=f"{dataset_id}:track:{native_track}",
                                native_track_uid=native_track,
                                authoritative=True,
                            )
                        )
                    track_index = track_map[native_track]
                else:
                    track_index = -1
                provenance_index = provenance.add(
                    cooperative_record(
                        scene,
                        canonical_uid=canonical_uid,
                        time_identity=_native_time_identity(scene),
                        time_seconds=getattr(item, "box_timestamp", None)
                        if scope_code == 0
                        else getattr(item, "timestamp", None),
                        agent_id=(
                            None
                            if source_agent_index < 0
                            else agent_uids[source_agent_index]
                        ),
                        sensor_id=getattr(item, "source_sensor_id", None),
                        source_annotation_id=item.source_annotation_id,
                        references=item.provenance,
                        supervision_origin=item.supervision_origin,
                    )
                )
                object_boxes.append(
                    tuple(float(value) for value in box.center_xyz)
                    + tuple(float(value) for value in box.size_lwh)
                    + quaternion
                )
                object_indices.append(
                    (batch_index, time_index, source_agent_index, scope_code)
                )
                object_coordinate_frame_indices.append(
                    frame_index_by_id[box.frame_id]
                )
                object_classes.append(model_class)
                object_class_mappings.append(mapping_index)
                object_track_indices.append(track_index)
                object_track_valid.append(authoritative)
                object_origins.append(int(_origin_code(item.supervision_origin)))
                object_provenance.append(provenance_index)
                object_uids.append(canonical_uid)

            if scene.map_data is not None:
                categories = (
                    ("lane", scene.map_data.lanes),
                    ("lane_boundary", scene.map_data.lane_boundaries),
                    ("crosswalk", scene.map_data.crosswalks),
                    ("stop_line", scene.map_data.stop_lines),
                    ("intersection", scene.map_data.intersections),
                )
                for canonical_type, features in categories:
                    for feature in features:
                        _append_map_feature(
                            feature,
                            canonical_type=canonical_type,
                            coordinate_frame=scene.map_data.coordinate_frame_id,
                            scene=scene,
                            batch_index=batch_index,
                            time_index=time_index,
                            geometry=map_geometry,
                            point_feature_index=map_point_feature_index,
                            type_names=map_type_names,
                            type_to_index=map_type_to_index,
                            type_index=map_type_index,
                            records=map_records,
                            provenance=provenance,
                        )

            for signal in scene.traffic_signals:
                if signal.state not in signal_state_to_index:
                    signal_state_to_index[signal.state] = len(signal_states)
                    signal_states.append(signal.state)
                position = signal.position_xyz
                signal_positions.append(
                    tuple(float(value) for value in position)
                    if position is not None
                    else (0.0, 0.0, 0.0)
                )
                signal_xy_valid.append(position is not None)
                signal_z_valid.append(position is not None)
                signal_timestamps.append(signal.timestamp or 0.0)
                signal_timestamp_valid.append(signal.timestamp is not None)
                signal_coordinate_frame_indices.append(
                    frame_index_by_id[signal.frame_id]
                )
                signal_state_indices.append(signal_state_to_index[signal.state])
                provenance_index = provenance.add(
                    cooperative_record(
                        scene,
                        canonical_uid=signal.signal_id,
                        time_identity=_native_time_identity(scene),
                        time_seconds=signal.timestamp,
                        agent_id=None,
                        sensor_id=None,
                        source_annotation_id=None,
                        references=signal.provenance,
                        supervision_origin=signal.supervision_origin,
                    )
                )
                signal_records.append(
                    SignalRecord(
                        signal_uid=signal.signal_id,
                        state=signal.state,
                        batch_index=batch_index,
                        time_index=time_index,
                        timestamp_identity=None,
                        provenance_index=provenance_index,
                    )
                )
        scene_uid_table.append(tuple(scene_row))
        native_time_table.append(tuple(time_row))
        regime_table.append(tuple(regime_row))

    temporal = TemporalTensors(
        valid=temporal_valid,
        precise_time_valid=precise_valid,
        reference_timestamp=reference_timestamp,
        ordinal_valid=ordinal_valid,
        ordinal_position=ordinal_position,
        scene_uid_table=tuple(scene_uid_table),
        native_time_identity_table=tuple(native_time_table),
        synchronization_regime_table=tuple(regime_table),
    )
    agents = AgentTensors(
        valid=agent_valid,
        role=agent_role,
        receiver=receiver_mask,
        physical=physical_mask,
        intentional_absence=intentional_absence,
        uid_table=tuple(uid_tables),
    )
    transforms = TransformTensors(
        agent_to_world=agent_to_world,
        agent_to_world_valid=agent_to_world_valid,
        world_to_agent=world_to_agent,
        world_to_agent_valid=world_to_agent_valid,
        pairwise_transform=pairwise,
        pairwise_transform_valid=pairwise_valid,
        direction_convention=PAIRWISE_DIRECTION,
    )
    cameras = CameraTensors(
        images=_stack_or_empty(
            camera_images,
            (
                0,
                3,
                config.camera_preprocessing.output_height,
                config.camera_preprocessing.output_width,
            ),
            dtype=torch.uint8,
        ),
        index=_tensor_or_empty(camera_indices, (0, 4), dtype=torch.int64),
        raw_intrinsics=_stack_or_empty(
            camera_raw_intrinsics, (0, 3, 3), dtype=torch.float64
        ),
        model_intrinsics=_stack_or_empty(
            camera_model_intrinsics, (0, 3, 3), dtype=torch.float64
        ),
        intrinsic_valid=_tensor_or_empty(
            camera_intrinsic_valid, (0,), dtype=torch.bool
        ),
        optical_to_sensor_basis=_stack_or_empty(
            camera_optical_to_sensor_basis, (0, 3, 3), dtype=torch.float64
        ),
        optical_to_sensor_basis_valid=_tensor_or_empty(
            camera_optical_to_sensor_basis_valid, (0,), dtype=torch.bool
        ),
        sensor_to_agent=_stack_or_empty(
            camera_sensor_to_agent, (0, 4, 4), dtype=torch.float64
        ),
        sensor_to_agent_valid=_tensor_or_empty(
            camera_sensor_to_agent_valid, (0,), dtype=torch.bool
        ),
        sensor_to_world=_stack_or_empty(
            camera_sensor_to_world, (0, 4, 4), dtype=torch.float64
        ),
        sensor_to_world_valid=_tensor_or_empty(
            camera_sensor_to_world_valid, (0,), dtype=torch.bool
        ),
        records=tuple(camera_records),
    )
    lidars = LidarTensors(
        xyz=torch.cat(lidar_xyz, dim=0)
        if lidar_xyz
        else torch.empty((0, 3), dtype=torch.float32),
        point_valid=torch.cat(lidar_point_valid)
        if lidar_point_valid
        else torch.empty((0,), dtype=torch.bool),
        point_observation_index=torch.cat(lidar_point_observation_index)
        if lidar_point_observation_index
        else torch.empty((0,), dtype=torch.int64),
        native_feature_values=torch.cat(native_feature_values)
        if native_feature_values
        else torch.empty((0,), dtype=torch.float64),
        native_feature_point_index=torch.cat(native_feature_point_index)
        if native_feature_point_index
        else torch.empty((0,), dtype=torch.int64),
        native_feature_name_index=torch.cat(native_feature_name_index)
        if native_feature_name_index
        else torch.empty((0,), dtype=torch.int64),
        native_feature_name_table=tuple(native_feature_names),
        observation_index=_tensor_or_empty(
            lidar_observation_indices, (0, 4), dtype=torch.int64
        ),
        sensor_to_agent=_stack_or_empty(
            lidar_sensor_to_agent, (0, 4, 4), dtype=torch.float64
        ),
        sensor_to_agent_valid=_tensor_or_empty(
            lidar_sensor_to_agent_valid, (0,), dtype=torch.bool
        ),
        sensor_to_world=_stack_or_empty(
            lidar_sensor_to_world, (0, 4, 4), dtype=torch.float64
        ),
        sensor_to_world_valid=_tensor_or_empty(
            lidar_sensor_to_world_valid, (0,), dtype=torch.bool
        ),
        records=tuple(lidar_records),
    )
    objects = ObjectTensors(
        boxes_center_size_quaternion=_tensor_or_empty(
            object_boxes, (0, 10), dtype=torch.float32
        ),
        valid=torch.ones((len(object_boxes),), dtype=torch.bool),
        index=_tensor_or_empty(object_indices, (0, 4), dtype=torch.int64),
        coordinate_frame_index=_tensor_or_empty(
            object_coordinate_frame_indices, (0,), dtype=torch.int64
        ),
        model_class_id=_tensor_or_empty(object_classes, (0,), dtype=torch.int64),
        class_mapping_index=_tensor_or_empty(
            object_class_mappings, (0,), dtype=torch.int64
        ),
        track_index=_tensor_or_empty(object_track_indices, (0,), dtype=torch.int64),
        track_valid=_tensor_or_empty(object_track_valid, (0,), dtype=torch.bool),
        supervision_origin=_tensor_or_empty(
            object_origins, (0,), dtype=torch.int8
        ),
        provenance_index=_tensor_or_empty(
            object_provenance, (0,), dtype=torch.int64
        ),
        canonical_uid_table=tuple(object_uids),
        tracks=tuple(track_records),
    )
    maps = MapTensors(
        geometry_xyz=_tensor_or_empty(map_geometry, (0, 3), dtype=torch.float32),
        point_feature_index=_tensor_or_empty(
            map_point_feature_index, (0,), dtype=torch.int64
        ),
        feature_type_index=_tensor_or_empty(map_type_index, (0,), dtype=torch.int64),
        feature_type_table=tuple(map_type_names),
        records=tuple(map_records),
        reference_only=map_reference_only,
    )
    signals = SignalTensors(
        position_xyz=_tensor_or_empty(signal_positions, (0, 3), dtype=torch.float32),
        xy_valid=_tensor_or_empty(signal_xy_valid, (0,), dtype=torch.bool),
        z_valid=_tensor_or_empty(signal_z_valid, (0,), dtype=torch.bool),
        timestamp=_tensor_or_empty(signal_timestamps, (0,), dtype=torch.float64),
        timestamp_valid=_tensor_or_empty(
            signal_timestamp_valid, (0,), dtype=torch.bool
        ),
        coordinate_frame_index=_tensor_or_empty(
            signal_coordinate_frame_indices, (0,), dtype=torch.int64
        ),
        state_index=_tensor_or_empty(signal_state_indices, (0,), dtype=torch.int64),
        state_table=tuple(signal_states),
        records=tuple(signal_records),
    )
    sample_uids = tuple(window.sample_uid for window in selected_windows)
    root_uids = tuple(window.scenes[-1].scene_uid for window in selected_windows)  # type: ignore[union-attr]
    identity = BatchIdentity(
        sample_uids=sample_uids,
        batch_uid=batch_uid(sample_uids),
        interface_version=config.interface_version,
        source_root_uids=root_uids,
        sampling_policy_id=config.cooperative_window.policy_id,
        preprocessing_policy_id=config.camera_preprocessing.policy_id,
        camera_geometry_descriptor_version=(
            CAMERA_GEOMETRY_DESCRIPTOR_VERSION
            if config.interface_version == MODEL_INPUT_VERSION_V1_1_0
            else None
        ),
        camera_distortion_descriptor_version=(
            CAMERA_DISTORTION_DESCRIPTOR_VERSION
            if config.interface_version == MODEL_INPUT_VERSION_V1_1_0
            else None
        ),
    )
    return CooperativeBatch(
        identity=identity,
        coordinate_frames=coordinate_frames,
        temporal=temporal,
        agents=agents,
        transforms=transforms,
        observations=tuple(observations),
        cameras=cameras,
        lidars=lidars,
        objects=objects,
        maps=maps,
        signals=signals,
        provenance=provenance.freeze(),
        ontology=ontology.freeze(),
    )


def _append_map_feature(
    feature: MapFeature,
    *,
    canonical_type: str,
    coordinate_frame: str,
    scene: object,
    batch_index: int,
    time_index: int,
    geometry: list[tuple[float, float, float]],
    point_feature_index: list[int],
    type_names: list[str],
    type_to_index: dict[str, int],
    type_index: list[int],
    records: list[MapFeatureRecord],
    provenance: ProvenanceIndexBuilder,
) -> None:
    native_type = feature.feature_kind
    type_key = f"{canonical_type}:{native_type}"
    if type_key not in type_to_index:
        type_to_index[type_key] = len(type_names)
        type_names.append(type_key)
    packed_feature_index = len(records)
    point_start = len(geometry)
    geometry.extend(tuple(float(value) for value in point) for point in feature.geometry_xyz)
    point_feature_index.extend([packed_feature_index] * len(feature.geometry_xyz))
    type_index.append(type_to_index[type_key])
    provenance_index = provenance.add(
        cooperative_record(
            scene,
            canonical_uid=feature.feature_id,
            time_identity=_native_time_identity(scene),
            time_seconds=getattr(scene, "reference_timestamp"),
            agent_id=None,
            sensor_id=None,
            source_annotation_id=None,
            references=feature.provenance,
            supervision_origin=feature.supervision_origin,
        )
    )
    records.append(
        MapFeatureRecord(
            feature_uid=feature.feature_id,
            native_type=native_type,
            canonical_type=canonical_type,
            coordinate_frame=coordinate_frame,
            batch_index=batch_index,
            time_index=time_index,
            point_start=point_start,
            point_count=len(feature.geometry_xyz),
            provenance_index=provenance_index,
        )
    )


__all__ = ["PAIRWISE_DIRECTION", "build_cooperative_batch"]
