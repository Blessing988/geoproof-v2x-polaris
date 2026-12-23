"""Tensorize canonical TrajectoryScene roots without fabricating sensors."""

from __future__ import annotations

import math
from typing import Iterable

import torch

from geoproof.contracts.camera_distortion import (
    CAMERA_DISTORTION_DESCRIPTOR_VERSION,
)
from geoproof.contracts.camera_geometry import CAMERA_GEOMETRY_DESCRIPTOR_VERSION
from geoproof.contracts.v1_5 import (
    GroundTruthState,
    MapFeature,
    SupervisionOrigin,
)
from geoproof.exceptions import ContractValidationError
from geoproof.model_input.identity import batch_uid
from geoproof.model_input.ontology import OntologyBuilder
from geoproof.model_input.provenance import (
    ProvenanceIndexBuilder,
    trajectory_record,
)
from geoproof.model_input.types import (
    BatchIdentity,
    CoordinateFrameTable,
    MapFeatureRecord,
    MapTensors,
    MODEL_INPUT_VERSION_V1_1_0,
    ModelInputConfig,
    SignalRecord,
    SignalTensors,
    TrackRecord,
    TrajectoryBatch,
    TrajectoryStateTensors,
    TrajectoryTaskWindow,
)


_TRAJECTORY_CLASS_MAP = {
    "vehicle": "vehicle",
    "car": "vehicle.car",
    "van": "vehicle.van",
    "truck": "vehicle.truck",
    "bus": "vehicle.bus",
    "pedestrian": "vulnerable_road_user.pedestrian",
    "cyclist": "vulnerable_road_user.cyclist",
    "motorcyclist": "vulnerable_road_user.motorcyclist",
    "tricyclist": "vulnerable_road_user.tricyclist",
    "barrowlist": "vulnerable_road_user.barrowlist",
    "unknowns_movable": "dynamic_object.unknown_movable",
}


def _tensor_or_empty(
    values: list[object], shape: tuple[int, ...], *, dtype: torch.dtype
) -> torch.Tensor:
    if values:
        return torch.tensor(values, dtype=dtype)
    return torch.empty(shape, dtype=dtype)


def _canonical_class(raw_class: str) -> str:
    return _TRAJECTORY_CLASS_MAP.get(
        raw_class.lower(), f"unmapped.{raw_class.lower()}"
    )


def _heading(orientation: object | None) -> tuple[float, bool]:
    if orientation is None:
        return 0.0, False
    observed = getattr(orientation, "observed_dof_mask")
    if not observed[2]:
        return 0.0, False
    rpy = getattr(orientation, "roll_pitch_yaw")
    if rpy is not None:
        return float(rpy[2]), True
    quaternion = getattr(orientation, "quaternion_xyzw")
    if quaternion is None:
        return 0.0, False
    x, y, z, w = (float(value) for value in quaternion)
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp), True


def _target_safety(window: TrajectoryTaskWindow) -> None:
    hidden = {GroundTruthState.HIDDEN, GroundTruthState.UNRELEASED}
    if any(item.state in hidden for item in window.scene.ground_truth_availability):
        if window.scene.trajectory_data.tracks:
            raise ContractValidationError(
                "Hidden or unreleased trajectory ground truth cannot emit targets"
            )


def _coordinate_frame_table(
    windows: tuple[TrajectoryTaskWindow, ...],
) -> CoordinateFrameTable:
    """Validate canonical frame agreement and intern only frames that emit rows."""

    frame_ids: list[str] = []
    for window in windows:
        scene = window.scene
        scene_frame = scene.coordinate_frame_id
        data_frame = scene.trajectory_data.coordinate_frame_id
        if data_frame != scene_frame:
            raise ContractValidationError(
                "Trajectory scene/data coordinate frames disagree at collation"
            )
        selected_identities = {
            scene.native_timestamp_identities[index]
            for index in window.selected_timestamp_indices
        }
        for track in scene.trajectory_data.tracks:
            if track.coordinate_frame_id != data_frame:
                raise ContractValidationError(
                    "Trajectory track/data coordinate frames disagree at collation"
                )
            if any(
                state.native_timestamp_identity in selected_identities
                for state in track.states
            ):
                frame_ids.append(track.coordinate_frame_id)
        for signal in scene.traffic_signals:
            if signal.frame_id != scene_frame:
                raise ContractValidationError(
                    "Trajectory signal/scene coordinate frames disagree at collation"
                )
            if signal.native_timestamp_identity in selected_identities:
                frame_ids.append(signal.frame_id)
    return CoordinateFrameTable.from_frame_ids(frame_ids)


def build_trajectory_batch(
    windows: Iterable[TrajectoryTaskWindow],
    *,
    config: ModelInputConfig = ModelInputConfig(),
) -> TrajectoryBatch:
    selected_windows = tuple(windows)
    if not selected_windows:
        raise ContractValidationError("Cannot construct an empty TrajectoryBatch")
    if any(
        window.policy_id != config.trajectory_window.policy_id
        for window in selected_windows
    ):
        raise ContractValidationError(
            "Window policy ID disagrees with configured trajectory policy"
        )
    provenance = ProvenanceIndexBuilder()
    ontology = OntologyBuilder(config.ontology_policy_id)
    coordinate_frames = _coordinate_frame_table(selected_windows)
    frame_index_by_id = coordinate_frames.index_by_frame_id()

    scene_offsets = [0]
    timestamp_axis_offsets = [0]
    timestamp_axis_seconds: list[float] = []
    native_timestamp_identities: list[str] = []
    state_scene_indices: list[int] = []
    state_track_indices: list[int] = []
    state_timestamp_indices: list[int] = []
    state_timestamp_seconds: list[float] = []
    state_coordinate_frame_indices: list[int] = []
    state_xy: list[tuple[float, float]] = []
    state_z: list[float] = []
    state_z_valid: list[bool] = []
    state_dimensions: list[tuple[float, float, float]] = []
    state_dimensions_valid: list[bool] = []
    state_heading: list[float] = []
    state_heading_valid: list[bool] = []
    state_velocity: list[tuple[float, float]] = []
    state_velocity_valid: list[bool] = []
    state_acceleration: list[tuple[float, float, float]] = []
    state_acceleration_valid: list[bool] = []
    state_classes: list[int] = []
    state_class_mappings: list[int] = []
    state_provenance: list[int] = []
    source_rows: list[int] = []
    native_sub_types: list[str | None] = []
    track_records: list[TrackRecord] = []

    map_geometry: list[tuple[float, float, float]] = []
    map_point_feature_index: list[int] = []
    map_types: list[str] = []
    map_type_to_index: dict[str, int] = {}
    map_type_indices: list[int] = []
    map_records: list[MapFeatureRecord] = []
    map_reference_only = torch.zeros((len(selected_windows),), dtype=torch.bool)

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
        _target_safety(window)
        scene = window.scene
        selected = window.selected_timestamp_indices
        timestamp_lookup = {
            scene.native_timestamp_identities[source_index]: packed_index
            for packed_index, source_index in enumerate(selected)
        }
        for source_index in selected:
            native_timestamp_identities.append(
                scene.native_timestamp_identities[source_index]
            )
            timestamp_axis_seconds.append(scene.timestamps_seconds[source_index])
        timestamp_axis_offsets.append(len(timestamp_axis_seconds))

        ordered_tracks = sorted(
            scene.trajectory_data.tracks,
            key=lambda item: (item.source_view.value, item.native_track_id),
        )
        selected_tracks = tuple(
            (
                track,
                tuple(
                    state
                    for state in track.states
                    if state.native_timestamp_identity in timestamp_lookup
                ),
            )
            for track in ordered_tracks
        )
        selected_tracks = tuple(
            (track, states) for track, states in selected_tracks if states
        )
        for packed_track_index, (track, selected_states) in enumerate(selected_tracks):
            canonical_track_uid = (
                f"{scene.trajectory_scene_uid}:track:"
                f"{track.source_view.value}:{track.native_track_id}"
            )
            track_records.append(
                TrackRecord(
                    batch_index=batch_index,
                    packed_track_index=packed_track_index,
                    canonical_track_uid=canonical_track_uid,
                    native_track_uid=track.native_track_id,
                    authoritative=True,
                )
            )
            for state in selected_states:
                z = state.position_xyz[2]
                dimensions = state.dimensions_lwh
                heading, heading_valid = _heading(state.orientation)
                velocity = state.velocity_xy
                acceleration = state.acceleration_xyz
                canonical_class = _canonical_class(state.native_type)
                model_class, mapping_index = ontology.map(
                    dataset_id=scene.provenance.dataset_id,
                    raw_class=state.native_type,
                    canonical_class=canonical_class,
                    source_mapping_policy="geoproof-tfd-native-granular-map-v1",
                )
                state_uid = f"{canonical_track_uid}:row:{state.source_row_number}"
                provenance_index = provenance.add(
                    trajectory_record(
                        scene,
                        canonical_uid=state_uid,
                        time_identity=state.native_timestamp_identity,
                        time_seconds=state.timestamp_seconds,
                        source_annotation_id=str(state.source_row_number),
                        references=track.provenance + scene.trajectory_data.provenance,
                        supervision_origin=track.supervision_origin,
                    )
                )
                state_scene_indices.append(batch_index)
                state_track_indices.append(packed_track_index)
                state_timestamp_indices.append(
                    timestamp_lookup[state.native_timestamp_identity]
                )
                state_timestamp_seconds.append(state.timestamp_seconds)
                state_coordinate_frame_indices.append(
                    frame_index_by_id[track.coordinate_frame_id]
                )
                state_xy.append(
                    (float(state.position_xyz[0]), float(state.position_xyz[1]))
                )
                state_z.append(float(z) if z is not None else 0.0)
                state_z_valid.append(z is not None)
                state_dimensions.append(
                    tuple(float(value) for value in dimensions)
                    if dimensions is not None
                    else (0.0, 0.0, 0.0)
                )
                state_dimensions_valid.append(dimensions is not None)
                state_heading.append(heading)
                state_heading_valid.append(heading_valid)
                state_velocity.append(
                    tuple(float(value) for value in velocity)
                    if velocity is not None
                    else (0.0, 0.0)
                )
                state_velocity_valid.append(velocity is not None)
                state_acceleration.append(
                    tuple(float(value) for value in acceleration)
                    if acceleration is not None
                    else (0.0, 0.0, 0.0)
                )
                state_acceleration_valid.append(acceleration is not None)
                state_classes.append(model_class)
                state_class_mappings.append(mapping_index)
                state_provenance.append(provenance_index)
                source_rows.append(state.source_row_number)
                native_sub_types.append(state.native_sub_type)
        scene_offsets.append(len(state_xy))

        map_data = scene.map_data
        if map_data is not None:
            inline = map_data.inline_feature_context
            if inline is None:
                map_reference_only[batch_index] = True
                type_key = f"reference:{map_data.merge_policy.value}"
                if type_key not in map_type_to_index:
                    map_type_to_index[type_key] = len(map_types)
                    map_types.append(type_key)
                map_type_indices.append(map_type_to_index[type_key])
                provenance_index = provenance.add(
                    trajectory_record(
                        scene,
                        canonical_uid=map_data.map_id,
                        time_identity=None,
                        time_seconds=None,
                        source_annotation_id=None,
                        references=map_data.native_map_sources
                        + (map_data.upstream_reference,),
                        supervision_origin=None,
                    )
                )
                map_records.append(
                    MapFeatureRecord(
                        feature_uid=map_data.map_id,
                        native_type=map_data.merge_policy.value,
                        canonical_type="reference_only",
                        coordinate_frame=map_data.coordinate_frame_id,
                        batch_index=batch_index,
                        time_index=-1,
                        point_start=len(map_geometry),
                        point_count=0,
                        provenance_index=provenance_index,
                    )
                )
            else:
                categories = (
                    ("lane", inline.lanes),
                    ("lane_boundary", inline.lane_boundaries),
                    ("crosswalk", inline.crosswalks),
                    ("stop_line", inline.stop_lines),
                    ("intersection", inline.intersections),
                )
                for canonical_type, features in categories:
                    for feature in features:
                        _append_map_feature(
                            feature,
                            canonical_type=canonical_type,
                            coordinate_frame=inline.coordinate_frame_id,
                            scene=scene,
                            batch_index=batch_index,
                            geometry=map_geometry,
                            point_feature_index=map_point_feature_index,
                            type_names=map_types,
                            type_to_index=map_type_to_index,
                            type_index=map_type_indices,
                            records=map_records,
                            provenance=provenance,
                        )

        for signal in scene.traffic_signals:
            packed_time_index = timestamp_lookup.get(signal.native_timestamp_identity)
            if packed_time_index is None:
                continue
            if signal.state not in signal_state_to_index:
                signal_state_to_index[signal.state] = len(signal_states)
                signal_states.append(signal.state)
            position = signal.position_xyz
            xy_valid = position is not None
            z_valid = position is not None and position[2] is not None
            signal_positions.append(
                (
                    float(position[0]),
                    float(position[1]),
                    float(position[2]) if z_valid else 0.0,
                )
                if position is not None
                else (0.0, 0.0, 0.0)
            )
            signal_xy_valid.append(xy_valid)
            signal_z_valid.append(z_valid)
            signal_timestamps.append(signal.timestamp_seconds)
            signal_timestamp_valid.append(True)
            signal_coordinate_frame_indices.append(
                frame_index_by_id[signal.frame_id]
            )
            signal_state_indices.append(signal_state_to_index[signal.state])
            provenance_index = provenance.add(
                trajectory_record(
                    scene,
                    canonical_uid=signal.signal_id,
                    time_identity=signal.native_timestamp_identity,
                    time_seconds=signal.timestamp_seconds,
                    source_annotation_id=str(signal.source_row_number),
                    references=signal.provenance,
                    supervision_origin=signal.supervision_origin,
                )
            )
            signal_records.append(
                SignalRecord(
                    signal_uid=signal.signal_id,
                    state=signal.state,
                    batch_index=batch_index,
                    time_index=packed_time_index,
                    timestamp_identity=signal.native_timestamp_identity,
                    provenance_index=provenance_index,
                )
            )

    trajectories = TrajectoryStateTensors(
        scene_offsets=torch.tensor(scene_offsets, dtype=torch.int64),
        timestamp_axis_offsets=torch.tensor(timestamp_axis_offsets, dtype=torch.int64),
        timestamp_axis_seconds=_tensor_or_empty(
            timestamp_axis_seconds, (0,), dtype=torch.float64
        ),
        state_scene_index=_tensor_or_empty(
            state_scene_indices, (0,), dtype=torch.int64
        ),
        state_track_index=_tensor_or_empty(
            state_track_indices, (0,), dtype=torch.int64
        ),
        state_timestamp_index=_tensor_or_empty(
            state_timestamp_indices, (0,), dtype=torch.int64
        ),
        state_timestamp_seconds=_tensor_or_empty(
            state_timestamp_seconds, (0,), dtype=torch.float64
        ),
        coordinate_frame_index=_tensor_or_empty(
            state_coordinate_frame_indices, (0,), dtype=torch.int64
        ),
        xy=_tensor_or_empty(state_xy, (0, 2), dtype=torch.float64),
        z=_tensor_or_empty(state_z, (0,), dtype=torch.float64),
        z_valid=_tensor_or_empty(state_z_valid, (0,), dtype=torch.bool),
        dimensions_lwh=_tensor_or_empty(
            state_dimensions, (0, 3), dtype=torch.float32
        ),
        dimensions_valid=_tensor_or_empty(
            state_dimensions_valid, (0,), dtype=torch.bool
        ),
        heading=_tensor_or_empty(state_heading, (0,), dtype=torch.float32),
        heading_valid=_tensor_or_empty(
            state_heading_valid, (0,), dtype=torch.bool
        ),
        velocity_xy=_tensor_or_empty(state_velocity, (0, 2), dtype=torch.float32),
        velocity_valid=_tensor_or_empty(
            state_velocity_valid, (0,), dtype=torch.bool
        ),
        acceleration_xyz=_tensor_or_empty(
            state_acceleration, (0, 3), dtype=torch.float32
        ),
        acceleration_valid=_tensor_or_empty(
            state_acceleration_valid, (0,), dtype=torch.bool
        ),
        model_class_id=_tensor_or_empty(state_classes, (0,), dtype=torch.int64),
        class_mapping_index=_tensor_or_empty(
            state_class_mappings, (0,), dtype=torch.int64
        ),
        provenance_index=_tensor_or_empty(
            state_provenance, (0,), dtype=torch.int64
        ),
        source_row_number=_tensor_or_empty(source_rows, (0,), dtype=torch.int64),
        native_timestamp_identity_table=tuple(native_timestamp_identities),
        native_sub_type_table=tuple(native_sub_types),
        tracks=tuple(track_records),
    )
    maps = MapTensors(
        geometry_xyz=_tensor_or_empty(map_geometry, (0, 3), dtype=torch.float32),
        point_feature_index=_tensor_or_empty(
            map_point_feature_index, (0,), dtype=torch.int64
        ),
        feature_type_index=_tensor_or_empty(
            map_type_indices, (0,), dtype=torch.int64
        ),
        feature_type_table=tuple(map_types),
        records=tuple(map_records),
        reference_only=map_reference_only,
    )
    signals = SignalTensors(
        position_xyz=_tensor_or_empty(signal_positions, (0, 3), dtype=torch.float64),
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
    identity = BatchIdentity(
        sample_uids=sample_uids,
        batch_uid=batch_uid(sample_uids),
        interface_version=config.interface_version,
        source_root_uids=tuple(
            window.scene.trajectory_scene_uid for window in selected_windows
        ),
        sampling_policy_id=config.trajectory_window.policy_id,
        preprocessing_policy_id=None,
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
    return TrajectoryBatch(
        identity=identity,
        coordinate_frames=coordinate_frames,
        trajectories=trajectories,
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
    geometry: list[tuple[float, float, float]],
    point_feature_index: list[int],
    type_names: list[str],
    type_to_index: dict[str, int],
    type_index: list[int],
    records: list[MapFeatureRecord],
    provenance: ProvenanceIndexBuilder,
) -> None:
    type_key = f"{canonical_type}:{feature.feature_kind}"
    if type_key not in type_to_index:
        type_to_index[type_key] = len(type_names)
        type_names.append(type_key)
    packed_feature_index = len(records)
    point_start = len(geometry)
    geometry.extend(tuple(float(value) for value in point) for point in feature.geometry_xyz)
    point_feature_index.extend([packed_feature_index] * len(feature.geometry_xyz))
    type_index.append(type_to_index[type_key])
    provenance_index = provenance.add(
        trajectory_record(
            scene,
            canonical_uid=feature.feature_id,
            time_identity=None,
            time_seconds=None,
            source_annotation_id=None,
            references=feature.provenance,
            supervision_origin=feature.supervision_origin,
        )
    )
    records.append(
        MapFeatureRecord(
            feature_uid=feature.feature_id,
            native_type=feature.feature_kind,
            canonical_type=canonical_type,
            coordinate_frame=coordinate_frame,
            batch_index=batch_index,
            time_index=-1,
            point_start=point_start,
            point_count=len(feature.geometry_xyz),
            provenance_index=provenance_index,
        )
    )


__all__ = ["build_trajectory_batch"]
