"""Canonical target-sidecar construction for Milestone 2D.

These helpers run before device transfer and never participate in M2A/M2B/M2C
inference.  In particular, future trajectory rows are accepted only through a
separate target batch and can never be consumed by the history inference path.
"""

from __future__ import annotations

from dataclasses import replace
from collections import defaultdict
from collections.abc import Mapping
import math

import numpy as np
import torch

from geoproof.contracts.v1_4 import ClassScopeStatus
from geoproof.exceptions import ContractValidationError, TransformGraphError
from geoproof.geometry.se3 import (
    as_transform,
    compose_transforms,
    quaternion_xyzw_to_rotation,
    rotation_to_quaternion_xyzw,
)
from geoproof.geometry.transform_graph import TransformGraph
from geoproof.model_input.cooperative import _native_time_identity
from geoproof.model_input.identity import trajectory_sample_uid
from geoproof.model_input.provenance import cooperative_record
from geoproof.model_input.types import (
    MODEL_INPUT_VERSION,
    CooperativeBatch,
    CooperativeWindow,
    ProvenanceRecord,
    TrajectoryBatch,
    TrajectoryTaskWindow,
    TrajectoryWindowPolicy,
)
from geoproof.model_input.validation import validate_cooperative_batch
from geoproof.task_heads.types import (
    BatchRootType,
    DetectionTargets,
    ForecastQuery,
    ForecastTargets,
    HISTORY_ONLY_TRAJECTORY_INPUT_VERSION,
    HistoryOnlyTrajectoryInput,
    HistoryOnlyTrajectoryWindow,
    PhysicalAnnotationScopeAccounting,
    SemanticTargets,
    TaskSupervision,
    TemporalTargetBasisCode,
    TrackingTargets,
    _HISTORY_ONLY_FACTORY_TOKEN,
)
from geoproof.world_ledger.types import (
    HypothesisLifecycleCode,
    LedgerSampleDescriptor,
)


def _require_cpu(values: torch.Tensor, label: str) -> None:
    if values.device.type != "cpu":
        raise ContractValidationError(
            f"{label} sidecar must be constructed on CPU before device transfer"
        )


def _validate_mask_tables(
    native_availability: Mapping[str, torch.Tensor],
    training_mask: Mapping[str, torch.Tensor],
    batch_size: int,
) -> None:
    if set(native_availability) != set(training_mask):
        raise ContractValidationError(
            "Native availability and synthetic training-mask objective sets differ"
        )
    if any(value.shape != (batch_size,) for value in native_availability.values()):
        raise ContractValidationError("Native availability must have one row per sample")
    if any(value.shape != (batch_size,) for value in training_mask.values()):
        raise ContractValidationError("Training mask must have one row per sample")


def _object_route_key(
    *,
    sample_index: int,
    time_index: int,
    source_agent_index: int,
    scope_code: int,
    canonical_uid: str,
) -> tuple[int, int, int, int, str]:
    return (
        sample_index,
        time_index,
        source_agent_index,
        scope_code,
        canonical_uid,
    )


def _validate_physical_object_source_routes(
    batch: CooperativeBatch,
    windows: tuple[CooperativeWindow, ...],
) -> None:
    """Bind every packed target frame/provenance route to its canonical row.

    Object-row order is intentionally irrelevant: repeated frames and complete
    row permutations remain valid.  Identity, scope, source-agent, frame, and
    provenance routes must nevertheless describe exactly the canonical target
    population supplied on the loss side.
    """

    expected: dict[
        tuple[int, int, int, int, str], tuple[str, ProvenanceRecord]
    ] = {}
    for sample_index, window in enumerate(windows):
        agent_index_by_uid = {
            uid: index
            for index, uid in enumerate(batch.agents.uid_table[sample_index])
            if uid is not None
        }
        for time_index, scene in enumerate(window.scenes):
            if scene is None:
                continue
            for item in scene.world_objects:
                canonical_uid = item.object_uid
                key = _object_route_key(
                    sample_index=sample_index,
                    time_index=time_index,
                    source_agent_index=-1,
                    scope_code=0,
                    canonical_uid=canonical_uid,
                )
                if key in expected:
                    raise ContractValidationError(
                        "Canonical physical target route key is duplicated"
                    )
                expected[key] = (
                    item.box3d.frame_id,
                    cooperative_record(
                        scene,
                        canonical_uid=canonical_uid,
                        time_identity=_native_time_identity(scene),
                        time_seconds=item.box_timestamp,
                        agent_id=None,
                        sensor_id=None,
                        source_annotation_id=item.source_annotation_id,
                        references=item.provenance,
                        supervision_origin=item.supervision_origin,
                    ),
                )
            for agent in scene.agents:
                try:
                    source_agent_index = agent_index_by_uid[agent.agent_id]
                except KeyError as error:
                    raise ContractValidationError(
                        "Physical target agent is absent from the packed agent table"
                    ) from error
                for item in agent.local_objects:
                    canonical_uid = item.annotation_uid
                    key = _object_route_key(
                        sample_index=sample_index,
                        time_index=time_index,
                        source_agent_index=source_agent_index,
                        scope_code=1,
                        canonical_uid=canonical_uid,
                    )
                    if key in expected:
                        raise ContractValidationError(
                            "Canonical physical target route key is duplicated"
                        )
                    expected[key] = (
                        item.box3d.frame_id,
                        cooperative_record(
                            scene,
                            canonical_uid=canonical_uid,
                            time_identity=_native_time_identity(scene),
                            time_seconds=item.timestamp,
                            agent_id=agent.agent_id,
                            sensor_id=item.source_sensor_id,
                            source_annotation_id=item.source_annotation_id,
                            references=item.provenance,
                            supervision_origin=item.supervision_origin,
                        ),
                    )

    object_count = int(batch.objects.index.shape[0])
    if batch.objects.index.dtype != torch.int64:
        raise ContractValidationError(
            "Physical target route index must be int64"
        )
    if (
        batch.objects.provenance_index.dtype != torch.int64
        or batch.objects.provenance_index.shape != (object_count,)
    ):
        raise ContractValidationError(
            "Physical target provenance index must be int64 with one value per row"
        )
    if len(batch.objects.canonical_uid_table) != object_count:
        raise ContractValidationError(
            "Physical target UID table does not align with packed object rows"
        )
    actual: dict[
        tuple[int, int, int, int, str], tuple[str, ProvenanceRecord]
    ] = {}
    for row in range(object_count):
        sample_index, time_index, source_agent_index, scope_code = (
            int(value) for value in batch.objects.index[row].tolist()
        )
        canonical_uid = batch.objects.canonical_uid_table[row]
        if not canonical_uid:
            raise ContractValidationError("Physical target canonical UID is empty")
        provenance_index = int(batch.objects.provenance_index[row].item())
        provenance = batch.provenance.records[provenance_index]
        frame_id = batch.coordinate_frames.resolve(
            int(batch.objects.coordinate_frame_index[row].item())
        )
        key = _object_route_key(
            sample_index=sample_index,
            time_index=time_index,
            source_agent_index=source_agent_index,
            scope_code=scope_code,
            canonical_uid=canonical_uid,
        )
        if key in actual:
            raise ContractValidationError(
                "Packed physical target route key is duplicated"
            )
        actual[key] = (frame_id, provenance)

    if set(actual) != set(expected):
        raise ContractValidationError(
            "Packed physical target identity/scope routes disagree with canonical rows"
        )
    for key, (expected_frame, expected_provenance) in expected.items():
        actual_frame, actual_provenance = actual[key]
        if actual_frame != expected_frame:
            raise ContractValidationError(
                "Physical target coordinate-frame route mismatches canonical Box3D.frame_id"
            )
        if actual_provenance != expected_provenance:
            raise ContractValidationError(
                "Physical target provenance route mismatches its canonical row"
            )


def _transform_box_to_ledger(
    box: torch.Tensor,
    *,
    descriptor: LedgerSampleDescriptor,
    window: CooperativeWindow,
    time_index: int,
    source_frame_id: str,
) -> torch.Tensor:
    """Transform one target using canonical geometry only on the loss side.

    Inference descriptors intentionally contain routes only for observed
    agent/map/signal context.  A target-only box frame is connected to one of
    those canonical inference sources through the scene TransformGraph here,
    without injecting the target frame or its route into model inference.
    """

    if time_index < 0 or time_index >= len(window.scenes):
        raise ContractValidationError("Physical target time index is out of range")
    scene = window.scenes[time_index]
    if scene is None:
        raise ContractValidationError("Physical target cannot refer to temporal padding")
    if source_frame_id not in scene.transform_graph.frames:
        raise ContractValidationError(
            "A physical target source frame is absent from canonical geometry"
        )
    if source_frame_id == descriptor.ledger_frame_id:
        # The target is already expressed in the persistent ledger frame.
        # Returning it directly is both the exact geometric operation and
        # avoids a numerically lossy source->anchor->source round trip through
        # independently validated canonical transforms.
        return box.clone()
    graph = TransformGraph(scene.transform_graph)
    anchor_routes = tuple(
        sorted(
            (
                route
                for route in descriptor.transforms
                if route.time_index == time_index
                and route.scene_uid == scene.scene_uid
                and route.transform_valid
                and route.target_frame_id == descriptor.ledger_frame_id
                and route.canonical_source_frame_id in scene.transform_graph.frames
            ),
            key=lambda route: (
                route.canonical_source_frame_id != source_frame_id,
                route.canonical_source_frame_id,
                route.source_frame_id,
            ),
        )
    )
    if not anchor_routes:
        raise ContractValidationError(
            "A physical target lacks an observed-source anchor to the ledger frame"
        )
    anchor = anchor_routes[0]
    try:
        source_to_anchor = graph.resolve(
            source_frame_id, anchor.canonical_source_frame_id
        ).matrix
        transform = compose_transforms(
            source_to_anchor,
            as_transform(np.asarray(anchor.transform_4x4, dtype=np.float64)),
        )
    except TransformGraphError as error:
        raise ContractValidationError(
            "A physical target lacks an authoritative loss-side source-to-ledger route"
        ) from error
    source_center = np.asarray(box[:3].tolist(), dtype=np.float64)
    target_center = transform[:3, :3] @ source_center + transform[:3, 3]
    source_rotation = quaternion_xyzw_to_rotation(box[6:10].tolist())
    target_rotation = transform[:3, :3] @ source_rotation
    target_quaternion = rotation_to_quaternion_xyzw(target_rotation)
    result = box.clone()
    result[:3] = torch.tensor(target_center, dtype=box.dtype)
    result[6:10] = torch.tensor(target_quaternion, dtype=box.dtype)
    return result


def build_physical_task_supervision(
    batch: CooperativeBatch,
    descriptors: tuple[LedgerSampleDescriptor, ...],
    *,
    windows: tuple[CooperativeWindow, ...],
    native_availability: Mapping[str, torch.Tensor],
    training_mask: Mapping[str, torch.Tensor],
    complete_annotation_by_sample: torch.Tensor | None = None,
    model_input_interface_version: str = MODEL_INPUT_VERSION,
) -> TaskSupervision:
    """Build latest-time physical targets without exposing them to inference."""

    batch_size = len(batch.identity.sample_uids)
    if len(windows) != batch_size:
        raise ContractValidationError("Physical target windows and samples disagree")
    if len(descriptors) != batch_size:
        raise ContractValidationError("Physical target descriptors and samples disagree")
    if any(
        descriptor.sample_uid != batch.identity.sample_uids[sample_index]
        for sample_index, descriptor in enumerate(descriptors)
    ):
        raise ContractValidationError(
            "Physical target descriptor order differs from packed sample order"
        )
    for sample_index, window in enumerate(windows):
        if window.sample_uid != batch.identity.sample_uids[sample_index]:
            raise ContractValidationError(
                "Physical target window order differs from packed sample order"
            )
        if len(window.scenes) != batch.temporal.valid.shape[1]:
            raise ContractValidationError(
                "Physical target window length differs from packed temporal axis"
            )
        expected_scene_uids = tuple(
            scene.scene_uid if scene is not None else None for scene in window.scenes
        )
        if expected_scene_uids != batch.temporal.scene_uid_table[sample_index]:
            raise ContractValidationError(
                "Physical target canonical scenes differ from packed scene identity"
            )
    # This is the first production boundary allowed to consume physical
    # annotation tensors.  Validate the complete v1.0.2 target sidecar here,
    # then bind every packed route back to the canonical loss-side row.
    validate_cooperative_batch(
        batch, interface_version=model_input_interface_version
    )
    _validate_physical_object_source_routes(batch, windows)
    _validate_mask_tables(native_availability, training_mask, batch_size)
    _require_cpu(batch.objects.index, "Physical target")
    _require_cpu(
        batch.objects.coordinate_frame_index,
        "Physical target coordinate frame",
    )
    _require_cpu(
        batch.objects.boxes_center_size_quaternion,
        "Physical target geometry",
    )
    latest_time: list[int] = []
    for sample_index in range(batch_size):
        valid = torch.nonzero(batch.temporal.valid[sample_index], as_tuple=False).flatten()
        if valid.numel() == 0:
            raise ContractValidationError("Physical target sample has no valid timestep")
        latest_time.append(int(valid[-1].item()))

    candidate_rows: list[tuple[list[int], list[int]]] = [
        ([], []) for _ in range(batch_size)
    ]
    for row, index in enumerate(batch.objects.index.tolist()):
        sample_index, time_index, source_agent, scope = (
            int(value) for value in index
        )
        if time_index == latest_time[sample_index] and bool(batch.objects.valid[row].item()):
            if scope == 0:
                if source_agent != -1:
                    raise ContractValidationError(
                        "World-scope target must not identify a source agent"
                    )
                candidate_rows[sample_index][0].append(row)
            elif scope == 1:
                if (
                    source_agent < 0
                    or source_agent >= batch.agents.valid.shape[2]
                    or batch.agents.uid_table[sample_index][source_agent] is None
                ):
                    raise ContractValidationError(
                        "Local-scope target refers to an invalid physical agent"
                    )
                candidate_rows[sample_index][1].append(row)
            else:
                raise ContractValidationError(
                    "Unknown physical annotation scope code"
                )

    selected: list[int] = []
    scope_accounting: list[PhysicalAnnotationScopeAccounting] = []
    for sample_index, (world_rows, local_rows) in enumerate(candidate_rows):
        if world_rows:
            selected_rows = world_rows
            discarded_rows = local_rows
            selected_scope = "world"
        elif local_rows:
            selected_rows = local_rows
            discarded_rows = []
            selected_scope = "local"
        else:
            selected_rows = []
            discarded_rows = []
            selected_scope = "none"
        selected.extend(selected_rows)
        scope_accounting.append(
            PhysicalAnnotationScopeAccounting(
                sample_index=sample_index,
                time_index=latest_time[sample_index],
                selected_scope=selected_scope,
                world_candidate_count=len(world_rows),
                local_candidate_count=len(local_rows),
                selected_source_uids=tuple(
                    batch.objects.canonical_uid_table[row]
                    for row in selected_rows
                ),
                discarded_source_uids=tuple(
                    batch.objects.canonical_uid_table[row]
                    for row in discarded_rows
                ),
                selected_provenance_indices=tuple(
                    int(batch.objects.provenance_index[row].item())
                    for row in selected_rows
                ),
                discarded_provenance_indices=tuple(
                    int(batch.objects.provenance_index[row].item())
                    for row in discarded_rows
                ),
            )
        )

    if complete_annotation_by_sample is None:
        # Negative objectness supervision is allowed only when the canonical
        # dataset contract proves that the selected *world* target population
        # is exhaustive.  A merely present target sidecar is not such proof:
        # local-only labels, range/visibility-qualified labels, quarantined
        # rows, missing assets, and partial/hidden GT all leave unmatched
        # hypotheses semantically unknown.
        completeness: list[bool] = []
        for sample_index, accounting in enumerate(scope_accounting):
            scene = windows[sample_index].scenes[latest_time[sample_index]]
            if scene is None:
                raise ContractValidationError(
                    "Physical annotation completeness scene is absent"
                )
            detection_ground_truth = tuple(
                item
                for item in scene.ground_truth_availability
                if "detection" in item.task.lower()
            )
            scope_classes = tuple(scene.annotation_scope.classes.values())
            exhaustive_classes = {
                item.canonical_class
                for item in scope_classes
                if item.status is ClassScopeStatus.EXHAUSTIVE
            }
            policy_classes = set(scene.annotation_policy.exhaustive_classes)
            selected_world_population = (
                accounting.selected_scope == "world"
                or (
                    accounting.selected_scope == "none"
                    and accounting.world_candidate_count == 0
                    and accounting.local_candidate_count == 0
                )
            )
            completeness.append(
                len(detection_ground_truth) == 1
                and detection_ground_truth[0].allows_negative_targets
                and detection_ground_truth[0].scope == scene.annotation_scope
                and not scene.evaluation_protocol.hidden_test_gt
                and bool(scope_classes)
                and all(
                    item.status is ClassScopeStatus.EXHAUSTIVE
                    and item.range_m is None
                    for item in scope_classes
                )
                and policy_classes == exhaustive_classes
                and bool(policy_classes)
                and scene.annotation_policy.min_visibility_requirement is None
                and scene.annotation_policy.min_lidar_points_requirement is None
                and not scene.integrity_exceptions
                and not scene.missing_raw_assets
                and selected_world_population
                and accounting.world_candidate_count == len(scene.world_objects)
            )
        complete_annotation_by_sample = torch.tensor(
            completeness, dtype=torch.bool
        )
    if complete_annotation_by_sample.shape != (batch_size,):
        raise ContractValidationError("Physical annotation completeness shape mismatch")

    boxes: list[torch.Tensor] = []
    sample_indices: list[int] = []
    classes: list[int] = []
    tracks: list[int] = []
    track_valid: list[bool] = []
    target_uids: list[str] = []
    track_lookup = {
        (item.batch_index, item.packed_track_index): item.canonical_track_uid
        for item in batch.objects.tracks
        if item.authoritative
    }
    used_track_uids: dict[str, int] = {}
    packed_track_indices: list[int] = []
    original_track_times: dict[tuple[int, int], set[int]] = defaultdict(set)
    for row in range(batch.objects.valid.shape[0]):
        if not bool(batch.objects.track_valid[row].item()):
            continue
        original_track_times[
            (
                int(batch.objects.index[row, 0].item()),
                int(batch.objects.track_index[row].item()),
            )
        ].add(int(batch.objects.index[row, 1].item()))
    selected_time_indices: list[int] = []
    target_frame_ids: list[str] = []
    for row in selected:
        sample_index, time_index, source_agent, scope = (
            int(value) for value in batch.objects.index[row].tolist()
        )
        box = batch.objects.boxes_center_size_quaternion[row]
        # Candidate scope/agent consistency was validated before applying the
        # dataset-independent world-preferred selection policy.
        assert scope in (0, 1)
        source_frame_index = int(
            batch.objects.coordinate_frame_index[row].item()
        )
        source_frame_id = batch.coordinate_frames.resolve(source_frame_index)
        box = _transform_box_to_ledger(
            box,
            descriptor=descriptors[sample_index],
            window=windows[sample_index],
            time_index=time_index,
            source_frame_id=source_frame_id,
        )
        boxes.append(box)
        sample_indices.append(sample_index)
        classes.append(int(batch.objects.model_class_id[row].item()))
        authoritative = bool(batch.objects.track_valid[row].item())
        packed = int(batch.objects.track_index[row].item()) if authoritative else -1
        canonical_track = track_lookup.get((sample_index, packed)) if authoritative else None
        if authoritative and canonical_track is None:
            raise ContractValidationError("Authoritative physical track lookup failed")
        if canonical_track is not None:
            scoped_track_uid = (
                f"{descriptors[sample_index].sequence_uid}|{canonical_track}"
            )
            if scoped_track_uid not in used_track_uids:
                used_track_uids[scoped_track_uid] = len(used_track_uids)
            track_value = used_track_uids[scoped_track_uid]
        else:
            track_value = -1
        tracks.append(track_value)
        track_valid.append(canonical_track is not None)
        packed_track_indices.append(packed)
        selected_time_indices.append(time_index)
        target_frame_ids.append(descriptors[sample_index].ledger_frame_id)
        target_uids.append(batch.objects.canonical_uid_table[row])

    frame_table = tuple(sorted({item.ledger_frame_id for item in descriptors}))
    frame_index_by_id = {
        frame_id: index for index, frame_id in enumerate(frame_table)
    }
    detection = DetectionTargets(
        sample_index=torch.tensor(sample_indices, dtype=torch.int64),
        boxes_center_size_quaternion=(
            torch.stack(boxes)
            if boxes
            else torch.empty((0, 10), dtype=torch.float32)
        ),
        coordinate_frame_index=torch.tensor(
            [frame_index_by_id[frame_id] for frame_id in target_frame_ids],
            dtype=torch.int64,
        ),
        model_class_id=torch.tensor(classes, dtype=torch.int64),
        track_index=torch.tensor(tracks, dtype=torch.int64),
        track_valid=torch.tensor(track_valid, dtype=torch.bool),
        target_uid_table=tuple(target_uids),
        track_uid_table=tuple(
            uid for uid, _ in sorted(used_track_uids.items(), key=lambda item: item[1])
        ),
        coordinate_frame_id_table=frame_table,
        complete_annotation_by_sample=complete_annotation_by_sample.to(torch.bool),
        annotation_scope_accounting=tuple(scope_accounting),
    )
    semantic = SemanticTargets(
        sample_index=detection.sample_index,
        position_xyz=detection.boxes_center_size_quaternion[:, :3],
        position_valid=torch.ones((detection.target_count, 3), dtype=torch.bool),
        coordinate_frame_index=detection.coordinate_frame_index,
        model_class_id=detection.model_class_id,
        target_uid_table=detection.target_uid_table,
        coordinate_frame_id_table=detection.coordinate_frame_id_table,
    )
    tracked_rows = [index for index, valid in enumerate(track_valid) if valid]
    tracking = TrackingTargets(
        sample_index=torch.tensor(
            [sample_indices[index] for index in tracked_rows], dtype=torch.int64
        ),
        target_index=torch.tensor(tracked_rows, dtype=torch.int64),
        authoritative_track_index=torch.tensor(
            [tracks[index] for index in tracked_rows], dtype=torch.int64
        ),
        persistence_target=torch.tensor(
            [
                any(
                    observed_time < selected_time_indices[index]
                    for observed_time in original_track_times[
                        (sample_indices[index], packed_track_indices[index])
                    ]
                )
                for index in tracked_rows
            ],
            dtype=torch.bool,
        ),
        lifecycle_target=torch.tensor(
            [
                int(
                    HypothesisLifecycleCode.ACTIVE
                    if any(
                        observed_time < selected_time_indices[index]
                        for observed_time in original_track_times[
                            (sample_indices[index], packed_track_indices[index])
                        ]
                    )
                    else HypothesisLifecycleCode.NEW
                )
                for index in tracked_rows
            ],
            dtype=torch.int64,
        ),
        track_uid_table=detection.track_uid_table,
    )
    return TaskSupervision(
        sample_uids=batch.identity.sample_uids,
        root_type=BatchRootType.COOPERATIVE_PHYSICAL,
        native_availability=native_availability,
        training_mask=training_mask,
        detection=detection,
        semantic=semantic,
        tracking=tracking,
    )


def _trajectory_rows_by_track(
    batch: TrajectoryBatch,
) -> dict[tuple[int, str], list[int]]:
    _require_cpu(batch.trajectories.state_scene_index, "Trajectory target")
    track_uid = {
        (item.batch_index, item.packed_track_index): item.canonical_track_uid
        for item in batch.trajectories.tracks
        if item.authoritative
    }
    rows: dict[tuple[int, str], list[int]] = defaultdict(list)
    for row in range(batch.trajectories.state_scene_index.shape[0]):
        sample = int(batch.trajectories.state_scene_index[row].item())
        packed = int(batch.trajectories.state_track_index[row].item())
        uid = track_uid.get((sample, packed))
        if uid is None:
            raise ContractValidationError("Trajectory-native target lost track identity")
        rows[(sample, uid)].append(row)
    for values in rows.values():
        values.sort(
            key=lambda row: (
                float(batch.trajectories.state_timestamp_seconds[row].item()),
                int(batch.trajectories.source_row_number[row].item()),
            )
        )
    return rows


def build_trajectory_task_supervision(
    history_batch: TrajectoryBatch,
    future_target_batch: TrajectoryBatch,
    *,
    native_availability: Mapping[str, torch.Tensor],
    training_mask: Mapping[str, torch.Tensor],
) -> TaskSupervision:
    """Build future-only targets from a batch never passed to the model path."""

    batch_size = len(history_batch.identity.sample_uids)
    if len(future_target_batch.identity.sample_uids) != batch_size:
        raise ContractValidationError("History and future target batch sizes differ")
    _validate_mask_tables(native_availability, training_mask, batch_size)
    history = _trajectory_rows_by_track(history_batch)
    future = _trajectory_rows_by_track(future_target_batch)
    sample_indices: list[int] = []
    current_positions: list[torch.Tensor] = []
    current_z: list[torch.Tensor] = []
    current_z_valid: list[bool] = []
    future_rows: list[list[int]] = []
    track_uids: list[str] = []
    coordinate_frame_ids: list[str] = []
    semantic_classes: list[int] = []
    semantic_uids: list[str] = []
    for (sample, uid), rows in sorted(history.items()):
        current_row = rows[-1]
        current_time = float(
            history_batch.trajectories.state_timestamp_seconds[current_row].item()
        )
        candidates = [
            row
            for row in future.get((sample, uid), ())
            if float(future_target_batch.trajectories.state_timestamp_seconds[row].item())
            > current_time
        ]
        sample_indices.append(sample)
        current_positions.append(history_batch.trajectories.xy[current_row])
        current_z.append(history_batch.trajectories.z[current_row])
        current_z_valid.append(
            bool(history_batch.trajectories.z_valid[current_row].item())
        )
        future_rows.append(candidates)
        track_uids.append(uid)
        current_frame_index = int(
            history_batch.trajectories.coordinate_frame_index[current_row].item()
        )
        coordinate_frame_ids.append(
            history_batch.coordinate_frames.frame_ids[current_frame_index]
        )
        semantic_classes.append(
            int(history_batch.trajectories.model_class_id[current_row].item())
        )
        semantic_uids.append(
            f"{uid}:row:{int(history_batch.trajectories.source_row_number[current_row].item())}"
        )

    horizon_count = max((len(rows) for rows in future_rows), default=0)
    target_xy = torch.zeros((len(future_rows), horizon_count, 2), dtype=torch.float32)
    target_valid = torch.zeros((len(future_rows), horizon_count), dtype=torch.bool)
    horizon_values = torch.zeros((len(future_rows), horizon_count), dtype=torch.float64)
    time_basis = torch.full(
        (len(future_rows), horizon_count),
        int(TemporalTargetBasisCode.PRECISE_SECONDS),
        dtype=torch.int8,
    )
    source_uids: list[str | None] = []
    for target_index, rows in enumerate(future_rows):
        sample = sample_indices[target_index]
        uid = track_uids[target_index]
        history_row = history[(sample, uid)][-1]
        current_time = float(
            history_batch.trajectories.state_timestamp_seconds[history_row].item()
        )
        row_uids: list[str] = []
        for horizon_index, row in enumerate(rows):
            future_time = float(
                future_target_batch.trajectories.state_timestamp_seconds[row].item()
            )
            future_frame_index = int(
                future_target_batch.trajectories.coordinate_frame_index[row].item()
            )
            future_frame_id = future_target_batch.coordinate_frames.frame_ids[
                future_frame_index
            ]
            if future_frame_id != coordinate_frame_ids[target_index]:
                raise ContractValidationError(
                    "Forecast history and future target coordinate frames disagree"
                )
            target_xy[target_index, horizon_index] = future_target_batch.trajectories.xy[row]
            target_valid[target_index, horizon_index] = True
            horizon_values[target_index, horizon_index] = future_time - current_time
            row_uids.append(
                f"{uid}:row:{int(future_target_batch.trajectories.source_row_number[row].item())}"
            )
        source_uids.append("|".join(row_uids) if row_uids else None)
    # Canonical track identities are sequence-scoped and can recur in multiple
    # temporal samples.  Preserve one table entry so cross-time supervision sees
    # those rows as the same authoritative identity.
    track_table = tuple(dict.fromkeys(track_uids))
    track_index_by_uid = {uid: index for index, uid in enumerate(track_table)}
    frame_table = tuple(sorted(set(coordinate_frame_ids)))
    frame_index_by_id = {frame_id: index for index, frame_id in enumerate(frame_table)}
    forecasting = ForecastTargets(
        sample_index=torch.tensor(sample_indices, dtype=torch.int64),
        current_position_xy=(
            torch.stack(current_positions)
            if current_positions
            else torch.empty((0, 2), dtype=torch.float32)
        ),
        current_position_valid=torch.ones(len(current_positions), dtype=torch.bool),
        target_position_xy=target_xy,
        target_valid=target_valid,
        horizon_values=horizon_values,
        time_basis=time_basis,
        authoritative_track_index=torch.tensor(
            [track_index_by_uid[uid] for uid in track_uids], dtype=torch.int64
        ),
        track_valid=torch.ones(len(track_uids), dtype=torch.bool),
        coordinate_frame_index=torch.tensor(
            [frame_index_by_id[frame_id] for frame_id in coordinate_frame_ids],
            dtype=torch.int64,
        ),
        track_uid_table=track_table,
        coordinate_frame_id_table=frame_table,
        source_target_uids=tuple(source_uids),
    )
    semantic = SemanticTargets(
        sample_index=torch.tensor(sample_indices, dtype=torch.int64),
        position_xyz=torch.cat(
            (
                forecasting.current_position_xy,
                (
                    torch.stack(current_z).to(torch.float32).unsqueeze(-1)
                    if current_z
                    else torch.empty((0, 1), dtype=torch.float32)
                ),
            ),
            dim=-1,
        ),
        position_valid=torch.stack(
            (
                forecasting.current_position_valid,
                forecasting.current_position_valid,
                torch.tensor(current_z_valid, dtype=torch.bool),
            ),
            dim=-1,
        ),
        coordinate_frame_index=forecasting.coordinate_frame_index,
        model_class_id=torch.tensor(semantic_classes, dtype=torch.int64),
        target_uid_table=tuple(semantic_uids),
        coordinate_frame_id_table=forecasting.coordinate_frame_id_table,
    )
    tracking = TrackingTargets(
        sample_index=forecasting.sample_index,
        target_index=torch.arange(len(track_uids), dtype=torch.int64),
        authoritative_track_index=forecasting.authoritative_track_index,
        persistence_target=torch.tensor(
            [
                any(
                    float(history_batch.trajectories.state_timestamp_seconds[row].item())
                    < float(
                        history_batch.trajectories.state_timestamp_seconds[
                            history[(sample, uid)][-1]
                        ].item()
                    )
                    for row in history[(sample, uid)][:-1]
                )
                for sample, uid in zip(sample_indices, track_uids, strict=True)
            ],
            dtype=torch.bool,
        ),
        lifecycle_target=torch.tensor(
            [
                int(
                    HypothesisLifecycleCode.ACTIVE
                    if any(
                        float(
                            history_batch.trajectories.state_timestamp_seconds[row].item()
                        )
                        < float(
                            history_batch.trajectories.state_timestamp_seconds[
                                history[(sample, uid)][-1]
                            ].item()
                        )
                        for row in history[(sample, uid)][:-1]
                    )
                    else HypothesisLifecycleCode.NEW
                )
                for sample, uid in zip(sample_indices, track_uids, strict=True)
            ],
            dtype=torch.int64,
        ),
        track_uid_table=track_table,
    )
    return TaskSupervision(
        sample_uids=history_batch.identity.sample_uids,
        root_type=BatchRootType.TRAJECTORY_NATIVE,
        native_availability=native_availability,
        training_mask=training_mask,
        semantic=semantic,
        tracking=tracking,
        forecasting=forecasting,
    )


def history_only_trajectory_window(
    window: TrajectoryTaskWindow,
    *,
    policy: TrajectoryWindowPolicy,
    model_input_interface_version: str = MODEL_INPUT_VERSION,
) -> HistoryOnlyTrajectoryWindow:
    """Strip every future index from the inference window, preserving targets outside it."""

    if window.policy_id != policy.policy_id:
        raise ContractValidationError(
            "Trajectory history proof and declared sampling policy disagree"
        )
    if not window.history_indices:
        raise ContractValidationError(
            "Forecast training requires an explicit non-empty history partition"
        )
    history = tuple(window.history_indices)
    if any(index in history for index in window.future_indices):
        raise ContractValidationError("Trajectory history and future partitions overlap")
    if policy.history_steps is None:
        if window.future_indices or tuple(window.selected_timestamp_indices) != history:
            raise ContractValidationError(
                "Full-native-axis trajectory inference cannot carry a future partition"
            )
    elif (
        len(history) != policy.history_steps
        or len(window.future_indices) != policy.future_steps
        or tuple((*history, *window.future_indices))
        != tuple(window.selected_timestamp_indices)
    ):
        raise ContractValidationError(
            "Trajectory history/future partition disagrees with its sampling policy"
        )
    history_window = replace(
        window,
        selected_timestamp_indices=history,
        future_indices=(),
        sample_uid=trajectory_sample_uid(
            window.scene,
            history,
            window_policy_id=window.policy_id,
            interface_version=model_input_interface_version,
        ),
    )
    return HistoryOnlyTrajectoryWindow(
        interface_version=HISTORY_ONLY_TRAJECTORY_INPUT_VERSION,
        window=history_window,
        source_sample_uid=window.sample_uid,
        source_selected_timestamp_indices=tuple(window.selected_timestamp_indices),
        excluded_future_timestamp_indices=tuple(window.future_indices),
        _factory_token=_HISTORY_ONLY_FACTORY_TOKEN,
    )


def mark_history_only_trajectory_batch(
    batch: TrajectoryBatch,
    windows: tuple[HistoryOnlyTrajectoryWindow, ...],
) -> HistoryOnlyTrajectoryInput:
    """Bind a built batch to its explicit history-only window proof."""

    if len(windows) != len(batch.identity.sample_uids):
        raise ContractValidationError(
            "History-only trajectory windows and batch size disagree"
        )
    if not all(isinstance(window, HistoryOnlyTrajectoryWindow) for window in windows):
        raise ContractValidationError(
            "Raw or target trajectory windows cannot attest history-only inference"
        )
    if tuple(window.sample_uid for window in windows) != batch.identity.sample_uids:
        raise ContractValidationError(
            "History-only trajectory windows and batch identities disagree"
        )
    offsets = batch.trajectories.timestamp_axis_offsets
    _require_cpu(offsets, "History-only trajectory timestamp-axis offsets")
    offset_values = tuple(int(value) for value in offsets.tolist())
    if len(offset_values) != len(windows) + 1:
        raise ContractValidationError(
            "History-only trajectory batch timestamp-axis offsets are malformed"
        )
    axis_lengths = tuple(
        offset_values[index + 1] - offset_values[index]
        for index in range(len(windows))
    )
    return HistoryOnlyTrajectoryInput(
        interface_version=HISTORY_ONLY_TRAJECTORY_INPUT_VERSION,
        batch=batch,
        sample_uids=batch.identity.sample_uids,
        selected_timestamp_indices=tuple(
            tuple(window.selected_timestamp_indices) for window in windows
        ),
        history_timestamp_indices=tuple(
            tuple(window.history_indices) for window in windows
        ),
        future_timestamp_indices=tuple(
            tuple(window.future_indices) for window in windows
        ),
        source_root_uids=tuple(
            window.scene.trajectory_scene_uid for window in windows
        ),
        source_window_sample_uids=tuple(
            window.source_sample_uid for window in windows
        ),
        source_selected_timestamp_indices=tuple(
            window.source_selected_timestamp_indices for window in windows
        ),
        excluded_future_timestamp_indices=tuple(
            window.excluded_future_timestamp_indices for window in windows
        ),
        selected_native_timestamp_identities=tuple(
            tuple(
                window.scene.native_timestamp_identities[index]
                for index in window.selected_timestamp_indices
            )
            for window in windows
        ),
        timestamp_axis_lengths=axis_lengths,
        _factory_token=_HISTORY_ONLY_FACTORY_TOKEN,
    )


def empty_forecast_query(*, batch_size: int) -> ForecastQuery:
    """Create a target-free empty runtime query for non-forecasting samples."""

    if batch_size < 1:
        raise ContractValidationError("Forecast query batch size must be positive")
    return ForecastQuery(
        horizon_values=torch.empty((batch_size, 0), dtype=torch.float64),
        horizon_valid=torch.empty((batch_size, 0), dtype=torch.bool),
        time_basis=torch.empty((batch_size, 0), dtype=torch.int8),
    )


def forecast_query_from_history_windows(
    windows: tuple[HistoryOnlyTrajectoryWindow, ...],
) -> ForecastQuery:
    """Build exact runtime horizons from sampler policy, never future target rows."""

    if not windows:
        raise ContractValidationError("Forecast query requires history-window proofs")
    values_by_sample: list[tuple[float, ...]] = []
    for window in windows:
        if not isinstance(window, HistoryOnlyTrajectoryWindow):
            raise ContractValidationError(
                "Forecast query schedule requires verified history-only windows"
            )
        history = tuple(window.history_indices)
        future = tuple(window.excluded_future_timestamp_indices)
        current_time = float(window.scene.timestamps_seconds[history[-1]])
        values = tuple(
            float(window.scene.timestamps_seconds[index]) - current_time
            for index in future
        )
        if any(not math.isfinite(value) or value <= 0.0 for value in values):
            raise ContractValidationError(
                "Forecast query partition contains a non-positive/non-finite horizon"
            )
        if any(right <= left for left, right in zip(values, values[1:])):
            raise ContractValidationError(
                "Forecast query partition horizons must be strictly increasing"
            )
        values_by_sample.append(values)
    width = max(map(len, values_by_sample), default=0)
    batch_size = len(windows)
    horizons = torch.zeros((batch_size, width), dtype=torch.float64)
    valid = torch.zeros((batch_size, width), dtype=torch.bool)
    basis = torch.zeros((batch_size, width), dtype=torch.int8)
    for sample, values in enumerate(values_by_sample):
        for index, value in enumerate(values):
            horizons[sample, index] = value
            valid[sample, index] = True
            basis[sample, index] = int(TemporalTargetBasisCode.PRECISE_SECONDS)
    return ForecastQuery(horizon_values=horizons, horizon_valid=valid, time_basis=basis)


__all__ = [
    "build_physical_task_supervision",
    "build_trajectory_task_supervision",
    "empty_forecast_query",
    "forecast_query_from_history_windows",
    "history_only_trajectory_window",
    "mark_history_only_trajectory_batch",
]
