"""Authoritative, split-safe temporal sampling for both canonical roots."""

from __future__ import annotations

from collections import defaultdict

from geoproof.contracts.v1_5 import (
    CooperativeScene,
    IntegrityClassification,
    ReviewStatus,
    TrajectoryScene,
)
from geoproof.exceptions import ContractValidationError
from geoproof.model_input.identity import cooperative_sample_uid, trajectory_sample_uid
from geoproof.model_input.types import (
    CameraPreprocessingPolicy,
    CooperativeWindow,
    CooperativeWindowPolicy,
    TrajectoryTaskWindow,
    TrajectoryWindowPolicy,
    MODEL_INPUT_VERSION,
)


_INTRINSICALLY_BLOCKING_CLASSIFICATIONS = {
    IntegrityClassification.BLOCKS_TRAINING,
    IntegrityClassification.STILL_UNRESOLVED,
}


def scene_is_sampleable(scene: CooperativeScene) -> bool:
    if scene.split is None:
        return False
    for item in scene.integrity_exceptions:
        if item.review_status is not ReviewStatus.APPROVED:
            return False
        if item.classification in _INTRINSICALLY_BLOCKING_CLASSIFICATIONS:
            return False
        blocked = {value.lower() for value in item.blocked_uses}
        if blocked & {"training", "model_input", "sampling", "all"}:
            return False
    return True


def trajectory_scene_is_sampleable(scene: TrajectoryScene) -> bool:
    for item in scene.integrity_exceptions:
        if item.review_status is not ReviewStatus.APPROVED:
            return False
        if item.classification in _INTRINSICALLY_BLOCKING_CLASSIFICATIONS:
            return False
        blocked = {value.lower() for value in item.blocked_uses}
        if blocked & {"training", "model_input", "sampling", "all"}:
            return False
    return True


def cooperative_window_group_key(scene: CooperativeScene) -> tuple[str, ...]:
    """Return the complete authoritative boundary key used for history windows."""

    dataset = scene.provenance.dataset
    return (
        dataset.dataset_id,
        scene.split or "__unassigned__",
        scene.sequence_uid or scene.scene_uid,
        scene.evaluation_protocol.protocol_name,
        str(scene.evaluation_protocol.hidden_test_gt),
        str(scene.evaluation_protocol.requires_external_submission),
    )


def _sort_key(scene: CooperativeScene) -> tuple[int, float, str]:
    if scene.frame_index is not None:
        return (0, float(scene.frame_index), scene.scene_uid)
    if scene.reference_timestamp is not None:
        return (1, scene.reference_timestamp, scene.scene_uid)
    return (2, 0.0, scene.scene_uid)


def build_cooperative_windows(
    scenes: tuple[CooperativeScene, ...] | list[CooperativeScene],
    *,
    policy: CooperativeWindowPolicy = CooperativeWindowPolicy(),
    preprocessing: CameraPreprocessingPolicy = CameraPreprocessingPolicy(),
    interface_version: str = MODEL_INPUT_VERSION,
) -> tuple[CooperativeWindow, ...]:
    """Build one deterministic left-padded history window per eligible scene."""

    groups: dict[tuple[str, ...], list[CooperativeScene]] = defaultdict(list)
    seen_uids: set[str] = set()
    for scene in scenes:
        if scene.scene_uid in seen_uids:
            raise ContractValidationError(
                f"Duplicate canonical scene supplied to sampler: {scene.scene_uid}"
            )
        seen_uids.add(scene.scene_uid)
        if scene_is_sampleable(scene):
            groups[cooperative_window_group_key(scene)].append(scene)

    windows: list[CooperativeWindow] = []
    for group_key in sorted(groups):
        ordered = sorted(groups[group_key], key=_sort_key)
        sequence_declared = ordered[0].sequence_uid is not None
        if sequence_declared:
            frame_positions = [
                _sort_key(scene)[:2] for scene in ordered
            ]
            if len(frame_positions) != len(set(frame_positions)):
                raise ContractValidationError(
                    f"Authoritative sequence has duplicate temporal positions: {group_key}"
                )
        for current_index, current in enumerate(ordered):
            if sequence_declared:
                start = max(0, current_index - policy.t_hist + 1)
                history: tuple[CooperativeScene | None, ...] = tuple(
                    ordered[start : current_index + 1]
                )
            else:
                # No canonical sequence relationship means no inferred history.
                history = (current,)
            padding = (None,) * (policy.t_hist - len(history))
            selected = padding + history
            windows.append(
                CooperativeWindow(
                    scenes=selected,
                    policy_id=policy.policy_id,
                    sample_uid=cooperative_sample_uid(
                        selected,
                        window_policy_id=policy.policy_id,
                        preprocessing_policy_id=preprocessing.policy_id,
                        interface_version=interface_version,
                    ),
                )
            )
    return tuple(windows)


def build_trajectory_windows(
    scenes: tuple[TrajectoryScene, ...] | list[TrajectoryScene],
    *,
    policy: TrajectoryWindowPolicy = TrajectoryWindowPolicy(),
    interface_version: str = MODEL_INPUT_VERSION,
) -> tuple[TrajectoryTaskWindow, ...]:
    windows: list[TrajectoryTaskWindow] = []
    seen_uids: set[str] = set()
    for scene in sorted(scenes, key=lambda item: item.trajectory_scene_uid):
        if scene.trajectory_scene_uid in seen_uids:
            raise ContractValidationError(
                f"Duplicate trajectory scene supplied to sampler: {scene.trajectory_scene_uid}"
            )
        seen_uids.add(scene.trajectory_scene_uid)
        if not trajectory_scene_is_sampleable(scene):
            continue
        axis_size = len(scene.native_timestamp_identities)
        if policy.history_steps is None:
            selected = tuple(range(axis_size))
            windows.append(
                TrajectoryTaskWindow(
                    scene=scene,
                    selected_timestamp_indices=selected,
                    history_indices=selected,
                    future_indices=(),
                    policy_id=policy.policy_id,
                    interpolation_occurred=False,
                    sample_uid=trajectory_sample_uid(
                        scene,
                        selected,
                        window_policy_id=policy.policy_id,
                        interface_version=interface_version,
                    ),
                )
            )
            continue

        history_steps = policy.history_steps
        future_steps = policy.future_steps
        assert history_steps is not None and future_steps is not None
        first_anchor = history_steps - 1
        last_anchor = axis_size - future_steps - 1
        for anchor in range(first_anchor, last_anchor + 1, policy.anchor_stride):
            history = tuple(range(anchor - history_steps + 1, anchor + 1))
            future = tuple(range(anchor + 1, anchor + future_steps + 1))
            selected = history + future
            windows.append(
                TrajectoryTaskWindow(
                    scene=scene,
                    selected_timestamp_indices=selected,
                    history_indices=history,
                    future_indices=future,
                    policy_id=policy.policy_id,
                    interpolation_occurred=False,
                    sample_uid=trajectory_sample_uid(
                        scene,
                        selected,
                        window_policy_id=policy.policy_id,
                        interface_version=interface_version,
                    ),
                )
            )
    return tuple(windows)


__all__ = [
    "build_cooperative_windows",
    "build_trajectory_windows",
    "cooperative_window_group_key",
    "scene_is_sampleable",
    "trajectory_scene_is_sampleable",
]
