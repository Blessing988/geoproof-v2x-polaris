"""Streaming metadata-only census for the model-input sampling boundary."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any

from geoproof.contracts.v1_5 import (
    CooperativeScene,
    GroundTruthState,
    SensorModality,
)
from geoproof.exceptions import ContractValidationError
from geoproof.model_input.temporal import (
    cooperative_window_group_key,
    scene_is_sampleable,
)


def _counter_payload(counter: Counter[int]) -> dict[str, int]:
    return {str(key): value for key, value in sorted(counter.items())}


def _native_track_target_available(scene: CooperativeScene) -> bool:
    objects = list(scene.world_objects)
    for agent in scene.agents:
        objects.extend(agent.local_objects)
    return any(item.track_id is not None for item in objects)


def _hidden_or_unreleased(scene: CooperativeScene) -> bool:
    unavailable = {GroundTruthState.HIDDEN, GroundTruthState.UNRELEASED}
    return scene.evaluation_protocol.hidden_test_gt or any(
        item.state in unavailable for item in scene.ground_truth_availability
    )


@dataclass(slots=True)
class CooperativeCensusAccumulator:
    """Accumulate one record per canonical scene without retaining scene objects."""

    t_hist: int = 5
    canonical_root_count: int = 0
    sequence_capable_count: int = 0
    precise_time_count: int = 0
    ordinal_time_count: int = 0
    unknown_time_count: int = 0
    track_supervised_count: int = 0
    map_enabled_count: int = 0
    hidden_input_only_count: int = 0
    agent_distribution: Counter[int] = field(default_factory=Counter)
    camera_per_agent_distribution: Counter[int] = field(default_factory=Counter)
    lidar_per_scene_distribution: Counter[int] = field(default_factory=Counter)
    split_distribution: Counter[str] = field(default_factory=Counter)
    group_sizes: Counter[tuple[str, ...]] = field(default_factory=Counter)
    group_positions: dict[tuple[str, ...], set[tuple[str, float | int]]] = field(
        default_factory=lambda: defaultdict(set)
    )
    seen_scene_uids: set[str] = field(default_factory=set)

    def __post_init__(self) -> None:
        if self.t_hist <= 0:
            raise ContractValidationError("Census T_hist must be positive")

    def observe(self, scene: CooperativeScene) -> None:
        if not scene_is_sampleable(scene):
            raise ContractValidationError(
                f"Adapter enumerated a non-sampleable scene: {scene.scene_uid}"
            )
        if scene.scene_uid in self.seen_scene_uids:
            raise ContractValidationError(
                f"Duplicate canonical scene in census: {scene.scene_uid}"
            )
        self.seen_scene_uids.add(scene.scene_uid)
        self.canonical_root_count += 1
        self.split_distribution[scene.split or "__unassigned__"] += 1
        self.agent_distribution[len(scene.agents)] += 1
        lidar_count = 0
        for agent in scene.agents:
            camera_count = sum(
                sensor.modality is SensorModality.CAMERA for sensor in agent.sensors
            )
            self.camera_per_agent_distribution[camera_count] += 1
            lidar_count += sum(
                sensor.modality is SensorModality.LIDAR for sensor in agent.sensors
            )
        self.lidar_per_scene_distribution[lidar_count] += 1

        if scene.sequence_uid is not None:
            self.sequence_capable_count += 1
            group = cooperative_window_group_key(scene)
            self.group_sizes[group] += 1
            if scene.frame_index is not None:
                position: tuple[str, float | int] = ("frame", scene.frame_index)
            elif scene.reference_timestamp is not None:
                position = ("time", scene.reference_timestamp)
            else:
                position = ("uid", scene.scene_uid)
            if position in self.group_positions[group]:
                raise ContractValidationError(
                    f"Duplicate authoritative temporal position in {group}: {position}"
                )
            self.group_positions[group].add(position)

        if (
            scene.capabilities.has_precise_timestamps
            and scene.reference_timestamp is not None
        ):
            self.precise_time_count += 1
        elif scene.frame_index is not None:
            self.ordinal_time_count += 1
        else:
            self.unknown_time_count += 1

        hidden = _hidden_or_unreleased(scene)
        if hidden:
            self.hidden_input_only_count += 1
            if scene.world_objects or any(agent.local_objects for agent in scene.agents):
                raise ContractValidationError(
                    f"Hidden/unreleased scene emitted targets: {scene.scene_uid}"
                )
        elif _native_track_target_available(scene):
            self.track_supervised_count += 1
        self.map_enabled_count += int(scene.map_data is not None)

    def result(self) -> dict[str, Any]:
        no_sequence_count = self.canonical_root_count - self.sequence_capable_count
        padded_from_sequences = sum(
            min(self.t_hist - 1, size) for size in self.group_sizes.values()
        )
        padded = no_sequence_count + padded_from_sequences
        if padded > self.canonical_root_count:
            raise ContractValidationError("Padded-window census exceeds root count")
        return {
            "canonical_root_count": self.canonical_root_count,
            "sequence_capable_count": self.sequence_capable_count,
            "authoritative_sequence_count": len(self.group_sizes),
            "temporal_window_count": self.canonical_root_count,
            "padded_history_window_count": padded,
            "full_history_window_count": self.canonical_root_count - padded,
            "precise_time_window_count": self.precise_time_count,
            "ordinal_time_window_count": self.ordinal_time_count,
            "unknown_time_window_count": self.unknown_time_count,
            "agent_count_distribution": _counter_payload(self.agent_distribution),
            "camera_count_per_agent_distribution": _counter_payload(
                self.camera_per_agent_distribution
            ),
            "lidar_observation_count_per_scene_distribution": _counter_payload(
                self.lidar_per_scene_distribution
            ),
            "track_supervised_window_count": self.track_supervised_count,
            "map_enabled_window_count": self.map_enabled_count,
            "hidden_gt_input_only_windows": self.hidden_input_only_count,
            "split_distribution": dict(sorted(self.split_distribution.items())),
            "observed_max_agents": max(self.agent_distribution, default=0),
            "observed_max_cameras_per_agent": max(
                self.camera_per_agent_distribution, default=0
            ),
            "observed_max_lidars_per_scene": max(
                self.lidar_per_scene_distribution, default=0
            ),
        }


__all__ = ["CooperativeCensusAccumulator"]
