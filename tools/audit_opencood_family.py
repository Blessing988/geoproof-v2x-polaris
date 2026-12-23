"""Read-only metadata structural audit for the Milestone 1B adapter family."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from typing import Iterable, Mapping

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))

from geoproof.adapters.opencood_family import opencood_reference_receiver_id
from geoproof.adapters.opv2v import OPV2VAdapter, OPV2VAdapterConfig
from geoproof.adapters.v2v4real import (
    QUARANTINED_ANNOTATION_SCOPE,
    RAW_ANNOTATION_SCOPE,
    VALID_ANNOTATION_SCOPE,
    V2V4RealAdapter,
    V2V4RealAdapterConfig,
)
from geoproof.adapters.v2xreal import (
    CAMERA_ALIAS_AGENT,
    MALFORMED_LIDAR_AGENT,
    MALFORMED_LIDAR_FRAME,
    MALFORMED_LIDAR_SCENARIO,
    V2XRealAdapter,
    V2XRealAdapterConfig,
    V2XRealMode,
    mode_eligible_protocol_agent_order,
    official_protocol_agent_order,
)
from geoproof.adapters.v2xset import V2XSetAdapter, V2XSetAdapterConfig
from geoproof.contracts.v1_4_1 import AnnotationUnit, SensorModality
from geoproof.overlays.engine import OverlayBundle


@dataclass(frozen=True, slots=True)
class AuditTarget:
    dataset_id: str
    profile: str
    adapter: object
    pre_overlay_frame_count: int
    pre_overlay_sequence_count: int
    receiver_mapping_basis: str
    nonreference_overlay_exclusions: int = 0
    nonreference_overlay_exclusion_reason: str | None = None
    official_protocol_frame_count: int | None = None
    official_protocol_sequence_count: int | None = None
    mode_ineligible_frame_count: int = 0
    mode_ineligible_sequence_count: int = 0
    malformed_lidar_exclusion_count: int = 0


@dataclass(frozen=True, slots=True)
class V2XRealUniverseCounts:
    official_frames: int
    official_sequences: int
    eligible_frames: int
    eligible_sequences: int
    mode_ineligible_frames: int
    mode_ineligible_sequences: int
    malformed_lidar_exclusions: int


def _scenario_roots(root: Path, splits: Iterable[str]) -> Iterable[tuple[str, Path]]:
    for split in splits:
        split_root = root / split
        if not split_root.is_dir():
            continue
        for scenario in sorted(path for path in split_root.iterdir() if path.is_dir()):
            yield split, scenario


def _frame_count(scenario: Path, receiver: str) -> int:
    return sum(
        1
        for path in (scenario / receiver).glob("*.yaml")
        if not path.name.endswith("_additional.yaml")
    )


def _receiver_map(
    root: Path, splits: Iterable[str], *, kind: str
) -> tuple[dict[str, str], int, int]:
    mapping: dict[str, str] = {}
    frames = 0
    sequences = 0
    for _split, scenario in _scenario_roots(root, splits):
        agent_ids = tuple(path.name for path in scenario.iterdir() if path.is_dir())
        if not agent_ids:
            continue
        receiver = (
            opencood_reference_receiver_id(agent_ids)
            if kind == "opencood"
            else sorted(agent_ids)[0]
        )
        previous = mapping.get(scenario.name)
        if previous is not None and previous != receiver:
            raise RuntimeError(
                f"Scenario {scenario.name} has inconsistent receivers {previous}/{receiver}"
            )
        mapping[scenario.name] = receiver
        frames += _frame_count(scenario, receiver)
        sequences += 1
    return mapping, frames, sequences


def _v2xreal_pre_counts(root: Path, mode: V2XRealMode) -> V2XRealUniverseCounts:
    official_frames = 0
    official_sequences = 0
    eligible_frames = 0
    eligible_sequences = 0
    mode_ineligible_frames = 0
    mode_ineligible_sequences = 0
    malformed_lidar_exclusions = 0
    for _split, scenario in _scenario_roots(root, ("train", "val", "test")):
        agent_ids = tuple(path.name for path in scenario.iterdir() if path.is_dir())
        try:
            official_order = official_protocol_agent_order(agent_ids, mode)
        except Exception:
            continue
        official_count = _frame_count(scenario, official_order[0])
        official_frames += official_count
        official_sequences += 1
        try:
            eligible_order = mode_eligible_protocol_agent_order(agent_ids, mode)
        except Exception:
            mode_ineligible_frames += official_count
            mode_ineligible_sequences += 1
            continue
        eligible_tokens = {
            path.stem
            for path in (scenario / eligible_order[0]).glob("*.yaml")
            if not path.name.endswith("_additional.yaml")
        }
        eligible_frames += len(eligible_tokens)
        eligible_sequences += 1
        malformed = (
            _split == "train"
            and scenario.name == MALFORMED_LIDAR_SCENARIO
            and MALFORMED_LIDAR_AGENT in eligible_order
            and MALFORMED_LIDAR_FRAME in eligible_tokens
            and (
                scenario / MALFORMED_LIDAR_AGENT / f"{MALFORMED_LIDAR_FRAME}.bin"
            ).is_file()
            and (
                scenario
                / MALFORMED_LIDAR_AGENT
                / f"{MALFORMED_LIDAR_FRAME}.bin"
            ).stat().st_size
            % 16
            != 0
        )
        malformed_lidar_exclusions += int(malformed)
    return V2XRealUniverseCounts(
        official_frames=official_frames,
        official_sequences=official_sequences,
        eligible_frames=eligible_frames,
        eligible_sequences=eligible_sequences,
        mode_ineligible_frames=mode_ineligible_frames,
        mode_ineligible_sequences=mode_ineligible_sequences,
        malformed_lidar_exclusions=malformed_lidar_exclusions,
    )


def build_targets(dataset_root: Path, names: tuple[str, ...]) -> tuple[AuditTarget, ...]:
    integrity = ROOT / "metadata" / "integrity_overrides"
    targets: list[AuditTarget] = []
    if "V2XSet" in names:
        root = dataset_root / "V2XSet"
        receivers, frames, sequences = _receiver_map(
            root, ("train", "validate", "test"), kind="opencood"
        )
        adapter = V2XSetAdapter(
            V2XSetAdapterConfig(
                dataset_root=root,
                dataset_root_identity="phase0d-audited:V2XSet:full",
                receiver_by_scenario=receivers,
                overlays=OverlayBundle.from_paths(
                    (
                        integrity / "python_tagged_yaml_policy_v1.json",
                        integrity / "v2xset_camera_exception_v1.json",
                    ),
                    provenance_root=ROOT,
                ),
                sensor_mode="multimodal",
            )
        )
        targets.append(
            AuditTarget(
                "V2XSet",
                "multimodal",
                adapter,
                frames,
                sequences,
                "pinned OpenCOOD pre-shuffle ordering materialized explicitly",
            )
        )
    if "OPV2V" in names:
        root = dataset_root / "OPV2V"
        receivers, frames, sequences = _receiver_map(
            root,
            ("train", "validate", "test", "test_culver_city"),
            kind="opencood",
        )
        adapter = OPV2VAdapter(
            OPV2VAdapterConfig(
                dataset_root=root,
                dataset_root_identity="phase0d-audited:OPV2V:full",
                receiver_by_scenario=receivers,
                overlays=OverlayBundle.from_paths(
                    (
                        integrity / "python_tagged_yaml_policy_v1.json",
                        integrity / "opv2v_integrity_v1.json",
                    ),
                    provenance_root=ROOT,
                ),
                sensor_mode="multimodal",
            )
        )
        targets.append(
            AuditTarget(
                "OPV2V",
                "multimodal_detection",
                adapter,
                frames,
                sequences,
                "pinned OpenCOOD pre-shuffle ordering materialized explicitly",
            )
        )
    if "V2V4Real" in names:
        root = dataset_root / "V2V4Real"
        receivers, frames, sequences = _receiver_map(
            root, ("train", "val", "test"), kind="sorted_first"
        )
        adapter = V2V4RealAdapter(
            V2V4RealAdapterConfig(
                dataset_root=root,
                dataset_root_identity=(
                    "phase0d-audited:V2V4Real:opv2v-format-lidar-only"
                ),
                receiver_by_scenario=receivers,
                overlays=OverlayBundle.from_paths(
                    (
                        integrity / "python_tagged_yaml_policy_v1.json",
                        integrity / "v2v4real_integrity_v1.json",
                    ),
                    provenance_root=ROOT,
                ),
            )
        )
        targets.append(
            AuditTarget(
                "V2V4Real",
                "lidar_only",
                adapter,
                frames,
                sequences,
                "pinned evaluation sorted-first reference agent materialized explicitly",
                18,
                (
                    "approved validation tail mask: agent 1 frames 000409-000426 "
                    "are outside the reference-agent frame universe"
                ),
            )
        )
    if "V2X-Real" in names:
        root = dataset_root / "V2X-Real-Lidar-Cameras"
        overlays = OverlayBundle.from_paths(
            (integrity / "v2x_real_integrity_v1.json",), provenance_root=ROOT
        )
        for mode in V2XRealMode:
            counts = _v2xreal_pre_counts(root, mode)
            adapter = V2XRealAdapter(
                V2XRealAdapterConfig(
                    dataset_root=root,
                    dataset_root_identity=(
                        "phase0d-audited:V2X-Real:full-lidar-cameras"
                    ),
                    overlays=overlays,
                    mode=mode,
                    sensor_mode="multimodal",
                )
            )
            targets.append(
                AuditTarget(
                    "V2X-Real",
                    f"{mode.value}_multimodal",
                    adapter,
                    counts.eligible_frames,
                    counts.eligible_sequences,
                    "pinned QuantV2X deterministic mode order before training shuffle",
                    official_protocol_frame_count=counts.official_frames,
                    official_protocol_sequence_count=counts.official_sequences,
                    mode_ineligible_frame_count=counts.mode_ineligible_frames,
                    mode_ineligible_sequence_count=counts.mode_ineligible_sequences,
                    malformed_lidar_exclusion_count=(
                        counts.malformed_lidar_exclusions
                    ),
                )
            )
    return tuple(targets)


def audit_target(target: AuditTarget) -> dict[str, object]:
    keys = tuple(target.adapter.iter_scene_keys())  # type: ignore[attr-defined]
    agent_distribution: Counter[int] = Counter()
    sensor_distribution: Counter[int] = Counter()
    mode_distribution: Counter[str] = Counter()
    evaluation_protocol_distribution: Counter[str] = Counter()
    evaluation_route_distribution: Counter[str] = Counter()
    raw_annotation_rows = 0
    valid_native_annotation_rows = 0
    malformed_quarantined_annotation_rows = 0
    associated_objects = 0
    annotation_integrity_exceptions = 0
    annotation_integrity_exception_frames = 0
    canonical_objects_with_rejected_sources = 0
    timestamp_scenes = 0
    track_scenes = 0
    camera_scenes = 0
    calibration_scenes = 0
    static_calibration_edges = 0
    dynamic_pose_edges = 0
    transform_edge_supervision_origins: Counter[str] = Counter()
    static_edge_supervision_origins: Counter[str] = Counter()
    dynamic_edge_supervision_origins: Counter[str] = Counter()
    pose_classification_distribution: Counter[str] = Counter()
    usable_sequences: set[str] = set()
    unresolved_count = 0
    unresolved_examples: list[dict[str, str]] = []
    usable_frames = 0
    alias_scene_applications = 0
    alias_native_records: set[str] = set()
    for split, scenario_id, frame_token in keys:
        try:
            scene = target.adapter.load_scene(  # type: ignore[attr-defined]
                split=split, scenario_id=scenario_id, frame_token=frame_token
            )
        except Exception as error:
            unresolved_count += 1
            if len(unresolved_examples) < 50:
                unresolved_examples.append(
                    {
                        "record": f"{split}/{scenario_id}/{frame_token}",
                        "error": f"{type(error).__name__}: {error}",
                    }
                )
            continue
        usable_frames += 1
        usable_sequences.add(f"{split}/{scenario_id}")
        agent_distribution[len(scene.agents)] += 1
        mode_distribution[scene.cooperation_mode.value] += 1
        evaluation_protocol_distribution[scene.evaluation_protocol.protocol_name] += 1
        detection_task = (
            "multi_class_3d_object_detection"
            if target.dataset_id == "V2X-Real"
            else "3d_object_detection"
        )
        detection_ground_truth = scene.ground_truth_for_task(detection_task)
        if detection_ground_truth.evaluation_route is not None:
            evaluation_route_distribution[detection_ground_truth.evaluation_route] += 1
        pose_classifications = scene.provenance.raw_record_ids.get(
            "pose_classifications"
        )
        if isinstance(pose_classifications, Mapping):
            pose_classification_distribution.update(
                str(value) for value in pose_classifications.values()
            )
        if "camera_key_aliases" in scene.provenance.raw_record_ids:
            alias_scene_applications += 1
            alias_native_records.add(
                f"{split}/{scenario_id}/{CAMERA_ALIAS_AGENT}/{frame_token}"
            )
        for agent in scene.agents:
            sensor_distribution[len(agent.sensors)] += 1
        default_raw_rows = next(
            (
                count.value
                for count in scene.annotation_counts
                if count.unit is AnnotationUnit.ANNOTATION_ROWS
            ),
            0,
        )
        counts_by_scope = {count.scope: count.value for count in scene.annotation_counts}
        scene_raw_rows = counts_by_scope.get(RAW_ANNOTATION_SCOPE, default_raw_rows)
        raw_annotation_rows += scene_raw_rows
        valid_native_annotation_rows += counts_by_scope.get(
            VALID_ANNOTATION_SCOPE, scene_raw_rows
        )
        malformed_quarantined_annotation_rows += counts_by_scope.get(
            QUARANTINED_ANNOTATION_SCOPE, 0
        )
        associated_objects += len(scene.world_objects)
        row_integrity_exceptions = [
            item
            for item in scene.integrity_exceptions
            if item.exception_id.startswith("v2v4real_integrity_v1:non_positive_extent:")
        ]
        annotation_integrity_exceptions += len(row_integrity_exceptions)
        annotation_integrity_exception_frames += int(bool(row_integrity_exceptions))
        canonical_objects_with_rejected_sources += sum(
            "rejected_source_annotations" in item.state for item in scene.world_objects
        )
        timestamp_scenes += int(scene.capabilities.has_precise_timestamps)
        track_scenes += int(scene.capabilities.has_track_ids)
        camera_scenes += int(scene.capabilities.has_camera)
        camera_sensors = [
            sensor
            for agent in scene.agents
            for sensor in agent.sensors
            if sensor.modality is SensorModality.CAMERA
        ]
        calibration_scenes += int(
            bool(camera_sensors)
            and all(
                sensor.intrinsic is not None
                and sensor.extrinsic_sensor_to_agent is not None
                for sensor in camera_sensors
            )
        )
        for edge in scene.transform_graph.edges:
            origin = edge.supervision_origin.value
            transform_edge_supervision_origins[origin] += 1
            if edge.calibration.is_static:
                static_calibration_edges += 1
                static_edge_supervision_origins[origin] += 1
            else:
                dynamic_pose_edges += 1
                dynamic_edge_supervision_origins[origin] += 1
    return {
        "dataset_id": target.dataset_id,
        "profile": target.profile,
        "receiver_mapping_basis": target.receiver_mapping_basis,
        "pre_overlay_reference_frames": target.pre_overlay_frame_count,
        "pre_overlay_sequences": target.pre_overlay_sequence_count,
        "official_named_protocol_reference_frames": (
            target.official_protocol_frame_count
            if target.official_protocol_frame_count is not None
            else target.pre_overlay_frame_count
        ),
        "official_named_protocol_sequences": (
            target.official_protocol_sequence_count
            if target.official_protocol_sequence_count is not None
            else target.pre_overlay_sequence_count
        ),
        "mode_ineligible_reference_frames": target.mode_ineligible_frame_count,
        "mode_ineligible_sequences": target.mode_ineligible_sequence_count,
        "post_overlay_enumerated_frames": len(keys),
        "post_overlay_usable_frames": usable_frames,
        "post_overlay_usable_sequences": len(usable_sequences),
        "excluded_or_quarantined_reference_frames": (
            target.pre_overlay_frame_count - len(keys)
        ),
        "excluded_or_quarantined_nonreference_frames": (
            target.nonreference_overlay_exclusions
        ),
        "nonreference_exclusion_reason": (
            target.nonreference_overlay_exclusion_reason
        ),
        "unresolved_records": unresolved_count,
        "unresolved_examples": unresolved_examples,
        "cooperation_modes": dict(sorted(mode_distribution.items())),
        "official_evaluation_protocols": dict(
            sorted(evaluation_protocol_distribution.items())
        ),
        "evaluation_routes": dict(sorted(evaluation_route_distribution.items())),
        "malformed_lidar_integrity_exclusions": (
            target.malformed_lidar_exclusion_count
        ),
        "explicit_camera_alias_scene_applications": alias_scene_applications,
        "explicit_camera_alias_native_record_count": len(alias_native_records),
        "explicit_camera_alias_native_records": sorted(alias_native_records),
        "agent_count_distribution_per_frame": {
            str(key): value for key, value in sorted(agent_distribution.items())
        },
        "sensor_count_distribution_per_agent_frame": {
            str(key): value for key, value in sorted(sensor_distribution.items())
        },
        "native_annotation_rows": raw_annotation_rows,
        "valid_native_annotation_rows": valid_native_annotation_rows,
        "malformed_quarantined_annotation_rows": (
            malformed_quarantined_annotation_rows
        ),
        "derived_associated_objects": associated_objects,
        "annotation_integrity_exceptions": annotation_integrity_exceptions,
        "frames_with_annotation_integrity_exceptions": (
            annotation_integrity_exception_frames
        ),
        "canonical_objects_with_rejected_source_annotations": (
            canonical_objects_with_rejected_sources
        ),
        "frames_with_track_ids": track_scenes,
        "frames_with_precise_timestamps": timestamp_scenes,
        "frames_with_cameras": camera_scenes,
        "camera_frames_with_complete_intrinsics_extrinsics": calibration_scenes,
        "static_calibration_edges": static_calibration_edges,
        "dynamic_pose_edges": dynamic_pose_edges,
        "transform_edge_supervision_origins": dict(
            sorted(transform_edge_supervision_origins.items())
        ),
        "static_edge_supervision_origins": dict(
            sorted(static_edge_supervision_origins.items())
        ),
        "dynamic_edge_supervision_origins": dict(
            sorted(dynamic_edge_supervision_origins.items())
        ),
        "pose_classification_distribution": dict(
            sorted(pose_classification_distribution.items())
        ),
        "raw_sensor_payloads_loaded": False,
        "raw_dataset_mutation": False,
    }


def _audit_target_identity(identity: tuple[str, str, str]) -> dict[str, object]:
    dataset_root, dataset_id, profile = identity
    matches = [
        target
        for target in build_targets(Path(dataset_root), (dataset_id,))
        if target.profile == profile
    ]
    if len(matches) != 1:
        raise RuntimeError(
            f"Expected one structural target for {dataset_id}/{profile}; "
            f"found {len(matches)}"
        )
    return audit_target(matches[0])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=("V2XSet", "OPV2V", "V2V4Real", "V2X-Real"),
        default=("V2XSet", "OPV2V", "V2V4Real", "V2X-Real"),
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help=(
            "Independent dataset/profile workers. Results retain deterministic "
            "target order; each worker performs the same read-only serial target audit."
        ),
    )
    return parser.parse_args()


def main() -> None:
    arguments = parse_args()
    if arguments.workers < 1:
        raise ValueError("--workers must be at least one")
    root = arguments.dataset_root.resolve()
    targets = build_targets(root, tuple(arguments.datasets))
    identities = [
        (str(root), target.dataset_id, target.profile) for target in targets
    ]
    if arguments.workers == 1 or len(identities) <= 1:
        results = [audit_target(target) for target in targets]
    else:
        with ProcessPoolExecutor(
            max_workers=min(arguments.workers, len(identities))
        ) as executor:
            results = list(executor.map(_audit_target_identity, identities))
    payload = {
        "schema_version": "geoproof.m1b1_structural_audit.v3",
        "dataset_root": str(root),
        "execution": {
            "worker_count": min(arguments.workers, len(identities)),
            "target_order": [
                f"{target.dataset_id}/{target.profile}" for target in targets
            ],
            "parallelism_semantics": (
                "independent read-only dataset/profile audits; deterministic input "
                "and result order; no shared mutable adapter state"
            ),
        },
        "results": results,
    }
    text = json.dumps(payload, indent=2, sort_keys=True)
    if arguments.output is not None:
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
