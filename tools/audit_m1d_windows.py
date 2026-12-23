"""Complete metadata-only Milestone 1D model-input window census."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from typing import Any, Callable, Iterable

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))

from geoproof.adapters.dair_v2x import (
    DAIRAdapterConfig,
    DAIRCooperativeAdapter,
    DAIRSingleProduct,
    DAIRSingleSideAdapter,
    SensorMode,
)
from geoproof.adapters.tumtraf_v2x import TUMTrafAdapterConfig, TUMTrafV2XAdapter
from geoproof.adapters.v2x_seq_spd import SPDAdapterConfig, V2XSeqSPDAdapter
from geoproof.contracts.serialization import file_sha256
from geoproof.exceptions import ContractValidationError
from geoproof.model_input.census import CooperativeCensusAccumulator
from geoproof.overlays.engine import OverlayBundle
from tools.audit_opencood_family import build_targets as build_open_targets


@dataclass(frozen=True, slots=True)
class TargetIdentity:
    family: str
    dataset_id: str
    profile: str


PHYSICAL_TARGETS = (
    TargetIdentity("open", "V2XSet", "multimodal"),
    TargetIdentity("open", "OPV2V", "multimodal_detection"),
    TargetIdentity("open", "V2V4Real", "lidar_only"),
    TargetIdentity("open", "V2X-Real", "vc_multimodal"),
    TargetIdentity("open", "V2X-Real", "ic_multimodal"),
    TargetIdentity("open", "V2X-Real", "v2v_multimodal"),
    TargetIdentity("open", "V2X-Real", "i2i_multimodal"),
    TargetIdentity("m1c", "DAIR-V2X", "c_lidar_only"),
    TargetIdentity("m1c", "DAIR-V2X", "c_camera"),
    TargetIdentity("m1c", "DAIR-V2X", "c_multimodal"),
    TargetIdentity("m1c", "DAIR-V2X", "i_multimodal"),
    TargetIdentity("m1c", "DAIR-V2X", "v_multimodal"),
    TargetIdentity("m1c", "V2X-Seq", "spd_multimodal"),
    TargetIdentity("m1c", "TUMTraf-V2X", "tumtraf_multimodal"),
)


_ACCUMULATOR_COUNT_FIELDS = (
    "canonical_root_count",
    "sequence_capable_count",
    "precise_time_count",
    "ordinal_time_count",
    "unknown_time_count",
    "track_supervised_count",
    "map_enabled_count",
    "hidden_input_only_count",
)

_ACCUMULATOR_COUNTER_FIELDS = (
    "agent_distribution",
    "camera_per_agent_distribution",
    "lidar_per_scene_distribution",
    "split_distribution",
    "group_sizes",
)

TUMTRAF_RUNTIME_OVERLAYS = (
    "metadata/integrity_overrides/tumtraf_official_auxiliary_assets_v1.json",
    "metadata/integrity_overrides/release_ground_truth_availability_v1.json",
    "metadata/integrity_overrides/geoproof_tumtraf_empty_native_object_key_nullable_identity_v1.json",
    "metadata/integrity_overrides/geoproof_tumtraf_literal_slash_p_native_object_key_nullable_identity_v1.json",
    "metadata/integrity_overrides/geoproof_tumtraf_impossible_cuboid_quarantine_v1.json",
)


def _bundle(*paths: str) -> OverlayBundle:
    return OverlayBundle.from_paths(
        (ROOT / path for path in paths), provenance_root=ROOT
    )


def _tumtraf_bundle() -> OverlayBundle:
    return _bundle(*TUMTRAF_RUNTIME_OVERLAYS)


def _open_target(
    dataset_root: Path, identity: TargetIdentity
) -> tuple[Iterable[Any], Callable[[Any], Any]]:
    matches = [
        target
        for target in build_open_targets(dataset_root, (identity.dataset_id,))
        if target.profile == identity.profile
    ]
    if len(matches) != 1:
        raise RuntimeError(f"Expected one open-family target for {identity}")
    adapter = matches[0].adapter
    keys = adapter.iter_scene_keys()

    def load(key: Any) -> Any:
        split, scenario_id, frame_token = key
        return adapter.load_scene(
            split=split, scenario_id=scenario_id, frame_token=frame_token
        )

    return keys, load


def _m1c_target(
    dataset_root: Path, reference_root: Path, identity: TargetIdentity
) -> tuple[Iterable[Any], Callable[[Any], Any]]:
    if identity.profile.startswith("c_"):
        mode = {
            "c_lidar_only": SensorMode.LIDAR_ONLY,
            "c_camera": SensorMode.CAMERA,
            "c_multimodal": SensorMode.MULTIMODAL,
        }[identity.profile]
        root = dataset_root / "DAIR-V2X/DAIR-V2X-C/Full Dataset (train&val)"
        adapter = DAIRCooperativeAdapter(
            DAIRAdapterConfig(
                root,
                "aurora:dair-c",
                _bundle(
                    "metadata/split_overrides/dair_v2x_c_official_v1.json",
                    "metadata/integrity_overrides/dair_v2x_c_integrity_v1.json",
                ),
                mode,
            )
        )

        def load(key: Any) -> Any:
            return adapter.load_scene(key[1])

        return adapter.iter_scene_keys(), load

    if identity.profile in {"i_multimodal", "v_multimodal"}:
        product = (
            DAIRSingleProduct.I
            if identity.profile.startswith("i_")
            else DAIRSingleProduct.V
        )
        product_lower = product.value.lower()
        relative = (
            "DAIR-V2X-I/Full Dataset (train&val)"
            if product is DAIRSingleProduct.I
            else "DAIR-V2X-V/Full Dataset (train&val)"
        )
        root = dataset_root / "DAIR-V2X" / relative
        adapter = DAIRSingleSideAdapter(
            DAIRAdapterConfig(
                root,
                f"aurora:dair-{product.value}",
                _bundle(
                    f"metadata/split_overrides/dair_v2x_{product_lower}_official_v1.json"
                ),
            ),
            product=product,
        )

        def load(key: Any) -> Any:
            return adapter.load_scene(key[1])

        return adapter.iter_scene_keys(), load

    if identity.profile == "spd_multimodal":
        root = dataset_root / "V2X-Seq/Sequential-Perception-Dataset"
        adapter = V2XSeqSPDAdapter(
            SPDAdapterConfig(
                root / "Full Dataset (train & val)",
                root / "V2X-Seq-SPD-test",
                "aurora:v2x-seq-spd",
                _bundle(
                    "metadata/split_overrides/v2x_seq_spd_official_v1.json",
                    "metadata/integrity_overrides/v2x_seq_integrity_v1.json",
                    "metadata/integrity_overrides/release_ground_truth_availability_v1.json",
                ),
            )
        )

        def load(key: Any) -> Any:
            return adapter.load_scene(
                product=key[1], cooperative_data_info_index=key[2]
            )

        return adapter.iter_scene_keys(), load

    if identity.profile == "tumtraf_multimodal":
        adapter = TUMTrafV2XAdapter(
            TUMTrafAdapterConfig(
                dataset_root / "TUMTraf-V2X",
                reference_root / "tum_devkit",
                "aurora:tumtraf-r4",
                "aurora:tum-devkit-m1c",
                _tumtraf_bundle(),
            )
        )

        def load(key: Any) -> Any:
            return adapter.load_scene(key[0], key[1])

        return adapter.iter_scene_keys(), load
    raise RuntimeError(f"Unknown Milestone 1C physical target {identity}")


def _audit_physical_target(
    arguments: tuple[str, str, TargetIdentity, int]
) -> dict[str, Any]:
    dataset_root_text, reference_root_text, identity, t_hist = arguments
    dataset_root = Path(dataset_root_text)
    reference_root = Path(reference_root_text)
    if identity.family == "open":
        keys, loader = _open_target(dataset_root, identity)
    else:
        keys, loader = _m1c_target(dataset_root, reference_root, identity)
    accumulator = CooperativeCensusAccumulator(t_hist=t_hist)
    unresolved: list[dict[str, str]] = []
    unresolved_count = 0
    enumerated = 0
    for key in keys:
        enumerated += 1
        try:
            accumulator.observe(loader(key))
        except Exception as error:  # complete fail-closed disposition record
            unresolved_count += 1
            if len(unresolved) < 100:
                unresolved.append(
                    {
                        "key": repr(key),
                        "error": f"{type(error).__name__}: {error}",
                    }
                )
    result = accumulator.result()
    result.update(
        {
            "dataset_id": identity.dataset_id,
            "profile": identity.profile,
            "root_kind": "CooperativeScene",
            "post_overlay_enumerated_count": enumerated,
            "unresolved_count": unresolved_count,
            "unresolved_examples": unresolved,
            "raw_sensor_payloads_loaded": False,
        }
    )
    return result


def _accumulator_state(accumulator: CooperativeCensusAccumulator) -> dict[str, Any]:
    """Return a process-safe, lossless state for deterministic shard merging."""

    return {
        "t_hist": accumulator.t_hist,
        **{
            field: int(getattr(accumulator, field))
            for field in _ACCUMULATOR_COUNT_FIELDS
        },
        **{
            field: dict(getattr(accumulator, field))
            for field in _ACCUMULATOR_COUNTER_FIELDS
        },
        "group_positions": {
            group: set(positions)
            for group, positions in accumulator.group_positions.items()
        },
        "seen_scene_uids": set(accumulator.seen_scene_uids),
    }


def _merge_accumulator_state(
    accumulator: CooperativeCensusAccumulator, state: dict[str, Any]
) -> None:
    """Merge a disjoint shard while retaining all serial census checks."""

    if int(state["t_hist"]) != accumulator.t_hist:
        raise ContractValidationError("Cannot merge census shards with different T_hist")
    duplicate_uids = accumulator.seen_scene_uids.intersection(
        state["seen_scene_uids"]
    )
    if duplicate_uids:
        example = min(duplicate_uids)
        raise ContractValidationError(
            f"Duplicate canonical scene across census shards: {example}"
        )
    for group, positions in state["group_positions"].items():
        existing = accumulator.group_positions[group]
        duplicate_positions = existing.intersection(positions)
        if duplicate_positions:
            example = min(duplicate_positions, key=repr)
            raise ContractValidationError(
                f"Duplicate authoritative temporal position across shards in "
                f"{group}: {example}"
            )
    for field in _ACCUMULATOR_COUNT_FIELDS:
        setattr(accumulator, field, getattr(accumulator, field) + int(state[field]))
    for field in _ACCUMULATOR_COUNTER_FIELDS:
        getattr(accumulator, field).update(state[field])
    for group, positions in state["group_positions"].items():
        accumulator.group_positions[group].update(positions)
    accumulator.seen_scene_uids.update(state["seen_scene_uids"])


def _audit_physical_target_shard(
    arguments: tuple[str, str, int, int, int, int]
) -> dict[str, Any]:
    dataset_root_text, reference_root_text, target_index, shard_index, shard_count, t_hist = (
        arguments
    )
    dataset_root = Path(dataset_root_text)
    reference_root = Path(reference_root_text)
    identity = PHYSICAL_TARGETS[target_index]
    if identity.family == "open":
        keys, loader = _open_target(dataset_root, identity)
    else:
        keys, loader = _m1c_target(dataset_root, reference_root, identity)
    accumulator = CooperativeCensusAccumulator(t_hist=t_hist)
    unresolved: list[dict[str, str]] = []
    unresolved_count = 0
    enumerated = 0
    for key_index, key in enumerate(keys):
        if key_index % shard_count != shard_index:
            continue
        enumerated += 1
        try:
            accumulator.observe(loader(key))
        except Exception as error:  # complete fail-closed disposition record
            unresolved_count += 1
            if len(unresolved) < 100:
                unresolved.append(
                    {
                        "key": repr(key),
                        "error": f"{type(error).__name__}: {error}",
                    }
                )
    return {
        "target_index": target_index,
        "shard_index": shard_index,
        "post_overlay_enumerated_count": enumerated,
        "unresolved_count": unresolved_count,
        "unresolved_examples": unresolved,
        "accumulator_state": _accumulator_state(accumulator),
    }


def _audit_physical_targets_sharded(
    *,
    dataset_root: Path,
    reference_root: Path,
    workers: int,
    shards_per_target: int,
    t_hist: int,
) -> list[dict[str, Any]]:
    inputs = [
        (
            str(dataset_root),
            str(reference_root),
            target_index,
            shard_index,
            shards_per_target,
            t_hist,
        )
        for target_index in range(len(PHYSICAL_TARGETS))
        for shard_index in range(shards_per_target)
    ]
    with ProcessPoolExecutor(max_workers=min(workers, len(inputs))) as pool:
        shards = list(pool.map(_audit_physical_target_shard, inputs))
    physical: list[dict[str, Any]] = []
    for target_index, identity in enumerate(PHYSICAL_TARGETS):
        target_shards = [
            shard for shard in shards if shard["target_index"] == target_index
        ]
        target_shards.sort(key=lambda shard: int(shard["shard_index"]))
        accumulator = CooperativeCensusAccumulator(t_hist=t_hist)
        unresolved_count = 0
        unresolved_examples: list[dict[str, str]] = []
        enumerated = 0
        for shard in target_shards:
            _merge_accumulator_state(accumulator, shard["accumulator_state"])
            enumerated += int(shard["post_overlay_enumerated_count"])
            unresolved_count += int(shard["unresolved_count"])
            unresolved_examples.extend(shard["unresolved_examples"])
        row = accumulator.result()
        row.update(
            {
                "dataset_id": identity.dataset_id,
                "profile": identity.profile,
                "root_kind": "CooperativeScene",
                "post_overlay_enumerated_count": enumerated,
                "unresolved_count": unresolved_count,
                "unresolved_examples": unresolved_examples[:100],
                "raw_sensor_payloads_loaded": False,
            }
        )
        physical.append(row)
    return physical


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _physical_expectation(
    row: dict[str, Any], m1b: dict[str, Any], m1c: dict[str, Any]
) -> dict[str, int]:
    dataset_id = row["dataset_id"]
    profile = row["profile"]
    if profile in {
        "multimodal",
        "multimodal_detection",
        "lidar_only",
        "vc_multimodal",
        "ic_multimodal",
        "v2v_multimodal",
        "i2i_multimodal",
    }:
        matches = [
            item
            for item in m1b["results"]
            if item["dataset_id"] == dataset_id and item["profile"] == profile
        ]
        if len(matches) != 1:
            raise RuntimeError(f"Missing Milestone 1B evidence for {dataset_id}/{profile}")
        item = matches[0]
        return {
            "expected_canonical_roots": int(item["post_overlay_usable_frames"]),
            "excluded_or_quarantined_count": int(
                item["excluded_or_quarantined_reference_frames"]
            ),
            "nonreference_exclusion_count": int(
                item.get("excluded_or_quarantined_nonreference_frames", 0)
            ),
            "manifest_only_count": 0,
        }

    profiles = m1c["profiles"]
    if profile.startswith("c_"):
        mode = profile.removeprefix("c_")
        counts = m1c["adapter_enumeration"]["DAIR-V2X|C_cooperative"][mode]
        expected = sum(int(value) for value in counts.values())
        raw = next(
            int(item["raw_records"])
            for item in profiles
            if item["dataset_id"] == "DAIR-V2X"
            and item["variant"] == "C_cooperative"
        )
        return {
            "expected_canonical_roots": expected,
            "excluded_or_quarantined_count": raw - expected,
            "nonreference_exclusion_count": 0,
            "manifest_only_count": 0,
        }
    variant = {
        "i_multimodal": "I_single_side",
        "v_multimodal": "V_single_side",
        "spd_multimodal": "SPD",
        "tumtraf_multimodal": "full_raw_openlabel",
    }[profile]
    matches = [item for item in profiles if item["variant"] == variant]
    return {
        "expected_canonical_roots": sum(int(item["usable_records"]) for item in matches),
        "excluded_or_quarantined_count": sum(
            int(item["quarantined_or_excluded_records"]) for item in matches
        ),
        "nonreference_exclusion_count": 0,
        "manifest_only_count": sum(int(item["manifest_only_records"]) for item in matches),
    }


def _trajectory_rows(tfd: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for key, profile in sorted(tfd["profiles"].items()):
        product, split = key.split("|", maxsplit=1)
        observed = profile["observed"]
        manifests = int(observed["manifests"])
        dispositioned = int(observed["integrity_dispositioned_records"])
        valid = manifests - dispositioned
        signal_sources = int(observed["signal_source_records"])
        rows.append(
            {
                "dataset_id": "V2X-Seq",
                "profile": f"tfd_{product}_{split}",
                "product": product,
                "split": split,
                "root_kind": "TrajectoryScene",
                "canonical_root_count": valid,
                "sequence_capable_count": valid,
                "authoritative_sequence_count": valid,
                "temporal_window_count": 0,
                "padded_history_window_count": 0,
                "full_history_window_count": 0,
                "trajectory_scene_count": valid,
                "trajectory_task_window_count": valid,
                "trajectory_sampling_policy": "geoproof-trajectory-full-native-axis-v1",
                "interpolated_task_window_count": 0,
                "precise_time_window_count": valid,
                "ordinal_time_window_count": 0,
                "unknown_time_window_count": 0,
                "agent_count_distribution": {},
                "camera_count_per_agent_distribution": {},
                "lidar_observation_count_per_scene_distribution": {},
                "track_supervised_window_count": valid,
                "map_enabled_window_count": valid,
                "signal_enabled_window_count": min(valid, signal_sources),
                "hidden_gt_input_only_windows": 0,
                "manifest_count": manifests,
                "contained_native_temporal_samples": int(
                    observed["temporal_samples"]
                ),
                "integrity_dispositioned_count": dispositioned,
                "excluded_or_quarantined_count": dispositioned,
                "manifest_only_count": 0,
                "unresolved_count": int(observed["canonical_unresolved_records"]),
                "raw_sensor_payloads_loaded": False,
            }
        )
    return rows


def audit(
    *,
    dataset_root: Path,
    reference_root: Path,
    m1b_structural: Path,
    m1c_structural: Path,
    tfd_structural: Path,
    workers: int,
    shards_per_target: int,
    t_hist: int,
    a_max: int,
    c_max: int,
) -> dict[str, Any]:
    evidence_paths = (m1b_structural, m1c_structural, tfd_structural)
    m1b, m1c, tfd = (_load_json(path) for path in evidence_paths)
    if shards_per_target > 1:
        physical = _audit_physical_targets_sharded(
            dataset_root=dataset_root,
            reference_root=reference_root,
            workers=workers,
            shards_per_target=shards_per_target,
            t_hist=t_hist,
        )
    else:
        inputs = [
            (str(dataset_root), str(reference_root), identity, t_hist)
            for identity in PHYSICAL_TARGETS
        ]
        if workers == 1:
            physical = [_audit_physical_target(item) for item in inputs]
        else:
            with ProcessPoolExecutor(max_workers=min(workers, len(inputs))) as pool:
                physical = list(pool.map(_audit_physical_target, inputs))
    for row in physical:
        expectation = _physical_expectation(row, m1b, m1c)
        row.update(expectation)
        if row["canonical_root_count"] != expectation["expected_canonical_roots"]:
            row["unresolved_count"] += 1
            row["unresolved_examples"].append(
                {
                    "key": "complete-enumeration",
                    "error": (
                        f"current roots={row['canonical_root_count']} != "
                        f"reviewed evidence={expectation['expected_canonical_roots']}"
                    ),
                }
            )
    trajectory = _trajectory_rows(tfd)
    profiles = physical + trajectory
    max_agents = max(int(item.get("observed_max_agents", 0)) for item in profiles)
    max_cameras = max(
        int(item.get("observed_max_cameras_per_agent", 0)) for item in profiles
    )
    unresolved = sum(int(item["unresolved_count"]) for item in profiles)
    if int(tfd["canonical_valid_records"]) != sum(
        int(item["canonical_root_count"]) for item in trajectory
    ):
        raise RuntimeError("TFD per-profile valid roots disagree with aggregate evidence")
    payload = {
        "schema_version": "geoproof.m1d.structural_window_census.v1",
        "dataset_contract_version": "1.5",
        "model_input_version": "1.0.0",
        "policy": {
            "cooperative_window": "geoproof-cooperative-history-v1",
            "trajectory_window": "geoproof-trajectory-full-native-axis-v1",
            "T_hist": t_hist,
            "A_max": a_max,
            "C_max": c_max,
            "interpolation": False,
        },
        "evidence": [
            {"path": str(path.resolve()), "sha256": file_sha256(path)}
            for path in evidence_paths
        ],
        "execution": {
            "physical_profile_workers": min(
                workers, len(PHYSICAL_TARGETS) * shards_per_target
            ),
            "physical_shards_per_target": shards_per_target,
            "physical_census": "complete current canonical metadata reload",
            "trajectory_census": (
                "hash-bound exhaustive 147001-manifest evidence transformed under "
                "the full-native-axis policy"
            ),
            "sensor_payloads_loaded": False,
        },
        "profiles": profiles,
        "totals": {
            "profile_view_canonical_root_count": sum(
                int(item["canonical_root_count"]) for item in profiles
            ),
            "cooperative_profile_view_root_count": sum(
                int(item["canonical_root_count"]) for item in physical
            ),
            "trajectory_scene_count": sum(
                int(item["canonical_root_count"]) for item in trajectory
            ),
            "cooperative_temporal_window_count": sum(
                int(item["temporal_window_count"]) for item in physical
            ),
            "padded_history_window_count": sum(
                int(item["padded_history_window_count"]) for item in physical
            ),
            "trajectory_task_window_count": sum(
                int(item["trajectory_task_window_count"]) for item in trajectory
            ),
            "hidden_gt_input_only_windows": sum(
                int(item["hidden_gt_input_only_windows"]) for item in profiles
            ),
            "excluded_or_quarantined_count": sum(
                int(item["excluded_or_quarantined_count"]) for item in profiles
            ),
            "manifest_only_count": sum(
                int(item["manifest_only_count"]) for item in profiles
            ),
            "unresolved_count": unresolved,
            "observed_max_agents": max_agents,
            "observed_max_cameras_per_agent": max_cameras,
        },
        "capacity_decision": {
            "A_max": a_max,
            "C_max": c_max,
            "observed_max_agents": max_agents,
            "observed_max_cameras_per_agent": max_cameras,
            "agent_capacity_pass": max_agents <= a_max,
            "camera_capacity_pass": max_cameras <= c_max,
            "silent_truncation": False,
        },
        "raw_dataset_mutation": False,
    }
    if unresolved:
        raise RuntimeError(f"Milestone 1D census has {unresolved} unresolved records")
    if max_agents > a_max or max_cameras > c_max:
        raise RuntimeError("Proposed model-interface capacity is below observed maximum")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--reference-root", type=Path, required=True)
    parser.add_argument("--m1b-structural", type=Path, required=True)
    parser.add_argument("--m1c-structural", type=Path, required=True)
    parser.add_argument("--tfd-structural", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--shards-per-target", type=int, default=1)
    parser.add_argument("--t-hist", type=int, default=5)
    parser.add_argument("--a-max", type=int, default=8)
    parser.add_argument("--c-max", type=int, default=4)
    arguments = parser.parse_args()
    if arguments.workers <= 0:
        raise ValueError("--workers must be positive")
    if arguments.shards_per_target <= 0:
        raise ValueError("--shards-per-target must be positive")
    payload = audit(
        dataset_root=arguments.dataset_root.resolve(),
        reference_root=arguments.reference_root.resolve(),
        m1b_structural=arguments.m1b_structural.resolve(),
        m1c_structural=arguments.m1c_structural.resolve(),
        tfd_structural=arguments.tfd_structural.resolve(),
        workers=arguments.workers,
        shards_per_target=arguments.shards_per_target,
        t_hist=arguments.t_hist,
        a_max=arguments.a_max,
        c_max=arguments.c_max,
    )
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "output": str(arguments.output.resolve()),
                "sha256": file_sha256(arguments.output),
                "totals": payload["totals"],
                "capacity_decision": payload["capacity_decision"],
                "raw_dataset_mutation": False,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
