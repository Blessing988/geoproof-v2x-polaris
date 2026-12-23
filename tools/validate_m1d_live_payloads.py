"""Bounded real-payload tensor validation across every canonical source."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Iterable

import torch

ROOT = Path(__file__).parents[1]

TUMTRAF_RUNTIME_OVERLAYS = (
    "metadata/integrity_overrides/tumtraf_official_auxiliary_assets_v1.json",
    "metadata/integrity_overrides/release_ground_truth_availability_v1.json",
    "metadata/integrity_overrides/geoproof_tumtraf_empty_native_object_key_nullable_identity_v1.json",
    "metadata/integrity_overrides/geoproof_tumtraf_literal_slash_p_native_object_key_nullable_identity_v1.json",
    "metadata/integrity_overrides/geoproof_tumtraf_impossible_cuboid_quarantine_v1.json",
)
sys.path.insert(0, str(ROOT))

from geoproof.adapters.dair_v2x import (
    DAIRAdapterConfig,
    DAIRCooperativeAdapter,
    DAIRSingleProduct,
    DAIRSingleSideAdapter,
    SensorMode,
)
from geoproof.adapters.opv2v import (
    OPV2VAdapter,
    OPV2VAdapterConfig,
    OPV2VReceiverPolicy,
)
from geoproof.adapters.tumtraf_v2x import TUMTrafAdapterConfig, TUMTrafV2XAdapter
from geoproof.adapters.v2v4real import (
    V2V4RealAdapter,
    V2V4RealAdapterConfig,
    V2V4RealReceiverPolicy,
)
from geoproof.adapters.v2x_seq_spd import (
    SPDAdapterConfig,
    TEST_PRODUCT,
    TRAINVAL_PRODUCT,
    V2XSeqSPDAdapter,
)
from geoproof.adapters.v2x_seq_tfd import TFDAdapterConfig, V2XSeqTFDAdapter
from geoproof.adapters.v2xreal import (
    V2XRealAdapter,
    V2XRealAdapterConfig,
    V2XRealMode,
)
from geoproof.adapters.v2xset import (
    V2XSetAdapter,
    V2XSetAdapterConfig,
    V2XSetReceiverPolicy,
)
from geoproof.contracts.serialization import canonical_json_bytes, file_sha256
from geoproof.contracts.v1_5 import CooperativeScene, GroundTruthState, TrajectoryProduct
from geoproof.model_input import (
    account_batch_memory,
    build_cooperative_batch,
    build_cooperative_windows,
    build_trajectory_batch,
    build_trajectory_windows,
    validate_batch,
)
from geoproof.model_input.identity import stable_digest
from geoproof.model_input.payloads import PayloadRootKey, payload_root_key, resolve_data_ref
from geoproof.model_input.temporal import scene_is_sampleable
from geoproof.overlays.engine import OverlayBundle


def _bundle(*paths: str) -> OverlayBundle:
    return OverlayBundle.from_paths((ROOT / path for path in paths), provenance_root=ROOT)


def _tumtraf_bundle() -> OverlayBundle:
    return _bundle(*TUMTRAF_RUNTIME_OVERLAYS)


def _tensor_sha256(tensor: torch.Tensor) -> str:
    contiguous = tensor.detach().cpu().contiguous()
    return hashlib.sha256(contiguous.numpy().tobytes()).hexdigest()


def _payload_paths(
    scenes: Iterable[CooperativeScene],
    dataset_roots: dict[PayloadRootKey, Path] | Path,
) -> tuple[Path, ...]:
    selected_scenes = tuple(scenes)
    if isinstance(dataset_roots, Path):
        dataset_roots = {
            payload_root_key(scene): dataset_roots for scene in selected_scenes
        }
    paths: set[Path] = set()
    for scene in selected_scenes:
        root = dataset_roots[payload_root_key(scene)]
        paths.update(
            resolve_data_ref(root, sensor.data_ref)
            for agent in scene.agents
            for sensor in agent.sensors
        )
        paths.update(
            resolve_data_ref(root, item.data_ref)
            for item in scene.derived_observations
            if item.data_ref is not None
        )
    return tuple(sorted(paths))


def _state(paths: Iterable[Path]) -> dict[str, tuple[int, int, str]]:
    return {
        str(path): (path.stat().st_size, path.stat().st_mtime_ns, file_sha256(path))
        for path in paths
    }


def _exact_identity_payload(batch: Any) -> dict[str, Any]:
    if hasattr(batch, "temporal"):
        tensors = {
            "temporal_valid": batch.temporal.valid.tolist(),
            "precise_time_valid": batch.temporal.precise_time_valid.tolist(),
            "ordinal_valid": batch.temporal.ordinal_valid.tolist(),
            "ordinal_position": batch.temporal.ordinal_position.tolist(),
            "agent_valid": batch.agents.valid.tolist(),
            "agent_role": batch.agents.role.tolist(),
            "receiver": batch.agents.receiver.tolist(),
            "physical": batch.agents.physical.tolist(),
            "camera_index": batch.cameras.index.tolist(),
            "lidar_observation_index": batch.lidars.observation_index.tolist(),
            "object_index": batch.objects.index.tolist(),
            "object_classes": batch.objects.model_class_id.tolist(),
            "object_track_valid": batch.objects.track_valid.tolist(),
            "pairwise_valid": batch.transforms.pairwise_transform_valid.tolist(),
        }
        observations = [
            {
                "uid": item.observation_uid,
                "index": [item.batch_index, item.time_index, item.agent_index, item.sensor_slot],
                "status": int(item.status),
                "data_ref": item.data_ref,
                "raw_sha256": item.raw_sha256,
                "provenance_index": item.provenance_index,
            }
            for item in batch.observations
        ]
    else:
        trajectories = batch.trajectories
        tensors = {
            "scene_offsets": trajectories.scene_offsets.tolist(),
            "timestamp_axis_offsets": trajectories.timestamp_axis_offsets.tolist(),
            "state_scene_index": trajectories.state_scene_index.tolist(),
            "state_track_index": trajectories.state_track_index.tolist(),
            "state_timestamp_index": trajectories.state_timestamp_index.tolist(),
            "z_valid": trajectories.z_valid.tolist(),
            "dimensions_valid": trajectories.dimensions_valid.tolist(),
            "heading_valid": trajectories.heading_valid.tolist(),
            "velocity_valid": trajectories.velocity_valid.tolist(),
            "model_class_id": trajectories.model_class_id.tolist(),
            "signal_z_valid": batch.signals.z_valid.tolist(),
        }
        observations = []
    return {
        "identity": asdict(batch.identity),
        "tensors": tensors,
        "observations": observations,
        "provenance_table_uid": batch.provenance.table_uid,
        "ontology": asdict(batch.ontology),
    }


def _pack_cooperative(
    name: str,
    scenes: tuple[CooperativeScene, ...],
    raw_root: Path | None = None,
    *,
    source_variant: str | None = None,
    dataset_roots: dict[PayloadRootKey, Path] | None = None,
) -> dict[str, Any]:
    if dataset_roots is None:
        if raw_root is None:
            raise AssertionError("A raw root or exact payload-root bindings are required")
        dataset_roots = {payload_root_key(scene): raw_root for scene in scenes}
    paths = _payload_paths(scenes, dataset_roots)
    before = _state(paths)
    windows = build_cooperative_windows(scenes)
    if len(windows) != len(scenes):
        raise AssertionError(f"Canonical scenes became unsampleable in live fixture {name}")
    # The last window retains as much authoritative history as the fixture supplies.
    batch = build_cooperative_batch(
        (windows[-1],),
        dataset_roots=dataset_roots,
    )
    validate_batch(batch)
    after = _state(paths)
    if before != after:
        raise AssertionError(f"Raw payload mutation detected in {name}")
    if scenes[-1].evaluation_protocol.hidden_test_gt and batch.objects.valid.numel():
        raise AssertionError(f"Hidden GT emitted targets in {name}")
    memory = account_batch_memory(batch)
    derived = [item for item in batch.observations if item.agent_index < 0]
    return {
        "fixture": name,
        "root_kind": "cooperative",
        "dataset_id": scenes[-1].provenance.dataset.dataset_id,
        "source_variant": source_variant or scenes[-1].provenance.dataset.dataset_id,
        "split": scenes[-1].split,
        "source_scene_uids": [scene.scene_uid for scene in scenes],
        "sample_uid": batch.identity.sample_uids[0],
        "exact_identity_digest": stable_digest(_exact_identity_payload(batch)),
        "camera_observations": len(batch.cameras.records),
        "camera_tensor_sha256": _tensor_sha256(batch.cameras.images),
        "lidar_observations": len(batch.lidars.records),
        "lidar_points": int(batch.lidars.xyz.shape[0]),
        "lidar_xyz_sha256": _tensor_sha256(batch.lidars.xyz),
        "invalid_xyz_points": int((~batch.lidars.point_valid).sum().item()),
        "native_lidar_channels": list(batch.lidars.native_feature_name_table),
        "derived_observations": [
            {
                "uid": item.observation_uid,
                "modality": item.modality,
                "agent_index": item.agent_index,
                "raw_sha256": item.raw_sha256,
                "provenance_index": item.provenance_index,
            }
            for item in derived
        ],
        "object_targets": int(batch.objects.valid.sum().item()),
        "map_features": len(batch.maps.records),
        "provenance_records": len(batch.provenance.records),
        "memory": asdict(memory),
        "raw_payload_files": len(paths),
        "raw_mutation": False,
    }


def _pack_trajectory(
    name: str,
    scene: Any,
    raw_root: Path,
    *,
    source_variant: str | None = None,
) -> dict[str, Any]:
    paths = tuple(
        raw_root / item.uri
        for item in (
            *scene.provenance.source_files,
            *scene.provenance.map_sources,
            *scene.provenance.signal_sources,
        )
        if item.uri is not None
    )
    before = _state(paths)
    windows = build_trajectory_windows((scene,))
    batch = build_trajectory_batch(windows)
    validate_batch(batch)
    after = _state(paths)
    if before != after:
        raise AssertionError(f"Raw trajectory mutation detected in {name}")
    memory = account_batch_memory(batch)
    return {
        "fixture": name,
        "root_kind": "trajectory",
        "dataset_id": scene.provenance.dataset_id,
        "source_variant": source_variant or scene.provenance.dataset_id,
        "split": scene.split,
        "source_scene_uids": [scene.trajectory_scene_uid],
        "sample_uid": batch.identity.sample_uids[0],
        "exact_identity_digest": stable_digest(_exact_identity_payload(batch)),
        "timestamp_count": len(scene.native_timestamp_identities),
        "state_count": int(batch.trajectories.xy.shape[0]),
        "z_valid": int(batch.trajectories.z_valid.sum().item()),
        "z_missing": int((~batch.trajectories.z_valid).sum().item()),
        "map_features_or_references": len(batch.maps.records),
        "map_reference_only": batch.maps.reference_only.tolist(),
        "signal_states": len(batch.signals.records),
        "signal_z_missing": int((~batch.signals.z_valid).sum().item()),
        "provenance_records": len(batch.provenance.records),
        "memory": asdict(memory),
        "raw_payload_files": len(paths),
        "raw_mutation": False,
    }


def _first_sampleable_scene(
    keys: Iterable[Any], loader: Any, *, fixture: str
) -> Any:
    """Select the first post-overlay canonical scene accepted by the sampler."""

    for key in keys:
        scene = loader(key)
        if scene_is_sampleable(scene):
            return scene
    raise AssertionError(f"No sampler-eligible canonical scene for {fixture}")


def _required_source_variants() -> set[str]:
    return {
        "V2XSet",
        "OPV2V",
        "V2V4Real",
        "V2X-Real",
        "DAIR-V2X-C",
        "DAIR-V2X-I",
        "DAIR-V2X-V",
        "V2X-Seq-SPD",
        "TUMTraf-V2X",
        "V2X-Seq-TFD",
    }


def validate(dataset_root: Path, reference_root: Path) -> dict[str, Any]:
    dataset_root = dataset_root.resolve()
    reference_root = reference_root.resolve()
    fixtures: list[dict[str, Any]] = []
    integrity = ROOT / "metadata/integrity_overrides"

    v2xset_root = dataset_root / "V2XSet"
    v2xset_scenario = "2021_08_22_09_08_29"
    v2xset = V2XSetAdapter(
        V2XSetAdapterConfig(
            dataset_root=v2xset_root,
            dataset_root_identity="phase0d-audited:V2XSet:full",
            receiver_by_scenario={v2xset_scenario: "8173"},
            overlays=OverlayBundle.from_paths(
                (
                    integrity / "python_tagged_yaml_policy_v1.json",
                    integrity / "v2xset_camera_exception_v1.json",
                ),
                provenance_root=ROOT,
            ),
            receiver_policy=V2XSetReceiverPolicy.OPENCOOD_REFERENCE,
            sensor_mode="multimodal",
        )
    )
    fixtures.append(
        _pack_cooperative(
            "v2xset_camera_lidar",
            (
                v2xset.load_scene(
                    split="test", scenario_id=v2xset_scenario, frame_token="000100"
                ),
            ),
            v2xset_root,
            source_variant="V2XSet",
        )
    )

    opv2v_root = dataset_root / "OPV2V"
    opv2v_scenario = "2021_08_18_19_48_05"
    opv2v = OPV2VAdapter(
        OPV2VAdapterConfig(
            dataset_root=opv2v_root,
            dataset_root_identity="phase0d-audited:OPV2V:full-72-scenarios",
            receiver_by_scenario={opv2v_scenario: "1045"},
            overlays=OverlayBundle.from_paths(
                (
                    integrity / "python_tagged_yaml_policy_v1.json",
                    integrity / "opv2v_integrity_v1.json",
                ),
                provenance_root=ROOT,
            ),
            receiver_policy=OPV2VReceiverPolicy.OPENCOOD_REFERENCE,
            sensor_mode="multimodal",
        )
    )
    fixtures.append(
        _pack_cooperative(
            "opv2v_camera_lidar",
            (
                opv2v.load_scene(
                    split="test", scenario_id=opv2v_scenario, frame_token="000068"
                ),
            ),
            opv2v_root,
            source_variant="OPV2V",
        )
    )

    v2v_root = dataset_root / "V2V4Real"
    v2v_scenario = "testoutput_CAV_data_2022-03-15-10-29-43_3"
    v2v = V2V4RealAdapter(
        V2V4RealAdapterConfig(
            dataset_root=v2v_root,
            dataset_root_identity="phase0d-audited:V2V4Real:opv2v-format-lidar-only",
            receiver_by_scenario={v2v_scenario: "0"},
            overlays=OverlayBundle.from_paths(
                (
                    integrity / "python_tagged_yaml_policy_v1.json",
                    integrity / "v2v4real_integrity_v1.json",
                ),
                provenance_root=ROOT,
            ),
            receiver_policy=V2V4RealReceiverPolicy.PINNED_REFERENCE,
        )
    )
    fixtures.append(
        _pack_cooperative(
            "v2v4real_lidar",
            (
                v2v.load_scene(
                    split="test", scenario_id=v2v_scenario, frame_token="000000"
                ),
            ),
            v2v_root,
            source_variant="V2V4Real",
        )
    )

    real_root = dataset_root / "V2X-Real-Lidar-Cameras"
    real = V2XRealAdapter(
        V2XRealAdapterConfig(
            dataset_root=real_root,
            dataset_root_identity="phase0d-audited:V2X-Real:full-lidar-cameras",
            overlays=OverlayBundle.from_paths(
                (integrity / "v2x_real_integrity_v1.json",), provenance_root=ROOT
            ),
            mode=V2XRealMode.VC,
            sensor_mode="multimodal",
        )
    )
    fixtures.append(
        _pack_cooperative(
            "v2xreal_camera_lidar_vc",
            (
                real.load_scene(
                    split="test",
                    scenario_id="2023-03-17-16-12-12_3_0",
                    frame_token="000000",
                ),
            ),
            real_root,
            source_variant="V2X-Real",
        )
    )

    dair_root = dataset_root / "DAIR-V2X"
    c_root = dair_root / "DAIR-V2X-C/Full Dataset (train&val)"
    dair_c = DAIRCooperativeAdapter(
        DAIRAdapterConfig(
            c_root,
            "aurora:dair-c",
            _bundle(
                "metadata/split_overrides/dair_v2x_c_official_v1.json",
                "metadata/integrity_overrides/dair_v2x_c_integrity_v1.json",
            ),
            SensorMode.MULTIMODAL,
        )
    )
    dair_c_scene = _first_sampleable_scene(
        dair_c.iter_scene_keys(),
        lambda key: dair_c.load_scene(key[1]),
        fixture="dair_c_camera_lidar",
    )
    fixtures.append(
        _pack_cooperative(
            "dair_c_camera_lidar",
            (dair_c_scene,),
            c_root,
            source_variant="DAIR-V2X-C",
        )
    )
    for product, directory, overlay, name in (
        (
            DAIRSingleProduct.I,
            "DAIR-V2X-I/Full Dataset (train&val)",
            "metadata/split_overrides/dair_v2x_i_official_v1.json",
            "dair_i_solo_camera_lidar",
        ),
        (
            DAIRSingleProduct.V,
            "DAIR-V2X-V/Full Dataset (train&val)",
            "metadata/split_overrides/dair_v2x_v_official_v1.json",
            "dair_v_solo_camera_lidar",
        ),
    ):
        raw_root = dair_root / directory
        adapter = DAIRSingleSideAdapter(
            DAIRAdapterConfig(raw_root, f"aurora:dair-{product.value}", _bundle(overlay)),
            product=product,
        )
        fixtures.append(
            _pack_cooperative(
                name,
                (adapter.load_scene("000000"),),
                raw_root,
                source_variant=f"DAIR-V2X-{product.value}",
            )
        )

    seq_root = dataset_root / "V2X-Seq/Sequential-Perception-Dataset"
    spd = V2XSeqSPDAdapter(
        SPDAdapterConfig(
            seq_root / "Full Dataset (train & val)",
            seq_root / "V2X-Seq-SPD-test",
            "aurora:v2x-seq-spd",
            _bundle(
                "metadata/split_overrides/v2x_seq_spd_official_v1.json",
                "metadata/integrity_overrides/v2x_seq_integrity_v1.json",
                "metadata/integrity_overrides/release_ground_truth_availability_v1.json",
            ),
        )
    )
    train_keys = list(spd.iter_scene_keys(splits=("train",)))
    first = spd.load_scene(
        product=TRAINVAL_PRODUCT, cooperative_data_info_index=train_keys[0][2]
    )
    second = None
    for item in train_keys[1:200]:
        candidate = spd.load_scene(
            product=TRAINVAL_PRODUCT, cooperative_data_info_index=item[2]
        )
        if candidate.sequence_uid == first.sequence_uid:
            second = candidate
            break
    if second is None:
        raise AssertionError("SPD live fixture has no second authoritative sequence frame")
    fixtures.append(
        _pack_cooperative(
            "spd_multiframe_camera_lidar",
            (first, second),
            seq_root / "Full Dataset (train & val)",
            source_variant="V2X-Seq-SPD",
        )
    )
    test_key = next(iter(spd.iter_scene_keys(splits=("test",))))
    spd_test = spd.load_scene(
        product=TEST_PRODUCT, cooperative_data_info_index=test_key[2]
    )
    if spd_test.ground_truth_availability[0].state is not GroundTruthState.HIDDEN:
        raise AssertionError("SPD test fixture is not input-only hidden GT")
    fixtures.append(
        _pack_cooperative(
            "spd_hidden_gt_input_only",
            (spd_test,),
            seq_root / "V2X-Seq-SPD-test",
            source_variant="V2X-Seq-SPD",
        )
    )

    tum_root = dataset_root / "TUMTraf-V2X"
    tum = TUMTrafV2XAdapter(
        TUMTrafAdapterConfig(
            tum_root,
            reference_root / "tum_devkit",
            "aurora:tumtraf-r4",
            f"aurora:tum-devkit:{reference_root.name}",
            _tumtraf_bundle(),
        )
    )
    fixtures.append(
        _pack_cooperative(
            "tumtraf_camera_lidar_registered_provenance",
            (tum.load_scene("train", 0),),
            tum_root,
            source_variant="TUMTraf-V2X",
        )
    )
    tum_test = tum.load_scene("test", 0)
    fixtures.append(
        _pack_cooperative(
            "tumtraf_hidden_gt_input_only",
            (tum_test,),
            tum_root,
            source_variant="TUMTraf-V2X",
        )
    )

    tfd_root = (
        dataset_root
        / "V2X-Seq/Trajectory-Forecasting-Dataset/Full Dataset (train & val)/V2X-Seq-TFD"
    )
    tfd = V2XSeqTFDAdapter(
        TFDAdapterConfig(
            dataset_root=tfd_root,
            dataset_root_identity="aurora:v2x-seq-tfd:official-release",
            overlays=_bundle(
                "metadata/integrity_overrides/v2x_seq_integrity_v1.json",
                "metadata/integrity_overrides/v2x_seq_tfd_duplicate_state_identity_collisions_v1.json",
            ),
        )
    )
    tfd_key = next(
        iter(
            tfd.iter_scene_keys(
                products=(TrajectoryProduct.SINGLE_INFRASTRUCTURE,), splits=("train",)
            )
        )
    )
    fixtures.append(
        _pack_trajectory(
            "tfd_state_map_signal",
            tfd.load_scene(product=tfd_key[0], split=tfd_key[1], scene_id=tfd_key[2]),
            tfd_root,
            source_variant="V2X-Seq-TFD",
        )
    )

    required = _required_source_variants()
    observed = {item["source_variant"] for item in fixtures}
    if observed != required:
        raise AssertionError(f"Live source coverage mismatch: {observed} != {required}")
    return {
        "schema_version": "geoproof.m1d.live_payload_validation.v1",
        "model_input_version": "1.0.0",
        "dataset_contract_version": "1.5",
        "torch_version": torch.__version__,
        "fixtures": fixtures,
        "raw_dataset_mutation": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--reference-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    result = validate(arguments.dataset_root, arguments.reference_root)
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "output": str(arguments.output),
                "sha256": file_sha256(arguments.output),
                "fixtures": len(result["fixtures"]),
                "raw_dataset_mutation": result["raw_dataset_mutation"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
