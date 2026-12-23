"""Live, source-local Milestone 2A evidence-token validation.

The canonical scene selectors are deliberately reused from the closed M1D live
fixture harness.  This keeps M2A evaluation on the same audited raw releases
without altering M1D code, contract semantics, or fixture selection policy.

The default camera module in this harness is an explicitly labelled,
deterministic shape-compatible smoke backbone.  It validates the M2A boundary
across all real dataset families without misrepresenting a synthetic feature
extractor as the pinned SigLIP2 model.  Pinned-artifact validation is a
separate required gate.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import asdict, fields, is_dataclass
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any, Iterable

import torch
import torch.nn.functional as F
from torch import nn

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))

from geoproof.contracts.serialization import file_sha256
from geoproof.contracts.v1_5 import CooperativeScene, TrajectoryProduct
from geoproof.adapters.dair_v2x import (
    DAIRAdapterConfig,
    DAIRCooperativeAdapter,
    SensorMode,
)
from geoproof.adapters.v2x_seq_tfd import TFDAdapterConfig, V2XSeqTFDAdapter
from geoproof.model_input import (
    build_cooperative_batch,
    build_cooperative_windows,
    build_trajectory_batch,
    build_trajectory_windows,
    move_tensors,
    validate_batch,
)
from geoproof.model_input.identity import stable_digest
from geoproof.model_input.payloads import PayloadRootKey, payload_root_key
from geoproof.neural.encoder import LocalEvidenceEncoders
from geoproof.neural.camera import Siglip2ArtifactIdentity, Siglip2VisionBackbone
from geoproof.neural.types import (
    EVIDENCE_TOKEN_INTERFACE_VERSION,
    CooperativeLocalEvidence,
    EvidenceEffectiveSupportScopeCode,
    EvidenceEncoderConfig,
    EvidenceTokenSet,
    GeoProofLocalEvidence,
    TrajectoryLocalEvidence,
)

from tools import validate_m1d_live_payloads as m1d


class InterfaceSmokeCameraBackbone(nn.Module):
    """Deterministic 384/14 camera-grid harness, never a SigLIP2 substitute."""

    output_dim = 1152
    input_size = 384
    patch_size = 14

    def __init__(self) -> None:
        super().__init__()
        self.projection = nn.Linear(3, self.output_dim, bias=False)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        patches = F.avg_pool2d(
            images,
            kernel_size=self.patch_size,
            stride=self.patch_size,
            ceil_mode=False,
        )
        return self.projection(patches.permute(0, 2, 3, 1))


def _required_m2a_live_fixtures() -> set[str]:
    return {
        "v2xset_camera_lidar",
        "opv2v_camera_lidar",
        "v2v4real_lidar",
        "v2xreal_camera_lidar_vc",
        "dair_c_camera_lidar",
        "dair_c_lidar_only",
        "dair_i_solo_camera_lidar",
        "dair_v_solo_camera_lidar",
        "spd_multiframe_camera_lidar",
        "spd_hidden_gt_input_only",
        "tumtraf_camera_lidar_registered_provenance",
        "tumtraf_hidden_gt_input_only",
        "tfd_cooperative_state_map_signal",
        "tfd_state_map_signal",
        "tfd_single_vehicle_state_map",
    }


def _tensor_sha256(tensor: torch.Tensor) -> str:
    contiguous = tensor.detach().to("cpu").contiguous()
    # NumPy does not expose bfloat16 on every supported PyTorch build.  Hash
    # the exact contiguous storage bytes instead, so CPU FP32 and XPU BF16
    # evidence runs both have a stable audit digest.
    return hashlib.sha256(contiguous.view(torch.uint8).numpy().tobytes()).hexdigest()


def _tensor_bytes(value: Any) -> int:
    if isinstance(value, torch.Tensor):
        return value.numel() * value.element_size()
    if is_dataclass(value):
        return sum(_tensor_bytes(getattr(value, item.name)) for item in fields(value))
    if isinstance(value, (tuple, list)):
        return sum(_tensor_bytes(item) for item in value)
    if isinstance(value, dict):
        return sum(_tensor_bytes(item) for item in value.values())
    return 0


def _source_payload(token_set: EvidenceTokenSet) -> list[dict[str, object]]:
    return [
        {
            "source_uid": source.source_uid,
            "canonical_source_uid": source.canonical_source_uid,
            "canonical_root_uid": source.canonical_root_uid,
            "sample_index": source.sample_index,
            "time_index": source.time_index,
            "time_seconds": source.time_seconds,
            "agent_index": source.agent_index,
            "source_record_index": source.source_record_index,
            "observation_index": source.observation_index,
            "modality": int(source.modality),
            "availability": int(source.availability),
            "effective_support_scope": int(source.effective_support_scope),
            "observation_status": (
                None if source.observation_status is None else int(source.observation_status)
            ),
            "coordinate_frame": source.coordinate_frame,
            "provenance_index": source.provenance_index,
            "source_element_count": source.source_element_count,
            "encoded_element_count": source.encoded_element_count,
            "selection_policy_id": source.selection_policy_id,
        }
        for source in token_set.sources
    ]


def _token_set_summary(token_set: EvidenceTokenSet) -> dict[str, object]:
    source_payload = _source_payload(token_set)
    return {
        "token_count": token_set.token_count,
        "source_count": len(token_set.sources),
        "embedding_shape": list(token_set.embeddings.shape),
        "embedding_dtype": str(token_set.embeddings.dtype),
        "embedding_sha256": _tensor_sha256(token_set.embeddings),
        "all_tokens_valid": bool(token_set.valid.all().item()),
        "direct_support_element_count": int(
            token_set.support_element_index.numel()
        ),
        "effective_support_scope_counts": {
            scope.name.lower(): sum(
                source.effective_support_scope is scope
                for source in token_set.sources
            )
            for scope in EvidenceEffectiveSupportScopeCode
        }
        if token_set.sources
        else {},
        "coordinate_frame_table": list(token_set.geometry.coordinate_frame_table),
        "source_to_agent_valid": int(token_set.source_geometry.source_to_agent_valid.sum().item()),
        "source_to_world_valid": int(token_set.source_geometry.source_to_world_valid.sum().item()),
        "source_payload_digest": stable_digest(source_payload),
        "source_payload": source_payload,
    }


def _evidence_summary(evidence: GeoProofLocalEvidence) -> dict[str, object]:
    if isinstance(evidence, CooperativeLocalEvidence):
        named = {
            "cameras": evidence.cameras,
            "lidars": evidence.lidars,
            "maps": evidence.maps,
            "traffic_signals": evidence.traffic_signals,
        }
        root_kind = "cooperative"
    elif isinstance(evidence, TrajectoryLocalEvidence):
        named = {
            "trajectories": evidence.trajectories,
            "maps": evidence.maps,
            "traffic_signals": evidence.traffic_signals,
        }
        root_kind = "trajectory"
    else:  # pragma: no cover - runtime narrowing for the public type alias
        raise TypeError(f"Unexpected local evidence type {type(evidence)!r}")
    return {
        "root_kind": root_kind,
        "token_sets": {name: _token_set_summary(tokens) for name, tokens in named.items()},
        "tensor_bytes": _tensor_bytes(evidence),
    }


def _payload_paths(
    scenes: Iterable[CooperativeScene], dataset_roots: dict[PayloadRootKey, Path]
) -> tuple[Path, ...]:
    return m1d._payload_paths(scenes, dataset_roots)


def _cooperative_dataset_roots(
    scenes: tuple[CooperativeScene, ...],
    raw_root: Path | None,
    dataset_roots: dict[PayloadRootKey, Path] | None,
) -> dict[PayloadRootKey, Path]:
    if dataset_roots is None:
        if raw_root is None:
            raise AssertionError("A raw root or exact payload-root bindings are required")
        dataset_roots = {payload_root_key(scene): raw_root for scene in scenes}
    return dataset_roots


def _cooperative_batch(
    scenes: tuple[CooperativeScene, ...], dataset_roots: dict[PayloadRootKey, Path]
) -> Any:
    windows = build_cooperative_windows(scenes)
    if len(windows) != len(scenes):
        raise AssertionError("Canonical scenes became unsampleable in the M2A fixture")
    batch = build_cooperative_batch((windows[-1],), dataset_roots=dataset_roots)
    validate_batch(batch)
    return batch


def _trajectory_payload_paths(scene: Any, raw_root: Path) -> tuple[Path, ...]:
    return tuple(
        raw_root / item.uri
        for item in (
            *scene.provenance.source_files,
            *scene.provenance.map_sources,
            *scene.provenance.signal_sources,
        )
        if item.uri is not None
    )


def _trajectory_batch(scene: Any) -> Any:
    batch = build_trajectory_batch(build_trajectory_windows((scene,)))
    validate_batch(batch)
    return batch


def _lidar_capacity_summary(
    batch: Any, config: EvidenceEncoderConfig
) -> list[dict[str, object]]:
    """Count eligible non-empty pillars without allocating or encoding the BEV."""

    if not hasattr(batch, "lidars"):
        return []
    xmin, ymin, zmin, xmax, ymax, zmax = config.lidar_roi_xyzxyz
    pillar_x_size, pillar_y_size = config.lidar_pillar_size_xy
    grid_columns = int(round((xmax - xmin) / pillar_x_size))
    records: list[dict[str, object]] = []
    for lidar_index, lidar_record in enumerate(batch.lidars.records):
        observation = batch.observations[lidar_record.observation_index]
        start = lidar_record.point_start
        source_count = lidar_record.point_count
        xyz = batch.lidars.xyz[start : start + source_count]
        point_valid = batch.lidars.point_valid[start : start + source_count]
        finite = torch.isfinite(xyz).all(dim=-1)
        eligible = point_valid & finite
        eligible &= (
            (xyz[:, 0] >= xmin)
            & (xyz[:, 0] < xmax)
            & (xyz[:, 1] >= ymin)
            & (xyz[:, 1] < ymax)
            & (xyz[:, 2] >= zmin)
            & (xyz[:, 2] < zmax)
        )
        selected = xyz[eligible]
        if selected.numel():
            pillar_x = torch.floor((selected[:, 0] - xmin) / pillar_x_size).long()
            pillar_y = torch.floor((selected[:, 1] - ymin) / pillar_y_size).long()
            nonempty = int(torch.unique(pillar_y * grid_columns + pillar_x).numel())
        else:
            nonempty = 0
        records.append(
            {
                "lidar_record_index": lidar_index,
                "observation_uid": observation.observation_uid,
                "source_point_count": source_count,
                "eligible_point_count": int(eligible.sum().item()),
                "nonempty_pillar_count": nonempty,
                "configured_capacity": config.max_nonempty_pillars,
                "exceeds_configured_capacity": nonempty > config.max_nonempty_pillars,
            }
        )
    return records


def _run_encoder(
    batch: Any,
    encoders: LocalEvidenceEncoders,
    *,
    device: torch.device,
    precision: str,
    backward_smoke: bool,
) -> tuple[dict[str, object], float, dict[str, object] | None]:
    device_batch = move_tensors(batch, device)
    autocast = (
        torch.autocast(device_type="xpu", dtype=torch.bfloat16)
        if precision == "bf16" and device.type == "xpu"
        else nullcontext()
    )
    start = time.perf_counter()
    gradient_summary: dict[str, object] | None = None
    if backward_smoke:
        encoders.zero_grad(set_to_none=True)
        with autocast:
            evidence = encoders(device_batch)
            if isinstance(evidence, CooperativeLocalEvidence):
                groups = (
                    evidence.cameras,
                    evidence.lidars,
                    evidence.maps,
                    evidence.traffic_signals,
                )
            elif isinstance(evidence, TrajectoryLocalEvidence):
                groups = (
                    evidence.trajectories,
                    evidence.maps,
                    evidence.traffic_signals,
                )
            else:  # pragma: no cover - LocalEvidenceEncoders owns this invariant
                raise AssertionError(f"Unsupported local evidence {type(evidence)!r}")
            losses = [
                group.embeddings.float().square().mean()
                for group in groups
                if group.token_count
            ]
            if not losses:
                raise AssertionError("Backward smoke requires at least one evidence token")
            loss = torch.stack(losses).sum()
        loss.backward()
        component_gradients: dict[str, dict[str, object]] = {}
        for name, module in (
            ("camera", encoders.camera),
            ("lidar", encoders.lidar),
            ("trajectory", encoders.trajectory),
            ("map", encoders.map),
            ("traffic_signal", encoders.traffic_signal),
        ):
            trainable = [
                parameter for parameter in module.parameters() if parameter.requires_grad
            ]
            gradients = [parameter.grad for parameter in trainable]
            present = [gradient for gradient in gradients if gradient is not None]
            finite = all(bool(torch.isfinite(gradient).all().item()) for gradient in present)
            component_gradients[name] = {
                "trainable_parameter_tensors": len(trainable),
                "gradient_tensors_present": len(present),
                "all_present_gradients_finite": finite,
            }
            if not finite:
                raise AssertionError(f"Non-finite {name} gradient in M2A backward smoke")
        all_present = sum(
            int(item["gradient_tensors_present"])
            for item in component_gradients.values()
        )
        if all_present == 0 or not bool(torch.isfinite(loss).item()):
            raise AssertionError("M2A backward smoke did not produce finite gradients")
        gradient_summary = {
            "loss": float(loss.detach().to("cpu").item()),
            "all_gradients_finite": True,
            "component_gradients": component_gradients,
        }
    else:
        with torch.inference_mode(), autocast:
            evidence = encoders(device_batch)
    elapsed = time.perf_counter() - start
    return _evidence_summary(evidence), elapsed, gradient_summary


def validate(
    dataset_root: Path,
    reference_root: Path,
    *,
    fixture_names: set[str],
    device: torch.device,
    precision: str,
    camera_backbone_kind: str,
    siglip2_cache_dir: Path | None,
    siglip2_local_files_only: bool,
    backward_smoke: bool,
    lidar_capacity_diagnostic: bool,
) -> dict[str, object]:
    """Run selected M1D fixtures through unfused M2A encoders.

    The M1D fixture module remains byte-for-byte unmodified.  Rebinding its two
    local packing callbacks only inside this process lets its audited adapter
    setup select exactly the same source scenes while M2A owns the neural step.
    """

    if backward_smoke and len(fixture_names) != 1:
        raise ValueError("Backward smoke requires exactly one explicitly selected fixture")
    if backward_smoke and lidar_capacity_diagnostic:
        raise ValueError("Backward smoke and LiDAR capacity diagnostic are separate modes")
    dataset_root = dataset_root.resolve()
    reference_root = reference_root.resolve()
    torch.manual_seed(2026)
    if camera_backbone_kind == "interface-smoke":
        camera_backbone: nn.Module = InterfaceSmokeCameraBackbone()
        camera_backbone_payload: dict[str, object] = {
            "kind": "m2a-interface-smoke-backbone-v1",
            "pretrained": False,
            "pinned_siglip2_validation_required_separately": True,
            "input_size": InterfaceSmokeCameraBackbone.input_size,
            "patch_size": InterfaceSmokeCameraBackbone.patch_size,
            "output_dim": InterfaceSmokeCameraBackbone.output_dim,
        }
    elif camera_backbone_kind == "siglip2":
        camera_backbone = Siglip2VisionBackbone.from_pretrained(
            cache_dir=siglip2_cache_dir,
            local_files_only=siglip2_local_files_only,
            frozen=True,
        )
        identity = Siglip2ArtifactIdentity()
        camera_backbone_payload = {
            "kind": "pinned-siglip2-vision",
            "pretrained": True,
            "artifact_verified": True,
            "model_id": identity.model_id,
            "revision": identity.revision,
            "weight_sha256": identity.weight_sha256,
            "weight_size_bytes": identity.weight_size_bytes,
            "vision_parameter_count": identity.vision_parameter_count,
            "artifact_path": str(camera_backbone.weight_artifact_path),
        }
    else:  # pragma: no cover - argparse constrains the public CLI
        raise ValueError(f"Unsupported camera backbone kind {camera_backbone_kind!r}")
    encoders = LocalEvidenceEncoders(
        EvidenceEncoderConfig(), camera_backbone=camera_backbone
    ).to(device).eval()
    records: list[dict[str, object]] = []
    available_fixtures: set[str] = set()

    def selected(name: str) -> bool:
        available_fixtures.add(name)
        return not fixture_names or name in fixture_names

    def pack_cooperative(
        name: str,
        scenes: tuple[CooperativeScene, ...],
        raw_root: Path | None = None,
        *,
        source_variant: str | None = None,
        dataset_roots: dict[PayloadRootKey, Path] | None = None,
    ) -> dict[str, object]:
        variant = source_variant or scenes[-1].provenance.dataset.dataset_id
        if not selected(name):
            return {"fixture": name, "source_variant": variant, "selected": False}
        bound_roots = _cooperative_dataset_roots(scenes, raw_root, dataset_roots)
        paths = _payload_paths(scenes, bound_roots)
        before = m1d._state(paths)
        batch = _cooperative_batch(scenes, bound_roots)
        if scenes[-1].evaluation_protocol.hidden_test_gt and batch.objects.valid.numel():
            raise AssertionError(f"Hidden GT emitted targets in {name}")
        lidar_capacity = _lidar_capacity_summary(batch, encoders.config)
        if lidar_capacity_diagnostic:
            evidence, elapsed, gradients = None, None, None
        else:
            evidence, elapsed, gradients = _run_encoder(
                batch,
                encoders,
                device=device,
                precision=precision,
                backward_smoke=backward_smoke,
            )
        after = m1d._state(paths)
        if before != after:
            raise AssertionError(f"Raw payload mutation detected in {name}")
        record = {
            "fixture": name,
            "selected": True,
            "root_kind": "cooperative",
            "dataset_id": scenes[-1].provenance.dataset.dataset_id,
            "source_variant": variant,
            "split": scenes[-1].split,
            "source_scene_uids": [scene.scene_uid for scene in scenes],
            "sample_uid": batch.identity.sample_uids[0],
            "exact_identity_digest": stable_digest(m1d._exact_identity_payload(batch)),
            "raw_payload_files": len(paths),
            "raw_mutation": False,
            "encoder_elapsed_seconds": elapsed,
            "gradient_smoke": gradients,
            "lidar_capacity": lidar_capacity,
            "evidence": evidence,
        }
        records.append(record)
        return {"fixture": name, "source_variant": variant, "selected": True}

    def pack_trajectory(
        name: str,
        scene: Any,
        raw_root: Path,
        *,
        source_variant: str | None = None,
    ) -> dict[str, object]:
        variant = source_variant or scene.provenance.dataset_id
        if not selected(name):
            return {"fixture": name, "source_variant": variant, "selected": False}
        paths = _trajectory_payload_paths(scene, raw_root)
        before = m1d._state(paths)
        batch = _trajectory_batch(scene)
        if lidar_capacity_diagnostic:
            evidence, elapsed, gradients = None, None, None
        else:
            evidence, elapsed, gradients = _run_encoder(
                batch,
                encoders,
                device=device,
                precision=precision,
                backward_smoke=backward_smoke,
            )
        after = m1d._state(paths)
        if before != after:
            raise AssertionError(f"Raw trajectory mutation detected in {name}")
        record = {
            "fixture": name,
            "selected": True,
            "root_kind": "trajectory",
            "dataset_id": scene.provenance.dataset_id,
            "source_variant": variant,
            "split": scene.split,
            "source_scene_uids": [scene.trajectory_scene_uid],
            "sample_uid": batch.identity.sample_uids[0],
            "exact_identity_digest": stable_digest(m1d._exact_identity_payload(batch)),
            "raw_payload_files": len(paths),
            "raw_mutation": False,
            "encoder_elapsed_seconds": elapsed,
            "gradient_smoke": gradients,
            "lidar_capacity": [],
            "evidence": evidence,
        }
        records.append(record)
        return {"fixture": name, "source_variant": variant, "selected": True}

    original_cooperative = m1d._pack_cooperative
    original_trajectory = m1d._pack_trajectory
    try:
        m1d._pack_cooperative = pack_cooperative
        m1d._pack_trajectory = pack_trajectory
        m1d.validate(dataset_root, reference_root)

        # M2A acceptance adds one canonical DAIR-C sensor-mode view and two
        # TFD product roots that were not needed by the closed M1D live gate.
        dair_c_root = dataset_root / "DAIR-V2X/DAIR-V2X-C/Full Dataset (train&val)"
        dair_c_lidar = DAIRCooperativeAdapter(
            DAIRAdapterConfig(
                dair_c_root,
                "aurora:dair-c",
                m1d._bundle(
                    "metadata/split_overrides/dair_v2x_c_official_v1.json",
                    "metadata/integrity_overrides/dair_v2x_c_integrity_v1.json",
                ),
                SensorMode.LIDAR_ONLY,
            )
        )
        dair_c_lidar_scene = m1d._first_sampleable_scene(
            dair_c_lidar.iter_scene_keys(),
            lambda key: dair_c_lidar.load_scene(key[1]),
            fixture="dair_c_lidar_only",
        )
        pack_cooperative(
            "dair_c_lidar_only",
            (dair_c_lidar_scene,),
            dair_c_root,
            source_variant="DAIR-V2X-C",
        )

        tfd_root = (
            dataset_root
            / "V2X-Seq/Trajectory-Forecasting-Dataset/Full Dataset (train & val)/V2X-Seq-TFD"
        )
        tfd = V2XSeqTFDAdapter(
            TFDAdapterConfig(
                dataset_root=tfd_root,
                dataset_root_identity="aurora:v2x-seq-tfd:official-release",
                overlays=m1d._bundle(
                    "metadata/integrity_overrides/v2x_seq_integrity_v1.json",
                    "metadata/integrity_overrides/v2x_seq_tfd_duplicate_state_identity_collisions_v1.json",
                ),
            )
        )
        for product, name in (
            (TrajectoryProduct.COOPERATIVE, "tfd_cooperative_state_map_signal"),
            (TrajectoryProduct.SINGLE_VEHICLE, "tfd_single_vehicle_state_map"),
        ):
            key = next(
                iter(tfd.iter_scene_keys(products=(product,), splits=("train",)))
            )
            pack_trajectory(
                name,
                tfd.load_scene(product=key[0], split=key[1], scene_id=key[2]),
                tfd_root,
                source_variant="V2X-Seq-TFD",
            )
    finally:
        m1d._pack_cooperative = original_cooperative
        m1d._pack_trajectory = original_trajectory
    missing_coverage = _required_m2a_live_fixtures() - available_fixtures
    if missing_coverage:
        raise AssertionError(
            f"M2A live fixture coverage is incomplete: {sorted(missing_coverage)}"
        )
    unknown = fixture_names - available_fixtures
    if unknown:
        raise AssertionError(f"Unknown M1D live fixture selection(s): {sorted(unknown)}")
    if not records:
        raise AssertionError("No selected M2A live fixtures were encoded")
    lidar_capacity_records = [
        {"fixture": record["fixture"], **capacity}
        for record in records
        for capacity in record["lidar_capacity"]
    ]
    return {
        "schema_version": (
            "geoproof.m2a.lidar_capacity_diagnostic.v1"
            if lidar_capacity_diagnostic
            else "geoproof.m2a.live_encoder_validation.v1"
        ),
        "dataset_contract_version": "1.5",
        "model_input_version": "1.0.1",
        "evidence_token_interface_version": EVIDENCE_TOKEN_INTERFACE_VERSION,
        "camera_backbone": camera_backbone_payload,
        "frozen_encoder_config": asdict(EvidenceEncoderConfig()),
        "device": str(device),
        "precision": precision,
        "backward_smoke": backward_smoke,
        "lidar_capacity_diagnostic": lidar_capacity_diagnostic,
        "lidar_capacity_summary": {
            "observation_count": len(lidar_capacity_records),
            "maximum_nonempty_pillars": max(
                (int(record["nonempty_pillar_count"]) for record in lidar_capacity_records),
                default=0,
            ),
            "exceeding_observation_count": sum(
                bool(record["exceeds_configured_capacity"])
                for record in lidar_capacity_records
            ),
            "records": lidar_capacity_records,
        },
        "parameter_accounting": encoders.parameter_accounting(),
        "selected_fixtures": sorted(item["fixture"] for item in records),
        "fixtures": records,
        "raw_dataset_mutation": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--reference-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fixture", action="append", default=[])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--precision", choices=("fp32", "bf16"), default="fp32")
    parser.add_argument(
        "--camera-backbone", choices=("interface-smoke", "siglip2"), default="interface-smoke"
    )
    parser.add_argument("--siglip2-cache-dir", type=Path)
    parser.add_argument("--siglip2-local-files-only", action="store_true")
    parser.add_argument("--backward-smoke", action="store_true")
    parser.add_argument("--lidar-capacity-diagnostic", action="store_true")
    arguments = parser.parse_args()
    device = torch.device(arguments.device)
    if arguments.precision == "bf16" and device.type != "xpu":
        raise ValueError("Milestone 2A BF16 live validation is currently XPU-only")
    result = validate(
        arguments.dataset_root,
        arguments.reference_root,
        fixture_names=set(arguments.fixture),
        device=device,
        precision=arguments.precision,
        camera_backbone_kind=arguments.camera_backbone,
        siglip2_cache_dir=arguments.siglip2_cache_dir,
        siglip2_local_files_only=arguments.siglip2_local_files_only,
        backward_smoke=arguments.backward_smoke,
        lidar_capacity_diagnostic=arguments.lidar_capacity_diagnostic,
    )
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "output": str(arguments.output.resolve()),
                "sha256": file_sha256(arguments.output),
                "fixtures": len(result["fixtures"]),
                "raw_dataset_mutation": result["raw_dataset_mutation"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
