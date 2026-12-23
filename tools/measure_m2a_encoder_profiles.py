"""Measure unfused M2A encoder memory, tokens, and latency at B=1/2/4.

This tool intentionally uses the audited OPV2V and TFD fixtures already used
for the closed M1D B=1/2/4 measurement.  It measures neural encoder execution
only: raw decoding and model-input construction are complete before timing.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time
from typing import Any

import torch
from torch import nn

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))

from geoproof.adapters.opv2v import (
    OPV2VAdapter,
    OPV2VAdapterConfig,
    OPV2VReceiverPolicy,
)
from geoproof.adapters.v2x_seq_tfd import TFDAdapterConfig, V2XSeqTFDAdapter
from geoproof.contracts.serialization import file_sha256
from geoproof.contracts.v1_5 import TrajectoryProduct
from geoproof.model_input import (
    account_batch_memory,
    build_cooperative_batch,
    build_cooperative_windows,
    build_trajectory_batch,
    build_trajectory_windows,
    move_tensors,
    validate_batch,
)
from geoproof.model_input.types import CooperativeBatch, TrajectoryBatch
from geoproof.neural.camera import Siglip2ArtifactIdentity, Siglip2VisionBackbone
from geoproof.neural.encoder import LocalEvidenceEncoders
from geoproof.neural.types import (
    EVIDENCE_TOKEN_INTERFACE_VERSION,
    EvidenceEncoderConfig,
    GeoProofLocalEvidence,
)
from geoproof.overlays.engine import OverlayBundle
from tools.validate_m1d_live_payloads import _payload_paths, _state
from tools.validate_m2a_live_encoders import (
    InterfaceSmokeCameraBackbone,
    _evidence_summary,
)


def _bundle(*paths: str) -> OverlayBundle:
    return OverlayBundle.from_paths((ROOT / path for path in paths), provenance_root=ROOT)


def _input_memory(batch: Any) -> dict[str, int]:
    result = asdict(account_batch_memory(batch))
    result["total_tensor_plus_provenance_bytes"] = (
        result["total_tensor_bytes"] + result["provenance_and_index_overhead_bytes"]
    )
    return result


def _parameter_memory(module: nn.Module) -> dict[str, object]:
    by_dtype: dict[str, int] = {}
    total = 0
    trainable = 0
    for parameter in module.parameters():
        size = parameter.numel() * parameter.element_size()
        total += size
        if parameter.requires_grad:
            trainable += size
        key = str(parameter.dtype)
        by_dtype[key] = by_dtype.get(key, 0) + size
    return {
        "total_bytes": total,
        "trainable_bytes": trainable,
        "frozen_bytes": total - trainable,
        "by_dtype": by_dtype,
        "optimizer_bytes": 0,
    }


def _token_counts(evidence: GeoProofLocalEvidence) -> dict[str, int]:
    summary = _evidence_summary(evidence)
    return {
        name: int(values["token_count"])
        for name, values in summary["token_sets"].items()  # type: ignore[index, union-attr]
    }


def _synchronize(device: torch.device) -> None:
    if device.type == "xpu":
        torch.xpu.synchronize(device)


def _reset_peak_memory(device: torch.device) -> None:
    if device.type == "xpu":
        torch.xpu.reset_peak_memory_stats(device)


def _peak_memory_bytes(device: torch.device) -> int | None:
    if device.type != "xpu":
        return None
    return int(torch.xpu.max_memory_allocated(device))


def _component_latency(
    module: nn.Module,
    batch: Any,
    *,
    device: torch.device,
    precision: str,
    warmup: int,
    repeats: int,
) -> dict[str, object]:
    autocast = (
        torch.autocast(device_type="xpu", dtype=torch.bfloat16)
        if precision == "bf16" and device.type == "xpu"
        else nullcontext()
    )
    with torch.inference_mode(), autocast:
        for _ in range(warmup):
            _ = module(batch)
    durations: list[float] = []
    with torch.inference_mode(), autocast:
        for _ in range(repeats):
            _synchronize(device)
            start = time.perf_counter()
            _ = module(batch)
            _synchronize(device)
            durations.append(time.perf_counter() - start)
    return {
        "latency_seconds": durations,
        "mean_latency_seconds": sum(durations) / len(durations),
    }


def _build_camera_backbone(
    kind: str, *, cache_dir: Path | None, local_files_only: bool
) -> tuple[nn.Module, dict[str, object]]:
    if kind == "interface-smoke":
        return InterfaceSmokeCameraBackbone(), {
            "kind": "m2a-interface-smoke-backbone-v1",
            "pretrained": False,
            "pinned_siglip2_validation_required_separately": True,
        }
    if kind == "siglip2":
        backbone = Siglip2VisionBackbone.from_pretrained(
            cache_dir=cache_dir,
            local_files_only=local_files_only,
            frozen=True,
        )
        identity = Siglip2ArtifactIdentity()
        return backbone, {
            "kind": "pinned-siglip2-vision",
            "pretrained": True,
            "artifact_verified": True,
            "model_id": identity.model_id,
            "revision": identity.revision,
            "weight_sha256": identity.weight_sha256,
            "weight_size_bytes": identity.weight_size_bytes,
            "artifact_path": str(backbone.weight_artifact_path),
        }
    raise ValueError(f"Unsupported camera backbone {kind!r}")


def _measure_batch(
    batch: Any,
    encoders: LocalEvidenceEncoders,
    *,
    device: torch.device,
    precision: str,
    warmup: int,
    repeats: int,
) -> dict[str, object]:
    device_batch = move_tensors(batch, device)
    autocast = (
        torch.autocast(device_type="xpu", dtype=torch.bfloat16)
        if precision == "bf16" and device.type == "xpu"
        else nullcontext()
    )
    with torch.inference_mode(), autocast:
        for _ in range(warmup):
            _ = encoders(device_batch)
    _synchronize(device)
    _reset_peak_memory(device)
    durations: list[float] = []
    evidence: GeoProofLocalEvidence | None = None
    with torch.inference_mode(), autocast:
        for _ in range(repeats):
            _synchronize(device)
            start = time.perf_counter()
            evidence = encoders(device_batch)
            _synchronize(device)
            durations.append(time.perf_counter() - start)
    if evidence is None:  # pragma: no cover - argparse prohibits zero repeats
        raise AssertionError("No M2A encoder measurement was performed")
    evidence_summary = _evidence_summary(evidence)
    mean_latency = sum(durations) / len(durations)
    input_memory = _input_memory(batch)
    parameter_memory = _parameter_memory(encoders)
    output_bytes = int(evidence_summary["tensor_bytes"])
    peak_bytes = _peak_memory_bytes(device)
    if isinstance(device_batch, CooperativeBatch):
        components = {
            "camera": encoders.camera,
            "lidar": encoders.lidar,
            "map": encoders.map,
            "traffic_signal": encoders.traffic_signal,
        }
    elif isinstance(device_batch, TrajectoryBatch):
        components = {
            "trajectory": encoders.trajectory,
            "map": encoders.map,
            "traffic_signal": encoders.traffic_signal,
        }
    else:  # pragma: no cover - public model-input type narrowing
        raise TypeError(f"Unexpected M2A profile batch {type(device_batch)!r}")
    component_latency = {
        name: _component_latency(
            module,
            device_batch,
            device=device,
            precision=precision,
            warmup=warmup,
            repeats=repeats,
        )
        for name, module in components.items()
    }
    return {
        "input_memory": input_memory,
        "parameter_memory": parameter_memory,
        "evidence_tensor_bytes": output_bytes,
        "shared_input_provenance_retained_without_string_duplication": True,
        "token_counts": _token_counts(evidence),
        "latency_seconds": durations,
        "mean_latency_seconds": mean_latency,
        "component_forward_latency": component_latency,
        "timed_scope": "neural forward from model-input tensors already resident on device",
        "samples_per_second": len(batch.identity.sample_uids) / mean_latency,
        "xpu_peak_allocated_bytes": peak_bytes,
        "xpu_peak_less_parameters_inputs_outputs_bytes": (
            None
            if peak_bytes is None
            else max(
                0,
                peak_bytes
                - int(parameter_memory["total_bytes"])
                - int(input_memory["total_tensor_bytes"])
                - output_bytes,
            )
        ),
        "peak_residual_interpretation": (
            "activations, temporary workspaces, and allocator overhead; not claimed as "
            "activation-only memory"
        ),
    }


def measure(
    dataset_root: Path,
    *,
    device: torch.device,
    precision: str,
    camera_backbone_kind: str,
    siglip2_cache_dir: Path | None,
    siglip2_local_files_only: bool,
    warmup: int,
    repeats: int,
) -> dict[str, object]:
    dataset_root = dataset_root.resolve()
    integrity = ROOT / "metadata/integrity_overrides"
    torch.manual_seed(2026)
    camera_backbone, camera_backbone_payload = _build_camera_backbone(
        camera_backbone_kind,
        cache_dir=siglip2_cache_dir,
        local_files_only=siglip2_local_files_only,
    )
    encoders = LocalEvidenceEncoders(
        EvidenceEncoderConfig(), camera_backbone=camera_backbone
    ).to(device).eval()

    opv2v_root = dataset_root / "OPV2V"
    scenario = "2021_08_18_19_48_05"
    opv2v = OPV2VAdapter(
        OPV2VAdapterConfig(
            dataset_root=opv2v_root,
            dataset_root_identity="phase0d-audited:OPV2V:full-72-scenarios",
            receiver_by_scenario={scenario: "1045"},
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
    cooperative_scene = opv2v.load_scene(
        split="test", scenario_id=scenario, frame_token="000068"
    )
    cooperative_paths = _payload_paths((cooperative_scene,), opv2v_root)
    cooperative_before = _state(cooperative_paths)
    cooperative_window = build_cooperative_windows((cooperative_scene,))[0]
    cooperative_measurements: dict[str, object] = {}
    for batch_size in (1, 2, 4):
        batch = build_cooperative_batch(
            (cooperative_window,) * batch_size, dataset_roots={"OPV2V": opv2v_root}
        )
        validate_batch(batch)
        cooperative_measurements[str(batch_size)] = _measure_batch(
            batch,
            encoders,
            device=device,
            precision=precision,
            warmup=warmup,
            repeats=repeats,
        )
    if cooperative_before != _state(cooperative_paths):
        raise AssertionError("OPV2V raw payload mutation detected during M2A profiling")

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
    key = next(
        iter(
            tfd.iter_scene_keys(
                products=(TrajectoryProduct.SINGLE_INFRASTRUCTURE,), splits=("train",)
            )
        )
    )
    trajectory_scene = tfd.load_scene(product=key[0], split=key[1], scene_id=key[2])
    trajectory_paths = tuple(
        tfd_root / item.uri
        for item in (
            *trajectory_scene.provenance.source_files,
            *trajectory_scene.provenance.map_sources,
            *trajectory_scene.provenance.signal_sources,
        )
        if item.uri is not None
    )
    trajectory_before = _state(trajectory_paths)
    trajectory_window = build_trajectory_windows((trajectory_scene,))[0]
    trajectory_measurements: dict[str, object] = {}
    for batch_size in (1, 2, 4):
        batch = build_trajectory_batch((trajectory_window,) * batch_size)
        validate_batch(batch)
        trajectory_measurements[str(batch_size)] = _measure_batch(
            batch,
            encoders,
            device=device,
            precision=precision,
            warmup=warmup,
            repeats=repeats,
        )
    if trajectory_before != _state(trajectory_paths):
        raise AssertionError("TFD raw source mutation detected during M2A profiling")
    return {
        "schema_version": "geoproof.m2a.encoder_profile.v1",
        "dataset_contract_version": "1.5",
        "model_input_version": "1.0.1",
        "evidence_token_interface_version": EVIDENCE_TOKEN_INTERFACE_VERSION,
        "frozen_encoder_config": asdict(EvidenceEncoderConfig()),
        "camera_backbone": camera_backbone_payload,
        "parameter_accounting": encoders.parameter_accounting(),
        "parameter_memory": _parameter_memory(encoders),
        "device": str(device),
        "precision": precision,
        "warmup": warmup,
        "repeats": repeats,
        "batch_sizes": [1, 2, 4],
        "cooperative_fixture": {
            "dataset_id": "OPV2V",
            "scene_uid": cooperative_scene.scene_uid,
            "measurements": cooperative_measurements,
        },
        "trajectory_fixture": {
            "dataset_id": "V2X-Seq-TFD",
            "scene_uid": trajectory_scene.trajectory_scene_uid,
            "measurements": trajectory_measurements,
        },
        "raw_dataset_mutation": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--precision", choices=("fp32", "bf16"), default="fp32")
    parser.add_argument(
        "--camera-backbone", choices=("interface-smoke", "siglip2"), default="interface-smoke"
    )
    parser.add_argument("--siglip2-cache-dir", type=Path)
    parser.add_argument("--siglip2-local-files-only", action="store_true")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    arguments = parser.parse_args()
    if arguments.warmup < 0 or arguments.repeats <= 0:
        raise ValueError("warmup must be non-negative and repeats must be positive")
    device = torch.device(arguments.device)
    if arguments.precision == "bf16" and device.type != "xpu":
        raise ValueError("Milestone 2A BF16 profiling is currently XPU-only")
    result = measure(
        arguments.dataset_root,
        device=device,
        precision=arguments.precision,
        camera_backbone_kind=arguments.camera_backbone,
        siglip2_cache_dir=arguments.siglip2_cache_dir,
        siglip2_local_files_only=arguments.siglip2_local_files_only,
        warmup=arguments.warmup,
        repeats=arguments.repeats,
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
                "raw_dataset_mutation": result["raw_dataset_mutation"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
