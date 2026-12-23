"""Stable identities for samples, batches, and compact evidence tables."""

from __future__ import annotations

import hashlib
from typing import Any, Iterable

from geoproof.contracts.camera_distortion import (
    CAMERA_DISTORTION_DESCRIPTOR_VERSION,
)
from geoproof.contracts.camera_geometry import CAMERA_GEOMETRY_DESCRIPTOR_VERSION
from geoproof.contracts.camera_readiness import (
    camera_projection_descriptors_from_observation,
)
from geoproof.contracts.serialization import canonical_json_bytes
from geoproof.contracts.v1_5 import CooperativeScene, SensorModality, TrajectoryScene
from geoproof.model_input.types import (
    MODEL_INPUT_VERSION,
    MODEL_INPUT_VERSION_V1_0_0,
    MODEL_INPUT_VERSION_V1_0_1,
    MODEL_INPUT_VERSION_V1_0_2,
    MODEL_INPUT_VERSION_V1_1_0,
)


def _require_supported_version(interface_version: str) -> None:
    if interface_version not in {
        MODEL_INPUT_VERSION_V1_0_0,
        MODEL_INPUT_VERSION_V1_0_1,
        MODEL_INPUT_VERSION_V1_0_2,
        MODEL_INPUT_VERSION_V1_1_0,
    }:
        raise ValueError(f"Unsupported model-input interface {interface_version!r}")


def stable_digest(value: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def cooperative_sample_uid(
    scenes: tuple[CooperativeScene | None, ...],
    *,
    window_policy_id: str,
    preprocessing_policy_id: str,
    interface_version: str = MODEL_INPUT_VERSION,
) -> str:
    _require_supported_version(interface_version)
    selected = tuple(scene.scene_uid if scene is not None else None for scene in scenes)
    payload = {
        "interface_version": interface_version,
        "root_kind": "cooperative",
        "source_canonical_uid": scenes[-1].scene_uid if scenes[-1] is not None else None,
        "selected_scene_uids": selected,
        "selected_time_indices": tuple(range(len(scenes))),
        "window_policy_id": window_policy_id,
        "preprocessing_policy_id": preprocessing_policy_id,
    }
    if interface_version == MODEL_INPUT_VERSION_V1_1_0:
        geometry_sidecars: list[tuple[str, str]] = []
        distortion_sidecars: list[tuple[str, str]] = []
        for scene in scenes:
            if scene is None:
                continue
            for agent in scene.agents:
                for observation in agent.sensors:
                    if observation.modality is not SensorModality.CAMERA:
                        continue
                    descriptors = camera_projection_descriptors_from_observation(
                        observation
                    )
                    geometry_sha256 = descriptors.geometry.provenance.sha256
                    distortion_sha256 = descriptors.distortion_provenance.sha256
                    if geometry_sha256 is None or distortion_sha256 is None:
                        raise ValueError(
                            "Authenticated camera-projection sidecar has no digest"
                        )
                    geometry_sidecars.append(
                        (observation.observation_id, geometry_sha256)
                    )
                    distortion_sidecars.append(
                        (observation.observation_id, distortion_sha256)
                    )
        payload["camera_geometry_descriptor_version"] = (
            CAMERA_GEOMETRY_DESCRIPTOR_VERSION
        )
        payload["camera_geometry_sidecars"] = tuple(sorted(geometry_sidecars))
        payload["camera_distortion_descriptor_version"] = (
            CAMERA_DISTORTION_DESCRIPTOR_VERSION
        )
        payload["camera_distortion_sidecars"] = tuple(
            sorted(distortion_sidecars)
        )
    return f"geoproof-sample-v1:{stable_digest(payload)}"


def trajectory_sample_uid(
    scene: TrajectoryScene,
    selected_timestamp_indices: tuple[int, ...],
    *,
    window_policy_id: str,
    interface_version: str = MODEL_INPUT_VERSION,
) -> str:
    _require_supported_version(interface_version)
    payload = {
        "interface_version": interface_version,
        "root_kind": "trajectory",
        "source_canonical_uid": scene.trajectory_scene_uid,
        "selected_timestamp_indices": selected_timestamp_indices,
        "selected_timestamp_identities": tuple(
            scene.native_timestamp_identities[index]
            for index in selected_timestamp_indices
        ),
        "window_policy_id": window_policy_id,
        "preprocessing_policy_id": None,
    }
    if interface_version == MODEL_INPUT_VERSION_V1_1_0:
        payload["camera_geometry_descriptor_version"] = (
            CAMERA_GEOMETRY_DESCRIPTOR_VERSION
        )
        payload["camera_distortion_descriptor_version"] = (
            CAMERA_DISTORTION_DESCRIPTOR_VERSION
        )
    return f"geoproof-sample-v1:{stable_digest(payload)}"


def batch_uid(sample_uids: Iterable[str]) -> str:
    return f"geoproof-batch-v1:{stable_digest(tuple(sample_uids))}"


__all__ = [
    "batch_uid",
    "cooperative_sample_uid",
    "stable_digest",
    "trajectory_sample_uid",
]
