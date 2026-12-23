"""Fail-closed camera projection readiness over authenticated sidecars."""

from __future__ import annotations

from dataclasses import dataclass

from geoproof.contracts.camera_distortion import (
    CAMERA_DISTORTION_PROVENANCE_PREFIX,
    CameraDistortionDescriptor,
    camera_distortion_from_observation,
)
from geoproof.contracts.camera_geometry import (
    CameraGeometryEvidence,
    camera_geometry_evidence_from_observation,
)
from geoproof.contracts.v1_4_1 import ProvenanceRef, SensorObservation
from geoproof.exceptions import ContractValidationError


@dataclass(frozen=True, slots=True)
class CameraProjectionDescriptors:
    geometry: CameraGeometryEvidence
    distortion: CameraDistortionDescriptor
    distortion_provenance: ProvenanceRef


@dataclass(frozen=True, slots=True)
class CameraProjectionReadiness(CameraProjectionDescriptors):
    pass


def camera_projection_descriptors_from_observation(
    observation: SensorObservation,
) -> CameraProjectionDescriptors:
    """Parse both authenticated descriptors without accepting projection."""

    geometry = camera_geometry_evidence_from_observation(observation)
    distortion = camera_distortion_from_observation(observation)
    matches = tuple(
        reference
        for reference in observation.provenance
        if reference.source_id.startswith(CAMERA_DISTORTION_PROVENANCE_PREFIX)
    )
    if len(matches) != 1 or matches[0].sha256 is None:
        raise ContractValidationError(
            "Camera observation requires one authenticated distortion descriptor"
        )
    return CameraProjectionDescriptors(
        geometry=geometry,
        distortion=distortion,
        distortion_provenance=matches[0],
    )


def camera_projection_readiness_from_observation(
    observation: SensorObservation,
) -> CameraProjectionReadiness:
    """Require authenticated basis plus pinhole-compatible pixel semantics."""

    descriptors = camera_projection_descriptors_from_observation(observation)
    distortion = descriptors.distortion
    if not distortion.pinhole_projection_ready:
        raise ContractValidationError(
            "Camera pixel domain is not ready for calibrated pinhole projection"
        )
    return CameraProjectionReadiness(
        geometry=descriptors.geometry,
        distortion=distortion,
        distortion_provenance=descriptors.distortion_provenance,
    )


__all__ = [
    "CameraProjectionDescriptors",
    "CameraProjectionReadiness",
    "camera_projection_descriptors_from_observation",
    "camera_projection_readiness_from_observation",
]
