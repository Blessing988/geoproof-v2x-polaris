"""Basis-aware camera projection geometry outside the proper-SE(3) graph.

The transform graph resolves physical frame motion only.  This module composes
that proper source-to-sensor transform with the authenticated image-ray basis
at the projection boundary, where an O(3) reflection is scientifically valid
but must never be represented as a graph edge.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from geoproof.contracts.camera_distortion import CameraDistortionDescriptor
from geoproof.contracts.camera_geometry import CameraGeometryEvidence
from geoproof.contracts.camera_readiness import (
    camera_projection_descriptors_from_observation,
)
from geoproof.contracts.v1_4_1 import (
    CooperativeScene,
    ProvenanceRef,
    SensorModality,
    SensorObservation,
)
from geoproof.exceptions import ContractValidationError, TransformGraphError
from geoproof.geometry.transform_graph import TransformGraph


PROJECTION_CONVENTION_ID = "authenticated-optical-basis-after-physical-se3-v1"


@dataclass(frozen=True, slots=True)
class ResolvedCameraProjection:
    """Resolved source coordinates to normalized optical camera coordinates."""

    source_to_optical: np.ndarray
    physical_source_to_sensor: np.ndarray
    physical_edge_ids: tuple[str, ...]
    geometry: CameraGeometryEvidence
    distortion: CameraDistortionDescriptor
    distortion_provenance: ProvenanceRef
    projection_accepted: bool
    allows_reflection: bool

    def evidence_payload(self) -> dict[str, Any]:
        descriptor = self.geometry.descriptor
        return {
            "camera_geometry_descriptor_version": descriptor.descriptor_version,
            "camera_geometry_sha256": self.geometry.provenance.sha256,
            "camera_frame": descriptor.physical_sensor_frame_id,
            "optical_convention": descriptor.optical_convention.value,
            "optical_to_sensor_basis": [
                list(row) for row in descriptor.optical_to_sensor_basis
            ],
            "optical_to_sensor_basis_determinant": descriptor.basis_determinant,
            "projection_allows_reflection": self.allows_reflection,
            "camera_distortion_descriptor_version": (
                self.distortion.descriptor_version
            ),
            "camera_distortion_sha256": self.distortion_provenance.sha256,
            "distortion_model": self.distortion.distortion_model.value,
            "pixel_domain_state": self.distortion.pixel_domain_state.value,
            "pinhole_projection_ready": self.distortion.pinhole_projection_ready,
            "projection_accepted": self.projection_accepted,
            "projection_convention": PROJECTION_CONVENTION_ID,
            "transform_edge_ids": list(self.physical_edge_ids),
        }


def resolve_source_to_camera_optical(
    scene: CooperativeScene,
    source_frame: str,
    camera: SensorObservation,
    *,
    require_projection_ready: bool = True,
) -> ResolvedCameraProjection:
    """Compose physical source->sensor SE(3) with sensor->optical O(3).

    ``CameraGeometryDescriptor.optical_to_sensor_basis`` maps an optical ray
    into the physical sensor coordinates.  Projection requires its transpose,
    which is composed here only after the proper transform graph has resolved.
    """

    if camera.modality is not SensorModality.CAMERA:
        raise ContractValidationError(
            "Camera projection was requested for a non-camera observation"
        )
    descriptors = camera_projection_descriptors_from_observation(camera)
    geometry = descriptors.geometry
    distortion = descriptors.distortion
    projection_accepted = distortion.pinhole_projection_ready
    if require_projection_ready and not projection_accepted:
        raise ContractValidationError(
            "Camera pixel domain is not ready for calibrated pinhole projection"
        )
    physical = TransformGraph(scene.transform_graph).resolve(
        source_frame, camera.frame_id
    )
    optical_to_sensor = np.asarray(
        geometry.descriptor.optical_to_sensor_basis, dtype=np.float64
    )
    sensor_to_optical = optical_to_sensor.T
    convention = np.eye(4, dtype=np.float64)
    convention[:3, :3] = sensor_to_optical
    source_to_optical = convention @ physical.matrix
    if not np.isfinite(source_to_optical).all() or not np.allclose(
        source_to_optical[3], (0.0, 0.0, 0.0, 1.0), atol=1.0e-9
    ):
        raise TransformGraphError(
            "Basis-aware source-to-camera projection matrix is invalid"
        )
    determinant = float(np.linalg.det(source_to_optical[:3, :3]))
    if not (
        np.isclose(determinant, 1.0, atol=1.0e-6)
        or np.isclose(determinant, -1.0, atol=1.0e-6)
    ):
        raise TransformGraphError(
            "Basis-aware source-to-camera projection determinant is not +/-1"
        )
    return ResolvedCameraProjection(
        source_to_optical=source_to_optical,
        physical_source_to_sensor=physical.matrix,
        physical_edge_ids=physical.edge_ids,
        geometry=geometry,
        distortion=distortion,
        distortion_provenance=descriptors.distortion_provenance,
        projection_accepted=projection_accepted,
        allows_reflection=determinant < 0.0,
    )


__all__ = [
    "PROJECTION_CONVENTION_ID",
    "ResolvedCameraProjection",
    "resolve_source_to_camera_optical",
]
