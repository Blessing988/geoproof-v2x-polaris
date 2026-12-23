"""Versioned camera optical-geometry sidecars for frozen scene payloads.

Dataset Contract v1.4.1 deliberately models only proper physical SE(3)
relationships.  Camera image coordinates can nevertheless use an optical
basis whose relationship to the physical sensor frame is an element of O(3)
rather than SO(3).  This module carries that basis as authenticated,
observation-local provenance without changing the frozen v1.4.1 dataclasses
or weakening :class:`~geoproof.geometry.graph.TransformGraph`.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import hashlib
import json
import math
from typing import Any, Mapping

from geoproof.contracts.serialization import canonical_json_bytes
from geoproof.contracts.v1_4_1 import (
    Matrix3,
    ProvenanceRef,
    SensorModality,
    SensorObservation,
)
from geoproof.exceptions import ContractValidationError


CAMERA_GEOMETRY_DESCRIPTOR_VERSION = "1.0.0"
CAMERA_GEOMETRY_SCHEMA_ID = (
    "urn:geoproof-v2x:camera-geometry-descriptor:1.0.0"
)
CAMERA_GEOMETRY_PROVENANCE_PREFIX = "geoproof.camera_geometry_descriptor.v1:"
OPTICAL_BASIS_ATOL = 1.0e-9


class CameraOpticalConvention(str, Enum):
    """Supported normalized camera-ray coordinate conventions."""

    OPENCV_PINHOLE_XYZ = "opencv_pinhole_x_right_y_down_z_forward"


def _determinant3(matrix: Matrix3) -> float:
    return float(
        matrix[0][0]
        * (matrix[1][1] * matrix[2][2] - matrix[1][2] * matrix[2][1])
        - matrix[0][1]
        * (matrix[1][0] * matrix[2][2] - matrix[1][2] * matrix[2][0])
        + matrix[0][2]
        * (matrix[1][0] * matrix[2][1] - matrix[1][1] * matrix[2][0])
    )


def _validate_basis(matrix: Matrix3) -> float:
    if len(matrix) != 3 or any(len(row) != 3 for row in matrix):
        raise ContractValidationError(
            "Camera optical-to-sensor basis must have shape [3,3]"
        )
    if not all(math.isfinite(float(value)) for row in matrix for value in row):
        raise ContractValidationError(
            "Camera optical-to-sensor basis contains a non-finite value"
        )
    for row_index in range(3):
        for column_index in range(3):
            dot = sum(
                float(matrix[axis][row_index])
                * float(matrix[axis][column_index])
                for axis in range(3)
            )
            expected = 1.0 if row_index == column_index else 0.0
            if abs(dot - expected) > OPTICAL_BASIS_ATOL:
                raise ContractValidationError(
                    "Camera optical-to-sensor basis must be orthonormal"
                )
    determinant = _determinant3(matrix)
    if min(abs(determinant - 1.0), abs(determinant + 1.0)) > OPTICAL_BASIS_ATOL:
        raise ContractValidationError(
            "Camera optical-to-sensor basis determinant must be +1 or -1"
        )
    return determinant


@dataclass(frozen=True, slots=True)
class CameraGeometryDescriptor:
    """Explicit image-ray basis for one frozen camera observation.

    ``optical_to_sensor_basis`` maps a normalized optical ray produced by the
    declared pinhole convention into the physical camera frame identified by
    ``SensorObservation.frame_id``.  It is never a TransformGraph edge.
    """

    observation_id: str
    optical_convention: CameraOpticalConvention
    optical_to_sensor_basis: Matrix3
    physical_sensor_frame_id: str
    derivation_method: str
    upstream_reference: ProvenanceRef
    descriptor_version: str = CAMERA_GEOMETRY_DESCRIPTOR_VERSION
    schema_id: str = CAMERA_GEOMETRY_SCHEMA_ID

    def __post_init__(self) -> None:
        if self.descriptor_version != CAMERA_GEOMETRY_DESCRIPTOR_VERSION:
            raise ContractValidationError(
                "Unsupported camera-geometry descriptor version"
            )
        if self.schema_id != CAMERA_GEOMETRY_SCHEMA_ID:
            raise ContractValidationError("Camera-geometry schema ID is invalid")
        if not self.observation_id or not self.physical_sensor_frame_id:
            raise ContractValidationError(
                "Camera-geometry observation and physical-frame identities are required"
            )
        if not self.derivation_method:
            raise ContractValidationError(
                "Camera-geometry derivation method is required"
            )
        _validate_basis(self.optical_to_sensor_basis)

    @property
    def basis_determinant(self) -> float:
        return _determinant3(self.optical_to_sensor_basis)


@dataclass(frozen=True, slots=True)
class CameraGeometryEvidence:
    descriptor: CameraGeometryDescriptor
    provenance: ProvenanceRef


def _descriptor_payload(descriptor: CameraGeometryDescriptor) -> dict[str, Any]:
    reference = descriptor.upstream_reference
    return {
        "$schema": descriptor.schema_id,
        "basis_determinant": descriptor.basis_determinant,
        "basis_semantics": "normalized_optical_coordinates_to_physical_sensor_coordinates",
        "derivation_method": descriptor.derivation_method,
        "descriptor_version": descriptor.descriptor_version,
        "observation_id": descriptor.observation_id,
        "optical_convention": descriptor.optical_convention.value,
        "optical_to_sensor_basis": descriptor.optical_to_sensor_basis,
        "physical_sensor_frame_id": descriptor.physical_sensor_frame_id,
        "transform_graph_eligible": False,
        "upstream_reference": {
            "source_id": reference.source_id,
            "uri": reference.uri,
            "revision": reference.revision,
            "sha256": reference.sha256,
            "note": reference.note,
        },
    }


def camera_geometry_provenance(
    descriptor: CameraGeometryDescriptor,
) -> ProvenanceRef:
    """Serialize one descriptor into an authenticated canonical sidecar."""

    payload_bytes = canonical_json_bytes(_descriptor_payload(descriptor))
    return ProvenanceRef(
        source_id=f"{CAMERA_GEOMETRY_PROVENANCE_PREFIX}{descriptor.observation_id}",
        uri=descriptor.upstream_reference.uri,
        revision=descriptor.upstream_reference.revision,
        sha256=hashlib.sha256(payload_bytes).hexdigest(),
        note=payload_bytes.decode("utf-8"),
    )


def _reject_duplicate_members(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ContractValidationError(
                f"Camera-geometry sidecar repeats JSON member {key!r}"
            )
        result[key] = value
    return result


def _mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ContractValidationError(f"{label} must be a JSON object")
    return value


def _parse_descriptor(
    reference: ProvenanceRef,
    *,
    observation: SensorObservation,
) -> CameraGeometryDescriptor:
    if reference.note is None:
        raise ContractValidationError("Camera-geometry sidecar payload is absent")
    try:
        value = json.loads(
            reference.note,
            object_pairs_hook=_reject_duplicate_members,
            parse_constant=lambda raw: (_ for _ in ()).throw(
                ContractValidationError(
                    f"Camera-geometry sidecar contains non-finite {raw}"
                )
            ),
        )
    except ContractValidationError:
        raise
    except (json.JSONDecodeError, TypeError, ValueError) as error:
        raise ContractValidationError(
            "Camera-geometry sidecar is not valid JSON"
        ) from error
    payload = _mapping(value, "Camera-geometry sidecar")
    canonical = canonical_json_bytes(payload)
    if canonical.decode("utf-8") != reference.note:
        raise ContractValidationError(
            "Camera-geometry sidecar is not canonical JSON"
        )
    if reference.sha256 != hashlib.sha256(canonical).hexdigest():
        raise ContractValidationError(
            "Camera-geometry sidecar digest does not authenticate its payload"
        )
    expected_members = {
        "$schema",
        "basis_determinant",
        "basis_semantics",
        "derivation_method",
        "descriptor_version",
        "observation_id",
        "optical_convention",
        "optical_to_sensor_basis",
        "physical_sensor_frame_id",
        "transform_graph_eligible",
        "upstream_reference",
    }
    if set(payload) != expected_members:
        raise ContractValidationError(
            "Camera-geometry sidecar members differ from the frozen descriptor schema"
        )
    upstream = _mapping(payload["upstream_reference"], "upstream_reference")
    if set(upstream) != {"source_id", "uri", "revision", "sha256", "note"}:
        raise ContractValidationError(
            "Camera-geometry upstream-reference members are invalid"
        )
    raw_basis = payload["optical_to_sensor_basis"]
    if not isinstance(raw_basis, list) or any(
        not isinstance(row, list) for row in raw_basis
    ):
        raise ContractValidationError(
            "Camera-geometry optical basis must be a JSON array"
        )
    try:
        basis: Matrix3 = tuple(  # type: ignore[assignment]
            tuple(float(item) for item in row) for row in raw_basis
        )
        convention = CameraOpticalConvention(str(payload["optical_convention"]))
        descriptor = CameraGeometryDescriptor(
            observation_id=str(payload["observation_id"]),
            optical_convention=convention,
            optical_to_sensor_basis=basis,
            physical_sensor_frame_id=str(payload["physical_sensor_frame_id"]),
            derivation_method=str(payload["derivation_method"]),
            upstream_reference=ProvenanceRef(
                source_id=str(upstream["source_id"]),
                uri=None if upstream["uri"] is None else str(upstream["uri"]),
                revision=(
                    None if upstream["revision"] is None else str(upstream["revision"])
                ),
                sha256=None if upstream["sha256"] is None else str(upstream["sha256"]),
                note=None if upstream["note"] is None else str(upstream["note"]),
            ),
            descriptor_version=str(payload["descriptor_version"]),
            schema_id=str(payload["$schema"]),
        )
    except (TypeError, ValueError) as error:
        raise ContractValidationError(
            "Camera-geometry sidecar field encoding is invalid"
        ) from error
    if payload["basis_semantics"] != (
        "normalized_optical_coordinates_to_physical_sensor_coordinates"
    ) or payload["transform_graph_eligible"] is not False:
        raise ContractValidationError(
            "Camera-geometry basis semantics or graph disposition is invalid"
        )
    if not math.isclose(
        float(payload["basis_determinant"]),
        descriptor.basis_determinant,
        rel_tol=0.0,
        abs_tol=OPTICAL_BASIS_ATOL,
    ):
        raise ContractValidationError(
            "Camera-geometry claimed basis determinant differs from the matrix"
        )
    if descriptor.observation_id != observation.observation_id:
        raise ContractValidationError(
            "Camera-geometry descriptor is bound to a different observation"
        )
    if descriptor.physical_sensor_frame_id != observation.frame_id:
        raise ContractValidationError(
            "Camera-geometry physical frame differs from the camera observation"
        )
    expected_source_id = (
        f"{CAMERA_GEOMETRY_PROVENANCE_PREFIX}{observation.observation_id}"
    )
    if reference.source_id != expected_source_id:
        raise ContractValidationError(
            "Camera-geometry provenance identity differs from the observation"
        )
    return descriptor


def camera_geometry_from_observation(
    observation: SensorObservation,
) -> CameraGeometryDescriptor:
    """Return exactly one authenticated camera descriptor or fail closed."""

    return camera_geometry_evidence_from_observation(observation).descriptor


@dataclass(frozen=True, slots=True)
class _CameraGeometryPayloadBinding:
    """Minimal frozen observation surface used to re-authenticate packed evidence."""

    observation_id: str
    frame_id: str
    provenance: tuple[ProvenanceRef, ...]
    modality: SensorModality = SensorModality.CAMERA


def camera_geometry_evidence_from_canonical_payload(
    *,
    observation_id: str,
    physical_sensor_frame_id: str,
    sha256: str,
    canonical_payload_json: str,
) -> CameraGeometryEvidence:
    """Re-authenticate one retained canonical sidecar at a packed boundary.

    Model Input 1.1 retains the exact canonical UTF-8 JSON text alongside its
    digest so a consumer can prove that derived tensor values still correspond
    to the original observation-local descriptor.  This helper deliberately
    routes through the same strict parser used by canonical observations.
    """

    reference = ProvenanceRef(
        source_id=f"{CAMERA_GEOMETRY_PROVENANCE_PREFIX}{observation_id}",
        sha256=sha256,
        note=canonical_payload_json,
    )
    binding = _CameraGeometryPayloadBinding(
        observation_id=observation_id,
        frame_id=physical_sensor_frame_id,
        provenance=(reference,),
    )
    return CameraGeometryEvidence(
        descriptor=_parse_descriptor(
            reference,
            observation=binding,  # type: ignore[arg-type]
        ),
        provenance=reference,
    )


def camera_geometry_evidence_from_observation(
    observation: SensorObservation,
) -> CameraGeometryEvidence:
    """Return the descriptor and its authenticated provenance carrier."""

    if observation.modality is not SensorModality.CAMERA:
        raise ContractValidationError(
            "Camera geometry was requested for a non-camera observation"
        )
    matches = tuple(
        reference
        for reference in observation.provenance
        if reference.source_id.startswith(CAMERA_GEOMETRY_PROVENANCE_PREFIX)
    )
    if len(matches) != 1:
        raise ContractValidationError(
            "Camera observation requires exactly one authenticated camera-geometry descriptor"
        )
    return CameraGeometryEvidence(
        descriptor=_parse_descriptor(matches[0], observation=observation),
        provenance=matches[0],
    )


__all__ = [
    "CAMERA_GEOMETRY_DESCRIPTOR_VERSION",
    "CAMERA_GEOMETRY_PROVENANCE_PREFIX",
    "CAMERA_GEOMETRY_SCHEMA_ID",
    "CameraGeometryDescriptor",
    "CameraGeometryEvidence",
    "CameraOpticalConvention",
    "camera_geometry_evidence_from_canonical_payload",
    "camera_geometry_evidence_from_observation",
    "camera_geometry_from_observation",
    "camera_geometry_provenance",
]
