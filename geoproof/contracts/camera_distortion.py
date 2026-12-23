"""Authenticated camera-distortion sidecars for frozen sensor observations."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import hashlib
import json
import math
from typing import Any, Mapping

from geoproof.contracts.serialization import canonical_json_bytes
from geoproof.contracts.v1_4_1 import ProvenanceRef, SensorModality, SensorObservation
from geoproof.exceptions import ContractValidationError


CAMERA_DISTORTION_DESCRIPTOR_VERSION = "1.0.0"
CAMERA_DISTORTION_SCHEMA_ID = (
    "urn:geoproof-v2x:camera-distortion-descriptor:1.0.0"
)
CAMERA_DISTORTION_PROVENANCE_PREFIX = (
    "geoproof.camera_distortion_descriptor.v1:"
)


class CameraDistortionModel(str, Enum):
    OPENCV_BROWN_CONRADY_5 = "opencv_brown_conrady_k1_k2_p1_p2_k3"
    NONE = "none"
    NOT_PUBLISHED = "not_published"


class CameraPixelDomainState(str, Enum):
    IDEAL_PINHOLE = "ideal_pinhole_or_simulator_rendered"
    RAW_DISTORTED = "raw_distorted_pixels"
    RECTIFIED_PINHOLE = "rectified_pinhole_pixels"
    UNKNOWN = "raw_vs_rectified_not_published"


@dataclass(frozen=True, slots=True)
class CameraDistortionDescriptor:
    observation_id: str
    distortion_model: CameraDistortionModel
    coefficients: tuple[float, ...]
    coefficient_names: tuple[str, ...]
    pixel_domain_state: CameraPixelDomainState
    correction_applied_by_adapter: bool
    upstream_reference: ProvenanceRef
    descriptor_version: str = CAMERA_DISTORTION_DESCRIPTOR_VERSION
    schema_id: str = CAMERA_DISTORTION_SCHEMA_ID

    def __post_init__(self) -> None:
        if self.descriptor_version != CAMERA_DISTORTION_DESCRIPTOR_VERSION:
            raise ContractValidationError(
                "Unsupported camera-distortion descriptor version"
            )
        if self.schema_id != CAMERA_DISTORTION_SCHEMA_ID:
            raise ContractValidationError("Camera-distortion schema ID is invalid")
        if not self.observation_id:
            raise ContractValidationError(
                "Camera-distortion observation identity is required"
            )
        if not all(math.isfinite(value) for value in self.coefficients):
            raise ContractValidationError(
                "Camera-distortion coefficients contain a non-finite value"
            )
        if len(self.coefficients) != len(self.coefficient_names):
            raise ContractValidationError(
                "Camera-distortion coefficient names/values differ in length"
            )
        if self.distortion_model is CameraDistortionModel.OPENCV_BROWN_CONRADY_5:
            if self.coefficient_names != ("k1", "k2", "p1", "p2", "k3"):
                raise ContractValidationError(
                    "OpenCV Brown-Conrady distortion must use the declared five-value ordering"
                )
        elif self.coefficients or self.coefficient_names:
            raise ContractValidationError(
                "A coefficient-free camera-distortion model cannot carry coefficients"
            )
        if (
            self.distortion_model is CameraDistortionModel.NONE
            and self.pixel_domain_state
            not in {
                CameraPixelDomainState.IDEAL_PINHOLE,
                CameraPixelDomainState.RECTIFIED_PINHOLE,
            }
        ):
            raise ContractValidationError(
                "A no-distortion camera must declare an ideal or rectified pinhole domain"
            )
        if (
            self.distortion_model is CameraDistortionModel.NOT_PUBLISHED
            and self.pixel_domain_state is not CameraPixelDomainState.UNKNOWN
        ):
            raise ContractValidationError(
                "Unpublished distortion cannot claim a resolved pixel domain"
            )

    @property
    def pinhole_projection_ready(self) -> bool:
        """Whether K-based pinhole rays can address the observation pixels."""

        if self.pixel_domain_state is CameraPixelDomainState.RECTIFIED_PINHOLE:
            return True
        return (
            self.distortion_model is CameraDistortionModel.NONE
            and self.pixel_domain_state is CameraPixelDomainState.IDEAL_PINHOLE
        )


def _payload(descriptor: CameraDistortionDescriptor) -> dict[str, Any]:
    reference = descriptor.upstream_reference
    return {
        "$schema": descriptor.schema_id,
        "coefficient_names": descriptor.coefficient_names,
        "coefficients": descriptor.coefficients,
        "correction_applied_by_adapter": descriptor.correction_applied_by_adapter,
        "descriptor_version": descriptor.descriptor_version,
        "distortion_model": descriptor.distortion_model.value,
        "observation_id": descriptor.observation_id,
        "pixel_domain_state": descriptor.pixel_domain_state.value,
        "pinhole_projection_ready": descriptor.pinhole_projection_ready,
        "upstream_reference": {
            "note": reference.note,
            "revision": reference.revision,
            "sha256": reference.sha256,
            "source_id": reference.source_id,
            "uri": reference.uri,
        },
    }


def camera_distortion_provenance(
    descriptor: CameraDistortionDescriptor,
) -> ProvenanceRef:
    payload = canonical_json_bytes(_payload(descriptor))
    return ProvenanceRef(
        source_id=(
            f"{CAMERA_DISTORTION_PROVENANCE_PREFIX}{descriptor.observation_id}"
        ),
        uri=descriptor.upstream_reference.uri,
        revision=descriptor.upstream_reference.revision,
        sha256=hashlib.sha256(payload).hexdigest(),
        note=payload.decode("utf-8"),
    )


def _reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ContractValidationError(
                f"Camera-distortion sidecar repeats JSON member {key!r}"
            )
        result[key] = value
    return result


def _mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ContractValidationError(f"{label} must be a JSON object")
    return value


def camera_distortion_from_observation(
    observation: SensorObservation,
) -> CameraDistortionDescriptor:
    if observation.modality is not SensorModality.CAMERA:
        raise ContractValidationError(
            "Camera distortion was requested for a non-camera observation"
        )
    matches = tuple(
        reference
        for reference in observation.provenance
        if reference.source_id.startswith(CAMERA_DISTORTION_PROVENANCE_PREFIX)
    )
    if len(matches) != 1:
        raise ContractValidationError(
            "Camera observation requires exactly one authenticated distortion descriptor"
        )
    reference = matches[0]
    if reference.note is None:
        raise ContractValidationError("Camera-distortion sidecar payload is absent")
    try:
        value = json.loads(
            reference.note,
            object_pairs_hook=_reject_duplicates,
            parse_constant=lambda raw: (_ for _ in ()).throw(
                ContractValidationError(
                    f"Camera-distortion sidecar contains non-finite {raw}"
                )
            ),
        )
    except ContractValidationError:
        raise
    except (json.JSONDecodeError, TypeError, ValueError) as error:
        raise ContractValidationError(
            "Camera-distortion sidecar is not valid JSON"
        ) from error
    payload = _mapping(value, "Camera-distortion sidecar")
    canonical = canonical_json_bytes(payload)
    if canonical.decode("utf-8") != reference.note:
        raise ContractValidationError(
            "Camera-distortion sidecar is not canonical JSON"
        )
    if reference.sha256 != hashlib.sha256(canonical).hexdigest():
        raise ContractValidationError(
            "Camera-distortion digest does not authenticate its payload"
        )
    expected = {
        "$schema",
        "coefficient_names",
        "coefficients",
        "correction_applied_by_adapter",
        "descriptor_version",
        "distortion_model",
        "observation_id",
        "pixel_domain_state",
        "pinhole_projection_ready",
        "upstream_reference",
    }
    if set(payload) != expected:
        raise ContractValidationError(
            "Camera-distortion sidecar members differ from the frozen schema"
        )
    upstream = _mapping(payload["upstream_reference"], "upstream_reference")
    if set(upstream) != {"note", "revision", "sha256", "source_id", "uri"}:
        raise ContractValidationError(
            "Camera-distortion upstream-reference members are invalid"
        )
    if not isinstance(payload["correction_applied_by_adapter"], bool) or not isinstance(
        payload["pinhole_projection_ready"], bool
    ):
        raise ContractValidationError(
            "Camera-distortion boolean fields are not JSON booleans"
        )
    if not isinstance(payload["coefficients"], list) or not isinstance(
        payload["coefficient_names"], list
    ):
        raise ContractValidationError(
            "Camera-distortion coefficients/names must be JSON arrays"
        )
    if any(
        isinstance(value, bool) or not isinstance(value, (int, float))
        for value in payload["coefficients"]
    ) or any(not isinstance(value, str) for value in payload["coefficient_names"]):
        raise ContractValidationError(
            "Camera-distortion coefficient field encoding is invalid"
        )
    try:
        descriptor = CameraDistortionDescriptor(
            observation_id=str(payload["observation_id"]),
            distortion_model=CameraDistortionModel(str(payload["distortion_model"])),
            coefficients=tuple(float(value) for value in payload["coefficients"]),
            coefficient_names=tuple(str(value) for value in payload["coefficient_names"]),
            pixel_domain_state=CameraPixelDomainState(
                str(payload["pixel_domain_state"])
            ),
            correction_applied_by_adapter=payload[
                "correction_applied_by_adapter"
            ],
            upstream_reference=ProvenanceRef(
                source_id=str(upstream["source_id"]),
                uri=None if upstream["uri"] is None else str(upstream["uri"]),
                revision=(
                    None
                    if upstream["revision"] is None
                    else str(upstream["revision"])
                ),
                sha256=(
                    None if upstream["sha256"] is None else str(upstream["sha256"])
                ),
                note=None if upstream["note"] is None else str(upstream["note"]),
            ),
            descriptor_version=str(payload["descriptor_version"]),
            schema_id=str(payload["$schema"]),
        )
    except (TypeError, ValueError) as error:
        raise ContractValidationError(
            "Camera-distortion sidecar field encoding is invalid"
        ) from error
    expected_source_id = (
        f"{CAMERA_DISTORTION_PROVENANCE_PREFIX}{observation.observation_id}"
    )
    if descriptor.observation_id != observation.observation_id:
        raise ContractValidationError(
            "Camera-distortion descriptor is bound to another observation"
        )
    if reference.source_id != expected_source_id:
        raise ContractValidationError(
            "Camera-distortion provenance identity differs from the observation"
        )
    if payload["pinhole_projection_ready"] is not descriptor.pinhole_projection_ready:
        raise ContractValidationError(
            "Camera-distortion pinhole-readiness claim differs from its fields"
        )
    return descriptor


@dataclass(frozen=True, slots=True)
class _CameraDistortionPayloadBinding:
    """Minimal frozen observation surface used to re-authenticate packed evidence."""

    observation_id: str
    provenance: tuple[ProvenanceRef, ...]
    modality: SensorModality = SensorModality.CAMERA


def camera_distortion_from_canonical_payload(
    *,
    observation_id: str,
    sha256: str,
    canonical_payload_json: str,
) -> CameraDistortionDescriptor:
    """Re-authenticate retained canonical distortion evidence after packing."""

    reference = ProvenanceRef(
        source_id=f"{CAMERA_DISTORTION_PROVENANCE_PREFIX}{observation_id}",
        sha256=sha256,
        note=canonical_payload_json,
    )
    binding = _CameraDistortionPayloadBinding(
        observation_id=observation_id,
        provenance=(reference,),
    )
    return camera_distortion_from_observation(binding)  # type: ignore[arg-type]


__all__ = [
    "CAMERA_DISTORTION_DESCRIPTOR_VERSION",
    "CAMERA_DISTORTION_PROVENANCE_PREFIX",
    "CAMERA_DISTORTION_SCHEMA_ID",
    "CameraDistortionDescriptor",
    "CameraDistortionModel",
    "CameraPixelDomainState",
    "camera_distortion_from_canonical_payload",
    "camera_distortion_from_observation",
    "camera_distortion_provenance",
]
