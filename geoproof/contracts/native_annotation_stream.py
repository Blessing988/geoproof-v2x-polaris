"""Authenticated native annotation-stream sidecars for frozen scene payloads.

DAIR-family releases publish distinct side-local annotations for the image and
point-cloud capture times.  Dataset Contract v1.4.1 has one historical
``AgentFrame.local_objects`` target slot, so adding camera-time rows there would
silently duplicate or replace the LiDAR-time training targets.  This module
binds each selected sensor observation to its native annotation file, timestamp
and coordinate frame without changing the frozen payload dataclasses.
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
    GroundTruthState,
    ProvenanceRef,
    SensorModality,
    SensorObservation,
)
from geoproof.exceptions import ContractValidationError


NATIVE_ANNOTATION_STREAM_VERSION = "1.0.0"
NATIVE_ANNOTATION_STREAM_SCHEMA_ID = (
    "urn:geoproof-v2x:native-annotation-stream:1.0.0"
)
NATIVE_ANNOTATION_STREAM_PROVENANCE_PREFIX = (
    "geoproof.native_annotation_stream.v1:"
)


class NativeAnnotationTemporalBasis(str, Enum):
    IMAGE_CAPTURE = "image_capture_time"
    POINT_CLOUD_CAPTURE = "point_cloud_capture_time"


class NativeAnnotationUse(str, Enum):
    CAMERA_OVERLAY = "camera_time_overlay_and_camera_supervision"
    DEFAULT_MODEL_TARGET = "default_lidar_time_model_target_and_bev"


@dataclass(frozen=True, slots=True)
class NativeAnnotationStreamDescriptor:
    """One native annotation stream bound to one selected observation."""

    observation_id: str
    dataset_id: str
    source_agent_id: str
    source_sensor_id: str
    modality: SensorModality
    coordinate_frame_id: str
    annotation_timestamp_native: str | None
    annotation_timestamp_seconds: float | None
    temporal_basis: NativeAnnotationTemporalBasis
    intended_use: NativeAnnotationUse
    ground_truth_state: GroundTruthState
    label_data_ref: str | None
    label_sha256: str | None
    annotation_row_count: int | None
    upstream_reference: ProvenanceRef
    descriptor_version: str = NATIVE_ANNOTATION_STREAM_VERSION
    schema_id: str = NATIVE_ANNOTATION_STREAM_SCHEMA_ID

    def __post_init__(self) -> None:
        if self.descriptor_version != NATIVE_ANNOTATION_STREAM_VERSION:
            raise ContractValidationError(
                "Unsupported native-annotation-stream descriptor version"
            )
        if self.schema_id != NATIVE_ANNOTATION_STREAM_SCHEMA_ID:
            raise ContractValidationError(
                "Native-annotation-stream schema ID is invalid"
            )
        identities = (
            self.observation_id,
            self.dataset_id,
            self.source_agent_id,
            self.source_sensor_id,
            self.coordinate_frame_id,
        )
        if any(not isinstance(value, str) or not value for value in identities):
            raise ContractValidationError(
                "Native annotation stream identities and coordinate frame are required"
            )
        if (
            self.annotation_timestamp_native is not None
            and (
                not isinstance(self.annotation_timestamp_native, str)
                or not self.annotation_timestamp_native
            )
        ):
            raise ContractValidationError(
                "Native annotation timestamp identity must be a non-empty string"
            )
        if self.annotation_timestamp_seconds is not None and not math.isfinite(
            self.annotation_timestamp_seconds
        ):
            raise ContractValidationError(
                "Native annotation timestamp must be finite"
            )
        available = self.ground_truth_state is GroundTruthState.AVAILABLE
        payload_presence = (
            self.label_data_ref is not None,
            self.label_sha256 is not None,
            self.annotation_row_count is not None,
        )
        if any(payload_presence) and not all(payload_presence):
            raise ContractValidationError(
                "Native annotation label reference, digest, and row count must be "
                "present or absent together"
            )
        payload_fields_present = all(payload_presence)
        if available != payload_fields_present:
            raise ContractValidationError(
                "Available native annotation streams require an authenticated label "
                "reference and unavailable streams must not fabricate one"
            )
        if available:
            assert self.label_data_ref is not None
            assert self.label_sha256 is not None
            assert self.annotation_row_count is not None
            if not self.label_data_ref or self.annotation_row_count < 0:
                raise ContractValidationError(
                    "Native annotation label reference/count is invalid"
                )
            if (
                len(self.label_sha256) != 64
                or any(character not in "0123456789abcdef" for character in self.label_sha256)
            ):
                raise ContractValidationError(
                    "Native annotation label digest is not canonical SHA-256"
                )
            if self.upstream_reference.uri != self.label_data_ref:
                raise ContractValidationError(
                    "Native annotation label URI differs from its upstream reference"
                )
            if self.upstream_reference.sha256 != self.label_sha256:
                raise ContractValidationError(
                    "Native annotation label digest differs from its upstream reference"
                )
        if self.modality is SensorModality.CAMERA:
            expected_temporal_basis = NativeAnnotationTemporalBasis.IMAGE_CAPTURE
            expected_use = NativeAnnotationUse.CAMERA_OVERLAY
        elif self.modality is SensorModality.LIDAR:
            expected_temporal_basis = NativeAnnotationTemporalBasis.POINT_CLOUD_CAPTURE
            expected_use = NativeAnnotationUse.DEFAULT_MODEL_TARGET
        else:
            raise ContractValidationError(
                "Native annotation streams are supported only for camera and LiDAR"
            )
        if (
            self.temporal_basis is not expected_temporal_basis
            or self.intended_use is not expected_use
        ):
            raise ContractValidationError(
                "Native annotation temporal basis/use differs from its modality"
            )


def _provenance_payload(
    descriptor: NativeAnnotationStreamDescriptor,
) -> dict[str, Any]:
    reference = descriptor.upstream_reference
    return {
        "$schema": descriptor.schema_id,
        "annotation_row_count": descriptor.annotation_row_count,
        "annotation_timestamp_native": descriptor.annotation_timestamp_native,
        "annotation_timestamp_seconds": descriptor.annotation_timestamp_seconds,
        "coordinate_frame_id": descriptor.coordinate_frame_id,
        "dataset_id": descriptor.dataset_id,
        "descriptor_version": descriptor.descriptor_version,
        "ground_truth_state": descriptor.ground_truth_state.value,
        "intended_use": descriptor.intended_use.value,
        "label_data_ref": descriptor.label_data_ref,
        "label_sha256": descriptor.label_sha256,
        "modality": descriptor.modality.value,
        "observation_id": descriptor.observation_id,
        "source_agent_id": descriptor.source_agent_id,
        "source_sensor_id": descriptor.source_sensor_id,
        "temporal_basis": descriptor.temporal_basis.value,
        "upstream_reference": {
            "note": reference.note,
            "revision": reference.revision,
            "sha256": reference.sha256,
            "source_id": reference.source_id,
            "uri": reference.uri,
        },
    }


def native_annotation_stream_provenance(
    descriptor: NativeAnnotationStreamDescriptor,
) -> ProvenanceRef:
    payload = canonical_json_bytes(_provenance_payload(descriptor))
    return ProvenanceRef(
        source_id=(
            f"{NATIVE_ANNOTATION_STREAM_PROVENANCE_PREFIX}"
            f"{descriptor.observation_id}"
        ),
        uri=descriptor.upstream_reference.uri,
        revision=descriptor.upstream_reference.revision,
        sha256=hashlib.sha256(payload).hexdigest(),
        note=payload.decode("utf-8"),
    )


def _reject_duplicate_members(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ContractValidationError(
                f"Native-annotation-stream sidecar repeats JSON member {key!r}"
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
) -> NativeAnnotationStreamDescriptor:
    if reference.note is None:
        raise ContractValidationError(
            "Native-annotation-stream sidecar payload is absent"
        )
    try:
        value = json.loads(
            reference.note,
            object_pairs_hook=_reject_duplicate_members,
            parse_constant=lambda raw: (_ for _ in ()).throw(
                ContractValidationError(
                    f"Native-annotation-stream sidecar contains non-finite {raw}"
                )
            ),
        )
    except ContractValidationError:
        raise
    except (json.JSONDecodeError, TypeError, ValueError) as error:
        raise ContractValidationError(
            "Native-annotation-stream sidecar is not valid JSON"
        ) from error
    payload = _mapping(value, "Native-annotation-stream sidecar")
    canonical = canonical_json_bytes(payload)
    if canonical.decode("utf-8") != reference.note:
        raise ContractValidationError(
            "Native-annotation-stream sidecar is not canonical JSON"
        )
    if reference.sha256 != hashlib.sha256(canonical).hexdigest():
        raise ContractValidationError(
            "Native-annotation-stream digest does not authenticate its payload"
        )
    expected = {
        "$schema",
        "annotation_row_count",
        "annotation_timestamp_native",
        "annotation_timestamp_seconds",
        "coordinate_frame_id",
        "dataset_id",
        "descriptor_version",
        "ground_truth_state",
        "intended_use",
        "label_data_ref",
        "label_sha256",
        "modality",
        "observation_id",
        "source_agent_id",
        "source_sensor_id",
        "temporal_basis",
        "upstream_reference",
    }
    if set(payload) != expected:
        raise ContractValidationError(
            "Native-annotation-stream members differ from the frozen schema"
        )
    upstream = _mapping(payload["upstream_reference"], "upstream_reference")
    if set(upstream) != {"note", "revision", "sha256", "source_id", "uri"}:
        raise ContractValidationError(
            "Native-annotation-stream upstream-reference members are invalid"
        )
    required_strings = (
        "$schema",
        "coordinate_frame_id",
        "dataset_id",
        "descriptor_version",
        "ground_truth_state",
        "intended_use",
        "modality",
        "observation_id",
        "source_agent_id",
        "source_sensor_id",
        "temporal_basis",
    )
    if any(
        not isinstance(payload[key], str) or not payload[key]
        for key in required_strings
    ):
        raise ContractValidationError(
            "Native-annotation-stream required string fields are invalid"
        )
    optional_strings = (
        "annotation_timestamp_native",
        "label_data_ref",
        "label_sha256",
    )
    if any(
        payload[key] is not None and not isinstance(payload[key], str)
        for key in optional_strings
    ):
        raise ContractValidationError(
            "Native-annotation-stream optional string fields are invalid"
        )
    if not isinstance(upstream["source_id"], str) or not upstream["source_id"]:
        raise ContractValidationError(
            "Native-annotation-stream upstream source identity is invalid"
        )
    if any(
        upstream[key] is not None and not isinstance(upstream[key], str)
        for key in ("note", "revision", "sha256", "uri")
    ):
        raise ContractValidationError(
            "Native-annotation-stream upstream optional fields are invalid"
        )
    raw_timestamp = payload["annotation_timestamp_seconds"]
    if raw_timestamp is not None and (
        isinstance(raw_timestamp, bool)
        or not isinstance(raw_timestamp, (int, float))
    ):
        raise ContractValidationError(
            "Native-annotation-stream timestamp is not a JSON number"
        )
    raw_count = payload["annotation_row_count"]
    if raw_count is not None and (
        isinstance(raw_count, bool) or not isinstance(raw_count, int)
    ):
        raise ContractValidationError(
            "Native-annotation-stream row count is not a JSON integer"
        )
    try:
        descriptor = NativeAnnotationStreamDescriptor(
            observation_id=str(payload["observation_id"]),
            dataset_id=str(payload["dataset_id"]),
            source_agent_id=str(payload["source_agent_id"]),
            source_sensor_id=str(payload["source_sensor_id"]),
            modality=SensorModality(str(payload["modality"])),
            coordinate_frame_id=str(payload["coordinate_frame_id"]),
            annotation_timestamp_native=(
                None
                if payload["annotation_timestamp_native"] is None
                else str(payload["annotation_timestamp_native"])
            ),
            annotation_timestamp_seconds=(
                None
                if payload["annotation_timestamp_seconds"] is None
                else float(raw_timestamp)
            ),
            temporal_basis=NativeAnnotationTemporalBasis(
                str(payload["temporal_basis"])
            ),
            intended_use=NativeAnnotationUse(str(payload["intended_use"])),
            ground_truth_state=GroundTruthState(
                str(payload["ground_truth_state"])
            ),
            label_data_ref=(
                None
                if payload["label_data_ref"] is None
                else str(payload["label_data_ref"])
            ),
            label_sha256=(
                None
                if payload["label_sha256"] is None
                else str(payload["label_sha256"])
            ),
            annotation_row_count=(
                None
                if payload["annotation_row_count"] is None
                else raw_count
            ),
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
            "Native-annotation-stream sidecar field encoding is invalid"
        ) from error
    expected_source_id = (
        f"{NATIVE_ANNOTATION_STREAM_PROVENANCE_PREFIX}{observation.observation_id}"
    )
    if descriptor.observation_id != observation.observation_id:
        raise ContractValidationError(
            "Native annotation stream is bound to a different observation"
        )
    if descriptor.source_agent_id != observation.agent_id:
        raise ContractValidationError(
            "Native annotation stream is bound to a different agent"
        )
    if descriptor.source_sensor_id != observation.sensor_id:
        raise ContractValidationError(
            "Native annotation stream is bound to a different sensor"
        )
    if descriptor.modality is not observation.modality:
        raise ContractValidationError(
            "Native annotation stream modality differs from the observation"
        )
    if descriptor.annotation_timestamp_seconds != (
        observation.synchronization.annotation_timestamp
    ):
        raise ContractValidationError(
            "Native annotation timestamp differs from the observation binding"
        )
    if reference.source_id != expected_source_id:
        raise ContractValidationError(
            "Native-annotation-stream provenance identity differs from the observation"
        )
    return descriptor


def native_annotation_stream_from_observation(
    observation: SensorObservation,
) -> NativeAnnotationStreamDescriptor:
    """Return exactly one authenticated stream descriptor or fail closed."""

    matches = tuple(
        reference
        for reference in observation.provenance
        if reference.source_id.startswith(
            NATIVE_ANNOTATION_STREAM_PROVENANCE_PREFIX
        )
    )
    if len(matches) != 1:
        raise ContractValidationError(
            "DAIR-family observation requires exactly one authenticated native "
            "annotation-stream descriptor"
        )
    return _parse_descriptor(matches[0], observation=observation)


__all__ = [
    "NATIVE_ANNOTATION_STREAM_PROVENANCE_PREFIX",
    "NATIVE_ANNOTATION_STREAM_SCHEMA_ID",
    "NATIVE_ANNOTATION_STREAM_VERSION",
    "NativeAnnotationStreamDescriptor",
    "NativeAnnotationTemporalBasis",
    "NativeAnnotationUse",
    "native_annotation_stream_from_observation",
    "native_annotation_stream_provenance",
]
