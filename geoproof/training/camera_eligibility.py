"""Versioned camera-input eligibility after the cross-dataset geometry audit.

The canonical adapters continue to expose every released sensor.  This module
creates an explicit *training view* of a cooperative window: cameras accepted
by the policy remain present, unresolved cameras are removed without touching
LiDAR observations, and the derived sample identity binds the policy-specific
preprocessing ID.  The frozen M2E/Model-Input 1.0.x boundary does not use this
module.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path
from types import MappingProxyType
from typing import Iterable, Mapping, Sequence

import numpy as np

from geoproof.adapters.tumtraf_v2x import tumtraf_r4_diagnostic_projection
from geoproof.contracts.camera_distortion import (
    CAMERA_DISTORTION_PROVENANCE_PREFIX,
    CameraDistortionModel,
    CameraPixelDomainState,
    camera_distortion_from_observation,
    camera_distortion_provenance,
)
from geoproof.contracts.camera_geometry import CAMERA_GEOMETRY_PROVENANCE_PREFIX
from geoproof.contracts.camera_readiness import (
    camera_projection_descriptors_from_observation,
    camera_projection_readiness_from_observation,
)
from geoproof.contracts.serialization import canonical_json_bytes
from geoproof.contracts.v1_5 import CalibrationDescriptor, SensorModality
from geoproof.exceptions import ContractValidationError
from geoproof.geometry.se3 import as_transform, invert_transform
from geoproof.model_input.identity import cooperative_sample_uid
from geoproof.model_input.types import (
    CameraPreprocessingPolicy,
    CooperativeWindow,
    MODEL_INPUT_VERSION_V1_1_0,
    ModelInputConfig,
)


CAMERA_TRAINING_ELIGIBILITY_VERSION = "0.1.0"
CAMERA_TRAINING_ELIGIBILITY_POLICY_ID = (
    "geoproof-camera-training-eligibility-v0.1"
)
CAMERA_TRAINING_ELIGIBILITY_CANONICAL_JSON_SHA256 = (
    "724b4bc017a5aab02cd09045a4cea6debfaa3b110410e5351ce21b1b30b2b6bb"
)
CAMERA_TRAINING_PREPROCESSING_POLICY_ID = (
    "geoproof-camera-rgb-letterbox-v1+camera-eligibility-v0.1"
)

_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CAMERA_TRAINING_ELIGIBILITY_PATH = (
    _ROOT / "configs/training/geoproof_camera_training_eligibility_v0_1.yaml"
)
_ACTIONS = {
    "include_pinhole_ready",
    "include_qa_accepted_dair_full_subset",
    "include_qa_accepted_se3_subset",
    "include_qa_accepted_tumtraf_direct_p_subset",
    "exclude_camera_preserve_lidar",
    "exclude_component",
    "require_no_camera",
    "not_applicable",
}
_EXPECTED_COMPONENT_IDS = (
    "v2xset_multimodal_train",
    "opv2v_multimodal_train",
    "v2v4real_lidar_train",
    "v2x_real_vc_train",
    "v2x_real_ic_train",
    "v2x_real_v2v_train",
    "v2x_real_i2i_train",
    "dair_c_lidar_train",
    "dair_c_camera_train",
    "dair_c_multimodal_train",
    "dair_i_multimodal_train",
    "dair_v_multimodal_train",
    "spd_multimodal_train",
    "tumtraf_multimodal_train",
    "tfd_cooperative_train",
    "tfd_single_infrastructure_train",
    "tfd_single_vehicle_train",
)
_COMPONENT_FIELDS = {
    "component_id",
    "camera_action",
    "component_training_eligible",
    "required_lidar_for_training",
    "disabled_objectives",
    "explicitly_unavailable_camera_sensor_ids",
    "reason",
}
_EXPECTED_QA_EVIDENCE = MappingProxyType(
    {
        "aurora_job_id": (
            "8766615.aurora-pbs-0001.hostmgmt.cm.aurora.alcf.anl.gov"
        ),
        "source_git_commit": (
            "b1c9cb6f46d34d59a16a99fee0cdc9d28c517aad"
        ),
        "closure_raw_sha256": (
            "b2eeef402dfbc6f5d94e38da2710794a60b6d851019392556c2d9b382568df47"
        ),
        "closure_semantic_sha256": (
            "453a02f565c5da81f6aa3961b86dd663970d4b3d5ac5ab7779a3c183e9f156fd"
        ),
        "component_count": 17,
        "physical_sample_count": 112,
        "trajectory_sample_count": 24,
        "referenced_artifact_count": 1128,
        "formal_physical_review_row_count": 1104,
        "formal_physical_review_unreviewed_count": 1104,
        "formal_review_disposition": (
            "pending_per_artifact_signoff; representative owner inspection "
            "is not promoted to exhaustive formal review"
        ),
    }
)


@dataclass(frozen=True, slots=True)
class CameraTrainingComponentPolicy:
    component_id: str
    camera_action: str
    component_training_eligible: bool
    required_lidar_for_training: bool
    disabled_objectives: tuple[str, ...]
    explicitly_unavailable_camera_sensor_ids: tuple[str, ...]
    reason: str


@dataclass(frozen=True, slots=True)
class CameraTrainingEligibilityPolicy:
    policy_version: str
    policy_id: str
    model_input_interface_version: str
    preprocessing_policy_id: str
    canonical_json_sha256: str
    qa_evidence: Mapping[str, object]
    components: tuple[CameraTrainingComponentPolicy, ...]

    @property
    def by_component_id(self) -> Mapping[str, CameraTrainingComponentPolicy]:
        return MappingProxyType(
            {component.component_id: component for component in self.components}
        )


@dataclass(frozen=True, slots=True)
class CameraTrainingMaterialization:
    component_id: str
    windows: tuple[CooperativeWindow, ...]
    included_observation_ids: tuple[str, ...]
    excluded_observation_ids: tuple[str, ...]
    excluded_derived_observation_ids: tuple[str, ...]
    decisions: tuple[Mapping[str, object], ...]
    policy_sha256: str

    def evidence_payload(self) -> dict[str, object]:
        decisions = [dict(item) for item in self.decisions]
        return {
            "camera_training_eligibility_policy_id": (
                CAMERA_TRAINING_ELIGIBILITY_POLICY_ID
            ),
            "camera_training_eligibility_policy_sha256": self.policy_sha256,
            "camera_training_preprocessing_policy_id": (
                CAMERA_TRAINING_PREPROCESSING_POLICY_ID
            ),
            "camera_training_included_observation_count": len(
                self.included_observation_ids
            ),
            "camera_training_excluded_observation_count": len(
                self.excluded_observation_ids
            ),
            "camera_training_included_observation_ids": list(
                self.included_observation_ids
            ),
            "camera_training_excluded_observation_ids": list(
                self.excluded_observation_ids
            ),
            "camera_training_excluded_derived_observation_count": len(
                self.excluded_derived_observation_ids
            ),
            "camera_training_excluded_derived_observation_ids": list(
                self.excluded_derived_observation_ids
            ),
            "camera_training_decisions": decisions,
            "camera_training_decisions_canonical_sha256": hashlib.sha256(
                canonical_json_bytes(decisions)
            ).hexdigest(),
        }


def _require_string_list(value: object, label: str) -> tuple[str, ...]:
    if (
        not isinstance(value, list)
        or any(not isinstance(item, str) or not item for item in value)
        or len(value) != len(set(value))
    ):
        raise ContractValidationError(f"{label} must be a unique string list")
    return tuple(value)


def _reject_duplicate_json_members(
    pairs: list[tuple[str, object]],
) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ContractValidationError(
                f"Camera-training eligibility policy repeats {key!r}"
            )
        result[key] = value
    return result


def load_camera_training_eligibility_policy(
    path: str | Path = DEFAULT_CAMERA_TRAINING_ELIGIBILITY_PATH,
) -> CameraTrainingEligibilityPolicy:
    source = Path(path)
    try:
        payload = json.loads(
            source.read_text(encoding="utf-8"),
            object_pairs_hook=_reject_duplicate_json_members,
            parse_constant=lambda value: (_ for _ in ()).throw(
                ContractValidationError(
                    f"Camera-training eligibility policy contains {value}"
                )
            ),
        )
    except ContractValidationError:
        raise
    except (OSError, json.JSONDecodeError, TypeError, ValueError) as error:
        raise ContractValidationError(
            f"Camera-training eligibility policy is unreadable: {source}"
        ) from error
    if not isinstance(payload, dict) or set(payload) != {
        "policy_version",
        "policy_id",
        "model_input_interface_version",
        "preprocessing_policy_id",
        "default_action",
        "qa_evidence",
        "components",
    }:
        raise ContractValidationError(
            "Camera-training eligibility policy has an unexpected field set"
        )
    if (
        payload["policy_version"] != CAMERA_TRAINING_ELIGIBILITY_VERSION
        or payload["policy_id"] != CAMERA_TRAINING_ELIGIBILITY_POLICY_ID
        or payload["model_input_interface_version"]
        != MODEL_INPUT_VERSION_V1_1_0
        or payload["preprocessing_policy_id"]
        != CAMERA_TRAINING_PREPROCESSING_POLICY_ID
        or payload["default_action"] != "reject_unlisted_component"
    ):
        raise ContractValidationError(
            "Camera-training eligibility policy identity changed"
        )
    qa_evidence = payload["qa_evidence"]
    if (
        not isinstance(qa_evidence, Mapping)
        or dict(qa_evidence) != dict(_EXPECTED_QA_EVIDENCE)
    ):
        raise ContractValidationError(
            "Camera-training eligibility QA evidence changed"
        )
    entries = payload["components"]
    if not isinstance(entries, list) or not entries:
        raise ContractValidationError(
            "Camera-training eligibility policy has no components"
        )
    components: list[CameraTrainingComponentPolicy] = []
    for raw in entries:
        if not isinstance(raw, dict) or set(raw) != _COMPONENT_FIELDS:
            raise ContractValidationError(
                "Camera-training component policy has an unexpected field set"
            )
        component_id = raw["component_id"]
        action = raw["camera_action"]
        reason = raw["reason"]
        if (
            not isinstance(component_id, str)
            or not component_id
            or action not in _ACTIONS
            or not isinstance(reason, str)
            or not reason
            or not isinstance(raw["component_training_eligible"], bool)
            or not isinstance(raw["required_lidar_for_training"], bool)
        ):
            raise ContractValidationError(
                "Camera-training component policy is malformed"
            )
        disabled = _require_string_list(
            raw["disabled_objectives"], "Disabled objectives"
        )
        unavailable = _require_string_list(
            raw["explicitly_unavailable_camera_sensor_ids"],
            "Explicitly unavailable camera sensor IDs",
        )
        eligible = bool(raw["component_training_eligible"])
        required_lidar = bool(raw["required_lidar_for_training"])
        if action == "exclude_component" and eligible:
            raise ContractValidationError(
                "Excluded camera component cannot be training eligible"
            )
        if action == "exclude_camera_preserve_lidar" and (
            not eligible or not required_lidar
        ):
            raise ContractValidationError(
                "Camera exclusion must preserve an explicitly required LiDAR route"
            )
        if action in {
            "include_pinhole_ready",
            "include_qa_accepted_dair_full_subset",
            "include_qa_accepted_se3_subset",
            "include_qa_accepted_tumtraf_direct_p_subset",
        } and not eligible:
            raise ContractValidationError(
                "Accepted camera component must be training eligible"
            )
        components.append(
            CameraTrainingComponentPolicy(
                component_id=component_id,
                camera_action=action,
                component_training_eligible=eligible,
                required_lidar_for_training=required_lidar,
                disabled_objectives=disabled,
                explicitly_unavailable_camera_sensor_ids=unavailable,
                reason=reason,
            )
        )
    identities = tuple(item.component_id for item in components)
    if identities != _EXPECTED_COMPONENT_IDS:
        raise ContractValidationError(
            "Camera-training policy component order differs from the frozen matrix"
        )
    canonical_sha256 = hashlib.sha256(canonical_json_bytes(payload)).hexdigest()
    if canonical_sha256 != CAMERA_TRAINING_ELIGIBILITY_CANONICAL_JSON_SHA256:
        raise ContractValidationError(
            "Camera-training eligibility policy canonical digest changed"
        )
    return CameraTrainingEligibilityPolicy(
        policy_version=str(payload["policy_version"]),
        policy_id=str(payload["policy_id"]),
        model_input_interface_version=str(payload["model_input_interface_version"]),
        preprocessing_policy_id=str(payload["preprocessing_policy_id"]),
        canonical_json_sha256=canonical_sha256,
        qa_evidence=MappingProxyType(dict(qa_evidence)),
        components=tuple(components),
    )


def camera_training_model_input_config() -> ModelInputConfig:
    """Return the exact active config bound to the camera-eligibility view."""

    return ModelInputConfig(
        interface_version=MODEL_INPUT_VERSION_V1_1_0,
        camera_preprocessing=CameraPreprocessingPolicy(
            policy_id=CAMERA_TRAINING_PREPROCESSING_POLICY_ID
        ),
    )


def camera_training_eligible_component_ids(
    path: str | Path = DEFAULT_CAMERA_TRAINING_ELIGIBILITY_PATH,
) -> tuple[str, ...]:
    policy = load_camera_training_eligibility_policy(path)
    return tuple(
        component.component_id
        for component in policy.components
        if component.component_training_eligible
    )


def _provenance_digest(observation: object, prefix: str) -> str:
    matches = tuple(
        reference
        for reference in observation.provenance
        if reference.source_id.startswith(prefix)
    )
    if len(matches) != 1 or matches[0].sha256 is None:
        raise ContractValidationError(
            "Camera sidecar provenance is missing its unique digest"
        )
    return matches[0].sha256


def _camera_decision(
    observation: object,
    component: CameraTrainingComponentPolicy,
    *,
    agent_pose_frame_id: str | None = None,
) -> dict[str, object]:
    observation_id = str(observation.observation_id)
    sensor_id = str(observation.sensor_id)
    if component.camera_action == "include_pinhole_ready":
        readiness = camera_projection_readiness_from_observation(observation)
        return {
            "observation_id": observation_id,
            "sensor_id": sensor_id,
            "action": "included",
            "reason": component.reason,
            "pinhole_projection_ready": True,
            "camera_geometry_sha256": readiness.geometry.provenance.sha256,
            "camera_distortion_sha256": (
                readiness.distortion_provenance.sha256
            ),
        }
    if component.camera_action in {
        "include_qa_accepted_dair_full_subset",
        "include_qa_accepted_se3_subset",
    }:
        descriptors = camera_projection_descriptors_from_observation(observation)
        distortion = descriptors.distortion
        if (
            distortion.distortion_model
            is not CameraDistortionModel.OPENCV_BROWN_CONRADY_5
            or distortion.pixel_domain_state is not CameraPixelDomainState.UNKNOWN
            or distortion.correction_applied_by_adapter
        ):
            raise ContractValidationError(
                "QA-accepted camera no longer has the reviewed released-pixel surface"
            )
        if getattr(observation, "extrinsic_sensor_to_agent", None) is None:
            if component.camera_action == "include_qa_accepted_dair_full_subset":
                projection, source_reference = (
                    _dair_family_direct_projection_matrix(observation)
                )
                intrinsic, camera_to_agent, reconstruction_error = (
                    _decompose_projective_camera_matrix(
                        projection,
                        label="DAIR-family direct projection",
                    )
                )
                accepted = replace(
                    distortion,
                    pixel_domain_state=CameraPixelDomainState.RECTIFIED_PINHOLE,
                )
                accepted_provenance = camera_distortion_provenance(accepted)
                return {
                    "observation_id": observation_id,
                    "sensor_id": sensor_id,
                    "action": "included_qa_accepted_dair_direct_p",
                    "reason": component.reason,
                    "pinhole_projection_ready": True,
                    "camera_geometry_sha256": (
                        descriptors.geometry.provenance.sha256
                    ),
                    "source_camera_distortion_sha256": (
                        descriptors.distortion_provenance.sha256
                    ),
                    "camera_distortion_sha256": accepted_provenance.sha256,
                    "direct_projection_source_sha256": source_reference.sha256,
                    "direct_projection_sha256": hashlib.sha256(
                        canonical_json_bytes(
                            tuple(
                                tuple(float(value) for value in row)
                                for row in projection
                            )
                        )
                    ).hexdigest(),
                    "derived_intrinsic_sha256": hashlib.sha256(
                        canonical_json_bytes(intrinsic)
                    ).hexdigest(),
                    "derived_camera_to_agent_sha256": hashlib.sha256(
                        canonical_json_bytes(camera_to_agent)
                    ).hexdigest(),
                    "projection_reconstruction_max_abs": reconstruction_error,
                }
            return {
                "observation_id": observation_id,
                "sensor_id": sensor_id,
                "action": "excluded_non_se3_direct_projection",
                "reason": component.reason,
                "pinhole_projection_ready": False,
                "camera_geometry_sha256": descriptors.geometry.provenance.sha256,
                "camera_distortion_sha256": (
                    descriptors.distortion_provenance.sha256
                ),
            }
        accepted = replace(
            distortion,
            pixel_domain_state=CameraPixelDomainState.RECTIFIED_PINHOLE,
        )
        accepted_provenance = camera_distortion_provenance(accepted)
        return {
            "observation_id": observation_id,
            "sensor_id": sensor_id,
            "action": "included_qa_accepted_rectified_pinhole",
            "reason": component.reason,
            "pinhole_projection_ready": True,
            "camera_geometry_sha256": descriptors.geometry.provenance.sha256,
            "source_camera_distortion_sha256": (
                descriptors.distortion_provenance.sha256
            ),
            "camera_distortion_sha256": accepted_provenance.sha256,
        }
    if component.camera_action == "include_qa_accepted_tumtraf_direct_p_subset":
        projection = tumtraf_r4_diagnostic_projection(sensor_id)
        if projection is None:
            if sensor_id not in component.explicitly_unavailable_camera_sensor_ids:
                raise ContractValidationError(
                    "TUMTraf camera has no direct-P projection but is not explicitly unavailable"
                )
            geometry_matches = tuple(
                reference
                for reference in observation.provenance
                if reference.source_id.startswith(CAMERA_GEOMETRY_PROVENANCE_PREFIX)
            )
            if geometry_matches:
                raise ContractValidationError(
                    "Unavailable TUMTraf camera unexpectedly gained geometry evidence"
                )
            return {
                "observation_id": observation_id,
                "sensor_id": sensor_id,
                "action": "excluded_missing_calibration",
                "reason": component.reason,
                "pinhole_projection_ready": False,
                "camera_geometry_sha256": None,
                "camera_distortion_sha256": _provenance_digest(
                    observation, CAMERA_DISTORTION_PROVENANCE_PREFIX
                ),
            }
        if agent_pose_frame_id != projection.source_frame:
            raise ContractValidationError(
                "TUMTraf direct-P source frame differs from the owning agent pose frame"
            )
        if getattr(observation, "extrinsic_sensor_to_agent", None) is not None:
            raise ContractValidationError(
                "Canonical TUMTraf camera unexpectedly gained an accepted SE(3) extrinsic"
            )
        descriptors = camera_projection_descriptors_from_observation(observation)
        distortion = descriptors.distortion
        if (
            distortion.distortion_model
            is not CameraDistortionModel.OPENCV_BROWN_CONRADY_5
            or distortion.pixel_domain_state is not CameraPixelDomainState.UNKNOWN
            or distortion.correction_applied_by_adapter
        ):
            raise ContractValidationError(
                "TUMTraf direct-P camera no longer has the reviewed released-pixel surface"
            )
        intrinsic, camera_to_agent, reconstruction_error = (
            _decompose_tumtraf_direct_projection(sensor_id)
        )
        accepted = replace(
            distortion,
            pixel_domain_state=CameraPixelDomainState.RECTIFIED_PINHOLE,
        )
        accepted_provenance = camera_distortion_provenance(accepted)
        return {
            "observation_id": observation_id,
            "sensor_id": sensor_id,
            "action": "included_qa_accepted_tumtraf_direct_p",
            "reason": component.reason,
            "pinhole_projection_ready": True,
            "camera_geometry_sha256": descriptors.geometry.provenance.sha256,
            "source_camera_distortion_sha256": (
                descriptors.distortion_provenance.sha256
            ),
            "camera_distortion_sha256": accepted_provenance.sha256,
            "direct_projection_sha256": hashlib.sha256(
                canonical_json_bytes(projection.matrix_3x4)
            ).hexdigest(),
            "derived_intrinsic_sha256": hashlib.sha256(
                canonical_json_bytes(intrinsic)
            ).hexdigest(),
            "derived_camera_to_agent_sha256": hashlib.sha256(
                canonical_json_bytes(camera_to_agent)
            ).hexdigest(),
            "projection_reconstruction_max_abs": reconstruction_error,
        }
    if component.camera_action != "exclude_camera_preserve_lidar":
        raise ContractValidationError(
            "Camera observation appeared in a component that forbids cameras"
        )
    if sensor_id in component.explicitly_unavailable_camera_sensor_ids:
        geometry_matches = tuple(
            reference
            for reference in observation.provenance
            if reference.source_id.startswith(CAMERA_GEOMETRY_PROVENANCE_PREFIX)
        )
        if geometry_matches:
            raise ContractValidationError(
                "Explicitly unavailable camera unexpectedly gained geometry evidence"
            )
        distortion = camera_distortion_from_observation(observation)
        return {
            "observation_id": observation_id,
            "sensor_id": sensor_id,
            "action": "excluded_missing_calibration",
            "reason": component.reason,
            "pinhole_projection_ready": bool(
                distortion.pinhole_projection_ready
            ),
            "camera_geometry_sha256": None,
            "camera_distortion_sha256": _provenance_digest(
                observation, CAMERA_DISTORTION_PROVENANCE_PREFIX
            ),
        }
    descriptors = camera_projection_descriptors_from_observation(observation)
    return {
        "observation_id": observation_id,
        "sensor_id": sensor_id,
        "action": "excluded_unresolved_calibration",
        "reason": component.reason,
        "pinhole_projection_ready": bool(
            descriptors.distortion.pinhole_projection_ready
        ),
        "camera_geometry_sha256": descriptors.geometry.provenance.sha256,
        "camera_distortion_sha256": (
            descriptors.distortion_provenance.sha256
        ),
    }


def _qa_accepted_camera_observation(observation: object) -> object:
    """Materialize the reviewed released-JPEG pinhole interpretation.

    The canonical adapter remains conservative (UNKNOWN).  Only this
    policy-bound training view changes the pixel-domain disposition, and the
    resulting sidecar digest is committed by the Model-Input 1.1 sample UID.
    """

    original = camera_distortion_from_observation(observation)
    if (
        original.distortion_model
        is not CameraDistortionModel.OPENCV_BROWN_CONRADY_5
        or original.pixel_domain_state is not CameraPixelDomainState.UNKNOWN
        or original.correction_applied_by_adapter
    ):
        raise ContractValidationError(
            "QA-accepted camera source distortion evidence changed"
        )
    accepted = replace(
        original,
        pixel_domain_state=CameraPixelDomainState.RECTIFIED_PINHOLE,
    )
    accepted_reference = camera_distortion_provenance(accepted)
    provenance = tuple(
        accepted_reference
        if reference.source_id.startswith(CAMERA_DISTORTION_PROVENANCE_PREFIX)
        else reference
        for reference in observation.provenance
    )
    if sum(
        reference.source_id.startswith(CAMERA_DISTORTION_PROVENANCE_PREFIX)
        for reference in provenance
    ) != 1:
        raise ContractValidationError(
            "QA-accepted camera requires one distortion sidecar"
        )
    replacement_fields: dict[str, object] = {"provenance": provenance}
    descriptor = getattr(observation, "descriptor", None)
    if descriptor is not None and hasattr(descriptor, "metadata_mask"):
        metadata_mask = dict(descriptor.metadata_mask)
        metadata_mask["camera_pixel_domain_rectification_state_known"] = True
        replacement_fields["descriptor"] = replace(
            descriptor, metadata_mask=metadata_mask
        )
    try:
        transformed = replace(observation, **replacement_fields)
    except TypeError as error:
        raise ContractValidationError(
            "QA-accepted camera requires an immutable dataclass observation"
        ) from error
    readiness = camera_projection_readiness_from_observation(transformed)
    if readiness.distortion_provenance.sha256 != accepted_reference.sha256:
        raise ContractValidationError(
            "QA-accepted camera sidecar digest changed during materialization"
        )
    return transformed


def _rq_decomposition(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return upper-triangular K and orthogonal R for a nonsingular 3x3 matrix."""

    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ContractValidationError("Direct-P camera matrix must have a finite 3x3 block")
    q_value, r_value = np.linalg.qr(np.flipud(matrix).T)
    intrinsic = np.fliplr(np.flipud(r_value.T))
    rotation = np.flipud(q_value.T)
    signs = np.where(np.diag(intrinsic) < 0.0, -1.0, 1.0)
    sign_matrix = np.diag(signs)
    intrinsic = intrinsic @ sign_matrix
    rotation = sign_matrix @ rotation
    if np.linalg.det(rotation) < 0.0:
        intrinsic = -intrinsic
        rotation = -rotation
    return intrinsic, rotation


def _decompose_projective_camera_matrix(
    projection: np.ndarray, *, label: str
) -> tuple[
    tuple[tuple[float, float, float], ...],
    tuple[tuple[float, float, float, float], ...],
    float,
]:
    """Factor finite full-rank P into normalized K and camera->source SE(3)."""

    value = np.asarray(projection, dtype=np.float64)
    if value.shape != (3, 4) or not np.isfinite(value).all():
        raise ContractValidationError(f"{label} must be a finite 3x4 matrix")
    intrinsic_raw, source_to_camera_rotation = _rq_decomposition(value[:, :3])
    scale = float(intrinsic_raw[2, 2])
    if not np.isfinite(scale) or abs(scale) <= 1e-12:
        raise ContractValidationError(f"{label} decomposition has zero scale")
    intrinsic = intrinsic_raw / scale
    if (
        intrinsic[0, 0] <= 0.0
        or intrinsic[1, 1] <= 0.0
        or not np.allclose(
            intrinsic[2], (0.0, 0.0, 1.0), rtol=0.0, atol=1e-9
        )
    ):
        raise ContractValidationError(f"{label} produced an invalid pinhole intrinsic")
    normalized_projection = value / scale
    try:
        source_to_camera_translation = np.linalg.solve(
            intrinsic, normalized_projection[:, 3]
        )
    except np.linalg.LinAlgError as error:
        raise ContractValidationError(f"{label} intrinsic is singular") from error
    source_to_camera = np.eye(4, dtype=np.float64)
    source_to_camera[:3, :3] = source_to_camera_rotation
    source_to_camera[:3, 3] = source_to_camera_translation
    source_to_camera = as_transform(source_to_camera)
    reconstructed = intrinsic @ source_to_camera[:3, :]
    reconstruction_error = float(
        np.max(np.abs(reconstructed - normalized_projection))
    )
    if reconstruction_error > 1e-8:
        raise ContractValidationError(
            f"{label} decomposition does not reconstruct the source matrix"
        )
    camera_to_source = invert_transform(source_to_camera)
    intrinsic_tuple = tuple(
        tuple(float(item) for item in row) for row in intrinsic
    )
    camera_to_source_tuple = tuple(
        tuple(float(item) for item in row) for row in camera_to_source
    )
    return intrinsic_tuple, camera_to_source_tuple, reconstruction_error


def _dair_family_direct_projection_matrix(
    observation: object,
) -> tuple[np.ndarray, object]:
    """Authenticate one released non-SE(3) DAIR map and compose P=K[A|t]."""

    candidates = tuple(
        reference
        for reference in observation.provenance
        if reference.source_id.endswith(".non_se3_matrix")
    )
    if len(candidates) != 1:
        raise ContractValidationError(
            "QA-accepted full DAIR camera requires one non-SE(3) matrix source"
        )
    source = candidates[0]
    if source.note is None or source.sha256 is None:
        raise ContractValidationError(
            "DAIR-family direct projection lacks authenticated source evidence"
        )
    try:
        payload = json.loads(source.note)
    except json.JSONDecodeError as error:
        raise ContractValidationError(
            "DAIR-family direct projection note is not canonical JSON"
        ) from error
    if (
        not isinstance(payload, Mapping)
        or payload.get("published_direction") != "lidar_to_camera"
        or payload.get("graph_eligible_se3") is not False
    ):
        raise ContractValidationError(
            "DAIR-family direct projection provenance changed"
        )
    linear = np.asarray(payload.get("rotation"), dtype=np.float64)
    translation = np.asarray(payload.get("translation"), dtype=np.float64)
    intrinsic = np.asarray(getattr(observation, "intrinsic", None), dtype=np.float64)
    if (
        linear.shape != (3, 3)
        or translation.shape != (3,)
        or intrinsic.shape != (3, 3)
        or not np.isfinite(linear).all()
        or not np.isfinite(translation).all()
        or not np.isfinite(intrinsic).all()
    ):
        raise ContractValidationError(
            "DAIR-family direct projection values are malformed"
        )
    direct = np.column_stack((linear, translation))
    return intrinsic @ direct, source


def _decompose_tumtraf_direct_projection(
    sensor_id: str,
) -> tuple[
    tuple[tuple[float, float, float], ...],
    tuple[tuple[float, float, float, float], ...],
    float,
]:
    """Factor one accepted R4 direct-P matrix into K and camera->agent SE(3)."""

    descriptor = tumtraf_r4_diagnostic_projection(sensor_id)
    if descriptor is None:
        raise ContractValidationError(
            f"TUMTraf camera {sensor_id!r} has no accepted direct-P matrix"
        )
    return _decompose_projective_camera_matrix(
        np.asarray(descriptor.matrix_3x4, dtype=np.float64),
        label="TUMTraf direct-P camera matrix",
    )


def _qa_accepted_dair_direct_camera_observation(
    observation: object, *, agent_pose_frame_id: str
) -> object:
    """Promote a visually accepted DAIR direct map through exact P factorization."""

    projection, source_reference = _dair_family_direct_projection_matrix(
        observation
    )
    intrinsic, camera_to_agent, _error = _decompose_projective_camera_matrix(
        projection,
        label="DAIR-family direct projection",
    )
    calibration = CalibrationDescriptor(
        calibration_id=(
            f"{observation.observation_id}:qa_accepted_direct_p_camera_to_agent"
        ),
        source_frame=str(observation.frame_id),
        target_frame=agent_pose_frame_id,
        transform_4x4=camera_to_agent,
        calibration_method=(
            "policy-bound RQ decomposition of authenticated published "
            "K times non-SE(3) lidar-to-camera map; exact P reconstruction verified"
        ),
        calibration_timestamp=None,
        is_static=True,
        nominal_accuracy=None,
        covariance_6x6=None,
        covariance_known=False,
        source_reference=source_reference,
    )
    try:
        physical = replace(
            observation,
            intrinsic=intrinsic,
            extrinsic_sensor_to_agent=calibration,
        )
    except TypeError as error:
        raise ContractValidationError(
            "DAIR camera promotion requires an immutable dataclass observation"
        ) from error
    return _qa_accepted_camera_observation(physical)


def _qa_accepted_tumtraf_camera_observation(
    observation: object, *, agent_pose_frame_id: str
) -> object:
    """Materialize four QA-accepted R4 views; east never reaches this function."""

    sensor_id = str(observation.sensor_id)
    descriptor = tumtraf_r4_diagnostic_projection(sensor_id)
    if descriptor is None:
        raise ContractValidationError("Unavailable TUMTraf east camera cannot be promoted")
    if descriptor.source_frame != agent_pose_frame_id:
        raise ContractValidationError(
            "TUMTraf direct-P source frame differs from the owning agent pose frame"
        )
    intrinsic, camera_to_agent, _error = _decompose_tumtraf_direct_projection(
        sensor_id
    )
    calibration = CalibrationDescriptor(
        calibration_id=(
            f"{observation.observation_id}:qa_accepted_direct_p_camera_to_agent"
        ),
        source_frame=str(observation.frame_id),
        target_frame=agent_pose_frame_id,
        transform_4x4=camera_to_agent,
        calibration_method=(
            "policy-bound RQ decomposition of the pinned CoopDet3D R4 "
            "source-LiDAR-to-image 3x4 projection; exact reconstruction verified"
        ),
        calibration_timestamp=None,
        is_static=True,
        nominal_accuracy=None,
        covariance_6x6=None,
        covariance_known=False,
        source_reference=descriptor.provenance,
    )
    try:
        physical = replace(
            observation,
            intrinsic=intrinsic,
            extrinsic_sensor_to_agent=calibration,
        )
    except TypeError as error:
        raise ContractValidationError(
            "TUMTraf camera promotion requires an immutable dataclass observation"
        ) from error
    transformed = _qa_accepted_camera_observation(physical)
    readiness = camera_projection_readiness_from_observation(transformed)
    if not readiness.distortion.pinhole_projection_ready:
        raise ContractValidationError("Promoted TUMTraf camera is not projection ready")
    return transformed


def _intentional_camera_absence(agent: object) -> object:
    availability = agent.availability
    absent = set(availability.intentional_absent_modalities)
    absent.add(SensorModality.CAMERA)
    try:
        return replace(
            agent,
            availability=replace(
                availability,
                intentional_absent_modalities=tuple(
                    sorted(absent, key=lambda item: item.value)
                ),
            ),
        )
    except TypeError as error:
        raise ContractValidationError(
            "Camera-training view requires immutable dataclass scene records"
        ) from error


def materialize_camera_training_windows(
    component_id: str,
    windows: Iterable[CooperativeWindow],
    *,
    policy_path: str | Path = DEFAULT_CAMERA_TRAINING_ELIGIBILITY_PATH,
) -> CameraTrainingMaterialization:
    """Create Model-Input 1.1 windows containing only eligible cameras."""

    policy = load_camera_training_eligibility_policy(policy_path)
    try:
        component = policy.by_component_id[component_id]
    except KeyError as error:
        raise ContractValidationError(
            f"Camera-training policy has no component {component_id!r}"
        ) from error
    if not component.component_training_eligible:
        raise ContractValidationError(
            f"Component {component_id!r} is excluded from training: {component.reason}"
        )
    if component.camera_action == "not_applicable":
        raise ContractValidationError(
            "Trajectory-native components do not materialize cooperative windows"
        )

    selected = tuple(windows)
    if not selected:
        raise ContractValidationError(
            "Camera-training materialization requires at least one window"
        )
    scene_cache: dict[str, object] = {}
    decision_by_observation: dict[str, dict[str, object]] = {}
    included: set[str] = set()
    excluded: set[str] = set()
    excluded_derived: set[str] = set()

    def transform_scene(scene: object) -> object:
        cached = scene_cache.get(scene.scene_uid)
        if cached is not None:
            return cached
        transformed_agents = []
        lidar_count = 0
        camera_count = 0
        for agent in scene.agents:
            retained_sensors = []
            removed_camera = False
            for observation in agent.sensors:
                if observation.modality is SensorModality.LIDAR:
                    lidar_count += 1
                if observation.modality is not SensorModality.CAMERA:
                    retained_sensors.append(observation)
                    continue
                camera_count += 1
                decision = _camera_decision(
                    observation,
                    component,
                    agent_pose_frame_id=getattr(agent, "pose_frame_id", None),
                )
                previous = decision_by_observation.setdefault(
                    observation.observation_id, decision
                )
                if previous != decision:
                    raise ContractValidationError(
                        "Camera-training decision changed across repeated history"
                    )
                if decision["action"] == "included":
                    retained_sensors.append(observation)
                    included.add(observation.observation_id)
                elif decision["action"] == "included_qa_accepted_rectified_pinhole":
                    retained_sensors.append(
                        _qa_accepted_camera_observation(observation)
                    )
                    included.add(observation.observation_id)
                elif decision["action"] == "included_qa_accepted_tumtraf_direct_p":
                    retained_sensors.append(
                        _qa_accepted_tumtraf_camera_observation(
                            observation,
                            agent_pose_frame_id=str(agent.pose_frame_id),
                        )
                    )
                    included.add(observation.observation_id)
                elif decision["action"] == "included_qa_accepted_dair_direct_p":
                    retained_sensors.append(
                        _qa_accepted_dair_direct_camera_observation(
                            observation,
                            agent_pose_frame_id=str(agent.pose_frame_id),
                        )
                    )
                    included.add(observation.observation_id)
                else:
                    removed_camera = True
                    excluded.add(observation.observation_id)
            if component.camera_action == "require_no_camera" and camera_count:
                raise ContractValidationError(
                    f"LiDAR-only component {component_id!r} unexpectedly has a camera"
                )
            try:
                transformed = replace(agent, sensors=tuple(retained_sensors))
            except TypeError as error:
                raise ContractValidationError(
                    "Camera-training view requires immutable dataclass agent records"
                ) from error
            if removed_camera and not any(
                sensor.modality is SensorModality.CAMERA
                for sensor in retained_sensors
            ):
                transformed = _intentional_camera_absence(transformed)
            transformed_agents.append(transformed)
        if component.required_lidar_for_training and lidar_count == 0:
            raise ContractValidationError(
                f"Camera policy for {component_id!r} cannot preserve a LiDAR route"
            )
        retained_observation_ids = {
            observation.observation_id
            for agent in transformed_agents
            for observation in agent.sensors
        }
        retained_derived = []
        known_observation_ids = set(retained_observation_ids)
        for derived in scene.derived_observations:
            if all(
                parent in known_observation_ids
                for parent in derived.parent_observation_ids
            ):
                retained_derived.append(derived)
                known_observation_ids.add(derived.observation_id)
            else:
                excluded_derived.add(derived.observation_id)
        try:
            transformed_scene = replace(
                scene,
                agents=tuple(transformed_agents),
                derived_observations=tuple(retained_derived),
            )
        except TypeError as error:
            raise ContractValidationError(
                "Camera-training view requires immutable dataclass scene records"
            ) from error
        scene_cache[scene.scene_uid] = transformed_scene
        return transformed_scene

    output_windows: list[CooperativeWindow] = []
    for window in selected:
        scenes = tuple(
            transform_scene(scene) if scene is not None else None
            for scene in window.scenes
        )
        output_windows.append(
            CooperativeWindow(
                scenes=scenes,
                policy_id=window.policy_id,
                sample_uid=cooperative_sample_uid(
                    scenes,
                    window_policy_id=window.policy_id,
                    preprocessing_policy_id=(
                        CAMERA_TRAINING_PREPROCESSING_POLICY_ID
                    ),
                    interface_version=MODEL_INPUT_VERSION_V1_1_0,
                ),
            )
        )
    decisions = tuple(
        MappingProxyType(dict(decision_by_observation[key]))
        for key in sorted(decision_by_observation)
    )
    return CameraTrainingMaterialization(
        component_id=component_id,
        windows=tuple(output_windows),
        included_observation_ids=tuple(sorted(included)),
        excluded_observation_ids=tuple(sorted(excluded)),
        excluded_derived_observation_ids=tuple(sorted(excluded_derived)),
        decisions=decisions,
        policy_sha256=policy.canonical_json_sha256,
    )


def camera_training_component_policy(
    component_id: str,
    *,
    path: str | Path = DEFAULT_CAMERA_TRAINING_ELIGIBILITY_PATH,
) -> CameraTrainingComponentPolicy:
    policy = load_camera_training_eligibility_policy(path)
    try:
        return policy.by_component_id[component_id]
    except KeyError as error:
        raise ContractValidationError(
            f"Camera-training policy has no component {component_id!r}"
        ) from error


def prepare_camera_eligible_training_component(
    component_id: str,
    *,
    dataset_root: str | Path,
    reference_root: str | Path,
    rank: int,
    world_size: int,
    required_local_samples: int,
    local_batch_size: int,
    owner_seed: int,
    validation_stage_id: str,
    validation_optimizer_steps: int,
    mixture_path: str | Path | None = None,
    allow_uneven_owner_partition: bool = False,
    policy_path: str | Path = DEFAULT_CAMERA_TRAINING_ELIGIBILITY_PATH,
) -> object:
    """Prepare a post-QA training catalog without mutating frozen M2E.

    Physical source rows are first selected under the frozen 1.0.2 catalog
    identity, then materialized as a new 1.1 camera-eligible view.  This keeps
    native ownership/chronology unchanged while making the scientific input
    change explicit.  Trajectory components have no camera payload and retain
    their active trajectory identity.
    """

    from geoproof.model_input.types import MODEL_INPUT_VERSION_V1_0_2
    from geoproof.task_heads.types import BatchRootType
    from geoproof.training.production_catalog import (
        DEFAULT_MIXTURE_PATH,
        PRODUCTION_COMPONENT_BINDINGS,
        PreparedProductionCatalog,
        prepare_owned_training_component,
    )
    from geoproof.training.camera_validation import (
        load_camera_training_validation_profile,
    )

    policy = load_camera_training_eligibility_policy(policy_path)
    validation_profile = load_camera_training_validation_profile()
    validation_stage = validation_profile.require_stage(
        validation_stage_id,
        world_size=world_size,
        optimizer_steps=validation_optimizer_steps,
    )
    production_ids = tuple(
        binding.component_id for binding in PRODUCTION_COMPONENT_BINDINGS
    )
    policy_ids = tuple(component.component_id for component in policy.components)
    if policy_ids != production_ids:
        raise ContractValidationError(
            "Camera-training policy component order differs from production bindings"
        )
    component = camera_training_component_policy(component_id, path=policy_path)
    if not component.component_training_eligible:
        raise ContractValidationError(
            f"Component {component_id!r} is excluded from training: {component.reason}"
        )
    selected_mixture = DEFAULT_MIXTURE_PATH if mixture_path is None else mixture_path
    binding = next(
        (
            item
            for item in PRODUCTION_COMPONENT_BINDINGS
            if item.component_id == component_id
        ),
        None,
    )
    if binding is None:
        raise ContractValidationError(
            f"Unknown production component {component_id!r}"
        )
    common = {
        "dataset_root": dataset_root,
        "reference_root": reference_root,
        "rank": rank,
        "world_size": world_size,
        "required_local_samples": required_local_samples,
        "local_batch_size": local_batch_size,
        "owner_seed": owner_seed,
        "mixture_path": selected_mixture,
        "allow_uneven_owner_partition": allow_uneven_owner_partition,
    }
    if binding.root_type is BatchRootType.TRAJECTORY_NATIVE:
        prepared = prepare_owned_training_component(component_id, **common)
        materialization_evidence: dict[str, object] = {
            "camera_training_included_observation_count": 0,
            "camera_training_excluded_observation_count": 0,
            "camera_training_included_observation_ids": [],
            "camera_training_excluded_observation_ids": [],
            "camera_training_excluded_derived_observation_count": 0,
            "camera_training_excluded_derived_observation_ids": [],
            "camera_training_decisions": [],
            "camera_training_decisions_canonical_sha256": hashlib.sha256(
                canonical_json_bytes([])
            ).hexdigest(),
        }
        source_interface = MODEL_INPUT_VERSION_V1_1_0
        refs = prepared.local_refs
        rows = prepared.local_rows
    else:
        prepared = prepare_owned_training_component(
            component_id,
            _physical_interface_version=MODEL_INPUT_VERSION_V1_0_2,
            **common,
        )
        source_windows = tuple(
            prepared.local_rows[reference.sample_uid]
            for reference in prepared.local_refs
        )
        materialized = materialize_camera_training_windows(
            component_id, source_windows, policy_path=policy_path
        )
        if len(materialized.windows) != len(prepared.local_refs):
            raise ContractValidationError(
                "Camera-training materialization changed the catalog row count"
            )
        refs = tuple(
            replace(reference, sample_uid=window.sample_uid)
            for reference, window in zip(
                prepared.local_refs, materialized.windows, strict=True
            )
        )
        rows = MappingProxyType(
            {window.sample_uid: window for window in materialized.windows}
        )
        if len(rows) != len(materialized.windows):
            raise ContractValidationError(
                "Camera-training sample identities are duplicated"
            )
        materialization_evidence = materialized.evidence_payload()
        source_interface = MODEL_INPUT_VERSION_V1_0_2

    preparation = dict(prepared.preparation)
    source_objectives = tuple(
        str(item) for item in preparation.get("enabled_objectives", ())
    )
    disabled = set(component.disabled_objectives)
    effective_objectives = tuple(
        objective for objective in source_objectives if objective not in disabled
    )
    preparation.update(materialization_evidence)
    preparation.update(validation_profile.evidence_payload())
    preparation.update(
        {
            "materialization_purpose": "camera_eligible_training",
            "training_eligible": True,
            "source_sample_identity_interface_version": source_interface,
            "sample_identity_interface_version": MODEL_INPUT_VERSION_V1_1_0,
            "camera_training_eligibility_policy_id": policy.policy_id,
            "camera_training_eligibility_policy_sha256": (
                policy.canonical_json_sha256
            ),
            "camera_training_preprocessing_policy_id": (
                policy.preprocessing_policy_id
            ),
            "camera_training_component_action": component.camera_action,
            "camera_training_component_reason": component.reason,
            "camera_training_required_lidar": (
                component.required_lidar_for_training
            ),
            "camera_training_disabled_objectives": list(
                component.disabled_objectives
            ),
            "source_mixture_enabled_objectives": list(source_objectives),
            "enabled_objectives": list(effective_objectives),
            "camera_training_selected_validation_stage": {
                "stage_id": validation_stage.stage_id,
                "world_size": validation_stage.world_size,
                "optimizer_steps": validation_optimizer_steps,
            },
        }
    )
    return PreparedProductionCatalog(
        component_id=prepared.component_id,
        root_type=prepared.root_type,
        local_refs=tuple(refs),
        local_rows=MappingProxyType(dict(rows)),
        preparation=MappingProxyType(preparation),
        collision_inventory=prepared.collision_inventory,
    )


def build_camera_eligible_cooperative_batch(
    prepared: object,
    *,
    dataset_roots: Mapping[object, Path],
    sample_uids: Sequence[str] | None = None,
) -> object:
    """Build and validate a batch from an authenticated eligible catalog."""

    from geoproof.model_input import build_cooperative_batch, validate_batch
    from geoproof.task_heads.types import BatchRootType
    from geoproof.training.camera_validation import (
        load_camera_training_validation_profile,
    )

    preparation = dict(prepared.preparation)
    policy = load_camera_training_eligibility_policy()
    validation_profile = load_camera_training_validation_profile()
    selected_stage = preparation.get(
        "camera_training_selected_validation_stage"
    )
    if not isinstance(selected_stage, Mapping):
        raise ContractValidationError(
            "Prepared catalog has no selected camera-validation stage"
        )
    try:
        stage_id = selected_stage["stage_id"]
        stage_world_size = selected_stage["world_size"]
        stage_optimizer_steps = selected_stage["optimizer_steps"]
    except KeyError as error:
        raise ContractValidationError(
            "Prepared catalog camera-validation stage is incomplete"
        ) from error
    if set(selected_stage) != {
        "stage_id",
        "world_size",
        "optimizer_steps",
    }:
        raise ContractValidationError(
            "Prepared catalog camera-validation stage fields changed"
        )
    validation_profile.require_stage(
        stage_id,
        world_size=stage_world_size,
        optimizer_steps=stage_optimizer_steps,
    )
    if (
        prepared.root_type is not BatchRootType.COOPERATIVE_PHYSICAL
        or preparation.get("materialization_purpose")
        != "camera_eligible_training"
        or preparation.get("training_eligible") is not True
        or preparation.get("camera_training_eligibility_policy_id")
        != policy.policy_id
        or preparation.get("camera_training_eligibility_policy_sha256")
        != policy.canonical_json_sha256
        or preparation.get("camera_training_preprocessing_policy_id")
        != policy.preprocessing_policy_id
        or preparation.get("camera_training_validation_profile_id")
        != validation_profile.profile_id
        or preparation.get("camera_training_validation_profile_sha256")
        != validation_profile.canonical_json_sha256
    ):
        raise ContractValidationError(
            "Prepared catalog is not bound to the active camera-training policy"
        )
    selected_uids = (
        tuple(reference.sample_uid for reference in prepared.local_refs)
        if sample_uids is None
        else tuple(sample_uids)
    )
    if not selected_uids or len(selected_uids) != len(set(selected_uids)):
        raise ContractValidationError(
            "Camera-training batch sample identities are empty or duplicated"
        )
    try:
        windows = tuple(prepared.local_rows[uid] for uid in selected_uids)
    except KeyError as error:
        raise ContractValidationError(
            "Camera-training batch requested a foreign catalog row"
        ) from error
    batch = build_cooperative_batch(
        windows,
        dataset_roots=dataset_roots,
        config=camera_training_model_input_config(),
    )
    validate_batch(batch)
    return batch


__all__ = [
    "CAMERA_TRAINING_ELIGIBILITY_CANONICAL_JSON_SHA256",
    "CAMERA_TRAINING_ELIGIBILITY_POLICY_ID",
    "CAMERA_TRAINING_ELIGIBILITY_VERSION",
    "CAMERA_TRAINING_PREPROCESSING_POLICY_ID",
    "DEFAULT_CAMERA_TRAINING_ELIGIBILITY_PATH",
    "CameraTrainingComponentPolicy",
    "CameraTrainingEligibilityPolicy",
    "CameraTrainingMaterialization",
    "camera_training_component_policy",
    "camera_training_eligible_component_ids",
    "camera_training_model_input_config",
    "build_camera_eligible_cooperative_batch",
    "load_camera_training_eligibility_policy",
    "materialize_camera_training_windows",
    "prepare_camera_eligible_training_component",
]
