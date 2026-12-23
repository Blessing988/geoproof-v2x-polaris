"""Bounded, read-only release-structure evidence for production geometry QA.

This module deliberately audits the *raw artifacts selected by the frozen
production catalog*.  Canonical adapter objects remain the routing authority,
but their payload, calibration, and annotation references are resolved back to
the declared release roots and checked independently.  No method in this
module writes below a dataset or reference root.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Mapping, Sequence
from urllib.parse import unquote, urlparse

import numpy as np
from PIL import Image, UnidentifiedImageError

from geoproof.adapters.v2xreal import REFERENCE_COMMIT as V2XREAL_REFERENCE_COMMIT
from geoproof.contracts.camera_distortion import (
    CAMERA_DISTORTION_PROVENANCE_PREFIX,
    camera_distortion_from_observation,
)
from geoproof.contracts.camera_readiness import (
    camera_projection_descriptors_from_observation,
)
from geoproof.contracts.native_annotation_stream import (
    NATIVE_ANNOTATION_STREAM_PROVENANCE_PREFIX,
    native_annotation_stream_from_observation,
)
from geoproof.contracts.v1_5 import SensorModality
from geoproof.data.raw_camera_view_census import RawCameraViewCensus
from geoproof.exceptions import ContractValidationError
from geoproof.training.production_catalog import (
    PreparedProductionCatalog,
    ProductionComponentBinding,
)


DATASET_STRUCTURE_QA_SCHEMA = "geoproof.dataset_structure_qa.v3"
DATASET_STRUCTURE_QA_POLICY = "bounded-frozen-production-release-structure-v3"
DATASET_STRUCTURE_QA_DIGEST_SCHEME = (
    "sha256(sorted-key compact UTF-8 JSON with manifest_digest=null)"
)
_TRANSFORM_TOLERANCE = 1.0e-4
_TIMESTAMP_TOLERANCE_SECONDS = 1.0e-6
_IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png"})
_LIDAR_SUFFIXES = frozenset({".bin", ".pcd"})
_V2XREAL_QUANTV2X_CAMERA_SOURCE_ID = (
    "ucla-mobility/QuantV2X.V2XREALBaseDataset.camera_projection"
)
_V2XREAL_QUANTV2X_CAMERA_SOURCE_PATH = (
    "/ucla-mobility/QuantV2X/blob/"
    f"{V2XREAL_REFERENCE_COMMIT}/opencood/data_utils/datasets/basedataset/"
    "v2xreal_basedataset.py"
)
_DIAGNOSTIC_UNACCEPTED_EXTRINSIC_DATASETS = frozenset(
    {"DAIR-V2X", "V2X-Seq"}
)


@dataclass(frozen=True, slots=True)
class ReleaseRoot:
    """One authoritative root used to resolve root-relative raw references."""

    role: str
    path: Path

    def __post_init__(self) -> None:
        object.__setattr__(self, "path", Path(self.path).resolve())
        if not self.role:
            raise ContractValidationError("Release-root role is required")


def component_release_roots(
    binding: ProductionComponentBinding,
    *,
    dataset_root: str | Path,
    reference_root: str | Path,
) -> tuple[ReleaseRoot, ...]:
    """Return the exact roots used by the frozen M1D production builders."""

    datasets = Path(dataset_root).resolve()
    references = Path(reference_root).resolve()
    profile = binding.profile
    if binding.dataset_id == "V2XSet":
        primary = datasets / "V2XSet"
    elif binding.dataset_id == "OPV2V":
        primary = datasets / "OPV2V"
    elif binding.dataset_id == "V2V4Real":
        primary = datasets / "V2V4Real"
    elif binding.dataset_id == "V2X-Real":
        primary = datasets / "V2X-Real-Lidar-Cameras"
    elif binding.dataset_id == "DAIR-V2X" and profile.startswith("c_"):
        primary = datasets / "DAIR-V2X/DAIR-V2X-C/Full Dataset (train&val)"
    elif binding.dataset_id == "DAIR-V2X" and profile.startswith("i_"):
        primary = datasets / "DAIR-V2X/DAIR-V2X-I/Full Dataset (train&val)"
    elif binding.dataset_id == "DAIR-V2X" and profile.startswith("v_"):
        primary = datasets / "DAIR-V2X/DAIR-V2X-V/Full Dataset (train&val)"
    elif binding.dataset_id == "V2X-Seq" and profile == "spd_multimodal":
        base = datasets / "V2X-Seq/Sequential-Perception-Dataset"
        return (
            ReleaseRoot("spd_trainval_extraction", base / "Full Dataset (train & val)"),
        )
    elif binding.dataset_id == "TUMTraf-V2X":
        return (
            ReleaseRoot("tumtraf_r4_raw_split_tree", datasets / "TUMTraf-V2X"),
            ReleaseRoot(
                "tumtraf_official_auxiliary_calibration_map",
                references / "tum_devkit",
            ),
        )
    else:
        raise ContractValidationError(
            f"No frozen release-root mapping for {binding.component_id}"
        )
    return (ReleaseRoot("authoritative_release", primary),)


def _enum_value(value: object) -> str:
    return str(getattr(value, "value", value))


def _safe_relative(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except (OSError, ValueError):
        return str(path.resolve())


def _uri_path(uri: str | None) -> str | None:
    if not uri:
        return None
    parsed = urlparse(uri)
    if parsed.scheme and parsed.scheme != "file":
        return None
    raw = unquote(parsed.path if parsed.scheme == "file" else uri.split("#", 1)[0])
    raw = raw.split("?", 1)[0]
    return raw or None


def _resolve_artifact(
    reference: str,
    roots: Sequence[ReleaseRoot],
) -> tuple[Path | None, str | None, tuple[str, ...]]:
    """Resolve without searching or accepting a path that escapes a root."""

    normalized = _uri_path(reference)
    if normalized is None:
        return None, None, ()
    raw = Path(normalized)
    candidates: list[tuple[str, Path]] = []
    if raw.is_absolute():
        for root in roots:
            try:
                raw.resolve().relative_to(root.path)
            except (OSError, ValueError):
                continue
            if raw.is_file():
                candidates.append((root.role, raw.resolve()))
    else:
        for root in roots:
            candidate = (root.path / raw).resolve()
            try:
                candidate.relative_to(root.path)
            except ValueError:
                continue
            if candidate.is_file():
                candidates.append((root.role, candidate))
    unique = {(role, str(path)): path for role, path in candidates}
    if len(unique) != 1:
        return None, None, tuple(sorted(str(path) for path in unique.values()))
    (role, _text), path = next(iter(unique.items()))
    return path, role, (str(path),)


def _file_evidence(path: Path, *, root: ReleaseRoot, hash_bytes: bool) -> dict[str, object]:
    stat = path.stat()
    result: dict[str, object] = {
        "root_role": root.role,
        "relative_path": _safe_relative(path, root.path),
        "size_bytes": int(stat.st_size),
        "suffix": path.suffix.lower(),
    }
    if hash_bytes:
        digest = hashlib.sha256()
        with path.open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
        result["sha256"] = digest.hexdigest()
    return result


def _root_for_role(roots: Sequence[ReleaseRoot], role: str) -> ReleaseRoot:
    matches = [root for root in roots if root.role == role]
    if len(matches) != 1:
        raise ContractValidationError(f"Release-root role is ambiguous: {role}")
    return matches[0]


def _resolve_required(
    *,
    reference: str | None,
    roots: Sequence[ReleaseRoot],
    kind: str,
    source_id: str | None,
    errors: list[dict[str, object]],
    hash_bytes: bool = False,
    external_is_evidence: bool = False,
) -> dict[str, object]:
    evidence: dict[str, object] = {
        "kind": kind,
        "source_id": source_id,
        "reference": reference,
    }
    if not reference:
        errors.append(
            {
                "code": f"missing_{kind}_reference",
                "message": f"Required {kind} has no local artifact reference",
                "source_id": source_id,
            }
        )
        evidence["status"] = "missing_reference"
        return evidence
    scheme = urlparse(reference).scheme.lower()
    if scheme in {"http", "https"} and external_is_evidence:
        evidence["status"] = "external_provenance_reference"
        return evidence
    path, role, candidates = _resolve_artifact(reference, roots)
    if path is None or role is None:
        errors.append(
            {
                "code": f"unresolved_{kind}",
                "message": f"Required {kind} does not resolve uniquely below a declared root",
                "source_id": source_id,
                "reference": reference,
                "candidate_paths": candidates,
            }
        )
        evidence.update(status="unresolved", candidate_paths=candidates)
        return evidence
    if path.stat().st_size <= 0:
        errors.append(
            {
                "code": f"empty_{kind}",
                "message": f"Required {kind} is empty",
                "source_id": source_id,
                "reference": reference,
            }
        )
        evidence["status"] = "empty"
        return evidence
    evidence.update(
        status="present",
        **_file_evidence(path, root=_root_for_role(roots, role), hash_bytes=hash_bytes),
    )
    evidence["absolute_path"] = str(path)
    return evidence


def _is_authenticated_v2xreal_quantv2x_camera_reference(
    scene: object,
    sensor: object,
    calibration: object,
) -> bool:
    """Recognize only the frozen alias-camera Git provenance surface.

    Twelve selected V2X-Real camera records legitimately derive their proper
    physical SE(3) from the exact pinned QuantV2X implementation because the
    release's ``camN_left`` matrix is an improper axis convention.  The source
    is external evidence, not a missing local calibration file.  Every other
    HTTP(S) camera-extrinsic reference remains unresolved and fatal.
    """

    if scene.provenance.dataset.dataset_id != "V2X-Real":
        return False
    flags = sensor.descriptor.metadata_mask
    if not (
        flags.get("explicit_camera_key_alias_applied") is True
        and flags.get("quantv2x_cords_projection_authoritative") is True
        and flags.get("raw_declared_camera_to_lidar_authoritative") is False
    ):
        return False
    source = calibration.source_reference
    parsed = urlparse(source.uri or "")
    return (
        calibration.source_frame == sensor.frame_id
        and source.source_id == _V2XREAL_QUANTV2X_CAMERA_SOURCE_ID
        and source.revision == V2XREAL_REFERENCE_COMMIT
        and parsed.scheme.lower() == "https"
        and parsed.netloc.lower() == "github.com"
        and parsed.path == _V2XREAL_QUANTV2X_CAMERA_SOURCE_PATH
        and not parsed.params
        and not parsed.query
        and not parsed.fragment
    )


def _diagnostic_unaccepted_extrinsic_evidence(
    scene: object,
    sensor: object,
) -> dict[str, object] | None:
    """Authenticate a camera that is inspectable but not training-ready.

    DAIR-family and SPD observations may intentionally retain a camera payload,
    intrinsic, annotation stream, and authenticated projection sidecars while
    withholding an accepted physical camera-to-agent edge.  Such a record is a
    diagnostic blocker, not corrupt release structure.  TUMTraf retains its
    separately authenticated direct-P diagnostic policy and may intentionally
    have no generic camera-geometry sidecar for the east view.
    """

    dataset_id = scene.provenance.dataset.dataset_id
    if dataset_id == "TUMTraf-V2X":
        return {
            "policy_id": "tumtraf-r4-direct-p-diagnostic-unaccepted-v1",
            "descriptor_authentication": "dataset-specific-direct-p-policy",
        }
    if dataset_id not in _DIAGNOSTIC_UNACCEPTED_EXTRINSIC_DATASETS:
        return None
    descriptors = camera_projection_descriptors_from_observation(sensor)
    geometry = descriptors.geometry
    distortion = descriptors.distortion
    return {
        "policy_id": "authenticated-camera-sidecars-diagnostic-unaccepted-v1",
        "camera_geometry_descriptor_version": (
            geometry.descriptor.descriptor_version
        ),
        "camera_geometry_sha256": geometry.provenance.sha256,
        "camera_distortion_descriptor_version": distortion.descriptor_version,
        "camera_distortion_sha256": descriptors.distortion_provenance.sha256,
        "pixel_domain_state": distortion.pixel_domain_state.value,
        "pinhole_projection_ready": distortion.pinhole_projection_ready,
    }


def _transform_evidence(
    matrix_value: object,
    *,
    transform_id: str,
    source_frame: str,
    target_frame: str,
    errors: list[dict[str, object]],
) -> dict[str, object]:
    try:
        matrix = np.asarray(matrix_value, dtype=np.float64)
    except (TypeError, ValueError) as error:
        matrix = np.empty((0, 0), dtype=np.float64)
        errors.append(
            {
                "code": "invalid_transform_matrix",
                "message": f"{transform_id} is not numeric: {error}",
            }
        )
    shape_valid = matrix.shape == (4, 4) and bool(np.isfinite(matrix).all())
    if not shape_valid:
        errors.append(
            {
                "code": "invalid_transform_shape",
                "message": f"{transform_id} is not a finite 4x4 transform",
            }
        )
        return {
            "transform_id": transform_id,
            "source_frame": source_frame,
            "target_frame": target_frame,
            "shape": list(matrix.shape),
            "finite": bool(np.isfinite(matrix).all()) if matrix.size else False,
            "status": "fail",
        }
    rotation = matrix[:3, :3]
    determinant = float(np.linalg.det(rotation))
    orthogonality_residual = float(
        np.max(np.abs(rotation.T @ rotation - np.eye(3, dtype=np.float64)))
    )
    homogeneous_row_residual = float(
        np.max(np.abs(matrix[3] - np.asarray((0.0, 0.0, 0.0, 1.0))))
    )
    proper = (
        abs(determinant - 1.0) <= _TRANSFORM_TOLERANCE
        and orthogonality_residual <= _TRANSFORM_TOLERANCE
        and homogeneous_row_residual <= _TRANSFORM_TOLERANCE
    )
    if not proper:
        errors.append(
            {
                "code": "non_rigid_or_improper_transform",
                "message": f"{transform_id} is not a proper rigid SE(3) transform",
                "determinant": determinant,
                "orthogonality_max_abs": orthogonality_residual,
                "homogeneous_row_max_abs": homogeneous_row_residual,
            }
        )
    return {
        "transform_id": transform_id,
        "source_frame": source_frame,
        "target_frame": target_frame,
        "determinant": determinant,
        "orthogonality_max_abs": orthogonality_residual,
        "homogeneous_row_max_abs": homogeneous_row_residual,
        "translation_norm": float(np.linalg.norm(matrix[:3, 3])),
        "status": "pass" if proper else "fail",
    }


def _expected_frame_token(scene: object, agent: object) -> str | None:
    raw = scene.provenance.raw_record_ids
    dataset_id = scene.provenance.dataset.dataset_id
    if dataset_id in {"V2XSet", "OPV2V", "V2V4Real", "V2X-Real"}:
        return raw.get("frame_token")
    role = _enum_value(agent.role)
    if dataset_id in {"DAIR-V2X", "V2X-Seq"}:
        if role == "vehicle":
            return raw.get("vehicle_frame_id", raw.get("frame_id"))
        if role == "infrastructure":
            return raw.get("infrastructure_frame_id", raw.get("frame_id"))
        return raw.get("frame_id")
    return None


def _camera_matrix_evidence(
    sensor: object,
    *,
    image_width: int,
    image_height: int,
    errors: list[dict[str, object]],
) -> dict[str, object]:
    matrix = np.asarray(sensor.intrinsic, dtype=np.float64)
    valid = matrix.shape == (3, 3) and bool(np.isfinite(matrix).all())
    if not valid:
        errors.append(
            {
                "code": "invalid_camera_intrinsic",
                "message": f"{sensor.observation_id} intrinsic is not finite 3x3",
            }
        )
        return {"shape": list(matrix.shape), "finite": bool(np.isfinite(matrix).all())}
    fx, fy = float(matrix[0, 0]), float(matrix[1, 1])
    cx, cy = float(matrix[0, 2]), float(matrix[1, 2])
    structure_valid = (
        fx > 0.0
        and fy > 0.0
        and abs(float(matrix[2, 0])) <= _TRANSFORM_TOLERANCE
        and abs(float(matrix[2, 1])) <= _TRANSFORM_TOLERANCE
        and abs(float(matrix[2, 2]) - 1.0) <= _TRANSFORM_TOLERANCE
    )
    principal_in_image = 0.0 <= cx < image_width and 0.0 <= cy < image_height
    if not structure_valid:
        errors.append(
            {
                "code": "invalid_camera_intrinsic_structure",
                "message": f"{sensor.observation_id} has invalid focal/homogeneous terms",
            }
        )
    if not principal_in_image:
        errors.append(
            {
                "code": "camera_principal_point_outside_image",
                "message": f"{sensor.observation_id} principal point is outside raw image",
                "principal_point": [cx, cy],
                "image_size": [image_width, image_height],
            }
        )
    return {
        "fx": fx,
        "fy": fy,
        "cx": cx,
        "cy": cy,
        "homogeneous_row": [float(value) for value in matrix[2]],
        "principal_point_in_image": principal_in_image,
        "structure_valid": structure_valid,
    }


def _non_payload_provenance(sensor: object) -> tuple[object, ...]:
    return tuple(
        item
        for item in sensor.provenance
        if item.uri and item.uri != sensor.data_ref
    )


def _observation_evidence(
    scene: object,
    agent: object,
    sensor: object,
    *,
    roots: Sequence[ReleaseRoot],
    graph_frames: set[str],
    errors: list[dict[str, object]],
    training_blockers: list[dict[str, object]],
) -> dict[str, object]:
    modality = _enum_value(sensor.modality)
    payload = _resolve_required(
        reference=sensor.data_ref,
        roots=roots,
        kind=f"{modality}_payload",
        source_id=sensor.observation_id,
        errors=errors,
    )
    result: dict[str, object] = {
        "observation_id": sensor.observation_id,
        "sensor_id": sensor.sensor_id,
        "agent_id": sensor.agent_id,
        "modality": modality,
        "frame_id": sensor.frame_id,
        "payload": payload,
    }
    if sensor.frame_id not in graph_frames:
        errors.append(
            {
                "code": "sensor_frame_absent_from_graph",
                "message": f"{sensor.observation_id} frame is absent from transform graph",
                "frame_id": sensor.frame_id,
            }
        )
    expected = _expected_frame_token(scene, agent)
    observed_stem = Path(_uri_path(sensor.data_ref) or "").stem
    token_matches = expected is None or observed_stem.startswith(str(expected))
    result["pairing"] = {
        "expected_frame_token": expected,
        "payload_stem": observed_stem,
        "token_matches": token_matches,
    }
    if not token_matches:
        errors.append(
            {
                "code": "payload_frame_pairing_mismatch",
                "message": f"{sensor.observation_id} payload stem differs from native pair identity",
                "expected_frame_token": expected,
                "payload_stem": observed_stem,
            }
        )

    sync = sensor.synchronization
    result["synchronization"] = {
        "sensor_timestamp": sync.sensor_timestamp,
        "annotation_timestamp": sync.annotation_timestamp,
        "reference_timestamp": sync.reference_timestamp,
        "delta_t_seconds": sync.delta_t_seconds,
        "pairing_time_error_seconds": sync.pairing_time_error_seconds,
        "frame_offset": sync.frame_offset,
        "temporal_regime": _enum_value(sync.temporal_regime),
    }
    annotation_sidecars = tuple(
        item
        for item in sensor.provenance
        if item.source_id.startswith(NATIVE_ANNOTATION_STREAM_PROVENANCE_PREFIX)
    )
    if annotation_sidecars or scene.provenance.dataset.dataset_id in {
        "DAIR-V2X",
        "V2X-Seq",
    }:
        try:
            annotation_stream = native_annotation_stream_from_observation(sensor)
        except ContractValidationError as error:
            errors.append(
                {
                    "code": "invalid_native_annotation_stream_sidecar",
                    "message": f"{sensor.observation_id}: {error}",
                }
            )
        else:
            annotation_evidence: dict[str, object] = {
                "ground_truth_state": annotation_stream.ground_truth_state.value,
                "temporal_basis": annotation_stream.temporal_basis.value,
                "intended_use": annotation_stream.intended_use.value,
                "coordinate_frame_id": annotation_stream.coordinate_frame_id,
                "annotation_timestamp_native": (
                    annotation_stream.annotation_timestamp_native
                ),
                "annotation_timestamp_seconds": (
                    annotation_stream.annotation_timestamp_seconds
                ),
                "label_data_ref": annotation_stream.label_data_ref,
                "label_sha256": annotation_stream.label_sha256,
                "annotation_row_count": annotation_stream.annotation_row_count,
            }
            if annotation_stream.coordinate_frame_id not in graph_frames:
                errors.append(
                    {
                        "code": "native_annotation_stream_frame_absent_from_graph",
                        "message": (
                            f"{sensor.observation_id} annotation frame is absent "
                            "from the transform graph"
                        ),
                    }
                )
            if annotation_stream.label_data_ref is not None:
                artifact = _resolve_required(
                    reference=annotation_stream.label_data_ref,
                    roots=roots,
                    kind="sensor_time_annotation",
                    source_id=(
                        annotation_stream.upstream_reference.source_id
                    ),
                    errors=errors,
                    hash_bytes=True,
                )
                annotation_evidence["artifact"] = artifact
                observed_sha = artifact.get("sha256")
                if (
                    observed_sha is not None
                    and observed_sha != annotation_stream.label_sha256
                ):
                    errors.append(
                        {
                            "code": "native_annotation_stream_digest_mismatch",
                            "message": (
                                f"{sensor.observation_id} annotation file differs "
                                "from its authenticated sidecar"
                            ),
                        }
                    )
            result["native_annotation_stream"] = annotation_evidence
    if scene.reference_timestamp is not None and sync.reference_timestamp is not None:
        if abs(float(scene.reference_timestamp) - float(sync.reference_timestamp)) > _TIMESTAMP_TOLERANCE_SECONDS:
            errors.append(
                {
                    "code": "sensor_scene_reference_timestamp_mismatch",
                    "message": f"{sensor.observation_id} reference timestamp differs from scene",
                }
            )
    if (
        sync.sensor_timestamp is not None
        and sync.reference_timestamp is not None
        and sync.delta_t_seconds is not None
        and abs(
            float(sync.reference_timestamp)
            - float(sync.sensor_timestamp)
            - float(sync.delta_t_seconds)
        )
        > _TIMESTAMP_TOLERANCE_SECONDS
    ):
        errors.append(
            {
                "code": "sensor_delta_t_mismatch",
                "message": f"{sensor.observation_id} delta_t is inconsistent",
            }
        )

    suffix = str(payload.get("suffix", ""))
    if modality == SensorModality.CAMERA.value:
        distortion_sidecars = tuple(
            item
            for item in sensor.provenance
            if item.source_id.startswith(CAMERA_DISTORTION_PROVENANCE_PREFIX)
        )
        if distortion_sidecars or scene.provenance.dataset.dataset_id in {
            "DAIR-V2X",
            "V2X-Seq",
            "TUMTraf-V2X",
        }:
            try:
                distortion = camera_distortion_from_observation(sensor)
            except ContractValidationError as error:
                errors.append(
                    {
                        "code": "invalid_camera_distortion_sidecar",
                        "message": f"{sensor.observation_id}: {error}",
                    }
                )
            else:
                result["camera_distortion"] = {
                    "distortion_model": distortion.distortion_model.value,
                    "coefficient_names": list(distortion.coefficient_names),
                    "coefficients": list(distortion.coefficients),
                    "pixel_domain_state": distortion.pixel_domain_state.value,
                    "correction_applied_by_adapter": (
                        distortion.correction_applied_by_adapter
                    ),
                    "pinhole_projection_ready": (
                        distortion.pinhole_projection_ready
                    ),
                }
                if not distortion.pinhole_projection_ready:
                    training_blockers.append(
                        {
                            "code": "camera_pixel_domain_not_training_ready",
                            "message": (
                                f"{sensor.observation_id} has authenticated but "
                                "unresolved pinhole/distortion semantics"
                            ),
                            "observation_id": sensor.observation_id,
                            "pixel_domain_state": distortion.pixel_domain_state.value,
                        }
                    )
        if suffix and suffix not in _IMAGE_SUFFIXES:
            errors.append(
                {
                    "code": "camera_payload_suffix_mismatch",
                    "message": f"{sensor.observation_id} does not reference a supported image",
                    "suffix": suffix,
                }
            )
        path_text = payload.get("absolute_path")
        if path_text:
            try:
                with Image.open(str(path_text)) as image:
                    image_width, image_height = (int(image.width), int(image.height))
            except (OSError, UnidentifiedImageError) as error:
                errors.append(
                    {
                        "code": "unreadable_camera_header",
                        "message": f"{sensor.observation_id} image header is invalid: {error}",
                    }
                )
            else:
                descriptor_width = sensor.descriptor.image_width
                descriptor_height = sensor.descriptor.image_height
                result["image"] = {
                    "raw_width": image_width,
                    "raw_height": image_height,
                    "descriptor_width": descriptor_width,
                    "descriptor_height": descriptor_height,
                }
                if descriptor_width is not None and int(descriptor_width) != image_width:
                    errors.append(
                        {
                            "code": "camera_width_metadata_mismatch",
                            "message": f"{sensor.observation_id} width metadata differs from image",
                        }
                    )
                if descriptor_height is not None and int(descriptor_height) != image_height:
                    errors.append(
                        {
                            "code": "camera_height_metadata_mismatch",
                            "message": f"{sensor.observation_id} height metadata differs from image",
                        }
                    )
                result["intrinsic"] = _camera_matrix_evidence(
                    sensor,
                    image_width=image_width,
                    image_height=image_height,
                    errors=errors,
                )
        if sensor.extrinsic_sensor_to_agent is None:
            row = {
                "code": "camera_extrinsic_unaccepted_for_training",
                "message": (
                    f"{sensor.observation_id} has no accepted camera-to-agent "
                    "calibration"
                ),
                "observation_id": sensor.observation_id,
            }
            try:
                diagnostic_evidence = _diagnostic_unaccepted_extrinsic_evidence(
                    scene, sensor
                )
            except ContractValidationError as error:
                diagnostic_evidence = None
                errors.append(
                    {
                        "code": "invalid_camera_projection_descriptor_sidecars",
                        "message": (
                            f"{sensor.observation_id} cannot qualify for "
                            f"diagnostic-only projection: {error}"
                        ),
                        "observation_id": sensor.observation_id,
                    }
                )
            if diagnostic_evidence is not None:
                training_blockers.append({**row, **diagnostic_evidence})
                result["extrinsic"] = None
                result["extrinsic_disposition"] = {
                    "accepted_for_training": False,
                    "diagnostic_only": True,
                    **diagnostic_evidence,
                }
            else:
                errors.append(
                    {
                        **row,
                        "code": "camera_extrinsic_missing",
                    }
                )
        else:
            calibration = sensor.extrinsic_sensor_to_agent
            result["extrinsic"] = _transform_evidence(
                calibration.transform_4x4,
                transform_id=calibration.calibration_id,
                source_frame=calibration.source_frame,
                target_frame=calibration.target_frame,
                errors=errors,
            )
            external_reference_accepted = (
                _is_authenticated_v2xreal_quantv2x_camera_reference(
                    scene, sensor, calibration
                )
            )
            extrinsic_source = _resolve_required(
                reference=calibration.source_reference.uri,
                roots=roots,
                kind="camera_extrinsic_calibration",
                source_id=calibration.source_reference.source_id,
                errors=errors,
                hash_bytes=True,
                external_is_evidence=external_reference_accepted,
            )
            if external_reference_accepted:
                extrinsic_source.update(
                    {
                        "external_provenance_policy_id": (
                            "v2xreal-quantv2x-alias-camera-pinned-commit-v1"
                        ),
                        "revision": calibration.source_reference.revision,
                    }
                )
            result["extrinsic_source"] = extrinsic_source
        metadata_refs = _non_payload_provenance(sensor)
        if not metadata_refs:
            errors.append(
                {
                    "code": "camera_intrinsic_source_missing",
                    "message": f"{sensor.observation_id} has no raw intrinsic/metadata artifact",
                }
            )
        result["camera_metadata_artifacts"] = [
            _resolve_required(
                reference=item.uri,
                roots=roots,
                kind="camera_metadata",
                source_id=item.source_id,
                errors=errors,
                hash_bytes=True,
                external_is_evidence=True,
            )
            for item in metadata_refs
        ]
    elif modality == SensorModality.LIDAR.value and suffix and suffix not in _LIDAR_SUFFIXES:
        errors.append(
            {
                "code": "lidar_payload_suffix_mismatch",
                "message": f"{sensor.observation_id} does not reference BIN/PCD LiDAR",
                "suffix": suffix,
            }
        )
    return result


def _annotation_evidence(
    scene: object,
    *,
    roots: Sequence[ReleaseRoot],
    errors: list[dict[str, object]],
) -> dict[str, object]:
    world_classes = Counter(item.raw_class for item in scene.world_objects)
    local_objects = tuple(item for agent in scene.agents for item in agent.local_objects)
    local_classes = Counter(item.raw_class for item in local_objects)
    references: dict[tuple[str, str], tuple[object, int]] = {}
    for item in (*scene.world_objects, *local_objects):
        for source in item.provenance:
            if source.uri:
                artifact_uri = source.uri.split("#", 1)[0]
                key = (source.source_id, artifact_uri)
                previous = references.get(key)
                references[key] = (source, 1 if previous is None else previous[1] + 1)
    artifacts: list[dict[str, object]] = []
    for (_source_id, artifact_uri), (source, reference_count) in references.items():
        evidence = _resolve_required(
            reference=artifact_uri,
            roots=roots,
            kind="annotation_artifact",
            source_id=source.source_id,
            errors=errors,
            hash_bytes=True,
        )
        evidence["native_row_reference_count"] = reference_count
        artifacts.append(evidence)
    if (scene.world_objects or local_objects) and not artifacts:
        errors.append(
            {
                "code": "native_annotation_source_missing",
                "message": "Native boxes have no resolvable raw annotation artifact",
            }
        )
    contract_counts = [
        {
            "value": int(item.value),
            "unit": _enum_value(item.unit),
            "task": item.task,
            "scope": item.scope,
            "coordinate_frame_id": item.coordinate_frame_id,
            "supervision_origin": _enum_value(item.supervision_origin),
        }
        for item in scene.annotation_counts
    ]
    for item in scene.annotation_counts:
        if _enum_value(item.unit) == "unique_object_ids" and int(item.value) != len(scene.world_objects):
            errors.append(
                {
                    "code": "world_annotation_count_mismatch",
                    "message": "Declared unique world-object count differs from loaded native scene",
                    "declared": int(item.value),
                    "observed": len(scene.world_objects),
                }
            )
    return {
        "world_box_count": len(scene.world_objects),
        "local_box_count": len(local_objects),
        "world_native_class_counts": dict(sorted(world_classes.items())),
        "local_native_class_counts": dict(sorted(local_classes.items())),
        "declared_annotation_counts": contract_counts,
        "raw_annotation_artifacts": artifacts,
    }


def _scene_evidence(
    scene: object,
    *,
    roots: Sequence[ReleaseRoot],
    expected_profile: str,
    binding: ProductionComponentBinding,
    camera_census: RawCameraViewCensus,
) -> dict[str, object]:
    errors: list[dict[str, object]] = []
    warnings: list[dict[str, object]] = []
    training_blockers: list[dict[str, object]] = []
    graph_frames = set(scene.transform_graph.frames)
    observations: list[dict[str, object]] = []
    seen_payloads: dict[str, str] = {}
    modality_counts: Counter[str] = Counter()
    agent_rows: list[dict[str, object]] = []
    for agent in scene.agents:
        if agent.pose_frame_id not in graph_frames:
            errors.append(
                {
                    "code": "agent_frame_absent_from_graph",
                    "message": f"Agent {agent.agent_id} pose frame is absent from graph",
                }
            )
        agent_modalities: Counter[str] = Counter()
        if agent.pose_world is not None:
            _transform_evidence(
                agent.pose_world,
                transform_id=f"agent:{agent.agent_id}:pose_world",
                source_frame=agent.pose_frame_id,
                target_frame="world",
                errors=errors,
            )
        for sensor in agent.sensors:
            modality = _enum_value(sensor.modality)
            modality_counts[modality] += 1
            agent_modalities[modality] += 1
            previous = seen_payloads.get(sensor.data_ref)
            if previous is not None and previous != sensor.observation_id:
                errors.append(
                    {
                        "code": "duplicate_sensor_payload_binding",
                        "message": "One raw payload is bound to multiple native observations",
                        "data_ref": sensor.data_ref,
                        "observation_ids": [previous, sensor.observation_id],
                    }
                )
            seen_payloads[sensor.data_ref] = sensor.observation_id
            observations.append(
                _observation_evidence(
                    scene,
                    agent,
                    sensor,
                    roots=roots,
                    graph_frames=graph_frames,
                    errors=errors,
                    training_blockers=training_blockers,
                )
            )
        agent_rows.append(
            {
                "agent_id": agent.agent_id,
                "role": _enum_value(agent.role),
                "is_receiver": bool(agent.is_receiver),
                "pose_frame_id": agent.pose_frame_id,
                "agent_timestamp": agent.agent_timestamp,
                "modality_counts": dict(sorted(agent_modalities.items())),
                "native_local_box_count": len(agent.local_objects),
            }
        )

    expects_lidar = expected_profile != "c_camera"
    expects_camera = "lidar_only" not in expected_profile
    if expects_lidar and modality_counts[SensorModality.LIDAR.value] == 0:
        errors.append(
            {
                "code": "component_lidar_pairing_missing",
                "message": f"{expected_profile} selected a scene with no LiDAR payload",
            }
        )
    if expects_camera and modality_counts[SensorModality.CAMERA.value] == 0:
        errors.append(
            {
                "code": "component_camera_pairing_missing",
                "message": f"{expected_profile} selected a scene with no camera payload",
            }
        )
    if not expects_camera and modality_counts[SensorModality.CAMERA.value] != 0:
        errors.append(
            {
                "code": "lidar_only_component_contains_camera",
                "message": f"{expected_profile} unexpectedly contains camera observations",
            }
        )
    if expected_profile == "c_camera" and modality_counts[SensorModality.LIDAR.value] != 0:
        errors.append(
            {
                "code": "camera_only_component_contains_lidar",
                "message": "DAIR camera-only route unexpectedly contains LiDAR observations",
            }
        )

    transforms: list[dict[str, object]] = []
    calibration_assets: list[dict[str, object]] = []
    for edge in scene.transform_graph.edges:
        calibration = edge.calibration
        transforms.append(
            _transform_evidence(
                calibration.transform_4x4,
                transform_id=edge.edge_id,
                source_frame=calibration.source_frame,
                target_frame=calibration.target_frame,
                errors=errors,
            )
        )
        source = calibration.source_reference
        if (
            scene.provenance.dataset.dataset_id == "V2X-Real"
            and "_quantv2x_cords_to_lidar" in edge.edge_id
        ):
            errors.append(
                {
                    "code": "legacy_projection_edge_in_authoritative_graph",
                    "message": (
                        "V2X-Real QuantV2X cords-derived comparison calibration "
                        "must remain diagnostic provenance, not a graph edge"
                    ),
                    "edge_id": edge.edge_id,
                }
            )
        if source.uri:
            calibration_assets.append(
                _resolve_required(
                    reference=source.uri,
                    roots=roots,
                    kind="transform_calibration",
                    source_id=source.source_id,
                    errors=errors,
                    hash_bytes=True,
                    external_is_evidence=True,
                )
            )
        else:
            warnings.append(
                {
                    "code": "derived_transform_has_no_local_source_uri",
                    "message": f"{edge.edge_id} source is provenance-only",
                    "source_id": source.source_id,
                }
            )
    for box in (
        *(item.box3d for item in scene.world_objects),
        *(item.box3d for agent in scene.agents for item in agent.local_objects),
    ):
        if box.frame_id not in graph_frames:
            errors.append(
                {
                    "code": "annotation_frame_absent_from_graph",
                    "message": f"Native box frame {box.frame_id!r} is absent from graph",
                }
            )

    annotations = _annotation_evidence(scene, roots=roots, errors=errors)
    raw_camera_view_census = camera_census.audit_scene(
        scene,
        binding,
        release_roots={root.role: root.path for root in roots},
    )
    errors.extend(raw_camera_view_census["errors"])
    missing_assets = [
        {
            "expected_ref": item.expected_ref,
            "asset_kind": item.asset_kind,
            "state": _enum_value(item.state),
            "integrity_exception_id": item.integrity_exception_id,
        }
        for item in scene.missing_raw_assets
    ]
    return {
        "scene_uid": scene.scene_uid,
        "sequence_uid": scene.sequence_uid,
        "split": scene.split,
        "frame_index": scene.frame_index,
        "reference_timestamp": scene.reference_timestamp,
        "receiver_id": scene.receiver_id,
        "cooperation_mode": _enum_value(scene.cooperation_mode),
        "adapter_id": scene.provenance.adapter_id,
        "adapter_version": scene.provenance.adapter_version,
        "raw_sample_id": scene.provenance.dataset.raw_sample_id,
        "raw_record_ids": dict(scene.provenance.raw_record_ids),
        "raw_layout_id": scene.provenance.dataset.raw_layout_variant.layout_id,
        "agents": agent_rows,
        "modality_counts": dict(sorted(modality_counts.items())),
        "observations": observations,
        "transform_count": len(transforms),
        "transforms": transforms,
        "required_calibration_assets": calibration_assets,
        "annotations": annotations,
        "raw_camera_view_census": raw_camera_view_census,
        "approved_or_declared_missing_raw_assets": missing_assets,
        "errors": errors,
        "warnings": warnings,
        "training_blockers": training_blockers,
        "training_ready": not training_blockers,
        "outcome": "pass" if not errors else "fail",
    }


def _root_evidence(root: ReleaseRoot) -> dict[str, object]:
    exists = root.path.is_dir()
    children: list[dict[str, object]] = []
    if exists:
        try:
            selected = sorted(root.path.iterdir(), key=lambda item: item.name)[:64]
        except OSError:
            selected = []
        children = [
            {
                "name": item.name,
                "kind": "directory" if item.is_dir() else "file",
            }
            for item in selected
        ]
    return {
        "role": root.role,
        "absolute_path": str(root.path),
        "is_directory": exists,
        "bounded_immediate_children": children,
    }


def audit_prepared_catalogs(
    catalogs: Sequence[PreparedProductionCatalog],
    bindings: Mapping[str, ProductionComponentBinding],
    *,
    dataset_root: str | Path,
    reference_root: str | Path,
) -> dict[str, object]:
    """Audit bounded production samples and return deterministic JSON evidence."""

    if not catalogs:
        raise ContractValidationError("Dataset-structure QA requires catalogs")
    if len({item.component_id for item in catalogs}) != len(catalogs):
        raise ContractValidationError("Dataset-structure QA components must be unique")
    components: list[dict[str, object]] = []
    total_samples = 0
    total_errors = 0
    total_training_blockers = 0
    camera_census = RawCameraViewCensus()
    for catalog in catalogs:
        try:
            binding = bindings[catalog.component_id]
        except KeyError as error:
            raise ContractValidationError(
                f"No frozen binding for {catalog.component_id}"
            ) from error
        roots = component_release_roots(
            binding,
            dataset_root=dataset_root,
            reference_root=reference_root,
        )
        root_rows = [_root_evidence(root) for root in roots]
        component_errors: list[dict[str, object]] = []
        for row in root_rows:
            if not row["is_directory"]:
                component_errors.append(
                    {
                        "code": "release_root_missing",
                        "message": "Declared production release root is absent",
                        "root_role": row["role"],
                        "absolute_path": row["absolute_path"],
                    }
                )
        samples: list[dict[str, object]] = []
        for ref in catalog.local_refs:
            window = catalog.local_rows[ref.sample_uid]
            scenes = tuple(item for item in window.scenes if item is not None)
            if not scenes:
                raise ContractValidationError("Prepared physical sample has no scene")
            scene = scenes[-1]
            scene_row = _scene_evidence(
                scene,
                roots=roots,
                expected_profile=binding.profile,
                binding=binding,
                camera_census=camera_census,
            )
            total_errors += len(scene_row["errors"])
            total_training_blockers += len(scene_row["training_blockers"])
            samples.append(
                {
                    "sample_uid": ref.sample_uid,
                    "native_sequence_uid": ref.sequence_uid,
                    "chronological_index": ref.chronological_index,
                    "context_scene_uids": [item.scene_uid for item in scenes],
                    "current_scene": scene_row,
                    "outcome": scene_row["outcome"],
                }
            )
        total_samples += len(samples)
        total_errors += len(component_errors)
        components.append(
            {
                "component_id": binding.component_id,
                "dataset_id": binding.dataset_id,
                "product": binding.product,
                "profile": binding.profile,
                "catalog_scheme": catalog.preparation.get("catalog_scheme"),
                "post_overlay_enumerated_count": catalog.preparation.get(
                    "post_overlay_train_catalog_count"
                ),
                "selected_sample_count": len(samples),
                "release_roots": root_rows,
                "samples": samples,
                "errors": component_errors,
                "training_blocker_count": sum(
                    len(item["current_scene"]["training_blockers"])
                    for item in samples
                ),
                "training_ready": all(
                    item["current_scene"]["training_ready"] for item in samples
                ),
                "outcome": (
                    "pass"
                    if not component_errors
                    and all(item["outcome"] == "pass" for item in samples)
                    else "fail"
                ),
            }
        )
    payload: dict[str, object] = {
        "schema_version": DATASET_STRUCTURE_QA_SCHEMA,
        "policy_id": DATASET_STRUCTURE_QA_POLICY,
        "manifest_digest_scheme": DATASET_STRUCTURE_QA_DIGEST_SCHEME,
        "manifest_digest": None,
        "read_only": True,
        "dataset_root": str(Path(dataset_root).resolve()),
        "reference_root": str(Path(reference_root).resolve()),
        "component_ids": [item["component_id"] for item in components],
        "component_count": len(components),
        "sample_count": total_samples,
        "error_count": total_errors,
        "training_blocker_count": total_training_blockers,
        "training_ready": total_training_blockers == 0,
        "outcome": "pass" if total_errors == 0 else "fail",
        "components": components,
        "limitations": [
            "This is a bounded audit of deterministic production-selected train samples, not an exhaustive release census.",
            "Image headers and point-cloud file existence/size are inspected; full image and LiDAR payload bodies are not decoded by this structural pass.",
            "The raw camera-view census independently reopens selected native metadata and same-frame directory associations; it is bounded to selected samples rather than an exhaustive release-wide camera inventory.",
            "A passing acceptance artifact requires running every frozen physical component against the complete official Aurora dataset and pinned reference roots.",
            "Visual projection correctness remains a separate geometry-QA gate; structural validity alone cannot prove semantic alignment.",
        ],
    }
    canonical = json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).encode("utf-8")
    payload["manifest_digest"] = hashlib.sha256(canonical).hexdigest()
    verify_dataset_structure_digest(payload)
    return payload


def verify_dataset_structure_digest(manifest: Mapping[str, object]) -> str:
    """Verify the canonical semantic digest embedded in a structure report."""

    recorded = manifest.get("manifest_digest")
    if (
        manifest.get("manifest_digest_scheme") != DATASET_STRUCTURE_QA_DIGEST_SCHEME
        or not isinstance(recorded, str)
        or len(recorded) != 64
        or any(character not in "0123456789abcdef" for character in recorded)
    ):
        raise ContractValidationError("Dataset-structure manifest digest is malformed")
    preimage = dict(manifest)
    preimage["manifest_digest"] = None
    canonical = json.dumps(
        preimage,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).encode("utf-8")
    observed = hashlib.sha256(canonical).hexdigest()
    if observed != recorded:
        raise ContractValidationError("Dataset-structure manifest digest differs")
    return recorded


def write_dataset_structure_qa(
    manifest: Mapping[str, object], output_path: str | Path
) -> Path:
    """Write one report outside the raw roots; raw datasets remain untouched."""

    verify_dataset_structure_digest(manifest)
    target = Path(output_path).resolve()
    for field in ("dataset_root", "reference_root"):
        raw_root = manifest.get(field)
        if not isinstance(raw_root, str) or not raw_root:
            continue
        try:
            target.relative_to(Path(raw_root).resolve())
        except ValueError:
            pass
        else:
            raise ContractValidationError(
                f"Dataset-structure QA output must be outside {field}"
            )
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(manifest, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return target


__all__ = [
    "DATASET_STRUCTURE_QA_POLICY",
    "DATASET_STRUCTURE_QA_SCHEMA",
    "DATASET_STRUCTURE_QA_DIGEST_SCHEME",
    "ReleaseRoot",
    "audit_prepared_catalogs",
    "component_release_roots",
    "verify_dataset_structure_digest",
    "write_dataset_structure_qa",
]
