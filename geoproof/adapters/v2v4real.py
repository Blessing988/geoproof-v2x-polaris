"""Canonical adapter for the observed V2V4Real OPV2V-format LiDAR release."""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
import json
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

from geoproof.adapters.opencood_family import (
    annotation_row_provenance,
    associate_frame_local_object,
    derive_capabilities,
    local_annotation,
    metadata_encoding,
    payload_provenance,
    raw_ref,
    reference_frame_tokens,
    require_payload,
    require_transform4,
    sorted_agent_roots,
    sorted_scenario_roots,
    validate_split_request,
)
from geoproof.contracts.v1_4_1 import (
    AgentAvailability,
    AgentFrame,
    AgentRole,
    AnnotationCount,
    AnnotationPolicy,
    AnnotationScope,
    AnnotationUnit,
    Box3D,
    CalibrationDescriptor,
    ClassScope,
    ClassScopeStatus,
    CooperationMode,
    CooperativeScene,
    DatasetVariantProvenance,
    EvaluationProtocol,
    GroundTruthAvailability,
    GroundTruthState,
    IntegrityClassification,
    IntegrityException,
    LocalObjectAnnotation,
    ManifestRecordGranularity,
    Orientation3D,
    ProvenanceRef,
    RawLayoutVariant,
    ReceiverSourceKind,
    ReviewStatus,
    SceneProvenance,
    SensorDescriptor,
    SensorModality,
    SensorObservation,
    SupervisionOrigin,
    SynchronizationDescriptor,
    TemporalRegime,
    TransformEdge,
    TransformGraphSnapshot,
    WorldObject,
)
from geoproof.data.layouts import RawLayoutRegistry
from geoproof.data.receivers import select_explicit_receiver
from geoproof.data.splits import native_directory_split
from geoproof.exceptions import (
    AdapterValidationError,
    MissingAssetError,
    TransformGraphError,
)
from geoproof.geometry.se3 import (
    as_transform,
    matrix_to_tuple,
    opencood_pose_to_world,
    quaternion_xyzw_to_rotation,
    rotation_to_quaternion_xyzw,
)
from geoproof.geometry.so3 import (
    SO3_PROJECTION_METHOD,
    SO3_PROJECTION_VERSION,
    nearest_proper_rotation,
)
from geoproof.metadata.safe_yaml import DecodedYaml, load_bounded_yaml
from geoproof.overlays.engine import OverlayBundle

ADAPTER_ID = "geoproof.adapters.v2v4real"
ADAPTER_VERSION = "1.3.0"
BOX_CANONICALIZATION_POLICY_ID = (
    "geoproof-v2v4real-agent-lidar-box-to-world-v1"
)
LAYOUT_ID = "v2v4real.opencood.lidar_only.observed.v1"
VARIANT = "opv2v_format_lidar_only_observed"
SPLIT_NAMES = ("train", "val", "test")
REFERENCE_COMMIT = "5a821e13753bafc611f95c47bc1a306acdcb0f7c"
LEAKAGE_SCENARIO = "testoutput_CAV_data_2022-03-15-09-54-40_0"
TAIL_MASK_SCENARIO = "testoutput_CAV_data_2022-03-15-15-20-01_0"
TAIL_MASK_FRAMES = frozenset(f"{index:06d}" for index in range(409, 427))
BOX_CENTER_ATOL = 1e-3
BOX_SIZE_ATOL = 1e-3
BOX_ORIENTATION_ATOL = 1e-5
ROTATION_POLICY_VERSION = "1.0.1"
ROTATION_CENSUS_JOB_ID = (
    "8745031.aurora-pbs-0001.hostmgmt.cm.aurora.alcf.anl.gov"
)
ROTATION_CENSUS_RESULT_SHA256 = (
    "bbd160530b4884c28f7b8d73be198f5b52f9dfbbe3960c24623e2509692ae3c1"
)
ROTATION_CENSUS_RECORD_SET_SHA256 = (
    "67eab5dbf754c4acbd23ee2813967bf8b9bee5365787dde23764004861413231"
)
ROTATION_CANONICAL_DECIMALS = 12
ROTATION_APPROXIMATION_BOUNDS = {
    "determinant_abs_deviation": 2.0e-6,
    "rrt_identity_max_abs": 2.0e-6,
    "rrt_identity_frobenius": 2.5e-6,
    "rrt_identity_spectral": 2.0e-6,
    "singular_value_max_abs_deviation": 1.0e-6,
    "nearest_so3_distance_max_abs": 7.5e-7,
    "nearest_so3_distance_frobenius": 1.1e-6,
    "nearest_so3_distance_spectral": 1.0e-6,
    "homogeneous_last_row_max_abs_deviation": 0.0,
}
EXTENT_DIMENSION_NAMES = ("extent_x", "extent_y", "extent_z")
EXTENT_POLICY_VERSION = "1.0.0"
EXTENT_CENSUS_JOB_ID = "8745351.aurora-pbs-0001.hostmgmt.cm.aurora.alcf.anl.gov"
EXTENT_CENSUS_RESULT_SHA256 = (
    "1205d2e49a26e5891f763d3b8e2c6a67c43c6d27ffa58c2ee5bfbbfff40b43a9"
)
EXTENT_CENSUS_RECORD_SET_SHA256 = (
    "7a6f8dbf57e41d8862da363a9ee98bf07c0f558a56e1a93b234c089f582aa14b"
)
RAW_ANNOTATION_SCOPE = "all raw native per-agent YAML vehicle rows"
VALID_ANNOTATION_SCOPE = (
    "native per-agent YAML vehicle rows with finite strictly positive extents"
)
QUARANTINED_ANNOTATION_SCOPE = (
    "native per-agent YAML vehicle rows quarantined for non-positive physical extent"
)
INTEGRITY_SAFE_EVALUATION_PROTOCOL = (
    "V2V4Real GeoProof integrity-safe cooperative 3D object detection"
)
INTEGRITY_SAFE_EVALUATION_ROUTE = (
    "GeoProof integrity-safe canonical evaluation: physically invalid native extent "
    "rows are explicitly quarantined and excluded from canonical ground truth; "
    "metrics must be labeled integrity-filtered/corrected"
)
OFFICIAL_REFERENCE_EVALUATION_ROUTE = (
    "Official V2V4Real reference evaluation: export predictions to the pinned "
    f"ucla-mobility/V2V4Real evaluator at {REFERENCE_COMMIT}, which retains its "
    "native ground-truth behavior; this is the only official-comparability route"
)


class V2V4RealReceiverPolicy(str, Enum):
    PINNED_REFERENCE = "pinned_reference"
    GEOPROOF_EXPERIMENTAL = "geoproof_experimental"


@dataclass(frozen=True, slots=True)
class _ResolvedPose:
    transform: np.ndarray
    supervision_origin: SupervisionOrigin
    calibration_method: str
    provenance: tuple[ProvenanceRef, ...]
    classification: str


@dataclass(frozen=True, slots=True)
class _AgentAnnotationResult:
    local_objects: tuple[LocalObjectAnnotation, ...]
    integrity_exceptions: tuple[IntegrityException, ...]
    raw_row_count: int
    rejected_associations: tuple[tuple[str, str, str, str], ...]


@dataclass(frozen=True, slots=True)
class V2V4RealAdapterConfig:
    dataset_root: Path
    dataset_root_identity: str
    receiver_by_scenario: Mapping[str, str]
    overlays: OverlayBundle
    receiver_policy: V2V4RealReceiverPolicy = (
        V2V4RealReceiverPolicy.GEOPROOF_EXPERIMENTAL
    )
    hash_payloads: bool = False
    expected_layout_id: str = LAYOUT_ID

    def __post_init__(self) -> None:
        object.__setattr__(self, "dataset_root", Path(self.dataset_root).resolve())
        object.__setattr__(self, "receiver_by_scenario", dict(self.receiver_by_scenario))
        if not self.dataset_root_identity:
            raise AdapterValidationError("dataset_root_identity is mandatory")
        if not self.receiver_by_scenario:
            raise AdapterValidationError(
                "receiver_by_scenario is mandatory; receiver inference is forbidden"
            )


def v2v4real_layout_descriptor() -> RawLayoutVariant:
    return RawLayoutVariant(
        layout_id=LAYOUT_ID,
        dataset_id="V2V4Real",
        release_id="V2V4Real-observed-OPV2V-format-LiDAR-only",
        description=(
            "Observed split/scenario/vehicle/frame.{yaml,pcd} release. The broader "
            "paper describes cameras/maps, but those modalities are not present in "
            "this registered raw root."
        ),
        native_format="bounded Python/NumPy-tagged YAML + PCD",
        authoritative_root_roles=("cooperative_payload",),
        detector_version="1.0.0",
        source_reference=ProvenanceRef(
            source_id="ucla-mobility/V2V4Real",
            uri="https://github.com/ucla-mobility/V2V4Real",
            revision=REFERENCE_COMMIT,
            note="Pinned official OPV2V-format loader and box projection semantics",
        ),
    )


class V2V4RealAdapter:
    def __init__(self, config: V2V4RealAdapterConfig) -> None:
        self.config = config
        self._registry = RawLayoutRegistry()
        self._registry.register(v2v4real_layout_descriptor(), adapter_id=ADAPTER_ID)
        self._layout = self._registry.require(
            config.expected_layout_id, adapter_id=ADAPTER_ID
        ).descriptor
        self._validate_root()
        self._decoder_policy_digest = self._required_overlay_digest(
            "python_tagged_yaml_policy_v1"
        )
        integrity_matches = [
            document
            for document in config.overlays.documents_for("V2V4Real", VARIANT)
            if document.overlay_id == "v2v4real_integrity_v1"
        ]
        if len(integrity_matches) != 1:
            raise AdapterValidationError(
                "Exactly one v2v4real_integrity_v1 overlay is required"
            )
        self._integrity_overlay = integrity_matches[0]
        self._integrity_overlay_digest = self._integrity_overlay.digest.sha256
        self._validate_rotation_derivation_policy()
        self._validate_extent_integrity_policy()

    def _validate_root(self) -> None:
        if not self.config.dataset_root.is_dir():
            raise AdapterValidationError(
                f"V2V4Real root does not exist: {self.config.dataset_root}"
            )
        present = [
            split
            for split in SPLIT_NAMES
            if (self.config.dataset_root / split).is_dir()
        ]
        if not present:
            raise AdapterValidationError("Unknown V2V4Real layout: no native split exists")
        unexpected = sorted(
            path.name
            for path in self.config.dataset_root.iterdir()
            if path.is_dir() and path.name not in SPLIT_NAMES
        )
        if unexpected:
            raise AdapterValidationError(
                f"Unknown directories at registered V2V4Real root: {unexpected}"
            )

    def _required_overlay_digest(self, overlay_id: str) -> str:
        matches = [
            document.digest.sha256
            for document in self.config.overlays.documents_for("V2V4Real", VARIANT)
            if document.overlay_id == overlay_id
        ]
        if len(matches) != 1:
            raise AdapterValidationError(
                f"Exactly one {overlay_id} overlay is required for V2V4Real"
            )
        return matches[0]

    def _validate_rotation_derivation_policy(self) -> None:
        policy = self._integrity_overlay.payload.get("rotation_derivation_policy")
        if not isinstance(policy, Mapping):
            raise AdapterValidationError(
                "v2v4real_integrity_v1 lacks rotation_derivation_policy"
            )
        census = policy.get("census_evidence")
        bounds = policy.get("bounded_approximation_maxima")
        derivation = policy.get("derivation")
        expected_census = {
            "pbs_job_id": ROTATION_CENSUS_JOB_ID,
            "result_sha256": ROTATION_CENSUS_RESULT_SHA256,
            "record_set_sha256": ROTATION_CENSUS_RECORD_SET_SHA256,
            "strict_validator": (
                "Dataset Contract v1.4.1 absolute rotation/determinant tolerance "
                "1e-6 and homogeneous-row tolerance 1e-9; rtol=0"
            ),
            "native_pose_records": 19710,
            "strict_se3_accepted": 16760,
            "strict_se3_rejected": 2950,
            "eligible_non_strict_pose_records": 2815,
            "eligible_non_strict_scenes": 2606,
            "decode_or_shape_failures": 0,
            "observed_outliers": 0,
        }
        expected_derivation = {
            "method": SO3_PROJECTION_METHOD,
            "method_version": SO3_PROJECTION_VERSION,
            "determinant_correction": "U diag(1,1,sign(det(UV^T))) V^T",
            "require_positive_native_determinant": True,
            "translation_policy": "copy native translation exactly",
            "canonical_rotation_decimal_places": ROTATION_CANONICAL_DECIMALS,
            "transform_graph_supervision_origin": "derived_geometry",
            "outlier_action": "fail closed; quarantine rather than project",
        }
        if (
            policy.get("policy_version") != ROTATION_POLICY_VERSION
            or not isinstance(census, Mapping)
            or dict(census) != expected_census
            or not isinstance(bounds, Mapping)
            or dict(bounds) != ROTATION_APPROXIMATION_BOUNDS
            or not isinstance(derivation, Mapping)
            or dict(derivation) != expected_derivation
        ):
            raise AdapterValidationError(
                "v2v4real_integrity_v1 rotation policy differs from the "
                "complete approved census envelope"
            )

    def _validate_extent_integrity_policy(self) -> None:
        policy = self._integrity_overlay.payload.get(
            "native_annotation_extent_integrity_policy"
        )
        if not isinstance(policy, Mapping):
            raise AdapterValidationError(
                "v2v4real_integrity_v1 lacks native annotation extent policy"
            )
        expected_census = {
            "pbs_job_id": EXTENT_CENSUS_JOB_ID,
            "result_sha256": EXTENT_CENSUS_RESULT_SHA256,
            "complete_row_record_set_sha256": EXTENT_CENSUS_RECORD_SET_SHA256,
            "native_yaml_candidates": 19710,
            "total_raw_native_annotation_rows": 213731,
            "valid_native_annotation_rows": 213681,
            "malformed_non_positive_annotation_rows": 50,
            "other_malformed_extent_annotation_rows": 0,
            "yaml_or_row_decode_failures": 0,
            "malformed_class_counts": {"Pedestrian": 49, "Truck": 1},
        }
        expected_action = {
            "validity_rule": "every native extent component must be finite and > 0",
            "invalid_row_disposition": (
                "exact row-level IntegrityException; preserve raw row provenance; "
                "omit LocalObjectAnnotation and canonical geometry"
            ),
            "scene_disposition": (
                "retain scene, LiDAR, poses, transforms, and independently valid rows"
            ),
            "forbidden_repairs": ("abs", "clamp", "replace", "synthesize"),
            "training_disposition": (
                "exclude from geometric targets and losses; never background, "
                "negative supervision, intentional missingness, or modality dropout"
            ),
        }
        expected_upstream = {
            "repository": "ucla-mobility/V2V4Real",
            "commit": REFERENCE_COMMIT,
            "raw_loader": "opencood/data_utils/datasets/basedataset.py:reform_param",
            "box_generation": (
                "opencood/utils/box_utils.py:project_world_objects -> create_bbx "
                "-> corner_to_center"
            ),
            "behavior": (
                "Pedestrian rows are filtered before box creation. Other extents are "
                "passed unchanged into create_bbx; there is no explicit validation, "
                "clamp, or abs(extent), while corner distances/height abs indirectly "
                "produce positive size magnitudes."
            ),
        }
        if (
            policy.get("policy_version") != EXTENT_POLICY_VERSION
            or policy.get("physical_validity_rule")
            != "all three native extent components must be finite and > 0"
            or not isinstance(policy.get("census_evidence"), Mapping)
            or dict(policy["census_evidence"]) != expected_census
            or not isinstance(policy.get("canonical_action"), Mapping)
            or dict(policy["canonical_action"]) != expected_action
            or not isinstance(policy.get("pinned_upstream_behavior"), Mapping)
            or dict(policy["pinned_upstream_behavior"]) != expected_upstream
            or policy.get("integrity_safe_evaluation_route")
            != INTEGRITY_SAFE_EVALUATION_ROUTE
            or policy.get("official_reference_evaluation_route")
            != OFFICIAL_REFERENCE_EVALUATION_ROUTE
        ):
            raise AdapterValidationError(
                "v2v4real_integrity_v1 extent policy differs from the complete "
                "approved native-row census and disposition"
            )

    @staticmethod
    def _resolve_pose(
        native_matrix: np.ndarray, *, source: ProvenanceRef
    ) -> _ResolvedPose:
        native = np.asarray(native_matrix, dtype=np.float64)
        try:
            strict = as_transform(native)
        except TransformGraphError as strict_error:
            rotation = native[:3, :3]
            projection = nearest_proper_rotation(rotation)
            identity_error = rotation @ rotation.T - np.eye(3, dtype=np.float64)
            metrics = {
                "determinant_abs_deviation": abs(
                    projection.determinant_before - 1.0
                ),
                "rrt_identity_max_abs": float(np.max(np.abs(identity_error))),
                "rrt_identity_frobenius": float(
                    np.linalg.norm(identity_error, ord="fro")
                ),
                "rrt_identity_spectral": float(
                    np.linalg.norm(identity_error, ord=2)
                ),
                "singular_value_max_abs_deviation": max(
                    abs(value - 1.0) for value in projection.singular_values
                ),
                "nearest_so3_distance_max_abs": projection.distance_max_abs,
                "nearest_so3_distance_frobenius": projection.distance_frobenius,
                "nearest_so3_distance_spectral": projection.distance_spectral,
                "homogeneous_last_row_max_abs_deviation": float(
                    np.max(
                        np.abs(
                            native[3]
                            - np.asarray((0.0, 0.0, 0.0, 1.0), dtype=np.float64)
                        )
                    )
                ),
            }
            violations = {
                key: {"observed": value, "maximum": ROTATION_APPROXIMATION_BOUNDS[key]}
                for key, value in metrics.items()
                if value > ROTATION_APPROXIMATION_BOUNDS[key]
            }
            if projection.determinant_before <= 0.0:
                violations["positive_native_determinant"] = {
                    "observed": projection.determinant_before,
                    "minimum_exclusive": 0.0,
                }
            if projection.determinant_correction != 1.0:
                violations["determinant_correction"] = {
                    "observed": projection.determinant_correction,
                    "required": 1.0,
                }
            if violations:
                raise AdapterValidationError(
                    "V2V4Real native pose is outside the complete-census "
                    f"approximation envelope and is quarantined: {source.uri}; "
                    f"violations={json.dumps(violations, sort_keys=True)}"
                ) from strict_error

            canonical_rotation = np.round(
                projection.rotation, decimals=ROTATION_CANONICAL_DECIMALS
            )
            canonical_rotation[canonical_rotation == 0.0] = 0.0
            derived = native.copy()
            derived[:3, :3] = canonical_rotation
            if not np.array_equal(derived[:3, 3], native[:3, 3]):
                raise AdapterValidationError(
                    "V2V4Real nearest-SO(3) derivation changed native translation"
                )
            derived = as_transform(derived)
            derivation_note = json.dumps(
                {
                    "classification": "bounded_native_rotation_approximation",
                    "raw_native_transform_4x4": [
                        [float(value) for value in row] for row in native
                    ],
                    "strict_validator_error": str(strict_error),
                    "metrics": metrics,
                    "approved_maxima": ROTATION_APPROXIMATION_BOUNDS,
                    "projection": {
                        "method": SO3_PROJECTION_METHOD,
                        "method_version": SO3_PROJECTION_VERSION,
                        "singular_values": list(projection.singular_values),
                        "determinant_before": projection.determinant_before,
                        "determinant_after": projection.determinant_after,
                        "determinant_correction": projection.determinant_correction,
                        "canonical_rotation_decimal_places": (
                            ROTATION_CANONICAL_DECIMALS
                        ),
                        "translation_unchanged": True,
                    },
                    "census_evidence": {
                        "pbs_job_id": ROTATION_CENSUS_JOB_ID,
                        "result_sha256": ROTATION_CENSUS_RESULT_SHA256,
                        "record_set_sha256": ROTATION_CENSUS_RECORD_SET_SHA256,
                    },
                },
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            )
            derived_source = ProvenanceRef(
                source_id="GeoProof.V2V4Real.nearest_so3_pose_derivation",
                uri=source.uri,
                revision=f"{SO3_PROJECTION_VERSION};policy={ROTATION_POLICY_VERSION}",
                sha256=source.sha256,
                note=derivation_note,
            )
            return _ResolvedPose(
                transform=derived,
                supervision_origin=SupervisionOrigin.DERIVED_GEOMETRY,
                calibration_method=(
                    "derived from native V2V4Real lidar_pose by the complete-census "
                    "bounded SVD nearest-proper-SO(3) policy; native translation copied "
                    "exactly; raw approximate matrix retained in provenance"
                ),
                provenance=(source, derived_source),
                classification="bounded_approximation_derived_so3",
            )
        return _ResolvedPose(
            transform=strict,
            supervision_origin=SupervisionOrigin.NATIVE,
            calibration_method=(
                "native V2V4Real 4x4 lidar_pose matrix; pinned official "
                "matrix-to-matrix transform convention"
            ),
            provenance=(source,),
            classification="strict_native",
        )

    def iter_scene_keys(
        self, *, splits: Iterable[str] | None = None
    ) -> Iterable[tuple[str, str, str]]:
        requested = validate_split_request(splits, SPLIT_NAMES, dataset_id="V2V4Real")
        for split in requested:
            for scenario_root in sorted_scenario_roots(self.config.dataset_root, split):
                if scenario_root.name == LEAKAGE_SCENARIO:
                    continue
                receiver_id = self._receiver_id(scenario_root.name, scenario_root)
                for frame_token in reference_frame_tokens(scenario_root, receiver_id):
                    if self._tail_masked(split, scenario_root.name, frame_token):
                        continue
                    yield split, scenario_root.name, frame_token

    def load_scene(
        self, *, split: str, scenario_id: str, frame_token: str
    ) -> CooperativeScene:
        if split not in SPLIT_NAMES:
            raise AdapterValidationError(f"Unknown native V2V4Real split {split!r}")
        if scenario_id == LEAKAGE_SCENARIO:
            raise AdapterValidationError(
                "V2V4Real leakage overlay quarantines both copies of scenario "
                f"{LEAKAGE_SCENARIO} before sampling"
            )
        if self._tail_masked(split, scenario_id, frame_token):
            raise AdapterValidationError(
                f"V2V4Real validation-tail overlay masks {scenario_id}/{frame_token}"
            )
        scenario_root = self.config.dataset_root / split / scenario_id
        if not scenario_root.is_dir():
            raise AdapterValidationError(f"Missing V2V4Real scenario {scenario_root}")
        agent_roots = sorted_agent_roots(scenario_root)
        if len(agent_roots) != 2:
            raise AdapterValidationError(
                f"V2V4Real observed release requires two physical vehicles; "
                f"found {len(agent_roots)} in {scenario_root}"
            )
        receiver_id = self._receiver_id(scenario_id, scenario_root)
        if frame_token not in reference_frame_tokens(scenario_root, receiver_id):
            raise AdapterValidationError(
                f"Frame {frame_token!r} is outside pinned reference-agent sampling "
                f"for {scenario_id}"
            )

        decoded_by_agent: dict[str, tuple[Path, DecodedYaml]] = {}
        for agent_root in agent_roots:
            metadata_path = agent_root / f"{frame_token}.yaml"
            if not metadata_path.is_file() or metadata_path.stat().st_size <= 0:
                raise MissingAssetError(
                    f"Missing synchronized V2V4Real metadata {metadata_path}"
                )
            decoded = load_bounded_yaml(metadata_path)
            if not isinstance(decoded.value, Mapping):
                raise AdapterValidationError(f"Metadata is not a mapping: {metadata_path}")
            decoded_by_agent[agent_root.name] = (metadata_path, decoded)

        roles = {agent_id: AgentRole.VEHICLE for agent_id in decoded_by_agent}
        selection = self._receiver_selection(split, roles, receiver_id)
        frames: set[str] = {"world"}
        edges: list[TransformEdge] = []
        agent_frames: list[AgentFrame] = []
        canonical: dict[str, WorldObject] = {}
        pose_classifications: dict[str, str] = {}
        raw_rows = 0
        valid_rows = 0
        malformed_rows = 0
        integrity_exceptions: list[IntegrityException] = []
        rejected_associations: list[tuple[str, str, str, str]] = []
        metadata_by_agent = {
            agent_id: decoded.value
            for agent_id, (_, decoded) in decoded_by_agent.items()
        }
        for agent_id in sorted(decoded_by_agent):
            metadata_path, decoded = decoded_by_agent[agent_id]
            metadata = decoded.value
            source = ProvenanceRef(
                source_id="V2V4Real.raw_yaml",
                uri=raw_ref(
                    self.config.dataset_root, metadata_path, dataset_id="V2V4Real"
                ),
                sha256=decoded.source_sha256,
            )
            resolved_pose = self._resolve_pose(
                require_transform4(metadata, metadata_path), source=source
            )
            pose_world = resolved_pose.transform
            pose_classifications[agent_id] = resolved_pose.classification
            frame_id = f"agent:{agent_id}:lidar"
            frames.add(frame_id)
            calibration = CalibrationDescriptor(
                calibration_id=(
                    f"{split}:{scenario_id}:{frame_token}:{agent_id}:lidar_to_world"
                ),
                source_frame=frame_id,
                target_frame="world",
                transform_4x4=matrix_to_tuple(pose_world),
                calibration_method=resolved_pose.calibration_method,
                calibration_timestamp=None,
                is_static=False,
                nominal_accuracy=None,
                covariance_6x6=None,
                covariance_known=False,
                source_reference=resolved_pose.provenance[-1],
            )
            edges.append(
                TransformEdge(
                    edge_id=calibration.calibration_id,
                    calibration=calibration,
                    timestamp=None,
                    is_nominal=False,
                    supervision_origin=resolved_pose.supervision_origin,
                )
            )
            lidar_path = scenario_root / agent_id / f"{frame_token}.pcd"
            require_payload(lidar_path, "LiDAR", dataset_id="V2V4Real")
            synchronization = SynchronizationDescriptor(
                reference_clock=None,
                temporal_regime=TemporalRegime.SEQUENTIAL,
                hardware_synced=None,
                posthoc_matched=False,
                nominal_rate_hz=None,
                sensor_timestamp=None,
                annotation_timestamp=None,
                reference_timestamp=None,
                delta_t_seconds=None,
                pairing_time_error_seconds=None,
                frame_offset=0,
                sync_quality=None,
            )
            encoding = metadata_encoding(
                decoded,
                encoding_id="v2v4real-yaml-audited-python-tags-v1",
                decoder_policy_digest=self._decoder_policy_digest,
            )
            sensor = SensorObservation(
                observation_id=(
                    f"{split}:{scenario_id}:{frame_token}:{agent_id}:lidar"
                ),
                sensor_id="lidar",
                agent_id=agent_id,
                modality=SensorModality.LIDAR,
                data_ref=raw_ref(
                    self.config.dataset_root, lidar_path, dataset_id="V2V4Real"
                ),
                frame_id=frame_id,
                synchronization=synchronization,
                descriptor=SensorDescriptor(
                    point_feature_schema=("x", "y", "z", "intensity"),
                    metadata_mask={"point_feature_schema": True},
                ),
                intrinsic=None,
                extrinsic_sensor_to_agent=None,
                unsafe_or_opaque_metadata_encoding=encoding,
                provenance=(
                    payload_provenance(
                        self.config.dataset_root,
                        lidar_path,
                        "V2V4Real.raw_lidar",
                        dataset_id="V2V4Real",
                        hash_payload=self.config.hash_payloads,
                    ),
                    source,
                ),
            )
            annotations = self._objects_for_agent(
                canonical,
                metadata=metadata,
                metadata_by_agent=metadata_by_agent,
                pose_world=pose_world,
                split=split,
                scenario_id=scenario_id,
                frame_token=frame_token,
                agent_id=agent_id,
                source=source,
            )
            raw_rows += annotations.raw_row_count
            valid_rows += len(annotations.local_objects)
            malformed_rows += len(annotations.integrity_exceptions)
            integrity_exceptions.extend(annotations.integrity_exceptions)
            rejected_associations.extend(annotations.rejected_associations)
            agent_frames.append(
                AgentFrame(
                    agent_id=agent_id,
                    role=AgentRole.VEHICLE,
                    is_receiver=agent_id == selection.receiver_id,
                    agent_timestamp=None,
                    pose_frame_id=frame_id,
                    pose_world=matrix_to_tuple(pose_world),
                    pose_covariance=None,
                    pose_covariance_known=False,
                    sensors=(sensor,),
                    local_objects=annotations.local_objects,
                    availability=AgentAvailability(True, None),
                    provenance=resolved_pose.provenance,
                )
            )

        if raw_rows != valid_rows + malformed_rows:
            raise AdapterValidationError(
                "V2V4Real annotation integrity accounting is not exhaustive"
            )
        _record_rejected_canonical_support(canonical, rejected_associations)

        world_objects = tuple(canonical[key] for key in sorted(canonical))
        scope = AnnotationScope(
            classes={
                "vehicle": ClassScope(
                    canonical_class="vehicle",
                    status=ClassScopeStatus.EXHAUSTIVE,
                    range_m=None,
                    notes=(
                        "All native V2V4Real vehicle subclasses are preserved in "
                        "raw_class and mapped to the official detection super-class."
                    ),
                )
            },
            ontology_version="geoproof-v2x-ontology-v1",
        )
        return CooperativeScene(
            scene_uid=f"V2V4Real:{split}:{scenario_id}:{frame_token}",
            split=split,
            sequence_uid=f"V2V4Real:{split}:{scenario_id}",
            frame_index=int(frame_token) if frame_token.isdigit() else None,
            reference_timestamp=None,
            receiver_id=selection.receiver_id,
            receiver_role=selection.receiver_role,
            cooperation_mode=CooperationMode.V2V,
            agents=tuple(agent_frames),
            world_objects=world_objects,
            transform_graph=TransformGraphSnapshot(
                frames=tuple(sorted(frames)), edges=tuple(edges)
            ),
            derived_observations=(),
            map_data=None,
            traffic_signals=(),
            trajectories=None,
            annotation_scope=scope,
            annotation_policy=AnnotationPolicy(
                exhaustive_classes=("vehicle",),
                class_mapping_version="v2v4real-to-geoproof-v1",
                min_visibility_requirement=None,
                min_lidar_points_requirement=None,
                camera_visible_zero_lidar_allowed=None,
                occlusion_annotated=False,
                truncation_annotated=False,
                full_orientation_annotated=True,
                annotation_coordinate_frame="world",
                selection_regime=(
                    "native V2V4Real per-agent vehicles dictionaries with approved "
                    "row-level quarantine for any non-positive physical extent; "
                    "quarantined rows are unknown blocked evidence, never background "
                    "or negative supervision"
                ),
            ),
            annotation_counts=(
                AnnotationCount(
                    value=len(world_objects),
                    unit=AnnotationUnit.UNIQUE_OBJECT_IDS,
                    task="3d_object_detection",
                    scope=(
                        "cooperative objects associated by native ass_id when nonnegative; "
                        "otherwise agent-scoped native object ID"
                    ),
                    coordinate_frame_id="world",
                    temporal_basis="single ordered cooperative frame",
                    supervision_origin=SupervisionOrigin.DERIVED_MATCHING,
                    ground_truth_state=GroundTruthState.AVAILABLE,
                    deduplication_key="native_association_or_agent_scoped_object_id",
                ),
                AnnotationCount(
                    value=raw_rows,
                    unit=AnnotationUnit.ANNOTATION_ROWS,
                    task="3d_object_detection",
                    scope=RAW_ANNOTATION_SCOPE,
                    coordinate_frame_id="world",
                    temporal_basis="single ordered cooperative frame",
                    supervision_origin=SupervisionOrigin.NATIVE,
                    ground_truth_state=(
                        GroundTruthState.PARTIAL
                        if malformed_rows
                        else GroundTruthState.AVAILABLE
                    ),
                    deduplication_key=None,
                ),
                AnnotationCount(
                    value=valid_rows,
                    unit=AnnotationUnit.ANNOTATION_ROWS,
                    task="3d_object_detection",
                    scope=VALID_ANNOTATION_SCOPE,
                    coordinate_frame_id="world",
                    temporal_basis="single ordered cooperative frame",
                    supervision_origin=SupervisionOrigin.NATIVE,
                    ground_truth_state=GroundTruthState.AVAILABLE,
                    deduplication_key=None,
                ),
                AnnotationCount(
                    value=malformed_rows,
                    unit=AnnotationUnit.ANNOTATION_ROWS,
                    task="3d_object_detection",
                    scope=QUARANTINED_ANNOTATION_SCOPE,
                    coordinate_frame_id="world",
                    temporal_basis="single ordered cooperative frame",
                    supervision_origin=SupervisionOrigin.NATIVE,
                    ground_truth_state=GroundTruthState.PARTIAL,
                    deduplication_key=None,
                ),
            ),
            capabilities=derive_capabilities(
                agents=agent_frames,
                world_objects=world_objects,
                roles=roles,
                has_precise_timestamps=False,
                has_track_ids=False,
                has_persistent_dataset_object_ids=False,
                can_derive_visibility=False,
            ),
            ground_truth_availability=(
                GroundTruthAvailability(
                    state=GroundTruthState.AVAILABLE,
                    task="3d_object_detection",
                    scope=scope,
                    modalities=(SensorModality.LIDAR,),
                    source_reference=ProvenanceRef(
                        source_id="V2V4Real.native_annotations",
                        revision=REFERENCE_COMMIT,
                    ),
                    evaluation_route=(
                        f"canonical_route={INTEGRITY_SAFE_EVALUATION_ROUTE}; "
                        f"official_comparability_route={OFFICIAL_REFERENCE_EVALUATION_ROUTE}"
                    ),
                ),
            ),
            missing_raw_assets=(),
            integrity_exceptions=tuple(integrity_exceptions),
            evaluation_protocol=EvaluationProtocol(
                protocol_name=INTEGRITY_SAFE_EVALUATION_PROTOCOL,
                evaluation_frame=f"agent:{selection.receiver_id}:lidar",
                evaluation_roi=(-100.0, -40.0, -10.0, 100.0, 40.0, 10.0),
                model_roi=None,
                official_metric="3D AP at IoU 0.5 and 0.7",
                output_format=None,
                hidden_test_gt=False,
                requires_external_submission=False,
                evaluator_reference=(
                    "GeoProof canonical integrity-safe evaluator; official benchmark "
                    f"export route is ucla-mobility/V2V4Real@{REFERENCE_COMMIT}"
                ),
            ),
            provenance=SceneProvenance(
                dataset=DatasetVariantProvenance(
                    dataset_id="V2V4Real",
                    source_family="OpenCOOD-family",
                    dataset_version=None,
                    release_version="observed OPV2V-format LiDAR-only",
                    dataset_variant=VARIANT,
                    sequence_id=scenario_id,
                    raw_split=split,
                    raw_sample_id=f"{split}/{scenario_id}/{frame_token}",
                    raw_layout_variant=self._layout,
                    payload_root_overrides=(),
                    split_assignment_provenance=native_directory_split(
                        raw_split=split,
                        granularity=ManifestRecordGranularity.LOGICAL_FRAME,
                        assignment_key="split/scenario_id/reference_agent/frame_token",
                    ),
                    dataset_root_identity=self.config.dataset_root_identity,
                ),
                receiver_selection=selection.provenance,
                applied_overlays=self.config.overlays.digests_for(
                    "V2V4Real", VARIANT
                ),
                raw_record_ids={
                    "scenario_id": scenario_id,
                    "frame_token": frame_token,
                    "native_split": split,
                    "reference_agent_id": receiver_id,
                    "pose_classifications": pose_classifications,
                },
                adapter_id=ADAPTER_ID,
                adapter_version=ADAPTER_VERSION,
                decoder_policy_digest=self._decoder_policy_digest,
            ),
        )

    def _receiver_id(self, scenario_id: str, scenario_root: Path) -> str:
        receiver_id = self.config.receiver_by_scenario.get(scenario_id)
        if receiver_id is None:
            raise AdapterValidationError(
                f"No explicit receiver for V2V4Real scenario {scenario_id!r}"
            )
        if not (scenario_root / receiver_id).is_dir():
            raise AdapterValidationError(
                f"Explicit receiver {receiver_id!r} is absent from {scenario_root}"
            )
        if self.config.receiver_policy is V2V4RealReceiverPolicy.PINNED_REFERENCE:
            expected = sorted_agent_roots(scenario_root)[0].name
            if receiver_id != expected:
                raise AdapterValidationError(
                    f"Explicit receiver {receiver_id!r} conflicts with pinned "
                    f"V2V4Real evaluation receiver {expected!r}"
                )
        return receiver_id

    def _receiver_selection(
        self,
        split: str,
        roles: Mapping[str, AgentRole],
        receiver_id: str,
    ):
        if self.config.receiver_policy is V2V4RealReceiverPolicy.PINNED_REFERENCE:
            if split == "train":
                raise AdapterValidationError(
                    "Pinned V2V4Real receiver provenance is evaluation-only"
                )
            return select_explicit_receiver(
                roles,
                receiver_id=receiver_id,
                cooperation_mode=CooperationMode.V2V,
                source_kind=ReceiverSourceKind.OFFICIAL_EVALUATION_PROTOCOL,
                source_reference=ProvenanceRef(
                    source_id=(
                        "ucla-mobility/V2V4Real:opencood/data_utils/datasets/"
                        "basedataset.py"
                    ),
                    revision=REFERENCE_COMMIT,
                    note="Evaluation agent list is sorted; the first vehicle is ego",
                ),
                selector_description=(
                    "pinned evaluation scenario ordering: lexicographically sorted "
                    "physical vehicle IDs, select first"
                ),
            )
        return select_explicit_receiver(
            roles,
            receiver_id=receiver_id,
            cooperation_mode=CooperationMode.V2V,
            source_kind=ReceiverSourceKind.EXPERIMENTAL_POLICY,
            source_reference=ProvenanceRef(
                source_id="geoproof.v2v4real.receiver_by_scenario"
            ),
            selector_description="exact scenario_id lookup in explicit receiver mapping",
        )

    @staticmethod
    def _tail_masked(split: str, scenario_id: str, frame_token: str) -> bool:
        return (
            split == "val"
            and scenario_id == TAIL_MASK_SCENARIO
            and frame_token in TAIL_MASK_FRAMES
        )

    def _objects_for_agent(
        self,
        destination: dict[str, WorldObject],
        *,
        metadata: Mapping[str, Any],
        metadata_by_agent: Mapping[str, Mapping[str, Any]],
        pose_world: np.ndarray,
        split: str,
        scenario_id: str,
        frame_token: str,
        agent_id: str,
        source: ProvenanceRef,
    ) -> _AgentAnnotationResult:
        vehicles = metadata.get("vehicles", {})
        if not isinstance(vehicles, Mapping):
            raise AdapterValidationError("V2V4Real vehicles field is not a mapping")
        result: list[LocalObjectAnnotation] = []
        exceptions: list[IntegrityException] = []
        rejected: list[tuple[str, str, str, str]] = []
        for raw_id in sorted(vehicles, key=str):
            record = vehicles[raw_id]
            if not isinstance(record, Mapping):
                raise AdapterValidationError(f"Vehicle {raw_id!r} is not a mapping")
            raw_text = str(raw_id)
            annotation_uid = (
                f"V2V4Real:annotation:{split}:{scenario_id}:{frame_token}:"
                f"{agent_id}:{raw_text}"
            )
            row_source = annotation_row_provenance(
                source,
                source_id="V2V4Real.native_annotation_row",
                collection_key="vehicles",
                agent_id=agent_id,
                raw_object_id=raw_text,
                annotation_uid=annotation_uid,
            )
            association_key, association_value = _association_identity(
                record, raw_text, agent_id
            )
            malformed_extent = _non_positive_extent(record)
            if malformed_extent is not None:
                exception = _malformed_extent_exception(
                    record=record,
                    raw_extent=malformed_extent[0],
                    non_positive_dimensions=malformed_extent[1],
                    split=split,
                    scenario_id=scenario_id,
                    frame_token=frame_token,
                    agent_id=agent_id,
                    raw_object_id=raw_text,
                    annotation_uid=annotation_uid,
                    association_key=association_key,
                    metadata_by_agent=metadata_by_agent,
                    source=row_source,
                )
                exceptions.append(exception)
                rejected.append(
                    (
                        association_key,
                        annotation_uid,
                        exception.exception_id,
                        agent_id,
                    )
                )
                continue
            local_candidate = _local_object(
                record,
                dataset_object_id=association_key,
                raw_object_id=raw_text,
                split=split,
                scenario_id=scenario_id,
                frame_token=frame_token,
                agent_id=agent_id,
                annotation_uid=annotation_uid,
                association_value=association_value,
                source=row_source,
            )
            result.append(
                local_annotation(
                    local_candidate,
                    annotation_uid=annotation_uid,
                    agent_id=agent_id,
                    raw_object_id=raw_text,
                    source_sensor_id="lidar",
                    track_id=None,
                    provenance=row_source,
                )
            )
            candidate = _canonical_world_object(
                local_candidate,
                pose_world=pose_world,
                source=row_source,
            )
            associate_frame_local_object(
                destination,
                candidate,
                association_key=association_key,
                agent_id=agent_id,
                annotation_uid=annotation_uid,
                frame_token=frame_token,
                association_source_id=(
                    "GeoProof.V2V4Real.native_ass_id_or_agent_scoped_association"
                ),
                adapter_version=ADAPTER_VERSION,
                geometry_equivalent=_same_geometry,
            )
        return _AgentAnnotationResult(
            local_objects=tuple(result),
            integrity_exceptions=tuple(exceptions),
            raw_row_count=len(vehicles),
            rejected_associations=tuple(rejected),
        )


def _association_identity(
    record: Mapping[str, Any], raw_object_id: str, agent_id: str
) -> tuple[str, int]:
    raw_association = record.get("ass_id", -1)
    try:
        association = int(raw_association)
    except (TypeError, ValueError) as error:
        raise AdapterValidationError(
            f"Invalid V2V4Real ass_id {raw_association!r}"
        ) from error
    if association >= 0:
        return f"ass_id:{association}", association
    return f"agent:{agent_id}:object:{raw_object_id}", association


def _extent_disposition(record: Mapping[str, Any]) -> tuple[str, list[float] | None]:
    try:
        extent = np.asarray(record.get("extent"), dtype=np.float64)
    except (TypeError, ValueError):
        return "malformed_extent_encoding", None
    if extent.shape != (3,) or not np.isfinite(extent).all():
        return "malformed_extent_encoding", None
    values = [float(value) for value in extent]
    if np.any(extent <= 0.0):
        return "malformed_non_positive_extent", values
    return "valid_physical_extent", values


def _non_positive_extent(
    record: Mapping[str, Any],
) -> tuple[list[float], tuple[str, ...]] | None:
    status, extent = _extent_disposition(record)
    if status != "malformed_non_positive_extent" or extent is None:
        return None
    dimensions = tuple(
        name
        for name, value in zip(EXTENT_DIMENSION_NAMES, extent, strict=True)
        if value <= 0.0
    )
    return extent, dimensions


def _counterpart_dispositions(
    *,
    metadata_by_agent: Mapping[str, Mapping[str, Any]],
    source_agent_id: str,
    raw_object_id: str,
    association_key: str,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    same_raw_id: list[dict[str, object]] = []
    same_association: list[dict[str, object]] = []
    for agent_id in sorted(metadata_by_agent):
        if agent_id == source_agent_id:
            continue
        vehicles = metadata_by_agent[agent_id].get("vehicles", {})
        if not isinstance(vehicles, Mapping):
            continue
        for peer_raw_id in sorted(vehicles, key=str):
            peer_record = vehicles[peer_raw_id]
            if not isinstance(peer_record, Mapping):
                continue
            peer_raw_text = str(peer_raw_id)
            peer_association, _ = _association_identity(
                peer_record, peer_raw_text, agent_id
            )
            status, extent = _extent_disposition(peer_record)
            peer = {
                "source_agent_id": agent_id,
                "raw_object_id": peer_raw_text,
                "association_key": peer_association,
                "raw_class": str(peer_record.get("obj_type", "unknown")),
                "raw_extent": extent,
                "extent_status": status,
            }
            if peer_raw_text == raw_object_id:
                same_raw_id.append(peer)
            if peer_association == association_key:
                same_association.append(peer)
    return same_raw_id, same_association


def _malformed_extent_exception(
    *,
    record: Mapping[str, Any],
    raw_extent: list[float],
    non_positive_dimensions: tuple[str, ...],
    split: str,
    scenario_id: str,
    frame_token: str,
    agent_id: str,
    raw_object_id: str,
    annotation_uid: str,
    association_key: str,
    metadata_by_agent: Mapping[str, Mapping[str, Any]],
    source: ProvenanceRef,
) -> IntegrityException:
    raw_id_counterparts, association_counterparts = _counterpart_dispositions(
        metadata_by_agent=metadata_by_agent,
        source_agent_id=agent_id,
        raw_object_id=raw_object_id,
        association_key=association_key,
    )
    exception_id = (
        f"v2v4real_integrity_v1:non_positive_extent:{split}:{scenario_id}:"
        f"{frame_token}:{agent_id}:{raw_object_id}"
    )
    return IntegrityException(
        exception_id=exception_id,
        selector={
            "split": split,
            "scenario_id": scenario_id,
            "frame_token": frame_token,
            "source_agent_id": agent_id,
            "source_annotation_identity": annotation_uid,
            "raw_object_id": raw_object_id,
            "raw_class": str(record.get("obj_type", "unknown")),
            "raw_extent": raw_extent,
            "non_positive_dimensions": list(non_positive_dimensions),
            "association_key": association_key,
            "source_yaml_uri": source.uri,
            "source_yaml_sha256": source.sha256,
            "same_frame_raw_object_id_appears_under_another_agent": bool(
                raw_id_counterparts
            ),
            "raw_object_id_counterparts": raw_id_counterparts,
            "association_key_counterparts": association_counterparts,
            "extent_policy_version": EXTENT_POLICY_VERSION,
            "extent_census_record_set_sha256": EXTENT_CENSUS_RECORD_SET_SHA256,
        },
        classification=IntegrityClassification.QUARANTINED,
        evidence=(
            source,
            ProvenanceRef(
                source_id="ucla-mobility/V2V4Real.opencood.utils.box_utils",
                uri="opencood/utils/box_utils.py",
                revision=REFERENCE_COMMIT,
                note=(
                    "Pinned project_world_objects passes native extent unchanged to "
                    "create_bbx; Pedestrian rows are skipped; corner_to_center "
                    "indirectly produces positive magnitudes from corner distances."
                ),
            ),
            ProvenanceRef(
                source_id="GeoProof.V2V4Real.native_extent_census",
                revision=EXTENT_POLICY_VERSION,
                sha256=EXTENT_CENSUS_RESULT_SHA256,
                note=(
                    f"pbs_job_id={EXTENT_CENSUS_JOB_ID}; complete_row_record_set_sha256="
                    f"{EXTENT_CENSUS_RECORD_SET_SHA256}; total_rows=213731; "
                    "malformed_non_positive_rows=50"
                ),
            ),
        ),
        rationale=(
            "At least one native physical extent component is non-positive. No "
            "authoritative physical correction exists, so the exact row is invalid "
            "geometric supervision while its scene and independent evidence remain "
            "eligible."
        ),
        allowed_uses=(
            "scene_sensor_training",
            "scene_pose_and_transform_training",
            "other_valid_annotation_training",
            "geoproof_integrity_safe_evaluation_without_this_row",
            "official_reference_evaluation_via_pinned_evaluator",
        ),
        blocked_uses=(
            "local_object_annotation",
            "canonical_box3d",
            "canonical_world_object_geometry",
            "association_geometry_evidence",
            "geometric_training_target",
            "geometric_training_loss",
            "background_or_negative_supervision",
            "intentional_missing_annotation",
            "stochastic_modality_dropout",
        ),
        action=(
            "Preserve the raw row and digest-backed selector; omit it from valid "
            "LocalObjectAnnotation, Box3D, association geometry, canonical targets, "
            "and integrity-safe evaluation. Retain the scene and every independent "
            "valid row. Never abs, clamp, replace, or synthesize its extent."
        ),
        review_status=ReviewStatus.APPROVED,
        supersedes=None,
    )


def _record_rejected_canonical_support(
    destination: dict[str, WorldObject],
    rejected: list[tuple[str, str, str, str]],
) -> None:
    grouped: dict[str, list[tuple[str, str, str]]] = {}
    for association_key, annotation_uid, exception_id, agent_id in rejected:
        grouped.setdefault(association_key, []).append(
            (annotation_uid, exception_id, agent_id)
        )
    for association_key in sorted(grouped):
        existing = destination.get(association_key)
        if existing is None:
            continue
        records = tuple(
            {
                "source_annotation_uid": annotation_uid,
                "integrity_exception_id": exception_id,
                "source_agent_id": agent_id,
                "disposition": "rejected_invalid_geometry_not_used_for_association",
            }
            for annotation_uid, exception_id, agent_id in sorted(grouped[association_key])
        )
        destination[association_key] = replace(
            existing,
            state={
                **dict(existing.state),
                "rejected_source_annotations": records,
            },
        )


def _local_object(
    record: Mapping[str, Any],
    *,
    dataset_object_id: str,
    raw_object_id: str,
    split: str,
    scenario_id: str,
    frame_token: str,
    agent_id: str,
    annotation_uid: str,
    association_value: int,
    source: ProvenanceRef,
) -> WorldObject:
    location = np.asarray(record.get("location"), dtype=np.float64)
    center = np.asarray(record.get("center", (0.0, 0.0, 0.0)), dtype=np.float64)
    extent = np.asarray(record.get("extent"), dtype=np.float64)
    angle = np.asarray(record.get("angle"), dtype=np.float64)
    if any(
        value.shape != (3,) or not np.isfinite(value).all()
        for value in (location, center, extent, angle)
    ):
        raise AdapterValidationError(
            f"Malformed V2V4Real box for object {raw_object_id!r}"
        )
    if np.any(extent <= 0):
        raise AdapterValidationError(
            f"Non-positive V2V4Real extent for object {raw_object_id!r}"
        )
    rotation = opencood_pose_to_world(
        (0.0, 0.0, 0.0, angle[0], angle[1], angle[2])
    )[:3, :3]
    roll, yaw, pitch = np.deg2rad(angle)
    raw_class = str(record.get("obj_type", "unknown"))
    return WorldObject(
        object_uid=(
            f"V2V4Real:object:{split}:{scenario_id}:{frame_token}:"
            f"{dataset_object_id}"
        ),
        dataset_object_id=dataset_object_id,
        track_id=None,
        raw_class=raw_class,
        canonical_class="vehicle",
        canonical_parent="dynamic_object",
        box3d=Box3D(
            center_xyz=tuple(float(value) for value in location + center),
            size_lwh=tuple(float(value) for value in extent * 2.0),
            orientation=Orientation3D(
                quaternion_xyzw=rotation_to_quaternion_xyzw(rotation),
                roll_pitch_yaw=(float(roll), float(pitch), float(yaw)),
                observed_dof_mask=(True, True, True),
            ),
            frame_id=f"agent:{agent_id}:lidar",
        ),
        box_timestamp=None,
        velocity=None,
        acceleration=None,
        state={
            "source_agent_ids": (agent_id,),
            "source_annotation_uids": (annotation_uid,),
            "source_frame_token": frame_token,
            "raw_source_annotation_id": raw_object_id,
            "native_ass_id": association_value,
            "native_ass_id_is_temporal_track_id": False,
        },
        visibility={},
        annotation_quality=None,
        source_annotation_id=raw_object_id,
        supervision_origin=SupervisionOrigin.NATIVE,
        provenance=(source,),
    )


def _canonical_world_object(
    local: WorldObject,
    *,
    pose_world: np.ndarray,
    source: ProvenanceRef,
) -> WorldObject:
    """Derive one canonical world box from its native agent-LiDAR box."""

    transform = as_transform(pose_world)
    local_center = np.asarray(local.box3d.center_xyz, dtype=np.float64)
    world_center = transform[:3, :3] @ local_center + transform[:3, 3]
    local_rotation = quaternion_xyzw_to_rotation(
        local.box3d.orientation.quaternion_xyzw
    )
    world_rotation = transform[:3, :3] @ local_rotation
    derivation = ProvenanceRef(
        source_id="GeoProof.V2V4Real.agent_lidar_box_to_world",
        uri=source.uri,
        revision=(
            f"adapter={ADAPTER_VERSION};policy={BOX_CANONICALIZATION_POLICY_ID}"
        ),
        sha256=source.sha256,
        note=json.dumps(
            {
                "source_frame_id": local.box3d.frame_id,
                "target_frame_id": "world",
                "transform_policy_id": BOX_CANONICALIZATION_POLICY_ID,
                "transform_4x4": [
                    [float(value) for value in row] for row in transform
                ],
            },
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ),
    )
    return replace(
        local,
        box3d=Box3D(
            center_xyz=tuple(float(value) for value in world_center),
            size_lwh=local.box3d.size_lwh,
            orientation=Orientation3D(
                quaternion_xyzw=rotation_to_quaternion_xyzw(world_rotation),
                roll_pitch_yaw=None,
                observed_dof_mask=local.box3d.orientation.observed_dof_mask,
            ),
            frame_id="world",
        ),
        state={
            **dict(local.state),
            "native_box_frame_id": local.box3d.frame_id,
            "canonical_box_frame_id": "world",
            "box_canonicalization_policy_id": BOX_CANONICALIZATION_POLICY_ID,
        },
        supervision_origin=SupervisionOrigin.DERIVED_GEOMETRY,
        provenance=(*local.provenance, derivation),
    )


def _same_geometry(left: WorldObject, right: WorldObject) -> bool:
    return (
        left.canonical_class == right.canonical_class
        and np.allclose(
            left.box3d.center_xyz, right.box3d.center_xyz, atol=BOX_CENTER_ATOL
        )
        and np.allclose(left.box3d.size_lwh, right.box3d.size_lwh, atol=BOX_SIZE_ATOL)
        and np.allclose(
            left.box3d.orientation.quaternion_xyzw,
            right.box3d.orientation.quaternion_xyzw,
            atol=BOX_ORIENTATION_ATOL,
        )
    )
