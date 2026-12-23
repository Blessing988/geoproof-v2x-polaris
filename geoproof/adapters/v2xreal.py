"""Canonical adapter for the audited V2X-Real LiDAR+cameras release."""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from geoproof.contracts.camera_distortion import (
    CameraDistortionDescriptor,
    CameraDistortionModel,
    CameraPixelDomainState,
    camera_distortion_provenance,
)
from geoproof.contracts.camera_geometry import (
    CameraGeometryDescriptor,
    CameraOpticalConvention,
    camera_geometry_provenance,
)
from geoproof.adapters.opencood_family import (
    annotation_row_provenance,
    derive_capabilities,
    finite_matrix,
    local_annotation,
    payload_provenance,
    raw_ref,
    reference_frame_tokens,
    require_payload,
    require_pose6,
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
    MetadataEncodingDescriptor,
    MissingAssetState,
    MissingRawAsset,
    Orientation3D,
    ProvenanceRef,
    RawLayoutVariant,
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
from geoproof.data.receivers import select_protocol_first_role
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
    opencood_x1_to_x2,
    rotation_to_quaternion_xyzw,
)
from geoproof.metadata.safe_yaml import DecodedYaml, load_bounded_yaml
from geoproof.overlays.engine import OverlayBundle

ADAPTER_ID = "geoproof.adapters.v2xreal"
ADAPTER_VERSION = "1.3.1"
LAYOUT_ID = "v2xreal.lidar_cameras.release.v1"
VARIANT = "full_lidar_cameras"
SPLIT_NAMES = ("train", "val", "test")
REFERENCE_COMMIT = "de0d482ac23d8dadf4ce5bc37ab47fa37f4f5aa3"
DATASET_REFERENCE_COMMIT = "2b8acd5c15b22fdb47326e30b8805e172d9b1259"
QUARANTINED_SCENARIO = "2023-04-04-14-07-53_24_0"
ISOLATED_CAMERA_SCENARIO = "2023-04-03-18-28-32_22_0"
ISOLATED_CAMERA_AGENT = "-1"
ISOLATED_CAMERA_FRAME = "000031"
MALFORMED_LIDAR_SCENARIO = "2023-04-04-15-58-18_30_0"
MALFORMED_LIDAR_AGENT = "1"
MALFORMED_LIDAR_FRAME = "000112"
MALFORMED_LIDAR_SIZE_BYTES = 3_569_841
MALFORMED_LIDAR_SHA256 = (
    "c5a6af50d757e796c8d35dc604255b5c8c6544109cd403ecb5c80e33632da861"
)
CAMERA_ALIAS_SCENARIO = MALFORMED_LIDAR_SCENARIO
CAMERA_ALIAS_AGENT = "2"
CAMERA_ALIAS_FRAMES = frozenset(("000142", "000143"))
CAMERA_ALIAS_YAML_SHA256 = {
    frame: "b76a82c541a4452f7b002032eb7214a85d6e639bd3fc753a618a5804f2e4af72"
    for frame in CAMERA_ALIAS_FRAMES
}
OFFICIAL_DATE_FILTER = "2023-04-07"
MANDATORY_CAMERAS = ("cam1", "cam2")
OPTIONAL_CAMERAS = ("cam3", "cam4")
CAMERA_AXIS_UE4_TO_OPENCV = np.array(
    (
        (0.0, 0.0, 1.0, 0.0),
        (1.0, 0.0, 0.0, 0.0),
        (0.0, -1.0, 0.0, 0.0),
        (0.0, 0.0, 0.0, 1.0),
    ),
    dtype=np.float64,
)


class V2XRealMode(str, Enum):
    VC = "vc"
    IC = "ic"
    V2V = "v2v"
    I2I = "i2i"


@dataclass(frozen=True, slots=True)
class V2XRealAdapterConfig:
    dataset_root: Path
    dataset_root_identity: str
    overlays: OverlayBundle
    mode: V2XRealMode
    sensor_mode: str = "multimodal"
    hash_payloads: bool = False
    apply_pinned_official_date_filter: bool = True
    expected_layout_id: str = LAYOUT_ID

    def __post_init__(self) -> None:
        object.__setattr__(self, "dataset_root", Path(self.dataset_root).resolve())
        if not self.dataset_root_identity:
            raise AdapterValidationError("dataset_root_identity is mandatory")
        if self.sensor_mode not in {"lidar_only", "camera", "multimodal"}:
            raise AdapterValidationError(
                "sensor_mode must be lidar_only, camera, or multimodal"
            )


def v2xreal_layout_descriptor() -> RawLayoutVariant:
    return RawLayoutVariant(
        layout_id=LAYOUT_ID,
        dataset_id="V2X-Real",
        release_id="V2X-Real-Lidar-Cameras",
        description=(
            "Native split/scenario/signed-agent/frame YAML, float32 Nx4 BIN, and "
            "role-dependent cam1-cam4 JPEG streams"
        ),
        native_format="YAML + float32 Nx4 BIN + JPEG",
        authoritative_root_roles=("cooperative_payload",),
        detector_version="1.0.0",
        source_reference=ProvenanceRef(
            source_id="ucla-mobility/V2X-Real",
            uri="https://github.com/ucla-mobility/V2X-Real",
            revision=DATASET_REFERENCE_COMMIT,
            note="Dataset format plus QuantV2X maintained receiver/camera loader",
        ),
    )


def load_v2xreal_lidar(path: str | Path) -> np.ndarray:
    """Load the verified native layout and remove only rows with NaN XYZ."""

    source = Path(path)
    if not source.is_file() or source.stat().st_size <= 0:
        raise MissingAssetError(f"V2X-Real LiDAR payload is absent/empty: {source}")
    if source.stat().st_size % (4 * np.dtype("<f4").itemsize) != 0:
        raise AdapterValidationError(
            f"V2X-Real LiDAR byte count is not divisible by float32 Nx4: {source}"
        )
    points = np.fromfile(source, dtype="<f4").reshape(-1, 4)
    points = points[~np.isnan(points[:, :3]).any(axis=1)]
    return points


def official_protocol_agent_order(
    agent_ids: Iterable[str], mode: V2XRealMode
) -> tuple[str, ...]:
    """Reproduce QuantV2X mode ordering before any training-time shuffle."""

    ordered = sorted(agent_ids)
    try:
        vehicles = [agent_id for agent_id in ordered if int(agent_id) >= 0]
        infrastructure = [agent_id for agent_id in ordered if int(agent_id) < 0]
    except ValueError as error:
        raise AdapterValidationError(
            "V2X-Real protocol requires signed integer agent IDs"
        ) from error
    if mode is V2XRealMode.VC:
        result = vehicles + infrastructure
    elif mode is V2XRealMode.IC:
        result = infrastructure + vehicles
    elif mode is V2XRealMode.V2V:
        result = vehicles
    else:
        result = infrastructure
    if not result:
        raise AdapterValidationError(f"V2X-Real scenario has no agents for mode {mode.value}")
    return tuple(result)


def mode_eligible_protocol_agent_order(
    agent_ids: Iterable[str], mode: V2XRealMode
) -> tuple[str, ...]:
    """Return pinned protocol order only when its required receiver role exists."""

    result = official_protocol_agent_order(agent_ids, mode)
    _named_mode, receiver_role = _mode_semantics(mode)
    eligible = any(
        (int(agent_id) < 0) == (receiver_role is AgentRole.INFRASTRUCTURE)
        for agent_id in result
    )
    if not eligible:
        raise AdapterValidationError(
            f"V2X-Real scenario is mode-ineligible for {mode.value}: "
            f"no {receiver_role.value} receiver"
        )
    return result


def physical_cooperation_mode(
    roles: Mapping[str, AgentRole], *, receiver_role: AgentRole
) -> CooperationMode:
    """Describe physical topology independently of the official protocol name."""

    vehicles = sum(role is AgentRole.VEHICLE for role in roles.values())
    infrastructure = sum(role is AgentRole.INFRASTRUCTURE for role in roles.values())
    if vehicles and infrastructure:
        return (
            CooperationMode.VC
            if receiver_role is AgentRole.VEHICLE
            else CooperationMode.IC
        )
    if vehicles >= 2:
        return CooperationMode.V2V
    if infrastructure >= 2:
        return CooperationMode.I2I
    if vehicles == 1:
        return CooperationMode.SOLO_V
    if infrastructure == 1:
        return CooperationMode.SOLO_I
    raise AdapterValidationError("V2X-Real physical topology contains no agents")


def v2xreal_official_camera_matrices(
    camera_pose: Sequence[float], lidar_pose: Sequence[float]
) -> tuple[np.ndarray, np.ndarray]:
    """Return the proper physical SE(3) and exact upstream projection matrix.

    The second matrix includes the pinned loader's handedness-changing
    UE4-to-OpenCV axis conversion and therefore is intentionally not accepted
    as a TransformGraph SE(3) edge.  Both matrices are upstream-equivalence
    diagnostics; they do not replace the release's declared ``camN.extrinsic``
    camera-to-LiDAR calibration.
    """

    physical_camera_to_lidar = opencood_x1_to_x2(camera_pose, lidar_pose)
    return (
        physical_camera_to_lidar,
        physical_camera_to_lidar @ CAMERA_AXIS_UE4_TO_OPENCV,
    )


class V2XRealAdapter:
    def __init__(self, config: V2XRealAdapterConfig) -> None:
        self.config = config
        self._registry = RawLayoutRegistry()
        self._registry.register(v2xreal_layout_descriptor(), adapter_id=ADAPTER_ID)
        self._layout = self._registry.require(
            config.expected_layout_id, adapter_id=ADAPTER_ID
        ).descriptor
        self._validate_root()
        matches = [
            document
            for document in config.overlays.documents_for("V2X-Real", VARIANT)
            if document.overlay_id == "v2x_real_integrity_v1"
        ]
        if len(matches) != 1:
            raise AdapterValidationError(
                "Exactly one v2x_real_integrity_v1 overlay is required"
            )
        self._integrity_overlay = matches[0]
        self._validate_integrity_overlay_policy()

    def _validate_integrity_overlay_policy(self) -> None:
        payload = self._integrity_overlay.payload
        exceptions = payload.get("integrity_exceptions")
        expected_selector = {
            "split": "train",
            "scene_id": MALFORMED_LIDAR_SCENARIO,
            "agent_id": MALFORMED_LIDAR_AGENT,
            "frame_id": MALFORMED_LIDAR_FRAME,
            "asset_kind": "lidar",
        }
        malformed = [
            item
            for item in exceptions
            if isinstance(item, Mapping)
            and dict(item.get("selector", {})) == expected_selector
        ] if isinstance(exceptions, tuple) else []
        if len(malformed) != 1 or any(
            (
                malformed[0].get("observed_size_bytes") != MALFORMED_LIDAR_SIZE_BYTES,
                malformed[0].get("observed_sha256") != MALFORMED_LIDAR_SHA256,
            )
        ):
            raise AdapterValidationError(
                "v2x_real_integrity_v1 lacks the exact approved malformed-LiDAR policy"
            )

        aliases = payload.get("explicit_camera_key_aliases")
        alias = aliases[0] if isinstance(aliases, tuple) and len(aliases) == 1 else None
        expected_alias_selector = {
            "split": "train",
            "scene_id": CAMERA_ALIAS_SCENARIO,
            "agent_id": CAMERA_ALIAS_AGENT,
            "frame_ids": tuple(sorted(CAMERA_ALIAS_FRAMES)),
        }
        expected_mapping = {
            f"{camera_id}_left": camera_id
            for camera_id in MANDATORY_CAMERAS + OPTIONAL_CAMERAS
        }
        if (
            not isinstance(alias, Mapping)
            or dict(alias.get("selector", {})) != expected_alias_selector
            or dict(alias.get("raw_to_logical", {})) != expected_mapping
            or dict(alias.get("source_yaml_sha256", {}))
            != CAMERA_ALIAS_YAML_SHA256
        ):
            raise AdapterValidationError(
                "v2x_real_integrity_v1 lacks the exact approved camera-key aliases"
            )

        mode_policy = payload.get("mode_eligibility")
        required_roles = (
            mode_policy.get("required_receiver_role")
            if isinstance(mode_policy, Mapping)
            else None
        )
        if not isinstance(required_roles, Mapping) or dict(required_roles) != {
            "vc": "vehicle",
            "ic": "infrastructure",
            "v2v": "vehicle",
            "i2i": "infrastructure",
        }:
            raise AdapterValidationError(
                "v2x_real_integrity_v1 lacks complete mode-eligibility policy"
            )

    def _validate_root(self) -> None:
        if not self.config.dataset_root.is_dir():
            raise AdapterValidationError(
                f"V2X-Real root does not exist: {self.config.dataset_root}"
            )
        present = [
            split
            for split in SPLIT_NAMES
            if (self.config.dataset_root / split).is_dir()
        ]
        if not present:
            raise AdapterValidationError("Unknown V2X-Real layout: no native split exists")
        unexpected = sorted(
            path.name
            for path in self.config.dataset_root.iterdir()
            if path.is_dir() and path.name not in SPLIT_NAMES
        )
        if unexpected:
            raise AdapterValidationError(
                f"Unknown directories at registered V2X-Real root: {unexpected}"
            )

    def iter_scene_keys(
        self, *, splits: Iterable[str] | None = None
    ) -> Iterable[tuple[str, str, str]]:
        requested = validate_split_request(splits, SPLIT_NAMES, dataset_id="V2X-Real")
        for split in requested:
            for scenario_root in sorted_scenario_roots(self.config.dataset_root, split):
                if self._excluded_scenario(split, scenario_root.name):
                    continue
                try:
                    order = mode_eligible_protocol_agent_order(
                        (path.name for path in sorted_agent_roots(scenario_root)),
                        self.config.mode,
                    )
                except AdapterValidationError:
                    continue
                reference_agent = order[0]
                for frame_token in reference_frame_tokens(
                    scenario_root, reference_agent
                ):
                    if self._malformed_lidar_record(
                        split, scenario_root.name, frame_token, order
                    ):
                        continue
                    if self._camera_record_blocked(
                        split, scenario_root.name, frame_token, order
                    ):
                        continue
                    yield split, scenario_root.name, frame_token

    def load_scene(
        self, *, split: str, scenario_id: str, frame_token: str
    ) -> CooperativeScene:
        if split not in SPLIT_NAMES:
            raise AdapterValidationError(f"Unknown native V2X-Real split {split!r}")
        if self._excluded_scenario(split, scenario_id):
            reason = (
                "approved whole-sequence acquisition quarantine"
                if split == "train" and scenario_id == QUARANTINED_SCENARIO
                else "pinned maintained-loader date filter"
            )
            raise AdapterValidationError(
                f"V2X-Real scenario {scenario_id!r} is excluded by {reason}"
            )
        scenario_root = self.config.dataset_root / split / scenario_id
        if not scenario_root.is_dir():
            raise AdapterValidationError(f"Missing V2X-Real scenario {scenario_root}")
        roots = {path.name: path for path in sorted_agent_roots(scenario_root)}
        protocol_order = mode_eligible_protocol_agent_order(roots, self.config.mode)
        if self._malformed_lidar_record(
            split, scenario_id, frame_token, protocol_order
        ):
            raise AdapterValidationError(
                "Approved V2X-Real integrity overlay excludes malformed float32 "
                f"Nx4 LiDAR record {split}/{scenario_id}/{MALFORMED_LIDAR_AGENT}/"
                f"{frame_token}.bin"
            )
        if frame_token not in reference_frame_tokens(scenario_root, protocol_order[0]):
            raise AdapterValidationError(
                f"Frame {frame_token!r} is outside the official mode receiver's "
                f"frame universe for {scenario_id}"
            )
        if self._camera_record_blocked(
            split, scenario_id, frame_token, protocol_order
        ):
            raise AdapterValidationError(
                "Approved V2X-Real integrity overlay excludes the isolated zero-byte "
                "cam1 record from camera/multimodal use"
            )

        decoded: dict[str, tuple[Path, DecodedYaml]] = {}
        roles: dict[str, AgentRole] = {}
        for agent_id in protocol_order:
            metadata_path = roots[agent_id] / f"{frame_token}.yaml"
            if not metadata_path.is_file() or metadata_path.stat().st_size <= 0:
                raise MissingAssetError(
                    f"Missing synchronized V2X-Real metadata {metadata_path}"
                )
            item = load_bounded_yaml(metadata_path)
            if not isinstance(item.value, Mapping):
                raise AdapterValidationError(f"Metadata is not a mapping: {metadata_path}")
            role = _role(agent_id, item.value)
            decoded[agent_id] = (metadata_path, item)
            roles[agent_id] = role

        _named_mode, receiver_role = _mode_semantics(self.config.mode)
        cooperation_mode = physical_cooperation_mode(
            roles, receiver_role=receiver_role
        )
        selection = select_protocol_first_role(
            roles,
            protocol_agent_order=protocol_order,
            receiver_role=receiver_role,
            cooperation_mode=cooperation_mode,
            source_reference=ProvenanceRef(
                source_id=(
                    "ucla-mobility/QuantV2X:opencood/data_utils/datasets/"
                    "basedataset/v2xreal_basedataset.py"
                ),
                revision=REFERENCE_COMMIT,
                note=(
                    "Receiver is selected from deterministic mode order before the "
                    "upstream training-only list shuffle; GeoProof never derives it "
                    "from post-load list position."
                ),
            ),
        )

        frames: set[str] = {"world"}
        edges: list[TransformEdge] = []
        agent_frames: list[AgentFrame] = []
        canonical: dict[str, WorldObject] = {}
        raw_rows = 0
        missing_assets: list[MissingRawAsset] = []
        integrity_exceptions: list[IntegrityException] = []
        isolated = self._isolated_camera_record(
            split, scenario_id, frame_token, protocol_order
        )
        if isolated:
            exception = _isolated_camera_exception(split, scenario_id, frame_token)
            integrity_exceptions.append(exception)
            missing_assets.append(
                MissingRawAsset(
                    expected_ref=(
                        f"{split}/{scenario_id}/{ISOLATED_CAMERA_AGENT}/"
                        f"{frame_token}_cam1.jpeg"
                    ),
                    asset_kind="camera_cam1",
                    state=MissingAssetState.ZERO_BYTE,
                    record_selector={
                        "split": split,
                        "scene_id": scenario_id,
                        "agent_id": ISOLATED_CAMERA_AGENT,
                        "frame_id": frame_token,
                    },
                    expectation_provenance=ProvenanceRef(
                        source_id="ucla-mobility/QuantV2X.V2XREALBaseDataset.load_camera_files",
                        revision=REFERENCE_COMMIT,
                        note="cam1 and cam2 are mandatory paths",
                    ),
                    detection_method="Phase 0D zero-byte inventory and runtime stat",
                    recovery_status="reacquisition required",
                    integrity_exception_id=exception.exception_id,
                )
            )

        for agent_id in protocol_order:
            metadata_path, item = decoded[agent_id]
            metadata = item.value
            source = ProvenanceRef(
                source_id="V2X-Real.raw_yaml",
                uri=raw_ref(
                    self.config.dataset_root, metadata_path, dataset_id="V2X-Real"
                ),
                sha256=item.source_sha256,
            )
            pose = require_pose6(metadata, metadata_path)
            pose_world = opencood_pose_to_world(pose)
            lidar_frame = f"agent:{agent_id}:lidar"
            frames.add(lidar_frame)
            pose_calibration = CalibrationDescriptor(
                calibration_id=(
                    f"{split}:{scenario_id}:{frame_token}:{agent_id}:lidar_to_world"
                ),
                source_frame=lidar_frame,
                target_frame="world",
                transform_4x4=matrix_to_tuple(pose_world),
                calibration_method="native V2X-Real lidar_pose via OpenCOOD convention",
                calibration_timestamp=None,
                is_static=False,
                nominal_accuracy=None,
                covariance_6x6=None,
                covariance_known=False,
                source_reference=source,
            )
            edges.append(
                TransformEdge(
                    edge_id=pose_calibration.calibration_id,
                    calibration=pose_calibration,
                    timestamp=None,
                    is_nominal=False,
                    supervision_origin=SupervisionOrigin.NATIVE,
                )
            )
            sensors, camera_edges, camera_frames = self._sensors(
                split=split,
                scenario_id=scenario_id,
                frame_token=frame_token,
                agent_id=agent_id,
                agent_root=roots[agent_id],
                metadata=metadata,
                decoded=item,
                source=source,
            )
            edges.extend(camera_edges)
            frames.update(camera_frames)
            local_objects = self._objects_for_agent(
                canonical,
                metadata=metadata,
                split=split,
                scenario_id=scenario_id,
                frame_token=frame_token,
                agent_id=agent_id,
                source=source,
            )
            raw_rows += len(local_objects)
            agent_frames.append(
                AgentFrame(
                    agent_id=agent_id,
                    role=roles[agent_id],
                    is_receiver=agent_id == selection.receiver_id,
                    agent_timestamp=None,
                    pose_frame_id=lidar_frame,
                    pose_world=matrix_to_tuple(pose_world),
                    pose_covariance=None,
                    pose_covariance_known=False,
                    sensors=tuple(sensors),
                    local_objects=local_objects,
                    availability=AgentAvailability(True, None),
                    provenance=(source,),
                )
            )

        world_objects = tuple(canonical[key] for key in sorted(canonical))
        scope = _annotation_scope()
        raw_record_ids = {
            "scenario_id": scenario_id,
            "frame_token": frame_token,
            "native_split": split,
            "dataset_mode": self.config.mode.value,
            "protocol_agent_order": ",".join(protocol_order),
            "canonical_physical_topology": cooperation_mode.value,
        }
        if self._camera_alias_record(
            split, scenario_id, frame_token, protocol_order
        ) and self.config.sensor_mode != "lidar_only":
            raw_record_ids["camera_key_aliases"] = ",".join(
                f"{camera_id}_left->{camera_id}"
                for camera_id in MANDATORY_CAMERAS + OPTIONAL_CAMERAS
            )
        return CooperativeScene(
            scene_uid=(
                f"V2X-Real:{self.config.mode.value}:{split}:{scenario_id}:{frame_token}"
            ),
            split=split,
            sequence_uid=f"V2X-Real:{split}:{scenario_id}",
            frame_index=int(frame_token) if frame_token.isdigit() else None,
            reference_timestamp=None,
            receiver_id=selection.receiver_id,
            receiver_role=selection.receiver_role,
            cooperation_mode=cooperation_mode,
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
                exhaustive_classes=("vehicle", "pedestrian", "truck"),
                class_mapping_version="v2xreal-super-class-map-quantv2x-pinned-v1",
                min_visibility_requirement=None,
                min_lidar_points_requirement=None,
                camera_visible_zero_lidar_allowed=None,
                occlusion_annotated=False,
                truncation_annotated=False,
                full_orientation_annotated=True,
                annotation_coordinate_frame="world",
                selection_regime="native per-agent V2X-Real vehicles dictionaries",
            ),
            annotation_counts=(
                AnnotationCount(
                    value=len(world_objects),
                    unit=AnnotationUnit.UNIQUE_OBJECT_IDS,
                    task="multi_class_3d_object_detection",
                    scope="frame-local exact native object-ID association",
                    coordinate_frame_id="world",
                    temporal_basis="single ordered cooperative frame",
                    supervision_origin=SupervisionOrigin.DERIVED_MATCHING,
                    ground_truth_state=GroundTruthState.AVAILABLE,
                    deduplication_key="dataset_object_id_within_frame",
                ),
                AnnotationCount(
                    value=raw_rows,
                    unit=AnnotationUnit.ANNOTATION_ROWS,
                    task="multi_class_3d_object_detection",
                    scope="sum of every supporting agent's native YAML rows",
                    coordinate_frame_id="world",
                    temporal_basis="single ordered cooperative frame",
                    supervision_origin=SupervisionOrigin.NATIVE,
                    ground_truth_state=GroundTruthState.AVAILABLE,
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
                    task="multi_class_3d_object_detection",
                    scope=scope,
                    modalities=(SensorModality.LIDAR,),
                    source_reference=ProvenanceRef(
                        source_id="V2X-Real.native_annotations",
                        revision=DATASET_REFERENCE_COMMIT,
                    ),
                    evaluation_route=(
                        f"official V2X-Real {self.config.mode.value.upper()} protocol"
                    ),
                ),
            ),
            missing_raw_assets=tuple(missing_assets),
            integrity_exceptions=tuple(integrity_exceptions),
            evaluation_protocol=EvaluationProtocol(
                protocol_name=(
                    f"V2X-Real {self.config.mode.value.upper()} multi-class "
                    "cooperative 3D detection"
                ),
                evaluation_frame=f"agent:{selection.receiver_id}:lidar",
                evaluation_roi=None,
                model_roi=None,
                official_metric="multi-class 3D AP at protocol IoU thresholds",
                output_format=None,
                hidden_test_gt=False,
                requires_external_submission=False,
                evaluator_reference="ucla-mobility/QuantV2X",
            ),
            provenance=SceneProvenance(
                dataset=DatasetVariantProvenance(
                    dataset_id="V2X-Real",
                    source_family="OpenCOOD-family real heterogeneous release",
                    dataset_version=None,
                    release_version="V2X-Real-Lidar-Cameras",
                    dataset_variant=VARIANT,
                    sequence_id=scenario_id,
                    raw_split=split,
                    raw_sample_id=f"{split}/{scenario_id}/{frame_token}",
                    raw_layout_variant=self._layout,
                    payload_root_overrides=(),
                    split_assignment_provenance=native_directory_split(
                        raw_split=split,
                        granularity=ManifestRecordGranularity.LOGICAL_FRAME,
                        assignment_key=(
                            "split/scenario_id/official_mode_receiver/frame_token"
                        ),
                    ),
                    dataset_root_identity=self.config.dataset_root_identity,
                ),
                receiver_selection=selection.provenance,
                applied_overlays=self.config.overlays.digests_for(
                    "V2X-Real", VARIANT
                ),
                raw_record_ids=raw_record_ids,
                adapter_id=ADAPTER_ID,
                adapter_version=ADAPTER_VERSION,
                decoder_policy_digest=None,
            ),
        )

    def _excluded_scenario(self, split: str, scenario_id: str) -> bool:
        if split == "train" and scenario_id == QUARANTINED_SCENARIO:
            return True
        return self.config.apply_pinned_official_date_filter and OFFICIAL_DATE_FILTER in scenario_id

    def _isolated_camera_record(
        self,
        split: str,
        scenario_id: str,
        frame_token: str,
        protocol_order: Sequence[str],
    ) -> bool:
        return (
            split == "test"
            and scenario_id == ISOLATED_CAMERA_SCENARIO
            and frame_token == ISOLATED_CAMERA_FRAME
            and ISOLATED_CAMERA_AGENT in protocol_order
        )

    @staticmethod
    def _malformed_lidar_record(
        split: str,
        scenario_id: str,
        frame_token: str,
        protocol_order: Sequence[str],
    ) -> bool:
        return (
            split == "train"
            and scenario_id == MALFORMED_LIDAR_SCENARIO
            and frame_token == MALFORMED_LIDAR_FRAME
            and MALFORMED_LIDAR_AGENT in protocol_order
        )

    @staticmethod
    def _camera_alias_record(
        split: str,
        scenario_id: str,
        frame_token: str,
        protocol_order: Sequence[str],
    ) -> bool:
        return (
            split == "train"
            and scenario_id == CAMERA_ALIAS_SCENARIO
            and frame_token in CAMERA_ALIAS_FRAMES
            and CAMERA_ALIAS_AGENT in protocol_order
        )

    def _camera_record_blocked(
        self,
        split: str,
        scenario_id: str,
        frame_token: str,
        protocol_order: Sequence[str],
    ) -> bool:
        return self.config.sensor_mode != "lidar_only" and self._isolated_camera_record(
            split, scenario_id, frame_token, protocol_order
        )

    def _sensors(
        self,
        *,
        split: str,
        scenario_id: str,
        frame_token: str,
        agent_id: str,
        agent_root: Path,
        metadata: Mapping[str, Any],
        decoded: DecodedYaml,
        source: ProvenanceRef,
    ) -> tuple[list[SensorObservation], list[TransformEdge], set[str]]:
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
        encoding = MetadataEncodingDescriptor(
            format="YAML",
            encoding_id="v2xreal-yaml-bounded-safe-v1",
            observed_tags_or_types=decoded.python_tags_seen,
            decoder_id="geoproof.metadata.safe_yaml",
            decoder_version="1.0.0",
            decoder_policy_digest=None,
            unknown_tag_behavior="fail",
            source_digest=decoded.source_sha256,
            decoded=True,
        )
        lidar_path = agent_root / f"{frame_token}.bin"
        require_payload(lidar_path, "LiDAR", dataset_id="V2X-Real")
        if lidar_path.stat().st_size % 16 != 0:
            raise AdapterValidationError(
                f"V2X-Real LiDAR is not float32 Nx4: {lidar_path}"
            )
        observations = [
            SensorObservation(
                observation_id=(
                    f"{split}:{scenario_id}:{frame_token}:{agent_id}:lidar"
                ),
                sensor_id="lidar",
                agent_id=agent_id,
                modality=SensorModality.LIDAR,
                data_ref=raw_ref(
                    self.config.dataset_root, lidar_path, dataset_id="V2X-Real"
                ),
                frame_id=f"agent:{agent_id}:lidar",
                synchronization=synchronization,
                descriptor=SensorDescriptor(
                    point_feature_schema=("x", "y", "z", "native_channel_3"),
                    metadata_mask={
                        "point_feature_schema": True,
                        "calibrated_intensity": False,
                        "nan_xyz_rows_filtered_on_load": True,
                    },
                ),
                intrinsic=None,
                extrinsic_sensor_to_agent=None,
                unsafe_or_opaque_metadata_encoding=encoding,
                provenance=(
                    payload_provenance(
                        self.config.dataset_root,
                        lidar_path,
                        "V2X-Real.raw_lidar",
                        dataset_id="V2X-Real",
                        hash_payload=self.config.hash_payloads,
                    ),
                    source,
                ),
            )
        ]
        edges: list[TransformEdge] = []
        frames: set[str] = set()
        if self.config.sensor_mode == "lidar_only":
            return observations, edges, frames
        raw_left_keys = tuple(
            sorted(
                key
                for key in metadata
                if isinstance(key, str)
                and key in {f"{camera_id}_left" for camera_id in MANDATORY_CAMERAS + OPTIONAL_CAMERAS}
            )
        )
        alias_applies = (
            split == "train"
            and scenario_id == CAMERA_ALIAS_SCENARIO
            and agent_id == CAMERA_ALIAS_AGENT
            and frame_token in CAMERA_ALIAS_FRAMES
        )
        expected_left_keys = tuple(
            f"{camera_id}_left" for camera_id in MANDATORY_CAMERAS + OPTIONAL_CAMERAS
        )
        if alias_applies:
            if raw_left_keys != expected_left_keys or any(
                camera_id in metadata
                for camera_id in MANDATORY_CAMERAS + OPTIONAL_CAMERAS
            ):
                raise AdapterValidationError(
                    "Approved V2X-Real camera alias selector does not contain exactly "
                    "cam1_left through cam4_left without conflicting logical keys"
                )
        elif raw_left_keys:
            raise AdapterValidationError(
                f"Unauthorized V2X-Real _left camera keys {raw_left_keys} in "
                f"{source.uri}; no global suffix alias is permitted"
            )
        clean_pose_value = metadata.get("true_ego_pose", metadata.get("lidar_pose"))
        clean_pose = np.asarray(clean_pose_value, dtype=np.float64)
        if clean_pose.shape != (6,) or not np.isfinite(clean_pose).all():
            raise AdapterValidationError(
                f"Invalid V2X-Real true_ego_pose for {agent_id}/{frame_token}"
            )
        for camera_id in MANDATORY_CAMERAS + OPTIONAL_CAMERAS:
            raw_camera_key = f"{camera_id}_left" if alias_applies else camera_id
            camera_metadata = metadata.get(raw_camera_key)
            camera_path = agent_root / f"{frame_token}_{camera_id}.jpeg"
            if camera_id in MANDATORY_CAMERAS:
                require_payload(camera_path, camera_id, dataset_id="V2X-Real")
                if not isinstance(camera_metadata, Mapping):
                    raise AdapterValidationError(
                        f"Missing mandatory {camera_id} calibration in {source.uri}"
                    )
            else:
                present_file = camera_path.is_file() and camera_path.stat().st_size > 0
                present_metadata = isinstance(camera_metadata, Mapping)
                if not present_file and not present_metadata:
                    continue
                if present_file != present_metadata:
                    raise AdapterValidationError(
                        f"Optional {camera_id} payload/calibration mismatch in {agent_root}"
                    )
            assert isinstance(camera_metadata, Mapping)
            alias_provenance = (
                ProvenanceRef(
                    source_id="GeoProof.V2XReal.explicit_camera_key_alias",
                    uri=source.uri,
                    revision=ADAPTER_VERSION,
                    sha256=source.sha256,
                    note=(
                        f"approved exact selector {split}/{scenario_id}/{agent_id}/"
                        f"{frame_token}: raw_key={raw_camera_key}; "
                        f"logical_camera_id={camera_id}; raw metadata was not modified"
                    ),
                )
                if alias_applies
                else source
            )
            intrinsic = finite_matrix(
                camera_metadata.get("intrinsic"), (3, 3), f"{camera_id}.intrinsic"
            )
            native_declared_extrinsic = finite_matrix(
                camera_metadata.get("extrinsic"),
                (4, 4),
                f"{camera_id}.extrinsic",
            )
            declared_matrix_provenance: ProvenanceRef | None = None
            try:
                declared_extrinsic: np.ndarray | None = as_transform(
                    native_declared_extrinsic
                )
            except TransformGraphError as error:
                rotation = native_declared_extrinsic[:3, :3]
                determinant = float(np.linalg.det(rotation))
                orthogonality_residual = float(
                    np.max(np.abs(rotation @ rotation.T - np.eye(3)))
                )
                is_exact_authorized_alias_reflection = (
                    alias_applies
                    and np.allclose(
                        native_declared_extrinsic[3],
                        (0.0, 0.0, 0.0, 1.0),
                        atol=1e-9,
                    )
                    and np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-6)
                    and np.isclose(determinant, -1.0, atol=1e-6)
                )
                if not is_exact_authorized_alias_reflection:
                    raise AdapterValidationError(
                        "Native V2X-Real camera extrinsic must be a proper camera-to-"
                        f"LiDAR SE(3) transform for {camera_id} in {source.uri}; "
                        f"rotation_determinant={determinant:.17g}; "
                        "orthogonality_max_abs_residual="
                        f"{orthogonality_residual:.17g}"
                    ) from error
                declared_extrinsic = None
                declared_matrix_provenance = ProvenanceRef(
                    source_id="V2X-Real.raw_declared_camera_convention_matrix",
                    uri=source.uri,
                    revision=ADAPTER_VERSION,
                    sha256=source.sha256,
                    note=json.dumps(
                        {
                            "determinant": determinant,
                            "graph_eligible_se3": False,
                            "matrix_4x4": [
                                [float(value) for value in row]
                                for row in native_declared_extrinsic
                            ],
                            "orthogonality_max_abs_residual": (
                                orthogonality_residual
                            ),
                            "raw_camera_key": raw_camera_key,
                            "reason": (
                                "exact_sha_pinned_alias_record_"
                                "determinant_minus_one_axis_convention"
                            ),
                        },
                        sort_keys=True,
                        separators=(",", ":"),
                    ),
                )
            cords = np.asarray(camera_metadata.get("cords"), dtype=np.float64)
            if cords.shape != (6,) or not np.isfinite(cords).all():
                raise AdapterValidationError(f"Invalid {camera_id}.cords in {source.uri}")
            quantv2x_physical_extrinsic, quantv2x_projection = (
                v2xreal_official_camera_matrices(cords, clean_pose)
            )
            quantv2x_physical_extrinsic = as_transform(
                quantv2x_physical_extrinsic
            )
            quantv2x_provenance = ProvenanceRef(
                source_id="ucla-mobility/QuantV2X.V2XREALBaseDataset.camera_projection",
                uri=(
                    "https://github.com/ucla-mobility/QuantV2X/blob/"
                    f"{REFERENCE_COMMIT}/opencood/data_utils/datasets/basedataset/"
                    "v2xreal_basedataset.py"
                ),
                revision=REFERENCE_COMMIT,
                note=json.dumps(
                    {
                        "authoritative_for_sensor_geometry": (
                            declared_extrinsic is None
                        ),
                        "camera_pose_cords": [float(value) for value in cords],
                        "lidar_pose_clean": [
                            float(value) for value in clean_pose
                        ],
                        "physical_camera_pose_to_lidar_4x4": [
                            [float(value) for value in row]
                            for row in quantv2x_physical_extrinsic
                        ],
                        "projection_camera_to_lidar_4x4": [
                            [float(value) for value in row]
                            for row in quantv2x_projection
                        ],
                        "projection_rotation_determinant": float(
                            np.linalg.det(quantv2x_projection[:3, :3])
                        ),
                        "reason": (
                            "exact alias record requires the pinned cords-derived "
                            "physical pose because its declared matrix is an "
                            "improper axis convention"
                            if declared_extrinsic is None
                            else
                            "pinned upstream projection-equivalence diagnostic; "
                            "the native camN.extrinsic field is the declared "
                            "camera-to-LiDAR calibration"
                        ),
                    },
                    sort_keys=True,
                    separators=(",", ":"),
                ),
            )
            native_declared_is_authoritative = declared_extrinsic is not None
            authoritative_extrinsic = (
                declared_extrinsic
                if native_declared_is_authoritative
                else quantv2x_physical_extrinsic
            )
            camera_frame = (
                f"agent:{agent_id}:{camera_id}:opencv"
                if native_declared_is_authoritative
                else f"agent:{agent_id}:{camera_id}:ue4_physical"
            )
            frames.add(camera_frame)
            authoritative_calibration = CalibrationDescriptor(
                calibration_id=f"{split}:{scenario_id}:{agent_id}:{camera_id}_to_lidar",
                source_frame=camera_frame,
                target_frame=f"agent:{agent_id}:lidar",
                transform_4x4=matrix_to_tuple(authoritative_extrinsic),
                calibration_method=(
                    "native V2X-Real camN.extrinsic field, declared by the dataset "
                    "as camera-to-LiDAR; authoritative observation calibration"
                    if native_declared_is_authoritative
                    else
                    "proper physical camera-to-LiDAR SE(3) derived from camN.cords "
                    "and true_ego_pose by the pinned QuantV2X convention for the "
                    "exact SHA-pinned determinant-minus-one alias record"
                ),
                calibration_timestamp=None,
                is_static=True,
                nominal_accuracy=None,
                covariance_6x6=None,
                covariance_known=False,
                source_reference=(
                    alias_provenance
                    if native_declared_is_authoritative
                    else quantv2x_provenance
                ),
            )
            edges.append(
                TransformEdge(
                    edge_id=authoritative_calibration.calibration_id,
                    calibration=authoritative_calibration,
                    timestamp=None,
                    is_nominal=False,
                    supervision_origin=(
                        SupervisionOrigin.NATIVE
                        if native_declared_is_authoritative
                        else SupervisionOrigin.DERIVED_GEOMETRY
                    ),
                )
            )
            observation_id = (
                f"{split}:{scenario_id}:{frame_token}:{agent_id}:{camera_id}"
            )
            camera_geometry = camera_geometry_provenance(
                CameraGeometryDescriptor(
                    observation_id=observation_id,
                    optical_convention=CameraOpticalConvention.OPENCV_PINHOLE_XYZ,
                    optical_to_sensor_basis=(
                        (
                            (1.0, 0.0, 0.0),
                            (0.0, 1.0, 0.0),
                            (0.0, 0.0, 1.0),
                        )
                        if native_declared_is_authoritative
                        else tuple(
                            tuple(float(value) for value in row)
                            for row in CAMERA_AXIS_UE4_TO_OPENCV[:3, :3]
                        )
                    ),
                    physical_sensor_frame_id=camera_frame,
                    derivation_method=(
                        "native camN.extrinsic already maps the observation's "
                        "OpenCV optical camera frame into LiDAR coordinates"
                        if native_declared_is_authoritative
                        else
                        "exact SHA-pinned alias record uses the pinned OpenCV-to-"
                        "UE4 basis followed by the cords-derived proper physical "
                        "camera-to-LiDAR SE(3)"
                    ),
                    upstream_reference=(
                        ProvenanceRef(
                            source_id="V2X-Real.native_camera_intrinsic_extrinsic",
                            uri=source.uri,
                            sha256=source.sha256,
                            note=(
                                f"raw_camera_key={raw_camera_key}; "
                                f"frame={camera_frame}"
                            ),
                        )
                        if native_declared_is_authoritative
                        else quantv2x_provenance
                    ),
                )
            )
            camera_distortion = camera_distortion_provenance(
                CameraDistortionDescriptor(
                    observation_id=observation_id,
                    distortion_model=CameraDistortionModel.NOT_PUBLISHED,
                    coefficients=(),
                    coefficient_names=(),
                    pixel_domain_state=CameraPixelDomainState.UNKNOWN,
                    correction_applied_by_adapter=False,
                    upstream_reference=ProvenanceRef(
                        source_id=(
                            "ucla-mobility/QuantV2X.V2XREALBaseDataset."
                            "direct_pinhole_camera_loading"
                        ),
                        uri=(
                            "https://github.com/ucla-mobility/QuantV2X/blob/"
                            f"{REFERENCE_COMMIT}/opencood/data_utils/datasets/"
                            "basedataset/v2xreal_basedataset.py"
                        ),
                        revision=REFERENCE_COMMIT,
                        note=(
                            "JPEG pixels are paired directly with camN.intrinsic and "
                            "camN.extrinsic, but neither the release nor pinned loader "
                            "publishes lens distortion, rectification parameters, or "
                            "an affirmative ideal-pinhole pixel-domain guarantee."
                        ),
                    ),
                )
            )
            observations.append(
                SensorObservation(
                    observation_id=observation_id,
                    sensor_id=camera_id,
                    agent_id=agent_id,
                    modality=SensorModality.CAMERA,
                    data_ref=raw_ref(
                        self.config.dataset_root,
                        camera_path,
                        dataset_id="V2X-Real",
                    ),
                    frame_id=camera_frame,
                    synchronization=synchronization,
                    descriptor=SensorDescriptor(
                        metadata_mask={
                            "role_dependent_camera_availability": True,
                            "native_declared_extrinsic_preserved_in_transform_graph": (
                                native_declared_is_authoritative
                            ),
                            "native_declared_det_minus_one_preserved_as_provenance": (
                                declared_matrix_provenance is not None
                            ),
                            "raw_declared_camera_to_lidar_authoritative": (
                                native_declared_is_authoritative
                            ),
                            "quantv2x_cords_projection_authoritative": (
                                not native_declared_is_authoritative
                            ),
                            "quantv2x_cords_transform_preserved_as_provenance_only": (
                                native_declared_is_authoritative
                            ),
                            "pinned_ue4_to_opencv_reflection_documented": True,
                            "reflection_is_se3": False,
                            "explicit_camera_key_alias_applied": alias_applies,
                            "raw_camera_key_retained_in_alias_provenance": alias_applies,
                        }
                    ),
                    intrinsic=tuple(
                        tuple(float(value) for value in row) for row in intrinsic
                    ),
                    extrinsic_sensor_to_agent=authoritative_calibration,
                    unsafe_or_opaque_metadata_encoding=encoding,
                    provenance=(
                        payload_provenance(
                            self.config.dataset_root,
                            camera_path,
                            "V2X-Real.raw_camera",
                            dataset_id="V2X-Real",
                            hash_payload=self.config.hash_payloads,
                        ),
                        source,
                        *((alias_provenance,) if alias_applies else ()),
                        quantv2x_provenance,
                        *(
                            (declared_matrix_provenance,)
                            if declared_matrix_provenance is not None
                            else ()
                        ),
                        camera_geometry,
                        camera_distortion,
                    ),
                )
            )
        return observations, edges, frames

    def _objects_for_agent(
        self,
        destination: dict[str, WorldObject],
        *,
        metadata: Mapping[str, Any],
        split: str,
        scenario_id: str,
        frame_token: str,
        agent_id: str,
        source: ProvenanceRef,
    ) -> tuple[LocalObjectAnnotation, ...]:
        vehicles = metadata.get("vehicles", {})
        if not isinstance(vehicles, Mapping):
            raise AdapterValidationError("V2X-Real vehicles field is not a mapping")
        result: list[LocalObjectAnnotation] = []
        for raw_id in sorted(vehicles, key=str):
            record = vehicles[raw_id]
            if not isinstance(record, Mapping):
                raise AdapterValidationError(f"Object {raw_id!r} is not a mapping")
            raw_text = str(raw_id)
            annotation_uid = (
                f"V2X-Real:annotation:{self.config.mode.value}:{split}:"
                f"{scenario_id}:{frame_token}:{agent_id}:{raw_text}"
            )
            row_source = annotation_row_provenance(
                source,
                source_id="V2X-Real.native_annotation_row",
                collection_key="vehicles",
                agent_id=agent_id,
                raw_object_id=raw_text,
                annotation_uid=annotation_uid,
            )
            candidate = _world_object(
                record,
                raw_object_id=raw_text,
                split=split,
                scenario_id=scenario_id,
                frame_token=frame_token,
                agent_id=agent_id,
                annotation_uid=annotation_uid,
                source=row_source,
            )
            result.append(
                local_annotation(
                    candidate,
                    annotation_uid=annotation_uid,
                    agent_id=agent_id,
                    raw_object_id=raw_text,
                    source_sensor_id="lidar",
                    track_id=None,
                    provenance=row_source,
                )
            )
            _associate_v2xreal_frame_object(
                destination,
                candidate,
                agent_id=agent_id,
                annotation_uid=annotation_uid,
                frame_token=frame_token,
            )
        return tuple(result)


def _role(agent_id: str, metadata: Mapping[str, Any]) -> AgentRole:
    try:
        expected_infra = int(agent_id) < 0
    except ValueError as error:
        raise AdapterValidationError(
            f"V2X-Real agent ID is not a signed integer: {agent_id!r}"
        ) from error
    declared = metadata.get("infra")
    if declared is None or bool(declared) != expected_infra:
        raise AdapterValidationError(
            f"V2X-Real agent {agent_id!r} has inconsistent infra={declared!r}"
        )
    return AgentRole.INFRASTRUCTURE if expected_infra else AgentRole.VEHICLE


def _mode_semantics(mode: V2XRealMode) -> tuple[CooperationMode, AgentRole]:
    if mode is V2XRealMode.VC:
        return CooperationMode.VC, AgentRole.VEHICLE
    if mode is V2XRealMode.IC:
        return CooperationMode.IC, AgentRole.INFRASTRUCTURE
    if mode is V2XRealMode.V2V:
        return CooperationMode.V2V, AgentRole.VEHICLE
    return CooperationMode.I2I, AgentRole.INFRASTRUCTURE


def _canonical_class(raw_class: str) -> str:
    value = raw_class.lower()
    if value in {"longvehicle", "car", "policecar"}:
        return "vehicle"
    if value in {
        "child",
        "roadworker",
        "pedestrian",
        "scooter",
        "scooterrider",
        "motorcycle",
        "motorcylerider",
        "bicyclerider",
        "bicycle",
    }:
        return "pedestrian"
    if value in {"truck", "van", "trashcan", "concretetruck", "bus"}:
        return "truck"
    return "other"


def _world_object(
    record: Mapping[str, Any],
    *,
    raw_object_id: str,
    split: str,
    scenario_id: str,
    frame_token: str,
    agent_id: str,
    annotation_uid: str,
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
            f"Malformed V2X-Real box for object {raw_object_id!r}"
        )
    if np.any(extent <= 0):
        raise AdapterValidationError(
            f"Non-positive V2X-Real extent for object {raw_object_id!r}"
        )
    rotation = opencood_pose_to_world(
        (0.0, 0.0, 0.0, angle[0], angle[1], angle[2])
    )[:3, :3]
    roll, yaw, pitch = np.deg2rad(angle)
    raw_class = str(record.get("obj_type", "unknown"))
    return WorldObject(
        object_uid=(
            f"V2X-Real:object:{split}:{scenario_id}:{frame_token}:{raw_object_id}"
        ),
        dataset_object_id=raw_object_id,
        track_id=None,
        raw_class=raw_class,
        canonical_class=_canonical_class(raw_class),
        canonical_parent="dynamic_object",
        box3d=Box3D(
            center_xyz=tuple(float(value) for value in location + center),
            size_lwh=tuple(float(value) for value in extent * 2.0),
            orientation=Orientation3D(
                quaternion_xyzw=rotation_to_quaternion_xyzw(rotation),
                roll_pitch_yaw=(float(roll), float(pitch), float(yaw)),
                observed_dof_mask=(True, True, True),
            ),
            frame_id="world",
        ),
        box_timestamp=None,
        velocity=None,
        acceleration=None,
        state={
            "source_agent_ids": (agent_id,),
            "source_annotation_uids": (annotation_uid,),
            "source_frame_token": frame_token,
            "raw_attribute": str(record.get("attribute"))
            if record.get("attribute") is not None
            else None,
        },
        visibility={},
        annotation_quality=None,
        source_annotation_id=raw_object_id,
        supervision_origin=SupervisionOrigin.NATIVE,
        provenance=(source,),
    )


def _geometry_variant(
    candidate: WorldObject,
) -> dict[str, object]:
    return {
        "source_annotation_id": candidate.source_annotation_id,
        "raw_class": candidate.raw_class,
        "center_xyz": candidate.box3d.center_xyz,
        "size_lwh": candidate.box3d.size_lwh,
        "quaternion_xyzw": candidate.box3d.orientation.quaternion_xyzw,
        "roll_pitch_yaw": candidate.box3d.orientation.roll_pitch_yaw,
        "raw_attribute": candidate.state.get("raw_attribute"),
    }


def _geometry_delta(
    canonical: WorldObject, candidate: WorldObject
) -> dict[str, float | bool]:
    canonical_quaternion = np.asarray(
        canonical.box3d.orientation.quaternion_xyzw, dtype=np.float64
    )
    candidate_quaternion = np.asarray(
        candidate.box3d.orientation.quaternion_xyzw, dtype=np.float64
    )
    quaternion_dot = float(
        np.clip(abs(np.dot(canonical_quaternion, candidate_quaternion)), 0.0, 1.0)
    )
    return {
        "center_max_abs_m": float(
            np.max(
                np.abs(
                    np.asarray(canonical.box3d.center_xyz)
                    - np.asarray(candidate.box3d.center_xyz)
                )
            )
        ),
        "size_max_abs_m": float(
            np.max(
                np.abs(
                    np.asarray(canonical.box3d.size_lwh)
                    - np.asarray(candidate.box3d.size_lwh)
                )
            )
        ),
        "orientation_delta_rad": float(2.0 * math.acos(quaternion_dot)),
        "raw_class_match": canonical.raw_class == candidate.raw_class,
    }


def _associate_v2xreal_frame_object(
    destination: dict[str, WorldObject],
    candidate: WorldObject,
    *,
    agent_id: str,
    annotation_uid: str,
    frame_token: str,
) -> None:
    """Associate native keys while preserving observation-specific boxes.

    Pinned V2X-Real/QuantV2X deduplicates cross-agent rows by the native
    object key and retains the first protocol-ordered occurrence. Real rows
    for that key carry observation-specific box differences, so the generic
    exact-geometry association rule is not applicable. Agent iteration is the
    explicit official protocol order; its first row supplies canonical
    geometry and every native row remains in AgentFrame.local_objects.
    """

    association_key = str(candidate.dataset_object_id)
    existing = destination.get(association_key)
    if existing is None:
        destination[association_key] = replace(
            candidate,
            state={
                **dict(candidate.state),
                "canonical_geometry_source_agent_id": agent_id,
                "canonical_geometry_policy": (
                    "first_official_protocol_agent_native_row"
                ),
                "native_object_id_scope": "frame_local_cross_agent",
                "source_geometry_variants": {
                    agent_id: _geometry_variant(candidate)
                },
                "source_geometry_deltas_from_canonical": {
                    agent_id: {
                        "center_max_abs_m": 0.0,
                        "size_max_abs_m": 0.0,
                        "orientation_delta_rad": 0.0,
                        "raw_class_match": True,
                    }
                },
                "source_geometry_disagreement_observed": False,
            },
        )
        return

    source_agent_ids = tuple(
        sorted(set(existing.state.get("source_agent_ids", ())) | {agent_id})
    )
    source_annotation_uids = tuple(
        sorted(
            set(existing.state.get("source_annotation_uids", ()))
            | {annotation_uid}
        )
    )
    geometry_variants = dict(existing.state.get("source_geometry_variants", {}))
    geometry_variants[agent_id] = _geometry_variant(candidate)
    geometry_deltas = dict(
        existing.state.get("source_geometry_deltas_from_canonical", {})
    )
    geometry_deltas[agent_id] = _geometry_delta(existing, candidate)
    disagreement = any(
        bool(delta["center_max_abs_m"])
        or bool(delta["size_max_abs_m"])
        or bool(delta["orientation_delta_rad"])
        or not bool(delta["raw_class_match"])
        for delta in geometry_deltas.values()
    )
    association_source_id = (
        "GeoProof.V2X-Real.native_frame_object_id_receiver_geometry_association"
    )
    association = ProvenanceRef(
        source_id=association_source_id,
        revision=ADAPTER_VERSION,
        note=(
            f"Associated {len(source_annotation_uids)} native rows by exact "
            f"within-frame V2X-Real object key={association_key}; retained "
            "the first official-protocol agent row as canonical geometry and "
            "preserved every observation-specific row under its source agent"
        ),
    )
    native = tuple(
        item
        for item in existing.provenance
        if item.source_id != association_source_id
    )
    by_identity = {
        (
            item.source_id,
            item.uri or "",
            item.revision or "",
            item.sha256 or "",
            item.note or "",
        ): item
        for item in native + candidate.provenance + (association,)
    }
    destination[association_key] = replace(
        existing,
        state={
            **dict(existing.state),
            "source_agent_ids": source_agent_ids,
            "source_annotation_uids": source_annotation_uids,
            "source_frame_token": frame_token,
            "association_method": (
                "exact_within_frame_native_object_id_with_"
                "first_protocol_agent_canonical_geometry"
            ),
            "source_geometry_variants": geometry_variants,
            "source_geometry_deltas_from_canonical": geometry_deltas,
            "source_geometry_disagreement_observed": disagreement,
        },
        provenance=tuple(by_identity[key] for key in sorted(by_identity)),
        supervision_origin=SupervisionOrigin.DERIVED_MATCHING,
    )


def _annotation_scope() -> AnnotationScope:
    return AnnotationScope(
        classes={
            name: ClassScope(
                canonical_class=name,
                status=ClassScopeStatus.EXHAUSTIVE,
                range_m=None,
                notes="Pinned QuantV2X super-class mapping; raw class remains preserved",
            )
            for name in ("vehicle", "pedestrian", "truck")
        }
        | {
            "other": ClassScope(
                canonical_class="other",
                status=ClassScopeStatus.UNKNOWN,
                range_m=None,
                notes="Unrecognized native classes are retained rather than dropped",
            )
        },
        ontology_version="geoproof-v2x-ontology-v1",
    )


def _isolated_camera_exception(
    split: str, scenario_id: str, frame_token: str
) -> IntegrityException:
    return IntegrityException(
        exception_id="v2x_real_integrity_v1:isolated_zero_byte_cam1",
        selector={
            "split": split,
            "scene_id": scenario_id,
            "agent_id": ISOLATED_CAMERA_AGENT,
            "frame_id": frame_token,
        },
        classification=IntegrityClassification.RECOVERABLE_ACQUISITION_DEFECT,
        evidence=(
            ProvenanceRef(
                source_id="ucla-mobility/QuantV2X.V2XREALBaseDataset.load_camera_files",
                revision=REFERENCE_COMMIT,
                note="cam1 and cam2 are mandatory; local cam1 is zero bytes",
            ),
        ),
        rationale=(
            "Acquisition corruption is not modality dropout. Camera and multimodal "
            "use are blocked; LiDAR-only use requires all independent checks to pass."
        ),
        allowed_uses=("lidar_only_training", "lidar_only_evaluation"),
        blocked_uses=(
            "camera_training",
            "multimodal_training",
            "camera_evaluation",
            "multimodal_evaluation",
        ),
        action="Reacquire cam1; never synthesize or reinterpret the missing image.",
        review_status=ReviewStatus.APPROVED,
        supersedes=None,
    )
