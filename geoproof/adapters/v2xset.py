"""Reference adapter for the immutable V2XSet OpenCOOD-family release."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Iterable, Literal, Mapping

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
    LocalObjectAnnotation,
    ManifestRecordGranularity,
    MetadataEncodingDescriptor,
    Orientation3D,
    ProvenanceRef,
    RawLayoutVariant,
    ReceiverSourceKind,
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
from geoproof.exceptions import AdapterValidationError, MissingAssetError
from geoproof.geometry.se3 import (
    as_transform,
    invert_transform,
    matrix_to_tuple,
    opencood_pose_to_world,
    opencood_x1_to_x2,
    rotation_to_quaternion_xyzw,
)
from geoproof.metadata.safe_yaml import DecodedYaml, load_bounded_yaml
from geoproof.overlays.engine import OverlayBundle, RecordContext
from geoproof.adapters.opencood_family import (
    annotation_row_provenance,
    associate_frame_local_object,
    cooperation_mode,
    derive_capabilities,
    finite_matrix,
    opencood_reference_receiver_id as _shared_reference_receiver_id,
    optional_finite_float,
    payload_provenance,
    raw_ref,
    require_pose6,
    same_object_geometry,
    validate_split_request,
)

ADAPTER_ID = "geoproof.adapters.v2xset"
ADAPTER_VERSION = "1.3.0"
LAYOUT_ID = "v2xset.opencood.release.v1"
CAMERA_IDS = ("camera0", "camera1", "camera2", "camera3")
SPLIT_NAMES = ("train", "validate", "test")
OPENCOOD_REFERENCE_COMMIT = "31ba16025da27ffe4e336f011290dfbc66f9a1f1"
QUANTV2X_REFERENCE_COMMIT = "de0d482ac23d8dadf4ce5bc37ab47fa37f4f5aa3"
OPENCOOD_OPTICAL_TO_PHYSICAL_CAMERA_BASIS = (
    (0.0, 0.0, 1.0),
    (1.0, 0.0, 0.0),
    (0.0, -1.0, 0.0),
)


class V2XSetReceiverPolicy(str, Enum):
    OPENCOOD_REFERENCE = "opencood_reference"
    GEOPROOF_EXPERIMENTAL = "geoproof_experimental"


@dataclass(frozen=True, slots=True)
class V2XSetAdapterConfig:
    dataset_root: Path
    dataset_root_identity: str
    receiver_by_scenario: Mapping[str, str]
    overlays: OverlayBundle
    sensor_mode: Literal["lidar_only", "camera", "multimodal"] = "lidar_only"
    receiver_policy: V2XSetReceiverPolicy = V2XSetReceiverPolicy.GEOPROOF_EXPERIMENTAL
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


def v2xset_layout_descriptor() -> RawLayoutVariant:
    return RawLayoutVariant(
        layout_id=LAYOUT_ID,
        dataset_id="V2XSet",
        release_id="V2XSet-full",
        description=(
            "Native V2XSet OpenCOOD hierarchy: split/scenario/agent/frame.{yaml,pcd,png}"
        ),
        native_format="OpenCOOD YAML + PCD + PNG",
        authoritative_root_roles=("cooperative_payload",),
        detector_version="1.0.0",
        source_reference=ProvenanceRef(
            source_id="DerrickXuNu/v2x-vit",
            uri="https://github.com/DerrickXuNu/v2x-vit",
            note="V2XSet release family and original loader conventions",
        ),
    )


class V2XSetAdapter:
    """Construct canonical scenes without importing an upstream loader at runtime."""

    DATASET_ID = "V2XSet"
    VARIANT = "full"
    RELEASE_ID = "V2XSet-full"
    ADAPTER_ID = ADAPTER_ID
    ADAPTER_VERSION = ADAPTER_VERSION
    LAYOUT_ID = LAYOUT_ID
    SPLIT_NAMES = SPLIT_NAMES
    CAMERA_IDS = CAMERA_IDS
    LAYOUT_DESCRIPTION = (
        "Native V2XSet OpenCOOD hierarchy: split/scenario/agent/frame.{yaml,pcd,png}"
    )
    LAYOUT_SOURCE_REFERENCE = ProvenanceRef(
        source_id="DerrickXuNu/v2x-vit",
        uri="https://github.com/DerrickXuNu/v2x-vit",
        note="V2XSet release family and original loader conventions",
    )
    EVALUATOR_REFERENCE = "DerrickXuNu/v2x-vit"
    RECEIVER_MAP_SOURCE_ID = "geoproof.v2xset.receiver_by_scenario"
    ENCODING_ID = "v2xset-yaml-audited-python-tags-v1"

    def layout_descriptor(self) -> RawLayoutVariant:
        return v2xset_layout_descriptor()

    def __init__(self, config: V2XSetAdapterConfig) -> None:
        self.config = config
        self._registry = RawLayoutRegistry()
        self._registry.register(self.layout_descriptor(), adapter_id=self.ADAPTER_ID)
        self._layout = self._registry.require(
            config.expected_layout_id, adapter_id=self.ADAPTER_ID
        ).descriptor
        self._validate_root()
        self._decoder_policy_digest = self._find_decoder_policy_digest()

    def _validate_root(self) -> None:
        if not self.config.dataset_root.is_dir():
            raise AdapterValidationError(
                f"{self.DATASET_ID} root does not exist: {self.config.dataset_root}"
            )
        present = tuple(
            split
            for split in self.SPLIT_NAMES
            if (self.config.dataset_root / split).is_dir()
        )
        if not present:
            raise AdapterValidationError(
                f"Unknown {self.DATASET_ID} layout: no registered native split directory is present"
            )
        unexpected = [
            path.name
            for path in self.config.dataset_root.iterdir()
            if path.is_dir() and path.name not in self.SPLIT_NAMES
        ]
        if unexpected:
            raise AdapterValidationError(
                f"Unknown directories at registered {self.DATASET_ID} root: {sorted(unexpected)}"
            )

    def _find_decoder_policy_digest(self) -> str:
        matches = [
            document.digest.sha256
            for document in self.config.overlays.documents_for(
                self.DATASET_ID, self.VARIANT
            )
            if document.overlay_id == "python_tagged_yaml_policy_v1"
        ]
        if len(matches) != 1:
            raise AdapterValidationError(
                "Exactly one python_tagged_yaml_policy_v1 overlay is required"
            )
        return matches[0]

    def iter_scene_keys(
        self, *, splits: Iterable[str] | None = None
    ) -> Iterable[tuple[str, str, str]]:
        requested = validate_split_request(
            splits, self.SPLIT_NAMES, dataset_id=self.DATASET_ID
        )
        for split in requested:
            split_root = self.config.dataset_root / split
            if not split_root.exists():
                continue
            for scenario_root in sorted(path for path in split_root.iterdir() if path.is_dir()):
                scenario_id = scenario_root.name
                context = RecordContext(
                    dataset_id=self.DATASET_ID,
                    variant=self.VARIANT,
                    attributes={"split": split, "scenario_id": scenario_id},
                )
                if not self.config.overlays.decide_use(
                    context, self._use_case(split)
                ).allowed:
                    continue
                receiver_id = self.config.receiver_by_scenario.get(scenario_id)
                if receiver_id is None:
                    raise AdapterValidationError(
                        f"No explicit receiver for {self.DATASET_ID} scenario {scenario_id!r}"
                    )
                receiver_root = scenario_root / receiver_id
                if not receiver_root.is_dir():
                    raise AdapterValidationError(
                        f"Explicit receiver {receiver_id!r} is absent from {scenario_root}"
                    )
                for metadata_path in sorted(receiver_root.glob("*.yaml")):
                    yield split, scenario_id, metadata_path.stem

    def load_scene(self, *, split: str, scenario_id: str, frame_token: str) -> CooperativeScene:
        if split not in self.SPLIT_NAMES:
            raise AdapterValidationError(
                f"Unknown native {self.DATASET_ID} split {split!r}"
            )
        scenario_root = self.config.dataset_root / split / scenario_id
        if not scenario_root.is_dir():
            raise AdapterValidationError(
                f"Missing {self.DATASET_ID} scenario root {scenario_root}"
            )
        context = RecordContext(
            dataset_id=self.DATASET_ID,
            variant=self.VARIANT,
            attributes={"split": split, "scenario_id": scenario_id, "frame_token": frame_token},
        )
        use_case = self._use_case(split)
        decision = self.config.overlays.decide_use(context, use_case)
        if not decision.allowed:
            raise AdapterValidationError(
                f"Overlay policy excludes {split}/{scenario_id} for {use_case}: {decision.reason}"
            )
        integrity_exceptions = self.config.overlays.integrity_exceptions_for(context)

        agent_roots = sorted(path for path in scenario_root.iterdir() if path.is_dir())
        if not agent_roots:
            raise AdapterValidationError(
                f"{self.DATASET_ID} scenario has no agents: {scenario_root}"
            )
        receiver_id = self.config.receiver_by_scenario.get(scenario_id)
        if receiver_id is None:
            raise AdapterValidationError(f"No explicit receiver for scenario {scenario_id!r}")

        decoded_by_agent: dict[str, tuple[Path, DecodedYaml]] = {}
        roles: dict[str, AgentRole] = {}
        for agent_root in agent_roots:
            metadata_path = agent_root / f"{frame_token}.yaml"
            if not metadata_path.is_file():
                raise MissingAssetError(
                    f"Agent {agent_root.name!r} lacks synchronized metadata {metadata_path}"
                )
            decoded = load_bounded_yaml(metadata_path)
            if not isinstance(decoded.value, Mapping):
                raise AdapterValidationError(f"Metadata is not a mapping: {metadata_path}")
            decoded_by_agent[agent_root.name] = (metadata_path, decoded)
            roles[agent_root.name] = self._agent_role(agent_root.name, decoded.value)

        cooperation_mode = _cooperation_mode(roles, receiver_id)
        selection = self._receiver_selection(
            split=split,
            roles=roles,
            receiver_id=receiver_id,
            cooperation_mode=cooperation_mode,
        )

        frames: set[str] = {"world"}
        edges: list[TransformEdge] = []
        agent_frames: list[AgentFrame] = []
        object_candidates: dict[str, WorldObject] = {}
        raw_annotation_rows = 0
        for agent_id in sorted(decoded_by_agent):
            metadata_path, decoded = decoded_by_agent[agent_id]
            metadata = decoded.value
            raw_ref = _raw_ref(
                self.config.dataset_root,
                metadata_path,
                dataset_id=self.DATASET_ID,
            )
            annotation_provenance = ProvenanceRef(
                source_id=f"{self.DATASET_ID}.raw_yaml",
                uri=raw_ref,
                sha256=decoded.source_sha256,
            )
            pose = _require_pose(metadata, metadata_path)
            pose_world = opencood_pose_to_world(pose)
            agent_frame_id = f"agent:{agent_id}:lidar"
            frames.add(agent_frame_id)
            pose_calibration = CalibrationDescriptor(
                calibration_id=f"{split}:{scenario_id}:{frame_token}:{agent_id}:lidar_to_world",
                source_frame=agent_frame_id,
                target_frame="world",
                transform_4x4=matrix_to_tuple(pose_world),
                calibration_method=(
                    f"native {self.DATASET_ID} lidar_pose via pinned OpenCOOD "
                    "CARLA convention"
                ),
                calibration_timestamp=None,
                is_static=False,
                nominal_accuracy=None,
                covariance_6x6=None,
                covariance_known=False,
                source_reference=annotation_provenance,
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
            sensors, camera_edges, camera_frames = self._sensors_for_agent(
                split=split,
                scenario_id=scenario_id,
                frame_token=frame_token,
                agent_id=agent_id,
                agent_root=scenario_root / agent_id,
                metadata=metadata,
                decoded=decoded,
                source=annotation_provenance,
            )
            edges.extend(camera_edges)
            frames.update(camera_frames)
            local_objects = self._merge_objects(
                object_candidates,
                metadata=metadata,
                split=split,
                scenario_id=scenario_id,
                agent_id=agent_id,
                frame_token=frame_token,
                source=annotation_provenance,
            )
            agent_frames.append(
                AgentFrame(
                    agent_id=agent_id,
                    role=roles[agent_id],
                    is_receiver=agent_id == selection.receiver_id,
                    agent_timestamp=_optional_float(metadata.get("timestamp")),
                    pose_frame_id=agent_frame_id,
                    pose_world=matrix_to_tuple(pose_world),
                    pose_covariance=None,
                    pose_covariance_known=False,
                    sensors=tuple(sensors),
                    local_objects=local_objects,
                    availability=AgentAvailability(True, None),
                    provenance=(annotation_provenance,),
                )
            )
            raw_annotation_rows += len(local_objects)

        world_objects = tuple(object_candidates[key] for key in sorted(object_candidates))
        split_provenance = native_directory_split(
            raw_split=split,
            granularity=ManifestRecordGranularity.LOGICAL_FRAME,
            assignment_key="split/scenario_id/frame_token",
        )
        scope = AnnotationScope(
            classes={
                "vehicle": ClassScope(
                    canonical_class="vehicle",
                    status=ClassScopeStatus.EXHAUSTIVE,
                    range_m=None,
                    notes=(
                        f"{self.DATASET_ID} native vehicle annotations under the "
                        "OpenCOOD protocol"
                    ),
                )
            },
            ontology_version="geoproof-v2x-ontology-v1",
        )
        raw_sample_id = f"{split}/{scenario_id}/{frame_token}"
        provenance = SceneProvenance(
            dataset=DatasetVariantProvenance(
                dataset_id=self.DATASET_ID,
                source_family="OpenCOOD-family",
                dataset_version=None,
                release_version=self.VARIANT,
                dataset_variant=self.VARIANT,
                sequence_id=scenario_id,
                raw_split=split,
                raw_sample_id=raw_sample_id,
                raw_layout_variant=self._layout,
                payload_root_overrides=(),
                split_assignment_provenance=split_provenance,
                dataset_root_identity=self.config.dataset_root_identity,
            ),
            receiver_selection=selection.provenance,
            applied_overlays=self.config.overlays.digests_for(
                self.DATASET_ID, self.VARIANT
            ),
            raw_record_ids={
                "scenario_id": scenario_id,
                "frame_token": frame_token,
                "native_split": split,
            },
            adapter_id=self.ADAPTER_ID,
            adapter_version=self.ADAPTER_VERSION,
            decoder_policy_digest=self._decoder_policy_digest,
        )
        has_camera = any(
            sensor.modality is SensorModality.CAMERA
            for agent in agent_frames
            for sensor in agent.sensors
        )
        return CooperativeScene(
            scene_uid=f"{self.DATASET_ID}:{split}:{scenario_id}:{frame_token}",
            split=split,
            sequence_uid=f"{self.DATASET_ID}:{split}:{scenario_id}",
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
                exhaustive_classes=("vehicle",),
                class_mapping_version=f"{self.DATASET_ID.lower()}-to-geoproof-v1",
                min_visibility_requirement=None,
                min_lidar_points_requirement=1,
                camera_visible_zero_lidar_allowed=False,
                occlusion_annotated=False,
                truncation_annotated=False,
                full_orientation_annotated=True,
                annotation_coordinate_frame="world",
                selection_regime=(
                    f"native {self.DATASET_ID}/OpenCOOD vehicle dictionary"
                ),
            ),
            annotation_counts=(
                AnnotationCount(
                    value=len(world_objects),
                    unit=AnnotationUnit.UNIQUE_OBJECT_IDS,
                    task="3d_object_detection",
                    scope="cooperative world annotations deduplicated by dataset object ID",
                    coordinate_frame_id="world",
                    temporal_basis="single logical cooperative frame",
                    supervision_origin=SupervisionOrigin.DERIVED_MATCHING,
                    ground_truth_state=GroundTruthState.AVAILABLE,
                    deduplication_key="dataset_object_id",
                ),
                AnnotationCount(
                    value=raw_annotation_rows,
                    unit=AnnotationUnit.ANNOTATION_ROWS,
                    task="3d_object_detection",
                    scope="sum of native per-agent YAML vehicle dictionary rows",
                    coordinate_frame_id="world",
                    temporal_basis="single logical cooperative frame",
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
                    task="3d_object_detection",
                    scope=scope,
                    modalities=(SensorModality.LIDAR,),
                    source_reference=ProvenanceRef(
                        source_id=f"{self.DATASET_ID}.native_annotations",
                        note="Native per-agent YAML vehicle dictionaries",
                    ),
                    evaluation_route="local OpenCOOD-family detection evaluation",
                ),
            ),
            missing_raw_assets=(),
            integrity_exceptions=integrity_exceptions,
            evaluation_protocol=EvaluationProtocol(
                protocol_name=(
                    f"{self.DATASET_ID} native OpenCOOD-family cooperative detection"
                ),
                evaluation_frame=f"agent:{selection.receiver_id}:lidar",
                evaluation_roi=None,
                model_roi=None,
                official_metric="3D AP at protocol IoU thresholds",
                output_format=None,
                hidden_test_gt=False,
                requires_external_submission=False,
                evaluator_reference=self.EVALUATOR_REFERENCE,
            ),
            provenance=provenance,
        )

    def _use_case(self, split: str) -> str:
        suffix = "training" if split == "train" else "evaluation"
        if self.config.sensor_mode == "lidar_only":
            return f"lidar_only_{suffix}"
        if self.config.sensor_mode == "camera":
            return f"camera_{suffix}"
        return f"multimodal_{suffix}"

    def _receiver_selection(
        self,
        *,
        split: str,
        roles: Mapping[str, AgentRole],
        receiver_id: str,
        cooperation_mode: CooperationMode,
    ):
        if (
            self.config.receiver_policy.value
            == V2XSetReceiverPolicy.OPENCOOD_REFERENCE.value
        ):
            if split == "train":
                raise AdapterValidationError(
                    "OpenCOOD reference receiver provenance is evaluation-only; "
                    "training receiver policies must be declared experimental"
                )
            expected = opencood_reference_receiver_id(tuple(roles))
            if receiver_id != expected:
                raise AdapterValidationError(
                    f"Explicit receiver {receiver_id!r} conflicts with pinned OpenCOOD "
                    f"reference receiver {expected!r}"
                )
            return select_explicit_receiver(
                roles,
                receiver_id=receiver_id,
                cooperation_mode=cooperation_mode,
                source_kind=ReceiverSourceKind.OFFICIAL_EVALUATION_PROTOCOL,
                source_reference=ProvenanceRef(
                    source_id="DerrickXuNu/OpenCOOD:opencood/data_utils/datasets/basedataset.py",
                    uri=(
                        "https://github.com/DerrickXuNu/OpenCOOD/blob/"
                        f"{OPENCOOD_REFERENCE_COMMIT}/opencood/data_utils/datasets/basedataset.py"
                    ),
                    revision=OPENCOOD_REFERENCE_COMMIT,
                    note="Pinned evaluation loader ordering reproduced exactly",
                ),
                selector_description=(
                    "pinned OpenCOOD evaluation ordering: lexicographic agent sort, "
                    "then move the leading negative RSU behind vehicles, select first"
                ),
            )
        return select_explicit_receiver(
            roles,
            receiver_id=receiver_id,
            cooperation_mode=cooperation_mode,
            source_kind=ReceiverSourceKind.EXPERIMENTAL_POLICY,
            source_reference=ProvenanceRef(
                source_id=self.RECEIVER_MAP_SOURCE_ID,
                note="Immutable, explicit GeoProof scenario-to-receiver experiment",
            ),
            selector_description="exact scenario_id lookup in experimental receiver_by_scenario",
        )

    def _agent_role(self, agent_id: str, metadata: Mapping[str, Any]) -> AgentRole:
        signed_infrastructure = agent_id.startswith("-")
        declared = metadata.get("RSU")
        if declared is not None and bool(declared) != signed_infrastructure:
            raise AdapterValidationError(
                f"{self.DATASET_ID} agent {agent_id!r} has inconsistent "
                f"RSU metadata {declared!r}"
            )
        return AgentRole.INFRASTRUCTURE if signed_infrastructure else AgentRole.VEHICLE

    def _sensors_for_agent(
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
            temporal_regime=TemporalRegime.EXACT_SIMULATION,
            hardware_synced=None,
            posthoc_matched=False,
            nominal_rate_hz=None,
            sensor_timestamp=_optional_float(metadata.get("timestamp")),
            annotation_timestamp=_optional_float(metadata.get("timestamp")),
            reference_timestamp=_optional_float(metadata.get("timestamp")),
            delta_t_seconds=0.0 if metadata.get("timestamp") is not None else None,
            pairing_time_error_seconds=0.0,
            frame_offset=0,
            sync_quality=1.0,
        )
        encoding = MetadataEncodingDescriptor(
            format="YAML",
            encoding_id=self.ENCODING_ID,
            observed_tags_or_types=decoded.python_tags_seen,
            decoder_id="geoproof.metadata.safe_yaml",
            decoder_version="1.0.0",
            decoder_policy_digest=self._decoder_policy_digest,
            unknown_tag_behavior="fail",
            source_digest=decoded.source_sha256,
            decoded=True,
        )
        lidar_path = agent_root / f"{frame_token}.pcd"
        self._require_payload(lidar_path, "LiDAR")
        lidar_provenance = _payload_provenance(
            self.config.dataset_root,
            lidar_path,
            f"{self.DATASET_ID}.raw_lidar",
            dataset_id=self.DATASET_ID,
            hash_payload=self.config.hash_payloads,
        )
        observations = [
            SensorObservation(
                observation_id=f"{split}:{scenario_id}:{frame_token}:{agent_id}:lidar",
                sensor_id="lidar",
                agent_id=agent_id,
                modality=SensorModality.LIDAR,
                data_ref=_raw_ref(
                    self.config.dataset_root,
                    lidar_path,
                    dataset_id=self.DATASET_ID,
                ),
                frame_id=f"agent:{agent_id}:lidar",
                synchronization=synchronization,
                descriptor=SensorDescriptor(
                    point_feature_schema=("x", "y", "z", "intensity"),
                    metadata_mask={"point_feature_schema": True},
                ),
                intrinsic=None,
                extrinsic_sensor_to_agent=None,
                unsafe_or_opaque_metadata_encoding=encoding,
                provenance=(lidar_provenance, source),
            )
        ]
        edges: list[TransformEdge] = []
        frames: set[str] = set()
        if self.config.sensor_mode == "lidar_only":
            return observations, edges, frames
        for camera_id in self.CAMERA_IDS:
            camera_path = agent_root / f"{frame_token}_{camera_id}.png"
            self._require_payload(camera_path, f"camera {camera_id}")
            camera_metadata = metadata.get(camera_id)
            if not isinstance(camera_metadata, Mapping):
                raise AdapterValidationError(
                    f"Missing calibration mapping {camera_id!r} in {agent_root}/{frame_token}.yaml"
                )
            intrinsic = _matrix(camera_metadata.get("intrinsic"), (3, 3), f"{camera_id}.intrinsic")
            raw_lidar_to_camera = as_transform(
                _matrix(camera_metadata.get("extrinsic"), (4, 4), f"{camera_id}.extrinsic")
            )
            camera_pose = np.asarray(camera_metadata.get("cords"), dtype=np.float64)
            if camera_pose.shape != (6,) or not np.isfinite(camera_pose).all():
                raise AdapterValidationError(
                    f"{camera_id}.cords must contain one finite OpenCOOD pose"
                )
            lidar_pose = np.asarray(metadata.get("lidar_pose"), dtype=np.float64)
            camera_to_lidar = invert_transform(raw_lidar_to_camera)
            pinned_camera_to_lidar = opencood_x1_to_x2(camera_pose, lidar_pose)
            calibration_residual = float(
                np.max(np.abs(camera_to_lidar - pinned_camera_to_lidar))
            )
            if calibration_residual > 1.0e-5:
                raise AdapterValidationError(
                    f"{camera_id}.extrinsic does not agree with the pinned "
                    "OpenCOOD camera-cords to LiDAR-pose transform; "
                    f"max_abs_residual={calibration_residual:.9g}"
                )
            camera_frame = f"agent:{agent_id}:{camera_id}"
            frames.add(camera_frame)
            calibration = CalibrationDescriptor(
                calibration_id=f"{split}:{scenario_id}:{agent_id}:{camera_id}_to_lidar",
                source_frame=camera_frame,
                target_frame=f"agent:{agent_id}:lidar",
                transform_4x4=matrix_to_tuple(camera_to_lidar),
                calibration_method=(
                    f"inverse of native {self.DATASET_ID} raw LiDAR-to-physical-"
                    "camera extrinsic; independently matched to pinned QuantV2X "
                    "camera-cords-to-LiDAR-pose geometry; "
                    f"max_abs_residual={calibration_residual:.9g}"
                ),
                calibration_timestamp=None,
                is_static=True,
                nominal_accuracy=None,
                covariance_6x6=None,
                covariance_known=False,
                source_reference=source,
            )
            edges.append(
                TransformEdge(
                    edge_id=calibration.calibration_id,
                    calibration=calibration,
                    timestamp=None,
                    is_nominal=False,
                    supervision_origin=SupervisionOrigin.NATIVE,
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
                        OPENCOOD_OPTICAL_TO_PHYSICAL_CAMERA_BASIS
                    ),
                    physical_sensor_frame_id=camera_frame,
                    derivation_method=(
                        "pinned QuantV2X OPV2VBaseDataset.get_ext_int OpenCV-ray "
                        "to CARLA/UE4 physical-camera basis; the determinant-minus-one "
                        "basis remains outside TransformGraph"
                    ),
                    upstream_reference=ProvenanceRef(
                        source_id=(
                            "ucla-mobility/QuantV2X."
                            "OPV2VBaseDataset.get_ext_int"
                        ),
                        uri=(
                            "https://github.com/ucla-mobility/QuantV2X/blob/"
                            f"{QUANTV2X_REFERENCE_COMMIT}/opencood/data_utils/"
                            "datasets/basedataset/opv2v_basedataset.py"
                        ),
                        revision=QUANTV2X_REFERENCE_COMMIT,
                        note=(
                            "Right-multiplied upstream after the proper physical "
                            "camera-pose-to-LiDAR transform; interpreted here as "
                            "optical coordinates to the physical sensor frame."
                        ),
                    ),
                )
            )
            camera_distortion = camera_distortion_provenance(
                CameraDistortionDescriptor(
                    observation_id=observation_id,
                    distortion_model=CameraDistortionModel.NONE,
                    coefficients=(),
                    coefficient_names=(),
                    pixel_domain_state=CameraPixelDomainState.IDEAL_PINHOLE,
                    correction_applied_by_adapter=False,
                    upstream_reference=ProvenanceRef(
                        source_id=(
                            "ucla-mobility/QuantV2X."
                            "OPV2VBaseDataset.get_ext_int"
                        ),
                        uri=(
                            "https://github.com/ucla-mobility/QuantV2X/blob/"
                            f"{QUANTV2X_REFERENCE_COMMIT}/opencood/data_utils/"
                            "datasets/basedataset/opv2v_basedataset.py"
                        ),
                        revision=QUANTV2X_REFERENCE_COMMIT,
                        note=(
                            "Simulator-rendered OpenCV pinhole images use the "
                            "published 3x3 intrinsic without a distortion model."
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
                    data_ref=_raw_ref(
                        self.config.dataset_root,
                        camera_path,
                        dataset_id=self.DATASET_ID,
                    ),
                    frame_id=camera_frame,
                    synchronization=synchronization,
                    descriptor=SensorDescriptor(metadata_mask={}),
                    intrinsic=tuple(tuple(float(value) for value in row) for row in intrinsic),
                    extrinsic_sensor_to_agent=calibration,
                    unsafe_or_opaque_metadata_encoding=encoding,
                    provenance=(
                        _payload_provenance(
                            self.config.dataset_root,
                            camera_path,
                            f"{self.DATASET_ID}.raw_camera",
                            dataset_id=self.DATASET_ID,
                            hash_payload=self.config.hash_payloads,
                        ),
                        source,
                        camera_geometry,
                        camera_distortion,
                    ),
                )
            )
        return observations, edges, frames

    def _require_payload(self, path: Path, label: str) -> None:
        if not path.is_file() or path.stat().st_size <= 0:
            raise MissingAssetError(
                f"Required {self.DATASET_ID} {label} payload is absent/empty: {path}"
            )

    def _merge_objects(
        self,
        destination: dict[str, WorldObject],
        *,
        metadata: Mapping[str, Any],
        split: str,
        scenario_id: str,
        agent_id: str,
        frame_token: str,
        source: ProvenanceRef,
    ) -> tuple[LocalObjectAnnotation, ...]:
        vehicles = metadata.get("vehicles", {})
        if not isinstance(vehicles, Mapping):
            raise AdapterValidationError(
                f"{self.DATASET_ID} vehicles field is not a mapping"
            )
        local_objects: list[LocalObjectAnnotation] = []
        for raw_object_id in sorted(vehicles, key=str):
            record = vehicles[raw_object_id]
            if not isinstance(record, Mapping):
                raise AdapterValidationError(f"Vehicle {raw_object_id!r} is not a mapping")
            raw_object_id_text = str(raw_object_id)
            annotation_uid = (
                f"{self.DATASET_ID}:annotation:{split}:{scenario_id}:{frame_token}:"
                f"{agent_id}:{raw_object_id_text}"
            )
            row_provenance = _annotation_row_provenance(
                source,
                agent_id=agent_id,
                raw_object_id=raw_object_id_text,
                annotation_uid=annotation_uid,
                dataset_id=self.DATASET_ID,
            )
            candidate = _world_object(
                record=record,
                raw_object_id=raw_object_id_text,
                split=split,
                scenario_id=scenario_id,
                agent_id=agent_id,
                frame_token=frame_token,
                annotation_uid=annotation_uid,
                source=row_provenance,
                dataset_id=self.DATASET_ID,
            )
            local_objects.append(
                LocalObjectAnnotation(
                    annotation_uid=annotation_uid,
                    source_agent_id=agent_id,
                    object_id=raw_object_id_text,
                    track_id=None,
                    raw_class=candidate.raw_class,
                    canonical_class=candidate.canonical_class,
                    box3d=candidate.box3d,
                    timestamp=candidate.box_timestamp,
                    source_sensor_id="lidar",
                    source_annotation_id=raw_object_id_text,
                    supervision_origin=SupervisionOrigin.NATIVE,
                    provenance=(row_provenance,),
                )
            )
            associate_frame_local_object(
                destination,
                candidate,
                association_key=raw_object_id_text,
                agent_id=agent_id,
                annotation_uid=annotation_uid,
                frame_token=frame_token,
                association_source_id=(
                    f"GeoProof.{self.DATASET_ID}.exact_dataset_object_id_association"
                ),
                adapter_version=self.ADAPTER_VERSION,
            )
        return tuple(local_objects)


def _cooperation_mode(roles: Mapping[str, AgentRole], receiver_id: str) -> CooperationMode:
    return cooperation_mode(roles, receiver_id)


def opencood_reference_receiver_id(agent_ids: tuple[str, ...]) -> str:
    """Reproduce the pinned OpenCOOD evaluation loader's agent ordering."""
    return _shared_reference_receiver_id(agent_ids)


def _require_pose(metadata: Mapping[str, Any], source: Path) -> tuple[float, ...]:
    return require_pose6(metadata, source)


def _matrix(value: Any, shape: tuple[int, int], name: str) -> np.ndarray:
    return finite_matrix(value, shape, name)


def _optional_float(value: Any) -> float | None:
    return optional_finite_float(value)


def _raw_ref(root: Path, path: Path, *, dataset_id: str) -> str:
    return raw_ref(root, path, dataset_id=dataset_id)


def _payload_provenance(
    root: Path,
    path: Path,
    source_id: str,
    *,
    dataset_id: str,
    hash_payload: bool,
) -> ProvenanceRef:
    return payload_provenance(
        root,
        path,
        source_id,
        dataset_id=dataset_id,
        hash_payload=hash_payload,
    )


def _world_object(
    *,
    record: Mapping[str, Any],
    raw_object_id: str,
    split: str,
    scenario_id: str,
    agent_id: str,
    frame_token: str,
    annotation_uid: str,
    source: ProvenanceRef,
    dataset_id: str,
) -> WorldObject:
    location = np.asarray(record.get("location"), dtype=np.float64)
    center_offset = np.asarray(record.get("center", (0.0, 0.0, 0.0)), dtype=np.float64)
    extent = np.asarray(record.get("extent"), dtype=np.float64)
    angle = np.asarray(record.get("angle"), dtype=np.float64)
    if any(array.shape != (3,) or not np.isfinite(array).all() for array in (location, center_offset, extent, angle)):
        raise AdapterValidationError(
            f"Malformed box for {dataset_id} object {raw_object_id!r}"
        )
    if np.any(extent <= 0):
        raise AdapterValidationError(
            f"Non-positive extent for {dataset_id} object {raw_object_id!r}"
        )
    raw_class = str(record.get("type", "vehicle")).lower()
    canonical = "vehicle" if raw_class in {"car", "vehicle", "van", "truck", "bus"} else raw_class
    roll, yaw, pitch = np.deg2rad(angle)
    rotation = opencood_pose_to_world((0.0, 0.0, 0.0, angle[0], angle[1], angle[2]))[:3, :3]
    velocity_value = record.get("velocity")
    velocity = None
    if velocity_value is not None:
        raw_velocity = np.asarray(velocity_value, dtype=np.float64)
        if raw_velocity.shape == (3,) and np.isfinite(raw_velocity).all():
            velocity = tuple(float(value) for value in raw_velocity)
    object_uid = (
        f"{dataset_id}:object:{split}:{scenario_id}:{frame_token}:{raw_object_id}"
    )
    return WorldObject(
        object_uid=object_uid,
        dataset_object_id=raw_object_id,
        track_id=None,
        raw_class=raw_class,
        canonical_class=canonical,
        canonical_parent="dynamic_object",
        box3d=Box3D(
            center_xyz=tuple(
                float(value) for value in location + center_offset
            ),
            size_lwh=tuple(float(value) for value in extent * 2.0),
            orientation=Orientation3D(
                quaternion_xyzw=rotation_to_quaternion_xyzw(rotation),
                roll_pitch_yaw=(float(roll), float(pitch), float(yaw)),
                observed_dof_mask=(True, True, True),
            ),
            frame_id="world",
        ),
        box_timestamp=None,
        velocity=velocity,
        acceleration=None,
        state={
            "source_agent_ids": (agent_id,),
            "source_annotation_uids": (annotation_uid,),
            "source_frame_token": frame_token,
        },
        visibility={},
        annotation_quality=None,
        source_annotation_id=raw_object_id,
        supervision_origin=SupervisionOrigin.NATIVE,
        provenance=(source,),
    )


def _annotation_row_provenance(
    source: ProvenanceRef,
    *,
    agent_id: str,
    raw_object_id: str,
    annotation_uid: str,
    dataset_id: str,
) -> ProvenanceRef:
    return annotation_row_provenance(
        source,
        source_id=f"{dataset_id}.native_annotation_row",
        collection_key="vehicles",
        agent_id=agent_id,
        raw_object_id=raw_object_id,
        annotation_uid=annotation_uid,
    )


def _same_object_geometry(left: WorldObject, right: WorldObject) -> bool:
    return same_object_geometry(left, right)


def dataset_root_path_identity(path: str | Path) -> str:
    """Path identity helper; acquisition inventory/checksum identities remain preferable."""

    normalized = str(Path(path).resolve()).replace("\\", "/")
    return "path-sha256:" + hashlib.sha256(normalized.encode("utf-8")).hexdigest()
