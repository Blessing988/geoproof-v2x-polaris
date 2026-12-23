"""Canonical Dataset Contract v1.4.1 adapters for DAIR-V2X C, I, and V."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from geoproof.adapters.dair_family import (
    DAIR_REFERENCE_COMMIT,
    DAIR_REFERENCE_URL,
    calibration_from_json,
    camera_distortion_sidecar,
    camera_geometry_sidecar,
    camera_intrinsic,
    camera_to_agent_calibration,
    canonical_class,
    frame_id_from_side_record,
    intrinsic_image_size,
    load_json_record,
    local_annotation_from_row,
    native_annotation_stream_sidecar,
    non_se3_calibration_provenance,
    published_timestamp_seconds,
    require_list,
    require_mapping,
    rigid_transform_from_raw,
    sensor_observation,
    synchronization_descriptor,
    timestamp_identity,
    transform_fields,
    world_object_from_annotation,
)
from geoproof.adapters.opencood_family import derive_capabilities, raw_ref, require_payload
from geoproof.contracts.v1_4_1 import (
    AgentAvailability,
    AgentFrame,
    AgentRole,
    AnnotationCount,
    AnnotationPolicy,
    AnnotationScope,
    AnnotationUnit,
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
    ManifestRecordGranularity,
    MissingAssetState,
    MissingRawAsset,
    ProvenanceRef,
    RawLayoutVariant,
    ReceiverSourceKind,
    ReviewStatus,
    SceneProvenance,
    SensorModality,
    SupervisionOrigin,
    TemporalRegime,
    TransformEdge,
    TransformGraphSnapshot,
)
from geoproof.data.layouts import RawLayoutRegistry
from geoproof.data.receivers import select_explicit_receiver
from geoproof.data.splits import OfficialSplitManifest
from geoproof.exceptions import AdapterValidationError
from geoproof.geometry.se3 import compose_transforms, matrix_to_tuple
from geoproof.overlays.engine import OverlayBundle, OverlayStage

ADAPTER_VERSION = "1.1.0"
COOPERATIVE_ADAPTER_ID = "geoproof.adapters.dair_v2x.DAIRCooperativeAdapter"
SINGLE_ADAPTER_ID = "geoproof.adapters.dair_v2x.DAIRSingleSideAdapter"
COOPERATIVE_LAYOUT_ID = "dair_v2x.c.extracted_product.v1"
SINGLE_I_LAYOUT_ID = "dair_v2x.i.extracted_product.v1"
SINGLE_V_LAYOUT_ID = "dair_v2x.v.extracted_product.v1"

COOPERATIVE_VARIANT = "C_cooperative"
SINGLE_I_VARIANT = "I_single_infrastructure"
SINGLE_V_VARIANT = "V_single_vehicle"

QUARANTINED_PAIR_INDEX = 2146
OFFICIAL_MANIFEST_MISS_INDICES = frozenset((486, 488, 3501, 4832))


class SensorMode(str, Enum):
    LIDAR_ONLY = "lidar_only"
    CAMERA = "camera"
    MULTIMODAL = "multimodal"


class DAIRSingleProduct(str, Enum):
    I = "I"
    V = "V"


@dataclass(frozen=True, slots=True)
class DAIRAdapterConfig:
    dataset_root: Path
    dataset_root_identity: str
    overlays: OverlayBundle
    sensor_mode: SensorMode = SensorMode.MULTIMODAL

    def __post_init__(self) -> None:
        object.__setattr__(self, "dataset_root", Path(self.dataset_root).resolve())
        if not self.dataset_root_identity:
            raise AdapterValidationError("dataset_root_identity is mandatory")


def _layout_descriptor(
    *, layout_id: str, release_id: str, variant: str, roles: tuple[str, ...]
) -> RawLayoutVariant:
    return RawLayoutVariant(
        layout_id=layout_id,
        dataset_id="DAIR-V2X",
        release_id=release_id,
        description=(
            f"Official DAIR-V2X {variant} metadata tree with separately extracted "
            "immutable camera and PCD payload roots"
        ),
        native_format="JSON metadata/calibration/annotations + PCD + JPEG",
        authoritative_root_roles=roles,
        detector_version="1.0.0",
        source_reference=ProvenanceRef(
            source_id="AIR-THU/DAIR-V2X",
            uri=DAIR_REFERENCE_URL,
            revision=DAIR_REFERENCE_COMMIT,
            note=(
                "Reference/equivalence oracle only: v2x/dataset/"
                "dair_v2x_for_detection.py and v2x/v2x_utils/transformation_utils.py"
            ),
        ),
    )


def dair_cooperative_layout_descriptor() -> RawLayoutVariant:
    return _layout_descriptor(
        layout_id=COOPERATIVE_LAYOUT_ID,
        release_id="DAIR-V2X-C Full Dataset (train&val)",
        variant=COOPERATIVE_VARIANT,
        roles=(
            "cooperative_metadata",
            "vehicle_camera_payload",
            "vehicle_lidar_payload",
            "infrastructure_camera_payload",
            "infrastructure_lidar_payload",
        ),
    )


def dair_single_layout_descriptor(product: DAIRSingleProduct) -> RawLayoutVariant:
    return _layout_descriptor(
        layout_id=SINGLE_I_LAYOUT_ID if product is DAIRSingleProduct.I else SINGLE_V_LAYOUT_ID,
        release_id=f"DAIR-V2X-{product.value} Full Dataset (train&val)",
        variant=(
            SINGLE_I_VARIANT if product is DAIRSingleProduct.I else SINGLE_V_VARIANT
        ),
        roles=("side_metadata", "camera_payload", "lidar_payload"),
    )


def _official_split(overlays: OverlayBundle, variant: str) -> OfficialSplitManifest:
    matches = [
        item
        for item in overlays.documents_for("DAIR-V2X", variant)
        if item.stage is OverlayStage.SPLIT_ASSIGNMENT
    ]
    if len(matches) != 1:
        raise AdapterValidationError(
            f"Exactly one official DAIR-V2X split overlay is required for {variant}"
        )
    return OfficialSplitManifest.from_overlay(matches[0])


def _row_ref(source: ProvenanceRef, index: int, *, source_id: str) -> ProvenanceRef:
    return ProvenanceRef(
        source_id=source_id,
        uri=None if source.uri is None else f"{source.uri}#/{index}",
        revision=source.revision,
        sha256=source.sha256,
        note=f"native_data_info_index={index}",
    )


def _class_scope() -> AnnotationScope:
    canonical = tuple(
        canonical_class(name)
        for name in (
            "car",
            "van",
            "truck",
            "bus",
            "pedestrian",
            "cyclist",
            "motorcyclist",
            "tricyclist",
            "barrowlist",
            "unknowns_movable",
        )
    )
    return AnnotationScope(
        classes={
            name: ClassScope(
                canonical_class=name,
                status=ClassScopeStatus.EXHAUSTIVE,
                range_m=None,
                notes="Raw DAIR class is retained separately; mapping does not collapse classes",
            )
            for name in canonical
        },
        ontology_version="geoproof-dair-native-granular-map-v1",
    )


def _annotation_policy(frame_id: str) -> AnnotationPolicy:
    return AnnotationPolicy(
        exhaustive_classes=tuple(sorted(_class_scope().classes)),
        class_mapping_version="geoproof-dair-native-granular-map-v1",
        min_visibility_requirement=None,
        min_lidar_points_requirement=None,
        camera_visible_zero_lidar_allowed=None,
        occlusion_annotated=True,
        truncation_annotated=True,
        full_orientation_annotated=False,
        annotation_coordinate_frame=frame_id,
        selection_regime=(
            "official native DAIR 3D annotation rows; pinned Label oracle excludes "
            "only rows whose l, w, or h is zero, with GeoProof row disposition retained"
        ),
    )


def _has_positive_box_dimensions(record: Mapping[str, Any]) -> bool:
    dimensions = record.get("3d_dimensions")
    if not isinstance(dimensions, Mapping):
        return False
    try:
        values = tuple(float(dimensions[key]) for key in ("l", "w", "h"))
    except (KeyError, TypeError, ValueError):
        return False
    return all(np.isfinite(value) and value > 0 for value in values)


def _invalid_box_row_exception(
    *,
    scene_key: str,
    scope: str,
    row_index: int,
    record: Mapping[str, Any],
    source: ProvenanceRef,
) -> IntegrityException:
    dimensions = record.get("3d_dimensions")
    if not isinstance(dimensions, Mapping):
        raise AdapterValidationError(
            f"DAIR {scope} row {row_index} lacks a dimension mapping"
        )
    try:
        values = tuple(float(dimensions[key]) for key in ("l", "w", "h"))
    except (KeyError, TypeError, ValueError) as error:
        raise AdapterValidationError(
            f"DAIR {scope} row {row_index} has malformed dimensions"
        ) from error
    if not all(np.isfinite(value) for value in values) or not any(
        value == 0.0 for value in values
    ):
        raise AdapterValidationError(
            f"DAIR {scope} row {row_index} is not an official zero-dimension row"
        )
    row_evidence = ProvenanceRef(
        source_id=f"{source.source_id}.invalid_box_row",
        uri=None if source.uri is None else f"{source.uri}#/{row_index}",
        revision=source.revision,
        sha256=source.sha256,
        note=json.dumps(
            {
                "raw_class": record.get("type"),
                "raw_dimensions": dimensions,
                "row_index": row_index,
                "scope": scope,
            },
            sort_keys=True,
            separators=(",", ":"),
        ),
    )
    return IntegrityException(
        exception_id=f"dair_zero_dimension_box:{scene_key}:{scope}:{row_index}",
        selector={
            "scene_key": scene_key,
            "annotation_scope": scope,
            "source_row_index": row_index,
            "raw_class": str(record.get("type", "unknown")),
        },
        classification=IntegrityClassification.EXPECTED_RELEASE_BEHAVIOR,
        evidence=(
            row_evidence,
            ProvenanceRef(
                source_id="AIR-THU/DAIR-V2X.Label",
                uri=(
                    f"{DAIR_REFERENCE_URL}/blob/{DAIR_REFERENCE_COMMIT}/"
                    "v2x/dataset/dataset_utils/label.py"
                ),
                revision=DAIR_REFERENCE_COMMIT,
                note="Official Label skips rows when l == 0 or w == 0 or h == 0",
            ),
        ),
        rationale=(
            "An exact zero native dimension cannot satisfy canonical Box3D; "
            "the raw row remains counted and provenance-addressable"
        ),
        allowed_uses=("scene_after_exact_invalid_row_exclusion",),
        blocked_uses=("use_excluded_row_as_3d_box", "treat_excluded_row_as_negative"),
        action="Exclude only this invalid box row following the pinned official loader",
        review_status=ReviewStatus.APPROVED,
        supersedes=None,
    )


class DAIRCooperativeAdapter:
    """One canonical sample per native cooperative data-info row."""

    def __init__(self, config: DAIRAdapterConfig) -> None:
        self.config = config
        self._registry = RawLayoutRegistry()
        self._registry.register(
            dair_cooperative_layout_descriptor(), adapter_id=COOPERATIVE_ADAPTER_ID
        )
        self._layout = self._registry.require(
            COOPERATIVE_LAYOUT_ID, adapter_id=COOPERATIVE_ADAPTER_ID
        ).descriptor
        self._metadata_root = config.dataset_root / "cooperative-vehicle-infrastructure"
        self._camera_roots = {
            "vehicle": config.dataset_root / "cooperative-vehicle-infrastructure-vehicle-side-image",
            "infrastructure": config.dataset_root / "cooperative-vehicle-infrastructure-infrastructure-side-image",
        }
        self._lidar_roots = {
            "vehicle": config.dataset_root / "cooperative-vehicle-infrastructure-vehicle-side-velodyne",
            "infrastructure": config.dataset_root / "cooperative-vehicle-infrastructure-infrastructure-side-velodyne",
        }
        self._validate_roots()
        self._pair_info = load_json_record(
            self._metadata_root / "cooperative/data_info.json",
            dataset_root=config.dataset_root,
            dataset_id="DAIR-V2X",
            source_id="DAIR-V2X-C.cooperative.data_info",
        )
        self._vehicle_info = load_json_record(
            self._metadata_root / "vehicle-side/data_info.json",
            dataset_root=config.dataset_root,
            dataset_id="DAIR-V2X",
            source_id="DAIR-V2X-C.vehicle-side.data_info",
        )
        self._infrastructure_info = load_json_record(
            self._metadata_root / "infrastructure-side/data_info.json",
            dataset_root=config.dataset_root,
            dataset_id="DAIR-V2X",
            source_id="DAIR-V2X-C.infrastructure-side.data_info",
        )
        self._pairs = tuple(
            require_mapping(item, description="DAIR-C cooperative data_info row")
            for item in require_list(self._pair_info.value, description="DAIR-C data_info")
        )
        self._vehicle_rows, self._vehicle_indices = self._index_side(
            self._vehicle_info.value, "vehicle"
        )
        self._infrastructure_rows, self._infrastructure_indices = self._index_side(
            self._infrastructure_info.value, "infrastructure"
        )
        self._split = _official_split(config.overlays, COOPERATIVE_VARIANT)
        integrity = [
            item
            for item in config.overlays.documents_for("DAIR-V2X", COOPERATIVE_VARIANT)
            if item.overlay_id == "dair_v2x_c_integrity_v1"
        ]
        if len(integrity) != 1:
            raise AdapterValidationError(
                "Exactly one approved dair_v2x_c_integrity_v1 overlay is required"
            )
        missing = integrity[0].payload.get("missing_raw_assets")
        if not isinstance(missing, tuple):
            raise AdapterValidationError("DAIR-C integrity overlay lacks missing assets")
        self._missing_infrastructure_cameras = frozenset(
            str(item["infrastructure_frame_id"])
            for item in missing
            if isinstance(item, Mapping)
            and item.get("kind") == "infrastructure_camera"
        )
        if len(self._missing_infrastructure_cameras) != 3847:
            raise AdapterValidationError(
                "DAIR-C integrity overlay must identify exactly 3,847 missing cameras"
            )

    def _validate_roots(self) -> None:
        required = (self._metadata_root, *self._lidar_roots.values(), self._camera_roots["vehicle"])
        missing = [str(path) for path in required if not path.is_dir()]
        if missing:
            raise AdapterValidationError(f"Unknown/incomplete DAIR-C extracted layout: {missing}")
        # The infrastructure-camera product can be present but incomplete. Its
        # entire absence is not the approved 3,847-file selector and fails closed.
        if not self._camera_roots["infrastructure"].is_dir():
            raise AdapterValidationError("DAIR-C infrastructure camera root is absent")

    @staticmethod
    def _index_side(
        value: Any, side: str
    ) -> tuple[dict[str, Mapping[str, Any]], dict[str, int]]:
        rows: dict[str, Mapping[str, Any]] = {}
        indices: dict[str, int] = {}
        for index, raw in enumerate(require_list(value, description=f"DAIR-C {side} data_info")):
            row = require_mapping(raw, description=f"DAIR-C {side} row")
            frame_id = frame_id_from_side_record(row)
            if frame_id in rows:
                raise AdapterValidationError(f"Duplicate DAIR-C {side} frame {frame_id}")
            rows[frame_id] = row
            indices[frame_id] = index
        return rows, indices

    @staticmethod
    def _pair_ids(pair: Mapping[str, Any]) -> tuple[str, str]:
        try:
            vehicle = Path(str(pair["vehicle_pointcloud_path"])).stem
            infrastructure = Path(str(pair["infrastructure_pointcloud_path"])).stem
        except KeyError as error:
            raise AdapterValidationError("DAIR-C pair lacks side pointcloud paths") from error
        if not vehicle or not infrastructure:
            raise AdapterValidationError("DAIR-C pair has empty side frame identity")
        return vehicle, infrastructure

    def iter_scene_keys(
        self, *, splits: Iterable[str] | None = None
    ) -> Iterable[tuple[str, int, str, str]]:
        requested = set(splits or ("train", "val"))
        unknown = requested - {"train", "val", "test"}
        if unknown:
            raise AdapterValidationError(f"Unknown DAIR-C splits: {sorted(unknown)}")
        for index, pair in enumerate(self._pairs):
            if index == QUARANTINED_PAIR_INDEX or index in OFFICIAL_MANIFEST_MISS_INDICES:
                continue
            vehicle_id, infrastructure_id = self._pair_ids(pair)
            assignment = self._split.resolve(
                raw_split="train&val_acquired_product", assignment_value=vehicle_id
            )
            if assignment.assigned_split not in requested:
                continue
            if (
                infrastructure_id in self._missing_infrastructure_cameras
                and self.config.sensor_mode is not SensorMode.LIDAR_ONLY
            ):
                continue
            if vehicle_id not in self._vehicle_rows or infrastructure_id not in self._infrastructure_rows:
                continue
            yield assignment.assigned_split, index, vehicle_id, infrastructure_id

    def load_scene(self, cooperative_data_info_index: int) -> CooperativeScene:
        if not 0 <= cooperative_data_info_index < len(self._pairs):
            raise AdapterValidationError("DAIR-C cooperative data_info index is out of range")
        if cooperative_data_info_index == QUARANTINED_PAIR_INDEX:
            raise AdapterValidationError("DAIR-C cooperative pair 2146 is quarantined")
        if cooperative_data_info_index in OFFICIAL_MANIFEST_MISS_INDICES:
            raise AdapterValidationError(
                "DAIR-C record is unassigned because it is absent from the official manifest"
            )
        pair = self._pairs[cooperative_data_info_index]
        vehicle_id, infrastructure_id = self._pair_ids(pair)
        assignment = self._split.resolve(
            raw_split="train&val_acquired_product", assignment_value=vehicle_id
        )
        if assignment.assigned_split is None:
            raise AdapterValidationError("DAIR-C record has no approved official split")
        try:
            vehicle = self._vehicle_rows[vehicle_id]
            infrastructure = self._infrastructure_rows[infrastructure_id]
        except KeyError as error:
            raise AdapterValidationError(
                "DAIR-C pair lacks matching same-product side metadata; cross-dataset fallback is forbidden"
            ) from error
        missing_infrastructure_camera = (
            infrastructure_id in self._missing_infrastructure_cameras
        )
        if missing_infrastructure_camera and self.config.sensor_mode is not SensorMode.LIDAR_ONLY:
            raise AdapterValidationError(
                "Approved missing DAIR-C infrastructure camera blocks camera/multimodal use"
            )

        split = assignment.assigned_split
        scene_key = f"{split}:{cooperative_data_info_index}:{vehicle_id}:{infrastructure_id}"
        pair_source = _row_ref(
            self._pair_info.provenance,
            cooperative_data_info_index,
            source_id="DAIR-V2X-C.cooperative_pair_record",
        )
        vehicle_source = _row_ref(
            self._vehicle_info.provenance,
            self._vehicle_indices[vehicle_id],
            source_id="DAIR-V2X-C.vehicle_side_record",
        )
        infrastructure_source = _row_ref(
            self._infrastructure_info.provenance,
            self._infrastructure_indices[infrastructure_id],
            source_id="DAIR-V2X-C.infrastructure_side_record",
        )

        native_times = self._native_times(vehicle, infrastructure)
        reference_timestamp = native_times["vehicle_lidar_seconds"]
        vehicle_lidar_frame = "agent:vehicle:lidar"
        vehicle_novatel_frame = "agent:vehicle:novatel"
        infrastructure_lidar_frame = "agent:infrastructure:virtual_lidar"
        world_frame = "world"
        frames = {
            vehicle_lidar_frame,
            vehicle_novatel_frame,
            infrastructure_lidar_frame,
            world_frame,
        }
        edges: list[TransformEdge] = []

        vehicle_lidar_to_novatel, vehicle_l2n_origin = self._calibration_edge(
            vehicle,
            side="vehicle-side",
            path_key="calib_lidar_to_novatel_path",
            calibration_id=f"{scene_key}:vehicle_lidar_to_novatel",
            source_frame=vehicle_lidar_frame,
            target_frame=vehicle_novatel_frame,
            is_static=True,
        )
        vehicle_novatel_to_world, vehicle_n2w_origin = self._calibration_edge(
            vehicle,
            side="vehicle-side",
            path_key="calib_novatel_to_world_path",
            calibration_id=f"{scene_key}:vehicle_novatel_to_world",
            source_frame=vehicle_novatel_frame,
            target_frame=world_frame,
            is_static=False,
        )
        edges.extend((vehicle_lidar_to_novatel, vehicle_novatel_to_world))
        vehicle_pose = compose_transforms(
            np.asarray(vehicle_lidar_to_novatel.calibration.transform_4x4),
            np.asarray(vehicle_novatel_to_world.calibration.transform_4x4),
        )

        infrastructure_edge, infrastructure_pose, infra_calib_source = (
            self._infrastructure_pair_pose(
                infrastructure,
                pair,
                scene_key=scene_key,
                source_frame=infrastructure_lidar_frame,
                target_frame=world_frame,
            )
        )
        edges.append(infrastructure_edge)

        vehicle_sensors, vehicle_camera_edges, vehicle_camera_frames = self._side_sensors(
            side="vehicle",
            frame_id=vehicle_id,
            record=vehicle,
            scene_key=scene_key,
            metadata_source=vehicle_source,
            lidar_frame=vehicle_lidar_frame,
            reference_timestamp=reference_timestamp,
            native_times=native_times,
        )
        infrastructure_sensors, infrastructure_camera_edges, infrastructure_camera_frames = self._side_sensors(
            side="infrastructure",
            frame_id=infrastructure_id,
            record=infrastructure,
            scene_key=scene_key,
            metadata_source=infrastructure_source,
            lidar_frame=infrastructure_lidar_frame,
            reference_timestamp=reference_timestamp,
            native_times=native_times,
        )
        edges.extend(vehicle_camera_edges)
        edges.extend(infrastructure_camera_edges)
        frames.update(vehicle_camera_frames)
        frames.update(infrastructure_camera_frames)

        vehicle_local, vehicle_raw_count, vehicle_box_exceptions = self._local_annotations(
            vehicle,
            side="vehicle-side",
            agent_id="vehicle",
            scene_key=scene_key,
            frame_id=vehicle_lidar_frame,
            timestamp=native_times["vehicle_lidar_seconds"],
        )
        infrastructure_local, infrastructure_raw_count, infrastructure_box_exceptions = self._local_annotations(
            infrastructure,
            side="infrastructure-side",
            agent_id="infrastructure",
            scene_key=scene_key,
            frame_id=infrastructure_lidar_frame,
            timestamp=native_times["infrastructure_lidar_seconds"],
        )
        (
            world_objects,
            world_raw_count,
            cooperative_label_source,
            world_box_exceptions,
        ) = self._world_annotations(
            pair,
            scene_key=scene_key,
            timestamp=reference_timestamp,
        )

        roles = {
            "vehicle": AgentRole.VEHICLE,
            "infrastructure": AgentRole.INFRASTRUCTURE,
        }
        receiver = select_explicit_receiver(
            roles,
            receiver_id="vehicle",
            cooperation_mode=CooperationMode.VC,
            source_kind=ReceiverSourceKind.OFFICIAL_EVALUATION_PROTOCOL,
            source_reference=ProvenanceRef(
                source_id="AIR-THU/DAIR-V2X.VICDataset",
                uri=(
                    f"{DAIR_REFERENCE_URL}/blob/{DAIR_REFERENCE_COMMIT}/"
                    "v2x/dataset/dair_v2x_for_detection.py"
                ),
                revision=DAIR_REFERENCE_COMMIT,
                note="Official VIC evaluation transforms world labels into vehicle LiDAR",
            ),
            selector_description="official DAIR-V2X-C VIC vehicle-side receiver",
        )
        agents = (
            AgentFrame(
                agent_id="vehicle",
                role=AgentRole.VEHICLE,
                is_receiver=True,
                agent_timestamp=native_times["vehicle_lidar_seconds"],
                pose_frame_id=vehicle_lidar_frame,
                pose_world=matrix_to_tuple(vehicle_pose),
                pose_covariance=None,
                pose_covariance_known=False,
                sensors=tuple(vehicle_sensors),
                local_objects=vehicle_local,
                availability=AgentAvailability(True, None),
                provenance=(vehicle_source, vehicle_l2n_origin, vehicle_n2w_origin),
            ),
            AgentFrame(
                agent_id="infrastructure",
                role=AgentRole.INFRASTRUCTURE,
                is_receiver=False,
                agent_timestamp=native_times["infrastructure_lidar_seconds"],
                pose_frame_id=infrastructure_lidar_frame,
                pose_world=matrix_to_tuple(infrastructure_pose),
                pose_covariance=None,
                pose_covariance_known=False,
                sensors=tuple(infrastructure_sensors),
                local_objects=infrastructure_local,
                availability=AgentAvailability(True, None),
                provenance=(infrastructure_source, infra_calib_source),
            ),
        )
        missing_assets: tuple[MissingRawAsset, ...] = ()
        integrity_exception_list = list(
            vehicle_box_exceptions
            + infrastructure_box_exceptions
            + world_box_exceptions
        )
        if missing_infrastructure_camera:
            exception = self._missing_camera_exception(
                cooperative_data_info_index, vehicle_id, infrastructure_id
            )
            integrity_exception_list.append(exception)
            missing_assets = (
                MissingRawAsset(
                    expected_ref=raw_ref(
                        self.config.dataset_root,
                        self._camera_roots["infrastructure"] / f"{infrastructure_id}.jpg",
                        dataset_id="DAIR-V2X",
                    ),
                    asset_kind="infrastructure_camera",
                    state=MissingAssetState.ABSENT,
                    record_selector={
                        "cooperative_data_info_index": cooperative_data_info_index,
                        "vehicle_frame_id": vehicle_id,
                        "infrastructure_frame_id": infrastructure_id,
                    },
                    expectation_provenance=pair_source,
                    detection_method="approved Phase 0D exact inventory overlay",
                    recovery_status="reacquisition required; LiDAR-only use conditionally allowed",
                    integrity_exception_id=exception.exception_id,
                ),
            )

        local_count = len(vehicle_local) + len(infrastructure_local)
        local_raw_count = vehicle_raw_count + infrastructure_raw_count
        scope = _class_scope()
        raw_record_ids = {
            "cooperative_data_info_index": str(cooperative_data_info_index),
            "vehicle_frame_id": vehicle_id,
            "infrastructure_frame_id": infrastructure_id,
            "vehicle_image_timestamp_native": native_times["vehicle_camera_identity"] or "",
            "vehicle_lidar_timestamp_native": native_times["vehicle_lidar_identity"] or "",
            "infrastructure_image_timestamp_native": native_times["infrastructure_camera_identity"] or "",
            "infrastructure_lidar_timestamp_native": native_times["infrastructure_lidar_identity"] or "",
            "system_error_offset_delta_x": str(pair.get("system_error_offset", {}).get("delta_x")),
            "system_error_offset_delta_y": str(pair.get("system_error_offset", {}).get("delta_y")),
        }
        return CooperativeScene(
            scene_uid=f"DAIR-V2X-C:{scene_key}",
            split=split,
            sequence_uid=None,
            frame_index=cooperative_data_info_index,
            reference_timestamp=reference_timestamp,
            receiver_id=receiver.receiver_id,
            receiver_role=receiver.receiver_role,
            cooperation_mode=CooperationMode.VC,
            agents=agents,
            world_objects=world_objects,
            transform_graph=TransformGraphSnapshot(
                frames=tuple(sorted(frames)), edges=tuple(edges)
            ),
            derived_observations=(),
            map_data=None,
            traffic_signals=(),
            trajectories=None,
            annotation_scope=scope,
            annotation_policy=_annotation_policy(world_frame),
            annotation_counts=(
                AnnotationCount(
                    value=world_raw_count,
                    unit=AnnotationUnit.ANNOTATION_ROWS,
                    task="multi_class_3d_object_detection",
                    scope="native cooperative label_world rows",
                    coordinate_frame_id=world_frame,
                    temporal_basis="one cooperative pair record",
                    supervision_origin=SupervisionOrigin.NATIVE,
                    ground_truth_state=GroundTruthState.AVAILABLE,
                    deduplication_key=None,
                ),
                AnnotationCount(
                    value=len(world_objects),
                    unit=AnnotationUnit.BOXES,
                    task="multi_class_3d_object_detection",
                    scope="usable canonical cooperative boxes after exact invalid-row disposition",
                    coordinate_frame_id=world_frame,
                    temporal_basis="one cooperative pair record",
                    supervision_origin=SupervisionOrigin.NATIVE,
                    ground_truth_state=GroundTruthState.AVAILABLE,
                    deduplication_key=None,
                ),
                AnnotationCount(
                    value=local_raw_count,
                    unit=AnnotationUnit.ANNOTATION_ROWS,
                    task="multi_class_3d_object_detection",
                    scope="native vehicle-side plus infrastructure-side LiDAR label rows",
                    coordinate_frame_id=None,
                    temporal_basis="two side observations in one cooperative pair record",
                    supervision_origin=SupervisionOrigin.NATIVE,
                    ground_truth_state=GroundTruthState.AVAILABLE,
                    deduplication_key=None,
                ),
                AnnotationCount(
                    value=local_count,
                    unit=AnnotationUnit.BOXES,
                    task="multi_class_3d_object_detection",
                    scope="usable side-local canonical boxes after exact invalid-row disposition",
                    coordinate_frame_id=None,
                    temporal_basis="two side observations in one cooperative pair record",
                    supervision_origin=SupervisionOrigin.NATIVE,
                    ground_truth_state=GroundTruthState.AVAILABLE,
                    deduplication_key=None,
                ),
            ),
            capabilities=derive_capabilities(
                agents=agents,
                world_objects=world_objects,
                roles=roles,
                has_precise_timestamps=all(
                    native_times[key] is not None
                    for key in ("vehicle_lidar_identity", "infrastructure_lidar_identity")
                ),
                has_track_ids=False,
                has_persistent_dataset_object_ids=False,
                can_derive_visibility=True,
            ),
            ground_truth_availability=(
                GroundTruthAvailability(
                    state=GroundTruthState.AVAILABLE,
                    task="multi_class_3d_object_detection",
                    scope=scope,
                    modalities=(SensorModality.LIDAR, SensorModality.CAMERA),
                    source_reference=cooperative_label_source,
                    evaluation_route="official DAIR-V2X-C VIC 3D detection protocol",
                ),
            ),
            missing_raw_assets=missing_assets,
            integrity_exceptions=tuple(integrity_exception_list),
            evaluation_protocol=EvaluationProtocol(
                protocol_name="DAIR-V2X-C cooperative 3D detection",
                evaluation_frame=vehicle_lidar_frame,
                evaluation_roi=None,
                model_roi=None,
                official_metric="3D AP at official class/IoU thresholds",
                output_format="DAIR-V2X detection result JSON",
                hidden_test_gt=False,
                requires_external_submission=False,
                evaluator_reference=f"AIR-THU/DAIR-V2X@{DAIR_REFERENCE_COMMIT}",
            ),
            provenance=SceneProvenance(
                dataset=DatasetVariantProvenance(
                    dataset_id="DAIR-V2X",
                    source_family="DAIR-family real vehicle-infrastructure",
                    dataset_version=None,
                    release_version="DAIR-V2X-C Full Dataset (train&val)",
                    dataset_variant=COOPERATIVE_VARIANT,
                    sequence_id=None,
                    raw_split="train&val_acquired_product",
                    raw_sample_id=str(cooperative_data_info_index),
                    raw_layout_variant=self._layout,
                    payload_root_overrides=(),
                    split_assignment_provenance=assignment,
                    dataset_root_identity=self.config.dataset_root_identity,
                ),
                receiver_selection=receiver.provenance,
                applied_overlays=self.config.overlays.digests_for(
                    "DAIR-V2X", COOPERATIVE_VARIANT
                ),
                raw_record_ids=raw_record_ids,
                adapter_id=COOPERATIVE_ADAPTER_ID,
                adapter_version=ADAPTER_VERSION,
                decoder_policy_digest=None,
            ),
        )

    def _native_times(
        self, vehicle: Mapping[str, Any], infrastructure: Mapping[str, Any]
    ) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for side, record in (("vehicle", vehicle), ("infrastructure", infrastructure)):
            for label, modality in (("lidar", SensorModality.LIDAR), ("camera", SensorModality.CAMERA)):
                identity = timestamp_identity(record, modality)
                result[f"{side}_{label}_identity"] = identity
                result[f"{side}_{label}_seconds"] = published_timestamp_seconds(identity)
        return result

    def _calibration_edge(
        self,
        record: Mapping[str, Any],
        *,
        side: str,
        path_key: str,
        calibration_id: str,
        source_frame: str,
        target_frame: str,
        is_static: bool | None,
    ) -> tuple[TransformEdge, ProvenanceRef]:
        relative = record.get(path_key)
        if not isinstance(relative, str):
            raise AdapterValidationError(f"DAIR-C record lacks {path_key}")
        item = load_json_record(
            self._metadata_root / side / relative,
            dataset_root=self.config.dataset_root,
            dataset_id="DAIR-V2X",
            source_id=f"DAIR-V2X-C.{side}.{path_key}",
        )
        descriptor, origin = calibration_from_json(
            item,
            calibration_id=calibration_id,
            source_frame=source_frame,
            target_frame=target_frame,
            is_static=is_static,
        )
        return (
            TransformEdge(
                edge_id=calibration_id,
                calibration=descriptor,
                timestamp=None,
                is_nominal=False,
                supervision_origin=origin,
            ),
            item.provenance,
        )

    def _infrastructure_pair_pose(
        self,
        infrastructure: Mapping[str, Any],
        pair: Mapping[str, Any],
        *,
        scene_key: str,
        source_frame: str,
        target_frame: str,
    ) -> tuple[TransformEdge, np.ndarray, ProvenanceRef]:
        relative = infrastructure.get("calib_virtuallidar_to_world_path")
        if not isinstance(relative, str):
            raise AdapterValidationError("DAIR-C infrastructure record lacks world calibration")
        item = load_json_record(
            self._metadata_root / "infrastructure-side" / relative,
            dataset_root=self.config.dataset_root,
            dataset_id="DAIR-V2X",
            source_id="DAIR-V2X-C.infrastructure.virtual_lidar_to_world",
        )
        mapping = require_mapping(item.value, description="virtual_lidar_to_world")
        rotation, translation = transform_fields(mapping)
        result = rigid_transform_from_raw(
            rotation,
            translation,
            description=f"{scene_key}:infrastructure_virtual_lidar_to_world",
            raw_provenance=item.provenance,
        )
        offset = require_mapping(pair.get("system_error_offset"), description="system_error_offset")
        try:
            delta_x = float(offset["delta_x"])
            delta_y = float(offset["delta_y"])
        except (KeyError, TypeError, ValueError) as error:
            raise AdapterValidationError("Malformed DAIR-C system_error_offset") from error
        native_relative = mapping.get("relative_error")
        if isinstance(native_relative, Mapping):
            for key, expected in (("delta_x", delta_x), ("delta_y", delta_y)):
                value = native_relative.get(key)
                if value not in (None, "") and not np.isclose(float(value), expected, rtol=0, atol=1e-12):
                    raise AdapterValidationError(
                        "Cooperative system_error_offset disagrees with side calibration"
                    )
        corrected = result.matrix.copy()
        corrected[:3, 3] += (delta_x, delta_y, 0.0)
        calibration_id = f"{scene_key}:infrastructure_virtual_lidar_to_world_pair_corrected"
        descriptor = CalibrationDescriptor(
            calibration_id=calibration_id,
            source_frame=source_frame,
            target_frame=target_frame,
            transform_4x4=matrix_to_tuple(corrected),
            calibration_method=(
                f"{result.method}; pair-record system_error_offset added exactly to "
                "published world translation following pinned Coord_transformation"
            ),
            calibration_timestamp=None,
            is_static=False,
            nominal_accuracy=None,
            covariance_6x6=None,
            covariance_known=False,
            source_reference=item.provenance,
        )
        return (
            TransformEdge(
                edge_id=calibration_id,
                calibration=descriptor,
                timestamp=None,
                is_nominal=False,
                supervision_origin=SupervisionOrigin.DERIVED_GEOMETRY,
            ),
            corrected,
            item.provenance,
        )

    def _side_sensors(
        self,
        *,
        side: str,
        frame_id: str,
        record: Mapping[str, Any],
        scene_key: str,
        metadata_source: ProvenanceRef,
        lidar_frame: str,
        reference_timestamp: float | None,
        native_times: Mapping[str, Any],
    ) -> tuple[list[Any], list[TransformEdge], set[str]]:
        observations: list[Any] = []
        edges: list[TransformEdge] = []
        frames: set[str] = set()
        side_dir = "vehicle-side" if side == "vehicle" else "infrastructure-side"
        lidar_time = native_times[f"{side}_lidar_seconds"]
        camera_time = native_times[f"{side}_camera_seconds"]
        if self.config.sensor_mode in {SensorMode.LIDAR_ONLY, SensorMode.MULTIMODAL}:
            lidar_path = self._lidar_roots[side] / f"{frame_id}.pcd"
            lidar_observation_id = f"{scene_key}:{side}:lidar"
            lidar_sensor_id = "lidar" if side == "vehicle" else "virtual_lidar"
            lidar_annotation = native_annotation_stream_sidecar(
                metadata_root=self._metadata_root / side_dir,
                dataset_root=self.config.dataset_root,
                dataset_id="DAIR-V2X",
                record=record,
                label_path_key="label_lidar_std_path",
                source_id=f"DAIR-V2X-C.{side}.native_lidar_labels",
                observation_id=lidar_observation_id,
                source_agent_id=side,
                source_sensor_id=lidar_sensor_id,
                modality=SensorModality.LIDAR,
                coordinate_frame_id=lidar_frame,
                annotation_timestamp_native=native_times[f"{side}_lidar_identity"],
                annotation_timestamp_seconds=lidar_time,
            )
            observations.append(
                sensor_observation(
                    dataset_root=self.config.dataset_root,
                    dataset_id="DAIR-V2X",
                    observation_id=lidar_observation_id,
                    sensor_id=lidar_sensor_id,
                    agent_id=side,
                    modality=SensorModality.LIDAR,
                    payload_path=lidar_path,
                    frame_id=lidar_frame,
                    synchronization=synchronization_descriptor(
                        sensor_timestamp=lidar_time,
                        annotation_timestamp=lidar_time,
                        reference_timestamp=reference_timestamp,
                        temporal_regime=TemporalRegime.NEAR_SYNCHRONOUS_PAIR,
                        posthoc_matched=True,
                        frame_offset=0 if side == "vehicle" else None,
                    ),
                    metadata_provenance=metadata_source,
                    additional_provenance=(lidar_annotation,),
                    metadata_mask_updates={
                        "native_lidar_time_annotation_stream_authenticated": True,
                        "native_camera_time_annotation_stream_authenticated": False,
                    },
                )
            )
        if self.config.sensor_mode in {SensorMode.CAMERA, SensorMode.MULTIMODAL}:
            camera_path = self._camera_roots[side] / f"{frame_id}.jpg"
            require_payload(camera_path, f"{side} camera", dataset_id="DAIR-V2X")
            intrinsic_key = "calib_camera_intrinsic_path"
            extrinsic_key = (
                "calib_lidar_to_camera_path"
                if side == "vehicle"
                else "calib_virtuallidar_to_camera_path"
            )
            intrinsic_record = load_json_record(
                self._metadata_root / side_dir / str(record[intrinsic_key]),
                dataset_root=self.config.dataset_root,
                dataset_id="DAIR-V2X",
                source_id=f"DAIR-V2X-C.{side}.camera_intrinsic",
            )
            extrinsic_record = load_json_record(
                self._metadata_root / side_dir / str(record[extrinsic_key]),
                dataset_root=self.config.dataset_root,
                dataset_id="DAIR-V2X",
                source_id=f"DAIR-V2X-C.{side}.lidar_to_camera",
            )
            camera_frame = f"agent:{side}:camera"
            camera_observation_id = f"{scene_key}:{side}:camera"
            frames.add(camera_frame)
            calibration: CalibrationDescriptor | None = None
            origin: SupervisionOrigin | None = None
            extra: tuple[ProvenanceRef, ...]
            try:
                calibration, origin = camera_to_agent_calibration(
                    extrinsic_record,
                    calibration_id=f"{scene_key}:{side}:camera_to_lidar",
                    camera_frame=camera_frame,
                    agent_frame=lidar_frame,
                )
                edges.append(
                    TransformEdge(
                        edge_id=calibration.calibration_id,
                        calibration=calibration,
                        timestamp=None,
                        is_nominal=False,
                        supervision_origin=origin,
                    )
                )
                extra = (intrinsic_record.provenance, extrinsic_record.provenance)
            except AdapterValidationError:
                # Some released infrastructure lidar->camera matrices are
                # strongly non-rigid. Preserve them exactly as non-SE(3)
                # provenance and do not silently project them into the graph.
                extra = (
                    intrinsic_record.provenance,
                    non_se3_calibration_provenance(
                        extrinsic_record,
                        description=f"DAIR-V2X-C {side} lidar_to_camera",
                    ),
                )
            camera_annotation = native_annotation_stream_sidecar(
                metadata_root=self._metadata_root / side_dir,
                dataset_root=self.config.dataset_root,
                dataset_id="DAIR-V2X",
                record=record,
                label_path_key="label_camera_std_path",
                source_id=f"DAIR-V2X-C.{side}.native_camera_labels",
                observation_id=camera_observation_id,
                source_agent_id=side,
                source_sensor_id="camera",
                modality=SensorModality.CAMERA,
                coordinate_frame_id=lidar_frame,
                annotation_timestamp_native=native_times[f"{side}_camera_identity"],
                annotation_timestamp_seconds=camera_time,
            )
            distortion = camera_distortion_sidecar(
                intrinsic_record,
                observation_id=camera_observation_id,
            )
            camera_geometry = camera_geometry_sidecar(
                extrinsic_record,
                observation_id=camera_observation_id,
                camera_frame_id=camera_frame,
            )
            observations.append(
                sensor_observation(
                    dataset_root=self.config.dataset_root,
                    dataset_id="DAIR-V2X",
                    observation_id=camera_observation_id,
                    sensor_id="camera",
                    agent_id=side,
                    modality=SensorModality.CAMERA,
                    payload_path=camera_path,
                    frame_id=camera_frame,
                    synchronization=synchronization_descriptor(
                        sensor_timestamp=camera_time,
                        annotation_timestamp=camera_time,
                        reference_timestamp=reference_timestamp,
                        temporal_regime=TemporalRegime.NEAR_SYNCHRONOUS_PAIR,
                        posthoc_matched=True,
                        frame_offset=0 if side == "vehicle" else None,
                    ),
                    metadata_provenance=metadata_source,
                    intrinsic=camera_intrinsic(intrinsic_record),
                    extrinsic=calibration,
                    additional_provenance=extra
                    + (camera_annotation, distortion, camera_geometry),
                    image_size=intrinsic_image_size(intrinsic_record),
                    metadata_mask_updates={
                        "native_camera_time_annotation_stream_authenticated": True,
                        "native_lidar_time_annotation_stream_authenticated": False,
                        "native_camera_distortion_parameters_preserved": True,
                        "camera_pixel_domain_rectification_state_known": False,
                        "camera_optical_basis_authenticated": True,
                    },
                )
            )
        return observations, edges, frames

    def _local_annotations(
        self,
        record: Mapping[str, Any],
        *,
        side: str,
        agent_id: str,
        scene_key: str,
        frame_id: str,
        timestamp: float | None,
    ) -> tuple[tuple[Any, ...], int, tuple[IntegrityException, ...]]:
        relative = record.get("label_lidar_std_path")
        if not isinstance(relative, str):
            raise AdapterValidationError(f"DAIR-C {side} record lacks LiDAR label path")
        item = load_json_record(
            self._metadata_root / side / relative,
            dataset_root=self.config.dataset_root,
            dataset_id="DAIR-V2X",
            source_id=f"DAIR-V2X-C.{agent_id}.native_lidar_labels",
        )
        rows = require_list(item.value, description=f"DAIR-C {agent_id} labels")
        labels: list[Any] = []
        exceptions: list[IntegrityException] = []
        for index, raw in enumerate(rows):
            row = require_mapping(raw, description="DAIR-C local annotation row")
            if not _has_positive_box_dimensions(row):
                exceptions.append(
                    _invalid_box_row_exception(
                        scene_key=scene_key,
                        scope=f"{agent_id}_local_lidar",
                        row_index=index,
                        record=row,
                        source=item.provenance,
                    )
                )
                continue
            labels.append(
                local_annotation_from_row(
                row,
                dataset_id="DAIR-V2X-C",
                scene_key=scene_key,
                row_index=index,
                frame_id=frame_id,
                timestamp=timestamp,
                source_agent_id=agent_id,
                source_sensor_id="lidar" if agent_id == "vehicle" else "virtual_lidar",
                source=item.provenance,
            )
            )
        return tuple(labels), len(rows), tuple(exceptions)

    def _world_annotations(
        self,
        pair: Mapping[str, Any],
        *,
        scene_key: str,
        timestamp: float | None,
    ) -> tuple[
        tuple[Any, ...], int, ProvenanceRef, tuple[IntegrityException, ...]
    ]:
        relative = pair.get("cooperative_label_path")
        if not isinstance(relative, str):
            raise AdapterValidationError("DAIR-C pair lacks cooperative_label_path")
        item = load_json_record(
            self._metadata_root / relative,
            dataset_root=self.config.dataset_root,
            dataset_id="DAIR-V2X",
            source_id="DAIR-V2X-C.cooperative.label_world",
        )
        rows = require_list(item.value, description="DAIR-C cooperative labels")
        objects: list[Any] = []
        exceptions: list[IntegrityException] = []
        for index, raw in enumerate(rows):
            row = require_mapping(raw, description="DAIR-C cooperative annotation row")
            if not _has_positive_box_dimensions(row):
                exceptions.append(
                    _invalid_box_row_exception(
                        scene_key=scene_key,
                        scope="cooperative_world",
                        row_index=index,
                        record=row,
                        source=item.provenance,
                    )
                )
                continue
            objects.append(
                world_object_from_annotation(
                row,
                dataset_id="DAIR-V2X-C",
                scene_key=scene_key,
                row_index=index,
                frame_id="world",
                timestamp=timestamp,
                source_agent_id="cooperative_world",
                source=item.provenance,
            )
            )
        return tuple(objects), len(rows), item.provenance, tuple(exceptions)

    @staticmethod
    def _missing_camera_exception(
        index: int, vehicle_id: str, infrastructure_id: str
    ) -> IntegrityException:
        return IntegrityException(
            exception_id=f"dair_v2x_c_integrity_v1:missing_infrastructure_camera:{infrastructure_id}",
            selector={
                "cooperative_data_info_index": index,
                "vehicle_frame_id": vehicle_id,
                "infrastructure_frame_id": infrastructure_id,
                "missing_asset_kind": "infrastructure_camera",
            },
            classification=IntegrityClassification.RECOVERABLE_ACQUISITION_DEFECT,
            evidence=(
                ProvenanceRef(
                    source_id="GeoProof.Phase0D.DAIR-C.inventory",
                    note="Approved exact 3,847-file missing infrastructure-camera overlay",
                ),
            ),
            rationale=(
                "Missing camera is an acquisition defect, not intentional/stochastic modality dropout"
            ),
            allowed_uses=("lidar_only_training", "lidar_only_evaluation"),
            blocked_uses=(
                "camera_training",
                "camera_evaluation",
                "multimodal_training",
                "multimodal_evaluation",
            ),
            action="Permit only after independent metadata/LiDAR/calibration/timing/label checks pass",
            review_status=ReviewStatus.APPROVED,
            supersedes=None,
        )


class DAIRSingleSideAdapter:
    """Independent DAIR-I or DAIR-V physical single-agent product."""

    def __init__(
        self, config: DAIRAdapterConfig, *, product: DAIRSingleProduct
    ) -> None:
        self.config = config
        self.product = product
        self.variant = SINGLE_I_VARIANT if product is DAIRSingleProduct.I else SINGLE_V_VARIANT
        self.role = (
            AgentRole.INFRASTRUCTURE if product is DAIRSingleProduct.I else AgentRole.VEHICLE
        )
        self.agent_id = "infrastructure" if product is DAIRSingleProduct.I else "vehicle"
        self.cooperation_mode = (
            CooperationMode.SOLO_I if product is DAIRSingleProduct.I else CooperationMode.SOLO_V
        )
        self._registry = RawLayoutRegistry()
        descriptor = dair_single_layout_descriptor(product)
        self._registry.register(descriptor, adapter_id=SINGLE_ADAPTER_ID)
        self._layout = self._registry.require(
            descriptor.layout_id, adapter_id=SINGLE_ADAPTER_ID
        ).descriptor
        prefix = "single-infrastructure-side" if product is DAIRSingleProduct.I else "single-vehicle-side"
        self._metadata_root = config.dataset_root / prefix
        self._camera_root = config.dataset_root / f"{prefix}-image"
        self._lidar_root = config.dataset_root / f"{prefix}-velodyne"
        missing = [
            str(path)
            for path in (self._metadata_root, self._camera_root, self._lidar_root)
            if not path.is_dir()
        ]
        if missing:
            raise AdapterValidationError(f"Unknown/incomplete DAIR-{product.value} layout: {missing}")
        info = load_json_record(
            self._metadata_root / "data_info.json",
            dataset_root=config.dataset_root,
            dataset_id="DAIR-V2X",
            source_id=f"DAIR-V2X-{product.value}.data_info",
        )
        self._info_source = info.provenance
        self._rows: dict[str, Mapping[str, Any]] = {}
        self._indices: dict[str, int] = {}
        for index, raw in enumerate(require_list(info.value, description="DAIR single data_info")):
            row = require_mapping(raw, description="DAIR single data_info row")
            frame_id = frame_id_from_side_record(row)
            if frame_id in self._rows:
                raise AdapterValidationError(f"Duplicate DAIR-{product.value} frame {frame_id}")
            self._rows[frame_id] = row
            self._indices[frame_id] = index
        self._split = _official_split(config.overlays, self.variant)

    def iter_scene_keys(
        self, *, splits: Iterable[str] | None = None
    ) -> Iterable[tuple[str, str]]:
        requested = set(splits or ("train", "val"))
        unknown = requested - {"train", "val", "test"}
        if unknown:
            raise AdapterValidationError(
                f"Unknown DAIR-{self.product.value} splits: {sorted(unknown)}"
            )
        for frame_id in sorted(self._rows):
            assignment = self._split.resolve(
                raw_split="train&val_acquired_product", assignment_value=frame_id
            )
            if assignment.assigned_split in requested:
                yield assignment.assigned_split, frame_id

    def iter_manifest_only_test_ids(self) -> Iterable[str]:
        for frame_id, split in sorted(self._split.assignments.items()):
            if split == "test" and frame_id not in self._rows:
                yield frame_id

    def load_scene(self, frame_id: str) -> CooperativeScene:
        try:
            record = self._rows[frame_id]
        except KeyError as error:
            if self._split.assignments.get(frame_id) == "test":
                raise AdapterValidationError(
                    f"DAIR-{self.product.value} test ID {frame_id} is manifest-only; "
                    "an empty loaded scene is forbidden"
                ) from error
            raise AdapterValidationError(f"Unknown DAIR-{self.product.value} frame {frame_id}") from error
        assignment = self._split.resolve(
            raw_split="train&val_acquired_product", assignment_value=frame_id
        )
        if assignment.assigned_split not in {"train", "val"}:
            raise AdapterValidationError("Loaded DAIR single-side record lacks acquired train/val assignment")
        split = assignment.assigned_split
        scene_key = f"{self.product.value}:{split}:{frame_id}"
        row_source = _row_ref(
            self._info_source,
            self._indices[frame_id],
            source_id=f"DAIR-V2X-{self.product.value}.side_record",
        )
        lidar_identity = timestamp_identity(record, SensorModality.LIDAR)
        camera_identity = timestamp_identity(record, SensorModality.CAMERA)
        lidar_timestamp = published_timestamp_seconds(lidar_identity)
        camera_timestamp = published_timestamp_seconds(camera_identity)
        lidar_frame = f"agent:{self.agent_id}:lidar"
        camera_frame = f"agent:{self.agent_id}:camera"
        frames = {lidar_frame}
        edges: list[TransformEdge] = []
        sensors: list[Any] = []
        if self.config.sensor_mode in {SensorMode.LIDAR_ONLY, SensorMode.MULTIMODAL}:
            lidar_observation_id = f"{scene_key}:lidar"
            lidar_sensor_id = (
                "virtual_lidar"
                if self.product is DAIRSingleProduct.I
                else "lidar"
            )
            lidar_annotation = native_annotation_stream_sidecar(
                metadata_root=self._metadata_root,
                dataset_root=self.config.dataset_root,
                dataset_id="DAIR-V2X",
                record=record,
                label_path_key="label_lidar_std_path",
                source_id=(
                    f"DAIR-V2X-{self.product.value}.native_lidar_labels"
                ),
                observation_id=lidar_observation_id,
                source_agent_id=self.agent_id,
                source_sensor_id=lidar_sensor_id,
                modality=SensorModality.LIDAR,
                coordinate_frame_id=lidar_frame,
                annotation_timestamp_native=lidar_identity,
                annotation_timestamp_seconds=lidar_timestamp,
            )
            sensors.append(
                sensor_observation(
                    dataset_root=self.config.dataset_root,
                    dataset_id="DAIR-V2X",
                    observation_id=lidar_observation_id,
                    sensor_id=lidar_sensor_id,
                    agent_id=self.agent_id,
                    modality=SensorModality.LIDAR,
                    payload_path=self._lidar_root / f"{frame_id}.pcd",
                    frame_id=lidar_frame,
                    synchronization=synchronization_descriptor(
                        sensor_timestamp=lidar_timestamp,
                        annotation_timestamp=lidar_timestamp,
                        reference_timestamp=lidar_timestamp,
                        temporal_regime=TemporalRegime.CLOCK_SYNCHRONIZED,
                        posthoc_matched=False,
                        frame_offset=0,
                    ),
                    metadata_provenance=row_source,
                    additional_provenance=(lidar_annotation,),
                    metadata_mask_updates={
                        "native_lidar_time_annotation_stream_authenticated": True,
                        "native_camera_time_annotation_stream_authenticated": False,
                    },
                )
            )
        if self.config.sensor_mode in {SensorMode.CAMERA, SensorMode.MULTIMODAL}:
            intrinsic_record = load_json_record(
                self._metadata_root / str(record["calib_camera_intrinsic_path"]),
                dataset_root=self.config.dataset_root,
                dataset_id="DAIR-V2X",
                source_id=f"DAIR-V2X-{self.product.value}.camera_intrinsic",
            )
            extrinsic_key = (
                "calib_virtuallidar_to_camera_path"
                if self.product is DAIRSingleProduct.I
                else "calib_lidar_to_camera_path"
            )
            extrinsic_record = load_json_record(
                self._metadata_root / str(record[extrinsic_key]),
                dataset_root=self.config.dataset_root,
                dataset_id="DAIR-V2X",
                source_id=f"DAIR-V2X-{self.product.value}.lidar_to_camera",
            )
            calibration: CalibrationDescriptor | None = None
            try:
                calibration, origin = camera_to_agent_calibration(
                    extrinsic_record,
                    calibration_id=f"{scene_key}:camera_to_lidar",
                    camera_frame=camera_frame,
                    agent_frame=lidar_frame,
                )
                edges.append(
                    TransformEdge(
                        edge_id=calibration.calibration_id,
                        calibration=calibration,
                        timestamp=None,
                        is_nominal=False,
                        supervision_origin=origin,
                    )
                )
                calibration_source = extrinsic_record.provenance
            except AdapterValidationError:
                calibration_source = non_se3_calibration_provenance(
                    extrinsic_record,
                    description=f"DAIR-V2X-{self.product.value} lidar_to_camera",
                )
            frames.add(camera_frame)
            camera_observation_id = f"{scene_key}:camera"
            camera_annotation = native_annotation_stream_sidecar(
                metadata_root=self._metadata_root,
                dataset_root=self.config.dataset_root,
                dataset_id="DAIR-V2X",
                record=record,
                label_path_key="label_camera_std_path",
                source_id=(
                    f"DAIR-V2X-{self.product.value}.native_camera_labels"
                ),
                observation_id=camera_observation_id,
                source_agent_id=self.agent_id,
                source_sensor_id="camera",
                modality=SensorModality.CAMERA,
                coordinate_frame_id=lidar_frame,
                annotation_timestamp_native=camera_identity,
                annotation_timestamp_seconds=camera_timestamp,
            )
            distortion = camera_distortion_sidecar(
                intrinsic_record,
                observation_id=camera_observation_id,
            )
            camera_geometry = camera_geometry_sidecar(
                extrinsic_record,
                observation_id=camera_observation_id,
                camera_frame_id=camera_frame,
            )
            sensors.append(
                sensor_observation(
                    dataset_root=self.config.dataset_root,
                    dataset_id="DAIR-V2X",
                    observation_id=camera_observation_id,
                    sensor_id="camera",
                    agent_id=self.agent_id,
                    modality=SensorModality.CAMERA,
                    payload_path=self._camera_root / f"{frame_id}.jpg",
                    frame_id=camera_frame,
                    synchronization=synchronization_descriptor(
                        sensor_timestamp=camera_timestamp,
                        annotation_timestamp=camera_timestamp,
                        reference_timestamp=lidar_timestamp or camera_timestamp,
                        temporal_regime=TemporalRegime.CLOCK_SYNCHRONIZED,
                        posthoc_matched=False,
                        frame_offset=0,
                    ),
                    metadata_provenance=row_source,
                    intrinsic=camera_intrinsic(intrinsic_record),
                    extrinsic=calibration,
                    additional_provenance=(
                        intrinsic_record.provenance,
                        calibration_source,
                        camera_annotation,
                        distortion,
                        camera_geometry,
                    ),
                    image_size=intrinsic_image_size(intrinsic_record),
                    metadata_mask_updates={
                        "native_camera_time_annotation_stream_authenticated": True,
                        "native_lidar_time_annotation_stream_authenticated": False,
                        "native_camera_distortion_parameters_preserved": True,
                        "camera_pixel_domain_rectification_state_known": False,
                        "camera_optical_basis_authenticated": True,
                    },
                )
            )
        labels, raw_label_count, label_source, box_exceptions = self._local_annotations(
            record,
            scene_key=scene_key,
            frame_id=lidar_frame,
            timestamp=lidar_timestamp,
        )
        receiver = select_explicit_receiver(
            {self.agent_id: self.role},
            receiver_id=self.agent_id,
            cooperation_mode=self.cooperation_mode,
            source_kind=ReceiverSourceKind.OFFICIAL_EVALUATION_PROTOCOL,
            source_reference=ProvenanceRef(
                source_id=f"AIR-THU/DAIR-V2X.DAIRV2X{self.product.value}",
                uri=(
                    f"{DAIR_REFERENCE_URL}/blob/{DAIR_REFERENCE_COMMIT}/"
                    "v2x/dataset/dair_v2x_for_detection.py"
                ),
                revision=DAIR_REFERENCE_COMMIT,
            ),
            selector_description=f"native DAIR-{self.product.value} sole physical agent",
        )
        agent = AgentFrame(
            agent_id=self.agent_id,
            role=self.role,
            is_receiver=True,
            agent_timestamp=lidar_timestamp or camera_timestamp,
            pose_frame_id=lidar_frame,
            pose_world=None,
            pose_covariance=None,
            pose_covariance_known=False,
            sensors=tuple(sensors),
            local_objects=labels,
            availability=AgentAvailability(True, None),
            provenance=(row_source,),
        )
        scope = _class_scope()
        return CooperativeScene(
            scene_uid=f"DAIR-V2X-{self.product.value}:{split}:{frame_id}",
            split=split,
            sequence_uid=None,
            frame_index=int(frame_id) if frame_id.isdigit() else None,
            reference_timestamp=lidar_timestamp or camera_timestamp,
            receiver_id=self.agent_id,
            receiver_role=self.role,
            cooperation_mode=self.cooperation_mode,
            agents=(agent,),
            world_objects=(),
            transform_graph=TransformGraphSnapshot(
                frames=tuple(sorted(frames)), edges=tuple(edges)
            ),
            derived_observations=(),
            map_data=None,
            traffic_signals=(),
            trajectories=None,
            annotation_scope=scope,
            annotation_policy=_annotation_policy(lidar_frame),
            annotation_counts=(
                AnnotationCount(
                    value=raw_label_count,
                    unit=AnnotationUnit.ANNOTATION_ROWS,
                    task="multi_class_3d_object_detection",
                    scope=f"native DAIR-{self.product.value} side-local LiDAR labels",
                    coordinate_frame_id=lidar_frame,
                    temporal_basis="one native side record",
                    supervision_origin=SupervisionOrigin.NATIVE,
                    ground_truth_state=GroundTruthState.AVAILABLE,
                    deduplication_key=None,
                ),
                AnnotationCount(
                    value=len(labels),
                    unit=AnnotationUnit.BOXES,
                    task="multi_class_3d_object_detection",
                    scope=(
                        f"usable DAIR-{self.product.value} side-local boxes after "
                        "exact invalid-row disposition"
                    ),
                    coordinate_frame_id=lidar_frame,
                    temporal_basis="one native side record",
                    supervision_origin=SupervisionOrigin.NATIVE,
                    ground_truth_state=GroundTruthState.AVAILABLE,
                    deduplication_key=None,
                ),
            ),
            capabilities=derive_capabilities(
                agents=(agent,),
                world_objects=(),
                roles={self.agent_id: self.role},
                has_precise_timestamps=lidar_identity is not None or camera_identity is not None,
                has_track_ids=False,
                has_persistent_dataset_object_ids=False,
                can_derive_visibility=True,
            ),
            ground_truth_availability=(
                GroundTruthAvailability(
                    state=GroundTruthState.AVAILABLE,
                    task="multi_class_3d_object_detection",
                    scope=scope,
                    modalities=(SensorModality.LIDAR, SensorModality.CAMERA),
                    source_reference=label_source,
                    evaluation_route=f"official DAIR-V2X-{self.product.value} 3D detection",
                ),
            ),
            missing_raw_assets=(),
            integrity_exceptions=box_exceptions,
            evaluation_protocol=EvaluationProtocol(
                protocol_name=f"DAIR-V2X-{self.product.value} single-side 3D detection",
                evaluation_frame=lidar_frame,
                evaluation_roi=None,
                model_roi=None,
                official_metric="3D AP at official class/IoU thresholds",
                output_format="DAIR-V2X detection result JSON",
                hidden_test_gt=False,
                requires_external_submission=False,
                evaluator_reference=f"AIR-THU/DAIR-V2X@{DAIR_REFERENCE_COMMIT}",
            ),
            provenance=SceneProvenance(
                dataset=DatasetVariantProvenance(
                    dataset_id="DAIR-V2X",
                    source_family="DAIR-family real single-side",
                    dataset_version=None,
                    release_version=f"DAIR-V2X-{self.product.value} Full Dataset (train&val)",
                    dataset_variant=self.variant,
                    sequence_id=None,
                    raw_split="train&val_acquired_product",
                    raw_sample_id=frame_id,
                    raw_layout_variant=self._layout,
                    payload_root_overrides=(),
                    split_assignment_provenance=assignment,
                    dataset_root_identity=self.config.dataset_root_identity,
                ),
                receiver_selection=receiver.provenance,
                applied_overlays=self.config.overlays.digests_for(
                    "DAIR-V2X", self.variant
                ),
                raw_record_ids={
                    "frame_id": frame_id,
                    "lidar_timestamp_native": lidar_identity or "",
                    "camera_timestamp_native": camera_identity or "",
                    "canonical_physical_topology": self.cooperation_mode.value,
                },
                adapter_id=SINGLE_ADAPTER_ID,
                adapter_version=ADAPTER_VERSION,
                decoder_policy_digest=None,
            ),
        )

    def _local_annotations(
        self,
        record: Mapping[str, Any],
        *,
        scene_key: str,
        frame_id: str,
        timestamp: float | None,
    ) -> tuple[
        tuple[Any, ...], int, ProvenanceRef, tuple[IntegrityException, ...]
    ]:
        relative = record.get("label_lidar_std_path")
        if not isinstance(relative, str):
            raise AdapterValidationError("DAIR single-side record lacks LiDAR labels")
        item = load_json_record(
            self._metadata_root / relative,
            dataset_root=self.config.dataset_root,
            dataset_id="DAIR-V2X",
            source_id=f"DAIR-V2X-{self.product.value}.native_lidar_labels",
        )
        rows = require_list(item.value, description="DAIR single-side labels")
        labels: list[Any] = []
        exceptions: list[IntegrityException] = []
        for index, raw in enumerate(rows):
            row = require_mapping(raw, description="DAIR single-side annotation row")
            if not _has_positive_box_dimensions(row):
                exceptions.append(
                    _invalid_box_row_exception(
                        scene_key=scene_key,
                        scope=f"{self.agent_id}_local_lidar",
                        row_index=index,
                        record=row,
                        source=item.provenance,
                    )
                )
                continue
            labels.append(
                local_annotation_from_row(
                row,
                dataset_id=f"DAIR-V2X-{self.product.value}",
                scene_key=scene_key,
                row_index=index,
                frame_id=frame_id,
                timestamp=timestamp,
                source_agent_id=self.agent_id,
                source_sensor_id="virtual_lidar" if self.product is DAIRSingleProduct.I else "lidar",
                source=item.provenance,
            )
            )
        return tuple(labels), len(rows), item.provenance, tuple(exceptions)


__all__ = [
    "ADAPTER_VERSION",
    "COOPERATIVE_ADAPTER_ID",
    "COOPERATIVE_LAYOUT_ID",
    "COOPERATIVE_VARIANT",
    "DAIRAdapterConfig",
    "DAIRCooperativeAdapter",
    "DAIRSingleProduct",
    "DAIRSingleSideAdapter",
    "OFFICIAL_MANIFEST_MISS_INDICES",
    "QUARANTINED_PAIR_INDEX",
    "SINGLE_ADAPTER_ID",
    "SINGLE_I_LAYOUT_ID",
    "SINGLE_I_VARIANT",
    "SINGLE_V_LAYOUT_ID",
    "SINGLE_V_VARIANT",
    "SensorMode",
    "dair_cooperative_layout_descriptor",
    "dair_single_layout_descriptor",
]
