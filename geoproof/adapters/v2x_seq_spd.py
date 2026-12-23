"""Canonical Dataset Contract v1.4.1 adapter for V2X-Seq SPD."""

from __future__ import annotations

from dataclasses import dataclass, replace
import ast
import json
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

from geoproof.adapters.dair_family import (
    BOUNDED_ROTATION_SINGULAR_VALUE_RESIDUAL,
    DAIR_REFERENCE_COMMIT,
    DAIR_REFERENCE_URL,
    DAIR_SEQ_REFERENCE_COMMIT,
    DAIR_SEQ_REFERENCE_URL,
    calibration_from_json,
    camera_distortion_sidecar,
    camera_geometry_sidecar,
    camera_intrinsic,
    camera_to_agent_calibration,
    canonical_class,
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
from geoproof.adapters.dair_v2x import SensorMode
from geoproof.adapters.opencood_family import derive_capabilities, raw_ref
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
    MapContext,
    MapFeature,
    ProvenanceRef,
    RawLayoutVariant,
    ReceiverSourceKind,
    SceneProvenance,
    SensorModality,
    SupervisionOrigin,
    TemporalRegime,
    TransformEdge,
    TransformGraphSnapshot,
)
from geoproof.contracts.serialization import file_sha256
from geoproof.data.layouts import RawLayoutRegistry
from geoproof.data.receivers import select_explicit_receiver
from geoproof.data.splits import OfficialSplitManifest
from geoproof.exceptions import AdapterValidationError, TransformGraphError
from geoproof.geometry.se3 import (
    as_transform,
    compose_transforms,
    invert_transform,
    matrix_to_tuple,
)
from geoproof.geometry.so3 import (
    SO3_PROJECTION_METHOD,
    SO3_PROJECTION_VERSION,
    nearest_proper_rotation,
)
from geoproof.overlays.engine import OverlayBundle, OverlayStage

ADAPTER_ID = "geoproof.adapters.v2x_seq_spd.V2XSeqSPDAdapter"
ADAPTER_VERSION = "1.1.0"
LAYOUT_ID = "v2x_seq.spd.extracted_products.v1"
VARIANT = "SPD"
TRAINVAL_PRODUCT = "trainval"
TEST_PRODUCT = "test"


@dataclass(frozen=True, slots=True)
class SPDAdapterConfig:
    trainval_root: Path
    test_root: Path
    dataset_root_identity: str
    overlays: OverlayBundle
    sensor_mode: SensorMode = SensorMode.MULTIMODAL

    def __post_init__(self) -> None:
        object.__setattr__(self, "trainval_root", Path(self.trainval_root).resolve())
        object.__setattr__(self, "test_root", Path(self.test_root).resolve())
        if not self.dataset_root_identity:
            raise AdapterValidationError("dataset_root_identity is mandatory")


@dataclass(frozen=True, slots=True)
class SPDCompositionStabilization:
    stage: str
    strict_error: str
    raw_composed_transform_4x4: tuple[tuple[float, float, float, float], ...]
    determinant_before: float
    determinant_after: float
    determinant_correction: float
    singular_values: tuple[float, float, float]
    max_singular_value_residual: float
    nearest_so3_max_abs: float
    nearest_so3_frobenius: float
    nearest_so3_spectral: float

    def as_provenance_dict(self) -> dict[str, Any]:
        return {
            "classification": "bounded_derived_composition_rotation_drift",
            "stage": self.stage,
            "strict_validator_error": self.strict_error,
            "raw_composed_transform_4x4": self.raw_composed_transform_4x4,
            "metrics": {
                "determinant_before": self.determinant_before,
                "determinant_after": self.determinant_after,
                "determinant_correction": self.determinant_correction,
                "singular_values": self.singular_values,
                "max_singular_value_residual": self.max_singular_value_residual,
                "nearest_so3_max_abs": self.nearest_so3_max_abs,
                "nearest_so3_frobenius": self.nearest_so3_frobenius,
                "nearest_so3_spectral": self.nearest_so3_spectral,
            },
            "approved_max_singular_value_residual": (
                BOUNDED_ROTATION_SINGULAR_VALUE_RESIDUAL
            ),
            "projection": {
                "method": SO3_PROJECTION_METHOD,
                "method_version": SO3_PROJECTION_VERSION,
                "translation_unchanged": True,
            },
        }


@dataclass(frozen=True, slots=True)
class SPDPairTransformResult:
    matrix: np.ndarray
    stabilization_events: tuple[SPDCompositionStabilization, ...]


def _bounded_derived_composition(
    source_to_mid: np.ndarray,
    mid_to_target: np.ndarray,
    *,
    stage: str,
) -> tuple[np.ndarray, SPDCompositionStabilization | None]:
    """Compose strict inputs while keeping the derived result inside SE(3).

    Native calibration matrices are never changed here.  Projection is used
    only when float64 composition of two already accepted transforms crosses
    the frozen strict tolerance while remaining inside the approved bounded
    DAIR/SPD decimal-serialization envelope.
    """

    source = as_transform(source_to_mid)
    target = as_transform(mid_to_target)
    raw_composed = target @ source
    try:
        return as_transform(raw_composed), None
    except TransformGraphError as strict_error:
        projection = nearest_proper_rotation(raw_composed[:3, :3])
        residual = max(abs(value - 1.0) for value in projection.singular_values)
        if (
            residual > BOUNDED_ROTATION_SINGULAR_VALUE_RESIDUAL
            or projection.determinant_before <= 0.0
            or projection.determinant_correction != 1.0
        ):
            raise AdapterValidationError(
                "SPD derived transform composition is outside the approved "
                f"bounded rotation envelope at {stage}: "
                f"max_singular_value_residual={residual:.9g}, "
                f"determinant={projection.determinant_before:.9g}, "
                f"determinant_correction={projection.determinant_correction:.1f}"
            ) from strict_error
        stabilized = raw_composed.copy()
        stabilized[:3, :3] = projection.rotation
        if not np.array_equal(stabilized[:3, 3], raw_composed[:3, 3]):
            raise AdapterValidationError(
                f"SPD derived composition stabilization changed translation at {stage}"
            )
        stabilized = as_transform(stabilized)
        return stabilized, SPDCompositionStabilization(
            stage=stage,
            strict_error=str(strict_error),
            raw_composed_transform_4x4=tuple(
                tuple(float(value) for value in row) for row in raw_composed
            ),
            determinant_before=projection.determinant_before,
            determinant_after=projection.determinant_after,
            determinant_correction=projection.determinant_correction,
            singular_values=projection.singular_values,
            max_singular_value_residual=residual,
            nearest_so3_max_abs=projection.distance_max_abs,
            nearest_so3_frobenius=projection.distance_frobenius,
            nearest_so3_spectral=projection.distance_spectral,
        )


def spd_pair_corrected_infrastructure_to_world_result(
    native_infrastructure_to_world: np.ndarray,
    vehicle_to_world: np.ndarray,
    *,
    delta_x: float,
    delta_y: float,
) -> SPDPairTransformResult:
    events: list[SPDCompositionStabilization] = []
    native_infrastructure_to_vehicle, event = _bounded_derived_composition(
        native_infrastructure_to_world,
        invert_transform(vehicle_to_world),
        stage="native_infrastructure_to_vehicle",
    )
    if event is not None:
        events.append(event)
    corrected_infrastructure_to_vehicle = native_infrastructure_to_vehicle.copy()
    corrected_infrastructure_to_vehicle[:3, 3] += (delta_x, delta_y, 0.0)
    corrected, event = _bounded_derived_composition(
        corrected_infrastructure_to_vehicle,
        vehicle_to_world,
        stage="pair_corrected_infrastructure_to_world",
    )
    if event is not None:
        events.append(event)
    return SPDPairTransformResult(
        matrix=corrected,
        stabilization_events=tuple(events),
    )

def spd_layout_descriptor() -> RawLayoutVariant:
    return RawLayoutVariant(
        layout_id=LAYOUT_ID,
        dataset_id="V2X-Seq",
        release_id="V2X-Seq-SPD trainval + test",
        description=(
            "Official SPD cooperative/side JSON trees with separately extracted "
            "immutable trainval/test camera and PCD payload roots"
        ),
        native_format="JSON metadata/calibration/tracking annotations/maps + PCD + JPEG",
        authoritative_root_roles=(
            "trainval_metadata",
            "trainval_native_payload_roots",
            "test_metadata",
            "test_native_payload_roots",
        ),
        detector_version="1.0.0",
        source_reference=ProvenanceRef(
            source_id="AIR-THU/DAIR-V2X-Seq",
            uri=DAIR_SEQ_REFERENCE_URL,
            revision=DAIR_SEQ_REFERENCE_COMMIT,
            note=(
                "Dataset identity/sequence oracle; DAIR-V2X pinned SPD loader is the "
                "calibration/split/evaluation oracle"
            ),
        ),
    )


@dataclass(frozen=True, slots=True)
class _ProductIndex:
    product: str
    extraction_root: Path
    metadata_root: Path
    pair_source: ProvenanceRef
    vehicle_source: ProvenanceRef
    infrastructure_source: ProvenanceRef
    pairs: tuple[Mapping[str, Any], ...]
    vehicles: Mapping[str, Mapping[str, Any]]
    infrastructure: Mapping[str, Mapping[str, Any]]
    vehicle_indices: Mapping[str, int]
    infrastructure_indices: Mapping[str, int]
    payload_roots: Mapping[str, Path]


def spd_pair_corrected_infrastructure_to_world(
    native_infrastructure_to_world: np.ndarray,
    vehicle_to_world: np.ndarray,
    *,
    delta_x: float,
    delta_y: float,
) -> np.ndarray:
    """Apply the pinned SPD offset in vehicle LiDAR coordinates.

    The upstream ``Coord_transformation_spd`` adds the pair offset after
    composing infrastructure virtual-LiDAR to vehicle LiDAR.  GeoProof keeps a
    world-rooted graph, so the corrected pair pose is then re-expressed in the
    world frame without altering the preserved native calibration.
    """

    return spd_pair_corrected_infrastructure_to_world_result(
        native_infrastructure_to_world,
        vehicle_to_world,
        delta_x=delta_x,
        delta_y=delta_y,
    ).matrix


def _row_ref(source: ProvenanceRef, index: int, *, source_id: str) -> ProvenanceRef:
    return ProvenanceRef(
        source_id=source_id,
        uri=None if source.uri is None else f"{source.uri}#/{index}",
        revision=source.revision,
        sha256=source.sha256,
        note=f"native_data_info_index={index}",
    )


def _scope() -> AnnotationScope:
    raw_names = (
        "Car",
        "Van",
        "Truck",
        "Bus",
        "Pedestrian",
        "Cyclist",
        "Motorcyclist",
        "Tricyclist",
        "Barrowlist",
    )
    names = tuple(canonical_class(name) for name in raw_names)
    return AnnotationScope(
        classes={
            name: ClassScope(
                canonical_class=name,
                status=ClassScopeStatus.EXHAUSTIVE,
                range_m=None,
                notes="Native SPD class remains separately preserved",
            )
            for name in names
        },
        ontology_version="geoproof-spd-native-granular-map-v1",
    )


class V2XSeqSPDAdapter:
    def __init__(self, config: SPDAdapterConfig) -> None:
        self.config = config
        self._registry = RawLayoutRegistry()
        self._registry.register(spd_layout_descriptor(), adapter_id=ADAPTER_ID)
        self._layout = self._registry.require(LAYOUT_ID, adapter_id=ADAPTER_ID).descriptor
        self._split = self._official_split()
        self._require_integrity_overlays()
        self._products = {
            TRAINVAL_PRODUCT: self._load_product(TRAINVAL_PRODUCT, config.trainval_root),
            TEST_PRODUCT: self._load_product(TEST_PRODUCT, config.test_root),
        }
        # The native maps are large and shared across many frames. Keep a bounded
        # cache so scenes carry typed geometry without reparsing every frame or
        # retaining every release map indefinitely during dataset-wide audits.
        self._map_cache: dict[tuple[str, str], MapContext] = {}

    def _official_split(self) -> OfficialSplitManifest:
        matches = [
            item
            for item in self.config.overlays.documents_for("V2X-Seq", VARIANT)
            if item.stage is OverlayStage.SPLIT_ASSIGNMENT
        ]
        if len(matches) != 1 or matches[0].overlay_id != "v2x_seq_spd_official_v1":
            raise AdapterValidationError(
                "Exactly one approved v2x_seq_spd_official_v1 split overlay is required"
            )
        return OfficialSplitManifest.from_overlay(matches[0])

    def _require_integrity_overlays(self) -> None:
        ids = {
            item.overlay_id
            for item in self.config.overlays.documents_for("V2X-Seq", VARIANT)
        }
        required = {
            "v2x_seq_spd_official_v1",
            "v2x_seq_integrity_v1",
            "release_ground_truth_availability_v1",
        }
        if not required.issubset(ids):
            raise AdapterValidationError(
                f"SPD requires approved overlays {sorted(required)}; observed {sorted(ids)}"
            )

    def _load_product(self, product: str, extraction_root: Path) -> _ProductIndex:
        metadata_root = extraction_root / "V2X-Seq-SPD"
        if product == TRAINVAL_PRODUCT:
            payload_roots = {
                "vehicle_lidar": extraction_root / "V2X-Seq-SPD-vehicle-side-velodyne",
                "vehicle_camera": extraction_root / "V2X-Seq-SPD-vehicle-side-image",
                "infrastructure_lidar": extraction_root / "V2X-Seq-SPD-infrastructure-side-velodyne",
                # Only this canonical root is legal. The separately identified
                # misplaced 3,488-file nested tree is never searched.
                "infrastructure_camera": extraction_root / "V2X-Seq-SPD-infrastructure-side-image",
            }
        else:
            payload_roots = {
                "vehicle_lidar": extraction_root / "V2X-Seq-SPD-vehicle-side-velodyne",
                "vehicle_camera": extraction_root / "V2X-Seq-SPD-vehicle-side-image",
                "infrastructure_lidar": extraction_root / "V2X-Seq-SPD-infrastructure-side-velodyne",
                "infrastructure_camera": extraction_root / "V2X-Seq-SPD-infrastructure-side-image",
            }
        missing = [
            str(path)
            for path in (metadata_root, *payload_roots.values())
            if not path.is_dir()
        ]
        if missing:
            raise AdapterValidationError(f"Unknown/incomplete SPD {product} layout: {missing}")
        pair = load_json_record(
            metadata_root / "cooperative/data_info.json",
            dataset_root=extraction_root,
            dataset_id="V2X-Seq",
            source_id=f"V2X-Seq-SPD.{product}.cooperative.data_info",
        )
        vehicle = load_json_record(
            metadata_root / "vehicle-side/data_info.json",
            dataset_root=extraction_root,
            dataset_id="V2X-Seq",
            source_id=f"V2X-Seq-SPD.{product}.vehicle-side.data_info",
        )
        infrastructure = load_json_record(
            metadata_root / "infrastructure-side/data_info.json",
            dataset_root=extraction_root,
            dataset_id="V2X-Seq",
            source_id=f"V2X-Seq-SPD.{product}.infrastructure-side.data_info",
        )
        pairs = tuple(
            require_mapping(item, description="SPD cooperative data_info row")
            for item in require_list(pair.value, description="SPD cooperative data_info")
        )
        vehicles, vehicle_indices = self._index_side(vehicle.value, "vehicle")
        infrastructures, infrastructure_indices = self._index_side(
            infrastructure.value, "infrastructure"
        )
        return _ProductIndex(
            product=product,
            extraction_root=extraction_root,
            metadata_root=metadata_root,
            pair_source=pair.provenance,
            vehicle_source=vehicle.provenance,
            infrastructure_source=infrastructure.provenance,
            pairs=pairs,
            vehicles=vehicles,
            infrastructure=infrastructures,
            vehicle_indices=vehicle_indices,
            infrastructure_indices=infrastructure_indices,
            payload_roots=payload_roots,
        )

    @staticmethod
    def _index_side(
        value: Any, side: str
    ) -> tuple[dict[str, Mapping[str, Any]], dict[str, int]]:
        rows: dict[str, Mapping[str, Any]] = {}
        indices: dict[str, int] = {}
        for index, raw in enumerate(require_list(value, description=f"SPD {side} data_info")):
            row = require_mapping(raw, description=f"SPD {side} data_info row")
            frame_id = str(row.get("frame_id", ""))
            if not frame_id or frame_id in rows:
                raise AdapterValidationError(f"Invalid/duplicate SPD {side} frame {frame_id!r}")
            rows[frame_id] = row
            indices[frame_id] = index
        return rows, indices

    def iter_scene_keys(
        self, *, splits: Iterable[str] | None = None
    ) -> Iterable[tuple[str, str, int, str, str]]:
        requested = set(splits or ("train", "val", "test"))
        unknown = requested - {"train", "val", "test"}
        if unknown:
            raise AdapterValidationError(f"Unknown SPD splits: {sorted(unknown)}")
        for product in (TRAINVAL_PRODUCT, TEST_PRODUCT):
            index = self._products[product]
            for pair_index, pair in enumerate(index.pairs):
                vehicle_id, infrastructure_id = self._pair_ids(pair)
                assignment = self._split.resolve(
                    raw_split=f"{product}_acquired_product", assignment_value=vehicle_id
                )
                if assignment.assigned_split not in requested:
                    continue
                if product == TRAINVAL_PRODUCT and assignment.assigned_split == "test":
                    continue
                if product == TEST_PRODUCT and assignment.assigned_split != "test":
                    continue
                if vehicle_id not in index.vehicles or infrastructure_id not in index.infrastructure:
                    continue
                yield assignment.assigned_split, product, pair_index, vehicle_id, infrastructure_id

    @staticmethod
    def _pair_ids(pair: Mapping[str, Any]) -> tuple[str, str]:
        vehicle_id = str(pair.get("vehicle_frame", ""))
        infrastructure_id = str(pair.get("infrastructure_frame", ""))
        if not vehicle_id or not infrastructure_id:
            raise AdapterValidationError("SPD pair lacks vehicle/infrastructure frame identity")
        return vehicle_id, infrastructure_id

    def load_scene(self, *, product: str, cooperative_data_info_index: int) -> CooperativeScene:
        if product not in self._products:
            raise AdapterValidationError(f"Unknown SPD product {product!r}")
        source_index = self._products[product]
        if not 0 <= cooperative_data_info_index < len(source_index.pairs):
            raise AdapterValidationError("SPD cooperative data_info index is out of range")
        pair = source_index.pairs[cooperative_data_info_index]
        vehicle_id, infrastructure_id = self._pair_ids(pair)
        try:
            vehicle = source_index.vehicles[vehicle_id]
            infrastructure = source_index.infrastructure[infrastructure_id]
        except KeyError as error:
            raise AdapterValidationError("SPD pair lacks native same-product side metadata") from error
        assignment = self._split.resolve(
            raw_split=f"{product}_acquired_product", assignment_value=vehicle_id
        )
        split = assignment.assigned_split
        if split is None:
            raise AdapterValidationError("SPD pair lacks an official split assignment")
        if (product == TEST_PRODUCT) != (split == "test"):
            raise AdapterValidationError("SPD physical product and official split disagree")

        vehicle_sequence = str(pair.get("vehicle_sequence", vehicle.get("sequence_id", "")))
        infrastructure_sequence = str(
            pair.get("infrastructure_sequence", infrastructure.get("sequence_id", ""))
        )
        if vehicle_sequence != str(vehicle.get("sequence_id", "")):
            raise AdapterValidationError("SPD pair/vehicle sequence identity disagrees")
        if infrastructure_sequence != str(infrastructure.get("sequence_id", "")):
            raise AdapterValidationError("SPD pair/infrastructure sequence identity disagrees")
        sequence_uid = f"V2X-Seq-SPD:{vehicle_sequence}:{infrastructure_sequence}"
        scene_key = (
            f"{split}:{product}:{cooperative_data_info_index}:"
            f"{vehicle_id}:{infrastructure_id}"
        )
        pair_source = _row_ref(
            source_index.pair_source,
            cooperative_data_info_index,
            source_id=f"V2X-Seq-SPD.{product}.cooperative_pair_record",
        )
        vehicle_source = _row_ref(
            source_index.vehicle_source,
            source_index.vehicle_indices[vehicle_id],
            source_id=f"V2X-Seq-SPD.{product}.vehicle_side_record",
        )
        infrastructure_source = _row_ref(
            source_index.infrastructure_source,
            source_index.infrastructure_indices[infrastructure_id],
            source_id=f"V2X-Seq-SPD.{product}.infrastructure_side_record",
        )
        times = self._native_times(vehicle, infrastructure)
        reference_timestamp = times["vehicle_lidar_seconds"]
        vehicle_lidar_frame = "agent:vehicle:lidar"
        vehicle_novatel_frame = "agent:vehicle:novatel"
        infrastructure_lidar_frame = "agent:infrastructure:virtual_lidar"
        frames = {
            vehicle_lidar_frame,
            vehicle_novatel_frame,
            infrastructure_lidar_frame,
            "world",
        }
        edges: list[TransformEdge] = []
        vehicle_l2n, l2n_source = self._calibration_edge(
            source_index,
            vehicle,
            side="vehicle-side",
            path_key="calib_lidar_to_novatel_path",
            calibration_id=f"{scene_key}:vehicle_lidar_to_novatel",
            source_frame=vehicle_lidar_frame,
            target_frame=vehicle_novatel_frame,
            is_static=True,
        )
        vehicle_n2w, n2w_source = self._calibration_edge(
            source_index,
            vehicle,
            side="vehicle-side",
            path_key="calib_novatel_to_world_path",
            calibration_id=f"{scene_key}:vehicle_novatel_to_world",
            source_frame=vehicle_novatel_frame,
            target_frame="world",
            is_static=False,
        )
        edges.extend((vehicle_l2n, vehicle_n2w))
        vehicle_pose = compose_transforms(
            np.asarray(vehicle_l2n.calibration.transform_4x4),
            np.asarray(vehicle_n2w.calibration.transform_4x4),
        )
        infrastructure_edge, infrastructure_pose, infra_calib_source = self._infrastructure_pose(
            source_index,
            infrastructure,
            pair,
            scene_key=scene_key,
            source_frame=infrastructure_lidar_frame,
            vehicle_to_world=vehicle_pose,
        )
        edges.append(infrastructure_edge)
        vehicle_sensors, vehicle_camera_edges, vehicle_camera_frames = self._side_sensors(
            source_index,
            side="vehicle",
            frame_id=vehicle_id,
            record=vehicle,
            scene_key=scene_key,
            metadata_source=vehicle_source,
            lidar_frame=vehicle_lidar_frame,
            reference_timestamp=reference_timestamp,
            times=times,
        )
        infrastructure_sensors, infrastructure_camera_edges, infrastructure_camera_frames = self._side_sensors(
            source_index,
            side="infrastructure",
            frame_id=infrastructure_id,
            record=infrastructure,
            scene_key=scene_key,
            metadata_source=infrastructure_source,
            lidar_frame=infrastructure_lidar_frame,
            reference_timestamp=reference_timestamp,
            times=times,
        )
        edges.extend(vehicle_camera_edges)
        edges.extend(infrastructure_camera_edges)
        frames.update(vehicle_camera_frames)
        frames.update(infrastructure_camera_frames)

        gt_state = GroundTruthState.HIDDEN if split == "test" else GroundTruthState.AVAILABLE
        if gt_state is GroundTruthState.AVAILABLE:
            vehicle_local, vehicle_label_source = self._local_annotations(
                source_index,
                vehicle,
                side="vehicle-side",
                agent_id="vehicle",
                scene_key=scene_key,
                frame_id=vehicle_lidar_frame,
                timestamp=times["vehicle_lidar_seconds"],
            )
            infrastructure_local, infrastructure_label_source = self._local_annotations(
                source_index,
                infrastructure,
                side="infrastructure-side",
                agent_id="infrastructure",
                scene_key=scene_key,
                frame_id=infrastructure_lidar_frame,
                timestamp=times["infrastructure_lidar_seconds"],
            )
            cooperative_objects, cooperative_label_source = self._cooperative_annotations(
                source_index,
                vehicle_id=vehicle_id,
                scene_key=scene_key,
                timestamp=reference_timestamp,
                frame_id=vehicle_lidar_frame,
            )
        else:
            vehicle_local = ()
            infrastructure_local = ()
            cooperative_objects = ()
            hidden_source = ProvenanceRef(
                source_id="V2X-Seq-SPD.test_ground_truth",
                revision=DAIR_REFERENCE_COMMIT,
                note="Sensor payload is acquired; official test ground truth is hidden/unreleased",
            )
            vehicle_label_source = infrastructure_label_source = cooperative_label_source = hidden_source

        map_context = self._map_context(source_index, infrastructure)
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
                source_id="AIR-THU/DAIR-V2X.VICDatasetSPD",
                uri=(
                    f"{DAIR_REFERENCE_URL}/blob/{DAIR_REFERENCE_COMMIT}/"
                    "v2x/dataset/dair_v2x_for_detection.py"
                ),
                revision=DAIR_REFERENCE_COMMIT,
                note="Official SPD cooperative labels and evaluation are vehicle-LiDAR referenced",
            ),
            selector_description="official SPD vehicle-side cooperative receiver",
        )
        agents = (
            AgentFrame(
                agent_id="vehicle",
                role=AgentRole.VEHICLE,
                is_receiver=True,
                agent_timestamp=times["vehicle_lidar_seconds"],
                pose_frame_id=vehicle_lidar_frame,
                pose_world=matrix_to_tuple(vehicle_pose),
                pose_covariance=None,
                pose_covariance_known=False,
                sensors=tuple(vehicle_sensors),
                local_objects=vehicle_local,
                availability=AgentAvailability(True, None),
                provenance=(vehicle_source, l2n_source, n2w_source),
            ),
            AgentFrame(
                agent_id="infrastructure",
                role=AgentRole.INFRASTRUCTURE,
                is_receiver=False,
                agent_timestamp=times["infrastructure_lidar_seconds"],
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
        scope = _scope()
        local_count = len(vehicle_local) + len(infrastructure_local)
        counts = (
            AnnotationCount(
                value=len(cooperative_objects),
                unit=AnnotationUnit.ANNOTATION_ROWS,
                task="multi_class_3d_object_detection_and_tracking",
                scope="native cooperative vehicle-reference label rows",
                coordinate_frame_id=vehicle_lidar_frame,
                temporal_basis="one native SPD cooperative pair record",
                supervision_origin=SupervisionOrigin.NATIVE,
                ground_truth_state=gt_state,
                deduplication_key=None,
            ),
            AnnotationCount(
                value=local_count,
                unit=AnnotationUnit.ANNOTATION_ROWS,
                task="multi_class_3d_object_detection_and_tracking",
                scope="native vehicle-side plus infrastructure-side LiDAR label rows",
                coordinate_frame_id=None,
                temporal_basis="two side observations in one native SPD pair record",
                supervision_origin=SupervisionOrigin.NATIVE,
                ground_truth_state=gt_state,
                deduplication_key=None,
            ),
            AnnotationCount(
                value=len({item.track_id for item in cooperative_objects if item.track_id}),
                unit=AnnotationUnit.UNIQUE_TRACK_IDS,
                task="multi_object_tracking",
                scope="native cooperative track_id values in this pair record",
                coordinate_frame_id=vehicle_lidar_frame,
                temporal_basis="one frame within an explicit native sequence",
                supervision_origin=SupervisionOrigin.NATIVE,
                ground_truth_state=gt_state,
                deduplication_key="native_track_id",
            ),
        )
        capabilities = replace(
            derive_capabilities(
                agents=agents,
                world_objects=cooperative_objects,
                roles=roles,
                has_precise_timestamps=True,
                has_track_ids=gt_state is GroundTruthState.AVAILABLE,
                has_persistent_dataset_object_ids=gt_state is GroundTruthState.AVAILABLE,
                can_derive_visibility=gt_state is GroundTruthState.AVAILABLE,
            ),
            has_vector_map=map_context is not None,
        )
        start_frame = int(str(vehicle.get("start_frame_id", vehicle_id)))
        frame_index = int(vehicle_id) - start_frame if vehicle_id.isdigit() else None
        return CooperativeScene(
            scene_uid=f"V2X-Seq-SPD:{scene_key}",
            split=split,
            sequence_uid=sequence_uid,
            frame_index=frame_index,
            reference_timestamp=reference_timestamp,
            receiver_id=receiver.receiver_id,
            receiver_role=receiver.receiver_role,
            cooperation_mode=CooperationMode.VC,
            agents=agents,
            world_objects=cooperative_objects,
            transform_graph=TransformGraphSnapshot(
                frames=tuple(sorted(frames)), edges=tuple(edges)
            ),
            derived_observations=(),
            map_data=map_context,
            traffic_signals=(),
            trajectories=None,
            annotation_scope=scope,
            annotation_policy=AnnotationPolicy(
                exhaustive_classes=tuple(sorted(scope.classes)),
                class_mapping_version="geoproof-spd-native-granular-map-v1",
                min_visibility_requirement=None,
                min_lidar_points_requirement=None,
                camera_visible_zero_lidar_allowed=None,
                occlusion_annotated=True,
                truncation_annotated=True,
                full_orientation_annotated=False,
                annotation_coordinate_frame=vehicle_lidar_frame,
                selection_regime="native SPD local/cooperative tracking annotation rows",
            ),
            annotation_counts=counts,
            capabilities=capabilities,
            ground_truth_availability=(
                GroundTruthAvailability(
                    state=gt_state,
                    task="multi_class_3d_object_detection_and_tracking",
                    scope=scope if gt_state is GroundTruthState.AVAILABLE else None,
                    modalities=(SensorModality.LIDAR, SensorModality.CAMERA),
                    source_reference=cooperative_label_source,
                    evaluation_route=(
                        "official SPD train/val local evaluation"
                        if gt_state is GroundTruthState.AVAILABLE
                        else "authorized official SPD test evaluation route only"
                    ),
                ),
            ),
            missing_raw_assets=(),
            integrity_exceptions=(),
            evaluation_protocol=EvaluationProtocol(
                protocol_name="V2X-Seq SPD cooperative sequential perception",
                evaluation_frame=vehicle_lidar_frame,
                evaluation_roi=None,
                model_roi=None,
                official_metric="official SPD detection/tracking metrics",
                output_format="official SPD result representation",
                hidden_test_gt=gt_state is GroundTruthState.HIDDEN,
                requires_external_submission=gt_state is GroundTruthState.HIDDEN,
                evaluator_reference=(
                    f"AIR-THU/DAIR-V2X@{DAIR_REFERENCE_COMMIT}; "
                    f"AIR-THU/DAIR-V2X-Seq@{DAIR_SEQ_REFERENCE_COMMIT}"
                ),
            ),
            provenance=SceneProvenance(
                dataset=DatasetVariantProvenance(
                    dataset_id="V2X-Seq",
                    source_family="DAIR-family sequential cooperative perception",
                    dataset_version=None,
                    release_version="V2X-Seq-SPD",
                    dataset_variant=VARIANT,
                    sequence_id=sequence_uid,
                    raw_split=f"{product}_acquired_product",
                    raw_sample_id=str(cooperative_data_info_index),
                    raw_layout_variant=self._layout,
                    payload_root_overrides=(),
                    split_assignment_provenance=assignment,
                    dataset_root_identity=self.config.dataset_root_identity,
                ),
                receiver_selection=receiver.provenance,
                applied_overlays=self.config.overlays.digests_for("V2X-Seq", VARIANT),
                raw_record_ids={
                    "cooperative_data_info_index": str(cooperative_data_info_index),
                    "physical_product": product,
                    "vehicle_frame_id": vehicle_id,
                    "infrastructure_frame_id": infrastructure_id,
                    "vehicle_sequence_id": vehicle_sequence,
                    "infrastructure_sequence_id": infrastructure_sequence,
                    "vehicle_lidar_timestamp_native": times["vehicle_lidar_identity"] or "",
                    "infrastructure_lidar_timestamp_native": times["infrastructure_lidar_identity"] or "",
                    "vehicle_camera_timestamp_native": times["vehicle_camera_identity"] or "",
                    "infrastructure_camera_timestamp_native": times["infrastructure_camera_identity"] or "",
                    "system_error_offset": json.dumps(
                        pair.get("system_error_offset", {}),
                        sort_keys=True,
                        separators=(",", ":"),
                    ),
                    "misplaced_image_tree_fallback_searched": "false",
                },
                adapter_id=ADAPTER_ID,
                adapter_version=ADAPTER_VERSION,
                decoder_policy_digest=None,
            ),
        )

    @staticmethod
    def _native_times(
        vehicle: Mapping[str, Any], infrastructure: Mapping[str, Any]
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
        index: _ProductIndex,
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
            raise AdapterValidationError(f"SPD record lacks {path_key}")
        item = load_json_record(
            index.metadata_root / side / relative,
            dataset_root=index.extraction_root,
            dataset_id="V2X-Seq",
            source_id=f"V2X-Seq-SPD.{index.product}.{side}.{path_key}",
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

    def _infrastructure_pose(
        self,
        index: _ProductIndex,
        infrastructure: Mapping[str, Any],
        pair: Mapping[str, Any],
        *,
        scene_key: str,
        source_frame: str,
        vehicle_to_world: np.ndarray,
    ) -> tuple[TransformEdge, np.ndarray, ProvenanceRef]:
        relative = infrastructure.get("calib_virtuallidar_to_world_path")
        if not isinstance(relative, str):
            raise AdapterValidationError("SPD infrastructure record lacks world calibration")
        item = load_json_record(
            index.metadata_root / "infrastructure-side" / relative,
            dataset_root=index.extraction_root,
            dataset_id="V2X-Seq",
            source_id=f"V2X-Seq-SPD.{index.product}.infrastructure.virtual_lidar_to_world",
        )
        mapping = require_mapping(item.value, description="SPD virtual_lidar_to_world")
        rotation, translation = transform_fields(mapping)
        result = rigid_transform_from_raw(
            rotation,
            translation,
            description=f"{scene_key}:infrastructure_virtual_lidar_to_world",
            raw_provenance=item.provenance,
        )
        offset = require_mapping(pair.get("system_error_offset"), description="SPD system_error_offset")
        try:
            delta_x, delta_y = float(offset["delta_x"]), float(offset["delta_y"])
        except (KeyError, TypeError, ValueError) as error:
            raise AdapterValidationError("Malformed SPD system_error_offset") from error
        correction = spd_pair_corrected_infrastructure_to_world_result(
            result.matrix,
            vehicle_to_world,
            delta_x=delta_x,
            delta_y=delta_y,
        )
        corrected = correction.matrix
        stabilization_note = ""
        if correction.stabilization_events:
            stabilization_note = (
                "; bounded derived-composition nearest-SO(3) stabilization="
                + json.dumps(
                    [
                        event.as_provenance_dict()
                        for event in correction.stabilization_events
                    ],
                    sort_keys=True,
                    separators=(",", ":"),
                    allow_nan=False,
                )
            )
        calibration_id = f"{scene_key}:infrastructure_virtual_lidar_to_world_pair_corrected"
        descriptor = CalibrationDescriptor(
            calibration_id=calibration_id,
            source_frame=source_frame,
            target_frame="world",
            transform_4x4=matrix_to_tuple(corrected),
            calibration_method=(
                f"{result.method}; exact cooperative pair system_error_offset applied "
                "in vehicle-LiDAR coordinates following pinned Coord_transformation_spd, "
                "then re-expressed as infrastructure-virtual-LiDAR to world"
                f"{stabilization_note}"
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
        index: _ProductIndex,
        *,
        side: str,
        frame_id: str,
        record: Mapping[str, Any],
        scene_key: str,
        metadata_source: ProvenanceRef,
        lidar_frame: str,
        reference_timestamp: float | None,
        times: Mapping[str, Any],
    ) -> tuple[list[Any], list[TransformEdge], set[str]]:
        observations: list[Any] = []
        edges: list[TransformEdge] = []
        frames: set[str] = set()
        side_dir = "vehicle-side" if side == "vehicle" else "infrastructure-side"
        ground_truth_state = (
            GroundTruthState.HIDDEN
            if index.product == TEST_PRODUCT
            else GroundTruthState.AVAILABLE
        )
        if self.config.sensor_mode in {SensorMode.LIDAR_ONLY, SensorMode.MULTIMODAL}:
            lidar_observation_id = f"{scene_key}:{side}:lidar"
            lidar_sensor_id = "lidar" if side == "vehicle" else "virtual_lidar"
            lidar_annotation = native_annotation_stream_sidecar(
                metadata_root=index.metadata_root / side_dir,
                dataset_root=index.extraction_root,
                dataset_id="V2X-Seq",
                record=record,
                label_path_key="label_lidar_std_path",
                source_id=(
                    f"V2X-Seq-SPD.{index.product}.{side}.native_lidar_labels"
                ),
                observation_id=lidar_observation_id,
                source_agent_id=side,
                source_sensor_id=lidar_sensor_id,
                modality=SensorModality.LIDAR,
                coordinate_frame_id=lidar_frame,
                annotation_timestamp_native=times[f"{side}_lidar_identity"],
                annotation_timestamp_seconds=times[f"{side}_lidar_seconds"],
                ground_truth_state=ground_truth_state,
                unavailable_reference=metadata_source,
            )
            observations.append(
                sensor_observation(
                    dataset_root=index.extraction_root,
                    dataset_id="V2X-Seq",
                    observation_id=lidar_observation_id,
                    sensor_id=lidar_sensor_id,
                    agent_id=side,
                    modality=SensorModality.LIDAR,
                    payload_path=index.payload_roots[f"{side}_lidar"] / f"{frame_id}.pcd",
                    frame_id=lidar_frame,
                    synchronization=synchronization_descriptor(
                        sensor_timestamp=times[f"{side}_lidar_seconds"],
                        annotation_timestamp=times[f"{side}_lidar_seconds"],
                        reference_timestamp=reference_timestamp,
                        temporal_regime=TemporalRegime.SEQUENTIAL,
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
            intrinsic_record = load_json_record(
                index.metadata_root / side_dir / str(record["calib_camera_intrinsic_path"]),
                dataset_root=index.extraction_root,
                dataset_id="V2X-Seq",
                source_id=f"V2X-Seq-SPD.{index.product}.{side}.camera_intrinsic",
            )
            extrinsic_key = (
                "calib_lidar_to_camera_path"
                if side == "vehicle"
                else "calib_virtuallidar_to_camera_path"
            )
            extrinsic_record = load_json_record(
                index.metadata_root / side_dir / str(record[extrinsic_key]),
                dataset_root=index.extraction_root,
                dataset_id="V2X-Seq",
                source_id=f"V2X-Seq-SPD.{index.product}.{side}.lidar_to_camera",
            )
            camera_frame = f"agent:{side}:camera"
            camera_observation_id = f"{scene_key}:{side}:camera"
            frames.add(camera_frame)
            calibration: CalibrationDescriptor | None = None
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
                calibration_source = extrinsic_record.provenance
            except AdapterValidationError:
                calibration_source = non_se3_calibration_provenance(
                    extrinsic_record,
                    description=f"V2X-Seq-SPD {side} lidar_to_camera",
                )
            camera_annotation = native_annotation_stream_sidecar(
                metadata_root=index.metadata_root / side_dir,
                dataset_root=index.extraction_root,
                dataset_id="V2X-Seq",
                record=record,
                label_path_key="label_camera_std_path",
                source_id=(
                    f"V2X-Seq-SPD.{index.product}.{side}.native_camera_labels"
                ),
                observation_id=camera_observation_id,
                source_agent_id=side,
                source_sensor_id="camera",
                modality=SensorModality.CAMERA,
                coordinate_frame_id=lidar_frame,
                annotation_timestamp_native=times[f"{side}_camera_identity"],
                annotation_timestamp_seconds=times[f"{side}_camera_seconds"],
                ground_truth_state=ground_truth_state,
                unavailable_reference=metadata_source,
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
                    dataset_root=index.extraction_root,
                    dataset_id="V2X-Seq",
                    observation_id=camera_observation_id,
                    sensor_id="camera",
                    agent_id=side,
                    modality=SensorModality.CAMERA,
                    payload_path=index.payload_roots[f"{side}_camera"] / f"{frame_id}.jpg",
                    frame_id=camera_frame,
                    synchronization=synchronization_descriptor(
                        sensor_timestamp=times[f"{side}_camera_seconds"],
                        annotation_timestamp=times[f"{side}_camera_seconds"],
                        reference_timestamp=reference_timestamp,
                        temporal_regime=TemporalRegime.SEQUENTIAL,
                        posthoc_matched=True,
                        frame_offset=0 if side == "vehicle" else None,
                    ),
                    metadata_provenance=metadata_source,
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
        return observations, edges, frames

    def _local_annotations(
        self,
        index: _ProductIndex,
        record: Mapping[str, Any],
        *,
        side: str,
        agent_id: str,
        scene_key: str,
        frame_id: str,
        timestamp: float | None,
    ) -> tuple[tuple[Any, ...], ProvenanceRef]:
        relative = record.get("label_lidar_std_path")
        if not isinstance(relative, str):
            raise AdapterValidationError("SPD side record lacks LiDAR label path")
        item = load_json_record(
            index.metadata_root / side / relative,
            dataset_root=index.extraction_root,
            dataset_id="V2X-Seq",
            source_id=f"V2X-Seq-SPD.{index.product}.{agent_id}.native_lidar_labels",
        )
        rows = require_list(item.value, description="SPD local labels")
        labels = tuple(
            local_annotation_from_row(
                require_mapping(raw, description="SPD local annotation row"),
                dataset_id="V2X-Seq-SPD",
                scene_key=scene_key,
                row_index=row_index,
                frame_id=frame_id,
                timestamp=timestamp,
                source_agent_id=agent_id,
                source_sensor_id="lidar" if agent_id == "vehicle" else "virtual_lidar",
                source=item.provenance,
                track_id=(
                    str(raw["track_id"])
                    if isinstance(raw, Mapping) and raw.get("track_id") not in (None, "", "-1")
                    else None
                ),
            )
            for row_index, raw in enumerate(rows)
        )
        return labels, item.provenance

    def _cooperative_annotations(
        self,
        index: _ProductIndex,
        *,
        vehicle_id: str,
        scene_key: str,
        timestamp: float | None,
        frame_id: str,
    ) -> tuple[tuple[Any, ...], ProvenanceRef]:
        item = load_json_record(
            index.metadata_root / "cooperative/label" / f"{vehicle_id}.json",
            dataset_root=index.extraction_root,
            dataset_id="V2X-Seq",
            source_id=f"V2X-Seq-SPD.{index.product}.cooperative.labels",
        )
        rows = require_list(item.value, description="SPD cooperative labels")
        objects = tuple(
            world_object_from_annotation(
                require_mapping(raw, description="SPD cooperative annotation row"),
                dataset_id="V2X-Seq-SPD",
                scene_key=scene_key,
                row_index=row_index,
                frame_id=frame_id,
                timestamp=timestamp,
                source_agent_id="cooperative_vehicle_reference",
                source=item.provenance,
                track_id=(
                    str(raw["track_id"])
                    if isinstance(raw, Mapping) and raw.get("track_id") not in (None, "", "-1")
                    else None
                ),
            )
            for row_index, raw in enumerate(rows)
        )
        return objects, item.provenance

    def _map_context(
        self, index: _ProductIndex, infrastructure: Mapping[str, Any]
    ) -> MapContext | None:
        map_id = str(infrastructure.get("intersection_loc", ""))
        if not map_id:
            return None
        cache_key = (index.product, map_id)
        if cache_key in self._map_cache:
            return self._map_cache[cache_key]
        path = index.metadata_root / "maps" / f"{map_id}.json"
        if not path.is_file() or path.stat().st_size <= 0:
            raise AdapterValidationError(f"SPD map context is missing: {path}")
        source = ProvenanceRef(
            source_id=f"V2X-Seq-SPD.{index.product}.native_vector_map",
            uri=raw_ref(index.extraction_root, path, dataset_id="V2X-Seq"),
            sha256=file_sha256(path),
            note=(
                "Native SPD vector map materialized without geometric resampling; "
                "published 2D coordinates are represented with explicit z=0"
            ),
        )
        with path.open("r", encoding="utf-8") as handle:
            raw_map = require_mapping(
                json.load(handle), description=f"SPD native vector map {map_id}"
            )
        lanes: list[MapFeature] = []
        boundaries: list[MapFeature] = []
        crosswalks: list[MapFeature] = []
        stop_lines: list[MapFeature] = []
        intersections: list[MapFeature] = []

        lane_rows = require_mapping(raw_map.get("LANE"), description="SPD LANE map layer")
        for raw_id, raw_feature in lane_rows.items():
            lane_id = str(raw_id)
            feature = require_mapping(raw_feature, description=f"SPD lane {lane_id}")
            attributes = {
                str(key): value
                for key, value in feature.items()
                if key not in {"centerline", "left_boundary", "right_boundary"}
            }
            lanes.append(
                _map_feature(
                    feature_id=f"lane:{lane_id}",
                    feature_kind="lane_centerline",
                    raw_points=feature.get("centerline"),
                    attributes=attributes,
                    source=source,
                )
            )
            for side in ("left", "right"):
                boundaries.append(
                    _map_feature(
                        feature_id=f"lane_boundary:{lane_id}:{side}",
                        feature_kind=f"lane_{side}_boundary",
                        raw_points=feature.get(f"{side}_boundary"),
                        attributes={"lane_id": lane_id, "side": side},
                        source=source,
                    )
                )

        for layer, target, geometry_key, kind in (
            ("CROSSWALK", crosswalks, "polygon", "crosswalk_polygon"),
            ("STOPLINE", stop_lines, "centerline", "stop_line"),
            ("JUNCTION", intersections, "polygon", "junction_polygon"),
        ):
            rows = require_mapping(raw_map.get(layer), description=f"SPD {layer} map layer")
            for raw_id, raw_feature in rows.items():
                feature_id = str(raw_id)
                feature = require_mapping(
                    raw_feature, description=f"SPD {layer} feature {feature_id}"
                )
                target.append(
                    _map_feature(
                        feature_id=f"{layer.lower()}:{feature_id}",
                        feature_kind=kind,
                        raw_points=feature.get(geometry_key),
                        attributes={
                            str(key): value
                            for key, value in feature.items()
                            if key != geometry_key
                        },
                        source=source,
                    )
                )

        context = MapContext(
            map_id=map_id,
            coordinate_frame_id="world",
            lanes=tuple(lanes),
            lane_boundaries=tuple(boundaries),
            crosswalks=tuple(crosswalks),
            stop_lines=tuple(stop_lines),
            intersections=tuple(intersections),
            provenance=(source,),
        )
        if len(self._map_cache) >= 2:
            self._map_cache.pop(next(iter(self._map_cache)))
        self._map_cache[cache_key] = context
        return context


def _map_feature(
    *,
    feature_id: str,
    feature_kind: str,
    raw_points: Any,
    attributes: Mapping[str, Any],
    source: ProvenanceRef,
) -> MapFeature:
    points = require_list(raw_points, description=f"SPD map geometry {feature_id}")
    geometry: list[tuple[float, float, float]] = []
    for raw_point in points:
        if not isinstance(raw_point, str):
            raise AdapterValidationError(
                f"SPD map geometry {feature_id} has a non-string native point"
            )
        try:
            parsed = ast.literal_eval(raw_point)
            if not isinstance(parsed, tuple) or len(parsed) != 2:
                raise ValueError
            x, y = float(parsed[0]), float(parsed[1])
        except (SyntaxError, ValueError, TypeError) as error:
            raise AdapterValidationError(
                f"SPD map geometry {feature_id} has malformed point {raw_point!r}"
            ) from error
        if not np.isfinite((x, y)).all():
            raise AdapterValidationError(
                f"SPD map geometry {feature_id} has non-finite coordinates"
            )
        geometry.append((x, y, 0.0))
    return MapFeature(
        feature_id=feature_id,
        feature_kind=feature_kind,
        geometry_xyz=tuple(geometry),
        attributes=attributes,
        supervision_origin=SupervisionOrigin.NATIVE,
        provenance=(source,),
    )


__all__ = [
    "ADAPTER_ID",
    "ADAPTER_VERSION",
    "LAYOUT_ID",
    "SPDAdapterConfig",
    "SPDCompositionStabilization",
    "SPDPairTransformResult",
    "TEST_PRODUCT",
    "TRAINVAL_PRODUCT",
    "V2XSeqSPDAdapter",
    "VARIANT",
    "spd_pair_corrected_infrastructure_to_world",
    "spd_pair_corrected_infrastructure_to_world_result",
    "spd_layout_descriptor",
]
