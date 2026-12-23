"""Dataset Contract v1.5 adapter for the native V2X-Seq TFD products."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import json
import math
from pathlib import Path
from typing import Iterable, Mapping

from geoproof.contracts.serialization import file_sha256
from geoproof.contracts.v1_4_1 import (
    EvaluationProtocol,
    GroundTruthState,
    IntegrityClassification,
    IntegrityException,
    ManifestRecordGranularity,
    Orientation3D,
    ProvenanceRef,
    ReviewStatus,
    SupervisionOrigin,
)
from geoproof.contracts.v1_5 import (
    NativeTrajectoryData,
    NativeTrajectoryState,
    NativeTrajectoryTrack,
    NativeTrafficSignalState,
    TimestampConversionProvenance,
    TrajectoryAnnotationCount,
    TrajectoryAnnotationUnit,
    TrajectoryCapabilityMask,
    TrajectoryGroundTruthAvailability,
    TrajectoryMapData,
    TrajectoryMapLookupPolicy,
    TrajectoryMapMergePolicy,
    TrajectoryProduct,
    TrajectoryScene,
    TrajectorySceneProvenance,
    TrajectorySourceView,
    timestamp_identity_to_seconds,
)
from geoproof.exceptions import AdapterValidationError
from geoproof.overlays.engine import OverlayBundle

ADAPTER_ID = "geoproof.adapters.v2x_seq_tfd.V2XSeqTFDAdapter"
ADAPTER_VERSION = "1.0.1"
DATASET_ID = "V2X-Seq"
RELEASE_VERSION = "V2X-Seq-TFD Full Dataset (train & val)"
REFERENCE_URL = "https://github.com/AIR-THU/DAIR-V2X-Seq"
REFERENCE_COMMIT = "8a5b4f82da5ab5c6eeacbf961aafbf2c883f437c"
COORDINATE_FRAME_ID = "V2X-Seq-TFD:published_global_PEK_coordinates"
TFD_OVERLAY_VARIANT = "TFD"
TFD_DUPLICATE_IDENTITY_OVERLAY_ID = (
    "v2x_seq_tfd_duplicate_state_identity_collisions_v1"
)

EXPECTED_MANIFEST_COUNTS: Mapping[tuple[TrajectoryProduct, str], int] = {
    (TrajectoryProduct.COOPERATIVE, "train"): 25_574,
    (TrajectoryProduct.COOPERATIVE, "val"): 10_229,
    (TrajectoryProduct.SINGLE_INFRASTRUCTURE, "train"): 39_427,
    (TrajectoryProduct.SINGLE_INFRASTRUCTURE, "val"): 15_770,
    (TrajectoryProduct.SINGLE_VEHICLE, "train"): 40_001,
    (TrajectoryProduct.SINGLE_VEHICLE, "val"): 16_000,
}

EXPECTED_PROFILE_TOTALS: Mapping[
    tuple[TrajectoryProduct, str], tuple[int, int, int]
] = {
    (TrajectoryProduct.COOPERATIVE, "train"): (2_557_400, 11_791_200, 117_912),
    (TrajectoryProduct.COOPERATIVE, "val"): (1_022_900, 4_670_300, 46_703),
    (TrajectoryProduct.SINGLE_INFRASTRUCTURE, "train"): (
        3_942_700,
        133_783_448,
        2_689_382,
    ),
    (TrajectoryProduct.SINGLE_INFRASTRUCTURE, "val"): (
        1_577_000,
        53_420_158,
        1_072_971,
    ),
    (TrajectoryProduct.SINGLE_VEHICLE, "train"): (
        3_999_873,
        179_866_417,
        6_046_529,
    ),
    (TrajectoryProduct.SINGLE_VEHICLE, "val"): (
        1_599_920,
        71_832_002,
        2_418_700,
    ),
}


def parse_tfd_duplicate_identity_dispositions(
    payload: Mapping[str, object],
) -> frozenset[tuple[TrajectoryProduct, str, str]]:
    policy = payload.get("duplicate_native_state_identities")
    if not isinstance(policy, Mapping):
        raise AdapterValidationError(
            "TFD duplicate-state-identity overlay lacks its policy"
        )
    selectors = policy.get("selectors")
    counts = policy.get("counts")
    if not isinstance(selectors, (list, tuple)) or not isinstance(counts, Mapping):
        raise AdapterValidationError(
            "TFD duplicate-state-identity overlay selectors/counts are invalid"
        )
    scenes: set[tuple[TrajectoryProduct, str, str]] = set()
    split_counts = {"train": 0, "val": 0}
    for selector in selectors:
        if not isinstance(selector, Mapping):
            raise AdapterValidationError(
                "TFD duplicate-state-identity selector must be a mapping"
            )
        try:
            product = TrajectoryProduct(str(selector.get("product", "")))
        except ValueError as error:
            raise AdapterValidationError(
                "TFD duplicate-state-identity selector has unknown product"
            ) from error
        split = str(selector.get("split", ""))
        scene_ids = selector.get("scene_ids")
        if split not in split_counts or not isinstance(scene_ids, (list, tuple)):
            raise AdapterValidationError(
                "TFD duplicate-state-identity selector split/IDs are invalid"
            )
        for raw_scene_id in scene_ids:
            scene_id = str(raw_scene_id)
            if not scene_id or Path(scene_id).name != scene_id:
                raise AdapterValidationError(
                    "TFD duplicate-state-identity scene identity is invalid"
                )
            key = (product, split, scene_id)
            if key in scenes:
                raise AdapterValidationError(
                    "TFD duplicate-state-identity selectors are not unique"
                )
            scenes.add(key)
            split_counts[split] += 1
    expected = {
        "train": int(counts.get("train", -1)),
        "val": int(counts.get("val", -1)),
    }
    if split_counts != expected or int(counts.get("total", -1)) != len(scenes):
        raise AdapterValidationError(
            "TFD duplicate-state-identity overlay counts do not reconcile"
        )
    return frozenset(scenes)


@dataclass(frozen=True, slots=True)
class TFDAdapterConfig:
    dataset_root: Path
    dataset_root_identity: str
    overlays: OverlayBundle
    enforce_release_population: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "dataset_root", Path(self.dataset_root).resolve())
        if not self.dataset_root_identity:
            raise AdapterValidationError("dataset_root_identity is mandatory")


@dataclass(frozen=True, slots=True)
class _ProductLayout:
    primary: Path
    source_view: TrajectorySourceView
    peers: Mapping[str, Path]
    signals: Path | None


def _relative_uri(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root).as_posix()
    except ValueError as error:
        raise AdapterValidationError(f"TFD source {path} is outside {root}") from error


def _source_ref(path: Path, root: Path, *, source_id: str, note: str | None = None) -> ProvenanceRef:
    if not path.is_file():
        raise AdapterValidationError(f"Required TFD source file is absent: {path}")
    return ProvenanceRef(
        source_id=source_id,
        uri=_relative_uri(path, root),
        sha256=file_sha256(path),
        note=note,
    )


def _required_float(
    row: Mapping[str, str | None], key: str, *, path: Path, row_number: int
) -> float:
    raw = row.get(key, "")
    try:
        value = float(raw)
    except (TypeError, ValueError) as error:
        raise AdapterValidationError(
            f"{path}:{row_number} has invalid required {key}={raw!r}"
        ) from error
    if not math.isfinite(value):
        raise AdapterValidationError(f"{path}:{row_number} has non-finite {key}")
    return value


def _optional_float(
    row: Mapping[str, str | None], key: str, *, path: Path, row_number: int
) -> float | None:
    raw = row.get(key, "")
    if raw in {"", None}:
        return None
    return _required_float(row, key, path=path, row_number=row_number)


class V2XSeqTFDAdapter:
    def __init__(self, config: TFDAdapterConfig) -> None:
        self.config = config
        if not config.dataset_root.is_dir():
            raise AdapterValidationError(f"Unknown TFD root: {config.dataset_root}")
        self._layouts = self._build_layouts(config.dataset_root)
        self._require_overlays()
        self._map_data_cache: TrajectoryMapData | None | object = _NOT_LOADED
        if config.enforce_release_population:
            self._verify_release_population()
            self._verify_integrity_disposition_population()

    @staticmethod
    def _build_layouts(root: Path) -> Mapping[TrajectoryProduct, _ProductLayout]:
        cooperative = root / "cooperative-vehicle-infrastructure"
        return {
            TrajectoryProduct.COOPERATIVE: _ProductLayout(
                primary=cooperative / "cooperative-trajectories",
                source_view=TrajectorySourceView.COOPERATIVE,
                peers={
                    "vehicle": cooperative / "vehicle-trajectories",
                    "infrastructure": cooperative / "infrastructure-trajectories",
                },
                signals=cooperative / "traffic-light",
            ),
            TrajectoryProduct.SINGLE_INFRASTRUCTURE: _ProductLayout(
                primary=root / "single-infrastructure" / "trajectories",
                source_view=TrajectorySourceView.INFRASTRUCTURE,
                peers={},
                signals=root / "single-infrastructure" / "traffic-light",
            ),
            TrajectoryProduct.SINGLE_VEHICLE: _ProductLayout(
                primary=root / "single-vehicle" / "trajectories",
                source_view=TrajectorySourceView.VEHICLE,
                peers={},
                signals=None,
            ),
        }

    def _require_overlays(self) -> None:
        documents = self.config.overlays.documents_for(DATASET_ID, TFD_OVERLAY_VARIANT)
        observed = {item.overlay_id for item in documents}
        required = {"v2x_seq_integrity_v1", TFD_DUPLICATE_IDENTITY_OVERLAY_ID}
        if not required.issubset(observed):
            raise AdapterValidationError(
                f"TFD requires approved overlays {sorted(required)}; observed {sorted(observed)}"
            )
        collision_documents = tuple(
            item
            for item in documents
            if item.overlay_id == TFD_DUPLICATE_IDENTITY_OVERLAY_ID
        )
        if len(collision_documents) != 1:
            raise AdapterValidationError(
                "TFD requires exactly one duplicate-state-identity overlay"
            )
        self._duplicate_identity_dispositions = (
            parse_tfd_duplicate_identity_dispositions(
                collision_documents[0].payload
            )
        )

    def _verify_release_population(self) -> None:
        for (product, split), expected in EXPECTED_MANIFEST_COUNTS.items():
            directory = self._layouts[product].primary / split
            if not directory.is_dir():
                raise AdapterValidationError(f"Missing TFD profile directory {directory}")
            observed = sum(1 for _ in directory.glob("*.csv"))
            if observed != expected:
                raise AdapterValidationError(
                    f"TFD {product.value}/{split} has {observed} manifests, expected {expected}"
                )

    def _verify_integrity_disposition_population(self) -> None:
        """Bind every approved non-canonical selector to one published manifest."""

        missing = tuple(
            sorted(
                (
                    product.value,
                    split,
                    scene_id,
                )
                for product, split, scene_id in self._duplicate_identity_dispositions
                if not (
                    self._layouts[product].primary / split / f"{scene_id}.csv"
                ).is_file()
            )
        )
        if missing:
            raise AdapterValidationError(
                "TFD duplicate-state-identity overlay selects absent manifests: "
                f"{missing!r}"
            )

    @property
    def integrity_dispositioned_scene_keys(
        self,
    ) -> tuple[tuple[TrajectoryProduct, str, str], ...]:
        """Return the frozen non-canonical population in deterministic order."""

        return tuple(
            sorted(
                self._duplicate_identity_dispositions,
                key=lambda item: (item[0].value, item[1], item[2]),
            )
        )

    def iter_scene_keys(
        self,
        *,
        products: Iterable[TrajectoryProduct] | None = None,
        splits: Iterable[str] | None = None,
    ) -> Iterable[tuple[TrajectoryProduct, str, str]]:
        requested_products = tuple(products or TrajectoryProduct)
        requested_splits = tuple(splits or ("train", "val"))
        if any(split not in {"train", "val"} for split in requested_splits):
            raise AdapterValidationError(f"Unknown TFD splits {requested_splits!r}")
        for product in requested_products:
            if product not in self._layouts:
                raise AdapterValidationError(f"Unknown TFD product {product!r}")
            for split in requested_splits:
                for path in sorted(
                    (self._layouts[product].primary / split).glob("*.csv"),
                    key=lambda item: item.name,
                ):
                    key = (product, split, path.stem)
                    if key not in self._duplicate_identity_dispositions:
                        yield key

    def load_scene(
        self, *, product: TrajectoryProduct, split: str, scene_id: str
    ) -> TrajectoryScene:
        if product not in self._layouts or split not in {"train", "val"}:
            raise AdapterValidationError("Unknown TFD product/split")
        if not scene_id or Path(scene_id).name != scene_id:
            raise AdapterValidationError("TFD scene identity must be one path-free stem")
        if (product, split, scene_id) in self._duplicate_identity_dispositions:
            raise AdapterValidationError(
                "TFD scene is explicitly integrity-dispositioned as non-canonical due "
                "to duplicate native state identities: "
                f"{product.value}/{split}/{scene_id}"
            )
        layout = self._layouts[product]
        primary_path = layout.primary / split / f"{scene_id}.csv"
        primary_ref = _source_ref(
            primary_path,
            self.config.dataset_root,
            source_id=f"V2X-Seq-TFD.{product.value}.{split}.{scene_id}.trajectory_manifest",
            note="authoritative native trajectory-scene manifest",
        )
        trajectory_data, identities, seconds, header = self._load_trajectory_data(
            primary_path, primary_ref, layout.source_view
        )
        peer_refs = tuple(
            _source_ref(
                base / split / f"{scene_id}.csv",
                self.config.dataset_root,
                source_id=f"V2X-Seq-TFD.{product.value}.{split}.{scene_id}.{view}_trajectory",
                note="native auxiliary view retained as provenance; not double-counted as primary states",
            )
            for view, base in sorted(layout.peers.items())
        )
        signal_ref: ProvenanceRef | None = None
        traffic_signals: tuple[NativeTrafficSignalState, ...] = ()
        if layout.signals is not None:
            signal_path = layout.signals / split / f"{scene_id}.csv"
            signal_ref = _source_ref(
                signal_path,
                self.config.dataset_root,
                source_id=f"V2X-Seq-TFD.{product.value}.{split}.{scene_id}.traffic_signal",
                note="native timestamped traffic-light table",
            )
            traffic_signals = self._load_traffic_signals(
                signal_path, signal_ref, product
            )
        map_data = self._global_map_data()
        integrity_exceptions: tuple[IntegrityException, ...] = ()
        if map_data is None:
            integrity_exceptions = (self._map_unavailable_exception(product, split, scene_id),)
        source_files = (primary_ref, *peer_refs) + (() if signal_ref is None else (signal_ref,))
        counts = self._counts(trajectory_data, len(identities))
        has_velocity = any(
            state.velocity_xy is not None
            for track in trajectory_data.tracks
            for state in track.states
        )
        has_dimensions = any(
            state.dimensions_lwh is not None
            for track in trajectory_data.tracks
            for state in track.states
        )
        has_orientation = any(
            state.orientation is not None
            for track in trajectory_data.tracks
            for state in track.states
        )
        upstream = ProvenanceRef(
            source_id="AIR-THU/DAIR-V2X-Seq",
            uri=REFERENCE_URL,
            revision=REFERENCE_COMMIT,
            note=(
                "TFDDataset raw-file/time/actor oracle; maps_merge.py and "
                "dair_map_api.py global merge and position lookup oracle"
            ),
        )
        provenance = TrajectorySceneProvenance(
            dataset_id=DATASET_ID,
            product=product,
            release_version=RELEASE_VERSION,
            raw_split=split,
            canonical_split=split,
            dataset_root_identity=self.config.dataset_root_identity,
            trajectory_manifest=primary_ref,
            source_files=source_files,
            map_sources=() if map_data is None else map_data.native_map_sources,
            signal_sources=() if signal_ref is None else (signal_ref,),
            source_record_ids={
                "trajectory_scene_id": scene_id,
                "native_product": product.value,
                "native_split": split,
                "native_timestamp_count": str(len(identities)),
            },
            applied_overlays=self.config.overlays.digests_for(
                DATASET_ID, TFD_OVERLAY_VARIANT
            ),
            adapter_id=ADAPTER_ID,
            adapter_version=ADAPTER_VERSION,
            dataset_contract_version="1.5",
            upstream_reference=upstream,
            timestamp_conversion=TimestampConversionProvenance(
                method="Decimal(native_timestamp_identity) then IEEE-754 float",
                implementation="geoproof.contracts.v1_5.timestamp_identity_to_seconds",
            ),
        )
        return TrajectoryScene(
            trajectory_scene_uid=f"V2X-Seq-TFD:{product.value}:{split}:{scene_id}",
            split=split,
            product=product,
            manifest_record_granularity=ManifestRecordGranularity.TRAJECTORY_SCENE_MANIFEST,
            native_timestamp_identities=identities,
            timestamps_seconds=seconds,
            trajectory_data=trajectory_data,
            map_data=map_data,
            traffic_signals=traffic_signals,
            coordinate_frame_id=COORDINATE_FRAME_ID,
            annotation_counts=counts,
            capabilities=TrajectoryCapabilityMask(
                has_velocity=has_velocity,
                has_dimensions=has_dimensions,
                has_orientation=has_orientation,
                has_vector_map=map_data is not None,
                has_traffic_signals=bool(traffic_signals),
            ),
            ground_truth_availability=(
                TrajectoryGroundTruthAvailability(
                    task="trajectory_forecasting",
                    state=GroundTruthState.AVAILABLE,
                    scope="complete native primary trajectory-scene rows; no sensor detection target",
                    source_reference=primary_ref,
                    evaluation_route="DAIR-V2X-Seq TFD native trajectory protocol",
                    supervision_origin=SupervisionOrigin.NATIVE,
                ),
            ),
            integrity_exceptions=integrity_exceptions,
            evaluation_protocol=EvaluationProtocol(
                protocol_name="DAIR-V2X-Seq TFD trajectory forecasting",
                evaluation_frame=COORDINATE_FRAME_ID,
                evaluation_roi=None,
                model_roi=None,
                official_metric="minADE/minFDE/MR under task sampling protocol",
                output_format="trajectory predictions keyed by native scene/track/time identity",
                hidden_test_gt=False,
                requires_external_submission=False,
                evaluator_reference=f"AIR-THU/DAIR-V2X-Seq@{REFERENCE_COMMIT}",
            ),
            provenance=provenance,
        )

    def _load_trajectory_data(
        self,
        path: Path,
        source: ProvenanceRef,
        source_view: TrajectorySourceView,
    ) -> tuple[NativeTrajectoryData, tuple[str, ...], tuple[float, ...], tuple[str, ...]]:
        required = {"timestamp", "id", "type", "x", "y"}
        explicit = {
            "timestamp",
            "id",
            "type",
            "sub_type",
            "x",
            "y",
            "z",
            "length",
            "width",
            "height",
            "theta",
            "v_x",
            "v_y",
        }
        states_by_track: dict[str, list[NativeTrajectoryState]] = {}
        native_times: set[str] = set()
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            header = tuple(reader.fieldnames or ())
            missing = required - set(header)
            if missing:
                raise AdapterValidationError(
                    f"TFD trajectory manifest {path} lacks columns {sorted(missing)}"
                )
            for row_number, row in enumerate(reader, start=2):
                native_time = str(row.get("timestamp", ""))
                seconds = timestamp_identity_to_seconds(native_time)
                track_id = str(row.get("id", ""))
                native_type = str(row.get("type", ""))
                if not track_id or not native_type:
                    raise AdapterValidationError(
                        f"{path}:{row_number} lacks native track/class identity"
                    )
                native_times.add(native_time)
                x = _required_float(row, "x", path=path, row_number=row_number)
                y = _required_float(row, "y", path=path, row_number=row_number)
                z = _optional_float(row, "z", path=path, row_number=row_number)
                dimensions_raw = tuple(
                    _optional_float(row, key, path=path, row_number=row_number)
                    for key in ("length", "width", "height")
                )
                dimensions = (
                    tuple(float(value) for value in dimensions_raw)
                    if all(value is not None for value in dimensions_raw)
                    else None
                )
                velocity_raw = tuple(
                    _optional_float(row, key, path=path, row_number=row_number)
                    for key in ("v_x", "v_y")
                )
                velocity = (
                    (float(velocity_raw[0]), float(velocity_raw[1]))
                    if all(value is not None for value in velocity_raw)
                    else None
                )
                theta = _optional_float(row, "theta", path=path, row_number=row_number)
                orientation = (
                    None
                    if theta is None
                    else Orientation3D(
                        quaternion_xyzw=None,
                        roll_pitch_yaw=(0.0, 0.0, theta),
                        observed_dof_mask=(False, False, True),
                    )
                )
                attributes = {
                    key: value for key, value in row.items() if key not in explicit
                }
                numeric_keys = (
                    "x",
                    "y",
                    "z",
                    "length",
                    "width",
                    "height",
                    "theta",
                    "v_x",
                    "v_y",
                )
                attributes["native_numeric_lexemes"] = {
                    key: row.get(key) for key in numeric_keys
                }
                attributes["native_numeric_values"] = {
                    "x": x,
                    "y": y,
                    "z": z,
                    "length": dimensions_raw[0],
                    "width": dimensions_raw[1],
                    "height": dimensions_raw[2],
                    "theta": theta,
                    "v_x": velocity_raw[0],
                    "v_y": velocity_raw[1],
                }
                state = NativeTrajectoryState(
                    native_timestamp_identity=native_time,
                    timestamp_seconds=seconds,
                    position_xyz=(x, y, z),
                    dimensions_lwh=dimensions,  # type: ignore[arg-type]
                    orientation=orientation,
                    velocity_xy=velocity,
                    acceleration_xyz=None,
                    native_type=native_type,
                    native_sub_type=str(row.get("sub_type")) if row.get("sub_type") else None,
                    source_row_number=row_number,
                    attributes=attributes,
                )
                states_by_track.setdefault(track_id, []).append(state)
        if not native_times:
            raise AdapterValidationError(f"TFD trajectory manifest is empty: {path}")
        identities = self._ordered_timestamp_identities(native_times, path)
        seconds = tuple(timestamp_identity_to_seconds(item) for item in identities)
        tracks = []
        for track_id in sorted(states_by_track):
            states = tuple(
                sorted(
                    states_by_track[track_id],
                    key=lambda state: (state.timestamp_seconds, state.source_row_number),
                )
            )
            tracks.append(
                NativeTrajectoryTrack(
                    native_track_id=track_id,
                    source_view=source_view,
                    coordinate_frame_id=COORDINATE_FRAME_ID,
                    states=states,
                    supervision_origin=SupervisionOrigin.NATIVE,
                    provenance=(source,),
                )
            )
        return (
            NativeTrajectoryData(
                tracks=tuple(tracks),
                coordinate_frame_id=COORDINATE_FRAME_ID,
                state_schema=header,
                provenance=(source,),
            ),
            identities,
            seconds,
            header,
        )

    @staticmethod
    def _ordered_timestamp_identities(values: set[str], path: Path) -> tuple[str, ...]:
        parsed: dict[Decimal, str] = {}
        for value in values:
            try:
                decimal_value = Decimal(value)
            except InvalidOperation as error:
                raise AdapterValidationError(
                    f"TFD trajectory manifest {path} has invalid timestamp {value!r}"
                ) from error
            previous = parsed.get(decimal_value)
            if previous is not None and previous != value:
                raise AdapterValidationError(
                    f"TFD timestamp identities {previous!r}/{value!r} have one numeric value"
                )
            parsed[decimal_value] = value
        identities = tuple(parsed[value] for value in sorted(parsed))
        seconds = tuple(timestamp_identity_to_seconds(value) for value in identities)
        if len(seconds) != len(set(seconds)):
            raise AdapterValidationError(
                f"TFD timestamp identities in {path} collapse in float representation"
            )
        return identities

    def _load_traffic_signals(
        self,
        path: Path,
        source: ProvenanceRef,
        product: TrajectoryProduct,
    ) -> tuple[NativeTrafficSignalState, ...]:
        signals: list[NativeTrafficSignalState] = []
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            required = {"timestamp", "x", "y", "lane_id", "color_1"}
            missing = required - set(reader.fieldnames or ())
            if missing:
                raise AdapterValidationError(
                    f"TFD traffic-signal table {path} lacks columns {sorted(missing)}"
                )
            for row_number, row in enumerate(reader, start=2):
                native_time = str(row.get("timestamp", ""))
                timestamp = timestamp_identity_to_seconds(native_time)
                x = _required_float(row, "x", path=path, row_number=row_number)
                y = _required_float(row, "y", path=path, row_number=row_number)
                z = (
                    _optional_float(row, "z", path=path, row_number=row_number)
                    if "z" in (reader.fieldnames or ())
                    else None
                )
                state = json.dumps(
                    {
                        "color_1": row.get("color_1", ""),
                        "color_2": row.get("color_2", ""),
                        "color_3": row.get("color_3", ""),
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                )
                attributes = dict(row)
                attributes["native_timestamp_identity"] = native_time
                attributes["source_row_number"] = row_number
                attributes["native_numeric_lexemes"] = {
                    "x": row.get("x"),
                    "y": row.get("y"),
                    "z": row.get("z") if "z" in (reader.fieldnames or ()) else None,
                }
                attributes["native_numeric_values"] = {"x": x, "y": y, "z": z}
                signals.append(
                    NativeTrafficSignalState(
                        signal_id=f"native_signal_row:{row_number}",
                        product=product,
                        native_timestamp_identity=native_time,
                        timestamp_seconds=timestamp,
                        state=state,
                        position_xyz=(x, y, z),
                        frame_id=COORDINATE_FRAME_ID,
                        source_row_number=row_number,
                        attributes=attributes,
                        supervision_origin=SupervisionOrigin.NATIVE,
                        provenance=(source,),
                    )
                )
        return tuple(signals)

    def _global_map_data(self) -> TrajectoryMapData | None:
        if self._map_data_cache is not _NOT_LOADED:
            return self._map_data_cache  # type: ignore[return-value]
        map_root = self.config.dataset_root / "maps"
        expected = tuple(map_root / f"yizhuang_hdmap{index}.json" for index in range(1, 29))
        if any(not path.is_file() for path in expected):
            self._map_data_cache = None
            return None
        sources = tuple(
            _source_ref(
                path,
                self.config.dataset_root,
                source_id=f"V2X-Seq-TFD.native_global_map.{path.stem}",
                note="one of 28 native map shards used by official global merge",
            )
            for path in expected
        )
        self._map_data_cache = TrajectoryMapData(
            map_id="V2X-Seq-TFD:yizhuang_PEK_vector_map:official_global_merge",
            coordinate_frame_id=COORDINATE_FRAME_ID,
            native_map_sources=sources,
            merge_policy=TrajectoryMapMergePolicy.OFFICIAL_GLOBAL_MERGE,
            lookup_policy=TrajectoryMapLookupPolicy.POSITION_BASED,
            upstream_reference=ProvenanceRef(
                source_id="AIR-THU/DAIR-V2X-Seq.maps_merge_and_dair_map_api",
                uri=REFERENCE_URL,
                revision=REFERENCE_COMMIT,
                note=(
                    "merge all map shards; query global centerline index by trajectory position; "
                    "intersect_id is never a filename selector"
                ),
            ),
            inline_feature_context=None,
        )
        return self._map_data_cache

    def _map_unavailable_exception(
        self, product: TrajectoryProduct, split: str, scene_id: str
    ) -> IntegrityException:
        return IntegrityException(
            exception_id=f"v2x_seq_tfd_map_unavailable:{product.value}:{split}:{scene_id}",
            selector={
                "product": product.value,
                "split": split,
                "trajectory_scene_id": scene_id,
            },
            classification=IntegrityClassification.RECOVERABLE_ACQUISITION_DEFECT,
            evidence=(
                ProvenanceRef(
                    source_id="v2x_seq_integrity_v1",
                    uri="metadata/integrity_overrides/v2x_seq_integrity_v1.json",
                    note="approved global-map resolution policy",
                ),
            ),
            rationale="One or more of the 28 official global-map shards is unavailable",
            allowed_uses=("trajectory_without_map",),
            blocked_uses=("map_conditioned_trajectory",),
            action="Retain trajectory scene for non-map tasks; never fabricate map geometry",
            review_status=ReviewStatus.APPROVED,
            supersedes=None,
        )

    @staticmethod
    def _counts(
        trajectory_data: NativeTrajectoryData, timestamp_count: int
    ) -> tuple[TrajectoryAnnotationCount, ...]:
        track_count = len(trajectory_data.tracks)
        state_count = sum(len(track.states) for track in trajectory_data.tracks)
        common = {
            "task": "trajectory_forecasting",
            "coordinate_frame_id": COORDINATE_FRAME_ID,
            "supervision_origin": SupervisionOrigin.NATIVE,
        }
        return (
            TrajectoryAnnotationCount(
                1,
                TrajectoryAnnotationUnit.SCENE_MANIFESTS,
                scope="one native primary trajectory CSV",
                temporal_basis="one trajectory-scene manifest",
                **common,
            ),
            TrajectoryAnnotationCount(
                timestamp_count,
                TrajectoryAnnotationUnit.TEMPORAL_SAMPLES,
                scope="exact unique native timestamp identities",
                temporal_basis="complete ordered native scene time axis",
                **common,
            ),
            TrajectoryAnnotationCount(
                track_count,
                TrajectoryAnnotationUnit.TRAJECTORIES,
                scope="native primary-product trajectories",
                temporal_basis="complete trajectory-scene manifest",
                **common,
            ),
            TrajectoryAnnotationCount(
                state_count,
                TrajectoryAnnotationUnit.TRAJECTORY_STATES,
                scope="all native primary-product trajectory rows",
                temporal_basis="complete trajectory-scene manifest",
                **common,
            ),
            TrajectoryAnnotationCount(
                track_count,
                TrajectoryAnnotationUnit.UNIQUE_NATIVE_TRACKS,
                scope="unique (source view, native id) identities within scene",
                temporal_basis="complete trajectory-scene manifest",
                **common,
            ),
        )


_NOT_LOADED = object()


__all__ = [
    "ADAPTER_ID",
    "ADAPTER_VERSION",
    "COORDINATE_FRAME_ID",
    "EXPECTED_MANIFEST_COUNTS",
    "EXPECTED_PROFILE_TOTALS",
    "TFD_DUPLICATE_IDENTITY_OVERLAY_ID",
    "TFD_OVERLAY_VARIANT",
    "REFERENCE_COMMIT",
    "TFDAdapterConfig",
    "V2XSeqTFDAdapter",
    "parse_tfd_duplicate_identity_dispositions",
]
