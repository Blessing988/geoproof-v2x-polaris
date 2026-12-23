"""Frozen Milestone 2D production-mixture catalogs for Milestone 2E.

The module is deliberately an orchestration boundary.  It does not define a
new dataset policy: physical adapters are obtained from the complete M1D audit
target builders and trajectory rows use the frozen TFD v1.0.1 adapter.  Native
metadata is enumerated globally, exact persistence-stream ownership is resolved before
any canonical row is loaded, and only a bounded owner-local selection (plus
the minimal physical history context) is materialized.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, replace
from decimal import Decimal
import hashlib
import inspect
import json
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import Callable, Iterable, Mapping, Sequence

from geoproof.adapters.v2x_seq_tfd import (
    EXPECTED_MANIFEST_COUNTS,
    TFDAdapterConfig,
    TFD_DUPLICATE_IDENTITY_OVERLAY_ID,
    V2XSeqTFDAdapter,
)
from geoproof.contracts.serialization import file_sha256
from geoproof.contracts.v1_5 import GroundTruthState, TrajectoryProduct
from geoproof.exceptions import ContractValidationError
from geoproof.model_input import (
    ModelInputConfig,
    build_cooperative_windows,
    build_trajectory_windows,
)
from geoproof.model_input.identity import (
    cooperative_sample_uid,
    trajectory_sample_uid,
)
from geoproof.model_input.types import (
    MODEL_INPUT_VERSION,
    MODEL_INPUT_VERSION_V1_0_2,
    MODEL_INPUT_VERSION_V1_1_0,
    TrajectoryWindowPolicy,
)
from geoproof.overlays.engine import OverlayBundle
from geoproof.task_heads.supervision import history_only_trajectory_window
from geoproof.task_heads.types import BatchRootType
from geoproof.training.distributed_sampling import (
    DistributedSampleRef,
    stable_owner_rank,
)
from geoproof.training.persistence_stream import (
    PERSISTENCE_STREAM_POLICY_ID,
    ComponentPersistenceInventory,
    PersistenceStreamKey,
)


PRODUCTION_CATALOG_VERSION = "0.1.0"
MIXTURE_VERSION = "0.1.0"
MIXTURE_SCHEMA_VERSION = "geoproof.dataset_mixture.v0.1"
MIXTURE_POLICY_ID = "task_balanced_v0_1"
MIXTURE_CANONICALIZATION = "sorted-key compact UTF-8 JSON; ensure_ascii=false; allow_nan=false"
MIXTURE_CANONICAL_JSON_SHA256 = (
    "c37736309936ef9ce53a8a28a391e6d68a4d0d2b9ba6707c86d7b005f9bd5650"
)
TRAIN_SPLIT = "train"
COOPERATIVE_CATALOG_SCHEME = (
    "m1d_post_overlay_native_key_order_plus_production_history_v1"
)
TRAJECTORY_CATALOG_SCHEME = (
    "tfd_v1_0_1_fail_closed_post_integrity_native_scene_plus_m2d_history2_future1_v2"
)
TFD_DUPLICATE_IDENTITY_OVERLAY_SHA256 = (
    "bf42b71bce5e02369fdac9212bfd36c81f04e81d9230acbece61e3bb8b1bcf51"
)
VISUAL_QA_SELECTION_POLICY_ID = (
    "owner_local_sequence_population_and_temporal_spread_v1"
)
VISUAL_QA_SEQUENCE_SPREAD_POLICY = (
    "maximise_distinct_sequences_then_evenly_spread_sorted_population_ordinals_v1"
)
VISUAL_QA_TEMPORAL_SPREAD_POLICY = (
    "evenly_spread_native_frame_or_forecast_anchor_ordinals_v1"
)
V2XREAL_ALIAS_VIEW_SIGNATURE_ID = (
    "v2xreal_scenario_2023_04_04_15_58_18_agent2_cam1_left_to_cam4_left_alias_v1"
)
_V2XREAL_ALIAS_SCENARIO = "2023-04-04-15-58-18_30_0"
_V2XREAL_ALIAS_FRAMES = frozenset(("000142", "000143"))
STATELESS_NAMESPACE_SCHEME = "exact_canonical_scene_uid_reset_v1"
TFD_TRAINING_POLICY = TrajectoryWindowPolicy(
    policy_id="m2d-live-profile-history-two-future-one-v1",
    history_steps=2,
    future_steps=1,
)
BOUNDED_BALANCED_OWNER_PARTITION_POLICY_ID = (
    "bounded_selected_streams_greedy_native_row_balance_v1"
)


def _balanced_stream_owner_assignments(
    native_row_counts: Mapping[str, int],
    *,
    world_size: int,
) -> Mapping[str, int]:
    """Assign whole bounded persistence streams with deterministic load balance.

    This policy is intentionally separate from the immutable full-release hash
    owner. A small, explicitly selected stress-test pool can otherwise hash all
    of a component's streams away from one or more ranks. Streams remain
    indivisible, so persistence chronology is never split across ranks.
    """

    size = _require_positive_int(world_size, "World size")
    if not native_row_counts or any(
        not isinstance(uid, str)
        or not uid
        or isinstance(count, bool)
        or not isinstance(count, int)
        or count <= 0
        for uid, count in native_row_counts.items()
    ):
        raise ContractValidationError(
            "Bounded balanced owner population is invalid"
        )
    rank_loads = [0] * size
    rank_stream_counts = [0] * size
    assignments: dict[str, int] = {}
    for sequence_uid, row_count in sorted(
        native_row_counts.items(), key=lambda item: (-item[1], item[0])
    ):
        owner = min(
            range(size),
            key=lambda candidate: (
                rank_loads[candidate],
                rank_stream_counts[candidate],
                candidate,
            ),
        )
        assignments[sequence_uid] = owner
        rank_loads[owner] += row_count
        rank_stream_counts[owner] += 1
    if set(assignments) != set(native_row_counts):
        raise ContractValidationError(
            "Bounded balanced owner assignment accounting differs"
        )
    return MappingProxyType(assignments)

_ROOT = Path(__file__).resolve().parents[2]
TFD_DUPLICATE_IDENTITY_OVERLAY_PATH = (
    _ROOT
    / "metadata/integrity_overrides/"
    "v2x_seq_tfd_duplicate_state_identity_collisions_v1.json"
)
DEFAULT_MIXTURE_PATH = _ROOT / "configs/training/geoproof_dataset_mixture_v0_1.yaml"
DEFAULT_TASK_MATRIX_PATH = (
    _ROOT / "configs/training/geoproof_task_availability_v0_1.yaml"
)


@dataclass(frozen=True, slots=True)
class ProductionComponentBinding:
    """Exact frozen mixture entry and its live adapter route."""

    component_id: str
    dataset_id: str
    product: str
    profile: str
    task_matrix_ref: str
    root_type: BatchRootType
    target_batch_type: str
    sampling_weight: Decimal
    sequence_capable: bool
    physical_family: str | None = None
    trajectory_product: TrajectoryProduct | None = None

    def __post_init__(self) -> None:
        physical = self.root_type is BatchRootType.COOPERATIVE_PHYSICAL
        if physical != (self.physical_family is not None):
            raise ContractValidationError("Physical component binding is incomplete")
        if physical == (self.trajectory_product is not None):
            raise ContractValidationError("Trajectory component binding is incomplete")


def _physical(
    component_id: str,
    dataset_id: str,
    product: str,
    profile: str,
    task_matrix_ref: str,
    weight: str,
    sequence_capable: bool,
    family: str,
) -> ProductionComponentBinding:
    return ProductionComponentBinding(
        component_id=component_id,
        dataset_id=dataset_id,
        product=product,
        profile=profile,
        task_matrix_ref=task_matrix_ref,
        root_type=BatchRootType.COOPERATIVE_PHYSICAL,
        target_batch_type="CooperativeBatch",
        sampling_weight=Decimal(weight),
        sequence_capable=sequence_capable,
        physical_family=family,
    )


def _trajectory(
    component_id: str,
    product: str,
    profile: str,
    task_matrix_ref: str,
    weight: str,
    trajectory_product: TrajectoryProduct,
) -> ProductionComponentBinding:
    return ProductionComponentBinding(
        component_id=component_id,
        dataset_id="V2X-Seq",
        product=product,
        profile=profile,
        task_matrix_ref=task_matrix_ref,
        root_type=BatchRootType.TRAJECTORY_NATIVE,
        target_batch_type="HistoryOnlyTrajectoryInput",
        sampling_weight=Decimal(weight),
        sequence_capable=True,
        trajectory_product=trajectory_product,
    )


PRODUCTION_COMPONENT_BINDINGS = (
    _physical("v2xset_multimodal_train", "V2XSet", "full", "multimodal", "v2xset_full", "0.07", True, "open"),
    _physical("opv2v_multimodal_train", "OPV2V", "full_observed_72_scenarios", "multimodal_detection", "opv2v_full", "0.07", True, "open"),
    _physical("v2v4real_lidar_train", "V2V4Real", "opv2v_format_lidar_only_observed", "lidar_only", "v2v4real_lidar", "0.07", True, "open"),
    _physical("v2x_real_vc_train", "V2X-Real", "full_lidar_cameras", "vc_multimodal", "v2x_real_all_modes", "0.03", True, "open"),
    _physical("v2x_real_ic_train", "V2X-Real", "full_lidar_cameras", "ic_multimodal", "v2x_real_all_modes", "0.03", True, "open"),
    _physical("v2x_real_v2v_train", "V2X-Real", "full_lidar_cameras", "v2v_multimodal", "v2x_real_all_modes", "0.03", True, "open"),
    _physical("v2x_real_i2i_train", "V2X-Real", "full_lidar_cameras", "i2i_multimodal", "v2x_real_all_modes", "0.03", True, "open"),
    _physical("dair_c_lidar_train", "DAIR-V2X", "C_cooperative", "c_lidar_only", "dair_v2x_c", "0.03", False, "m1c"),
    _physical("dair_c_camera_train", "DAIR-V2X", "C_cooperative", "c_camera", "dair_v2x_c", "0.03", False, "m1c"),
    _physical("dair_c_multimodal_train", "DAIR-V2X", "C_cooperative", "c_multimodal", "dair_v2x_c", "0.03", False, "m1c"),
    _physical("dair_i_multimodal_train", "DAIR-V2X", "I_single_side", "i_multimodal", "dair_v2x_i", "0.05", False, "m1c"),
    _physical("dair_v_multimodal_train", "DAIR-V2X", "V_single_side", "v_multimodal", "dair_v2x_v", "0.05", False, "m1c"),
    _physical("spd_multimodal_train", "V2X-Seq", "SPD", "spd_multimodal", "v2x_seq_spd", "0.10", True, "m1c"),
    _physical("tumtraf_multimodal_train", "TUMTraf-V2X", "R4_full_raw_openlabel", "tumtraf_multimodal", "tumtraf_v2x_r4", "0.10", True, "m1c"),
    _trajectory("tfd_cooperative_train", "TFD_cooperative", "tfd_cooperative", "v2x_seq_tfd_cooperative", "0.12", TrajectoryProduct.COOPERATIVE),
    _trajectory("tfd_single_infrastructure_train", "TFD_single_infrastructure", "tfd_single_infrastructure", "v2x_seq_tfd_single_infrastructure", "0.08", TrajectoryProduct.SINGLE_INFRASTRUCTURE),
    _trajectory("tfd_single_vehicle_train", "TFD_single_vehicle", "tfd_single_vehicle", "v2x_seq_tfd_single_vehicle", "0.08", TrajectoryProduct.SINGLE_VEHICLE),
)

_BINDING_BY_ID = MappingProxyType(
    {item.component_id: item for item in PRODUCTION_COMPONENT_BINDINGS}
)


@dataclass(frozen=True, slots=True)
class ValidatedMixtureComponent:
    binding: ProductionComponentBinding
    enabled_objectives: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class PreparedProductionCatalog:
    """Bounded rank-local materialization for one frozen component."""

    component_id: str
    root_type: BatchRootType
    local_refs: tuple[DistributedSampleRef, ...]
    local_rows: Mapping[str, object]
    preparation: Mapping[str, object]
    collision_inventory: ComponentPersistenceInventory

    def __post_init__(self) -> None:
        if len(self.local_refs) != len(self.local_rows):
            raise ContractValidationError("Catalog row/reference counts differ")
        uids = tuple(item.sample_uid for item in self.local_refs)
        if len(uids) != len(set(uids)) or set(uids) != set(self.local_rows):
            raise ContractValidationError("Catalog sample identities are not unique")
        if self.collision_inventory.component_id != self.component_id:
            raise ContractValidationError(
                "Catalog persistence inventory component differs"
            )
        inventory = self.collision_inventory
        if any(
            ref.component_id != self.component_id
            or ref.root_type is not self.root_type
            or ref.dataset_id != inventory.dataset_id
            or ref.product_id != inventory.product_id
            or ref.observation_profile_id != inventory.observation_profile_id
            or ref.split != inventory.split
            or ref.sequence_uid not in inventory.native_sequence_uids
            for ref in self.local_refs
        ):
            raise ContractValidationError(
                "Catalog row differs from its complete persistence inventory"
            )


@dataclass(frozen=True, slots=True)
class _PhysicalNativeRecord:
    native_key: object
    split: str
    scene_uid: str
    sequence_uid: str
    chronological_index: int
    sequence_capable: bool


def _require_positive_int(value: int, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ContractValidationError(f"{label} must be a positive integer")
    return value


def _binding(component_id: str) -> ProductionComponentBinding:
    try:
        return _BINDING_BY_ID[component_id]
    except KeyError as error:
        raise ContractValidationError(
            f"Unknown frozen production component {component_id!r}"
        ) from error


def _canonical_json_sha256(payload: object) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def validate_frozen_mixture_config(
    path: str | Path = DEFAULT_MIXTURE_PATH,
) -> tuple[ValidatedMixtureComponent, ...]:
    """Fail closed unless the complete 17-entry M2D mixture is exact."""

    source = Path(path)
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ContractValidationError(f"Cannot read frozen mixture {source}") from error
    scheduler = payload.get("scheduler")
    entries = payload.get("components")
    if (
        payload.get("schema_version") != MIXTURE_SCHEMA_VERSION
        or payload.get("mixture_version") != MIXTURE_VERSION
        or not isinstance(scheduler, Mapping)
        or scheduler.get("default_policy_id") != MIXTURE_POLICY_ID
        or not isinstance(entries, list)
        or len(entries) != len(PRODUCTION_COMPONENT_BINDINGS)
    ):
        raise ContractValidationError("Frozen M2D mixture header/cardinality changed")

    validated: list[ValidatedMixtureComponent] = []
    total = Decimal("0")
    for raw, expected in zip(entries, PRODUCTION_COMPONENT_BINDINGS, strict=True):
        if not isinstance(raw, Mapping):
            raise ContractValidationError("Mixture component is not a mapping")
        ground_truth = raw.get("ground_truth")
        sequence = raw.get("sequence_requirements")
        objectives = raw.get("enabled_objectives")
        root_name = (
            "CooperativeScene"
            if expected.root_type is BatchRootType.COOPERATIVE_PHYSICAL
            else "TrajectoryScene"
        )
        if (
            raw.get("component_id") != expected.component_id
            or raw.get("dataset_id") != expected.dataset_id
            or raw.get("product") != expected.product
            or raw.get("profile") != expected.profile
            or raw.get("task_matrix_ref") != expected.task_matrix_ref
            or raw.get("root_type") != root_name
            or raw.get("target_batch_type") != expected.target_batch_type
            or raw.get("splits") != [TRAIN_SPLIT]
            or not isinstance(ground_truth, Mapping)
            or bool(ground_truth.get("hidden_or_unreleased", False))
            or not isinstance(sequence, Mapping)
            or bool(sequence.get("sequence_capable")) != expected.sequence_capable
            or not isinstance(objectives, list)
            or not objectives
            or len(objectives) != len(set(objectives))
        ):
            raise ContractValidationError(
                f"Frozen mixture component changed: {expected.component_id}"
            )
        try:
            observed_weight = Decimal(str(raw.get("sampling_weight")))
        except Exception as error:
            raise ContractValidationError("Mixture weight is invalid") from error
        if observed_weight != expected.sampling_weight:
            raise ContractValidationError(
                f"Frozen mixture weight changed: {expected.component_id}"
            )
        total += observed_weight
        validated.append(
            ValidatedMixtureComponent(
                binding=expected,
                enabled_objectives=tuple(str(value) for value in objectives),
            )
        )
    if total != Decimal("1.00"):
        raise ContractValidationError("Frozen mixture weights do not sum exactly to one")
    try:
        canonical_digest = _canonical_json_sha256(payload)
    except (TypeError, ValueError) as error:
        raise ContractValidationError(
            "Frozen M2D mixture is not deterministic canonical JSON"
        ) from error
    if canonical_digest != MIXTURE_CANONICAL_JSON_SHA256:
        raise ContractValidationError(
            "Frozen M2D mixture canonical semantic payload changed"
        )
    return tuple(validated)


def _validated_component(
    component_id: str, mixture_path: str | Path
) -> ValidatedMixtureComponent:
    for item in validate_frozen_mixture_config(mixture_path):
        if item.binding.component_id == component_id:
            return item
    raise ContractValidationError(f"Frozen component {component_id!r} is absent")


def evaluation_split_for_component(
    component_id: str,
    *,
    split: str | None = None,
    mixture_path: str | Path = DEFAULT_MIXTURE_PATH,
    task_matrix_path: str | Path = DEFAULT_TASK_MATRIX_PATH,
) -> str:
    """Return one published evaluation split without widening training policy.

    The mixture declaration and task matrix are independent safety boundaries.
    A split is accepted only when it is evaluation-only in the frozen mixture,
    explicitly evaluation/inference eligible, explicitly not training eligible,
    and backed by a published (possibly integrity-qualified) target regime.
    """

    validated = _validated_component(component_id, mixture_path)
    try:
        mixture = json.loads(Path(mixture_path).read_text(encoding="utf-8"))
        matrix = json.loads(Path(task_matrix_path).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ContractValidationError("Evaluation split policy is unreadable") from error
    components = [
        item
        for item in mixture.get("components", ())
        if isinstance(item, Mapping) and item.get("component_id") == component_id
    ]
    entries = [
        item
        for item in matrix.get("entries", ())
        if isinstance(item, Mapping)
        and item.get("matrix_id") == validated.binding.task_matrix_ref
    ]
    if len(components) != 1 or len(entries) != 1:
        raise ContractValidationError("Evaluation split identity is ambiguous")
    component = components[0]
    entry = entries[0]
    evaluation_only = component.get("evaluation_only_splits")
    policies = entry.get("splits")
    if not isinstance(evaluation_only, list) or not isinstance(policies, Mapping):
        raise ContractValidationError("Evaluation split policy is missing")
    requested = tuple(evaluation_only) if split is None else (split,)
    eligible: list[str] = []
    for candidate in requested:
        policy = policies.get(candidate)
        regime = policy.get("ground_truth_regime") if isinstance(policy, Mapping) else None
        if (
            isinstance(candidate, str)
            and candidate in evaluation_only
            and candidate != TRAIN_SPLIT
            and isinstance(policy, Mapping)
            and policy.get("training_eligible") is False
            and policy.get("evaluation_eligible") is True
            and policy.get("inference_eligible") is True
            and isinstance(regime, str)
            and regime.startswith("published")
        ):
            eligible.append(candidate)
    if not eligible:
        raise ContractValidationError(
            f"No published evaluation split is eligible for {component_id!r}"
        )
    return eligible[0]


def _physical_surface(
    dataset_root: Path,
    reference_root: Path,
    binding: ProductionComponentBinding,
) -> tuple[tuple[object, ...], Callable[[object], object], object | None]:
    # These are the exact constructors used by the complete M1D census.  The
    # import is lazy so importing training code never indexes a live dataset.
    from tools.audit_m1d_windows import TargetIdentity, _m1c_target, _open_target

    identity = TargetIdentity(
        binding.physical_family or "", binding.dataset_id, binding.profile
    )
    keys, loader = (
        _open_target(dataset_root, identity)
        if binding.physical_family == "open"
        else _m1c_target(dataset_root, reference_root, identity)
    )
    # SPD and TUMTraf expose sequence/frame metadata in their immutable indexes
    # but not in iter_scene_keys.  Recover the exact adapter captured by the
    # audited loader without constructing a second, potentially divergent one.
    closure = inspect.getclosurevars(loader).nonlocals
    adapter = closure.get("adapter")
    return tuple(keys), loader, adapter


def _numeric_or_ordinal(value: object, ordinal: int) -> int:
    text = str(value)
    return int(text) if text.isdigit() else ordinal


def _physical_records(
    binding: ProductionComponentBinding,
    keys: Sequence[object],
    adapter: object | None,
    *,
    split: str = TRAIN_SPLIT,
) -> tuple[_PhysicalNativeRecord, ...]:
    if not isinstance(split, str) or not split:
        raise ContractValidationError("Physical catalog split is invalid")
    records: list[_PhysicalNativeRecord] = []
    for ordinal, raw_key in enumerate(keys):
        if not isinstance(raw_key, tuple) or not raw_key:
            raise ContractValidationError("Audited physical key is malformed")
        row_split = str(raw_key[0])
        if row_split != split:
            continue
        profile = binding.profile
        if binding.physical_family == "open":
            if len(raw_key) != 3:
                raise ContractValidationError("Open-family key shape changed")
            _, scenario, frame = raw_key
            if binding.dataset_id == "V2X-Real":
                mode = profile.removesuffix("_multimodal")
                scene_uid = f"V2X-Real:{mode}:{row_split}:{scenario}:{frame}"
                sequence_uid = f"V2X-Real:{row_split}:{scenario}"
            else:
                scene_uid = f"{binding.dataset_id}:{row_split}:{scenario}:{frame}"
                sequence_uid = f"{binding.dataset_id}:{row_split}:{scenario}"
            chronological = _numeric_or_ordinal(frame, ordinal)
        elif profile.startswith("c_"):
            if len(raw_key) != 4:
                raise ContractValidationError("DAIR-C key shape changed")
            _, index, vehicle, infrastructure = raw_key
            scene_uid = f"DAIR-V2X-C:{row_split}:{index}:{vehicle}:{infrastructure}"
            sequence_uid = scene_uid
            chronological = 0
        elif profile in {"i_multimodal", "v_multimodal"}:
            if len(raw_key) != 2:
                raise ContractValidationError("DAIR single-side key shape changed")
            _, frame = raw_key
            product = "I" if profile.startswith("i_") else "V"
            scene_uid = f"DAIR-V2X-{product}:{row_split}:{frame}"
            sequence_uid = scene_uid
            chronological = 0
        elif profile == "spd_multimodal":
            if len(raw_key) != 5 or adapter is None:
                raise ContractValidationError("SPD catalog index surface changed")
            _, product, index, vehicle_id, infrastructure_id = raw_key
            try:
                product_index = getattr(adapter, "_products")[product]
                pair = product_index.pairs[int(index)]
                vehicle = product_index.vehicles[str(vehicle_id)]
                infrastructure = product_index.infrastructure[str(infrastructure_id)]
            except (AttributeError, KeyError, IndexError, TypeError) as error:
                raise ContractValidationError("SPD immutable index is incomplete") from error
            vehicle_sequence = str(
                pair.get("vehicle_sequence", vehicle.get("sequence_id", ""))
            )
            infrastructure_sequence = str(
                pair.get(
                    "infrastructure_sequence",
                    infrastructure.get("sequence_id", ""),
                )
            )
            if (
                not vehicle_sequence
                or not infrastructure_sequence
                or vehicle_sequence != str(vehicle.get("sequence_id", ""))
                or infrastructure_sequence
                != str(infrastructure.get("sequence_id", ""))
            ):
                raise ContractValidationError("SPD pair/side sequence identities differ")
            sequence_uid = (
                f"V2X-Seq-SPD:{vehicle_sequence}:{infrastructure_sequence}"
            )
            scene_key = (
                f"{row_split}:{product}:{index}:{vehicle_id}:{infrastructure_id}"
            )
            scene_uid = f"V2X-Seq-SPD:{scene_key}"
            start = int(str(vehicle.get("start_frame_id", vehicle_id)))
            chronological = (
                int(str(vehicle_id)) - start
                if str(vehicle_id).isdigit()
                else ordinal
            )
        elif profile == "tumtraf_multimodal":
            if len(raw_key) != 3 or adapter is None:
                raise ContractValidationError("TUMTraf catalog index surface changed")
            _, index, token = raw_key
            try:
                record = getattr(adapter, "_records")[row_split][int(index)]
            except (AttributeError, KeyError, IndexError, TypeError) as error:
                raise ContractValidationError("TUMTraf immutable index is incomplete") from error
            if record.label_path.stem != str(token):
                raise ContractValidationError("TUMTraf native key/index identities differ")
            scene_uid = f"TUMTraf-V2X:R4:{row_split}:{token}"
            sequence_uid = str(record.sequence_uid)
            chronological = int(record.frame_index)
        else:
            raise ContractValidationError(
                f"No physical catalog mapping for {binding.component_id}"
            )
        records.append(
            _PhysicalNativeRecord(
                native_key=raw_key,
                split=row_split,
                scene_uid=scene_uid,
                sequence_uid=sequence_uid,
                chronological_index=chronological,
                sequence_capable=binding.sequence_capable,
            )
        )
    return _validate_physical_records(binding, records, split=split)


def _native_key_signature(raw_key: object) -> str:
    if not isinstance(raw_key, (list, tuple)) or not raw_key:
        raise ContractValidationError("Bounded native key must be a nonempty sequence")
    normalized: list[str | int] = []
    for value in raw_key:
        current = getattr(value, "value", value)
        if isinstance(current, bool) or not isinstance(current, (str, int)):
            raise ContractValidationError("Bounded native key contains an invalid scalar")
        normalized.append(current)
    return json.dumps(
        normalized,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    )


def _native_key_allowlist_signatures(
    native_key_allowlist: Sequence[Sequence[object]] | None,
) -> frozenset[str] | None:
    if native_key_allowlist is None:
        return None
    signatures = tuple(_native_key_signature(key) for key in native_key_allowlist)
    if not signatures or len(signatures) != len(set(signatures)):
        raise ContractValidationError("Bounded native-key allowlist is empty or duplicated")
    return frozenset(signatures)


def _filter_physical_native_records(
    records: Sequence[_PhysicalNativeRecord],
    allowlist_signatures: frozenset[str] | None,
) -> tuple[_PhysicalNativeRecord, ...]:
    if allowlist_signatures is None:
        return tuple(records)
    selected = tuple(
        record
        for record in records
        if _native_key_signature(record.native_key) in allowlist_signatures
    )
    observed = {_native_key_signature(record.native_key) for record in selected}
    if observed != allowlist_signatures:
        missing = sorted(allowlist_signatures - observed)
        raise ContractValidationError(
            f"Bounded physical native-key allowlist is not in the adapter catalog: {missing}"
        )
    return selected


def _filter_trajectory_native_keys(
    keys: Sequence[tuple[TrajectoryProduct, str, str]],
    allowlist_signatures: frozenset[str] | None,
) -> tuple[tuple[TrajectoryProduct, str, str], ...]:
    if allowlist_signatures is None:
        return tuple(keys)
    selected = tuple(
        key for key in keys if _native_key_signature(key) in allowlist_signatures
    )
    observed = {_native_key_signature(key) for key in selected}
    if observed != allowlist_signatures:
        missing = sorted(allowlist_signatures - observed)
        raise ContractValidationError(
            f"Bounded trajectory native-key allowlist is not in the adapter catalog: {missing}"
        )
    return selected


def _validate_physical_records(
    binding: ProductionComponentBinding,
    records: Sequence[_PhysicalNativeRecord],
    *,
    split: str = TRAIN_SPLIT,
) -> tuple[_PhysicalNativeRecord, ...]:
    if not records:
        raise ContractValidationError(
            f"Approved {split} population is empty: {binding.component_id}"
        )
    scene_uids = tuple(item.scene_uid for item in records)
    if len(scene_uids) != len(set(scene_uids)):
        raise ContractValidationError("Physical native catalog has duplicate scene UIDs")
    by_sequence: dict[str, list[_PhysicalNativeRecord]] = defaultdict(list)
    for item in records:
        if item.split != split:
            raise ContractValidationError("Foreign split entered production catalog")
        if item.sequence_capable != binding.sequence_capable:
            raise ContractValidationError("Physical sequence capability changed")
        if not binding.sequence_capable and (
            item.sequence_uid != item.scene_uid or item.chronological_index != 0
        ):
            raise ContractValidationError("Stateless row fabricated temporal identity")
        by_sequence[item.sequence_uid].append(item)
    ordered: list[_PhysicalNativeRecord] = []
    for sequence_uid in sorted(by_sequence):
        group = sorted(
            by_sequence[sequence_uid],
            key=lambda item: (item.chronological_index, item.scene_uid),
        )
        indices = tuple(item.chronological_index for item in group)
        if len(indices) != len(set(indices)) or any(
            right <= left for left, right in zip(indices, indices[1:])
        ):
            raise ContractValidationError(
                f"Native physical chronology is not strict: {sequence_uid}"
            )
        ordered.extend(group)
    return tuple(ordered)


def _owner_selected_physical_records(
    binding: ProductionComponentBinding,
    records: Sequence[_PhysicalNativeRecord],
    *,
    rank: int,
    world_size: int,
    owner_seed: int,
    required_local_samples: int,
    local_batch_size: int,
    allow_uneven_owner_partition: bool = False,
    selection_horizon_local_samples: int | None = None,
    balanced_bounded_owner_partition: bool = False,
) -> tuple[
    tuple[_PhysicalNativeRecord, ...],
    Mapping[str, tuple[_PhysicalNativeRecord, ...]],
]:
    population_groups: dict[str, list[_PhysicalNativeRecord]] = defaultdict(list)
    for record in records:
        population_groups[record.sequence_uid].append(record)
    balanced_assignments = (
        _balanced_stream_owner_assignments(
            {
                sequence_uid: len(group)
                for sequence_uid, group in population_groups.items()
            },
            world_size=world_size,
        )
        if balanced_bounded_owner_partition
        else None
    )
    groups: dict[str, list[_PhysicalNativeRecord]] = defaultdict(list)
    for sequence_uid, group in population_groups.items():
        if balanced_assignments is not None:
            owner = balanced_assignments[sequence_uid]
        else:
            key = PersistenceStreamKey(
                dataset_id=binding.dataset_id,
                product_id=binding.product,
                split=group[0].split,
                native_sequence_uid=sequence_uid,
                training_component_id=binding.component_id,
                observation_profile_id=binding.profile,
            )
            owner = stable_owner_rank(
                key, world_size=world_size, owner_seed=owner_seed
            )
        if owner == rank:
            groups[sequence_uid].extend(group)
    ordered_groups = {
        key: tuple(
            sorted(value, key=lambda item: (item.chronological_index, item.scene_uid))
        )
        for key, value in sorted(groups.items())
    }
    if not ordered_groups:
        if allow_uneven_owner_partition:
            return (), MappingProxyType(ordered_groups)
        raise ContractValidationError(
            f"{binding.component_id} has no owned train sequence on rank {rank}"
        )
    if len(ordered_groups) < local_batch_size and not allow_uneven_owner_partition:
        raise ContractValidationError(
            f"{binding.component_id} has {len(ordered_groups)} owned train sequences "
            f"on rank {rank}, fewer than local batch {local_batch_size}"
        )

    selection_horizon = (
        required_local_samples
        if selection_horizon_local_samples is None
        else selection_horizon_local_samples
    )
    if (
        isinstance(selection_horizon, bool)
        or not isinstance(selection_horizon, int)
        or selection_horizon < required_local_samples
    ):
        raise ContractValidationError(
            "Physical catalog selection horizon is smaller than the bounded request"
        )

    # Choose the deterministic owner-affine sequence set against the immutable
    # selection horizon, then decode only the requested prefix.  Production
    # resume uses the complete schedule as the selection horizon and the
    # current segment stop as the bounded request.  Extending a later segment
    # therefore cannot reorder an already-consumed component-local position,
    # while slow canonical row/tensor materialization stays segment-bounded.
    # Longer sequences are preferred; the exact UID is the stable tie breaker.
    # Ownership itself is unchanged and remains SHA-affine.
    preferred = sorted(
        ordered_groups,
        key=lambda key: (-len(ordered_groups[key]), key),
    )
    initial = min(local_batch_size, len(preferred))
    selected_keys = list(preferred[:initial])
    available = sum(len(ordered_groups[key]) for key in selected_keys)
    next_key = initial
    while available < selection_horizon and next_key < len(preferred):
        key = preferred[next_key]
        selected_keys.append(key)
        available += len(ordered_groups[key])
        next_key += 1
    if available < selection_horizon and not allow_uneven_owner_partition:
        raise ContractValidationError(
            f"{binding.component_id} owner partition cannot supply the bounded request"
        )
    target = min(required_local_samples, available)
    queue = deque(selected_keys)
    positions = {key: 0 for key in selected_keys}
    selected: list[_PhysicalNativeRecord] = []
    while queue and len(selected) < target:
        active_count = len(queue)
        for _ in range(active_count):
            if len(selected) >= target:
                break
            sequence_uid = queue.popleft()
            position = positions[sequence_uid]
            rows = ordered_groups[sequence_uid]
            selected.append(rows[position])
            positions[sequence_uid] += 1
            if positions[sequence_uid] < len(rows):
                queue.append(sequence_uid)
    if len(selected) != target:
        raise ContractValidationError(
            f"{binding.component_id} owner partition selection accounting differs"
        )
    return tuple(selected), MappingProxyType(ordered_groups)


def _evenly_spread_ordinals(population_size: int, count: int) -> tuple[int, ...]:
    """Return unique, endpoint-covering ordinals without touching RNG state."""

    if (
        isinstance(population_size, bool)
        or isinstance(count, bool)
        or population_size <= 0
        or count <= 0
        or count > population_size
    ):
        raise ContractValidationError("Visual-QA spread cardinality is invalid")
    if count == 1:
        return ((population_size - 1) // 2,)
    denominator = count - 1
    ordinals = tuple(
        (index * (population_size - 1) + denominator // 2) // denominator
        for index in range(count)
    )
    if (
        len(ordinals) != len(set(ordinals))
        or ordinals[0] != 0
        or ordinals[-1] != population_size - 1
    ):
        raise ContractValidationError("Visual-QA spread ordinal accounting differs")
    return ordinals


def _single_temporal_spread_ordinal(
    population_size: int,
    *,
    selected_sequence_ordinal: int,
    selected_sequence_count: int,
) -> int:
    """Vary a one-frame-per-sequence sample across normalized sequence time."""

    if population_size <= 0 or selected_sequence_count <= 0:
        raise ContractValidationError("Visual-QA temporal population is empty")
    if population_size == 1:
        return 0
    if selected_sequence_count == 1:
        return (population_size - 1) // 2
    denominator = selected_sequence_count - 1
    return (
        selected_sequence_ordinal * (population_size - 1) + denominator // 2
    ) // denominator


def _required_native_view_signature_ids(
    binding: ProductionComponentBinding,
    record: _PhysicalNativeRecord,
) -> tuple[str, ...]:
    """Return bounded, audited native-key camera edge signatures.

    These signatures are intentionally narrow.  A rule is added only when the
    release has an exact native selector whose camera layout/calibration route
    must appear in human QA.  Generic camera-layout signatures are derived
    from the selected canonical scenes after materialization instead of being
    guessed from filenames.
    """

    if (
        binding.dataset_id != "V2X-Real"
        or binding.profile == "i2i_multimodal"
    ):
        return ()
    raw_key = record.native_key
    if not isinstance(raw_key, tuple) or len(raw_key) != 3:
        raise ContractValidationError("V2X-Real visual-QA native key shape changed")
    split, scenario, frame = (str(value) for value in raw_key)
    if (
        split == TRAIN_SPLIT
        and scenario == _V2XREAL_ALIAS_SCENARIO
        and frame in _V2XREAL_ALIAS_FRAMES
    ):
        return (V2XREAL_ALIAS_VIEW_SIGNATURE_ID,)
    return ()


def _owner_visual_qa_physical_records(
    binding: ProductionComponentBinding,
    records: Sequence[_PhysicalNativeRecord],
    *,
    rank: int,
    world_size: int,
    owner_seed: int,
    required_local_samples: int,
    allow_uneven_owner_partition: bool = False,
) -> tuple[
    tuple[_PhysicalNativeRecord, ...],
    Mapping[str, tuple[_PhysicalNativeRecord, ...]],
    dict[str, object],
]:
    """Select bounded QA rows across sequences and native chronology.

    This deliberately differs from the persistence-training prefix selector:
    visual QA maximises independent sequence coverage and then spreads rows
    over each sequence's native temporal extent.  Ownership is still resolved
    before any canonical row is decoded.
    """

    groups: dict[str, list[_PhysicalNativeRecord]] = defaultdict(list)
    for record in records:
        key = PersistenceStreamKey(
            dataset_id=binding.dataset_id,
            product_id=binding.product,
            split=record.split,
            native_sequence_uid=record.sequence_uid,
            training_component_id=binding.component_id,
            observation_profile_id=binding.profile,
        )
        if stable_owner_rank(
            key, world_size=world_size, owner_seed=owner_seed
        ) == rank:
            groups[record.sequence_uid].append(record)
    ordered_groups = {
        key: tuple(
            sorted(value, key=lambda item: (item.chronological_index, item.scene_uid))
        )
        for key, value in sorted(groups.items())
    }
    if not ordered_groups:
        if allow_uneven_owner_partition:
            evidence = {
                "qa_selection_policy_id": VISUAL_QA_SELECTION_POLICY_ID,
                "qa_sequence_spread_policy": VISUAL_QA_SEQUENCE_SPREAD_POLICY,
                "qa_temporal_spread_policy": VISUAL_QA_TEMPORAL_SPREAD_POLICY,
                "qa_owner_population_sequence_count": 0,
                "qa_owner_population_native_row_count": 0,
                "qa_selected_distinct_sequence_count": 0,
                "qa_selected_sequence_population_ordinals": [],
                "qa_population_view_signatures": [],
                "qa_selected_native_view_signature_ids": [],
                "qa_uncovered_required_view_signature_ids": [],
                "qa_required_view_signature_coverage_complete": True,
                "qa_view_signature_population_completeness": (
                    "exact_required_native_key_signatures_only"
                ),
                "qa_selected_records": [],
                "qa_selected_record_canonical_sha256": _canonical_json_sha256([]),
            }
            return (), MappingProxyType(ordered_groups), evidence
        raise ContractValidationError(
            f"{binding.component_id} has no owned train sequence on rank {rank}"
        )

    available = sum(len(value) for value in ordered_groups.values())
    if available < required_local_samples and not allow_uneven_owner_partition:
        raise ContractValidationError(
            f"{binding.component_id} owner partition cannot supply the bounded request"
        )
    target = min(required_local_samples, available)
    population_keys = tuple(ordered_groups)
    selected_sequence_count = min(target, len(population_keys))
    sequence_population_ordinals = _evenly_spread_ordinals(
        len(population_keys), selected_sequence_count
    )
    selected_keys = list(
        population_keys[index] for index in sequence_population_ordinals
    )

    signature_candidates: dict[str, list[_PhysicalNativeRecord]] = defaultdict(list)
    for sequence in ordered_groups.values():
        for record in sequence:
            for signature_id in _required_native_view_signature_ids(binding, record):
                signature_candidates[signature_id].append(record)
    required_signature_records = {
        signature_id: tuple(
            sorted(
                candidates,
                key=lambda item: (
                    item.sequence_uid,
                    item.chronological_index,
                    item.scene_uid,
                ),
            )
        )[_evenly_spread_ordinals(len(candidates), 1)[0]]
        for signature_id, candidates in sorted(signature_candidates.items())
    }
    forced_records_by_sequence: dict[str, list[_PhysicalNativeRecord]] = defaultdict(list)
    for signature_id, record in required_signature_records.items():
        if record.sequence_uid not in selected_keys:
            required_keys = {
                item.sequence_uid for item in required_signature_records.values()
            }
            replaceable = [
                (index, key)
                for index, key in enumerate(selected_keys)
                if key not in required_keys
            ]
            if replaceable:
                required_population_ordinal = population_keys.index(record.sequence_uid)
                replacement_index, _ = min(
                    replaceable,
                    key=lambda item: (
                        abs(
                            population_keys.index(item[1])
                            - required_population_ordinal
                        ),
                        population_keys.index(item[1]),
                    ),
                )
                selected_keys[replacement_index] = record.sequence_uid
        if record.sequence_uid in selected_keys:
            forced_records_by_sequence[record.sequence_uid].append(record)
    selected_keys = sorted(set(selected_keys), key=population_keys.index)
    sequence_population_ordinals = tuple(
        population_keys.index(key) for key in selected_keys
    )

    allocations = {key: 1 for key in selected_keys}
    remaining = target - len(selected_keys)
    while remaining:
        progress = False
        for key in selected_keys:
            if remaining == 0:
                break
            if allocations[key] < len(ordered_groups[key]):
                allocations[key] += 1
                remaining -= 1
                progress = True
        if not progress:
            raise ContractValidationError(
                "Visual-QA physical allocation cannot satisfy bounded request"
            )

    selected: list[_PhysicalNativeRecord] = []
    evidence_records: list[dict[str, object]] = []
    for selected_sequence_ordinal, (
        sequence_population_ordinal,
        sequence_uid,
    ) in enumerate(zip(sequence_population_ordinals, selected_keys, strict=True)):
        sequence = ordered_groups[sequence_uid]
        allocation = allocations[sequence_uid]
        mandatory_ordinals = sorted(
            {
                sequence.index(record)
                for record in forced_records_by_sequence.get(sequence_uid, ())
            }
        )
        if mandatory_ordinals:
            within = mandatory_ordinals[:allocation]
            candidates = list(_evenly_spread_ordinals(len(sequence), allocation))
            candidates.extend(range(len(sequence)))
            for candidate in candidates:
                if len(within) == allocation:
                    break
                if candidate not in within:
                    within.append(candidate)
            within_ordinals = tuple(sorted(within))
        elif allocation == 1:
            within_ordinals = (
                _single_temporal_spread_ordinal(
                    len(sequence),
                    selected_sequence_ordinal=selected_sequence_ordinal,
                    selected_sequence_count=len(selected_keys),
                ),
            )
        else:
            within_ordinals = _evenly_spread_ordinals(len(sequence), allocation)
        for within_ordinal in within_ordinals:
            record = sequence[within_ordinal]
            selected.append(record)
            evidence_records.append(
                {
                    "scene_uid": record.scene_uid,
                    "sequence_uid": record.sequence_uid,
                    "chronological_index": record.chronological_index,
                    "sequence_population_ordinal": sequence_population_ordinal,
                    "sequence_population_count": len(population_keys),
                    "within_sequence_ordinal": within_ordinal,
                    "within_sequence_count": len(sequence),
                    "normalized_temporal_position": (
                        0.0
                        if len(sequence) == 1
                        else within_ordinal / (len(sequence) - 1)
                    ),
                    "native_view_signature_ids": list(
                        _required_native_view_signature_ids(binding, record)
                    ),
                }
            )
    if len(selected) != target or len({item.scene_uid for item in selected}) != target:
        raise ContractValidationError(
            "Visual-QA physical selection accounting differs"
        )
    selected_native_signatures = sorted(
        {
            signature_id
            for record in selected
            for signature_id in _required_native_view_signature_ids(binding, record)
        }
    )
    required_signature_ids = sorted(signature_candidates)
    uncovered_required_signatures = sorted(
        set(required_signature_ids) - set(selected_native_signatures)
    )
    population_signatures = [
        {
            "signature_id": signature_id,
            "required_for_visual_qa": True,
            "native_record_count": len(candidates),
            "native_sequence_count": len(
                {item.sequence_uid for item in candidates}
            ),
        }
        for signature_id, candidates in sorted(signature_candidates.items())
    ]
    evidence = {
        "qa_selection_policy_id": VISUAL_QA_SELECTION_POLICY_ID,
        "qa_sequence_spread_policy": VISUAL_QA_SEQUENCE_SPREAD_POLICY,
        "qa_temporal_spread_policy": VISUAL_QA_TEMPORAL_SPREAD_POLICY,
        "qa_owner_population_sequence_count": len(population_keys),
        "qa_owner_population_native_row_count": available,
        "qa_selected_distinct_sequence_count": len(selected_keys),
        "qa_selected_sequence_population_ordinals": list(
            sequence_population_ordinals
        ),
        "qa_population_view_signatures": population_signatures,
        "qa_selected_native_view_signature_ids": selected_native_signatures,
        "qa_uncovered_required_view_signature_ids": (
            uncovered_required_signatures
        ),
        "qa_required_view_signature_coverage_complete": (
            not uncovered_required_signatures
        ),
        "qa_view_signature_population_completeness": (
            "exact_required_native_key_signatures_only"
        ),
        "qa_selected_records": evidence_records,
        "qa_selected_record_canonical_sha256": _canonical_json_sha256(
            evidence_records
        ),
    }
    return tuple(selected), MappingProxyType(ordered_groups), evidence


def _physical_sample_uid(
    group: Sequence[_PhysicalNativeRecord],
    current: _PhysicalNativeRecord,
    *,
    config: ModelInputConfig,
) -> str:
    position = next(
        (index for index, item in enumerate(group) if item.scene_uid == current.scene_uid),
        -1,
    )
    if position < 0:
        raise ContractValidationError("Selected physical row is outside its sequence")
    history = group[max(0, position - config.cooperative_window.t_hist + 1) : position + 1]
    selected = (None,) * (config.cooperative_window.t_hist - len(history)) + tuple(
        SimpleNamespace(scene_uid=item.scene_uid) for item in history
    )
    return cooperative_sample_uid(
        selected,
        window_policy_id=config.cooperative_window.policy_id,
        preprocessing_policy_id=config.camera_preprocessing.policy_id,
        interface_version=config.interface_version,
    )


def _visual_qa_physical_view_configurations(
    local_refs: Sequence[DistributedSampleRef],
    local_rows: Mapping[str, object],
) -> list[dict[str, object]]:
    """Bind the exact selected agent roles and sensor views into QA evidence."""

    configurations: list[dict[str, object]] = []
    for ref in local_refs:
        window = local_rows[ref.sample_uid]
        scenes = getattr(window, "scenes", ())
        scene = scenes[-1] if scenes else None
        if scene is None:
            raise ContractValidationError("Visual-QA window has no current scene")
        agents: list[dict[str, object]] = []
        for agent in sorted(
            getattr(scene, "agents", ()), key=lambda item: str(item.agent_id)
        ):
            camera_sensors = sorted(
                (
                    sensor
                    for sensor in agent.sensors
                    if getattr(sensor.modality, "value", sensor.modality)
                    == "camera"
                ),
                key=lambda sensor: (
                    str(sensor.sensor_id),
                    str(getattr(sensor, "observation_id", "")),
                ),
            )
            cameras: list[dict[str, object]] = []
            for sensor in camera_sensors:
                calibration = getattr(sensor, "extrinsic_sensor_to_agent", None)
                descriptor = getattr(sensor, "descriptor", None)
                metadata_mask = dict(
                    getattr(descriptor, "metadata_mask", {}) or {}
                )
                provenance_source_ids = sorted(
                    str(getattr(item, "source_id", ""))
                    for item in getattr(sensor, "provenance", ())
                    if getattr(item, "source_id", None)
                )
                cameras.append(
                    {
                        "sensor_id": str(sensor.sensor_id),
                        "frame_id": str(getattr(sensor, "frame_id", "")),
                        "intrinsic_sha256": (
                            _canonical_json_sha256(sensor.intrinsic)
                            if getattr(sensor, "intrinsic", None) is not None
                            else None
                        ),
                        "calibration_source_frame": (
                            str(calibration.source_frame)
                            if calibration is not None
                            else None
                        ),
                        "calibration_target_frame": (
                            str(calibration.target_frame)
                            if calibration is not None
                            else None
                        ),
                        "calibration_transform_sha256": (
                            _canonical_json_sha256(calibration.transform_4x4)
                            if calibration is not None
                            else None
                        ),
                        "calibration_method": (
                            str(calibration.calibration_method)
                            if calibration is not None
                            and calibration.calibration_method is not None
                            else None
                        ),
                        "calibration_source_id": (
                            str(calibration.source_reference.source_id)
                            if calibration is not None
                            else None
                        ),
                        "provenance_source_ids": provenance_source_ids,
                        "camera_alias_applied": bool(
                            metadata_mask.get(
                                "explicit_camera_key_alias_applied", False
                            )
                        ),
                    }
                )
            lidar_ids = sorted(
                str(sensor.sensor_id)
                for sensor in agent.sensors
                if getattr(sensor.modality, "value", sensor.modality) == "lidar"
            )
            agents.append(
                {
                    "agent_id": str(agent.agent_id),
                    "role": str(getattr(agent.role, "value", agent.role)),
                    "camera_views": cameras,
                    "camera_sensor_ids": [
                        str(item["sensor_id"]) for item in cameras
                    ],
                    "lidar_sensor_ids": lidar_ids,
                }
            )
        signature_payload = [
            {
                "role": item["role"],
                "camera_views": item["camera_views"],
                "lidar_sensor_count": len(item["lidar_sensor_ids"]),
            }
            for item in agents
        ]
        configurations.append(
            {
                "scene_uid": str(scene.scene_uid),
                "sequence_uid": ref.sequence_uid,
                "receiver_id": str(scene.receiver_id),
                "cooperation_mode": str(
                    getattr(scene.cooperation_mode, "value", scene.cooperation_mode)
                ),
                "agents": agents,
                "camera_view_count": sum(
                    len(item["camera_views"]) for item in agents
                ),
                "loaded_view_signature_sha256": _canonical_json_sha256(
                    signature_payload
                ),
            }
        )
    return configurations


def _reject_hidden_or_unreleased(scene: object, *, label: str) -> None:
    availability = getattr(scene, "ground_truth_availability", None)
    if availability is None:
        raise ContractValidationError(f"{label} lacks target-availability provenance")
    hidden = {GroundTruthState.HIDDEN, GroundTruthState.UNRELEASED}
    if any(getattr(item, "state", None) in hidden for item in availability):
        raise ContractValidationError(
            f"Hidden/unreleased target entered {label} materialization"
        )


def _load_physical_catalog(
    validated: ValidatedMixtureComponent,
    records: Sequence[_PhysicalNativeRecord],
    loader: Callable[[object], object],
    *,
    rank: int,
    world_size: int,
    owner_seed: int,
    required_local_samples: int,
    local_batch_size: int,
    allow_uneven_owner_partition: bool = False,
    interface_version: str = MODEL_INPUT_VERSION,
    visual_qa_selection: bool = False,
    split: str = TRAIN_SPLIT,
    selection_horizon_local_samples: int | None = None,
    balanced_bounded_owner_partition: bool = False,
) -> PreparedProductionCatalog:
    binding = validated.binding
    if not records or any(record.split != split for record in records):
        raise ContractValidationError("Physical materialization split differs")
    visual_qa_evidence: dict[str, object] | None = None
    if visual_qa_selection:
        selected, owned_groups, visual_qa_evidence = (
            _owner_visual_qa_physical_records(
                binding,
                records,
                rank=rank,
                world_size=world_size,
                owner_seed=owner_seed,
                required_local_samples=required_local_samples,
                allow_uneven_owner_partition=allow_uneven_owner_partition,
            )
        )
    else:
        selected, owned_groups = _owner_selected_physical_records(
            binding,
            records,
            rank=rank,
            world_size=world_size,
            owner_seed=owner_seed,
            required_local_samples=required_local_samples,
            local_batch_size=local_batch_size,
            allow_uneven_owner_partition=allow_uneven_owner_partition,
            selection_horizon_local_samples=selection_horizon_local_samples,
            balanced_bounded_owner_partition=(
                balanced_bounded_owner_partition
            ),
        )
    config = ModelInputConfig(interface_version=interface_version)
    context_by_uid: dict[str, _PhysicalNativeRecord] = {}
    for current in selected:
        group = owned_groups[current.sequence_uid]
        position = next(
            index for index, item in enumerate(group) if item.scene_uid == current.scene_uid
        )
        for item in group[
            max(0, position - config.cooperative_window.t_hist + 1) : position + 1
        ]:
            context_by_uid[item.scene_uid] = item
    loaded = {uid: loader(record.native_key) for uid, record in context_by_uid.items()}
    for uid, scene in loaded.items():
        record = context_by_uid[uid]
        _reject_hidden_or_unreleased(scene, label="physical")
        if (
            getattr(scene, "scene_uid", None) != uid
            or getattr(scene, "split", None) != split
            or (
                binding.sequence_capable
                and getattr(scene, "sequence_uid", None) != record.sequence_uid
            )
            or (
                not binding.sequence_capable
                and getattr(scene, "sequence_uid", None) is not None
            )
        ):
            raise ContractValidationError("Loaded physical row differs from native catalog")
    window_arguments: dict[str, object] = {"policy": config.cooperative_window}
    if config.interface_version != MODEL_INPUT_VERSION:
        window_arguments["interface_version"] = config.interface_version
    windows = build_cooperative_windows(tuple(loaded.values()), **window_arguments)
    by_current = {
        window.scenes[-1].scene_uid: window
        for window in windows
        if window.scenes[-1] is not None
    }
    local_refs: list[DistributedSampleRef] = []
    local_rows: dict[str, object] = {}
    for record in selected:
        try:
            window = by_current[record.scene_uid]
        except KeyError as error:
            raise ContractValidationError(
                "Post-overlay selected physical row was not sampleable"
            ) from error
        if config.interface_version == MODEL_INPUT_VERSION_V1_1_0:
            expected_uid = cooperative_sample_uid(
                window.scenes,
                window_policy_id=config.cooperative_window.policy_id,
                preprocessing_policy_id=config.camera_preprocessing.policy_id,
                interface_version=config.interface_version,
            )
        else:
            expected_uid = _physical_sample_uid(
                owned_groups[record.sequence_uid], record, config=config
            )
        if window.sample_uid != expected_uid:
            raise ContractValidationError("Production physical sample identity changed")
        ref = DistributedSampleRef(
            component_id=binding.component_id,
            root_type=binding.root_type,
            dataset_id=binding.dataset_id,
            product_id=binding.product,
            observation_profile_id=binding.profile,
            split=split,
            sequence_uid=record.sequence_uid,
            sample_uid=window.sample_uid,
            chronological_index=record.chronological_index,
        )
        if ref.sample_uid in local_rows:
            raise ContractValidationError("Physical production windows are duplicated")
        local_refs.append(ref)
        local_rows[ref.sample_uid] = window
    preparation = _preparation(
        validated,
        local_refs,
        enumerated_count=len(records),
        loaded_count=len(loaded),
        catalog_scheme=COOPERATIVE_CATALOG_SCHEME,
        stateless=not binding.sequence_capable,
        requested_local_sample_cap=required_local_samples,
        local_batch_size=local_batch_size,
        allow_uneven_owner_partition=allow_uneven_owner_partition,
        reset_candidate_count=len(
            {item.persistence_stream_key for item in local_refs}
        ),
        continue_candidate_count=(
            len(local_refs)
            - len({item.persistence_stream_key for item in local_refs})
            if binding.sequence_capable
            else 0
        ),
        real_history_at_least_two_count=(
            sum(
                next(
                    index
                    for index, item in enumerate(owned_groups[record.sequence_uid])
                    if item.scene_uid == record.scene_uid
                )
                > 0
                for record in selected
            )
            if binding.sequence_capable
            else 0
        ),
        owner_sequence_uids=tuple(owned_groups),
        owner_native_row_count=sum(len(value) for value in owned_groups.values()),
        split=split,
    )
    if selection_horizon_local_samples is not None:
        preparation.update(
            {
                "selection_horizon_local_sample_cap": (
                    selection_horizon_local_samples
                ),
                "materialized_prefix_is_selection_horizon_stable": True,
                "selection_scheme": (
                    "owner_affine_full_horizon_keyset_bounded_prefix_"
                    "round_robin_v1"
                ),
            }
        )
    if balanced_bounded_owner_partition:
        preparation.update(
            {
                "owner_partition_policy": (
                    BOUNDED_BALANCED_OWNER_PARTITION_POLICY_ID
                ),
                "selection_scheme": (
                    "bounded_balanced_whole_persistence_stream_"
                    "full_horizon_prefix_round_robin_v1"
                ),
                "bounded_balanced_owner_partition": True,
                "bounded_balanced_owner_load_basis": "selected_native_rows",
                "bounded_balanced_owner_world_size": world_size,
                "cross_rank_sequence_migration_used": False,
            }
        )
    if visual_qa_evidence is not None:
        preparation.update(visual_qa_evidence)
        preparation["selection_scheme"] = VISUAL_QA_SELECTION_POLICY_ID
        view_configurations = _visual_qa_physical_view_configurations(
            local_refs, local_rows
        )
        preparation["qa_selected_view_configurations"] = view_configurations
        preparation["qa_selected_view_configuration_canonical_sha256"] = (
            _canonical_json_sha256(view_configurations)
        )
        loaded_view_signatures = sorted(
            {
                str(item["loaded_view_signature_sha256"])
                for item in view_configurations
            }
        )
        preparation["qa_selected_loaded_view_signature_sha256s"] = (
            loaded_view_signatures
        )
        selected_records = list(preparation["qa_selected_records"])
        normalized_positions = [
            float(item["normalized_temporal_position"])
            for item in selected_records
        ]
        population_view_signatures = list(
            preparation["qa_population_view_signatures"]
        )
        selected_native_view_signatures = list(
            preparation["qa_selected_native_view_signature_ids"]
        )
        uncovered = list(
            preparation["qa_uncovered_required_view_signature_ids"]
        )
        preparation["qa_population_vs_selected_coverage"] = {
            "owner_population_sequence_count": preparation[
                "qa_owner_population_sequence_count"
            ],
            "selected_distinct_sequence_count": preparation[
                "qa_selected_distinct_sequence_count"
            ],
            "owner_population_native_row_count": preparation[
                "qa_owner_population_native_row_count"
            ],
            "selected_native_row_count": len(local_refs),
            "selected_normalized_temporal_position_min": (
                min(normalized_positions) if normalized_positions else None
            ),
            "selected_normalized_temporal_position_max": (
                max(normalized_positions) if normalized_positions else None
            ),
            "known_required_population_view_signature_count": len(
                population_view_signatures
            ),
            "selected_required_native_view_signature_count": len(
                selected_native_view_signatures
            ),
            "uncovered_required_view_signature_ids": uncovered,
            "selected_loaded_view_signature_count": len(loaded_view_signatures),
            "population_loaded_view_signature_count": None,
            "population_loaded_view_signature_disposition": (
                "not_decoded_for_bounded_read_only_qa; exact required native-key "
                "edge signatures are enumerated separately"
            ),
        }
    return PreparedProductionCatalog(
        component_id=binding.component_id,
        root_type=binding.root_type,
        local_refs=tuple(local_refs),
        local_rows=MappingProxyType(local_rows),
        preparation=MappingProxyType(preparation),
        collision_inventory=ComponentPersistenceInventory(
            component_id=binding.component_id,
            dataset_id=binding.dataset_id,
            product_id=binding.product,
            observation_profile_id=binding.profile,
            split=split,
            sequence_capable=binding.sequence_capable,
            native_sequence_uids=tuple(
                sorted({record.sequence_uid for record in records})
            ),
        ),
    )


def _tfd_adapter(
    dataset_root: Path,
    *,
    enforce_release_population: bool = True,
) -> V2XSeqTFDAdapter:
    root = (
        dataset_root
        / "V2X-Seq/Trajectory-Forecasting-Dataset/Full Dataset (train & val)/V2X-Seq-TFD"
    )
    integrity = _ROOT / "metadata/integrity_overrides"
    return V2XSeqTFDAdapter(
        TFDAdapterConfig(
            dataset_root=root,
            dataset_root_identity="aurora:v2x-seq-tfd:official-release",
            enforce_release_population=enforce_release_population,
            overlays=OverlayBundle.from_paths(
                (
                    integrity / "v2x_seq_integrity_v1.json",
                    integrity
                    / "v2x_seq_tfd_duplicate_state_identity_collisions_v1.json",
                ),
                provenance_root=_ROOT,
            ),
        )
    )


def _tfd_integrity_disposition_keys(
    adapter: object,
    *,
    product: TrajectoryProduct,
    split: str,
) -> tuple[tuple[TrajectoryProduct, str, str], ...]:
    """Resolve only the adapter-authenticated, frozen exclusion population."""

    raw = getattr(adapter, "integrity_dispositioned_scene_keys", ())
    values = raw() if callable(raw) else raw
    if not isinstance(values, (tuple, list, frozenset, set)):
        raise ContractValidationError(
            "TFD integrity-disposition catalog has an invalid representation"
        )
    selected: list[tuple[TrajectoryProduct, str, str]] = []
    observed: set[tuple[TrajectoryProduct, str, str]] = set()
    for key in values:
        if (
            not isinstance(key, tuple)
            or len(key) != 3
            or not isinstance(key[0], TrajectoryProduct)
            or key[1] not in {"train", "val"}
            or not isinstance(key[2], str)
            or not key[2]
        ):
            raise ContractValidationError(
                "TFD integrity-disposition catalog contains an invalid key"
            )
        if key in observed:
            raise ContractValidationError(
                "TFD integrity-disposition catalog contains duplicate keys"
            )
        observed.add(key)
        if key[0] is product and key[1] == split:
            selected.append(key)
    return tuple(sorted(selected, key=lambda item: item[2]))


def tfd_integrity_catalog_census(dataset_root: str | Path) -> dict[str, object]:
    """Authenticate the complete TFD catalog/exclusion boundary without decoding rows."""

    if file_sha256(TFD_DUPLICATE_IDENTITY_OVERLAY_PATH) != (
        TFD_DUPLICATE_IDENTITY_OVERLAY_SHA256
    ):
        raise ContractValidationError(
            "TFD duplicate-state-identity overlay bytes changed"
        )
    adapter = _tfd_adapter(Path(dataset_root).resolve())
    declared = adapter.integrity_dispositioned_scene_keys
    if len(declared) != 55 or len(set(declared)) != 55:
        raise ContractValidationError(
            "TFD integrity-disposition population must contain exactly 55 unique scenes"
        )
    profiles: list[dict[str, object]] = []
    train_exclusions = 0
    validation_exclusions = 0
    for product in TrajectoryProduct:
        for split in ("train", "val"):
            exclusions = _tfd_integrity_disposition_keys(
                adapter, product=product, split=split
            )
            canonical = tuple(
                adapter.iter_scene_keys(products=(product,), splits=(split,))
            )
            expected_raw = EXPECTED_MANIFEST_COUNTS[(product, split)]
            expected_canonical = expected_raw - len(exclusions)
            if (
                len(canonical) != expected_canonical
                or len(canonical) != len(set(canonical))
                or any(key in set(exclusions) for key in canonical)
            ):
                raise ContractValidationError(
                    "TFD post-integrity catalog does not reconcile with the published "
                    f"population for {product.value}/{split}"
                )
            if split == "train":
                train_exclusions += len(exclusions)
            else:
                validation_exclusions += len(exclusions)
            canonical_ids = [key[2] for key in canonical]
            excluded_ids = [key[2] for key in exclusions]
            profiles.append(
                {
                    "product": product.value,
                    "split": split,
                    "published_manifest_count": expected_raw,
                    "integrity_dispositioned_count": len(exclusions),
                    "canonical_scene_count": len(canonical),
                    "canonical_scene_ids_sha256": _canonical_json_sha256(
                        canonical_ids
                    ),
                    "integrity_dispositioned_scene_ids": excluded_ids,
                    "integrity_dispositioned_scene_ids_sha256": (
                        _canonical_json_sha256(excluded_ids)
                    ),
                }
            )
    if train_exclusions != 41 or validation_exclusions != 14:
        raise ContractValidationError(
            "TFD train/validation integrity-disposition counts changed"
        )
    result: dict[str, object] = {
        "schema_version": "geoproof.m2fa.tfd_integrity_catalog_census.v1",
        "outcome": "pass",
        "catalog_scheme": TRAJECTORY_CATALOG_SCHEME,
        "overlay_id": TFD_DUPLICATE_IDENTITY_OVERLAY_ID,
        "overlay_raw_sha256": TFD_DUPLICATE_IDENTITY_OVERLAY_SHA256,
        "profiles": profiles,
        "profile_count": len(profiles),
        "integrity_dispositioned_train_count": train_exclusions,
        "integrity_dispositioned_validation_count": validation_exclusions,
        "integrity_dispositioned_total_count": len(declared),
        "frozen_training_schedule_reachable_exclusion_count": train_exclusions,
        "exclusion_applied_before_owner_assignment": True,
        "unexpected_integrity_failure_policy": "fail_closed",
        "row_payloads_decoded": False,
        "raw_dataset_mutated": False,
    }
    result["report_sha256"] = _canonical_json_sha256(result)
    return result


def _trajectory_training_pairs(scene: object) -> tuple[tuple[object, object], ...]:
    full_windows = build_trajectory_windows((scene,), policy=TFD_TRAINING_POLICY)
    if not full_windows:
        raise ContractValidationError("TFD scene cannot supply history-two/future-one")
    pairs: list[tuple[object, object]] = []
    for full in full_windows:
        history = history_only_trajectory_window(full, policy=TFD_TRAINING_POLICY)
        if len(full.future_indices) != 1:
            raise ContractValidationError("TFD production forecast target is not one step")
        future = replace(
            full,
            selected_timestamp_indices=full.future_indices,
            history_indices=full.future_indices,
            future_indices=(),
            sample_uid=trajectory_sample_uid(
                scene, full.future_indices, window_policy_id=full.policy_id
            ),
        )
        pairs.append((history, future))
    history_uids = tuple(item[0].sample_uid for item in pairs)
    if len(history_uids) != len(set(history_uids)):
        raise ContractValidationError("TFD production forecast anchors are duplicated")
    return tuple(pairs)


def _trajectory_training_pair(scene: object) -> tuple[object, object]:
    """Backward-compatible first-anchor helper for focused callers."""

    return _trajectory_training_pairs(scene)[0]


def _load_trajectory_catalog(
    validated: ValidatedMixtureComponent,
    adapter: object,
    *,
    rank: int,
    world_size: int,
    owner_seed: int,
    required_local_samples: int,
    local_batch_size: int,
    allow_uneven_owner_partition: bool = False,
    split: str = TRAIN_SPLIT,
    selection_horizon_local_samples: int | None = None,
    native_key_allowlist_signatures: frozenset[str] | None = None,
    balanced_bounded_owner_partition: bool = False,
) -> PreparedProductionCatalog:
    binding = validated.binding
    product = binding.trajectory_product
    assert product is not None
    requested_split = split
    advertised_keys = tuple(
        adapter.iter_scene_keys(products=(product,), splits=(requested_split,))
    )
    integrity_dispositions = _tfd_integrity_disposition_keys(
        adapter, product=product, split=requested_split
    )
    integrity_disposition_set = set(integrity_dispositions)
    keys = tuple(
        key for key in advertised_keys if key not in integrity_disposition_set
    )
    keys = _filter_trajectory_native_keys(keys, native_key_allowlist_signatures)
    if not keys:
        raise ContractValidationError(f"TFD product population is empty: {product.value}")
    seen: set[str] = set()
    candidates: list[tuple[TrajectoryProduct, str, str]] = []
    for raw_product, row_split, scene_id in keys:
        if raw_product is not product or row_split != requested_split:
            raise ContractValidationError("TFD adapter returned a foreign product/split")
        sequence_uid = f"V2X-Seq-TFD:{product.value}:{row_split}:{scene_id}"
        if sequence_uid in seen:
            raise ContractValidationError("TFD native scene catalog is duplicated")
        seen.add(sequence_uid)
        candidates.append((raw_product, row_split, scene_id))
    balanced_assignments = (
        _balanced_stream_owner_assignments(
            {
                f"V2X-Seq-TFD:{product.value}:{row_split}:{scene_id}": 1
                for _, row_split, scene_id in candidates
            },
            world_size=world_size,
        )
        if balanced_bounded_owner_partition
        else None
    )
    owned: list[tuple[TrajectoryProduct, str, str]] = []
    for raw_product, row_split, scene_id in candidates:
        sequence_uid = f"V2X-Seq-TFD:{product.value}:{row_split}:{scene_id}"
        owner = (
            balanced_assignments[sequence_uid]
            if balanced_assignments is not None
            else stable_owner_rank(
                PersistenceStreamKey(
                    dataset_id=binding.dataset_id,
                    product_id=binding.product,
                    split=row_split,
                    native_sequence_uid=sequence_uid,
                    training_component_id=binding.component_id,
                    observation_profile_id=binding.profile,
                ),
                world_size=world_size,
                owner_seed=owner_seed,
            )
        )
        if owner == rank:
            owned.append((raw_product, row_split, scene_id))
    owned.sort(
        key=lambda item: f"V2X-Seq-TFD:{product.value}:{item[1]}:{item[2]}"
    )
    if not owned and not allow_uneven_owner_partition:
        raise ContractValidationError(
            f"{binding.component_id} owner partition has no {requested_split} sequence"
        )

    selection_horizon = (
        required_local_samples
        if selection_horizon_local_samples is None
        else selection_horizon_local_samples
    )
    if (
        isinstance(selection_horizon, bool)
        or not isinstance(selection_horizon, int)
        or selection_horizon < required_local_samples
    ):
        raise ContractValidationError(
            "Trajectory catalog selection horizon is smaller than the bounded request"
        )

    # Load the smallest deterministic owner-local scene set capable of the
    # immutable selection horizon, but retain only the bounded execution
    # prefix below.  Each loaded scene contributes all successive native
    # history-two/future-one anchors, which permits RESET followed by CONTINUE
    # without migrating or duplicating the scene across ranks.
    loaded_pairs: dict[
        str,
        tuple[tuple[object, object], ...],
    ] = {}
    loaded_scenes: dict[str, object] = {}
    initial = min(local_batch_size, len(owned))
    next_owned = 0

    def load_one(raw_product: TrajectoryProduct, row_split: str, scene_id: str) -> None:
        sequence_uid = f"V2X-Seq-TFD:{product.value}:{row_split}:{scene_id}"
        scene = adapter.load_scene(
            product=raw_product, split=row_split, scene_id=scene_id
        )
        _reject_hidden_or_unreleased(scene, label="trajectory")
        if (
            scene.trajectory_scene_uid != sequence_uid
            or scene.split != requested_split
            or scene.product is not product
        ):
            raise ContractValidationError("Loaded TFD row differs from native catalog")
        loaded_scenes[sequence_uid] = scene
        loaded_pairs[sequence_uid] = _trajectory_training_pairs(scene)

    while next_owned < initial:
        load_one(*owned[next_owned])
        next_owned += 1
    available = sum(len(value) for value in loaded_pairs.values())
    while available < selection_horizon and next_owned < len(owned):
        load_one(*owned[next_owned])
        next_owned += 1
        available = sum(len(value) for value in loaded_pairs.values())
    if available < selection_horizon and not allow_uneven_owner_partition:
        raise ContractValidationError(
            f"{binding.component_id} owner partition cannot supply the bounded request"
        )
    target = min(required_local_samples, available)
    selection_target = min(selection_horizon, available)

    preferred = sorted(
        loaded_pairs,
        key=lambda key: (-len(loaded_pairs[key]), key),
    )
    selected_keys = list(preferred[: min(local_batch_size, len(preferred))])
    selected_available = sum(len(loaded_pairs[key]) for key in selected_keys)
    next_key = len(selected_keys)
    while selected_available < selection_target and next_key < len(preferred):
        key = preferred[next_key]
        selected_keys.append(key)
        selected_available += len(loaded_pairs[key])
        next_key += 1
    queue = deque(selected_keys)
    positions = {key: 0 for key in selected_keys}
    selected_pairs: list[tuple[str, object, object]] = []
    while queue and len(selected_pairs) < target:
        active_count = len(queue)
        for _ in range(active_count):
            if len(selected_pairs) >= target:
                break
            sequence_uid = queue.popleft()
            position = positions[sequence_uid]
            history, future = loaded_pairs[sequence_uid][position]
            selected_pairs.append((sequence_uid, history, future))
            positions[sequence_uid] += 1
            if positions[sequence_uid] < len(loaded_pairs[sequence_uid]):
                queue.append(sequence_uid)
    if len(selected_pairs) != target:
        raise ContractValidationError("TFD bounded selection accounting differs")

    local_refs: list[DistributedSampleRef] = []
    local_rows: dict[str, object] = {}
    for expected_sequence, history, future in selected_pairs:
        ref = DistributedSampleRef(
            component_id=binding.component_id,
            root_type=binding.root_type,
            dataset_id=binding.dataset_id,
            product_id=binding.product,
            observation_profile_id=binding.profile,
            split=requested_split,
            sequence_uid=expected_sequence,
            sample_uid=history.sample_uid,
            chronological_index=int(history.selected_timestamp_indices[-1]),
        )
        if ref.sample_uid in local_rows:
            raise ContractValidationError("TFD production windows are duplicated")
        local_refs.append(ref)
        local_rows[ref.sample_uid] = (history, future)
    preparation = _preparation(
        validated,
        local_refs,
        enumerated_count=len(keys),
        loaded_count=len(loaded_scenes),
        catalog_scheme=TRAJECTORY_CATALOG_SCHEME,
        stateless=False,
        requested_local_sample_cap=required_local_samples,
        local_batch_size=local_batch_size,
        allow_uneven_owner_partition=allow_uneven_owner_partition,
        reset_candidate_count=len(
            {item.persistence_stream_key for item in local_refs}
        ),
        continue_candidate_count=(
            len(local_refs)
            - len({item.persistence_stream_key for item in local_refs})
        ),
        real_history_at_least_two_count=len(local_refs),
        owner_sequence_uids=tuple(
            f"V2X-Seq-TFD:{product.value}:{row_split}:{scene_id}"
            for _, row_split, scene_id in owned
        ),
        owner_native_row_count=len(owned),
        split=requested_split,
    )
    if selection_horizon_local_samples is not None:
        preparation.update(
            {
                "selection_horizon_local_sample_cap": (
                    selection_horizon_local_samples
                ),
                "materialized_prefix_is_selection_horizon_stable": True,
                "selection_scheme": (
                    "owner_affine_full_horizon_keyset_bounded_prefix_"
                    "round_robin_v1"
                ),
            }
        )
    if balanced_bounded_owner_partition:
        preparation.update(
            {
                "owner_partition_policy": (
                    BOUNDED_BALANCED_OWNER_PARTITION_POLICY_ID
                ),
                "selection_scheme": (
                    "bounded_balanced_whole_persistence_stream_"
                    "full_horizon_prefix_round_robin_v1"
                ),
                "bounded_balanced_owner_partition": True,
                "bounded_balanced_owner_load_basis": "selected_native_scenes",
                "bounded_balanced_owner_world_size": world_size,
                "cross_rank_sequence_migration_used": False,
            }
        )
    preparation["trajectory_product"] = product.value
    preparation["trajectory_window_policy_id"] = TFD_TRAINING_POLICY.policy_id
    preparation["history_steps"] = TFD_TRAINING_POLICY.history_steps
    preparation["future_steps"] = TFD_TRAINING_POLICY.future_steps
    preparation["pre_integrity_native_scene_count"] = (
        len(keys) + len(integrity_dispositions)
    )
    preparation["integrity_disposition_policy_id"] = (
        TFD_DUPLICATE_IDENTITY_OVERLAY_ID
    )
    preparation["integrity_disposition_overlay_raw_sha256"] = (
        TFD_DUPLICATE_IDENTITY_OVERLAY_SHA256
    )
    preparation["integrity_dispositioned_native_scene_count"] = len(
        integrity_dispositions
    )
    preparation["integrity_dispositioned_native_scene_uid_canonical_sha256"] = (
        _canonical_json_sha256(
            [
                f"V2X-Seq-TFD:{raw_product.value}:{row_split}:{scene_id}"
                for raw_product, row_split, scene_id in integrity_dispositions
            ]
        )
    )
    preparation["integrity_exclusion_applied_before_owner_assignment"] = True
    preparation["unexpected_integrity_failure_policy"] = "fail_closed"
    return PreparedProductionCatalog(
        component_id=binding.component_id,
        root_type=binding.root_type,
        local_refs=tuple(local_refs),
        local_rows=MappingProxyType(local_rows),
        preparation=MappingProxyType(preparation),
        collision_inventory=ComponentPersistenceInventory(
            component_id=binding.component_id,
            dataset_id=binding.dataset_id,
            product_id=binding.product,
            observation_profile_id=binding.profile,
            split=requested_split,
            sequence_capable=binding.sequence_capable,
            native_sequence_uids=tuple(sorted(seen)),
        ),
    )


def _load_trajectory_visual_qa_catalog(
    validated: ValidatedMixtureComponent,
    adapter: object,
    *,
    rank: int,
    world_size: int,
    owner_seed: int,
    required_local_samples: int,
    local_batch_size: int,
    allow_uneven_owner_partition: bool = False,
) -> PreparedProductionCatalog:
    """Materialize time-stratified TFD rows exclusively for read-only QA."""

    binding = validated.binding
    product = binding.trajectory_product
    assert product is not None
    advertised_keys = tuple(
        adapter.iter_scene_keys(products=(product,), splits=(TRAIN_SPLIT,))
    )
    integrity_dispositions = _tfd_integrity_disposition_keys(
        adapter, product=product, split=TRAIN_SPLIT
    )
    integrity_disposition_set = set(integrity_dispositions)
    keys = tuple(
        key for key in advertised_keys if key not in integrity_disposition_set
    )
    if not keys:
        raise ContractValidationError(f"TFD product population is empty: {product.value}")
    seen: set[str] = set()
    owned: list[tuple[TrajectoryProduct, str, str]] = []
    for raw_product, split, scene_id in keys:
        if raw_product is not product or split != TRAIN_SPLIT:
            raise ContractValidationError("TFD adapter returned a foreign product/split")
        sequence_uid = f"V2X-Seq-TFD:{product.value}:{split}:{scene_id}"
        if sequence_uid in seen:
            raise ContractValidationError("TFD native scene catalog is duplicated")
        seen.add(sequence_uid)
        if stable_owner_rank(
            PersistenceStreamKey(
                dataset_id=binding.dataset_id,
                product_id=binding.product,
                split=split,
                native_sequence_uid=sequence_uid,
                training_component_id=binding.component_id,
                observation_profile_id=binding.profile,
            ),
            world_size=world_size,
            owner_seed=owner_seed,
        ) == rank:
            owned.append((raw_product, split, scene_id))
    owned.sort(
        key=lambda item: f"V2X-Seq-TFD:{product.value}:{item[1]}:{item[2]}"
    )
    if not owned:
        if not allow_uneven_owner_partition:
            raise ContractValidationError(
                f"{binding.component_id} owner partition has no train sequence"
            )
        preparation = _preparation(
            validated,
            (),
            enumerated_count=len(keys),
            loaded_count=0,
            catalog_scheme=TRAJECTORY_CATALOG_SCHEME,
            stateless=False,
            requested_local_sample_cap=required_local_samples,
            local_batch_size=local_batch_size,
            allow_uneven_owner_partition=True,
            reset_candidate_count=0,
            continue_candidate_count=0,
            real_history_at_least_two_count=0,
            owner_sequence_uids=(),
            owner_native_row_count=0,
        )
        preparation.update(
            {
                "selection_scheme": VISUAL_QA_SELECTION_POLICY_ID,
                "materialization_purpose": "read_only_visual_qa",
                "sample_identity_interface_version": MODEL_INPUT_VERSION,
                "training_eligible": False,
                "qa_selection_policy_id": VISUAL_QA_SELECTION_POLICY_ID,
                "qa_sequence_spread_policy": VISUAL_QA_SEQUENCE_SPREAD_POLICY,
                "qa_temporal_spread_policy": VISUAL_QA_TEMPORAL_SPREAD_POLICY,
                "qa_owner_population_sequence_count": 0,
                "qa_owner_population_native_row_count": 0,
                "qa_selected_records": [],
                "qa_selected_record_canonical_sha256": _canonical_json_sha256([]),
                "qa_population_vs_selected_coverage": {
                    "owner_population_sequence_count": 0,
                    "selected_distinct_sequence_count": 0,
                    "owner_population_native_scene_count": 0,
                    "selected_forecast_anchor_count": 0,
                    "population_forecast_anchor_count": None,
                    "population_forecast_anchor_count_disposition": (
                        "not_decoded_for_bounded_read_only_qa"
                    ),
                    "selected_normalized_temporal_position_min": None,
                    "selected_normalized_temporal_position_max": None,
                    "population_view_signature_count": 0,
                    "selected_view_signature_count": 0,
                },
            }
        )
        return PreparedProductionCatalog(
            component_id=binding.component_id,
            root_type=binding.root_type,
            local_refs=(),
            local_rows=MappingProxyType({}),
            preparation=MappingProxyType(preparation),
            collision_inventory=ComponentPersistenceInventory(
                component_id=binding.component_id,
                dataset_id=binding.dataset_id,
                product_id=binding.product,
                observation_profile_id=binding.profile,
                split=TRAIN_SPLIT,
                sequence_capable=True,
                native_sequence_uids=tuple(sorted(seen)),
            ),
        )

    selected_scene_count = min(required_local_samples, len(owned))
    scene_population_ordinals = _evenly_spread_ordinals(
        len(owned), selected_scene_count
    )
    selected_native = tuple(owned[index] for index in scene_population_ordinals)
    loaded_pairs: dict[str, tuple[tuple[object, object], ...]] = {}
    for raw_product, split, scene_id in selected_native:
        sequence_uid = f"V2X-Seq-TFD:{product.value}:{split}:{scene_id}"
        scene = adapter.load_scene(
            product=raw_product, split=split, scene_id=scene_id
        )
        _reject_hidden_or_unreleased(scene, label="trajectory")
        if (
            scene.trajectory_scene_uid != sequence_uid
            or scene.split != TRAIN_SPLIT
            or scene.product is not product
        ):
            raise ContractValidationError("Loaded TFD row differs from native catalog")
        loaded_pairs[sequence_uid] = _trajectory_training_pairs(scene)

    available = sum(len(value) for value in loaded_pairs.values())
    if available < required_local_samples and not allow_uneven_owner_partition:
        raise ContractValidationError(
            f"{binding.component_id} selected QA scenes cannot supply the bounded request"
        )
    target = min(required_local_samples, available)
    selected_keys = tuple(loaded_pairs)
    allocations = {key: 1 for key in selected_keys}
    remaining = target - len(selected_keys)
    while remaining:
        progress = False
        for key in selected_keys:
            if remaining == 0:
                break
            if allocations[key] < len(loaded_pairs[key]):
                allocations[key] += 1
                remaining -= 1
                progress = True
        if not progress:
            raise ContractValidationError(
                "Visual-QA trajectory allocation cannot satisfy bounded request"
            )

    selected_pairs: list[tuple[str, object, object]] = []
    evidence_records: list[dict[str, object]] = []
    for selected_scene_ordinal, (
        scene_population_ordinal,
        sequence_uid,
    ) in enumerate(zip(scene_population_ordinals, selected_keys, strict=True)):
        pairs = loaded_pairs[sequence_uid]
        allocation = allocations[sequence_uid]
        if allocation == 1:
            anchor_ordinals = (
                _single_temporal_spread_ordinal(
                    len(pairs),
                    selected_sequence_ordinal=selected_scene_ordinal,
                    selected_sequence_count=len(selected_keys),
                ),
            )
        else:
            anchor_ordinals = _evenly_spread_ordinals(len(pairs), allocation)
        for anchor_ordinal in anchor_ordinals:
            history, future = pairs[anchor_ordinal]
            selected_pairs.append((sequence_uid, history, future))
            scene = history.scene
            axis = tuple(scene.native_timestamp_identities)
            history_indices = tuple(int(value) for value in history.selected_timestamp_indices)
            future_indices = tuple(int(value) for value in future.selected_timestamp_indices)
            evidence_records.append(
                {
                    "sequence_uid": sequence_uid,
                    "scene_population_ordinal": scene_population_ordinal,
                    "scene_population_count": len(owned),
                    "forecast_anchor_ordinal": anchor_ordinal,
                    "forecast_anchor_count": len(pairs),
                    "normalized_temporal_position": (
                        0.0
                        if len(pairs) == 1
                        else anchor_ordinal / (len(pairs) - 1)
                    ),
                    "history_timestamp_indices": list(history_indices),
                    "future_timestamp_indices": list(future_indices),
                    "history_native_timestamp_identities": [
                        axis[index] for index in history_indices
                    ],
                    "future_native_timestamp_identities": [
                        axis[index] for index in future_indices
                    ],
                }
            )
    if len(selected_pairs) != target:
        raise ContractValidationError("Visual-QA trajectory selection accounting differs")

    local_refs: list[DistributedSampleRef] = []
    local_rows: dict[str, object] = {}
    for expected_sequence, history, future in selected_pairs:
        ref = DistributedSampleRef(
            component_id=binding.component_id,
            root_type=binding.root_type,
            dataset_id=binding.dataset_id,
            product_id=binding.product,
            observation_profile_id=binding.profile,
            split=TRAIN_SPLIT,
            sequence_uid=expected_sequence,
            sample_uid=history.sample_uid,
            chronological_index=int(history.selected_timestamp_indices[-1]),
        )
        if ref.sample_uid in local_rows:
            raise ContractValidationError("TFD visual-QA windows are duplicated")
        local_refs.append(ref)
        local_rows[ref.sample_uid] = (history, future)
    preparation = _preparation(
        validated,
        local_refs,
        enumerated_count=len(keys),
        loaded_count=len(loaded_pairs),
        catalog_scheme=TRAJECTORY_CATALOG_SCHEME,
        stateless=False,
        requested_local_sample_cap=required_local_samples,
        local_batch_size=local_batch_size,
        allow_uneven_owner_partition=allow_uneven_owner_partition,
        reset_candidate_count=len(
            {item.persistence_stream_key for item in local_refs}
        ),
        continue_candidate_count=(
            len(local_refs)
            - len({item.persistence_stream_key for item in local_refs})
        ),
        real_history_at_least_two_count=len(local_refs),
        owner_sequence_uids=tuple(
            f"V2X-Seq-TFD:{product.value}:{split}:{scene_id}"
            for _, split, scene_id in owned
        ),
        owner_native_row_count=len(owned),
    )
    preparation.update(
        {
            "selection_scheme": VISUAL_QA_SELECTION_POLICY_ID,
            "materialization_purpose": "read_only_visual_qa",
            "sample_identity_interface_version": MODEL_INPUT_VERSION,
            "training_eligible": False,
            "trajectory_product": product.value,
            "trajectory_window_policy_id": TFD_TRAINING_POLICY.policy_id,
            "history_steps": TFD_TRAINING_POLICY.history_steps,
            "future_steps": TFD_TRAINING_POLICY.future_steps,
            "qa_selection_policy_id": VISUAL_QA_SELECTION_POLICY_ID,
            "qa_sequence_spread_policy": VISUAL_QA_SEQUENCE_SPREAD_POLICY,
            "qa_temporal_spread_policy": VISUAL_QA_TEMPORAL_SPREAD_POLICY,
            "qa_owner_population_sequence_count": len(owned),
            "qa_owner_population_native_row_count": len(owned),
            "qa_selected_distinct_sequence_count": len(selected_keys),
            "qa_selected_sequence_population_ordinals": list(
                scene_population_ordinals
            ),
            "qa_selected_records": evidence_records,
            "qa_selected_record_canonical_sha256": _canonical_json_sha256(
                evidence_records
            ),
            "qa_population_vs_selected_coverage": {
                "owner_population_sequence_count": len(owned),
                "selected_distinct_sequence_count": len(selected_keys),
                "owner_population_native_scene_count": len(owned),
                "selected_forecast_anchor_count": len(local_refs),
                "population_forecast_anchor_count": None,
                "population_forecast_anchor_count_disposition": (
                    "not_decoded_for_bounded_read_only_qa"
                ),
                "selected_normalized_temporal_position_min": min(
                    float(item["normalized_temporal_position"])
                    for item in evidence_records
                ),
                "selected_normalized_temporal_position_max": max(
                    float(item["normalized_temporal_position"])
                    for item in evidence_records
                ),
                "population_view_signature_count": 0,
                "selected_view_signature_count": 0,
            },
        }
    )
    return PreparedProductionCatalog(
        component_id=binding.component_id,
        root_type=binding.root_type,
        local_refs=tuple(local_refs),
        local_rows=MappingProxyType(local_rows),
        preparation=MappingProxyType(preparation),
        collision_inventory=ComponentPersistenceInventory(
            component_id=binding.component_id,
            dataset_id=binding.dataset_id,
            product_id=binding.product,
            observation_profile_id=binding.profile,
            split=TRAIN_SPLIT,
            sequence_capable=True,
            native_sequence_uids=tuple(sorted(seen)),
        ),
    )


def _preparation(
    validated: ValidatedMixtureComponent,
    refs: Sequence[DistributedSampleRef],
    *,
    enumerated_count: int,
    loaded_count: int,
    catalog_scheme: str,
    stateless: bool,
    requested_local_sample_cap: int,
    local_batch_size: int,
    allow_uneven_owner_partition: bool,
    reset_candidate_count: int,
    continue_candidate_count: int,
    real_history_at_least_two_count: int,
    owner_sequence_uids: Sequence[str],
    owner_native_row_count: int,
    split: str = TRAIN_SPLIT,
) -> dict[str, object]:
    binding = validated.binding
    owner_uids = tuple(sorted(owner_sequence_uids))
    if len(owner_uids) != len(set(owner_uids)):
        raise ContractValidationError("Owner sequence evidence is duplicated")
    training = split == TRAIN_SPLIT
    payload = {
        "production_catalog_version": PRODUCTION_CATALOG_VERSION,
        "mixture_version": MIXTURE_VERSION,
        "mixture_policy_id": MIXTURE_POLICY_ID,
        "mixture_canonicalization": MIXTURE_CANONICALIZATION,
        "mixture_canonical_json_sha256": MIXTURE_CANONICAL_JSON_SHA256,
        "component_id": binding.component_id,
        "dataset_id": binding.dataset_id,
        "product": binding.product,
        "profile": binding.profile,
        "task_matrix_ref": binding.task_matrix_ref,
        "root_type": binding.root_type.value,
        "target_batch_type": binding.target_batch_type,
        "split": split,
        "sampling_weight": str(binding.sampling_weight),
        "enabled_objectives": list(validated.enabled_objectives),
        "sequence_capable": binding.sequence_capable,
        "persistence_stream_policy_id": PERSISTENCE_STREAM_POLICY_ID,
        "stateless_namespace_scheme": (
            STATELESS_NAMESPACE_SCHEME if stateless else None
        ),
        "catalog_scheme": catalog_scheme,
        "post_overlay_train_catalog_count": enumerated_count if training else None,
        "post_overlay_evaluation_catalog_count": (
            None if training else enumerated_count
        ),
        "local_loaded_native_row_count": loaded_count,
        # Backward-compatible field name retained for existing bounded
        # manifests; it denotes decoded native canonical roots, not samples.
        "local_loaded_canonical_row_count": loaded_count,
        "local_selected_sample_count": len(refs),
        "local_selected_distinct_native_sequence_count": len(
            {item.sequence_key for item in refs}
        ),
        "local_selected_distinct_persistence_stream_count": len(
            {item.persistence_stream_key for item in refs}
        ),
        "owner_train_native_sequence_count": len(owner_uids) if training else None,
        "owner_train_native_row_count": owner_native_row_count if training else None,
        "owner_train_native_sequence_uid_canonical_sha256": (
            _canonical_json_sha256(list(owner_uids)) if training else None
        ),
        "owner_evaluation_native_sequence_count": (
            None if training else len(owner_uids)
        ),
        "owner_evaluation_native_row_count": (
            None if training else owner_native_row_count
        ),
        "owner_evaluation_native_sequence_uid_canonical_sha256": (
            None if training else _canonical_json_sha256(list(owner_uids))
        ),
        "owner_native_sequence_uid_canonical_sha256": (
            _canonical_json_sha256(list(owner_uids))
        ),
        "requested_local_sample_cap": requested_local_sample_cap,
        "local_batch_size": local_batch_size,
        "owner_partition_policy": (
            "exact_denominator_aware_unique_uneven_v1"
            if allow_uneven_owner_partition
            else "require_complete_owner_local_request_v1"
        ),
        "owner_partition_empty": not refs,
        "owner_partition_underfilled": len(refs) < requested_local_sample_cap,
        "sample_padding_or_repetition_used": False,
        "cross_rank_sequence_migration_used": False,
        "silent_component_renormalization_used": False,
        "selection_scheme": (
            "owner_affine_minimal_longest_sequence_prefix_round_robin_v1"
        ),
        "selected_reset_candidate_count": reset_candidate_count,
        "selected_continue_candidate_count": continue_candidate_count,
        "selected_real_history_at_least_two_count": (
            real_history_at_least_two_count
        ),
        "training_split_only": training,
        "evaluation_split_only": not training,
        "materialization_purpose": (
            "bounded_training" if training else "bounded_read_only_evaluation"
        ),
        "training_eligible": training,
        "evaluation_eligible": not training,
        "hidden_or_unreleased_targets_used": False,
        "integrity_exclusions_preserved_by_adapter_enumeration": True,
        "raw_dataset_mutated": False,
        "exposure_evidence_fields": [
            "component_batches",
            "objective_valid_activations",
            "objects",
            "tracks",
            "trajectory_queries",
            "evidence_tokens",
        ],
    }
    if training:
        # Preserve the exact historical training evidence surface.
        payload.pop("post_overlay_evaluation_catalog_count")
        payload.pop("owner_evaluation_native_sequence_count")
        payload.pop("owner_evaluation_native_row_count")
        payload.pop("owner_evaluation_native_sequence_uid_canonical_sha256")
        payload.pop("owner_native_sequence_uid_canonical_sha256")
        payload.pop("evaluation_split_only")
        payload.pop("materialization_purpose")
        payload.pop("training_eligible")
        payload.pop("evaluation_eligible")
    else:
        payload.pop("post_overlay_train_catalog_count")
        payload.pop("owner_train_native_sequence_count")
        payload.pop("owner_train_native_row_count")
        payload.pop("owner_train_native_sequence_uid_canonical_sha256")
    return payload


def canonicalize_global_catalog(
    refs: Iterable[DistributedSampleRef],
    *,
    component_id: str,
) -> tuple[DistributedSampleRef, ...]:
    """Canonicalize an all-gathered bounded catalog identically on every rank."""

    binding = _binding(component_id)
    selected = tuple(refs)
    if not selected:
        raise ContractValidationError("Global production catalog is empty")
    if any(
        item.component_id != component_id
        or item.root_type is not binding.root_type
        or item.dataset_id != binding.dataset_id
        or item.product_id != binding.product
        or item.observation_profile_id != binding.profile
        or item.split != TRAIN_SPLIT
        for item in selected
    ):
        raise ContractValidationError("Global catalog contains a foreign row")
    if len(selected) != len({item.sample_uid for item in selected}):
        raise ContractValidationError("Global production catalog has duplicate samples")
    occurrences = tuple(
        (item.persistence_stream_key, item.chronological_index)
        for item in selected
    )
    if len(occurrences) != len(set(occurrences)):
        raise ContractValidationError(
            "Global production catalog has a duplicate persistent-stream occurrence"
        )
    return tuple(
        sorted(
            selected,
            key=lambda item: (
                item.persistence_stream_key,
                item.chronological_index,
                item.sample_uid,
            ),
        )
    )


def _trajectory_inventory_uids(
    binding: ProductionComponentBinding,
    adapter: V2XSeqTFDAdapter,
) -> tuple[str, ...]:
    product = binding.trajectory_product
    if product is None:
        raise ContractValidationError(
            "Trajectory persistence inventory binding is incomplete"
        )
    values: list[str] = []
    for raw_product, split, scene_id in adapter.iter_scene_keys(
        products=(product,), splits=(TRAIN_SPLIT,)
    ):
        if raw_product is not product or split != TRAIN_SPLIT:
            raise ContractValidationError(
                "TFD persistence inventory returned a foreign product/split"
            )
        values.append(f"V2X-Seq-TFD:{product.value}:{split}:{scene_id}")
    ordered = tuple(sorted(values))
    if not ordered or len(ordered) != len(set(ordered)):
        raise ContractValidationError(
            "TFD persistence inventory is empty or duplicated"
        )
    return ordered


def _component_persistence_inventory(
    validated: ValidatedMixtureComponent,
    *,
    dataset_root: Path,
    reference_root: Path,
    trajectory_adapter: V2XSeqTFDAdapter | None = None,
) -> ComponentPersistenceInventory:
    """Enumerate native identities without decoding/tensorizing a scene."""

    binding = validated.binding
    if binding.root_type is BatchRootType.COOPERATIVE_PHYSICAL:
        keys, _loader, adapter = _physical_surface(
            dataset_root, reference_root, binding
        )
        uids = tuple(
            sorted(
                {
                    record.sequence_uid
                    for record in _physical_records(binding, keys, adapter)
                }
            )
        )
    else:
        adapter = trajectory_adapter or _tfd_adapter(dataset_root)
        uids = _trajectory_inventory_uids(binding, adapter)
    return ComponentPersistenceInventory(
        component_id=binding.component_id,
        dataset_id=binding.dataset_id,
        product_id=binding.product,
        observation_profile_id=binding.profile,
        split=TRAIN_SPLIT,
        sequence_capable=binding.sequence_capable,
        native_sequence_uids=uids,
    )


def enumerate_component_persistence_inventory(
    component_id: str,
    *,
    dataset_root: str | Path,
    reference_root: str | Path,
    mixture_path: str | Path = DEFAULT_MIXTURE_PATH,
) -> ComponentPersistenceInventory:
    """Return one complete metadata-only component collision inventory."""

    return _component_persistence_inventory(
        _validated_component(component_id, mixture_path),
        dataset_root=Path(dataset_root).resolve(),
        reference_root=Path(reference_root).resolve(),
    )


def enumerate_complete_persistence_inventories(
    *,
    dataset_root: str | Path,
    reference_root: str | Path,
    mixture_path: str | Path = DEFAULT_MIXTURE_PATH,
) -> tuple[ComponentPersistenceInventory, ...]:
    """Metadata-only inventory for every one of the frozen 17 components."""

    dataset_path = Path(dataset_root).resolve()
    reference_path = Path(reference_root).resolve()
    validated = validate_frozen_mixture_config(mixture_path)
    trajectory_adapter: V2XSeqTFDAdapter | None = None
    inventories: list[ComponentPersistenceInventory] = []
    for component in validated:
        if (
            component.binding.root_type is BatchRootType.TRAJECTORY_NATIVE
            and trajectory_adapter is None
        ):
            trajectory_adapter = _tfd_adapter(dataset_path)
        inventories.append(
            _component_persistence_inventory(
                component,
                dataset_root=dataset_path,
                reference_root=reference_path,
                trajectory_adapter=trajectory_adapter,
            )
        )
    if len(inventories) != len(PRODUCTION_COMPONENT_BINDINGS):
        raise ContractValidationError(
            "Complete persistence inventory component count differs"
        )
    return tuple(inventories)


def prepare_owned_training_component(
    component_id: str,
    *,
    dataset_root: str | Path,
    reference_root: str | Path,
    rank: int,
    world_size: int,
    required_local_samples: int,
    local_batch_size: int,
    owner_seed: int,
    mixture_path: str | Path = DEFAULT_MIXTURE_PATH,
    allow_uneven_owner_partition: bool = False,
    selection_horizon_local_samples: int | None = None,
    native_key_allowlist: Sequence[Sequence[object]] | None = None,
    balanced_bounded_owner_partition: bool = False,
    _physical_interface_version: str = MODEL_INPUT_VERSION,
) -> PreparedProductionCatalog:
    """Prepare one bounded owner-local production component.

    Every rank enumerates the same post-overlay native keys.  Persistence-stream
    ownership is computed before ``load_scene``; therefore no non-owner row is
    decoded or tensorized.  The caller all-gathers ``local_refs`` and passes the
    result through :func:`canonicalize_global_catalog`.
    """

    size = _require_positive_int(world_size, "World size")
    if (
        isinstance(rank, bool)
        or not isinstance(rank, int)
        or rank < 0
        or rank >= size
    ):
        raise ContractValidationError("Rank must be inside world size")
    current_rank = rank
    required = _require_positive_int(required_local_samples, "Required samples")
    selection_horizon = (
        required
        if selection_horizon_local_samples is None
        else _require_positive_int(
            selection_horizon_local_samples, "Selection horizon samples"
        )
    )
    if selection_horizon < required:
        raise ContractValidationError(
            "Selection horizon samples cannot be smaller than required samples"
        )
    batch_size = _require_positive_int(local_batch_size, "Local batch size")
    if required < batch_size:
        raise ContractValidationError("Required samples cannot be smaller than a batch")
    if isinstance(owner_seed, bool) or not isinstance(owner_seed, int) or owner_seed < 0:
        raise ContractValidationError("Owner seed must be a nonnegative integer")
    if not isinstance(allow_uneven_owner_partition, bool):
        raise ContractValidationError("Uneven owner-partition policy must be boolean")
    if not isinstance(balanced_bounded_owner_partition, bool):
        raise ContractValidationError(
            "Balanced bounded owner-partition policy must be boolean"
        )
    if balanced_bounded_owner_partition and (
        native_key_allowlist is None or not allow_uneven_owner_partition
    ):
        raise ContractValidationError(
            "Balanced bounded ownership requires an explicit native-key "
            "allowlist and uneven bounded selection"
        )
    allowlist_signatures = _native_key_allowlist_signatures(native_key_allowlist)
    validated = _validated_component(component_id, mixture_path)
    binding = validated.binding
    dataset_path = Path(dataset_root).resolve()
    reference_path = Path(reference_root).resolve()
    if binding.root_type is BatchRootType.COOPERATIVE_PHYSICAL:
        keys, loader, adapter = _physical_surface(
            dataset_path, reference_path, binding
        )
        records = _filter_physical_native_records(
            _physical_records(binding, keys, adapter),
            allowlist_signatures,
        )
        prepared = _load_physical_catalog(
            validated,
            records,
            loader,
            rank=current_rank,
            world_size=size,
            owner_seed=owner_seed,
            required_local_samples=required,
            local_batch_size=batch_size,
            allow_uneven_owner_partition=allow_uneven_owner_partition,
            interface_version=_physical_interface_version,
            selection_horizon_local_samples=(
                selection_horizon
                if selection_horizon_local_samples is not None
                else None
            ),
            balanced_bounded_owner_partition=(
                balanced_bounded_owner_partition
            ),
        )
    else:
        prepared = _load_trajectory_catalog(
            validated,
            _tfd_adapter(
                dataset_path,
                enforce_release_population=allowlist_signatures is None,
            ),
            rank=current_rank,
            world_size=size,
            owner_seed=owner_seed,
            required_local_samples=required,
            local_batch_size=batch_size,
            allow_uneven_owner_partition=allow_uneven_owner_partition,
            selection_horizon_local_samples=(
                selection_horizon
                if selection_horizon_local_samples is not None
                else None
            ),
            native_key_allowlist_signatures=allowlist_signatures,
            balanced_bounded_owner_partition=(
                balanced_bounded_owner_partition
            ),
        )
    if allowlist_signatures is None:
        return prepared
    preparation = dict(prepared.preparation)
    preparation.update(
        {
            "bounded_native_key_allowlist": True,
            "bounded_native_key_count": len(allowlist_signatures),
            "bounded_native_key_signature_sha256": hashlib.sha256(
                json.dumps(
                    sorted(allowlist_signatures),
                    ensure_ascii=False,
                    allow_nan=False,
                    separators=(",", ":"),
                ).encode("utf-8")
            ).hexdigest(),
            "full_release_sampler_used": False,
            "tfd_release_population_enforced": (
                None
                if binding.root_type is BatchRootType.COOPERATIVE_PHYSICAL
                else False
            ),
        }
    )
    return PreparedProductionCatalog(
        component_id=prepared.component_id,
        root_type=prepared.root_type,
        local_refs=prepared.local_refs,
        local_rows=prepared.local_rows,
        preparation=MappingProxyType(preparation),
        collision_inventory=prepared.collision_inventory,
    )


def prepare_owned_evaluation_component(
    component_id: str,
    *,
    split: str | None = None,
    dataset_root: str | Path,
    reference_root: str | Path,
    rank: int,
    world_size: int,
    required_local_samples: int,
    local_batch_size: int,
    owner_seed: int,
    mixture_path: str | Path = DEFAULT_MIXTURE_PATH,
    task_matrix_path: str | Path = DEFAULT_TASK_MATRIX_PATH,
    allow_uneven_owner_partition: bool = True,
    _physical_interface_version: str = MODEL_INPUT_VERSION,
) -> PreparedProductionCatalog:
    """Prepare bounded owner-affine rows from a published evaluation split.

    This entry point cannot select ``train`` and cannot select hidden or
    unreleased labels.  It reuses the production adapters and tensorization
    contracts, but marks the materialization evaluation-only and never changes
    the frozen training mixture or its checkpoint lineage.
    """

    size = _require_positive_int(world_size, "World size")
    if (
        isinstance(rank, bool)
        or not isinstance(rank, int)
        or rank < 0
        or rank >= size
    ):
        raise ContractValidationError("Rank must be inside world size")
    required = _require_positive_int(required_local_samples, "Required samples")
    batch_size = _require_positive_int(local_batch_size, "Local batch size")
    if required < batch_size:
        raise ContractValidationError("Required samples cannot be smaller than a batch")
    if isinstance(owner_seed, bool) or not isinstance(owner_seed, int) or owner_seed < 0:
        raise ContractValidationError("Owner seed must be a nonnegative integer")
    if not isinstance(allow_uneven_owner_partition, bool):
        raise ContractValidationError("Uneven owner-partition policy must be boolean")
    evaluation_split = evaluation_split_for_component(
        component_id,
        split=split,
        mixture_path=mixture_path,
        task_matrix_path=task_matrix_path,
    )
    validated = _validated_component(component_id, mixture_path)
    binding = validated.binding
    dataset_path = Path(dataset_root).resolve()
    reference_path = Path(reference_root).resolve()
    if binding.root_type is BatchRootType.COOPERATIVE_PHYSICAL:
        keys, loader, adapter = _physical_surface(
            dataset_path, reference_path, binding
        )
        records = _physical_records(
            binding, keys, adapter, split=evaluation_split
        )
        return _load_physical_catalog(
            validated,
            records,
            loader,
            rank=rank,
            world_size=size,
            owner_seed=owner_seed,
            required_local_samples=required,
            local_batch_size=batch_size,
            allow_uneven_owner_partition=allow_uneven_owner_partition,
            interface_version=_physical_interface_version,
            visual_qa_selection=True,
            split=evaluation_split,
        )
    return _load_trajectory_catalog(
        validated,
        _tfd_adapter(dataset_path),
        rank=rank,
        world_size=size,
        owner_seed=owner_seed,
        required_local_samples=required,
        local_batch_size=batch_size,
        allow_uneven_owner_partition=allow_uneven_owner_partition,
        split=evaluation_split,
    )


def prepare_owned_visual_qa_component(
    component_id: str,
    *,
    dataset_root: str | Path,
    reference_root: str | Path,
    rank: int,
    world_size: int,
    required_local_samples: int,
    local_batch_size: int,
    owner_seed: int,
    mixture_path: str | Path = DEFAULT_MIXTURE_PATH,
    allow_uneven_owner_partition: bool = False,
) -> PreparedProductionCatalog:
    """Prepare stratified physical or trajectory rows for read-only QA.

    Camera projection readiness is deliberately *not* required while choosing
    diagnostic samples: unresolved calibration is precisely what the visual QA
    must expose.  Physical QA uses the legacy v1.0.2 sample-identity surface
    only to avoid interpreting unresolved camera geometry sidecars.  Both
    physical and trajectory selection maximise distinct sequence coverage and
    spread chosen samples over the native temporal extent.  Production
    training selection is not called or changed.
    """

    size = _require_positive_int(world_size, "World size")
    if (
        isinstance(rank, bool)
        or not isinstance(rank, int)
        or rank < 0
        or rank >= size
    ):
        raise ContractValidationError("Rank must be inside world size")
    required = _require_positive_int(required_local_samples, "Required samples")
    batch_size = _require_positive_int(local_batch_size, "Local batch size")
    if required < batch_size:
        raise ContractValidationError("Required samples cannot be smaller than a batch")
    if isinstance(owner_seed, bool) or not isinstance(owner_seed, int) or owner_seed < 0:
        raise ContractValidationError("Owner seed must be a nonnegative integer")
    if not isinstance(allow_uneven_owner_partition, bool):
        raise ContractValidationError("Uneven owner-partition policy must be boolean")
    validated = _validated_component(component_id, mixture_path)
    binding = validated.binding
    dataset_path = Path(dataset_root).resolve()
    reference_path = Path(reference_root).resolve()
    if binding.root_type is BatchRootType.TRAJECTORY_NATIVE:
        return _load_trajectory_visual_qa_catalog(
            validated,
            _tfd_adapter(dataset_path),
            rank=rank,
            world_size=size,
            owner_seed=owner_seed,
            required_local_samples=required,
            local_batch_size=batch_size,
            allow_uneven_owner_partition=allow_uneven_owner_partition,
        )
    keys, loader, adapter = _physical_surface(
        dataset_path, reference_path, binding
    )
    records = _physical_records(binding, keys, adapter)
    prepared = _load_physical_catalog(
        validated,
        records,
        loader,
        rank=rank,
        world_size=size,
        owner_seed=owner_seed,
        required_local_samples=required,
        local_batch_size=batch_size,
        allow_uneven_owner_partition=allow_uneven_owner_partition,
        interface_version=MODEL_INPUT_VERSION_V1_0_2,
        visual_qa_selection=True,
    )
    preparation = dict(prepared.preparation)
    preparation.update(
        {
            "materialization_purpose": "read_only_visual_qa",
            "sample_identity_interface_version": MODEL_INPUT_VERSION_V1_0_2,
            "training_eligible": False,
        }
    )
    return PreparedProductionCatalog(
        component_id=prepared.component_id,
        root_type=prepared.root_type,
        local_refs=prepared.local_refs,
        local_rows=prepared.local_rows,
        preparation=MappingProxyType(preparation),
        collision_inventory=prepared.collision_inventory,
    )


__all__ = [
    "COOPERATIVE_CATALOG_SCHEME",
    "DEFAULT_MIXTURE_PATH",
    "DEFAULT_TASK_MATRIX_PATH",
    "MIXTURE_CANONICALIZATION",
    "MIXTURE_CANONICAL_JSON_SHA256",
    "MIXTURE_POLICY_ID",
    "MIXTURE_VERSION",
    "PRODUCTION_CATALOG_VERSION",
    "PRODUCTION_COMPONENT_BINDINGS",
    "STATELESS_NAMESPACE_SCHEME",
    "TFD_TRAINING_POLICY",
    "TRAJECTORY_CATALOG_SCHEME",
    "VISUAL_QA_SELECTION_POLICY_ID",
    "VISUAL_QA_SEQUENCE_SPREAD_POLICY",
    "VISUAL_QA_TEMPORAL_SPREAD_POLICY",
    "V2XREAL_ALIAS_VIEW_SIGNATURE_ID",
    "PreparedProductionCatalog",
    "ProductionComponentBinding",
    "ValidatedMixtureComponent",
    "canonicalize_global_catalog",
    "enumerate_component_persistence_inventory",
    "enumerate_complete_persistence_inventories",
    "evaluation_split_for_component",
    "prepare_owned_evaluation_component",
    "prepare_owned_training_component",
    "prepare_owned_visual_qa_component",
    "validate_frozen_mixture_config",
]
