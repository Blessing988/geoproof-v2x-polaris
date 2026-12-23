"""Profile-scoped persistent training-stream identities for Milestone 2E.

The authoritative dataset sequence identity and the mutable training-ledger
identity are deliberately separate.  A native sequence can participate in
multiple independently cursorized observation profiles without either
rewriting the native sequence UID or sharing mutable world state.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
import hashlib
import json
from typing import Iterable, Mapping, Sequence

from geoproof.exceptions import ContractValidationError


PERSISTENCE_STREAM_POLICY_ID = (
    "geoproof-m2e-component-scoped-persistent-stream-v1"
)
PERSISTENCE_STREAM_KEY_VERSION = "1.0.0"
PERSISTENCE_STREAM_KEY_SCHEME = (
    "canonical_json_sha256_dataset_product_split_native_sequence_component_profile_v1"
)
PERSISTENCE_STREAM_CURSOR_POLICY_ID = (
    "persistence_stream_chronological_cursor_v1"
)
PERSISTENCE_STREAM_CHECKPOINT_POLICY_ID = (
    "exact_same_world_size_profile_scoped_stream_state_v1"
)
PERSISTENCE_STREAM_SNAPSHOT_BINDING_SCHEME = (
    "persistence_stream_key_plus_canonical_singular_world_ledger_"
    "snapshot_sha256_size_v1"
)
PERSISTENCE_STREAM_OWNER_ASSIGNMENT_DIGEST_SCHEME = (
    "canonical_json_sha256_stream_owner_rows_v1"
)
PERSISTENCE_OCCURRENCE_REFERENCE_SCHEME = (
    "persistence_stream_plus_native_reference_uid_v1"
)
PERSISTENCE_COLLISION_AUDIT_VERSION = "1.0.0"
PERSISTENCE_COLLISION_AUDIT_POLICY_ID = (
    "complete_m2e_component_native_identity_collision_census_v1"
)

_KEY_FIELDS = {
    "policy_id",
    "key_version",
    "key_scheme",
    "dataset_id",
    "product_id",
    "split",
    "native_sequence_uid",
    "training_component_id",
    "observation_profile_id",
}
_NATIVE_KEY_FIELDS = {"dataset_id", "split", "native_sequence_uid"}
_V2X_REAL_INDEPENDENT_PROFILE_BINDINGS = {
    ("v2x_real_ic_train", "ic_multimodal"),
    ("v2x_real_i2i_train", "i2i_multimodal"),
    ("v2x_real_vc_train", "vc_multimodal"),
    ("v2x_real_v2v_train", "v2v_multimodal"),
}


def _identity(value: object, *, field: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ContractValidationError(f"{field} is incomplete")
    if "\x00" in value:
        raise ContractValidationError(f"{field} contains NUL")
    return value


def _nonnegative_int(value: object, *, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ContractValidationError(f"{field} must be a nonnegative integer")
    return value


def _canonical_bytes(value: object) -> bytes:
    try:
        return json.dumps(
            value,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        ).encode("utf-8")
    except (TypeError, ValueError) as error:
        raise ContractValidationError(
            "Persistence-stream content is not canonical JSON"
        ) from error


def _canonical_sha256(value: object) -> str:
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


@dataclass(frozen=True, order=True, slots=True)
class NativeSequenceKey:
    """Authoritative native sequence provenance, never a mutable-state key."""

    dataset_id: str
    split: str
    native_sequence_uid: str

    def __post_init__(self) -> None:
        _identity(self.dataset_id, field="Native dataset identity")
        _identity(self.split, field="Native split identity")
        _identity(self.native_sequence_uid, field="Native sequence UID")

    def canonical_payload(self) -> dict[str, str]:
        return {
            "dataset_id": self.dataset_id,
            "split": self.split,
            "native_sequence_uid": self.native_sequence_uid,
        }

    @classmethod
    def from_payload(cls, payload: object) -> "NativeSequenceKey":
        if not isinstance(payload, Mapping) or set(payload) != _NATIVE_KEY_FIELDS:
            raise ContractValidationError("Native sequence-key payload is not exact")
        return cls(
            dataset_id=payload["dataset_id"],
            split=payload["split"],
            native_sequence_uid=payload["native_sequence_uid"],
        )


@dataclass(frozen=True, order=True, slots=True)
class PersistenceStreamKey:
    """Deterministic execution namespace for one mutable ledger trajectory.

    No rank, machine path, process-local hash, or rewritten dataset identity is
    present.  ``native_sequence_uid`` remains exactly what the adapter exposes.
    """

    dataset_id: str
    product_id: str
    split: str
    native_sequence_uid: str
    training_component_id: str
    observation_profile_id: str

    def __post_init__(self) -> None:
        _identity(self.dataset_id, field="Persistence-stream dataset identity")
        _identity(self.product_id, field="Persistence-stream product identity")
        _identity(self.split, field="Persistence-stream split identity")
        _identity(self.native_sequence_uid, field="Native sequence UID")
        _identity(
            self.training_component_id,
            field="Persistence-stream training component identity",
        )
        _identity(
            self.observation_profile_id,
            field="Persistence-stream observation profile identity",
        )

    @property
    def native_sequence_key(self) -> NativeSequenceKey:
        return NativeSequenceKey(
            dataset_id=self.dataset_id,
            split=self.split,
            native_sequence_uid=self.native_sequence_uid,
        )

    def canonical_payload(self) -> dict[str, str]:
        return {
            "policy_id": PERSISTENCE_STREAM_POLICY_ID,
            "key_version": PERSISTENCE_STREAM_KEY_VERSION,
            "key_scheme": PERSISTENCE_STREAM_KEY_SCHEME,
            "dataset_id": self.dataset_id,
            "product_id": self.product_id,
            "split": self.split,
            "native_sequence_uid": self.native_sequence_uid,
            "training_component_id": self.training_component_id,
            "observation_profile_id": self.observation_profile_id,
        }

    def canonical_json(self) -> str:
        return _canonical_bytes(self.canonical_payload()).decode("utf-8")

    @property
    def semantic_sha256(self) -> str:
        return _canonical_sha256(self.canonical_payload())

    @classmethod
    def from_payload(cls, payload: object) -> "PersistenceStreamKey":
        if not isinstance(payload, Mapping) or set(payload) != _KEY_FIELDS:
            raise ContractValidationError(
                "Persistence-stream key payload is not exact"
            )
        if (
            payload["policy_id"] != PERSISTENCE_STREAM_POLICY_ID
            or payload["key_version"] != PERSISTENCE_STREAM_KEY_VERSION
            or payload["key_scheme"] != PERSISTENCE_STREAM_KEY_SCHEME
        ):
            raise ContractValidationError(
                "Persistence-stream key policy/version/scheme is unsupported"
            )
        return cls(
            dataset_id=payload["dataset_id"],
            product_id=payload["product_id"],
            split=payload["split"],
            native_sequence_uid=payload["native_sequence_uid"],
            training_component_id=payload["training_component_id"],
            observation_profile_id=payload["observation_profile_id"],
        )

    @classmethod
    def from_canonical_json(cls, value: object) -> "PersistenceStreamKey":
        text = _identity(value, field="Persistence-stream canonical JSON")
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as error:
            raise ContractValidationError(
                "Persistence-stream canonical JSON is malformed"
            ) from error
        key = cls.from_payload(payload)
        if text != key.canonical_json():
            raise ContractValidationError(
                "Persistence-stream key JSON is not canonical"
            )
        return key


def assert_same_persistence_stream(
    prior: PersistenceStreamKey,
    current: PersistenceStreamKey,
) -> None:
    """Fail closed instead of resetting or substituting cross-stream state."""

    if not isinstance(prior, PersistenceStreamKey) or not isinstance(
        current, PersistenceStreamKey
    ):
        raise ContractValidationError(
            "Prior/current state requires exact persistence-stream keys"
        )
    if prior != current:
        raise ContractValidationError(
            "Prior persistence-stream key differs from current stream"
        )


def persistence_stream_owner_assignment_digest(
    rows: Sequence[Mapping[str, object]],
) -> str:
    """Digest canonical sorted stream-owner rows without machine identities."""

    canonical: list[dict[str, object]] = []
    keys: list[PersistenceStreamKey] = []
    for row in rows:
        if not isinstance(row, Mapping) or set(row) != {
            "persistence_stream_key",
            "owner_rank",
        }:
            raise ContractValidationError(
                "Persistence stream-owner row is not exact"
            )
        key = PersistenceStreamKey.from_payload(row["persistence_stream_key"])
        owner = _nonnegative_int(row["owner_rank"], field="Stream owner rank")
        keys.append(key)
        canonical.append(
            {
                "persistence_stream_key": key.canonical_payload(),
                "owner_rank": owner,
            }
        )
    if tuple(keys) != tuple(sorted(set(keys))):
        raise ContractValidationError(
            "Persistence stream-owner rows must be sorted and unique"
        )
    return _canonical_sha256(
        {
            "digest_scheme": PERSISTENCE_STREAM_OWNER_ASSIGNMENT_DIGEST_SCHEME,
            "stream_owners": canonical,
        }
    )


class PersistenceReferenceKind(StrEnum):
    WORLD_ENTITY = "world_entity"
    HYPOTHESIS = "hypothesis"
    NATIVE_TRACK = "native_track"
    EVIDENCE = "evidence"


@dataclass(frozen=True, order=True, slots=True)
class PersistenceOccurrenceRef:
    """Collision-safe run-global reference without rewriting the native UID."""

    persistence_stream_key: PersistenceStreamKey
    reference_kind: PersistenceReferenceKind
    native_reference_uid: str

    def __post_init__(self) -> None:
        if not isinstance(self.persistence_stream_key, PersistenceStreamKey):
            raise ContractValidationError(
                "Occurrence reference requires a persistence-stream key"
            )
        if not isinstance(self.reference_kind, PersistenceReferenceKind):
            raise ContractValidationError("Occurrence reference kind is invalid")
        _identity(self.native_reference_uid, field="Native reference UID")

    def canonical_payload(self) -> dict[str, object]:
        return {
            "reference_scheme": PERSISTENCE_OCCURRENCE_REFERENCE_SCHEME,
            "persistence_stream_key": (
                self.persistence_stream_key.canonical_payload()
            ),
            "reference_kind": self.reference_kind.value,
            "native_reference_uid": self.native_reference_uid,
        }

    @property
    def semantic_sha256(self) -> str:
        return _canonical_sha256(self.canonical_payload())

    @classmethod
    def from_payload(cls, payload: object) -> "PersistenceOccurrenceRef":
        required = {
            "reference_scheme",
            "persistence_stream_key",
            "reference_kind",
            "native_reference_uid",
        }
        if not isinstance(payload, Mapping) or set(payload) != required:
            raise ContractValidationError(
                "Persistence occurrence payload is not exact"
            )
        if (
            payload["reference_scheme"]
            != PERSISTENCE_OCCURRENCE_REFERENCE_SCHEME
        ):
            raise ContractValidationError(
                "Persistence occurrence reference scheme is unsupported"
            )
        try:
            kind = PersistenceReferenceKind(payload["reference_kind"])
        except (TypeError, ValueError) as error:
            raise ContractValidationError(
                "Persistence occurrence reference kind is unsupported"
            ) from error
        return cls(
            persistence_stream_key=PersistenceStreamKey.from_payload(
                payload["persistence_stream_key"]
            ),
            reference_kind=kind,
            native_reference_uid=payload["native_reference_uid"],
        )


@dataclass(frozen=True, order=True, slots=True)
class PersistenceStreamCursor:
    """Checkpointable chronology cursor for exactly one persistent stream."""

    persistence_stream_key: PersistenceStreamKey
    current_cursor: int
    last_chronological_index: int | None

    def __post_init__(self) -> None:
        if not isinstance(self.persistence_stream_key, PersistenceStreamKey):
            raise ContractValidationError(
                "Persistence cursor requires an exact stream key"
            )
        _nonnegative_int(self.current_cursor, field="Persistence-stream cursor")
        if self.last_chronological_index is not None:
            _nonnegative_int(
                self.last_chronological_index,
                field="Persistence-stream last chronological index",
            )
        if self.current_cursor == 0 and self.last_chronological_index is not None:
            raise ContractValidationError(
                "Empty persistence cursor cannot name prior chronology"
            )
        if self.current_cursor > 0 and self.last_chronological_index is None:
            raise ContractValidationError(
                "Advanced persistence cursor requires prior chronology"
            )

    def canonical_payload(self) -> dict[str, object]:
        return {
            "cursor_policy_id": PERSISTENCE_STREAM_CURSOR_POLICY_ID,
            "persistence_stream_key": (
                self.persistence_stream_key.canonical_payload()
            ),
            "current_cursor": self.current_cursor,
            "last_chronological_index": self.last_chronological_index,
        }

    @classmethod
    def from_payload(cls, payload: object) -> "PersistenceStreamCursor":
        required = {
            "cursor_policy_id",
            "persistence_stream_key",
            "current_cursor",
            "last_chronological_index",
        }
        if not isinstance(payload, Mapping) or set(payload) != required:
            raise ContractValidationError(
                "Persistence-stream cursor payload is not exact"
            )
        if payload["cursor_policy_id"] != PERSISTENCE_STREAM_CURSOR_POLICY_ID:
            raise ContractValidationError(
                "Persistence-stream cursor policy is unsupported"
            )
        return cls(
            persistence_stream_key=PersistenceStreamKey.from_payload(
                payload["persistence_stream_key"]
            ),
            current_cursor=payload["current_cursor"],
            last_chronological_index=payload["last_chronological_index"],
        )


@dataclass(frozen=True, slots=True)
class ComponentPersistenceInventory:
    """Complete native-sequence inventory for one frozen mixture component."""

    component_id: str
    dataset_id: str
    product_id: str
    observation_profile_id: str
    split: str
    sequence_capable: bool
    native_sequence_uids: tuple[str, ...]

    def __post_init__(self) -> None:
        for value, field in (
            (self.component_id, "Inventory component identity"),
            (self.dataset_id, "Inventory dataset identity"),
            (self.product_id, "Inventory product identity"),
            (self.observation_profile_id, "Inventory profile identity"),
            (self.split, "Inventory split identity"),
        ):
            _identity(value, field=field)
        if not isinstance(self.sequence_capable, bool):
            raise ContractValidationError(
                "Inventory sequence capability must be boolean"
            )
        if tuple(sorted(set(self.native_sequence_uids))) != self.native_sequence_uids:
            raise ContractValidationError(
                "Inventory native sequence UIDs must be sorted and unique"
            )
        for value in self.native_sequence_uids:
            _identity(value, field="Inventory native sequence UID")

    def stream_key(self, native_sequence_uid: str) -> PersistenceStreamKey:
        if native_sequence_uid not in self.native_sequence_uids:
            raise ContractValidationError(
                "Native sequence UID is absent from component inventory"
            )
        return PersistenceStreamKey(
            dataset_id=self.dataset_id,
            product_id=self.product_id,
            split=self.split,
            native_sequence_uid=native_sequence_uid,
            training_component_id=self.component_id,
            observation_profile_id=self.observation_profile_id,
        )

    def summary_payload(self) -> dict[str, object]:
        return {
            "component_id": self.component_id,
            "dataset_id": self.dataset_id,
            "product_id": self.product_id,
            "observation_profile_id": self.observation_profile_id,
            "split": self.split,
            "sequence_capable": self.sequence_capable,
            "native_sequence_count": len(self.native_sequence_uids),
            "native_sequence_uid_canonical_sha256": _canonical_sha256(
                list(self.native_sequence_uids)
            ),
        }


class PersistenceCollisionCategory(StrEnum):
    INDEPENDENT_TRAINING_PROFILES = (
        "B_independent_training_observation_profiles"
    )
    REQUIRES_OWNER_REVIEW = "requires_owner_review"


@dataclass(frozen=True, order=True, slots=True)
class PersistenceCollisionRecord:
    native_sequence_key: NativeSequenceKey
    persistence_stream_keys: tuple[PersistenceStreamKey, ...]
    category: PersistenceCollisionCategory
    rationale: str

    def __post_init__(self) -> None:
        if len(self.persistence_stream_keys) < 2:
            raise ContractValidationError(
                "Collision record requires at least two persistent streams"
            )
        if tuple(sorted(set(self.persistence_stream_keys))) != (
            self.persistence_stream_keys
        ):
            raise ContractValidationError(
                "Collision persistence streams must be sorted and unique"
            )
        if any(
            key.native_sequence_key != self.native_sequence_key
            for key in self.persistence_stream_keys
        ):
            raise ContractValidationError(
                "Collision record crosses native sequence identities"
            )
        if not isinstance(self.category, PersistenceCollisionCategory):
            raise ContractValidationError("Collision category is invalid")
        _identity(self.rationale, field="Collision rationale")

    def canonical_payload(self) -> dict[str, object]:
        return {
            "native_sequence_key": self.native_sequence_key.canonical_payload(),
            "persistence_stream_keys": [
                key.canonical_payload() for key in self.persistence_stream_keys
            ],
            "category": self.category.value,
            "rationale": self.rationale,
        }


@dataclass(frozen=True, slots=True)
class PersistenceCollisionCensus:
    component_count: int
    stateful_component_count: int
    stateless_component_count: int
    stateful_native_identity_count: int
    stateful_persistence_stream_count: int
    collision_native_identity_count: int
    independent_profile_collision_count: int
    owner_review_collision_count: int
    component_inventory_summaries: tuple[Mapping[str, object], ...]
    collision_records: tuple[PersistenceCollisionRecord, ...]
    collision_record_sha256: str

    def __post_init__(self) -> None:
        counts = (
            self.component_count,
            self.stateful_component_count,
            self.stateless_component_count,
            self.stateful_native_identity_count,
            self.stateful_persistence_stream_count,
            self.collision_native_identity_count,
            self.independent_profile_collision_count,
            self.owner_review_collision_count,
        )
        for index, value in enumerate(counts):
            _nonnegative_int(value, field=f"Collision census count {index}")
        if self.stateful_component_count + self.stateless_component_count != (
            self.component_count
        ):
            raise ContractValidationError(
                "Collision census component accounting differs"
            )
        if len(self.collision_records) != self.collision_native_identity_count:
            raise ContractValidationError(
                "Collision census record accounting differs"
            )
        if (
            self.independent_profile_collision_count
            + self.owner_review_collision_count
            != self.collision_native_identity_count
        ):
            raise ContractValidationError(
                "Collision census classification accounting differs"
            )
        expected = _canonical_sha256(
            [record.canonical_payload() for record in self.collision_records]
        )
        if expected != self.collision_record_sha256:
            raise ContractValidationError("Collision census digest differs")

    @property
    def safe_for_training(self) -> bool:
        return self.owner_review_collision_count == 0

    def canonical_payload(self, *, example_limit: int = 16) -> dict[str, object]:
        limit = _nonnegative_int(example_limit, field="Collision example limit")
        return {
            "audit_version": PERSISTENCE_COLLISION_AUDIT_VERSION,
            "audit_policy_id": PERSISTENCE_COLLISION_AUDIT_POLICY_ID,
            "persistence_stream_policy_id": PERSISTENCE_STREAM_POLICY_ID,
            "component_count": self.component_count,
            "stateful_component_count": self.stateful_component_count,
            "stateless_component_count": self.stateless_component_count,
            "stateful_native_identity_count": self.stateful_native_identity_count,
            "stateful_persistence_stream_count": (
                self.stateful_persistence_stream_count
            ),
            "collision_native_identity_count": (
                self.collision_native_identity_count
            ),
            "independent_profile_collision_count": (
                self.independent_profile_collision_count
            ),
            "owner_review_collision_count": self.owner_review_collision_count,
            "safe_for_training": self.safe_for_training,
            "component_inventory_summaries": [
                dict(value) for value in self.component_inventory_summaries
            ],
            "collision_record_sha256": self.collision_record_sha256,
            "collision_record_examples": [
                value.canonical_payload()
                for value in self.collision_records[:limit]
            ],
            "collision_record_examples_truncated": (
                len(self.collision_records) > limit
            ),
        }


def _classify_collision(
    streams: Sequence[PersistenceStreamKey],
) -> tuple[PersistenceCollisionCategory, str]:
    stream_set = set(streams)
    if (
        all(key.dataset_id == "V2X-Real" for key in stream_set)
        and all(key.product_id == "full_lidar_cameras" for key in stream_set)
        and {
            (key.training_component_id, key.observation_profile_id)
            for key in stream_set
        }
        <= _V2X_REAL_INDEPENDENT_PROFILE_BINDINGS
    ):
        return (
            PersistenceCollisionCategory.INDEPENDENT_TRAINING_PROFILES,
            "owner-approved independent V2X-Real IC/I2I/VC/V2V observation profiles",
        )
    return (
        PersistenceCollisionCategory.REQUIRES_OWNER_REVIEW,
        "no approved shared or independent cross-component chronology classification",
    )


def audit_component_persistence_collisions(
    inventories: Iterable[ComponentPersistenceInventory],
    *,
    expected_component_ids: Sequence[str] | None = None,
) -> PersistenceCollisionCensus:
    """Census all supplied components and stop on an unknown stateful collision."""

    items = tuple(sorted(inventories, key=lambda value: value.component_id))
    component_ids = tuple(item.component_id for item in items)
    if len(component_ids) != len(set(component_ids)):
        raise ContractValidationError(
            "Persistence collision census has duplicate components"
        )
    if expected_component_ids is not None and set(component_ids) != set(
        expected_component_ids
    ):
        raise ContractValidationError(
            "Persistence collision census does not cover the complete component set"
        )
    grouped: dict[NativeSequenceKey, list[PersistenceStreamKey]] = {}
    for inventory in items:
        if not inventory.sequence_capable:
            continue
        for uid in inventory.native_sequence_uids:
            # The loop already iterates the inventory's exact sorted tuple;
            # construct directly to keep the complete 147k-sequence census
            # linear rather than repeating tuple membership scans.
            key = PersistenceStreamKey(
                dataset_id=inventory.dataset_id,
                product_id=inventory.product_id,
                split=inventory.split,
                native_sequence_uid=uid,
                training_component_id=inventory.component_id,
                observation_profile_id=inventory.observation_profile_id,
            )
            grouped.setdefault(key.native_sequence_key, []).append(key)
    records: list[PersistenceCollisionRecord] = []
    for native_key, raw_streams in sorted(grouped.items()):
        streams = tuple(sorted(set(raw_streams)))
        if len(streams) < 2:
            continue
        category, rationale = _classify_collision(streams)
        records.append(
            PersistenceCollisionRecord(
                native_sequence_key=native_key,
                persistence_stream_keys=streams,
                category=category,
                rationale=rationale,
            )
        )
    ordered_records = tuple(records)
    census = PersistenceCollisionCensus(
        component_count=len(items),
        stateful_component_count=sum(item.sequence_capable for item in items),
        stateless_component_count=sum(not item.sequence_capable for item in items),
        stateful_native_identity_count=len(grouped),
        stateful_persistence_stream_count=sum(
            len(set(values)) for values in grouped.values()
        ),
        collision_native_identity_count=len(ordered_records),
        independent_profile_collision_count=sum(
            value.category
            is PersistenceCollisionCategory.INDEPENDENT_TRAINING_PROFILES
            for value in ordered_records
        ),
        owner_review_collision_count=sum(
            value.category is PersistenceCollisionCategory.REQUIRES_OWNER_REVIEW
            for value in ordered_records
        ),
        component_inventory_summaries=tuple(
            item.summary_payload() for item in items
        ),
        collision_records=ordered_records,
        collision_record_sha256=_canonical_sha256(
            [value.canonical_payload() for value in ordered_records]
        ),
    )
    if not census.safe_for_training:
        first = next(
            value
            for value in census.collision_records
            if value.category
            is PersistenceCollisionCategory.REQUIRES_OWNER_REVIEW
        )
        raise ContractValidationError(
            "Stateful cross-component native-sequence collision requires owner review: "
            f"{first.native_sequence_key.canonical_payload()}"
        )
    return census


__all__ = [
    "PERSISTENCE_COLLISION_AUDIT_POLICY_ID",
    "PERSISTENCE_COLLISION_AUDIT_VERSION",
    "PERSISTENCE_OCCURRENCE_REFERENCE_SCHEME",
    "PERSISTENCE_STREAM_CHECKPOINT_POLICY_ID",
    "PERSISTENCE_STREAM_CURSOR_POLICY_ID",
    "PERSISTENCE_STREAM_KEY_SCHEME",
    "PERSISTENCE_STREAM_KEY_VERSION",
    "PERSISTENCE_STREAM_OWNER_ASSIGNMENT_DIGEST_SCHEME",
    "PERSISTENCE_STREAM_POLICY_ID",
    "PERSISTENCE_STREAM_SNAPSHOT_BINDING_SCHEME",
    "ComponentPersistenceInventory",
    "NativeSequenceKey",
    "PersistenceCollisionCategory",
    "PersistenceCollisionCensus",
    "PersistenceCollisionRecord",
    "PersistenceOccurrenceRef",
    "PersistenceReferenceKind",
    "PersistenceStreamCursor",
    "PersistenceStreamKey",
    "assert_same_persistence_stream",
    "audit_component_persistence_collisions",
    "persistence_stream_owner_assignment_digest",
]
