"""Deterministic distributed sampling and sequence ownership for Milestone 2E.

This module is orchestration-only.  It wraps the frozen Milestone 2D typed-root
mixture scheduler without changing component weights, target availability, or
objective semantics.  It deliberately does not import ``torch.distributed`` so
the plan can be reproduced and audited before a process group exists.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import StrEnum
import hashlib
import json
import math
from typing import Mapping, Sequence

from geoproof.exceptions import ContractValidationError
from geoproof.task_heads.types import BatchRootType
from geoproof.training.mixture import TypedRootMixtureScheduler
from geoproof.training.persistence_stream import (
    PERSISTENCE_STREAM_POLICY_ID,
    PersistenceStreamKey,
)


DISTRIBUTED_SAMPLING_VERSION = "0.1.0"
DISTRIBUTED_SAMPLING_POLICY_ID = "geoproof-m2e-distributed-sampling-v1"
OWNER_RANK_SCHEME = "sha256_persistence_stream_affinity_mod_world_size_v1"
SEQUENCE_ORDER_SCHEME = "sha256_persistence_stream_group_order_round_robin_v1"
INTERVENTION_SEED_SCHEME = "sha256_rank_independent_intervention_seed63_v1"

_DRAW_DOMAIN = "geoproof.m2e.global_mixture_draw.v1"
_OWNER_DOMAIN = "geoproof.m2e.sequence_owner.v1"
_ORDER_DOMAIN = "geoproof.m2e.sequence_group_order.v1"
_CATALOG_DOMAIN = "geoproof.m2e.sample_catalog.v1"
_ASSIGNMENT_DOMAIN = "geoproof.m2e.owner_assignment.v1"
_PARTITION_DOMAIN = "geoproof.m2e.ordered_partition.v1"
_USED_DOMAIN = "geoproof.m2e.used_samples.v1"
_DROPPED_DOMAIN = "geoproof.m2e.dropped_samples.v1"
_PLAN_DOMAIN = "geoproof.m2e.rank_epoch_plan.v1"
_RESET_DOMAIN = "geoproof.m2e.rank_sampler_reset_identity.v1"
_INTERVENTION_DOMAIN = "geoproof.m2e.intervention_seed.v1"


def _canonical_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).encode("utf-8")


def _digest(domain: str, value: object) -> str:
    return hashlib.sha256(
        _canonical_bytes({"domain": domain, "payload": value})
    ).hexdigest()


def _require_nonnegative_int(value: object, *, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ContractValidationError(f"{label} must be a nonnegative integer")
    return value


def _require_positive_int(value: object, *, label: str) -> int:
    result = _require_nonnegative_int(value, label=label)
    if result == 0:
        raise ContractValidationError(f"{label} must be positive")
    return result


def _require_identity(value: object, *, label: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ContractValidationError(f"{label} is incomplete")
    return value


def _require_digest(value: object, *, label: str) -> str:
    text = _require_identity(value, label=label)
    if len(text) != 64 or any(character not in "0123456789abcdef" for character in text):
        raise ContractValidationError(f"{label} is malformed")
    return text


@dataclass(frozen=True, order=True, slots=True)
class DistributedSequenceKey:
    """Exact native sequence provenance (not a mutable-state namespace)."""

    dataset_id: str
    split: str
    sequence_uid: str

    def __post_init__(self) -> None:
        _require_identity(self.dataset_id, label="Dataset identity")
        _require_identity(self.split, label="Split identity")
        _require_identity(self.sequence_uid, label="Sequence identity")

    def canonical_payload(self) -> Mapping[str, str]:
        return {
            "dataset_id": self.dataset_id,
            "split": self.split,
            "native_sequence_uid": self.sequence_uid,
        }


@dataclass(frozen=True, slots=True)
class DistributedSampleRef:
    """One immutable native window eligible for a distributed rank plan."""

    component_id: str
    root_type: BatchRootType
    dataset_id: str
    product_id: str
    observation_profile_id: str
    split: str
    sequence_uid: str
    sample_uid: str
    chronological_index: int

    def __post_init__(self) -> None:
        _require_identity(self.component_id, label="Mixture component identity")
        if not isinstance(self.root_type, BatchRootType):
            raise ContractValidationError("Distributed sample root type is invalid")
        _require_identity(self.product_id, label="Product identity")
        _require_identity(
            self.observation_profile_id, label="Observation profile identity"
        )
        _require_identity(self.sample_uid, label="Sample identity")
        _require_nonnegative_int(
            self.chronological_index, label="Authoritative chronological index"
        )
        # Constructing the key performs the exact dataset/split/sequence checks.
        _ = self.sequence_key

    @property
    def sequence_key(self) -> DistributedSequenceKey:
        """Native sequence provenance retained without component namespacing."""

        return DistributedSequenceKey(
            dataset_id=self.dataset_id,
            split=self.split,
            sequence_uid=self.sequence_uid,
        )

    @property
    def persistence_stream_key(self) -> PersistenceStreamKey:
        """Independent mutable-ledger stream for this component/profile."""

        return PersistenceStreamKey(
            dataset_id=self.dataset_id,
            product_id=self.product_id,
            split=self.split,
            native_sequence_uid=self.sequence_uid,
            training_component_id=self.component_id,
            observation_profile_id=self.observation_profile_id,
        )

    def canonical_payload(self) -> Mapping[str, object]:
        return {
            "component_id": self.component_id,
            "root_type": self.root_type.value,
            "dataset_id": self.dataset_id,
            "product_id": self.product_id,
            "observation_profile_id": self.observation_profile_id,
            "split": self.split,
            "native_sequence_uid": self.sequence_uid,
            "persistence_stream_policy_id": PERSISTENCE_STREAM_POLICY_ID,
            "persistence_stream_key": (
                self.persistence_stream_key.canonical_payload()
            ),
            "sample_uid": self.sample_uid,
            "chronological_index": self.chronological_index,
        }


@dataclass(frozen=True, slots=True)
class GlobalMixtureDraw:
    """Rank-independent M2D component selection for one global step."""

    mixture_version: str
    policy_id: str
    deterministic_seed: int
    global_step: int
    component_id: str
    root_type: BatchRootType
    normalized_probability: float
    eligible_component_ids: tuple[str, ...]
    draw_digest: str

    def __post_init__(self) -> None:
        _require_identity(self.mixture_version, label="Mixture version")
        _require_identity(self.policy_id, label="Mixture policy identity")
        _require_identity(self.component_id, label="Mixture component identity")
        _require_nonnegative_int(self.deterministic_seed, label="Mixture seed")
        _require_nonnegative_int(self.global_step, label="Global step")
        if not isinstance(self.root_type, BatchRootType):
            raise ContractValidationError("Global draw root type is invalid")
        if (
            not math.isfinite(self.normalized_probability)
            or not 0.0 < self.normalized_probability <= 1.0
        ):
            raise ContractValidationError("Global draw probability is invalid")
        if (
            not self.eligible_component_ids
            or tuple(sorted(set(self.eligible_component_ids)))
            != self.eligible_component_ids
            or self.component_id not in self.eligible_component_ids
        ):
            raise ContractValidationError("Global draw eligibility is invalid")
        _require_digest(self.draw_digest, label="Global draw digest")

    def canonical_payload(self) -> Mapping[str, object]:
        return {
            "mixture_version": self.mixture_version,
            "policy_id": self.policy_id,
            "deterministic_seed": self.deterministic_seed,
            "global_step": self.global_step,
            "component_id": self.component_id,
            "root_type": self.root_type.value,
            "normalized_probability": self.normalized_probability,
            "eligible_component_ids": list(self.eligible_component_ids),
        }


def draw_global_component(
    scheduler: TypedRootMixtureScheduler,
    global_step: int,
    *,
    eligible_component_ids: Sequence[str] | None = None,
    root_type: BatchRootType | None = None,
) -> GlobalMixtureDraw:
    """Draw one component/root identically on every rank.

    Rank, world size, device, and local cursor are intentionally absent.  The
    underlying component probabilities and eligibility remain exactly those of
    ``TypedRootMixtureScheduler``.
    """

    selection = scheduler.select(
        global_step,
        eligible_component_ids=eligible_component_ids,
        root_type=root_type,
    )
    payload: dict[str, object] = {
        "mixture_version": selection.mixture_version,
        "policy_id": selection.policy_id,
        "deterministic_seed": selection.deterministic_seed,
        "global_step": selection.global_step,
        "component_id": selection.component.component_id,
        "root_type": selection.component.root_type.value,
        "normalized_probability": selection.normalized_probability,
        "eligible_component_ids": list(selection.eligible_component_ids),
    }
    return GlobalMixtureDraw(
        mixture_version=selection.mixture_version,
        policy_id=selection.policy_id,
        deterministic_seed=selection.deterministic_seed,
        global_step=selection.global_step,
        component_id=selection.component.component_id,
        root_type=selection.component.root_type,
        normalized_probability=selection.normalized_probability,
        eligible_component_ids=selection.eligible_component_ids,
        draw_digest=_digest(_DRAW_DOMAIN, payload),
    )


def stable_owner_rank(
    persistence_stream_key: PersistenceStreamKey,
    *,
    world_size: int,
    owner_seed: int,
) -> int:
    """Map one exact persistence-stream namespace to one stable owner rank."""

    if not isinstance(persistence_stream_key, PersistenceStreamKey):
        raise ContractValidationError(
            "Owner mapping requires an exact persistence-stream key"
        )
    size = _require_positive_int(world_size, label="World size")
    seed = _require_nonnegative_int(owner_seed, label="Owner seed")
    digest = _digest(
        _OWNER_DOMAIN,
        {
            "scheme": OWNER_RANK_SCHEME,
            "owner_seed": seed,
            "persistence_stream_key": (
                persistence_stream_key.canonical_payload()
            ),
        },
    )
    return int(digest, 16) % size


class LastBatchPolicy(StrEnum):
    """Explicit synchronized handling for incomplete rank-local tails."""

    DROP_SYNCHRONIZED_TAIL = "drop_synchronized_unique_tail_v1"
    ERROR_ON_INCOMPLETE = "error_on_incomplete_v1"
    EXACT_DENOMINATOR_AWARE_UNEVEN = (
        "exact_denominator_aware_unique_uneven_v1"
    )


class SequenceStateAction(StrEnum):
    RESET = "reset"
    CONTINUE = "continue"


@dataclass(frozen=True, slots=True)
class SequenceStateBoundary:
    """Proof that one window resets or continues its exact persistent stream."""

    sample_uid: str
    persistence_stream_key: PersistenceStreamKey
    chronological_index: int
    action: SequenceStateAction
    previous_chronological_index: int | None

    def __post_init__(self) -> None:
        _require_identity(self.sample_uid, label="Boundary sample identity")
        _require_nonnegative_int(
            self.chronological_index, label="Boundary chronological index"
        )
        if not isinstance(self.persistence_stream_key, PersistenceStreamKey):
            raise ContractValidationError(
                "State boundary requires an exact persistence-stream key"
            )
        if self.action is SequenceStateAction.RESET:
            if self.previous_chronological_index is not None:
                raise ContractValidationError("Reset boundary cannot name a prior index")
        elif self.action is SequenceStateAction.CONTINUE:
            if (
                self.previous_chronological_index is None
                or isinstance(self.previous_chronological_index, bool)
                or not isinstance(self.previous_chronological_index, int)
                or self.previous_chronological_index < 0
                or self.previous_chronological_index >= self.chronological_index
            ):
                raise ContractValidationError("Continuation boundary is not chronological")
        else:
            raise ContractValidationError("Sequence state action is invalid")


@dataclass(frozen=True, slots=True)
class RankLocalBatch:
    batch_index: int
    samples: tuple[DistributedSampleRef, ...]
    state_boundaries: tuple[SequenceStateBoundary, ...]

    def __post_init__(self) -> None:
        _require_nonnegative_int(self.batch_index, label="Local batch index")
        if len(self.samples) != len(self.state_boundaries):
            raise ContractValidationError("Rank-local batch boundary accounting is invalid")
        if tuple(item.sample_uid for item in self.samples) != tuple(
            item.sample_uid for item in self.state_boundaries
        ):
            raise ContractValidationError("Rank-local batch boundary identities differ")
        stream_keys = tuple(item.persistence_stream_key for item in self.samples)
        if len(stream_keys) != len(set(stream_keys)):
            raise ContractValidationError(
                "A rank-local batch cannot contain duplicate persistent streams"
            )
        if stream_keys != tuple(
            item.persistence_stream_key for item in self.state_boundaries
        ):
            raise ContractValidationError(
                "Rank-local batch persistence-stream boundaries differ"
            )

    @property
    def is_empty(self) -> bool:
        """Whether this is an explicit synchronized no-sample rank slot."""

        return not self.samples


@dataclass(frozen=True, slots=True)
class DistributedSamplingDiagnostics:
    """Exact accounting for one globally synchronized component plan."""

    sampling_version: str
    component_id: str
    root_type: BatchRootType
    global_step: int
    epoch: int
    world_size: int
    local_batch_size: int
    last_batch_policy: LastBatchPolicy
    catalog_sample_count: int
    catalog_sequence_count: int
    rank_owned_sample_counts: tuple[int, ...]
    rank_owned_sequence_counts: tuple[int, ...]
    rank_candidate_local_batch_counts: tuple[int, ...]
    rank_used_sample_counts: tuple[int, ...]
    rank_structural_tail_sample_counts: tuple[int, ...]
    rank_synchronization_drop_sample_counts: tuple[int, ...]
    rank_dropped_sample_counts: tuple[int, ...]
    synchronized_local_batch_count: int
    used_unique_sample_count: int
    dropped_unique_sample_count: int
    empty_owner_rank_count: int
    min_owned_samples: int
    max_owned_samples: int
    owned_sample_spread: int
    max_to_min_owned_sample_ratio: float | None
    catalog_digest: str
    owner_assignment_digest: str
    ordered_partition_digest: str
    used_sample_digest: str
    dropped_sample_digest: str
    plan_digest: str
    # Populated only by the opt-in denominator-aware uneven policy.  Empty
    # tuples preserve the legacy DROP/ERROR diagnostic representation.
    rank_empty_local_batch_counts: tuple[int, ...] = ()
    empty_local_batch_occurrence_count: int = 0
    active_rank_counts_by_occurrence: tuple[int, ...] = ()
    empty_rank_counts_by_occurrence: tuple[int, ...] = ()
    realized_global_sample_counts_by_occurrence: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if self.sampling_version != DISTRIBUTED_SAMPLING_VERSION:
            raise ContractValidationError("Distributed diagnostics version mismatch")
        _require_identity(self.component_id, label="Diagnostics component identity")
        if not isinstance(self.root_type, BatchRootType):
            raise ContractValidationError("Diagnostics root type is invalid")
        _require_nonnegative_int(self.global_step, label="Diagnostics global step")
        _require_nonnegative_int(self.epoch, label="Diagnostics epoch")
        size = _require_positive_int(self.world_size, label="Diagnostics world size")
        batch_size = _require_positive_int(
            self.local_batch_size, label="Diagnostics local batch size"
        )
        if not isinstance(self.last_batch_policy, LastBatchPolicy):
            raise ContractValidationError("Diagnostics last-batch policy is invalid")
        count_fields = (
            self.rank_owned_sample_counts,
            self.rank_owned_sequence_counts,
            self.rank_candidate_local_batch_counts,
            self.rank_used_sample_counts,
            self.rank_structural_tail_sample_counts,
            self.rank_synchronization_drop_sample_counts,
            self.rank_dropped_sample_counts,
        )
        if any(
            len(values) != size
            or any(
                isinstance(value, bool)
                or not isinstance(value, int)
                or value < 0
                for value in values
            )
            for values in count_fields
        ):
            raise ContractValidationError("Diagnostics rank accounting is malformed")
        if sum(self.rank_owned_sample_counts) != self.catalog_sample_count:
            raise ContractValidationError("Diagnostics catalog sample accounting differs")
        if sum(self.rank_owned_sequence_counts) != self.catalog_sequence_count:
            raise ContractValidationError("Diagnostics sequence accounting differs")
        if any(
            owned != used + dropped
            or dropped != structural + synchronization
            for owned, used, structural, synchronization, dropped in zip(
                self.rank_owned_sample_counts,
                self.rank_used_sample_counts,
                self.rank_structural_tail_sample_counts,
                self.rank_synchronization_drop_sample_counts,
                self.rank_dropped_sample_counts,
                strict=True,
            )
        ):
            raise ContractValidationError("Diagnostics used/drop accounting differs")
        synchronized = _require_nonnegative_int(
            self.synchronized_local_batch_count,
            label="Synchronized local batch count",
        )
        if self.last_batch_policy is LastBatchPolicy.EXACT_DENOMINATOR_AWARE_UNEVEN:
            if (
                len(self.rank_empty_local_batch_counts) != size
                or any(
                    isinstance(value, bool)
                    or not isinstance(value, int)
                    or value < 0
                    for value in self.rank_empty_local_batch_counts
                )
            ):
                raise ContractValidationError(
                    "Diagnostics uneven empty-rank accounting is malformed"
                )
            if any(
                candidate > synchronized
                or used != owned
                or (candidate == 0) != (used == 0)
                or (
                    candidate > 0
                    and not candidate <= used <= candidate * batch_size
                )
                or empty != synchronized - candidate
                for candidate, owned, used, empty in zip(
                    self.rank_candidate_local_batch_counts,
                    self.rank_owned_sample_counts,
                    self.rank_used_sample_counts,
                    self.rank_empty_local_batch_counts,
                    strict=True,
                )
            ):
                raise ContractValidationError(
                    "Diagnostics uneven synchronized usage differs"
                )
            if self.empty_local_batch_occurrence_count != sum(
                self.rank_empty_local_batch_counts
            ):
                raise ContractValidationError(
                    "Diagnostics uneven empty occurrence accounting differs"
                )
            if not (
                len(self.active_rank_counts_by_occurrence)
                == len(self.empty_rank_counts_by_occurrence)
                == len(self.realized_global_sample_counts_by_occurrence)
                == synchronized
            ):
                raise ContractValidationError(
                    "Diagnostics uneven per-occurrence accounting is malformed"
                )
            if any(
                isinstance(active, bool)
                or not isinstance(active, int)
                or active < 0
                or isinstance(empty, bool)
                or not isinstance(empty, int)
                or empty < 0
                or active + empty != size
                or (
                    (active == 0 and realized != 0)
                    or (
                        active > 0
                        and not active <= realized <= active * batch_size
                    )
                )
                for active, empty, realized in zip(
                    self.active_rank_counts_by_occurrence,
                    self.empty_rank_counts_by_occurrence,
                    self.realized_global_sample_counts_by_occurrence,
                    strict=True,
                )
            ):
                raise ContractValidationError(
                    "Diagnostics uneven per-occurrence usage differs"
                )
            if (
                sum(self.empty_rank_counts_by_occurrence)
                != self.empty_local_batch_occurrence_count
                or sum(self.realized_global_sample_counts_by_occurrence)
                != self.used_unique_sample_count
            ):
                raise ContractValidationError(
                    "Diagnostics uneven per-occurrence totals differ"
                )
        else:
            expected_used = synchronized * batch_size
            if any(count != expected_used for count in self.rank_used_sample_counts):
                raise ContractValidationError("Diagnostics synchronized usage differs")
            if any(
                candidate < synchronized or candidate * batch_size > owned
                for candidate, owned in zip(
                    self.rank_candidate_local_batch_counts,
                    self.rank_owned_sample_counts,
                    strict=True,
                )
            ):
                raise ContractValidationError(
                    "Diagnostics candidate batch accounting differs"
                )
            if (
                self.rank_empty_local_batch_counts
                or self.empty_local_batch_occurrence_count
                or self.active_rank_counts_by_occurrence
                or self.empty_rank_counts_by_occurrence
                or self.realized_global_sample_counts_by_occurrence
            ):
                raise ContractValidationError(
                    "Legacy last-batch policy acquired uneven-rank accounting"
                )
        if sum(self.rank_used_sample_counts) != self.used_unique_sample_count:
            raise ContractValidationError("Diagnostics unique used count differs")
        if sum(self.rank_dropped_sample_counts) != self.dropped_unique_sample_count:
            raise ContractValidationError("Diagnostics unique dropped count differs")
        minimum = min(self.rank_owned_sample_counts)
        maximum = max(self.rank_owned_sample_counts)
        if (
            self.empty_owner_rank_count
            != sum(count == 0 for count in self.rank_owned_sample_counts)
            or self.min_owned_samples != minimum
            or self.max_owned_samples != maximum
            or self.owned_sample_spread != maximum - minimum
        ):
            raise ContractValidationError("Diagnostics load-balance summary differs")
        expected_ratio = None if minimum == 0 else maximum / minimum
        if self.max_to_min_owned_sample_ratio != expected_ratio:
            raise ContractValidationError("Diagnostics load-balance ratio differs")
        for label, value in (
            ("Catalog digest", self.catalog_digest),
            ("Owner-assignment digest", self.owner_assignment_digest),
            ("Ordered-partition digest", self.ordered_partition_digest),
            ("Used-sample digest", self.used_sample_digest),
            ("Dropped-sample digest", self.dropped_sample_digest),
            ("Plan digest", self.plan_digest),
        ):
            _require_digest(value, label=label)

    def as_dict(self) -> Mapping[str, object]:
        payload: dict[str, object] = {
            "sampling_version": self.sampling_version,
            "sampling_policy_id": DISTRIBUTED_SAMPLING_POLICY_ID,
            "component_id": self.component_id,
            "root_type": self.root_type.value,
            "global_step": self.global_step,
            "epoch": self.epoch,
            "world_size": self.world_size,
            "local_batch_size": self.local_batch_size,
            "last_batch_policy": self.last_batch_policy.value,
            "catalog_sample_count": self.catalog_sample_count,
            "catalog_sequence_count": self.catalog_sequence_count,
            "rank_owned_sample_counts": list(self.rank_owned_sample_counts),
            "rank_owned_sequence_counts": list(self.rank_owned_sequence_counts),
            "rank_candidate_local_batch_counts": list(
                self.rank_candidate_local_batch_counts
            ),
            "rank_used_sample_counts": list(self.rank_used_sample_counts),
            "rank_structural_tail_sample_counts": list(
                self.rank_structural_tail_sample_counts
            ),
            "rank_synchronization_drop_sample_counts": list(
                self.rank_synchronization_drop_sample_counts
            ),
            "rank_dropped_sample_counts": list(self.rank_dropped_sample_counts),
            "synchronized_local_batch_count": self.synchronized_local_batch_count,
            "used_unique_sample_count": self.used_unique_sample_count,
            "dropped_unique_sample_count": self.dropped_unique_sample_count,
            "empty_owner_rank_count": self.empty_owner_rank_count,
            "min_owned_samples": self.min_owned_samples,
            "max_owned_samples": self.max_owned_samples,
            "owned_sample_spread": self.owned_sample_spread,
            "max_to_min_owned_sample_ratio": self.max_to_min_owned_sample_ratio,
            "catalog_digest": self.catalog_digest,
            "owner_assignment_digest": self.owner_assignment_digest,
            "ordered_partition_digest": self.ordered_partition_digest,
            "used_sample_digest": self.used_sample_digest,
            "dropped_sample_digest": self.dropped_sample_digest,
            "plan_digest": self.plan_digest,
            "measured_performance": False,
        }
        if self.last_batch_policy is LastBatchPolicy.EXACT_DENOMINATOR_AWARE_UNEVEN:
            payload["rank_empty_local_batch_counts"] = list(
                self.rank_empty_local_batch_counts
            )
            payload["empty_local_batch_occurrence_count"] = (
                self.empty_local_batch_occurrence_count
            )
            payload["active_local_batch_occurrence_count"] = sum(
                self.rank_candidate_local_batch_counts
            )
            payload["nominal_global_sample_count"] = (
                self.synchronized_local_batch_count
                * self.world_size
                * self.local_batch_size
            )
            payload["realized_global_sample_count"] = self.used_unique_sample_count
            payload["active_rank_counts_by_occurrence"] = list(
                self.active_rank_counts_by_occurrence
            )
            payload["empty_rank_counts_by_occurrence"] = list(
                self.empty_rank_counts_by_occurrence
            )
            payload["realized_global_sample_counts_by_occurrence"] = list(
                self.realized_global_sample_counts_by_occurrence
            )
        return payload


@dataclass(frozen=True, slots=True)
class RankEpochPlan:
    sampling_version: str
    draw: GlobalMixtureDraw
    epoch: int
    rank: int
    world_size: int
    local_batch_size: int
    owner_seed: int
    order_seed: int
    last_batch_policy: LastBatchPolicy
    local_batches: tuple[RankLocalBatch, ...]
    local_dropped_samples: tuple[DistributedSampleRef, ...]
    diagnostics: DistributedSamplingDiagnostics
    reset_identity: str

    def __post_init__(self) -> None:
        if self.sampling_version != DISTRIBUTED_SAMPLING_VERSION:
            raise ContractValidationError("Distributed sampling version mismatch")
        _require_nonnegative_int(self.epoch, label="Sampler epoch")
        size = _require_positive_int(self.world_size, label="World size")
        current_rank = _require_nonnegative_int(self.rank, label="Rank")
        if current_rank >= size:
            raise ContractValidationError("Rank must be inside world size")
        _require_positive_int(self.local_batch_size, label="Local batch size")
        _require_nonnegative_int(self.owner_seed, label="Owner seed")
        _require_nonnegative_int(self.order_seed, label="Order seed")
        if not isinstance(self.last_batch_policy, LastBatchPolicy):
            raise ContractValidationError("Last-batch policy is invalid")
        if len(self.local_batches) != self.diagnostics.synchronized_local_batch_count:
            raise ContractValidationError("Rank-local synchronized batch count differs")
        if tuple(batch.batch_index for batch in self.local_batches) != tuple(
            range(len(self.local_batches))
        ):
            raise ContractValidationError("Rank-local batch indices are not contiguous")
        if self.last_batch_policy is LastBatchPolicy.EXACT_DENOMINATOR_AWARE_UNEVEN:
            if any(
                not 0 <= len(batch.samples) <= self.local_batch_size
                for batch in self.local_batches
            ):
                raise ContractValidationError(
                    "Uneven rank-local batch cardinality is invalid"
                )
        elif any(
            len(batch.samples) != self.local_batch_size
            for batch in self.local_batches
        ):
            raise ContractValidationError("Rank-local batch cardinality is invalid")
        empty_count = sum(batch.is_empty for batch in self.local_batches)
        if self.last_batch_policy is LastBatchPolicy.EXACT_DENOMINATOR_AWARE_UNEVEN:
            if empty_count != self.diagnostics.rank_empty_local_batch_counts[
                current_rank
            ]:
                raise ContractValidationError(
                    "Rank-local empty batch accounting differs"
                )
        elif empty_count:
            raise ContractValidationError(
                "Legacy last-batch policy cannot emit empty local batches"
            )
        if (
            len(self.local_samples)
            != self.diagnostics.rank_used_sample_counts[current_rank]
            or len(self.local_dropped_samples)
            != self.diagnostics.rank_dropped_sample_counts[current_rank]
        ):
            raise ContractValidationError("Rank-local sample accounting differs")
        local_uids = tuple(sample.sample_uid for sample in self.local_samples)
        dropped_uids = tuple(
            sample.sample_uid for sample in self.local_dropped_samples
        )
        if (
            len(local_uids) != len(set(local_uids))
            or len(dropped_uids) != len(set(dropped_uids))
            or set(local_uids).intersection(dropped_uids)
        ):
            raise ContractValidationError("Rank-local sample partition is not unique")
        _require_digest(self.reset_identity, label="Plan reset identity")

    @property
    def local_samples(self) -> tuple[DistributedSampleRef, ...]:
        return tuple(sample for batch in self.local_batches for sample in batch.samples)


@dataclass(frozen=True, slots=True)
class SamplerCursorState:
    plan_reset_identity: str
    next_local_batch_index: int

    def __post_init__(self) -> None:
        _require_digest(self.plan_reset_identity, label="Cursor plan identity")
        _require_nonnegative_int(
            self.next_local_batch_index, label="Next local batch index"
        )


@dataclass(frozen=True, slots=True)
class PlanResetBoundary:
    reset_required: bool
    reasons: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.reset_required != bool(self.reasons):
            raise ContractValidationError("Plan reset reason accounting is invalid")


def _validate_catalog(
    draw: GlobalMixtureDraw,
    samples: Sequence[DistributedSampleRef],
) -> tuple[
    tuple[DistributedSampleRef, ...],
    dict[PersistenceStreamKey, tuple[DistributedSampleRef, ...]],
]:
    catalog = tuple(samples)
    if not catalog:
        raise ContractValidationError("Distributed sample catalog is empty")
    sample_uids: set[str] = set()
    groups: dict[PersistenceStreamKey, list[DistributedSampleRef]] = {}
    last_indices: dict[PersistenceStreamKey, int] = {}
    for sample in catalog:
        if not isinstance(sample, DistributedSampleRef):
            raise ContractValidationError("Distributed sample catalog entry is invalid")
        if sample.component_id != draw.component_id or sample.root_type is not draw.root_type:
            raise ContractValidationError(
                "Distributed sample catalog crosses the selected component/root"
            )
        if sample.sample_uid in sample_uids:
            raise ContractValidationError("Distributed sample UIDs must be globally unique")
        sample_uids.add(sample.sample_uid)
        key = sample.persistence_stream_key
        previous = last_indices.get(key)
        if previous is not None and sample.chronological_index <= previous:
            raise ContractValidationError(
                "Native windows must be strictly chronological within one persistence stream"
            )
        last_indices[key] = sample.chronological_index
        groups.setdefault(key, []).append(sample)
    return catalog, {key: tuple(value) for key, value in groups.items()}


def _sequence_order_key(
    key: PersistenceStreamKey,
    *,
    draw: GlobalMixtureDraw,
    epoch: int,
    order_seed: int,
) -> tuple[str, PersistenceStreamKey]:
    return (
        _digest(
            _ORDER_DOMAIN,
            {
                "scheme": SEQUENCE_ORDER_SCHEME,
                "order_seed": order_seed,
                "epoch": epoch,
                "component_id": draw.component_id,
                "root_type": draw.root_type.value,
                "persistence_stream_key": key.canonical_payload(),
            },
        ),
        key,
    )


def _distinct_sequence_batches(
    ordered_keys: Sequence[PersistenceStreamKey],
    groups: Mapping[PersistenceStreamKey, tuple[DistributedSampleRef, ...]],
    *,
    batch_size: int,
    include_partial_batches: bool = False,
) -> tuple[
    tuple[tuple[DistributedSampleRef, ...], ...],
    tuple[DistributedSampleRef, ...],
]:
    """Build batches with at most one window from each persistent stream.

    The queue contains every active sequence at most once.  Selected keys are
    re-appended only after the whole batch is formed, so duplicate current
    sequence states cannot enter one rank-local batch.  Legacy callers emit
    any remainder only into the deterministic dropped ordering; the explicit
    uneven caller emits unique partial 1..B batches until every row is used.
    """

    positions = {key: 0 for key in ordered_keys}
    queue = deque(ordered_keys)
    batches: list[tuple[DistributedSampleRef, ...]] = []
    emitted: list[DistributedSampleRef] = []
    while queue and (include_partial_batches or len(queue) >= batch_size):
        selected_count = min(batch_size, len(queue))
        selected = tuple(queue.popleft() for _ in range(selected_count))
        batch: list[DistributedSampleRef] = []
        for key in selected:
            index = positions[key]
            sample = groups[key][index]
            positions[key] = index + 1
            batch.append(sample)
        for key in selected:
            if positions[key] < len(groups[key]):
                queue.append(key)
        batches.append(tuple(batch))
        emitted.extend(batch)

    # Legacy DROP/ERROR preserve their exact full-batch-only behavior.  Under
    # the opt-in denominator-aware policy, the loop above emits every final
    # 1..B local batch instead, so no structural tail is silently dropped.
    while queue:
        active_count = len(queue)
        for _ in range(active_count):
            key = queue.popleft()
            index = positions[key]
            emitted.append(groups[key][index])
            positions[key] = index + 1
            if positions[key] < len(groups[key]):
                queue.append(key)
    return tuple(batches), tuple(emitted)


def build_rank_epoch_plan(
    *,
    draw: GlobalMixtureDraw,
    samples: Sequence[DistributedSampleRef],
    epoch: int,
    rank: int,
    world_size: int,
    local_batch_size: int,
    owner_seed: int,
    order_seed: int,
    last_batch_policy: LastBatchPolicy,
) -> RankEpochPlan:
    """Build one deterministic, sequence-affine synchronized rank plan.

    Windows are never hash-shuffled within a sequence.  The input catalog must
    present each exact persistent stream in strictly increasing native
    chronology.  Only complete stream groups are hash-ordered; groups are
    then interleaved round-robin while preserving each stream's order.
    """

    current_epoch = _require_nonnegative_int(epoch, label="Sampler epoch")
    size = _require_positive_int(world_size, label="World size")
    current_rank = _require_nonnegative_int(rank, label="Rank")
    if current_rank >= size:
        raise ContractValidationError("Rank must be inside world size")
    batch_size = _require_positive_int(local_batch_size, label="Local batch size")
    owner = _require_nonnegative_int(owner_seed, label="Owner seed")
    order = _require_nonnegative_int(order_seed, label="Order seed")
    if not isinstance(last_batch_policy, LastBatchPolicy):
        raise ContractValidationError("Last-batch policy must be explicit")

    catalog, groups = _validate_catalog(draw, samples)
    sequence_keys = tuple(sorted(groups))
    owners = {
        key: stable_owner_rank(key, world_size=size, owner_seed=owner)
        for key in sequence_keys
    }
    globally_ordered_keys = tuple(
        sorted(
            sequence_keys,
            key=lambda key: _sequence_order_key(
                key, draw=draw, epoch=current_epoch, order_seed=order
            ),
        )
    )
    keys_by_rank: list[list[PersistenceStreamKey]] = [[] for _ in range(size)]
    for key in globally_ordered_keys:
        keys_by_rank[owners[key]].append(key)
    candidate_batches_by_rank_and_order = tuple(
        _distinct_sequence_batches(
            tuple(keys_by_rank[owner_rank]),
            groups,
            batch_size=batch_size,
            include_partial_batches=(
                last_batch_policy
                is LastBatchPolicy.EXACT_DENOMINATOR_AWARE_UNEVEN
            ),
        )
        for owner_rank in range(size)
    )
    candidate_batches_by_rank = tuple(
        value[0] for value in candidate_batches_by_rank_and_order
    )
    ordered_by_rank = tuple(value[1] for value in candidate_batches_by_rank_and_order)
    owned_counts = tuple(len(items) for items in ordered_by_rank)
    owned_sequence_counts = tuple(len(keys) for keys in keys_by_rank)
    candidate_batch_counts = tuple(len(items) for items in candidate_batches_by_rank)
    candidate_used_counts = tuple(
        sum(len(batch) for batch in batches)
        for batches in candidate_batches_by_rank
    )

    if last_batch_policy is LastBatchPolicy.ERROR_ON_INCOMPLETE:
        if (
            len(set(candidate_batch_counts)) != 1
            or any(
                owned != candidate_used
                for owned, candidate_used in zip(
                    owned_counts, candidate_used_counts, strict=True
                )
            )
        ):
            raise ContractValidationError(
                "Explicit no-drop policy found unequal or incomplete rank-local tails"
            )
        synchronized_batches = candidate_batch_counts[0]
    elif last_batch_policy is LastBatchPolicy.EXACT_DENOMINATOR_AWARE_UNEVEN:
        # Every rank enters every synchronized occurrence.  A rank whose
        # owner-local candidates are exhausted receives an explicit empty
        # RankLocalBatch below; no sample is padded, repeated, or migrated.
        synchronized_batches = max(candidate_batch_counts)
    else:
        synchronized_batches = min(candidate_batch_counts)

    if last_batch_policy is LastBatchPolicy.EXACT_DENOMINATOR_AWARE_UNEVEN:
        selected_batches_by_rank = tuple(
            batches
            + ((),) * (synchronized_batches - len(batches))
            for batches in candidate_batches_by_rank
        )
    else:
        selected_batches_by_rank = tuple(
            batches[:synchronized_batches] for batches in candidate_batches_by_rank
        )
    used_by_rank = tuple(
        tuple(sample for batch in batches for sample in batch)
        for batches in selected_batches_by_rank
    )
    used_uid_sets = tuple(
        {sample.sample_uid for sample in items} for items in used_by_rank
    )
    dropped_by_rank = tuple(
        tuple(
            sample
            for sample in ordered_items
            if sample.sample_uid not in used_uid_sets[owner_rank]
        )
        for owner_rank, ordered_items in enumerate(ordered_by_rank)
    )
    used_counts = tuple(len(items) for items in used_by_rank)
    structural_tail_counts = tuple(
        owned - candidate_used
        for owned, candidate_used in zip(
            owned_counts, candidate_used_counts, strict=True
        )
    )
    synchronization_drop_counts = (
        (0,) * size
        if last_batch_policy is LastBatchPolicy.EXACT_DENOMINATOR_AWARE_UNEVEN
        else tuple(
            candidate_used - used
            for candidate_used, used in zip(
                candidate_used_counts, used_counts, strict=True
            )
        )
    )
    empty_local_batch_counts = (
        tuple(synchronized_batches - count for count in candidate_batch_counts)
        if last_batch_policy is LastBatchPolicy.EXACT_DENOMINATOR_AWARE_UNEVEN
        else ()
    )
    active_rank_counts_by_occurrence = (
        tuple(
            sum(count > occurrence for count in candidate_batch_counts)
            for occurrence in range(synchronized_batches)
        )
        if last_batch_policy is LastBatchPolicy.EXACT_DENOMINATOR_AWARE_UNEVEN
        else ()
    )
    empty_rank_counts_by_occurrence = (
        tuple(size - active for active in active_rank_counts_by_occurrence)
        if last_batch_policy is LastBatchPolicy.EXACT_DENOMINATOR_AWARE_UNEVEN
        else ()
    )
    realized_counts_by_occurrence = (
        tuple(
            sum(
                len(batches[occurrence])
                for batches in candidate_batches_by_rank
                if occurrence < len(batches)
            )
            for occurrence in range(synchronized_batches)
        )
        if last_batch_policy is LastBatchPolicy.EXACT_DENOMINATOR_AWARE_UNEVEN
        else ()
    )
    dropped_counts = tuple(len(items) for items in dropped_by_rank)
    used_uids = tuple(
        sample.sample_uid for items in used_by_rank for sample in items
    )
    dropped_uids = tuple(
        sample.sample_uid for items in dropped_by_rank for sample in items
    )
    if (
        len(set(used_uids)) != len(used_uids)
        or len(set(dropped_uids)) != len(dropped_uids)
        or set(used_uids).intersection(dropped_uids)
    ):
        raise ContractValidationError("Distributed sample partition is not unique")
    if len(used_uids) + len(dropped_uids) != len(catalog):
        raise ContractValidationError("Distributed sample accounting is incomplete")

    catalog_digest = _digest(
        _CATALOG_DOMAIN,
        [
            sample.canonical_payload()
            for sample in sorted(
                catalog,
                key=lambda item: (
                    item.persistence_stream_key,
                    item.chronological_index,
                    item.sample_uid,
                ),
            )
        ],
    )
    assignment_digest = _digest(
        _ASSIGNMENT_DOMAIN,
        [
            {
                "persistence_stream_key": key.canonical_payload(),
                "owner_rank": owners[key],
            }
            for key in sequence_keys
        ],
    )
    ordered_partition_digest = _digest(
        _PARTITION_DOMAIN,
        [
            {
                "rank": owner_rank,
                "sample_uids": [sample.sample_uid for sample in items],
            }
            for owner_rank, items in enumerate(ordered_by_rank)
        ],
    )
    used_digest = _digest(_USED_DOMAIN, list(used_uids))
    dropped_digest = _digest(_DROPPED_DOMAIN, list(dropped_uids))
    minimum = min(owned_counts)
    maximum = max(owned_counts)
    ratio = None if minimum == 0 else maximum / minimum
    plan_payload: dict[str, object] = {
        "sampling_version": DISTRIBUTED_SAMPLING_VERSION,
        "sampling_policy_id": DISTRIBUTED_SAMPLING_POLICY_ID,
        "draw_digest": draw.draw_digest,
        "component_id": draw.component_id,
        "root_type": draw.root_type.value,
        "epoch": current_epoch,
        "world_size": size,
        "local_batch_size": batch_size,
        "owner_seed": owner,
        "order_seed": order,
        "last_batch_policy": last_batch_policy.value,
        "catalog_digest": catalog_digest,
        "owner_assignment_digest": assignment_digest,
        "ordered_partition_digest": ordered_partition_digest,
        "synchronized_local_batch_count": synchronized_batches,
        "used_sample_digest": used_digest,
        "dropped_sample_digest": dropped_digest,
    }
    if last_batch_policy is LastBatchPolicy.EXACT_DENOMINATOR_AWARE_UNEVEN:
        plan_payload.update(
            {
                "rank_empty_local_batch_counts": list(empty_local_batch_counts),
                "empty_local_batch_occurrence_count": sum(
                    empty_local_batch_counts
                ),
                "nominal_global_sample_count": (
                    synchronized_batches * size * batch_size
                ),
                "realized_global_sample_count": len(used_uids),
                "active_rank_counts_by_occurrence": list(
                    active_rank_counts_by_occurrence
                ),
                "empty_rank_counts_by_occurrence": list(
                    empty_rank_counts_by_occurrence
                ),
                "realized_global_sample_counts_by_occurrence": list(
                    realized_counts_by_occurrence
                ),
            }
        )
    plan_digest = _digest(_PLAN_DOMAIN, plan_payload)
    diagnostics = DistributedSamplingDiagnostics(
        sampling_version=DISTRIBUTED_SAMPLING_VERSION,
        component_id=draw.component_id,
        root_type=draw.root_type,
        global_step=draw.global_step,
        epoch=current_epoch,
        world_size=size,
        local_batch_size=batch_size,
        last_batch_policy=last_batch_policy,
        catalog_sample_count=len(catalog),
        catalog_sequence_count=len(sequence_keys),
        rank_owned_sample_counts=owned_counts,
        rank_owned_sequence_counts=owned_sequence_counts,
        rank_candidate_local_batch_counts=candidate_batch_counts,
        rank_used_sample_counts=used_counts,
        rank_structural_tail_sample_counts=structural_tail_counts,
        rank_synchronization_drop_sample_counts=synchronization_drop_counts,
        rank_dropped_sample_counts=dropped_counts,
        synchronized_local_batch_count=synchronized_batches,
        used_unique_sample_count=len(used_uids),
        dropped_unique_sample_count=len(dropped_uids),
        empty_owner_rank_count=sum(count == 0 for count in owned_counts),
        min_owned_samples=minimum,
        max_owned_samples=maximum,
        owned_sample_spread=maximum - minimum,
        max_to_min_owned_sample_ratio=ratio,
        catalog_digest=catalog_digest,
        owner_assignment_digest=assignment_digest,
        ordered_partition_digest=ordered_partition_digest,
        used_sample_digest=used_digest,
        dropped_sample_digest=dropped_digest,
        plan_digest=plan_digest,
        rank_empty_local_batch_counts=empty_local_batch_counts,
        empty_local_batch_occurrence_count=sum(empty_local_batch_counts),
        active_rank_counts_by_occurrence=active_rank_counts_by_occurrence,
        empty_rank_counts_by_occurrence=empty_rank_counts_by_occurrence,
        realized_global_sample_counts_by_occurrence=realized_counts_by_occurrence,
    )

    prior_indices: dict[PersistenceStreamKey, int] = {}
    local_candidate_batches = selected_batches_by_rank[current_rank]
    local_batches_list: list[RankLocalBatch] = []
    for batch_index, samples_in_batch in enumerate(local_candidate_batches):
        boundaries: list[SequenceStateBoundary] = []
        for sample in samples_in_batch:
            previous = prior_indices.get(sample.persistence_stream_key)
            boundaries.append(
                SequenceStateBoundary(
                    sample_uid=sample.sample_uid,
                    persistence_stream_key=sample.persistence_stream_key,
                    chronological_index=sample.chronological_index,
                    action=(
                        SequenceStateAction.RESET
                        if previous is None
                        else SequenceStateAction.CONTINUE
                    ),
                    previous_chronological_index=previous,
                )
            )
            prior_indices[sample.persistence_stream_key] = (
                sample.chronological_index
            )
        local_batches_list.append(
            RankLocalBatch(
                batch_index=batch_index,
                samples=samples_in_batch,
                state_boundaries=tuple(boundaries),
            )
        )
    local_batches = tuple(local_batches_list)
    # A new global step with the same component/root and identical catalog is a
    # continuation, not a reset.  The draw digest remains in the audit plan
    # digest above, while the cursor/cache identity intentionally excludes the
    # draw's global-step-specific identity.
    reset_identity = _digest(
        _RESET_DOMAIN,
        {
            "sampling_version": DISTRIBUTED_SAMPLING_VERSION,
            "sampling_policy_id": DISTRIBUTED_SAMPLING_POLICY_ID,
            "mixture_version": draw.mixture_version,
            "policy_id": draw.policy_id,
            "deterministic_seed": draw.deterministic_seed,
            "component_id": draw.component_id,
            "root_type": draw.root_type.value,
            "normalized_probability": draw.normalized_probability,
            "eligible_component_ids": list(draw.eligible_component_ids),
            "epoch": current_epoch,
            "rank": current_rank,
            "world_size": size,
            "local_batch_size": batch_size,
            "owner_seed": owner,
            "order_seed": order,
            "last_batch_policy": last_batch_policy.value,
            "catalog_digest": catalog_digest,
            "owner_assignment_digest": assignment_digest,
            "ordered_partition_digest": ordered_partition_digest,
        },
    )
    return RankEpochPlan(
        sampling_version=DISTRIBUTED_SAMPLING_VERSION,
        draw=draw,
        epoch=current_epoch,
        rank=current_rank,
        world_size=size,
        local_batch_size=batch_size,
        owner_seed=owner,
        order_seed=order,
        last_batch_policy=last_batch_policy,
        local_batches=local_batches,
        local_dropped_samples=dropped_by_rank[current_rank],
        diagnostics=diagnostics,
        reset_identity=reset_identity,
    )


def plan_reset_boundary(
    previous: RankEpochPlan | None,
    current: RankEpochPlan,
) -> PlanResetBoundary:
    """Name boundaries that invalidate only the component-local sampler cursor.

    This result must never be used to clear the persistence-stream ledger
    cache.  Profile/component switches reset a plan cursor while inactive
    stream state remains resident and checkpointable.
    """

    if previous is None:
        return PlanResetBoundary(reset_required=True, reasons=("initialization",))
    reasons: list[str] = []
    comparisons = (
        (previous.epoch, current.epoch, "epoch"),
        (
            previous.draw.mixture_version,
            current.draw.mixture_version,
            "mixture_version",
        ),
        (previous.draw.policy_id, current.draw.policy_id, "policy_id"),
        (
            previous.draw.deterministic_seed,
            current.draw.deterministic_seed,
            "deterministic_seed",
        ),
        (previous.draw.component_id, current.draw.component_id, "component"),
        (previous.draw.root_type, current.draw.root_type, "root_type"),
        (
            previous.draw.normalized_probability,
            current.draw.normalized_probability,
            "normalized_probability",
        ),
        (
            previous.draw.eligible_component_ids,
            current.draw.eligible_component_ids,
            "eligible_components",
        ),
        (previous.rank, current.rank, "rank"),
        (previous.world_size, current.world_size, "world_size"),
        (previous.local_batch_size, current.local_batch_size, "local_batch_size"),
        (previous.owner_seed, current.owner_seed, "owner_seed"),
        (previous.order_seed, current.order_seed, "order_seed"),
        (
            previous.last_batch_policy,
            current.last_batch_policy,
            "last_batch_policy",
        ),
        (
            previous.diagnostics.catalog_digest,
            current.diagnostics.catalog_digest,
            "catalog",
        ),
        (
            previous.diagnostics.ordered_partition_digest,
            current.diagnostics.ordered_partition_digest,
            "ordered_partition",
        ),
    )
    reasons.extend(label for left, right, label in comparisons if left != right)
    if not reasons and previous.reset_identity != current.reset_identity:
        reasons.append("plan_identity")
    return PlanResetBoundary(reset_required=bool(reasons), reasons=tuple(reasons))


def initial_sampler_cursor(plan: RankEpochPlan) -> SamplerCursorState:
    return SamplerCursorState(
        plan_reset_identity=plan.reset_identity,
        next_local_batch_index=0,
    )


def validate_sampler_cursor(
    plan: RankEpochPlan,
    cursor: SamplerCursorState,
) -> int:
    if cursor.plan_reset_identity != plan.reset_identity:
        raise ContractValidationError("Sampler cursor crossed a reset boundary")
    if cursor.next_local_batch_index > len(plan.local_batches):
        raise ContractValidationError("Sampler cursor exceeds the local plan")
    return cursor.next_local_batch_index


def advance_sampler_cursor(
    plan: RankEpochPlan,
    cursor: SamplerCursorState,
) -> SamplerCursorState:
    index = validate_sampler_cursor(plan, cursor)
    if index >= len(plan.local_batches):
        raise ContractValidationError("Sampler cursor is already exhausted")
    return SamplerCursorState(
        plan_reset_identity=plan.reset_identity,
        next_local_batch_index=index + 1,
    )


def deterministic_intervention_seed(
    *,
    base_seed: int,
    draw: GlobalMixtureDraw,
    sample: DistributedSampleRef,
    intervention_id: str,
) -> int:
    """Derive a replay seed independent of rank, owner, order, and world size."""

    seed = _require_nonnegative_int(base_seed, label="Intervention base seed")
    identity = _require_identity(intervention_id, label="Intervention identity")
    if sample.component_id != draw.component_id or sample.root_type is not draw.root_type:
        raise ContractValidationError("Intervention sample differs from the global draw")
    digest = _digest(
        _INTERVENTION_DOMAIN,
        {
            "scheme": INTERVENTION_SEED_SCHEME,
            "base_seed": seed,
            "global_step": draw.global_step,
            "policy_id": draw.policy_id,
            "component_id": draw.component_id,
            "root_type": draw.root_type.value,
            "native_sequence": sample.sequence_key.canonical_payload(),
            "persistence_stream_key": (
                sample.persistence_stream_key.canonical_payload()
            ),
            "sample_uid": sample.sample_uid,
            "chronological_index": sample.chronological_index,
            "intervention_id": identity,
        },
    )
    return int(digest, 16) % (2**63)


__all__ = [
    "DISTRIBUTED_SAMPLING_VERSION",
    "DISTRIBUTED_SAMPLING_POLICY_ID",
    "INTERVENTION_SEED_SCHEME",
    "OWNER_RANK_SCHEME",
    "SEQUENCE_ORDER_SCHEME",
    "DistributedSampleRef",
    "DistributedSamplingDiagnostics",
    "DistributedSequenceKey",
    "GlobalMixtureDraw",
    "LastBatchPolicy",
    "PlanResetBoundary",
    "RankEpochPlan",
    "RankLocalBatch",
    "SamplerCursorState",
    "SequenceStateAction",
    "SequenceStateBoundary",
    "advance_sampler_cursor",
    "build_rank_epoch_plan",
    "deterministic_intervention_seed",
    "draw_global_component",
    "initial_sampler_cursor",
    "plan_reset_boundary",
    "stable_owner_rank",
    "validate_sampler_cursor",
]
