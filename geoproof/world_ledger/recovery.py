"""Authenticated, lossless World-Ledger capacity-policy migration.

Recovery never rewrites an existing checkpoint. The one-time checkpoint
migration first validates the canonical source snapshot under its frozen
fixed-capacity policy, then validates the exact same bytes under a separately
authenticated deterministic-growth policy. Individual states grow only when
they actually exhaust their current tier.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import gc
import hashlib
from typing import Mapping

import torch

from geoproof.exceptions import ContractValidationError
from geoproof.world_ledger.snapshot import (
    load_world_ledger_snapshot,
    serialize_world_ledger_snapshot,
)
from geoproof.world_ledger.types import WorldLedgerConfig


CAPACITY_POLICY_MIGRATION_ID = (
    "geoproof-world-ledger-lossless-on-demand-dual-capacity-recovery-v2"
)
CAPACITY_POLICY_CONTINUATION_ID = (
    "geoproof-world-ledger-authenticated-dynamic-policy-continuation-v1"
)


@dataclass(frozen=True, slots=True)
class CapacityPolicyMigrationEvidence:
    policy_id: str
    source_snapshot_sha256: str
    target_snapshot_sha256: str
    snapshot_size_bytes: int
    state_count: int
    state_capacity_histogram: tuple[tuple[int, int], ...]
    state_hypothesis_capacity_histogram: tuple[tuple[int, int], ...]
    initial_capacity: int
    strict_capacity_ceiling: int
    initial_hypothesis_capacity: int
    strict_hypothesis_capacity_ceiling: int
    source_bytes_preserved_exactly: bool
    entity_rows_preserved_without_reindexing: bool
    on_demand_growth_only: bool
    silent_drop_or_eviction_allowed: bool

    def to_dict(self) -> Mapping[str, object]:
        return asdict(self)


def _validate_policy_pair(
    source: WorldLedgerConfig, target: WorldLedgerConfig
) -> None:
    source_payload = asdict(source)
    target_payload = asdict(target)
    for field in (
        "world_slot_capacity_ceiling",
        "capacity_growth_policy",
        "hypothesis_capacity_ceiling",
        "hypothesis_capacity_growth_policy",
    ):
        source_payload.pop(field)
        target_payload.pop(field)
    if source_payload != target_payload:
        raise ContractValidationError(
            "Recovery-B may change only the World-Ledger strict capacity-growth policies"
        )
    world_growth = (
        target.effective_world_slot_capacity_ceiling
        > target.world_slot_capacity
    )
    hypothesis_growth = (
        target.effective_hypothesis_capacity_ceiling
        > target.hypothesis_capacity
    )
    if (
        source.effective_world_slot_capacity_ceiling != source.world_slot_capacity
        or source.capacity_growth_policy != "fixed_strict_capacity_v1"
        or source.effective_hypothesis_capacity_ceiling
        != source.hypothesis_capacity
        or source.hypothesis_capacity_growth_policy
        != "fixed_strict_hypothesis_capacity_v1"
        or target.world_slot_capacity != source.world_slot_capacity
        or target.hypothesis_capacity != source.hypothesis_capacity
        or not (world_growth or hypothesis_growth)
        or not source.strict_capacity
        or not target.strict_capacity
    ):
        raise ContractValidationError(
            "Recovery-B requires fixed-strict source and deterministic-strict "
            "target capacity policies"
        )


def authenticate_capacity_policy_migration(
    payload: bytes,
    *,
    source_config: WorldLedgerConfig,
    target_config: WorldLedgerConfig,
    device: torch.device | str = "cpu",
) -> tuple[bytes, CapacityPolicyMigrationEvidence]:
    """Validate a canonical snapshot and preserve every source byte exactly.

    The target policy permits a state to grow later, but migration itself does
    not pad unaffected streams. This matters for multi-gigabyte rank snapshots:
    eager padding would multiply checkpoint storage and memory without adding
    scientific information.
    """

    if not isinstance(payload, bytes):
        raise ContractValidationError("Recovery-B source snapshot must be bytes")
    _validate_policy_pair(source_config, target_config)
    source_batch = load_world_ledger_snapshot(
        payload, source_config, device=device
    )
    if serialize_world_ledger_snapshot(source_batch) != payload:
        raise ContractValidationError(
            "Recovery-B source snapshot did not preserve canonical bytes"
        )
    capacities: dict[int, int] = {}
    hypothesis_capacities: dict[int, int] = {}
    for state in source_batch.states:
        capacity = int(state.slot_valid.shape[0])
        hypothesis_capacity = int(state.hypothesis_valid.shape[1])
        capacities[capacity] = capacities.get(capacity, 0) + 1
        hypothesis_capacities[hypothesis_capacity] = (
            hypothesis_capacities.get(hypothesis_capacity, 0) + 1
        )
        if capacity != source_config.world_slot_capacity:
            raise ContractValidationError(
                "Recovery-B source contains a non-source capacity tier"
            )
        if hypothesis_capacity != source_config.hypothesis_capacity:
            raise ContractValidationError(
                "Recovery-B source contains a non-source hypothesis-capacity tier"
            )
    state_count = len(source_batch.states)
    del source_batch
    gc.collect()
    target_batch = load_world_ledger_snapshot(
        payload, target_config, device=device
    )
    if serialize_world_ledger_snapshot(target_batch) != payload:
        raise ContractValidationError(
            "Recovery-B target policy changed source World-Ledger state"
        )
    del target_batch
    gc.collect()
    digest = hashlib.sha256(payload).hexdigest()
    return payload, CapacityPolicyMigrationEvidence(
        policy_id=CAPACITY_POLICY_MIGRATION_ID,
        source_snapshot_sha256=digest,
        target_snapshot_sha256=digest,
        snapshot_size_bytes=len(payload),
        state_count=state_count,
        state_capacity_histogram=tuple(sorted(capacities.items())),
        state_hypothesis_capacity_histogram=tuple(
            sorted(hypothesis_capacities.items())
        ),
        initial_capacity=target_config.world_slot_capacity,
        strict_capacity_ceiling=(
            target_config.effective_world_slot_capacity_ceiling
        ),
        initial_hypothesis_capacity=target_config.hypothesis_capacity,
        strict_hypothesis_capacity_ceiling=(
            target_config.effective_hypothesis_capacity_ceiling
        ),
        source_bytes_preserved_exactly=True,
        entity_rows_preserved_without_reindexing=True,
        on_demand_growth_only=True,
        silent_drop_or_eviction_allowed=False,
    )


def authenticate_capacity_policy_continuation(
    payload: bytes,
    *,
    config: WorldLedgerConfig,
    device: torch.device | str = "cpu",
) -> tuple[bytes, CapacityPolicyMigrationEvidence]:
    """Authenticate exact bytes already governed by the recovered policy.

    A post-growth Recovery-B checkpoint can contain a mixture of the initial
    and expanded capacity tiers.  Re-publication under a new numerical/storage
    recovery lineage must accept only those declared tiers, round-trip the
    canonical bytes exactly, and make no further state mutation.
    """

    if not isinstance(payload, bytes):
        raise ContractValidationError("Recovery-B source snapshot must be bytes")
    if (
        config.world_slot_capacity != 512
        or config.effective_world_slot_capacity_ceiling != 1024
        or config.capacity_growth_policy
        != "deterministic_double_to_strict_ceiling_v1"
        or config.hypothesis_capacity != 3
        or config.effective_hypothesis_capacity_ceiling != 5
        or config.hypothesis_capacity_growth_policy
        != "deterministic_next_approved_to_strict_ceiling_v1"
        or not config.strict_capacity
    ):
        raise ContractValidationError(
            "Recovery-B continuation requires the exact recovered dynamic policy"
        )
    batch = load_world_ledger_snapshot(payload, config, device=device)
    if serialize_world_ledger_snapshot(batch) != payload:
        raise ContractValidationError(
            "Recovery-B continuation snapshot did not preserve canonical bytes"
        )
    capacities: dict[int, int] = {}
    hypothesis_capacities: dict[int, int] = {}
    for state in batch.states:
        capacity = int(state.slot_valid.shape[0])
        hypothesis_capacity = int(state.hypothesis_valid.shape[1])
        if capacity not in {512, 1024}:
            raise ContractValidationError(
                "Recovery-B continuation contains an undeclared capacity tier"
            )
        if hypothesis_capacity not in {3, 5}:
            raise ContractValidationError(
                "Recovery-B continuation contains an undeclared hypothesis tier"
            )
        capacities[capacity] = capacities.get(capacity, 0) + 1
        hypothesis_capacities[hypothesis_capacity] = (
            hypothesis_capacities.get(hypothesis_capacity, 0) + 1
        )
    state_count = len(batch.states)
    del batch
    gc.collect()
    digest = hashlib.sha256(payload).hexdigest()
    return payload, CapacityPolicyMigrationEvidence(
        policy_id=CAPACITY_POLICY_CONTINUATION_ID,
        source_snapshot_sha256=digest,
        target_snapshot_sha256=digest,
        snapshot_size_bytes=len(payload),
        state_count=state_count,
        state_capacity_histogram=tuple(sorted(capacities.items())),
        state_hypothesis_capacity_histogram=tuple(
            sorted(hypothesis_capacities.items())
        ),
        initial_capacity=config.world_slot_capacity,
        strict_capacity_ceiling=config.effective_world_slot_capacity_ceiling,
        initial_hypothesis_capacity=config.hypothesis_capacity,
        strict_hypothesis_capacity_ceiling=(
            config.effective_hypothesis_capacity_ceiling
        ),
        source_bytes_preserved_exactly=True,
        entity_rows_preserved_without_reindexing=True,
        on_demand_growth_only=True,
        silent_drop_or_eviction_allowed=False,
    )


__all__ = [
    "CAPACITY_POLICY_MIGRATION_ID",
    "CAPACITY_POLICY_CONTINUATION_ID",
    "CapacityPolicyMigrationEvidence",
    "authenticate_capacity_policy_continuation",
    "authenticate_capacity_policy_migration",
]
