"""Deterministic logical-to-physical payload-root resolution."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from geoproof.contracts.v1_4_1 import PayloadRootOverride, ProvenanceRef
from geoproof.exceptions import PayloadRootResolutionError


@dataclass(frozen=True, slots=True)
class RegisteredPayloadRoot:
    physical_root: str | Path
    source_dataset_id: str
    observed_inventory_digest: str | None
    shared_with_dataset_ids: tuple[str, ...] = ()
    shared_identity_provenance: ProvenanceRef | None = None

    def resolved_path(self) -> Path:
        return Path(self.physical_root).resolve()


class PayloadRootResolver:
    def __init__(
        self,
        target_dataset_id: str,
        base_roots: Mapping[str, RegisteredPayloadRoot],
        overrides: tuple[PayloadRootOverride, ...] = (),
        registered_override_roots: tuple[RegisteredPayloadRoot, ...] = (),
    ) -> None:
        if not target_dataset_id:
            raise PayloadRootResolutionError("A target dataset ID is required")
        self._target_dataset_id = target_dataset_id
        self._base_roots = dict(base_roots)
        self._overrides = overrides
        all_registrations = tuple(base_roots.values()) + registered_override_roots
        self._registered = {
            registration.resolved_path(): registration
            for registration in all_registrations
        }
        if len(self._registered) != len(all_registrations):
            raise PayloadRootResolutionError(
                "Every physical payload root must have one unambiguous registration"
            )

    def resolve(
        self,
        logical_role: str,
        *,
        split: str | None,
        variant: str | None,
    ) -> Path:
        matches = [
            item
            for item in self._overrides
            if item.logical_role == logical_role
            and (item.applies_to_split is None or item.applies_to_split == split)
            and (item.applies_to_variant is None or item.applies_to_variant == variant)
        ]
        if matches:
            highest = max(item.priority for item in matches)
            winners = [item for item in matches if item.priority == highest]
            if len(winners) != 1:
                details = ", ".join(item.physical_root for item in winners)
                raise PayloadRootResolutionError(
                    f"Ambiguous {logical_role!r} payload roots at priority "
                    f"{highest}: {details}"
                )
            winner = winners[0]
            path = Path(winner.physical_root).resolve()
            registration = self._require_registration(path)
            self._validate_identity(registration, winner.expected_inventory_digest)
            return path
        try:
            registration = self._base_roots[logical_role]
        except KeyError as error:
            raise PayloadRootResolutionError(
                f"No declared payload root for logical role {logical_role!r}"
            ) from error
        self._validate_identity(registration, None)
        return registration.resolved_path()

    def _require_registration(self, path: Path) -> RegisteredPayloadRoot:
        try:
            return self._registered[path]
        except KeyError as error:
            raise PayloadRootResolutionError(
                f"Override target {path} has no declared dataset ownership/inventory registration"
            ) from error

    def _validate_identity(
        self,
        registration: RegisteredPayloadRoot,
        expected_inventory_digest: str | None,
    ) -> None:
        observed = registration.observed_inventory_digest
        if expected_inventory_digest is not None and observed != expected_inventory_digest:
            raise PayloadRootResolutionError(
                "Payload-root inventory digest does not match the override declaration"
            )
        if registration.source_dataset_id == self._target_dataset_id:
            return
        if (
            self._target_dataset_id not in registration.shared_with_dataset_ids
            or registration.shared_identity_provenance is None
            or expected_inventory_digest is None
            or observed is None
        ):
            raise PayloadRootResolutionError(
                f"Cross-dataset payload substitution from {registration.source_dataset_id!r} "
                f"to {self._target_dataset_id!r} lacks authoritative shared-identity "
                "provenance and a verified inventory digest"
            )
