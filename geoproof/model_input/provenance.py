"""Compact deterministic routes from tensor rows back to canonical evidence."""

from __future__ import annotations

from dataclasses import asdict
from typing import Iterable

from geoproof.contracts.v1_5 import (
    CooperativeScene,
    ProvenanceRef,
    SupervisionOrigin,
    TrajectoryScene,
)
from geoproof.model_input.identity import stable_digest
from geoproof.model_input.types import (
    PayloadCompatibilityProvenance,
    ProvenanceRecord,
    ProvenanceTable,
)


class ProvenanceIndexBuilder:
    def __init__(self) -> None:
        self._records: list[ProvenanceRecord] = []
        self._indices: dict[str, int] = {}

    def add(self, record: ProvenanceRecord) -> int:
        key = stable_digest(asdict(record))
        if key not in self._indices:
            self._indices[key] = len(self._records)
            self._records.append(record)
        return self._indices[key]

    def freeze(self) -> ProvenanceTable:
        records = tuple(self._records)
        return ProvenanceTable(
            table_uid=f"geoproof-provenance-v1:{stable_digest(records)}",
            records=records,
        )


def _references(
    references: Iterable[ProvenanceRef],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    ordered = tuple(references)
    artifacts = tuple(
        sorted({reference.uri for reference in ordered if reference.uri is not None})
    )
    source_ids = tuple(sorted({reference.source_id for reference in ordered}))
    return artifacts, source_ids


def _cooperative_integrity(scene: CooperativeScene) -> tuple[str, ...]:
    return tuple(
        sorted(
            f"{item.exception_id}:{item.classification.value}:{item.action}"
            for item in scene.integrity_exceptions
        )
    )


def _trajectory_integrity(scene: TrajectoryScene) -> tuple[str, ...]:
    return tuple(
        sorted(
            f"{item.exception_id}:{item.classification.value}:{item.action}"
            for item in scene.integrity_exceptions
        )
    )


def cooperative_record(
    scene: CooperativeScene,
    *,
    canonical_uid: str,
    time_identity: str | None,
    time_seconds: float | None,
    agent_id: str | None,
    sensor_id: str | None,
    source_annotation_id: str | None,
    references: Iterable[ProvenanceRef],
    supervision_origin: SupervisionOrigin | None,
    payload_compatibility: PayloadCompatibilityProvenance | None = None,
) -> ProvenanceRecord:
    artifacts, source_ids = _references(references)
    return ProvenanceRecord(
        canonical_uid=canonical_uid,
        dataset_id=scene.provenance.dataset.dataset_id,
        split=scene.split or "__unassigned__",
        root_uid=scene.scene_uid,
        time_identity=time_identity,
        time_seconds=time_seconds,
        agent_id=agent_id,
        sensor_id=sensor_id,
        source_annotation_id=source_annotation_id,
        raw_artifacts=artifacts,
        source_ids=source_ids,
        integrity_dispositions=_cooperative_integrity(scene),
        supervision_origin=(
            supervision_origin.value if supervision_origin is not None else None
        ),
        payload_compatibility=payload_compatibility,
    )


def trajectory_record(
    scene: TrajectoryScene,
    *,
    canonical_uid: str,
    time_identity: str | None,
    time_seconds: float | None,
    source_annotation_id: str | None,
    references: Iterable[ProvenanceRef],
    supervision_origin: SupervisionOrigin | None,
) -> ProvenanceRecord:
    artifacts, source_ids = _references(references)
    return ProvenanceRecord(
        canonical_uid=canonical_uid,
        dataset_id=scene.provenance.dataset_id,
        split=scene.split,
        root_uid=scene.trajectory_scene_uid,
        time_identity=time_identity,
        time_seconds=time_seconds,
        agent_id=None,
        sensor_id=None,
        source_annotation_id=source_annotation_id,
        raw_artifacts=artifacts,
        source_ids=source_ids,
        integrity_dispositions=_trajectory_integrity(scene),
        supervision_origin=(
            supervision_origin.value if supervision_origin is not None else None
        ),
        payload_compatibility=None,
    )


__all__ = [
    "ProvenanceIndexBuilder",
    "cooperative_record",
    "trajectory_record",
]
