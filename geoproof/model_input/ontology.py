"""Versioned model ontology without erasing dataset-native class identity."""

from __future__ import annotations

from geoproof.model_input.types import (
    ClassMappingRecord,
    OntologyEntry,
    OntologyTable,
)


UNKNOWN_CLASS_ID = 0

_CANONICAL_CLASSES = (
    "__unknown__",
    "vehicle",
    "vehicle.car",
    "vehicle.van",
    "vehicle.truck",
    "vehicle.bus",
    "vehicle.trailer",
    "vehicle.emergency",
    "truck",
    "pedestrian",
    "vulnerable_road_user.pedestrian",
    "vulnerable_road_user.cyclist",
    "vulnerable_road_user.motorcyclist",
    "vulnerable_road_user.tricyclist",
    "vulnerable_road_user.barrowlist",
    "vulnerable_road_user.motorcycle",
    "vulnerable_road_user.bicycle",
    "dynamic_object.unknown_movable",
    "other",
)

_CLASS_TO_ID = {name: index for index, name in enumerate(_CANONICAL_CLASSES)}


class OntologyBuilder:
    def __init__(self, policy_id: str) -> None:
        self.policy_id = policy_id
        self._mappings: list[ClassMappingRecord] = []
        self._indices: dict[tuple[str, str, str, str], int] = {}

    def map(
        self,
        *,
        dataset_id: str,
        raw_class: str,
        canonical_class: str,
        source_mapping_policy: str,
    ) -> tuple[int, int]:
        model_class_id = _CLASS_TO_ID.get(canonical_class, UNKNOWN_CLASS_ID)
        key = (dataset_id, raw_class, canonical_class, source_mapping_policy)
        if key not in self._indices:
            self._indices[key] = len(self._mappings)
            self._mappings.append(
                ClassMappingRecord(
                    dataset_id=dataset_id,
                    raw_class=raw_class,
                    canonical_class=canonical_class,
                    model_class_id=model_class_id,
                    source_mapping_policy=source_mapping_policy,
                    model_mapping_policy=self.policy_id,
                )
            )
        return model_class_id, self._indices[key]

    def freeze(self) -> OntologyTable:
        entries = tuple(
            OntologyEntry(
                model_class_id=index,
                canonical_class=name,
                open_vocabulary_eligible=True,
            )
            for index, name in enumerate(_CANONICAL_CLASSES)
        )
        return OntologyTable(
            policy_id=self.policy_id,
            unknown_class_id=UNKNOWN_CLASS_ID,
            entries=entries,
            observed_mappings=tuple(self._mappings),
        )


def canonical_class_id(name: str) -> int:
    return _CLASS_TO_ID.get(name, UNKNOWN_CLASS_ID)


__all__ = [
    "OntologyBuilder",
    "UNKNOWN_CLASS_ID",
    "canonical_class_id",
]
