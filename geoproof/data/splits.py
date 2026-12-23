"""Official split assignment with explicit manifest granularity."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from geoproof.contracts.v1_4_1 import (
    ManifestRecordGranularity,
    ProvenanceRef,
    SplitAssignmentProvenance,
    SplitSourceKind,
)
from geoproof.exceptions import SplitAssignmentError
from geoproof.overlays.engine import OverlayDocument, OverlayStage


@dataclass(frozen=True, slots=True)
class OfficialSplitManifest:
    assignment_key: str
    granularity: ManifestRecordGranularity
    assignments: Mapping[str, str]
    subset_memberships: Mapping[str, tuple[str, ...]]
    manifest_ref: ProvenanceRef
    manifest_sha256: str
    assignment_rule: str

    @classmethod
    def from_overlay(cls, document: OverlayDocument) -> "OfficialSplitManifest":
        if document.stage is not OverlayStage.SPLIT_ASSIGNMENT:
            raise SplitAssignmentError("Expected a split-assignment overlay")
        payload = document.payload
        try:
            granularity = ManifestRecordGranularity(
                str(payload["manifest_record_granularity"])
            )
            assignment_key = str(payload["assignment_key"])
            split_lists = payload["assignments"]
            source = payload["split_assignment_provenance"]
        except (KeyError, TypeError, ValueError) as error:
            raise SplitAssignmentError("Malformed official split overlay") from error
        if not isinstance(split_lists, Mapping) or not isinstance(source, Mapping):
            raise SplitAssignmentError("Malformed split assignments/provenance")
        flattened: dict[str, str] = {}
        memberships: dict[str, list[str]] = {}
        split_names = {str(split) for split in split_lists}
        for split, keys in sorted(split_lists.items()):
            if not isinstance(keys, (tuple, list)):
                raise SplitAssignmentError(f"Split {split!r} assignments are not a list")
            split_name = str(split)
            primary_split = _primary_split_name(split_name, split_names)
            for key in keys:
                key_text = str(key)
                existing = flattened.get(key_text)
                if existing is not None and existing != primary_split:
                    raise SplitAssignmentError(
                        f"Assignment key {key_text!r} appears in {existing!r} and {primary_split!r}"
                    )
                flattened[key_text] = primary_split
                if split_name != primary_split:
                    memberships.setdefault(key_text, []).append(split_name)
        sha256 = source.get("source_sha256")
        if not isinstance(sha256, str):
            raise SplitAssignmentError("Official split source has no SHA-256")
        reference = ProvenanceRef(
            source_id=str(source.get("repository", "official_manifest")),
            uri=str(source.get("source_url")) if source.get("source_url") else None,
            revision=str(source.get("commit")) if source.get("commit") else None,
            sha256=sha256,
        )
        return cls(
            assignment_key=assignment_key,
            granularity=granularity,
            assignments=flattened,
            subset_memberships={
                key: tuple(sorted(values)) for key, values in memberships.items()
            },
            manifest_ref=reference,
            manifest_sha256=sha256,
            assignment_rule=str(
                payload.get("duplicate_key_policy", "exact official manifest membership")
            ),
        )

    def resolve(self, *, raw_split: str, assignment_value: str) -> SplitAssignmentProvenance:
        assigned = self.assignments.get(assignment_value)
        return SplitAssignmentProvenance(
            assigned_split=assigned,
            raw_split=raw_split,
            source_kind=SplitSourceKind.OFFICIAL_MANIFEST,
            manifest_ref=self.manifest_ref,
            manifest_sha256=self.manifest_sha256,
            assignment_key=self.assignment_key,
            manifest_record_granularity=self.granularity,
            assignment_rule=self.assignment_rule,
            official=True,
            official_subset_memberships=self.subset_memberships.get(
                assignment_value, ()
            ),
        )


def native_directory_split(
    *, raw_split: str, granularity: ManifestRecordGranularity, assignment_key: str
) -> SplitAssignmentProvenance:
    """Record a native directory split without claiming an external manifest."""

    return SplitAssignmentProvenance(
        assigned_split=raw_split,
        raw_split=raw_split,
        source_kind=SplitSourceKind.DOWNLOAD_DIRECTORY,
        manifest_ref=None,
        manifest_sha256=None,
        assignment_key=assignment_key,
        manifest_record_granularity=granularity,
        assignment_rule="exact immutable release-directory membership",
        official=True,
        official_subset_memberships=(),
    )


def _primary_split_name(split: str, all_splits: set[str]) -> str:
    """Interpret names such as test_A as official subsets only when test exists."""

    prefix, separator, _suffix = split.partition("_")
    return prefix if separator and prefix in all_splits else split
