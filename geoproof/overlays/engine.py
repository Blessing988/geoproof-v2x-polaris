"""Fail-closed overlay loading, ordering, selectors, and policy decisions."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from types import MappingProxyType
from typing import Iterable, Mapping

from geoproof.contracts.serialization import file_sha256
from geoproof.contracts.v1_4_1 import (
    IntegrityClassification,
    IntegrityException,
    JSONValue,
    OverlayDigest,
    ProvenanceRef,
    ReviewStatus,
    freeze_json,
)
from geoproof.exceptions import OverlayValidationError


class OverlayStage(IntEnum):
    RAW_LAYOUT = 10
    PAYLOAD_ROOT = 20
    SOURCE_MANIFEST = 30
    SPLIT_ASSIGNMENT = 40
    RECEIVER_SELECTION = 50
    INTEGRITY = 60
    METADATA_ENCODING = 70
    DERIVED_OBSERVATION = 80
    GROUND_TRUTH = 90


_SCHEMA_STAGE = {
    "geoproof.split_override.v1": OverlayStage.SPLIT_ASSIGNMENT,
    "geoproof.integrity_override.v1": OverlayStage.INTEGRITY,
    "geoproof.metadata_encoding_policy.v1": OverlayStage.METADATA_ENCODING,
}


@dataclass(frozen=True, slots=True)
class OverlayDocument:
    path: Path
    schema_version: str
    overlay_id: str
    stage: OverlayStage
    dataset_id: str | None
    variant: str | None
    digest: OverlayDigest
    payload: Mapping[str, JSONValue]

    @classmethod
    def load(
        cls, path: str | Path, *, provenance_root: str | Path
    ) -> "OverlayDocument":
        source = Path(path).resolve()
        canonical_root = Path(provenance_root).resolve()
        try:
            canonical_source_path = source.relative_to(canonical_root).as_posix()
        except ValueError as error:
            raise OverlayValidationError(
                f"Overlay {source} is outside provenance root {canonical_root}"
            ) from error
        if canonical_source_path in ("", "."):
            raise OverlayValidationError(
                f"Overlay {source} must be a file below provenance root {canonical_root}"
            )
        try:
            payload = json.loads(source.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as error:
            raise OverlayValidationError(f"Cannot read overlay {source}: {error}") from error
        if not isinstance(payload, dict):
            raise OverlayValidationError(f"Overlay {source} must be a JSON object")
        schema_version = payload.get("schema_version")
        overlay_id = payload.get("overlay_id")
        if not isinstance(schema_version, str) or schema_version not in _SCHEMA_STAGE:
            raise OverlayValidationError(
                f"Overlay {source} has unsupported schema {schema_version!r}"
            )
        if not isinstance(overlay_id, str) or not overlay_id:
            raise OverlayValidationError(f"Overlay {source} has no overlay_id")
        if payload.get("raw_dataset_mutation") is not False:
            raise OverlayValidationError(
                f"Overlay {overlay_id} must explicitly set raw_dataset_mutation=false"
            )
        dataset_id = payload.get("dataset_id")
        variant = payload.get("variant")
        if dataset_id is not None and not isinstance(dataset_id, str):
            raise OverlayValidationError("dataset_id must be a string when present")
        if variant is not None and not isinstance(variant, str):
            raise OverlayValidationError("variant must be a string when present")
        _validate_overlay_payload(payload, source)
        digest = OverlayDigest(
            overlay_id=overlay_id,
            schema_version=schema_version,
            sha256=file_sha256(source),
            source_path=canonical_source_path,
        )
        return cls(
            path=source,
            schema_version=schema_version,
            overlay_id=overlay_id,
            stage=_SCHEMA_STAGE[schema_version],
            dataset_id=dataset_id,
            variant=variant,
            digest=digest,
            payload=freeze_json(payload),
        )

    def applies_to_dataset(self, dataset_id: str, variant: str | None) -> bool:
        if self.dataset_id is not None and self.dataset_id != dataset_id:
            return False
        if self.variant is not None and self.variant != variant:
            return False
        applies_to = self.payload.get("applies_to")
        if applies_to is not None and dataset_id not in applies_to:
            return False
        rules = self.payload.get("rules")
        if self.dataset_id is None and applies_to is None and isinstance(rules, tuple):
            scoped = [
                rule
                for rule in rules
                if isinstance(rule, Mapping)
                and rule.get("dataset_id") == dataset_id
                and (rule.get("variant") is None or rule.get("variant") == variant)
            ]
            if not scoped:
                return False
        return True


@dataclass(frozen=True, slots=True)
class RecordContext:
    dataset_id: str
    variant: str | None
    attributes: Mapping[str, JSONValue]

    def __post_init__(self) -> None:
        object.__setattr__(self, "attributes", freeze_json(self.attributes))

    def selector_value(self, dotted_key: str) -> JSONValue | object:
        if dotted_key == "dataset_id":
            return self.dataset_id
        if dotted_key == "variant":
            return self.variant
        current: object = self.attributes
        for part in dotted_key.split("."):
            if not isinstance(current, Mapping) or part not in current:
                return _MISSING
            current = current[part]
        return current


_MISSING = object()


def _require_nonempty_string(payload: Mapping[str, object], key: str, source: Path) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value:
        raise OverlayValidationError(f"Overlay {source} requires non-empty {key!r}")
    return value


def _validate_overlay_payload(payload: Mapping[str, object], source: Path) -> None:
    """Validate the frozen Phase-0D overlay schemas before policy application."""

    schema = str(payload["schema_version"])
    if schema == "geoproof.split_override.v1":
        _require_nonempty_string(payload, "dataset_id", source)
        _require_nonempty_string(payload, "assignment_key", source)
        granularity = _require_nonempty_string(
            payload, "manifest_record_granularity", source
        )
        try:
            from geoproof.contracts.v1_4_1 import ManifestRecordGranularity

            ManifestRecordGranularity(granularity)
        except ValueError as error:
            raise OverlayValidationError(
                f"Overlay {source} has unknown manifest granularity {granularity!r}"
            ) from error
        assignments = payload.get("assignments")
        provenance = payload.get("split_assignment_provenance")
        if not isinstance(assignments, Mapping) or not assignments:
            raise OverlayValidationError(f"Overlay {source} has no split assignments")
        if not isinstance(provenance, Mapping):
            raise OverlayValidationError(f"Overlay {source} has no split provenance")
        digest = provenance.get("source_sha256")
        if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
            raise OverlayValidationError(
                f"Overlay {source} split source requires a SHA-256 digest"
            )
        seen_key_split: dict[str, str] = {}
        split_names = {str(split) for split in assignments}
        for split, keys in assignments.items():
            if not isinstance(split, str) or not isinstance(keys, list):
                raise OverlayValidationError(
                    f"Overlay {source} split assignments must map strings to lists"
                )
            for raw_key in keys:
                key = str(raw_key)
                prefix, separator, _suffix = split.partition("_")
                primary_split = prefix if separator and prefix in split_names else split
                previous = seen_key_split.get(key)
                if previous is not None and previous != primary_split:
                    raise OverlayValidationError(
                        f"Overlay {source} assigns {key!r} to {previous!r} and {primary_split!r}"
                    )
                seen_key_split[key] = primary_split
        return
    if schema == "geoproof.metadata_encoding_policy.v1":
        applies_to = payload.get("applies_to")
        allowed_tags = payload.get("allowed_python_tags")
        decoder = payload.get("decoder_design")
        if not isinstance(applies_to, list) or not applies_to or not all(
            isinstance(item, str) and item for item in applies_to
        ):
            raise OverlayValidationError(f"Overlay {source} has invalid applies_to")
        if (
            not isinstance(allowed_tags, list)
            or not allowed_tags
            or len(allowed_tags) != len(set(allowed_tags))
        ):
            raise OverlayValidationError(f"Overlay {source} has invalid allowed tag set")
        if not all(
            isinstance(tag, str) and tag.startswith("tag:yaml.org,2002:python/")
            for tag in allowed_tags
        ):
            raise OverlayValidationError(f"Overlay {source} has a non-Python allowed tag")
        if not isinstance(decoder, Mapping) or not isinstance(
            decoder.get("resource_bounds"), Mapping
        ):
            raise OverlayValidationError(f"Overlay {source} lacks decoder resource bounds")
        if not all(
            isinstance(value, int) and value > 0
            for value in decoder["resource_bounds"].values()
        ):
            raise OverlayValidationError(f"Overlay {source} has invalid decoder bounds")
        return
    if schema == "geoproof.integrity_override.v1":
        selector = payload.get("selector")
        if selector is not None and (not isinstance(selector, Mapping) or not selector):
            raise OverlayValidationError(f"Overlay {source} has an invalid selector")
        if "dataset_id" in payload:
            _require_nonempty_string(payload, "dataset_id", source)
        # Some approved integrity overlays are global rule sets. They must still
        # contain substantive, schema-specific policy beyond the base envelope.
        policy_keys = set(payload) - {
            "schema_version",
            "overlay_id",
            "raw_dataset_mutation",
            "dataset_id",
            "variant",
        }
        if not policy_keys:
            raise OverlayValidationError(f"Overlay {source} has no integrity policy")
        return
    raise OverlayValidationError(f"Overlay {source} has unsupported schema {schema!r}")


def selector_matches(selector: Mapping[str, JSONValue], context: RecordContext) -> bool:
    """Match canonical identities by exact equality; substring matching is forbidden."""

    if not selector:
        raise OverlayValidationError("An integrity selector cannot be empty")
    for key, expected in selector.items():
        actual = context.selector_value(key)
        if actual is _MISSING or actual != expected:
            return False
    return True


@dataclass(frozen=True, slots=True)
class IntegrityDecision:
    allowed: bool
    matched_exception_ids: tuple[str, ...]
    reason: str | None


class OverlayBundle:
    """A deterministic, duplicate-free overlay set."""

    def __init__(self, documents: Iterable[OverlayDocument]) -> None:
        ordered = tuple(sorted(documents, key=lambda item: (item.stage, item.overlay_id)))
        ids = [document.overlay_id for document in ordered]
        if len(ids) != len(set(ids)):
            raise OverlayValidationError("Overlay IDs must be unique in a bundle")
        self._documents = ordered

    @classmethod
    def from_paths(
        cls,
        paths: Iterable[str | Path],
        *,
        provenance_root: str | Path,
    ) -> "OverlayBundle":
        return cls(
            OverlayDocument.load(path, provenance_root=provenance_root)
            for path in paths
        )

    @property
    def documents(self) -> tuple[OverlayDocument, ...]:
        return self._documents

    def documents_for(
        self, dataset_id: str, variant: str | None
    ) -> tuple[OverlayDocument, ...]:
        return tuple(
            document
            for document in self._documents
            if document.applies_to_dataset(dataset_id, variant)
        )

    def digests_for(
        self, dataset_id: str, variant: str | None
    ) -> tuple[OverlayDigest, ...]:
        return tuple(
            document.digest for document in self.documents_for(dataset_id, variant)
        )

    def integrity_exceptions_for(
        self, context: RecordContext
    ) -> tuple[IntegrityException, ...]:
        exceptions: list[IntegrityException] = []
        for document in self.documents_for(context.dataset_id, context.variant):
            if document.stage is not OverlayStage.INTEGRITY:
                continue
            if document.overlay_id == "v2xset_camera_exception_v1":
                exception = _parse_v2xset_camera_exception(document)
                if selector_matches(exception.selector, context):
                    exceptions.append(exception)
        return tuple(exceptions)

    def decide_use(self, context: RecordContext, use_case: str) -> IntegrityDecision:
        matches = self.integrity_exceptions_for(context)
        blocked = [item for item in matches if use_case in item.blocked_uses]
        if blocked:
            return IntegrityDecision(
                allowed=False,
                matched_exception_ids=tuple(item.exception_id for item in matches),
                reason="; ".join(item.rationale for item in blocked),
            )
        return IntegrityDecision(
            allowed=True,
            matched_exception_ids=tuple(item.exception_id for item in matches),
            reason=None,
        )


def _parse_v2xset_camera_exception(document: OverlayDocument) -> IntegrityException:
    payload = document.payload
    selector = payload.get("selector")
    action = payload.get("action")
    evidence = payload.get("official_evidence")
    if not isinstance(selector, Mapping) or not isinstance(action, Mapping):
        raise OverlayValidationError("Malformed V2XSet camera exception")
    if not isinstance(evidence, Mapping):
        raise OverlayValidationError("V2XSet camera exception lacks official evidence")
    source = ProvenanceRef(
        source_id=str(evidence.get("repository", "unknown")),
        revision=str(evidence.get("commit")) if evidence.get("commit") else None,
        note=str(evidence.get("loader_behavior"))
        if evidence.get("loader_behavior")
        else None,
    )
    return IntegrityException(
        exception_id=document.overlay_id,
        selector=selector,
        classification=IntegrityClassification.EXPECTED_RELEASE_BEHAVIOR,
        evidence=(source,),
        rationale=(
            "The official maintained loader excludes this scenario for camera use "
            "because only camera0-camera2 are present."
        ),
        allowed_uses=("lidar_only_training", "lidar_only_evaluation"),
        blocked_uses=(
            "camera_training",
            "multimodal_training",
            "camera_evaluation",
            "multimodal_evaluation",
            "four_camera_evaluation",
        ),
        action="Exclude the complete scenario for camera/four-camera use; retain valid LiDAR-only use.",
        review_status=ReviewStatus.APPROVED,
        supersedes=None,
    )
