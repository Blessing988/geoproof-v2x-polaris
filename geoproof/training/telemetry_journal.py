"""Append-only, resume-aware training telemetry for production runs.

The journal is deliberately separate from scheduler output and checkpoint
payloads.  Each scheduler attempt owns one hash-chained JSONL segment.  A
segment header binds its resume boundary, so later visualization can discard
uncommitted tail records from an interrupted attempt without inventing or
duplicating optimizer steps.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
from typing import Mapping, Sequence

from geoproof.contracts.serialization import canonical_json_bytes, file_sha256
from geoproof.exceptions import ContractValidationError


TRAINING_TELEMETRY_FORMAT_ID = "geoproof.training_telemetry_journal.v1"
TRAINING_TELEMETRY_FILENAME = "train-metrics.jsonl"


def _record_digest(record: Mapping[str, object]) -> str:
    payload = dict(record)
    payload["record_sha256"] = None
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def _sealed_record(payload: Mapping[str, object]) -> dict[str, object]:
    record = {**dict(payload), "record_sha256": None}
    record["record_sha256"] = _record_digest(record)
    return record


def _load_records(path: Path) -> list[dict[str, object]]:
    try:
        raw_lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as error:
        raise ContractValidationError(
            f"Training telemetry journal cannot be read: {path}"
        ) from error
    if not raw_lines or any(not line.strip() for line in raw_lines):
        raise ContractValidationError("Training telemetry journal is empty or sparse")

    records: list[dict[str, object]] = []
    previous_digest: str | None = None
    for expected_index, raw_line in enumerate(raw_lines):
        try:
            value = json.loads(raw_line)
        except (json.JSONDecodeError, TypeError) as error:
            raise ContractValidationError(
                "Training telemetry journal contains invalid JSON"
            ) from error
        if not isinstance(value, dict):
            raise ContractValidationError(
                "Training telemetry journal records must be objects"
            )
        record = {str(key): item for key, item in value.items()}
        claimed = record.get("record_sha256")
        if (
            record.get("format_id") != TRAINING_TELEMETRY_FORMAT_ID
            or record.get("record_index") != expected_index
            or not isinstance(claimed, str)
            or claimed != _record_digest(record)
            or record.get("previous_record_sha256") != previous_digest
        ):
            raise ContractValidationError(
                "Training telemetry journal hash chain or record order differs"
            )
        previous_digest = claimed
        records.append(record)
    return records


def _validate_records(records: Sequence[Mapping[str, object]]) -> None:
    header = records[0]
    if (
        header.get("record_type") != "segment_header"
        or not isinstance(header.get("run_id"), str)
        or not header.get("run_id")
        or not isinstance(header.get("attempt_id"), str)
        or not header.get("attempt_id")
        or not isinstance(header.get("resumed_from_optimizer_step"), int)
        or int(header["resumed_from_optimizer_step"]) < 0
    ):
        raise ContractValidationError("Training telemetry segment header is invalid")

    expected_step = int(header["resumed_from_optimizer_step"]) + 1
    for record in records[1:]:
        telemetry = record.get("telemetry")
        if (
            record.get("record_type") != "optimizer_step"
            or record.get("run_id") != header.get("run_id")
            or record.get("attempt_id") != header.get("attempt_id")
            or not isinstance(telemetry, Mapping)
            or not isinstance(telemetry.get("event"), str)
            or not str(telemetry["event"]).endswith("_step_completed")
            or telemetry.get("rank") != 0
            or telemetry.get("completed_optimizer_steps") != expected_step
        ):
            raise ContractValidationError(
                "Training telemetry optimizer steps are duplicated, missing, or invalid"
            )
        expected_step += 1


@dataclass
class TrainingTelemetryJournal:
    """One append-only rank-zero telemetry segment."""

    path: Path
    header: dict[str, object]
    last_record_sha256: str
    next_record_index: int
    next_optimizer_step: int

    @classmethod
    def open_or_create(
        cls,
        path: str | Path,
        *,
        run_id: str,
        attempt_id: str,
        resumed_from_optimizer_step: int,
        resumed_from_checkpoint_id: str | None,
        resumed_from_manifest_sha256: str | None,
    ) -> "TrainingTelemetryJournal":
        destination = Path(path)
        if (
            not run_id
            or not attempt_id
            or resumed_from_optimizer_step < 0
            or (
                resumed_from_manifest_sha256 is not None
                and (
                    len(resumed_from_manifest_sha256) != 64
                    or any(
                        character not in "0123456789abcdef"
                        for character in resumed_from_manifest_sha256
                    )
                )
            )
        ):
            raise ContractValidationError("Training telemetry identity is invalid")
        expected_header_payload = {
            "format_id": TRAINING_TELEMETRY_FORMAT_ID,
            "record_type": "segment_header",
            "record_index": 0,
            "run_id": run_id,
            "attempt_id": attempt_id,
            "resumed_from_optimizer_step": resumed_from_optimizer_step,
            "resumed_from_checkpoint_id": resumed_from_checkpoint_id,
            "resumed_from_manifest_sha256": resumed_from_manifest_sha256,
            "previous_record_sha256": None,
        }
        expected_header = _sealed_record(expected_header_payload)
        destination.parent.mkdir(parents=True, exist_ok=True)
        try:
            with destination.open("xb") as stream:
                stream.write(canonical_json_bytes(expected_header) + b"\n")
                stream.flush()
                os.fsync(stream.fileno())
            records = [expected_header]
        except FileExistsError:
            records = _load_records(destination)
            _validate_records(records)
            if records[0] != expected_header:
                raise ContractValidationError(
                    "Existing training telemetry segment has a different identity"
                )

        last = records[-1]
        return cls(
            path=destination,
            header=expected_header,
            last_record_sha256=str(last["record_sha256"]),
            next_record_index=len(records),
            next_optimizer_step=(
                resumed_from_optimizer_step + len(records)
            ),
        )

    def append_optimizer_step(self, telemetry: Mapping[str, object]) -> None:
        if (
            not isinstance(telemetry.get("event"), str)
            or not str(telemetry["event"]).endswith("_step_completed")
            or telemetry.get("rank") != 0
            or telemetry.get("completed_optimizer_steps")
            != self.next_optimizer_step
        ):
            raise ContractValidationError(
                "Training telemetry append would duplicate or skip an optimizer step"
            )
        record = _sealed_record(
            {
                "format_id": TRAINING_TELEMETRY_FORMAT_ID,
                "record_type": "optimizer_step",
                "record_index": self.next_record_index,
                "run_id": self.header["run_id"],
                "attempt_id": self.header["attempt_id"],
                "telemetry": dict(telemetry),
                "previous_record_sha256": self.last_record_sha256,
            }
        )
        try:
            with self.path.open("ab") as stream:
                stream.write(canonical_json_bytes(record) + b"\n")
                stream.flush()
                os.fsync(stream.fileno())
        except OSError as error:
            raise ContractValidationError(
                "Training telemetry optimizer step could not be durably appended"
            ) from error
        self.last_record_sha256 = str(record["record_sha256"])
        self.next_record_index += 1
        self.next_optimizer_step += 1

    def summary(self) -> Mapping[str, object]:
        records = _load_records(self.path)
        _validate_records(records)
        steps = [
            int(record["telemetry"]["completed_optimizer_steps"])
            for record in records[1:]
            if isinstance(record.get("telemetry"), Mapping)
        ]
        return {
            "format_id": TRAINING_TELEMETRY_FORMAT_ID,
            "path": str(self.path),
            "file_sha256": file_sha256(self.path),
            "record_count": len(records),
            "optimizer_step_record_count": len(steps),
            "first_optimizer_step": steps[0] if steps else None,
            "last_optimizer_step": steps[-1] if steps else None,
            "resumed_from_optimizer_step": self.header[
                "resumed_from_optimizer_step"
            ],
            "resumed_from_checkpoint_id": self.header[
                "resumed_from_checkpoint_id"
            ],
            "last_record_sha256": records[-1]["record_sha256"],
        }


def canonical_optimizer_step_records(
    journal_paths: Sequence[str | Path],
) -> tuple[Mapping[str, object], ...]:
    """Resolve attempt segments into a duplicate-free canonical step history.

    A later segment is allowed to resume from an earlier durable checkpoint.
    In that case any uncommitted tail in the prior attempt is removed before
    the resumed segment is applied.
    """

    canonical: list[Mapping[str, object]] = []
    run_id: object | None = None
    for path in journal_paths:
        records = _load_records(Path(path))
        _validate_records(records)
        header = records[0]
        if run_id is None:
            run_id = header["run_id"]
        elif header["run_id"] != run_id:
            raise ContractValidationError(
                "Training telemetry segments belong to different runs"
            )
        boundary = int(header["resumed_from_optimizer_step"])
        canonical = [
            row
            for row in canonical
            if int(row["completed_optimizer_steps"]) <= boundary
        ]
        if canonical and int(canonical[-1]["completed_optimizer_steps"]) != boundary:
            raise ContractValidationError(
                "Training telemetry resume boundary is absent from prior segments"
            )
        if not canonical and boundary != 0:
            raise ContractValidationError(
                "Training telemetry segment chain starts after optimizer step zero"
            )
        canonical.extend(
            dict(record["telemetry"])
            for record in records[1:]
            if isinstance(record.get("telemetry"), Mapping)
        )
    steps = [int(row["completed_optimizer_steps"]) for row in canonical]
    if steps != list(range(1, len(steps) + 1)):
        raise ContractValidationError(
            "Canonical training telemetry has a gap or duplicate optimizer step"
        )
    return tuple(canonical)


__all__ = [
    "TRAINING_TELEMETRY_FILENAME",
    "TRAINING_TELEMETRY_FORMAT_ID",
    "TrainingTelemetryJournal",
    "canonical_optimizer_step_records",
]
