"""Manifest-bound filesystem rendezvous for rank-skewed local phases.

XCCL collectives are the wrong place to wait for rank-local work whose duration
can differ by many minutes (for example, reading differently sized checkpoint
artifacts from a shared filesystem).  This module lets every rank publish a
small immutable completion verdict first.  No rank enters the following
collective until every canonical, phase-bound verdict is visible.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile
import time
from typing import Mapping

from geoproof.exceptions import ContractValidationError


FILESYSTEM_RANK_RENDEZVOUS_FORMAT_ID = (
    "geoproof.filesystem_rank_rendezvous.v2"
)
FILESYSTEM_ROOT_PUBLICATION_RENDEZVOUS_FORMAT_ID = (
    "geoproof.filesystem_root_publication_rendezvous.v1"
)
_PHASE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_MARKER_FIELDS = {
    "format_id",
    "phase_id",
    "rank",
    "world_size",
    "binding",
    "binding_sha256",
    "payload",
    "outcome",
    "error_type",
    "error_message",
    "published_unix_time_ns",
}
_ROOT_PUBLICATION_MARKER_FIELDS = {
    "format_id",
    "phase_id",
    "root_rank",
    "world_size",
    "binding",
    "binding_sha256",
    "outcome",
    "payload",
    "error_type",
    "error_message",
    "published_unix_time_ns",
}


@dataclass(frozen=True, slots=True)
class FilesystemRankRendezvousResult:
    records: tuple[Mapping[str, object], ...]
    wait_seconds: float


@dataclass(frozen=True, slots=True)
class FilesystemRootPublicationRendezvousResult:
    payload: Mapping[str, object]
    wait_seconds: float


def _canonical_bytes(value: Mapping[str, object]) -> bytes:
    try:
        return (
            json.dumps(
                value,
                sort_keys=True,
                ensure_ascii=False,
                allow_nan=False,
                separators=(",", ":"),
            )
            + "\n"
        ).encode("utf-8")
    except (TypeError, ValueError) as error:
        raise ContractValidationError(
            "Filesystem rendezvous payload is not finite canonical JSON"
        ) from error


def _canonical_sha256(value: Mapping[str, object]) -> str:
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


def _fsync_parent(path: Path) -> None:
    if os.name == "nt":
        return
    descriptor = os.open(path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _publish_immutable_marker(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            if stream.write(payload) != len(payload):
                raise ContractValidationError(
                    "Filesystem rendezvous marker write was short"
                )
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError as error:
            raise ContractValidationError(
                "Filesystem rendezvous marker is immutable and already exists"
            ) from error
        except OSError as error:
            raise ContractValidationError(
                "Atomic filesystem rendezvous marker publication is unavailable"
            ) from error
        _fsync_parent(path)
    finally:
        temporary.unlink(missing_ok=True)


def _read_marker(
    path: Path,
    *,
    phase_id: str,
    rank: int,
    world_size: int,
    binding: Mapping[str, object],
    binding_sha256: str,
) -> Mapping[str, object]:
    try:
        raw = path.read_bytes()
        value = json.loads(raw.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ContractValidationError(
            f"Filesystem rendezvous marker for rank {rank} cannot be read"
        ) from error
    if (
        not isinstance(value, Mapping)
        or set(value) != _MARKER_FIELDS
        or raw != _canonical_bytes(value)
        or value["format_id"] != FILESYSTEM_RANK_RENDEZVOUS_FORMAT_ID
        or value["phase_id"] != phase_id
        or value["rank"] != rank
        or value["world_size"] != world_size
        or value["binding"] != binding
        or value["binding_sha256"] != binding_sha256
        or not isinstance(value["payload"], Mapping)
        or value["outcome"] not in {"pass", "error"}
        or not isinstance(value["published_unix_time_ns"], int)
        or value["published_unix_time_ns"] <= 0
    ):
        raise ContractValidationError(
            f"Filesystem rendezvous marker for rank {rank} is not exact"
        )
    if value["outcome"] == "pass":
        if value["error_type"] is not None or value["error_message"] is not None:
            raise ContractValidationError(
                f"Filesystem rendezvous pass marker for rank {rank} claims an error"
            )
    elif (
        not isinstance(value["error_type"], str)
        or not value["error_type"]
        or not isinstance(value["error_message"], str)
    ):
        raise ContractValidationError(
            f"Filesystem rendezvous error marker for rank {rank} is malformed"
        )
    return value


def filesystem_rank_rendezvous(
    directory: str | Path,
    *,
    phase_id: str,
    rank: int,
    world_size: int,
    binding: Mapping[str, object],
    local_payload: Mapping[str, object] | None = None,
    local_error: BaseException | None = None,
    timeout_seconds: float = 3600.0,
    poll_seconds: float = 0.25,
) -> FilesystemRankRendezvousResult:
    """Publish a rank verdict and wait for every manifest-bound peer verdict.

    The rendezvous deliberately uses no distributed collective.  A rank that
    finishes a small local artifact several minutes before a rank with a large
    artifact waits on immutable files instead of consuming an XCCL/MPI request.
    Every caller must use a fresh, phase-specific directory.
    """

    if _PHASE_ID.fullmatch(phase_id) is None:
        raise ContractValidationError("Filesystem rendezvous phase ID is invalid")
    if (
        isinstance(rank, bool)
        or not isinstance(rank, int)
        or isinstance(world_size, bool)
        or not isinstance(world_size, int)
        or world_size <= 0
        or rank not in range(world_size)
    ):
        raise ContractValidationError("Filesystem rendezvous rank topology is invalid")
    if (
        isinstance(timeout_seconds, bool)
        or not isinstance(timeout_seconds, (int, float))
        or not math.isfinite(float(timeout_seconds))
        or not 0.0 < float(timeout_seconds) <= 86_400.0
        or isinstance(poll_seconds, bool)
        or not isinstance(poll_seconds, (int, float))
        or not math.isfinite(float(poll_seconds))
        or not 0.0 < float(poll_seconds) <= 10.0
    ):
        raise ContractValidationError("Filesystem rendezvous timing bound is invalid")
    if not isinstance(binding, Mapping):
        raise ContractValidationError("Filesystem rendezvous binding is malformed")
    canonical_binding = json.loads(_canonical_bytes(binding).decode("utf-8"))
    if not isinstance(canonical_binding, Mapping):
        raise ContractValidationError("Filesystem rendezvous binding is malformed")
    binding_sha256 = _canonical_sha256(canonical_binding)
    if local_payload is None:
        local_payload = {}
    if not isinstance(local_payload, Mapping):
        raise ContractValidationError(
            "Filesystem rendezvous local payload is malformed"
        )
    canonical_local_payload = json.loads(
        _canonical_bytes(local_payload).decode("utf-8")
    )
    if not isinstance(canonical_local_payload, Mapping):
        raise ContractValidationError(
            "Filesystem rendezvous local payload is malformed"
        )
    marker = {
        "format_id": FILESYSTEM_RANK_RENDEZVOUS_FORMAT_ID,
        "phase_id": phase_id,
        "rank": rank,
        "world_size": world_size,
        "binding": canonical_binding,
        "binding_sha256": binding_sha256,
        "payload": canonical_local_payload,
        "outcome": "error" if local_error is not None else "pass",
        "error_type": type(local_error).__name__ if local_error is not None else None,
        "error_message": (
            str(local_error)[:2048] if local_error is not None else None
        ),
        "published_unix_time_ns": time.time_ns(),
    }
    root = Path(directory)
    marker_path = root / f"rank-{rank:05d}.json"
    _publish_immutable_marker(marker_path, _canonical_bytes(marker))

    started = time.monotonic()
    deadline = started + float(timeout_seconds)
    records: tuple[Mapping[str, object], ...] | None = None
    while time.monotonic() < deadline:
        paths = tuple(root / f"rank-{peer:05d}.json" for peer in range(world_size))
        if all(path.is_file() for path in paths):
            records = tuple(
                _read_marker(
                    path,
                    phase_id=phase_id,
                    rank=peer,
                    world_size=world_size,
                    binding=canonical_binding,
                    binding_sha256=binding_sha256,
                )
                for peer, path in enumerate(paths)
            )
            break
        time.sleep(float(poll_seconds))
    wait_seconds = time.monotonic() - started
    if records is None:
        observed = [
            peer
            for peer in range(world_size)
            if (root / f"rank-{peer:05d}.json").is_file()
        ]
        raise ContractValidationError(
            "Filesystem rendezvous timed out before all rank verdicts: "
            f"phase={phase_id}, observed_ranks={observed}, world_size={world_size}"
        ) from local_error
    failures = [record for record in records if record["outcome"] == "error"]
    if failures:
        first = failures[0]
        raise ContractValidationError(
            "Filesystem rendezvous observed a rank-local failure before collective: "
            f"phase={phase_id}, rank={first['rank']}, "
            f"error_type={first['error_type']}, error={first['error_message']}"
        ) from local_error
    return FilesystemRankRendezvousResult(records=records, wait_seconds=wait_seconds)


def filesystem_root_publication_rendezvous(
    directory: str | Path,
    *,
    phase_id: str,
    rank: int,
    world_size: int,
    binding: Mapping[str, object],
    root_payload: Mapping[str, object] | None = None,
    root_error: BaseException | None = None,
    timeout_seconds: float = 3600.0,
    poll_seconds: float = 0.25,
) -> FilesystemRootPublicationRendezvousResult:
    """Wait on one immutable rank-zero publication without an MPI request.

    Rank zero calls this only after its potentially long filesystem work has
    completed (or failed).  Other ranks may enter immediately and wait on the
    marker file.  The next collective is therefore reached only after every
    rank has authenticated the same root publication.
    """

    if _PHASE_ID.fullmatch(phase_id) is None:
        raise ContractValidationError(
            "Filesystem root-publication rendezvous phase ID is invalid"
        )
    if (
        isinstance(rank, bool)
        or not isinstance(rank, int)
        or isinstance(world_size, bool)
        or not isinstance(world_size, int)
        or world_size <= 0
        or rank not in range(world_size)
    ):
        raise ContractValidationError(
            "Filesystem root-publication rendezvous topology is invalid"
        )
    if (
        isinstance(timeout_seconds, bool)
        or not isinstance(timeout_seconds, (int, float))
        or not math.isfinite(float(timeout_seconds))
        or not 0.0 < float(timeout_seconds) <= 86_400.0
        or isinstance(poll_seconds, bool)
        or not isinstance(poll_seconds, (int, float))
        or not math.isfinite(float(poll_seconds))
        or not 0.0 < float(poll_seconds) <= 10.0
    ):
        raise ContractValidationError(
            "Filesystem root-publication rendezvous timing bound is invalid"
        )
    if not isinstance(binding, Mapping):
        raise ContractValidationError(
            "Filesystem root-publication rendezvous binding is malformed"
        )
    canonical_binding = json.loads(_canonical_bytes(binding).decode("utf-8"))
    if not isinstance(canonical_binding, Mapping):
        raise ContractValidationError(
            "Filesystem root-publication rendezvous binding is malformed"
        )
    if rank == 0:
        if (root_payload is None) == (root_error is None):
            raise ContractValidationError(
                "Filesystem root publication must contain exactly one verdict"
            )
    elif root_payload is not None or root_error is not None:
        raise ContractValidationError(
            "Only rank zero may publish the filesystem root verdict"
        )

    binding_sha256 = _canonical_sha256(canonical_binding)
    root = Path(directory)
    marker_path = root / "root-publication.json"
    if rank == 0:
        canonical_payload: Mapping[str, object] | None = None
        if root_payload is not None:
            decoded_payload = json.loads(_canonical_bytes(root_payload).decode("utf-8"))
            if not isinstance(decoded_payload, Mapping):
                raise ContractValidationError(
                    "Filesystem root publication payload is malformed"
                )
            canonical_payload = decoded_payload
        marker = {
            "format_id": FILESYSTEM_ROOT_PUBLICATION_RENDEZVOUS_FORMAT_ID,
            "phase_id": phase_id,
            "root_rank": 0,
            "world_size": world_size,
            "binding": canonical_binding,
            "binding_sha256": binding_sha256,
            "outcome": "error" if root_error is not None else "pass",
            "payload": canonical_payload,
            "error_type": type(root_error).__name__ if root_error is not None else None,
            "error_message": str(root_error)[:2048] if root_error is not None else None,
            "published_unix_time_ns": time.time_ns(),
        }
        _publish_immutable_marker(marker_path, _canonical_bytes(marker))

    started = time.monotonic()
    deadline = started + float(timeout_seconds)
    marker_value: Mapping[str, object] | None = None
    while time.monotonic() < deadline:
        if marker_path.is_file():
            try:
                raw = marker_path.read_bytes()
                value = json.loads(raw.decode("utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
                raise ContractValidationError(
                    "Filesystem root publication marker cannot be read"
                ) from error
            if (
                not isinstance(value, Mapping)
                or set(value) != _ROOT_PUBLICATION_MARKER_FIELDS
                or raw != _canonical_bytes(value)
                or value["format_id"]
                != FILESYSTEM_ROOT_PUBLICATION_RENDEZVOUS_FORMAT_ID
                or value["phase_id"] != phase_id
                or value["root_rank"] != 0
                or value["world_size"] != world_size
                or value["binding"] != canonical_binding
                or value["binding_sha256"] != binding_sha256
                or value["outcome"] not in {"pass", "error"}
                or not isinstance(value["published_unix_time_ns"], int)
                or value["published_unix_time_ns"] <= 0
            ):
                raise ContractValidationError(
                    "Filesystem root publication marker is not exact"
                )
            marker_value = value
            break
        time.sleep(float(poll_seconds))
    wait_seconds = time.monotonic() - started
    if marker_value is None:
        raise ContractValidationError(
            "Filesystem root-publication rendezvous timed out before rank-zero verdict: "
            f"phase={phase_id}, world_size={world_size}"
        )
    if marker_value["outcome"] == "error":
        if (
            marker_value["payload"] is not None
            or not isinstance(marker_value["error_type"], str)
            or not marker_value["error_type"]
            or not isinstance(marker_value["error_message"], str)
        ):
            raise ContractValidationError(
                "Filesystem root publication error marker is malformed"
            )
        raise ContractValidationError(
            "Filesystem root publication failed before the next collective: "
            f"phase={phase_id}, error_type={marker_value['error_type']}, "
            f"error={marker_value['error_message']}"
        ) from root_error
    payload = marker_value["payload"]
    if (
        not isinstance(payload, Mapping)
        or marker_value["error_type"] is not None
        or marker_value["error_message"] is not None
    ):
        raise ContractValidationError(
            "Filesystem root publication pass marker is malformed"
        )
    return FilesystemRootPublicationRendezvousResult(
        payload=payload,
        wait_seconds=wait_seconds,
    )


__all__ = [
    "FILESYSTEM_RANK_RENDEZVOUS_FORMAT_ID",
    "FILESYSTEM_ROOT_PUBLICATION_RENDEZVOUS_FORMAT_ID",
    "FilesystemRankRendezvousResult",
    "FilesystemRootPublicationRendezvousResult",
    "filesystem_rank_rendezvous",
    "filesystem_root_publication_rendezvous",
]
