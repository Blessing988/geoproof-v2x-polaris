"""Capture a self-contained run manifest without reading arbitrary environment secrets."""

from __future__ import annotations

import importlib.metadata
import json
import os
import platform
import socket
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping
from urllib.parse import urlsplit, urlunsplit

from geoproof.contracts.serialization import canonical_sha256, file_sha256, to_primitive
from geoproof.contracts.v1_4_1 import OverlayDigest, freeze_json
from geoproof.exceptions import ContractValidationError

RUN_MANIFEST_SCHEMA_VERSION = "geoproof.run_manifest.v2"
SUPPORTED_CONTRACT_VERSIONS = frozenset({"1.4.1", "1.5"})


@dataclass(frozen=True, slots=True)
class GitState:
    repository_root: str
    commit_sha: str
    dirty: bool
    changed_paths: tuple[str, ...]
    untracked_paths: tuple[str, ...]
    remote_urls: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class DatasetRootIdentity:
    dataset_id: str
    logical_role: str
    path: str
    identity: str
    acquisition_manifest_sha256: str | None = None
    inventory_digest: str = ""

    def __post_init__(self) -> None:
        if not all(
            (
                self.dataset_id,
                self.logical_role,
                self.path,
                self.identity,
                self.inventory_digest,
            )
        ):
            raise ContractValidationError("Dataset root provenance is incomplete")
        _require_sha256(self.inventory_digest, "dataset inventory digest")
        if self.acquisition_manifest_sha256 is not None:
            _require_sha256(
                self.acquisition_manifest_sha256,
                "dataset acquisition manifest digest",
            )


@dataclass(frozen=True, slots=True)
class ContractSchemaIdentity:
    contract_version: str
    schema_id: str
    schema_path: str
    sha256: str

    def __post_init__(self) -> None:
        if self.contract_version not in SUPPORTED_CONTRACT_VERSIONS:
            raise ContractValidationError(
                f"Unsupported run contract version {self.contract_version!r}"
            )
        if not self.schema_id or not self.schema_path:
            raise ContractValidationError("Contract schema identity is incomplete")
        _require_sha256(self.sha256, "contract schema digest")


@dataclass(frozen=True, slots=True)
class AdapterIdentity:
    adapter_id: str
    adapter_version: str

    def __post_init__(self) -> None:
        if not self.adapter_id or not self.adapter_version:
            raise ContractValidationError("Run adapter identity is incomplete")


@dataclass(frozen=True, slots=True)
class DeterministicSeeds:
    python: int
    numpy: int
    torch_cpu: int
    torch_xpu: int
    dataloader_base: int


@dataclass(frozen=True, slots=True)
class PBSState:
    job_id: str | None
    job_name: str | None
    queue: str | None
    account: str | None
    nodefile: str | None
    working_directory: str | None
    execution_host: str | None


@dataclass(frozen=True, slots=True)
class EnvironmentState:
    hostname: str
    platform: str
    machine: str
    python_version: str
    python_executable: str
    loaded_modules: tuple[str, ...]
    package_versions: Mapping[str, str | None]
    torch_version: str | None
    torch_xpu_available: bool | None
    torch_xpu_device_count: int | None

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "package_versions", MappingProxyType(dict(self.package_versions))
        )


@dataclass(frozen=True, slots=True)
class RunManifest:
    schema_version: str
    run_id: str
    created_utc: str
    contract: ContractSchemaIdentity
    adapter: AdapterIdentity
    git: GitState
    overlays: tuple[OverlayDigest, ...]
    dataset_roots: tuple[DatasetRootIdentity, ...]
    environment: EnvironmentState
    pbs: PBSState
    seeds: DeterministicSeeds
    command: tuple[str, ...]
    arguments: Mapping[str, Any] = field(default_factory=dict)
    manifest_digest: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "arguments", freeze_json(self.arguments))
        if self.schema_version != RUN_MANIFEST_SCHEMA_VERSION:
            raise ContractValidationError("Unsupported run-manifest schema version")
        if not self.run_id or not self.created_utc:
            raise ContractValidationError("Run identity and creation time are required")
        if not self.dataset_roots:
            raise ContractValidationError("Run manifest requires dataset-root provenance")
        overlay_ids = [overlay.overlay_id for overlay in self.overlays]
        if len(overlay_ids) != len(set(overlay_ids)):
            raise ContractValidationError("Run manifest contains duplicate overlay IDs")


def _git(repo_root: Path, *args: str) -> str:
    try:
        result = subprocess.run(
            ("git", "-C", str(repo_root), *args),
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
    except (OSError, subprocess.CalledProcessError) as error:
        raise ContractValidationError(
            f"Cannot capture mandatory Git provenance in {repo_root}: {error}"
        ) from error
    return result.stdout.strip()


def capture_git_state(repo_root: str | Path) -> GitState:
    root = Path(repo_root).resolve()
    commit = _git(root, "rev-parse", "HEAD")
    if len(commit) != 40:
        raise ContractValidationError(f"Unexpected Git SHA {commit!r}")
    porcelain = _git(root, "status", "--porcelain=v1", "--untracked-files=all")
    changed: list[str] = []
    untracked: list[str] = []
    for line in porcelain.splitlines():
        if len(line) < 4:
            continue
        path = line[3:]
        (untracked if line.startswith("??") else changed).append(path)
    remote_urls: set[str] = set()
    for line in _git(root, "remote", "-v").splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[2] == "(fetch)":
            remote_urls.add(_sanitized_remote_url(parts[1]))
    return GitState(
        repository_root=str(root),
        commit_sha=commit,
        dirty=bool(changed or untracked),
        changed_paths=tuple(sorted(changed)),
        untracked_paths=tuple(sorted(untracked)),
        remote_urls=tuple(sorted(remote_urls)),
    )


def _sanitized_remote_url(url: str) -> str:
    """Remove embedded URL credentials while preserving repository identity."""

    if "://" not in url:
        return url
    parsed = urlsplit(url)
    host = parsed.hostname or ""
    if parsed.port is not None:
        host = f"{host}:{parsed.port}"
    return urlunsplit((parsed.scheme, host, parsed.path, parsed.query, parsed.fragment))


def _safe_package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def capture_environment(*, inspect_torch: bool = True) -> EnvironmentState:
    modules = tuple(
        item for item in os.environ.get("LOADEDMODULES", "").split(":") if item
    )
    package_names = ("numpy", "pydantic", "PyYAML", "pytest", "torch")
    versions = {name: _safe_package_version(name) for name in package_names}
    torch_version: str | None = versions["torch"]
    xpu_available: bool | None = None
    xpu_device_count: int | None = None
    if inspect_torch and torch_version is not None:
        try:
            import torch

            xpu_available = bool(hasattr(torch, "xpu") and torch.xpu.is_available())
            xpu_device_count = torch.xpu.device_count() if xpu_available else 0
        except Exception:  # environment capture records unavailability; it never masks tests
            xpu_available = False
            xpu_device_count = 0
    return EnvironmentState(
        hostname=socket.gethostname(),
        platform=platform.platform(),
        machine=platform.machine(),
        python_version=sys.version,
        python_executable=sys.executable,
        loaded_modules=modules,
        package_versions=versions,
        torch_version=torch_version,
        torch_xpu_available=xpu_available,
        torch_xpu_device_count=xpu_device_count,
    )


def capture_pbs_state() -> PBSState:
    # Only an explicit non-secret allowlist is read from the process environment.
    return PBSState(
        job_id=os.environ.get("PBS_JOBID"),
        job_name=os.environ.get("PBS_JOBNAME"),
        queue=os.environ.get("PBS_QUEUE"),
        account=os.environ.get("PBS_ACCOUNT"),
        nodefile=os.environ.get("PBS_NODEFILE"),
        working_directory=os.environ.get("PBS_O_WORKDIR"),
        execution_host=os.environ.get("HOSTNAME"),
    )


def capture_run_manifest(
    *,
    run_id: str,
    repo_root: str | Path,
    contract_schema_path: str | Path,
    adapter_id: str,
    adapter_version: str,
    overlays: tuple[OverlayDigest, ...],
    dataset_roots: tuple[DatasetRootIdentity, ...],
    seeds: DeterministicSeeds,
    command: tuple[str, ...] | None = None,
    arguments: Mapping[str, Any] | None = None,
    inspect_torch: bool = True,
) -> RunManifest:
    ordered_overlays = tuple(sorted(overlays, key=lambda item: item.overlay_id))
    ordered_roots = tuple(
        sorted(dataset_roots, key=lambda item: (item.dataset_id, item.logical_role, item.path))
    )
    provisional = RunManifest(
        schema_version=RUN_MANIFEST_SCHEMA_VERSION,
        run_id=run_id,
        created_utc=datetime.now(timezone.utc).isoformat(),
        contract=_contract_schema_identity(contract_schema_path),
        adapter=AdapterIdentity(adapter_id, adapter_version),
        git=capture_git_state(repo_root),
        overlays=ordered_overlays,
        dataset_roots=ordered_roots,
        environment=capture_environment(inspect_torch=inspect_torch),
        pbs=capture_pbs_state(),
        seeds=seeds,
        command=tuple(sys.argv if command is None else command),
        arguments={} if arguments is None else arguments,
    )
    digest_payload = to_primitive(provisional)
    digest_payload["manifest_digest"] = None
    return RunManifest(
        **{
            **{key: getattr(provisional, key) for key in provisional.__dataclass_fields__},
            "manifest_digest": canonical_sha256(digest_payload),
        }
    )


def write_run_manifest(path: str | Path, manifest: RunManifest) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(to_primitive(manifest), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def acquisition_manifest_identity(path: str | Path) -> str:
    """Compute an explicit identity for a small acquisition/checksum manifest."""

    return file_sha256(path)


def _contract_schema_identity(path: str | Path) -> ContractSchemaIdentity:
    schema_path = Path(path).resolve()
    try:
        payload = json.loads(schema_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ContractValidationError(
            f"Cannot read mandatory contract schema {schema_path}: {error}"
        ) from error
    schema_version = payload.get("x-geoproof-contract-version")
    if schema_version not in SUPPORTED_CONTRACT_VERSIONS:
        raise ContractValidationError(
            f"Contract schema declares unsupported version {schema_version!r}"
        )
    schema_id = payload.get("$id")
    if not isinstance(schema_id, str) or not schema_id:
        raise ContractValidationError("Contract schema requires a stable $id")
    return ContractSchemaIdentity(
        contract_version=schema_version,
        schema_id=schema_id,
        schema_path=str(schema_path),
        sha256=file_sha256(schema_path),
    )


def _require_sha256(value: str, field_name: str) -> None:
    if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
        raise ContractValidationError(f"{field_name} must be lowercase SHA-256")
