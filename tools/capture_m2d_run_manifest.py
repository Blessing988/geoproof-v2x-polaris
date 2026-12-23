"""Capture a canonical, result-bound Milestone 2D acceptance manifest.

This tool is deliberately independent of the training graph.  It either binds
already-written structured result JSON files or executes one bounded command,
writes its structured result, and then binds that result.  In both modes the
manifest records the exact Git state, M2D interfaces, schemas, configurations,
tools, PBS allocation, and hardware/runtime identity.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import socket
import subprocess
import sys
from typing import Any, Mapping, Sequence


ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))

from geoproof.composed_evidence.types import (  # noqa: E402
    COMPOSED_EVIDENCE_INTERFACE_VERSION,
)
from geoproof.contracts.serialization import file_sha256  # noqa: E402
from geoproof.model_input.types import (  # noqa: E402
    MODEL_INPUT_VERSION_V1_0_2,
)
from geoproof.neural.types import EVIDENCE_TOKEN_INTERFACE_VERSION  # noqa: E402
from geoproof.provenance.run import (  # noqa: E402
    capture_environment,
    capture_git_state,
    capture_pbs_state,
)
from geoproof.task_heads.types import (  # noqa: E402
    HISTORY_ONLY_TRAJECTORY_INPUT_VERSION,
    TASK_HEAD_INTERFACE_VERSION,
)
from geoproof.training.types import (  # noqa: E402
    DATASET_MIXTURE_VERSION,
    OBJECTIVE_REGISTRY_VERSION,
    TRAINING_CHECKPOINT_VERSION,
    TRAINING_INTERFACE_VERSION,
)
from geoproof.world_ledger.types import (  # noqa: E402
    WORLD_LEDGER_INTERFACE_VERSION,
    WORLD_LEDGER_SNAPSHOT_VERSION,
)


MANIFEST_SCHEMA_VERSION = "geoproof.m2d.acceptance_run_manifest.v1"
CPU_RESULT_SCHEMA_VERSION = "geoproof.m2d.cpu_reference_suite.v1"
MAX_BOUNDED_OPTIMIZER_STEPS = 10
# Milestone 2D acceptance was frozen against this exact interface.  Do not
# inherit the active model-input default: later additive interfaces require a
# fresh scientific validation and must not rewrite historical provenance.
MODEL_INPUT_INTERFACE_VERSION = MODEL_INPUT_VERSION_V1_0_2
DATASET_CONTRACT_VERSION = "1.5"
RAW_CHECKOUT_FILE_BYTES_SHA256_SCHEME = (
    "sha256_raw_checkout_file_bytes_v1"
)

SCHEMA_PATHS = (
    ROOT / "schemas/geoproof_dataset_contract_v1_5.schema.json",
    ROOT / "schemas/geoproof_model_input_v1_0_1.schema.json",
    ROOT / "schemas/geoproof_model_input_v1_0_2.schema.json",
    ROOT / "schemas/geoproof_evidence_token_interface_v0_1_1.schema.json",
    ROOT / "schemas/geoproof_composed_evidence_interface_v0_1.schema.json",
    ROOT / "schemas/geoproof_world_ledger_interface_v0_1_1.schema.json",
    ROOT / "schemas/geoproof_world_ledger_snapshot_v0_1_1.schema.json",
    ROOT / "schemas/geoproof_task_head_interface_v0_1.schema.json",
    ROOT / "schemas/geoproof_objective_registry_v0_1.schema.json",
    ROOT / "schemas/geoproof_training_checkpoint_v0_1.schema.json",
)

CONFIG_PATHS = (
    ROOT / "configs/training/geoproof_task_availability_v0_1.yaml",
    ROOT / "configs/training/geoproof_pretraining_objectives_v0_1.yaml",
    ROOT / "configs/training/geoproof_dataset_mixture_v0_1.yaml",
)


def canonical_bytes(value: object) -> bytes:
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


def canonical_digest(value: object) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def write_canonical_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(canonical_bytes(value))


def _relative_digest_map(paths: Sequence[Path]) -> dict[str, str]:
    """Hash exact materialized checkout bytes without normalization.

    In particular, text EOLs are part of the byte identity.  Callers must
    publish :data:`RAW_CHECKOUT_FILE_BYTES_SHA256_SCHEME` beside this map.
    """

    result: dict[str, str] = {}
    for raw_path in paths:
        path = raw_path.resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Required M2D provenance input is absent: {path}")
        try:
            identity = path.relative_to(ROOT.resolve()).as_posix()
        except ValueError as error:
            raise ValueError(
                f"M2D tool/schema/config identity must be repository-relative: {path}"
            ) from error
        result[identity] = file_sha256(path)
    return dict(sorted(result.items()))


def _hardware_identity() -> dict[str, object]:
    environment = capture_environment(inspect_torch=True)
    payload: dict[str, object] = {
        "hostname": environment.hostname,
        "platform": environment.platform,
        "machine": environment.machine,
        "python_version": environment.python_version,
        "python_executable": environment.python_executable,
        "loaded_modules": list(environment.loaded_modules),
        "package_versions": dict(environment.package_versions),
        "torch_version": environment.torch_version,
        "torch_xpu_available": environment.torch_xpu_available,
        "torch_xpu_device_count": environment.torch_xpu_device_count,
        "logical_cpu_count": os.cpu_count(),
        "processor": platform.processor(),
        "host": socket.gethostname(),
    }
    if environment.torch_xpu_available:
        import torch

        payload["xpu_devices"] = [
            {
                "index": index,
                "name": getattr(
                    torch.xpu.get_device_properties(index), "name", f"xpu:{index}"
                ),
                "total_memory_bytes": int(
                    getattr(torch.xpu.get_device_properties(index), "total_memory", 0)
                ),
            }
            for index in range(torch.xpu.device_count())
        ]
    else:
        payload["xpu_devices"] = []
    return payload


def m2d_execution_identity(
    *, tool_paths: Sequence[Path] = ()
) -> dict[str, object]:
    """Return the exact execution identity shared by M2D results/manifests."""

    git = capture_git_state(ROOT)
    pbs = capture_pbs_state()
    tools = (Path(__file__), *tool_paths)
    return {
        "git": {
            "commit_sha": git.commit_sha,
            "dirty": git.dirty,
            "changed_paths": list(git.changed_paths),
            "untracked_paths": list(git.untracked_paths),
            "remote_urls": list(git.remote_urls),
        },
        "interfaces": {
            "dataset_contract_version": DATASET_CONTRACT_VERSION,
            "model_input_interface_version": MODEL_INPUT_INTERFACE_VERSION,
            "evidence_token_interface_version": EVIDENCE_TOKEN_INTERFACE_VERSION,
            "composed_evidence_interface_version": (
                COMPOSED_EVIDENCE_INTERFACE_VERSION
            ),
            "world_ledger_interface_version": WORLD_LEDGER_INTERFACE_VERSION,
            "world_ledger_snapshot_version": WORLD_LEDGER_SNAPSHOT_VERSION,
            "task_head_interface_version": TASK_HEAD_INTERFACE_VERSION,
            "history_only_trajectory_input_version": (
                HISTORY_ONLY_TRAJECTORY_INPUT_VERSION
            ),
            "training_interface_version": TRAINING_INTERFACE_VERSION,
            "objective_registry_version": OBJECTIVE_REGISTRY_VERSION,
            "training_checkpoint_version": TRAINING_CHECKPOINT_VERSION,
            "dataset_mixture_version": DATASET_MIXTURE_VERSION,
        },
        "schema_sha256": _relative_digest_map(SCHEMA_PATHS),
        "schema_sha256_scheme": RAW_CHECKOUT_FILE_BYTES_SHA256_SCHEME,
        "config_sha256": _relative_digest_map(CONFIG_PATHS),
        "config_sha256_scheme": RAW_CHECKOUT_FILE_BYTES_SHA256_SCHEME,
        "tool_sha256": _relative_digest_map(tools),
        "tool_sha256_scheme": RAW_CHECKOUT_FILE_BYTES_SHA256_SCHEME,
        "pbs": {
            "job_id": pbs.job_id,
            "job_name": pbs.job_name,
            "queue": pbs.queue,
            "account": pbs.account,
            "nodefile": pbs.nodefile,
            "working_directory": pbs.working_directory,
            "execution_host": pbs.execution_host,
        },
        "hardware": _hardware_identity(),
    }


def _optimizer_step_count(payload: Mapping[str, object]) -> int:
    bounds = payload.get("bounds")
    raw_count: object | None = None
    if isinstance(bounds, Mapping):
        raw_count = bounds.get("optimizer_steps_in_successful_records")
    if raw_count is None:
        raw_count = payload.get("optimizer_steps_executed")
    if raw_count is None:
        performed = payload.get("optimizer_step_performed")
        if performed is True:
            raise ValueError(
                "M2D result claims an optimizer step without an exact bounded count"
            )
        raw_count = 0
    if isinstance(raw_count, bool):
        raise ValueError("M2D optimizer-step count must be an integer, not boolean")
    count = int(raw_count)
    if count < 0 or count > MAX_BOUNDED_OPTIMIZER_STEPS:
        raise ValueError(
            "M2D acceptance result exceeds the bounded optimizer-step allowance"
        )
    return count


def _result_record(path: Path) -> dict[str, object]:
    resolved = path.resolve()
    def reject_nonfinite(value: str) -> object:
        raise ValueError(f"Non-finite JSON constant {value!r} in M2D result")

    try:
        payload = json.loads(
            resolved.read_text(encoding="utf-8"),
            parse_constant=reject_nonfinite,
        )
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"M2D result is not readable structured JSON: {resolved}") from error
    if not isinstance(payload, Mapping) or not payload.get("schema_version"):
        raise ValueError(f"M2D result lacks schema_version: {resolved}")
    payload_digest_field = next(
        (
            name
            for name in ("canonical_payload_sha256", "semantic_payload_sha256")
            if payload.get(name) is not None
        ),
        None,
    )
    payload_digest = payload.get(payload_digest_field) if payload_digest_field else None
    if payload_digest_field is not None:
        if not isinstance(payload_digest, str) or not re.fullmatch(
            r"[0-9a-f]{64}", payload_digest
        ):
            raise ValueError(f"M2D result payload digest is malformed: {resolved}")
        digest_input = dict(payload)
        digest_input.pop(payload_digest_field)
        compact_digest = hashlib.sha256(
            json.dumps(
                digest_input,
                sort_keys=True,
                ensure_ascii=False,
                allow_nan=False,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        digest_schemes = {
            "canonical_json_line_v1": canonical_digest(digest_input),
            "canonical_json_compact_v1": compact_digest,
        }
        matching_schemes = [
            name for name, value in digest_schemes.items() if value == payload_digest
        ]
        if not matching_schemes:
            raise ValueError(f"M2D result payload digest mismatch: {resolved}")
        payload_digest_scheme = matching_schemes[0]
    else:
        payload_digest_scheme = None
    optimizer_steps = _optimizer_step_count(payload)
    return {
        "path": str(resolved),
        "sha256": file_sha256(resolved),
        "schema_version": str(payload["schema_version"]),
        "payload_digest_field": payload_digest_field,
        "payload_digest": payload_digest,
        "payload_digest_scheme": payload_digest_scheme,
        "optimizer_steps_executed": optimizer_steps,
        "optimizer_step_status": (
            "bounded_validation_steps_executed"
            if optimizer_steps
            else "no_optimizer_step"
        ),
        "declared_training_performed": payload.get("training_performed"),
        "declared_raw_dataset_mutation": payload.get("raw_dataset_mutation"),
        "declared_distributed_training_performed": payload.get(
            "distributed_training_performed",
            payload.get(
                "distributed_execution",
                payload.get("collective_or_distributed_execution"),
            ),
        ),
        "declared_large_scale_pretraining_started": payload.get(
            "large_scale_pretraining_started",
            payload.get(
                "pretraining_campaign_started",
                payload.get("pretraining_campaign"),
            ),
        ),
    }


def build_manifest(
    *,
    run_id: str,
    job_kind: str,
    result_paths: Sequence[Path],
    tool_paths: Sequence[Path],
    workload_command: Sequence[str],
) -> dict[str, object]:
    if not run_id or not job_kind or not result_paths or not workload_command:
        raise ValueError("M2D manifest identity/results/workload are required")
    result_records = [_result_record(path) for path in result_paths]
    optimizer_steps = sum(
        int(record["optimizer_steps_executed"]) for record in result_records
    )
    if optimizer_steps > MAX_BOUNDED_OPTIMIZER_STEPS:
        raise ValueError(
            "Combined M2D acceptance results exceed the optimizer-step bound"
        )
    if any(
        record["declared_large_scale_pretraining_started"] is True
        for record in result_records
    ):
        raise ValueError("An M2D acceptance result claims a pretraining campaign")
    if any(
        record["declared_raw_dataset_mutation"] is True
        for record in result_records
    ):
        raise ValueError("An M2D acceptance result claims raw dataset mutation")
    if any(
        record["declared_distributed_training_performed"] is True
        for record in result_records
    ):
        raise ValueError("An M2D acceptance result claims distributed training")
    payload: dict[str, object] = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "manifest_digest": None,
        "run_id": run_id,
        "job_kind": job_kind,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "execution_identity": m2d_execution_identity(tool_paths=tool_paths),
        "results": result_records,
        "workload_command": list(workload_command),
        "raw_dataset_mutation": False,
        "distributed_training_performed": False,
        "optimizer_execution": {
            "optimizer_step_performed": optimizer_steps > 0,
            "optimizer_steps_executed": optimizer_steps,
            "maximum_bounded_optimizer_steps": MAX_BOUNDED_OPTIMIZER_STEPS,
            "status": (
                "bounded_training_readiness_measurement"
                if optimizer_steps
                else "no_optimizer_step"
            ),
        },
        "training_performed": optimizer_steps > 0
        or any(
            record["declared_training_performed"] is True
            for record in result_records
        ),
        "large_scale_pretraining_started": False,
        "language_or_vlm": False,
        "physical_or_causal_verifier": False,
    }
    payload["manifest_digest"] = canonical_digest(payload)
    return payload


_PYTEST_COUNT = re.compile(
    r"(?P<count>\d+)\s+(?P<kind>passed|failed|skipped|deselected|xfailed|xpassed)"
)


def execute_structured_cpu_result(
    *, output: Path, command: Sequence[str]
) -> tuple[dict[str, object], int]:
    if not command:
        raise ValueError("CPU acceptance workload command cannot be empty")
    started = datetime.now(timezone.utc).isoformat()
    completed = subprocess.run(
        tuple(command),
        cwd=ROOT,
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
        check=False,
    )
    # Preserve normal PBS visibility while retaining the exact bounded tail in
    # the structured result.  Pytest output is intentionally concise under -q.
    if completed.stdout:
        print(completed.stdout, end="")
    if completed.stderr:
        print(completed.stderr, end="", file=sys.stderr)
    counts: dict[str, int] = {}
    for match in _PYTEST_COUNT.finditer(completed.stdout + "\n" + completed.stderr):
        counts[match.group("kind")] = int(match.group("count"))
    payload: dict[str, object] = {
        "schema_version": CPU_RESULT_SCHEMA_VERSION,
        "started_utc": started,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "command": list(command),
        "return_code": completed.returncode,
        "outcome": "pass" if completed.returncode == 0 else "fail",
        "pytest_counts": counts,
        "stdout": completed.stdout,
        "stderr": completed.stderr,
        "training_performed": False,
        "optimizer_step_performed": False,
    }
    payload["canonical_payload_sha256"] = canonical_digest(payload)
    write_canonical_json(output, payload)
    return payload, completed.returncode


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--job-kind", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--result", action="append", type=Path, default=[])
    parser.add_argument("--tool", action="append", type=Path, default=[])
    parser.add_argument("--execute-result", type=Path)
    parser.add_argument("--workload-command", nargs=argparse.REMAINDER, required=True)
    arguments = parser.parse_args()
    command = tuple(arguments.workload_command)
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        raise ValueError("M2D workload command cannot be empty")
    result_paths = list(arguments.result)
    return_code = 0
    if arguments.execute_result is not None:
        if result_paths:
            raise ValueError("execute-result cannot be combined with existing results")
        _, return_code = execute_structured_cpu_result(
            output=arguments.execute_result, command=command
        )
        result_paths.append(arguments.execute_result)
    manifest = build_manifest(
        run_id=arguments.run_id,
        job_kind=arguments.job_kind,
        result_paths=result_paths,
        tool_paths=arguments.tool,
        workload_command=command,
    )
    write_canonical_json(arguments.output, manifest)
    print(
        json.dumps(
            {
                "manifest": str(arguments.output.resolve()),
                "manifest_sha256": file_sha256(arguments.output),
                "manifest_digest": manifest["manifest_digest"],
                "git_sha": manifest["execution_identity"]["git"]["commit_sha"],
                "git_dirty": manifest["execution_identity"]["git"]["dirty"],
                "pbs_job_id": manifest["execution_identity"]["pbs"]["job_id"],
                "results": manifest["results"],
            },
            sort_keys=True,
        )
    )
    if return_code != 0:
        raise SystemExit(return_code)


if __name__ == "__main__":
    main()
