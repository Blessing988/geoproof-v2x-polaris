"""Fail-closed best/last and rolling-recovery checkpoint retention.

The checkpoint engine publishes immutable, manifest-last generations.  This
module adds immutable *role receipts* over those generations; it never copies
or rewrites checkpoint payloads.  Reclamation is allowed only after every
generation and validation binding has been authenticated and an immutable
plan has been published.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Mapping, Sequence

from geoproof.contracts.serialization import canonical_json_bytes
from geoproof.exceptions import ContractValidationError


RETENTION_POLICY_ID = "rolling_recovery_two_plus_best_plus_last-v1"
SELECTION_POLICY_ID = "pareto_worst_rank_then_mean_ordinal_rank_12_metrics_v1"
FORMAT_ID = "geoproof.checkpoint_retention.v0.1"
PRODUCTION_FORMAT_ID = "geoproof.production_checkpoint_retention.v0.1"
_SHA256_LENGTH = 64


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_bytes(value: object) -> bytes:
    return canonical_json_bytes(value) + b"\n"


def _safe_relative_path(root: Path, relative: object, *, label: str) -> Path:
    if not isinstance(relative, str) or not relative or "\\" in relative:
        raise ContractValidationError(f"{label} is malformed")
    candidate = Path(relative)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise ContractValidationError(f"{label} escapes the checkpoint root")
    resolved_root = root.resolve()
    resolved = (resolved_root / candidate).resolve()
    try:
        resolved.relative_to(resolved_root)
    except ValueError as error:
        raise ContractValidationError(
            f"{label} escapes the checkpoint root"
        ) from error
    return resolved


def _load_canonical_json(path: Path, *, label: str) -> Mapping[str, object]:
    if not path.is_file():
        raise ContractValidationError(f"{label} is missing")
    raw = path.read_bytes()
    if raw.startswith(b"\xef\xbb\xbf") or b"\r" in raw:
        raise ContractValidationError(f"{label} is not canonical LF UTF-8")
    try:
        value = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ContractValidationError(f"{label} is corrupt") from error
    if not isinstance(value, Mapping) or raw != _canonical_bytes(value):
        raise ContractValidationError(f"{label} is not canonical JSON")
    return value


def _validate_sha256(value: object, *, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != _SHA256_LENGTH
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ContractValidationError(f"{label} is not a lowercase SHA-256")
    return value


def _finite_numbers(value: object, *, label: str) -> None:
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return
    if isinstance(value, (int, float)):
        if not math.isfinite(float(value)):
            raise ContractValidationError(f"{label} contains a non-finite number")
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            _finite_numbers(item, label=f"{label}.{key}")
        return
    if isinstance(value, Sequence):
        for index, item in enumerate(value):
            _finite_numbers(item, label=f"{label}[{index}]")


def _checkpoint_bindings(
    checkpoint_root: Path,
    bindings: Sequence[Mapping[str, object]],
    *,
    minimum_count: int = 3,
) -> tuple[dict[str, object], ...]:
    if len(bindings) < minimum_count:
        raise ContractValidationError(
            "Rolling two-generation retention requires at least three checkpoints"
        )
    normalized: list[dict[str, object]] = []
    seen_ids: set[str] = set()
    seen_steps: set[int] = set()
    seen_artifacts: set[str] = set()
    for binding in bindings:
        checkpoint_id = binding.get("checkpoint_id")
        step = binding.get("completed_optimizer_steps")
        relative = binding.get("manifest_relative_path")
        expected_sha = _validate_sha256(
            binding.get("manifest_sha256"), label="checkpoint manifest digest"
        )
        if (
            not isinstance(checkpoint_id, str)
            or not checkpoint_id
            or isinstance(step, bool)
            or not isinstance(step, int)
            or step <= 0
            or checkpoint_id in seen_ids
            or step in seen_steps
        ):
            raise ContractValidationError("Checkpoint binding inventory is malformed")
        manifest_path = _safe_relative_path(
            checkpoint_root, relative, label="checkpoint manifest path"
        )
        if _sha256_file(manifest_path) != expected_sha:
            raise ContractValidationError("Checkpoint manifest digest differs")
        manifest = _load_canonical_json(
            manifest_path, label="checkpoint manifest"
        )
        progress = manifest.get("progress")
        publication = manifest.get("publication")
        entries = manifest.get("rank_entries")
        if (
            manifest.get("checkpoint_id") != checkpoint_id
            or not isinstance(progress, Mapping)
            or progress.get("optimizer_step") != step
            or progress.get("scheduler_step") != step
            or not isinstance(publication, Mapping)
            or publication.get("complete") is not True
            or publication.get("manifest_published_last") is not True
            or not isinstance(entries, list)
            or not entries
        ):
            raise ContractValidationError("Checkpoint manifest is incomplete")
        artifacts: list[dict[str, str]] = []
        for entry in entries:
            if not isinstance(entry, Mapping):
                raise ContractValidationError("Checkpoint rank entry is malformed")
            for field in ("shard", "world_ledger_snapshot", "world_ledger_archive"):
                descriptor = entry.get(field)
                if not isinstance(descriptor, Mapping):
                    raise ContractValidationError(
                        "Checkpoint artifact descriptor is malformed"
                    )
                artifact_relative = descriptor.get("checkpoint_relative_path")
                artifact_sha = _validate_sha256(
                    descriptor.get("sha256"), label="checkpoint artifact digest"
                )
                artifact_path = _safe_relative_path(
                    checkpoint_root,
                    artifact_relative,
                    label="checkpoint artifact path",
                )
                if (
                    artifact_relative in seen_artifacts
                    or not artifact_path.is_file()
                    or _sha256_file(artifact_path) != artifact_sha
                ):
                    raise ContractValidationError(
                        "Checkpoint artifact is missing, shared, or changed"
                    )
                seen_artifacts.add(str(artifact_relative))
                artifacts.append(
                    {"checkpoint_relative_path": str(artifact_relative), "sha256": artifact_sha}
                )
        seen_ids.add(checkpoint_id)
        seen_steps.add(step)
        normalized.append(
            {
                "checkpoint_id": checkpoint_id,
                "completed_optimizer_steps": step,
                "manifest_relative_path": str(relative),
                "manifest_sha256": expected_sha,
                "artifacts": artifacts,
            }
        )
    normalized.sort(key=lambda row: int(row["completed_optimizer_steps"]))
    return tuple(normalized)


def _validated_best_step(
    screen: Mapping[str, object], *, expected_steps: tuple[int, ...]
) -> int:
    integrity = screen.get("integrity")
    selection = screen.get("selection")
    partition = screen.get("partition")
    if (
        screen.get("outcome") != "pass"
        or not isinstance(integrity, Mapping)
        or integrity.get("checkpoint_steps") != list(expected_steps)
        or integrity.get("exact_same_sample_uids_and_roles") is not True
        or integrity.get("source_checkpoints_modified") is not False
        or integrity.get("raw_dataset_mutated") is not False
        or integrity.get("training_performed") is not False
        or not isinstance(partition, Mapping)
        or partition.get("selection_partition") != "evaluation"
        or partition.get("label_or_prediction_dependent") is not False
        or not isinstance(selection, Mapping)
        or selection.get("policy_id") != SELECTION_POLICY_ID
        or selection.get("policy_predeclared_before_score_observation") is not True
        or selection.get("full_training_authorized") is not False
    ):
        raise ContractValidationError(
            "Read-only validation evidence is not eligible for best selection"
        )
    ranking = selection.get("ranking")
    if not isinstance(ranking, list) or len(ranking) != len(expected_steps):
        raise ContractValidationError("Validation ranking is incomplete")
    ranked_steps = tuple(row.get("checkpoint_step") for row in ranking if isinstance(row, Mapping))
    ranks = tuple(row.get("selection_rank") for row in ranking if isinstance(row, Mapping))
    if set(ranked_steps) != set(expected_steps) or ranks != tuple(
        range(1, len(expected_steps) + 1)
    ):
        raise ContractValidationError("Validation ranking is malformed")
    _finite_numbers(ranking, label="validation ranking")
    return int(ranked_steps[0])


def _publish_immutable_json(path: Path, payload: Mapping[str, object]) -> dict[str, object]:
    raw = _canonical_bytes(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if not path.is_file() or path.read_bytes() != raw:
            raise ContractValidationError("Retention receipt already exists with other bytes")
        return {
            "checkpoint_relative_path": path.as_posix(),
            "sha256": _sha256_bytes(raw),
            "size_bytes": len(raw),
        }
    try:
        with path.open("xb") as handle:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
    except FileExistsError as error:
        raise ContractValidationError("Retention receipt already exists") from error
    return {
        "checkpoint_relative_path": path.as_posix(),
        "sha256": _sha256_bytes(raw),
        "size_bytes": len(raw),
    }


def _resume_plan(receipt_root: Path, *, run_id: str) -> Mapping[str, object] | None:
    plan_root = receipt_root / "plans"
    if not plan_root.exists():
        return None
    candidates = sorted(plan_root.glob("retention-plan-*.json"))
    if not candidates:
        return None
    if len(candidates) != 1:
        raise ContractValidationError("Retention receipt root has multiple plans")
    path = candidates[0]
    plan = _load_canonical_json(path, label="retention plan")
    digest = _sha256_bytes(canonical_json_bytes(plan))
    if (
        path.name != f"retention-plan-{digest}.json"
        or plan.get("format_id") != FORMAT_ID
        or plan.get("policy_id") != RETENTION_POLICY_ID
        or plan.get("run_id") != run_id
        or plan.get("state") != "authenticated_reclamation_plan"
    ):
        raise ContractValidationError("Existing retention plan identity differs")
    return plan


def _validate_planned_bindings(value: object) -> tuple[dict[str, object], ...]:
    if not isinstance(value, list) or len(value) < 3:
        raise ContractValidationError("Existing retention plan checkpoint inventory differs")
    rows: list[dict[str, object]] = []
    seen_steps: set[int] = set()
    seen_ids: set[str] = set()
    for item in value:
        if not isinstance(item, Mapping):
            raise ContractValidationError("Existing retention checkpoint is malformed")
        checkpoint_id = item.get("checkpoint_id")
        step = item.get("completed_optimizer_steps")
        manifest_relative = item.get("manifest_relative_path")
        manifest_sha = _validate_sha256(
            item.get("manifest_sha256"), label="planned checkpoint manifest digest"
        )
        artifacts = item.get("artifacts")
        if (
            not isinstance(checkpoint_id, str)
            or not checkpoint_id
            or isinstance(step, bool)
            or not isinstance(step, int)
            or step <= 0
            or step in seen_steps
            or checkpoint_id in seen_ids
            or not isinstance(manifest_relative, str)
            or not isinstance(artifacts, list)
            or not artifacts
        ):
            raise ContractValidationError("Existing retention checkpoint is malformed")
        normalized_artifacts: list[dict[str, str]] = []
        for artifact in artifacts:
            if not isinstance(artifact, Mapping):
                raise ContractValidationError("Existing retention artifact is malformed")
            relative = artifact.get("checkpoint_relative_path")
            sha = _validate_sha256(
                artifact.get("sha256"), label="planned checkpoint artifact digest"
            )
            if not isinstance(relative, str):
                raise ContractValidationError("Existing retention artifact is malformed")
            normalized_artifacts.append(
                {"checkpoint_relative_path": relative, "sha256": sha}
            )
        seen_steps.add(step)
        seen_ids.add(checkpoint_id)
        rows.append(
            {
                "checkpoint_id": checkpoint_id,
                "completed_optimizer_steps": step,
                "manifest_relative_path": manifest_relative,
                "manifest_sha256": manifest_sha,
                "artifacts": normalized_artifacts,
            }
        )
    rows.sort(key=lambda row: int(row["completed_optimizer_steps"]))
    return tuple(rows)


def _reclaim_planned_checkpoint(root: Path, row: Mapping[str, object]) -> int:
    artifacts = row.get("artifacts")
    if not isinstance(artifacts, list):
        raise ContractValidationError("Planned checkpoint artifacts are malformed")
    for artifact in artifacts:
        if not isinstance(artifact, Mapping):
            raise ContractValidationError("Planned checkpoint artifact is malformed")
        path = _safe_relative_path(
            root,
            artifact.get("checkpoint_relative_path"),
            label="reclaimed artifact path",
        )
        expected_sha = _validate_sha256(
            artifact.get("sha256"), label="reclaimed artifact digest"
        )
        if path.exists():
            if not path.is_file() or _sha256_file(path) != expected_sha:
                raise ContractValidationError("Reclaimed artifact changed after planning")
            path.unlink()
    manifest_path = _safe_relative_path(
        root, row.get("manifest_relative_path"), label="reclaimed manifest path"
    )
    expected_manifest_sha = _validate_sha256(
        row.get("manifest_sha256"), label="reclaimed manifest digest"
    )
    if manifest_path.exists():
        if not manifest_path.is_file() or _sha256_file(manifest_path) != expected_manifest_sha:
            raise ContractValidationError("Reclaimed manifest changed after planning")
        manifest_path.unlink()
    return len(artifacts)


def finalize_checkpoint_retention(
    checkpoint_root: str | Path,
    checkpoint_bindings: Sequence[Mapping[str, object]],
    validation_screen: Mapping[str, object],
    *,
    receipt_root: str | Path,
    run_id: str,
    recovery_generations: int = 2,
) -> Mapping[str, object]:
    """Authenticate, select, publish roles, and reclaim unprotected generations."""

    if recovery_generations != 2:
        raise ContractValidationError("The frozen recovery generation count must be two")
    if not isinstance(run_id, str) or not run_id or any(
        character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-"
        for character in run_id
    ):
        raise ContractValidationError("Retention run ID is not path safe")
    root = Path(checkpoint_root).resolve()
    receipts = Path(receipt_root).resolve()
    resumed_plan = _resume_plan(receipts, run_id=run_id)
    bindings = (
        _checkpoint_bindings(root, checkpoint_bindings)
        if resumed_plan is None
        else _validate_planned_bindings(resumed_plan.get("checkpoints"))
    )
    steps = tuple(int(row["completed_optimizer_steps"]) for row in bindings)
    best_step = _validated_best_step(validation_screen, expected_steps=steps)
    by_step = {int(row["completed_optimizer_steps"]): row for row in bindings}
    recovery_steps = steps[-recovery_generations:]
    last_step = steps[-1]
    protected_steps = tuple(sorted({best_step, last_step, *recovery_steps}))
    reclaim_steps = tuple(step for step in steps if step not in protected_steps)
    role_rows = {
        "best": [best_step],
        "last": [last_step],
        "recovery": list(recovery_steps),
    }
    plan = {
        "format_id": FORMAT_ID,
        "policy_id": RETENTION_POLICY_ID,
        "run_id": run_id,
        "state": "authenticated_reclamation_plan",
        "selection_policy_id": SELECTION_POLICY_ID,
        "recovery_generations": recovery_generations,
        "roles": role_rows,
        "protected_steps": list(protected_steps),
        "reclaim_steps": list(reclaim_steps),
        "checkpoints": [dict(row) for row in bindings],
        "all_checkpoint_manifests_and_artifacts_authenticated": True,
        "best_has_authenticated_read_only_validation_evidence": True,
        "successor_authenticated_before_reclamation": True,
        "active_or_only_recovery_checkpoint_deleted": False,
        "checkpoint_payloads_rewritten": False,
    }
    plan_digest = _sha256_bytes(canonical_json_bytes(plan))
    plan_path = receipts / "plans" / f"retention-plan-{plan_digest}.json"
    if resumed_plan is not None and dict(resumed_plan) != plan:
        raise ContractValidationError("Existing retention plan no longer matches inputs")
    _publish_immutable_json(plan_path, plan)

    protected_bindings = _checkpoint_bindings(
        root,
        [by_step[step] for step in protected_steps],
        minimum_count=1,
    )
    protected_by_step = {
        int(row["completed_optimizer_steps"]): row for row in protected_bindings
    }

    reclaimed: list[dict[str, object]] = []
    for step in reclaim_steps:
        row = by_step[step]
        artifact_count = _reclaim_planned_checkpoint(root, row)
        reclaimed.append(
            {
                "checkpoint_id": row["checkpoint_id"],
                "completed_optimizer_steps": step,
                "manifest_sha256_before_reclamation": row["manifest_sha256"],
                "artifact_count": artifact_count,
                "manifest_deleted_last": True,
            }
        )

    role_receipts: list[dict[str, object]] = []
    for role, role_steps in role_rows.items():
        for step in role_steps:
            row = protected_by_step[step]
            role_payload = {
                "format_id": FORMAT_ID,
                "policy_id": RETENTION_POLICY_ID,
                "run_id": run_id,
                "role": role,
                "checkpoint_id": row["checkpoint_id"],
                "completed_optimizer_steps": step,
                "manifest_relative_path": row["manifest_relative_path"],
                "manifest_sha256": row["manifest_sha256"],
                "immutable_reference_only": True,
                "checkpoint_payload_copied": False,
                "checkpoint_payload_rewritten": False,
            }
            role_path = receipts / "roles" / role / f"{row['checkpoint_id']}.json"
            publication = _publish_immutable_json(role_path, role_payload)
            role_receipts.append({**role_payload, "receipt": publication})

    state = {
        "format_id": FORMAT_ID,
        "policy_id": RETENTION_POLICY_ID,
        "run_id": run_id,
        "outcome": "pass",
        "plan_sha256": plan_digest,
        "selection_policy_id": SELECTION_POLICY_ID,
        "recovery_generations": recovery_generations,
        "roles": role_rows,
        "role_receipts": role_receipts,
        "protected_steps": list(protected_steps),
        "reclaimed_steps": list(reclaim_steps),
        "reclaimed_checkpoints": reclaimed,
        "remaining_checkpoint_steps": list(protected_steps),
        "best_checkpoint_step": best_step,
        "last_checkpoint_step": last_step,
        "recovery_checkpoint_steps": list(recovery_steps),
        "best_has_authenticated_read_only_validation_evidence": True,
        "protected_manifests_and_artifacts_reauthenticated_after_reclamation": True,
        "manifest_deleted_after_its_artifacts": True,
        "checkpoint_payloads_rewritten": False,
        "checkpoint_payloads_copied_for_roles": False,
        "raw_dataset_mutated": False,
        "training_performed": False,
    }
    state_digest = _sha256_bytes(canonical_json_bytes(state))
    state_path = receipts / "states" / f"retention-state-{state_digest}.json"
    publication = _publish_immutable_json(state_path, state)
    return {**state, "publication": publication}


def _production_cycle_paths(
    receipt_root: Path, *, last_step: int
) -> tuple[tuple[Path, ...], tuple[Path, ...]]:
    plan_paths = tuple(
        sorted(
            (receipt_root / "plans").glob(
                f"production-cycle-{last_step:012d}-*.json"
            )
        )
    )
    state_paths = tuple(
        sorted(
            (receipt_root / "states").glob(
                f"production-cycle-{last_step:012d}-*.json"
            )
        )
    )
    if len(plan_paths) > 1 or len(state_paths) > 1:
        raise ContractValidationError("Production retention cycle is forked")
    return plan_paths, state_paths


def _latest_production_state(
    receipt_root: Path, *, run_id: str, before_step: int
) -> tuple[Mapping[str, object] | None, str | None]:
    state_root = receipt_root / "states"
    candidates: list[tuple[int, Path, Mapping[str, object], str]] = []
    if not state_root.exists():
        return None, None
    for path in sorted(state_root.glob("production-cycle-*.json")):
        state = _load_canonical_json(path, label="production retention state")
        step = state.get("last_checkpoint_step")
        if (
            state.get("format_id") != PRODUCTION_FORMAT_ID
            or state.get("policy_id") != RETENTION_POLICY_ID
            or state.get("run_id") != run_id
            or state.get("outcome") != "pass"
            or isinstance(step, bool)
            or not isinstance(step, int)
            or step <= 0
        ):
            raise ContractValidationError("Production retention state identity differs")
        raw = path.read_bytes()
        digest = _sha256_bytes(raw)
        if path.name != f"production-cycle-{step:012d}-{digest}.json":
            raise ContractValidationError("Production retention state name differs")
        if step < before_step:
            candidates.append((step, path, state, digest))
    if not candidates:
        return None, None
    candidates.sort(key=lambda row: row[0])
    step, _path, state, digest = candidates[-1]
    if sum(candidate_step == step for candidate_step, *_ in candidates) != 1:
        raise ContractValidationError("Production retention history is forked")
    return state, digest


def _validation_checkpoint_steps(screen: Mapping[str, object]) -> tuple[int, ...]:
    integrity = screen.get("integrity")
    values = integrity.get("checkpoint_steps") if isinstance(integrity, Mapping) else None
    if (
        not isinstance(values, list)
        or len(values) < 1
        or any(isinstance(value, bool) or not isinstance(value, int) or value <= 0 for value in values)
        or len(values) != len(set(values))
        or values != sorted(values)
    ):
        raise ContractValidationError("Validation checkpoint inventory is malformed")
    return tuple(values)


def advance_production_checkpoint_retention(
    checkpoint_root: str | Path,
    checkpoint_bindings: Sequence[Mapping[str, object]],
    validation_screen: Mapping[str, object],
    *,
    receipt_root: str | Path,
    run_id: str,
    recovery_generations: int = 2,
) -> Mapping[str, object]:
    """Advance one immutable production best/last/recovery retention cycle.

    A cycle is run only after a full validation event.  The prior scientific
    best must participate in every later comparison, while the last and two
    rolling recovery generations follow publication order independently of
    model quality.  Plans and states form an immutable step-indexed chain, so
    a finalizer interrupted during reclamation can safely resume.
    """

    if recovery_generations != 2:
        raise ContractValidationError("The frozen recovery generation count must be two")
    if not isinstance(run_id, str) or not run_id or any(
        character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-"
        for character in run_id
    ):
        raise ContractValidationError("Retention run ID is not path safe")
    root = Path(checkpoint_root).resolve()
    receipts = Path(receipt_root).resolve()
    raw_steps = tuple(
        sorted(
            int(row.get("completed_optimizer_steps", -1))
            for row in checkpoint_bindings
            if isinstance(row, Mapping)
        )
    )
    if len(raw_steps) < 3 or raw_steps[0] <= 0 or len(raw_steps) != len(set(raw_steps)):
        raise ContractValidationError("Production checkpoint inventory is malformed")
    last_step = raw_steps[-1]
    plan_paths, state_paths = _production_cycle_paths(receipts, last_step=last_step)
    if state_paths:
        if not plan_paths:
            raise ContractValidationError(
                "Production retention state lacks its immutable plan"
            )
        plan = _load_canonical_json(
            plan_paths[0], label="production retention cycle plan"
        )
        plan_digest = _sha256_bytes(canonical_json_bytes(plan))
        planned = _validate_planned_bindings(plan.get("checkpoints"))
        if tuple(
            int(row["completed_optimizer_steps"]) for row in planned
        ) != raw_steps:
            raise ContractValidationError(
                "Completed production retention inventory differs"
            )
        candidate_steps = _validation_checkpoint_steps(validation_screen)
        observed_best = _validated_best_step(
            validation_screen, expected_steps=candidate_steps
        )
        state = _load_canonical_json(
            state_paths[0], label="production retention cycle state"
        )
        if (
            state.get("format_id") != PRODUCTION_FORMAT_ID
            or state.get("run_id") != run_id
            or state.get("last_checkpoint_step") != last_step
            or state.get("validated_candidate_steps") != list(candidate_steps)
            or state.get("best_checkpoint_step") != observed_best
            or state.get("plan_sha256") != plan_digest
        ):
            raise ContractValidationError("Production retention cycle state differs")
        return {
            **state,
            "publication": {
                "checkpoint_relative_path": state_paths[0].as_posix(),
                "sha256": _sha256_file(state_paths[0]),
                "size_bytes": state_paths[0].stat().st_size,
            },
        }

    prior_state, prior_state_sha = _latest_production_state(
        receipts, run_id=run_id, before_step=last_step
    )
    if plan_paths:
        plan = _load_canonical_json(
            plan_paths[0], label="production retention cycle plan"
        )
        bindings = _validate_planned_bindings(plan.get("checkpoints"))
    else:
        bindings = _checkpoint_bindings(root, checkpoint_bindings)
    steps = tuple(int(row["completed_optimizer_steps"]) for row in bindings)
    if steps != raw_steps:
        raise ContractValidationError("Production checkpoint inventory changed")
    by_step = {int(row["completed_optimizer_steps"]): row for row in bindings}
    candidate_steps = _validation_checkpoint_steps(validation_screen)
    if not set(candidate_steps).issubset(by_step) or last_step not in candidate_steps:
        raise ContractValidationError(
            "Full validation must include the newest production checkpoint"
        )
    if prior_state is None:
        if candidate_steps != steps:
            raise ContractValidationError(
                "The first production retention cycle must validate every checkpoint"
            )
    else:
        prior_best = prior_state.get("best_checkpoint_step")
        if prior_best not in candidate_steps or prior_best not in by_step:
            raise ContractValidationError(
                "Full validation must re-evaluate the prior scientific best"
            )
    best_step = _validated_best_step(
        validation_screen, expected_steps=candidate_steps
    )
    recovery_steps = steps[-recovery_generations:]
    protected_steps = tuple(sorted({best_step, last_step, *recovery_steps}))
    reclaim_steps = tuple(step for step in steps if step not in protected_steps)
    role_rows = {
        "best": [best_step],
        "last": [last_step],
        "recovery": list(recovery_steps),
    }
    plan = {
        "format_id": PRODUCTION_FORMAT_ID,
        "policy_id": RETENTION_POLICY_ID,
        "run_id": run_id,
        "state": "authenticated_reclamation_plan",
        "cycle_terminal_step": last_step,
        "predecessor_state_sha256": prior_state_sha,
        "selection_policy_id": SELECTION_POLICY_ID,
        "validated_candidate_steps": list(candidate_steps),
        "recovery_generations": recovery_generations,
        "roles": role_rows,
        "protected_steps": list(protected_steps),
        "reclaim_steps": list(reclaim_steps),
        "checkpoints": [dict(row) for row in bindings],
        "all_checkpoint_manifests_and_artifacts_authenticated": True,
        "best_has_authenticated_read_only_validation_evidence": True,
        "prior_best_revalidated": prior_state is not None,
        "successor_authenticated_before_reclamation": True,
        "checkpoint_payloads_rewritten": False,
    }
    plan_digest = _sha256_bytes(canonical_json_bytes(plan))
    plan_path = (
        receipts
        / "plans"
        / f"production-cycle-{last_step:012d}-{plan_digest}.json"
    )
    if plan_paths and dict(
        _load_canonical_json(plan_paths[0], label="production retention cycle plan")
    ) != plan:
        raise ContractValidationError("Existing production retention plan differs")
    _publish_immutable_json(plan_path, plan)

    protected_bindings = _checkpoint_bindings(
        root,
        [by_step[step] for step in protected_steps],
        minimum_count=1,
    )
    protected_by_step = {
        int(row["completed_optimizer_steps"]): row for row in protected_bindings
    }
    reclaimed: list[dict[str, object]] = []
    for step in reclaim_steps:
        row = by_step[step]
        reclaimed.append(
            {
                "checkpoint_id": row["checkpoint_id"],
                "completed_optimizer_steps": step,
                "manifest_sha256_before_reclamation": row["manifest_sha256"],
                "artifact_count": _reclaim_planned_checkpoint(root, row),
                "manifest_deleted_last": True,
            }
        )

    role_receipts: list[dict[str, object]] = []
    for role, role_steps in role_rows.items():
        for step in role_steps:
            row = protected_by_step[step]
            role_payload = {
                "format_id": PRODUCTION_FORMAT_ID,
                "policy_id": RETENTION_POLICY_ID,
                "run_id": run_id,
                "cycle_terminal_step": last_step,
                "role": role,
                "checkpoint_id": row["checkpoint_id"],
                "completed_optimizer_steps": step,
                "manifest_relative_path": row["manifest_relative_path"],
                "manifest_sha256": row["manifest_sha256"],
                "immutable_reference_only": True,
                "checkpoint_payload_copied": False,
                "checkpoint_payload_rewritten": False,
            }
            role_path = (
                receipts
                / "cycles"
                / f"step-{last_step:012d}"
                / "roles"
                / role
                / f"{row['checkpoint_id']}.json"
            )
            publication = _publish_immutable_json(role_path, role_payload)
            role_receipts.append({**role_payload, "receipt": publication})

    state = {
        "format_id": PRODUCTION_FORMAT_ID,
        "policy_id": RETENTION_POLICY_ID,
        "run_id": run_id,
        "outcome": "pass",
        "cycle_terminal_step": last_step,
        "predecessor_state_sha256": prior_state_sha,
        "plan_sha256": plan_digest,
        "selection_policy_id": SELECTION_POLICY_ID,
        "validated_candidate_steps": list(candidate_steps),
        "recovery_generations": recovery_generations,
        "roles": role_rows,
        "role_receipts": role_receipts,
        "protected_steps": list(protected_steps),
        "reclaimed_steps": list(reclaim_steps),
        "reclaimed_checkpoints": reclaimed,
        "remaining_checkpoint_steps": list(protected_steps),
        "best_checkpoint_step": best_step,
        "last_checkpoint_step": last_step,
        "recovery_checkpoint_steps": list(recovery_steps),
        "best_has_authenticated_read_only_validation_evidence": True,
        "prior_best_revalidated": prior_state is not None,
        "protected_manifests_and_artifacts_reauthenticated_after_reclamation": True,
        "manifest_deleted_after_its_artifacts": True,
        "checkpoint_payloads_rewritten": False,
        "checkpoint_payloads_copied_for_roles": False,
        "raw_dataset_mutated": False,
        "training_performed": False,
    }
    state_raw = _canonical_bytes(state)
    state_digest = _sha256_bytes(state_raw)
    state_path = (
        receipts
        / "states"
        / f"production-cycle-{last_step:012d}-{state_digest}.json"
    )
    publication = _publish_immutable_json(state_path, state)
    return {**state, "publication": publication}


__all__ = [
    "FORMAT_ID",
    "PRODUCTION_FORMAT_ID",
    "RETENTION_POLICY_ID",
    "SELECTION_POLICY_ID",
    "advance_production_checkpoint_retention",
    "finalize_checkpoint_retention",
]
