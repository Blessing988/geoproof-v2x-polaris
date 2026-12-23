"""Fail-closed assessment for the fresh mixed-schedule M2F-A canary.

The canary exercises the production data schedule and exact checkpoint writer.
It is a systems and learning-health gate, not a held-out generalization test.
"""

from __future__ import annotations

import math
from statistics import median
from typing import Mapping, Sequence

from geoproof.exceptions import ContractValidationError


M2FA_MIXED_CHECKPOINT_CANARY_ASSESSMENT_POLICY_ID = (
    "geoproof-m2fa-fresh-mixed-checkpoint-canary-assessment-v1"
)
M2FA_MIXED_CHECKPOINT_RESUME_CANARY_ASSESSMENT_POLICY_ID = (
    "geoproof-m2fa-mixed-checkpoint-40-to-60-resume-assessment-v1"
)


def _finite_float(value: object, label: str) -> float:
    if isinstance(value, bool):
        raise ContractValidationError(f"{label} is not finite")
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise ContractValidationError(f"{label} is not finite") from error
    if not math.isfinite(result):
        raise ContractValidationError(f"{label} is not finite")
    return result


def _positive_int(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ContractValidationError(f"{label} is not a positive integer")
    return value


def _sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def assess_mixed_checkpoint_canary(
    step_rows: Sequence[Mapping[str, object]],
    checkpoint_history: Sequence[Mapping[str, object]],
    checkpoint_publications: Sequence[Mapping[str, object]],
    contract_binding: Mapping[str, object],
) -> Mapping[str, object]:
    """Assess exact schedule, finite learning, and checkpoint publication."""

    execution = contract_binding.get("execution")
    acceptance = contract_binding.get("acceptance")
    if not isinstance(execution, Mapping) or not isinstance(acceptance, Mapping):
        raise ContractValidationError("M2F-A mixed canary contract is incomplete")
    expected_steps = _positive_int(
        execution.get("optimizer_updates"), "canary optimizer updates"
    )
    schedule = execution.get("schedule_prefix")
    checkpoint_steps = execution.get("checkpoint_completed_optimizer_steps")
    if (
        not isinstance(schedule, list)
        or len(schedule) != expected_steps
        or any(not isinstance(value, str) or not value for value in schedule)
    ):
        raise ContractValidationError("M2F-A mixed canary schedule is malformed")
    if (
        not isinstance(checkpoint_steps, list)
        or not checkpoint_steps
        or any(
            isinstance(value, bool) or not isinstance(value, int) or value <= 0
            for value in checkpoint_steps
        )
    ):
        raise ContractValidationError(
            "M2F-A mixed canary checkpoint steps are malformed"
        )
    expected_checkpoint_steps = tuple(checkpoint_steps)
    publication_checkpoint_steps = execution.get(
        "checkpoint_publication_steps", checkpoint_steps
    )
    if (
        not isinstance(publication_checkpoint_steps, list)
        or not publication_checkpoint_steps
        or any(
            isinstance(value, bool) or not isinstance(value, int) or value <= 0
            for value in publication_checkpoint_steps
        )
    ):
        raise ContractValidationError(
            "M2F-A mixed canary publication steps are malformed"
        )
    expected_publication_steps = tuple(publication_checkpoint_steps)
    expected_checkpoint_rank_count = _positive_int(
        acceptance.get("checkpoint_rank_shards_required_per_step"),
        "checkpoint rank-shard count",
    )
    total_loss_limit = _finite_float(
        acceptance.get("maximum_total_loss"), "maximum total loss"
    )
    uncertainty_limit = _finite_float(
        acceptance.get("maximum_global_normalized_uncertainty_nll"),
        "maximum uncertainty NLL",
    )
    consistency_tolerance = _finite_float(
        acceptance.get("objective_total_consistency_relative_tolerance"),
        "objective-total tolerance",
    )
    clip_limit = _finite_float(
        acceptance.get("maximum_gradient_l2_norm"), "maximum gradient norm"
    )
    required_objectives = acceptance.get("required_active_objectives")
    if (
        not isinstance(required_objectives, list)
        or not required_objectives
        or any(
            not isinstance(objective_id, str) or not objective_id
            for objective_id in required_objectives
        )
        or len(required_objectives) != len(set(required_objectives))
    ):
        raise ContractValidationError(
            "M2F-A mixed canary required objectives are malformed"
        )
    objectness_gate = acceptance.get("objectness_label_health")
    if objectness_gate is not None and not isinstance(objectness_gate, Mapping):
        raise ContractValidationError(
            "M2F-A mixed canary objectness gate is malformed"
        )
    if isinstance(objectness_gate, Mapping):
        if (
            objectness_gate.get("policy_id")
            != "geoproof-objectness-label-and-learning-forensics-v1"
            or objectness_gate.get("require_diagnostics_on_every_active_step")
            is not True
        ):
            raise ContractValidationError(
                "M2F-A mixed canary objectness policy differs"
            )
        minimum_objectness_active_steps = _positive_int(
            objectness_gate.get("minimum_world_detection_active_steps"),
            "minimum objectness-active steps",
        )
        minimum_objectness_positives = _positive_int(
            objectness_gate.get("minimum_matched_positives_total"),
            "minimum objectness positives",
        )
        minimum_objectness_negatives = _positive_int(
            objectness_gate.get("minimum_proven_negatives_total"),
            "minimum objectness negatives",
        )
        minimum_complete_samples = _positive_int(
            objectness_gate.get("minimum_complete_annotation_samples_total"),
            "minimum complete-annotation samples",
        )
    else:
        minimum_objectness_active_steps = 0
        minimum_objectness_positives = 0
        minimum_objectness_negatives = 0
        minimum_complete_samples = 0
    if min(total_loss_limit, uncertainty_limit, clip_limit) <= 0.0:
        raise ContractValidationError("M2F-A mixed canary numeric gates differ")
    if consistency_tolerance < 0.0:
        raise ContractValidationError("M2F-A mixed canary tolerance is negative")

    errors: list[str] = []
    observed_steps: list[int] = []
    observed_components: list[str] = []
    total_losses: list[float] = []
    objective_losses: dict[str, list[float]] = {}
    uncertainty_losses: list[float] = []
    seen_samples: set[str] = set()
    clipped_steps: list[int] = []
    maximum_pre_clip = 0.0
    maximum_post_clip = 0.0
    objectness_active_steps = 0
    objectness_matched_positives = 0
    objectness_proven_negatives = 0
    objectness_ignored_unknowns = 0
    objectness_complete_samples = 0

    if len(step_rows) != expected_steps:
        errors.append(f"observed {len(step_rows)} steps instead of {expected_steps}")
    for index, row in enumerate(step_rows, start=1):
        try:
            step = int(row.get("optimizer_step", -1))
        except (TypeError, ValueError):
            step = -1
        component = row.get("component_id")
        observed_steps.append(step)
        observed_components.append(str(component))
        if step != index:
            errors.append(f"step ordering differs at record {index}")
        if index <= len(schedule) and component != schedule[index - 1]:
            errors.append(f"component differs at step {index}")
        if (
            row.get("optimizer_update_applied") is not True
            or row.get("scheduler_update_applied") is not True
        ):
            errors.append(f"optimizer/scheduler update differs at step {index}")

        sample_uids = row.get("global_sample_uids")
        if (
            not isinstance(sample_uids, list)
            or not sample_uids
            or any(not isinstance(value, str) or not value for value in sample_uids)
            or len(sample_uids) != len(set(sample_uids))
            or row.get("realized_global_batch_size") != len(sample_uids)
        ):
            errors.append(f"global sample evidence differs at step {index}")
        else:
            repeated = seen_samples.intersection(sample_uids)
            if repeated:
                errors.append(f"global sample was repeated at step {index}")
            seen_samples.update(sample_uids)

        try:
            total = _finite_float(row.get("total_loss"), "total loss")
        except ContractValidationError:
            errors.append(f"total loss is non-finite at step {index}")
            total = math.nan
        total_losses.append(total)
        if math.isfinite(total) and abs(total) > total_loss_limit:
            errors.append(f"total loss exceeds its gate at step {index}")

        objectives = row.get("objective_accounting")
        world_detection_active = False
        if not isinstance(objectives, Mapping) or not objectives:
            errors.append(f"objective accounting is absent at step {index}")
        else:
            weighted_sum = 0.0
            for objective_id, objective in objectives.items():
                if not isinstance(objective_id, str) or not isinstance(
                    objective, Mapping
                ):
                    errors.append(f"objective accounting is malformed at step {index}")
                    continue
                if objective.get("globally_active") is not True:
                    continue
                if objective_id == "world_detection":
                    world_detection_active = True
                try:
                    normalized = _finite_float(
                        objective.get("global_normalized_loss"),
                        f"{objective_id} normalized loss",
                    )
                    weighted = _finite_float(
                        objective.get("weighted_loss"),
                        f"{objective_id} weighted loss",
                    )
                except ContractValidationError:
                    errors.append(
                        f"objective {objective_id} is non-finite at step {index}"
                    )
                    continue
                weighted_sum += weighted
                objective_losses.setdefault(objective_id, []).append(normalized)
                if objective_id == "learned_uncertainty_nll":
                    uncertainty_losses.append(normalized)
                    if abs(normalized) > uncertainty_limit:
                        errors.append(
                            f"uncertainty NLL exceeds its gate at step {index}"
                        )
                    diagnostics = row.get("learned_uncertainty_diagnostics")
                    if (
                        not isinstance(diagnostics, Mapping)
                        or diagnostics.get("policy_id")
                        != "geoproof-learned-uncertainty-step-diagnostics-v3"
                        or int(diagnostics.get("valid_count", 0)) <= 0
                        or int(diagnostics.get("gated_residual_count", 0)) <= 0
                    ):
                        errors.append(
                            f"uncertainty diagnostics differ at step {index}"
                        )
            if math.isfinite(total):
                scale = max(abs(total), abs(weighted_sum), 1.0)
                if abs(total - weighted_sum) > consistency_tolerance * scale:
                    errors.append(f"objective total differs at step {index}")

        if isinstance(objectness_gate, Mapping) and world_detection_active:
            objectness_active_steps += 1
            objectness = row.get("objectness_learning_diagnostics")
            if not isinstance(objectness, Mapping):
                errors.append(f"objectness diagnostics are absent at step {index}")
            else:
                if (
                    objectness.get("policy_id") != objectness_gate.get("policy_id")
                    or not _sha256(objectness.get("global_label_contract_sha256"))
                ):
                    errors.append(
                        f"objectness contract evidence differs at step {index}"
                    )
                count_fields = (
                    "matched_positive_count",
                    "proven_negative_count",
                    "ignored_unknown_count",
                    "complete_annotation_sample_count",
                )
                counts: dict[str, int] = {}
                for field in count_fields:
                    value = objectness.get(field)
                    if (
                        isinstance(value, bool)
                        or not isinstance(value, int)
                        or value < 0
                    ):
                        errors.append(
                            f"objectness {field} differs at step {index}"
                        )
                    else:
                        counts[field] = value
                objectness_matched_positives += counts.get(
                    "matched_positive_count", 0
                )
                objectness_proven_negatives += counts.get(
                    "proven_negative_count", 0
                )
                objectness_ignored_unknowns += counts.get(
                    "ignored_unknown_count", 0
                )
                objectness_complete_samples += counts.get(
                    "complete_annotation_sample_count", 0
                )
                for field, count_field in (
                    ("positive_bce", "matched_positive_count"),
                    ("negative_bce", "proven_negative_count"),
                    ("positive_probability", "matched_positive_count"),
                    ("negative_probability", "proven_negative_count"),
                    ("ignored_probability", "ignored_unknown_count"),
                ):
                    distribution = objectness.get(field)
                    expected_count = counts.get(count_field)
                    if (
                        not isinstance(distribution, Mapping)
                        or expected_count is None
                        or distribution.get("selected_count") != expected_count
                    ):
                        errors.append(
                            f"objectness {field} distribution differs at step {index}"
                        )
                        continue
                    mean = distribution.get("mean")
                    if expected_count:
                        try:
                            _finite_float(mean, f"objectness {field} mean")
                        except ContractValidationError:
                            errors.append(
                                f"objectness {field} is non-finite at step {index}"
                            )
                    elif mean is not None:
                        errors.append(
                            f"empty objectness {field} mean differs at step {index}"
                        )

        gradient = row.get("gradient_diagnostics")
        if (
            not isinstance(gradient, Mapping)
            or gradient.get("nonfinite_parameters") not in ([], ())
            or gradient.get("partially_present_parameters") not in ([], ())
        ):
            errors.append(f"gradient health differs at step {index}")
        clipping = row.get("gradient_clipping")
        if not isinstance(clipping, Mapping):
            errors.append(f"gradient clipping is absent at step {index}")
        else:
            try:
                pre_clip = _finite_float(
                    clipping.get("pre_clip_global_l2_norm"), "pre-clip norm"
                )
                post_clip = _finite_float(
                    clipping.get("post_clip_global_l2_norm"), "post-clip norm"
                )
                maximum = _finite_float(clipping.get("maximum_norm"), "clip norm")
                maximum_pre_clip = max(maximum_pre_clip, pre_clip)
                maximum_post_clip = max(maximum_post_clip, post_clip)
                if (
                    clipping.get("finite") is not True
                    or maximum != clip_limit
                    or post_clip > maximum + 1.0e-5
                ):
                    errors.append(f"gradient clipping gate failed at step {index}")
                if clipping.get("clipped") is True:
                    clipped_steps.append(index)
            except ContractValidationError:
                errors.append(f"gradient clipping is non-finite at step {index}")

    history_steps = tuple(
        int(row.get("completed_optimizer_steps", -1)) for row in checkpoint_history
    )
    publication_steps: list[int] = []
    for publication in checkpoint_publications:
        binding = publication.get("checkpoint_binding")
        if not isinstance(binding, Mapping):
            publication_steps.append(-1)
            errors.append("checkpoint publication binding is absent")
            continue
        publication_steps.append(int(binding.get("completed_optimizer_steps", -1)))
        if (
            not _sha256(binding.get("manifest_sha256"))
            or not _sha256(binding.get("frozen_identity_sha256"))
            or binding.get("world_size") != expected_checkpoint_rank_count
            or publication.get("independent_collective_reopen_pass") is not True
            or publication.get("snapshot_archive_single_extent") is not True
            or not isinstance(publication.get("storage_preflight"), Mapping)
            or publication["storage_preflight"].get("passed") is not True
            or not isinstance(
                publication.get("post_checkpoint_memory_reclamation"), Mapping
            )
            or publication["post_checkpoint_memory_reclamation"].get(
                "python_gc_completed"
            )
            is not True
        ):
            errors.append(
                "checkpoint storage/publication validation did not pass at "
                f"step {publication_steps[-1]}"
            )
    if history_steps != expected_checkpoint_steps:
        errors.append("checkpoint history differs")
    if tuple(publication_steps) != expected_publication_steps:
        errors.append("checkpoint publication sequence differs")

    summaries = {
        objective_id: {
            "active_steps": len(values),
            "minimum": min(values),
            "maximum": max(values),
            "median": median(values),
            "first": values[0],
            "last": values[-1],
        }
        for objective_id, values in sorted(objective_losses.items())
        if values
    }
    for objective_id in required_objectives:
        if objective_id not in summaries:
            errors.append(f"required objective {objective_id} was never active")
    if isinstance(objectness_gate, Mapping):
        if objectness_active_steps < minimum_objectness_active_steps:
            errors.append("objectness-active step count is below its gate")
        if objectness_matched_positives < minimum_objectness_positives:
            errors.append("objectness matched-positive total is below its gate")
        if objectness_proven_negatives < minimum_objectness_negatives:
            errors.append("objectness proven-negative total is below its gate")
        if objectness_complete_samples < minimum_complete_samples:
            errors.append("objectness complete-annotation total is below its gate")
    unique_errors = list(dict.fromkeys(errors))
    finite_totals = [value for value in total_losses if math.isfinite(value)]
    return {
        "policy_id": M2FA_MIXED_CHECKPOINT_CANARY_ASSESSMENT_POLICY_ID,
        "passed": not unique_errors,
        "errors": unique_errors,
        "expected_optimizer_steps": expected_steps,
        "observed_optimizer_steps": observed_steps,
        "observed_components": observed_components,
        "unique_global_sample_count": len(seen_samples),
        "total_loss": {
            "minimum": min(finite_totals) if finite_totals else None,
            "maximum": max(finite_totals) if finite_totals else None,
            "median": median(finite_totals) if finite_totals else None,
            "first": finite_totals[0] if finite_totals else None,
            "last": finite_totals[-1] if finite_totals else None,
            "maximum_allowed": total_loss_limit,
        },
        "objective_summaries": summaries,
        "active_uncertainty_step_count": len(uncertainty_losses),
        "maximum_global_normalized_uncertainty_nll": (
            max(uncertainty_losses) if uncertainty_losses else None
        ),
        "maximum_global_normalized_uncertainty_nll_allowed": uncertainty_limit,
        "gradient_clipping": {
            "maximum_pre_clip_global_l2_norm": maximum_pre_clip,
            "maximum_post_clip_global_l2_norm": maximum_post_clip,
            "maximum_allowed": clip_limit,
            "clipped_optimizer_steps": clipped_steps,
        },
        "checkpoint_history_steps": list(history_steps),
        "checkpoint_publication_steps": publication_steps,
        "objectness_label_health": {
            "assessed": isinstance(objectness_gate, Mapping),
            "world_detection_active_steps": objectness_active_steps,
            "matched_positive_count": objectness_matched_positives,
            "proven_negative_count": objectness_proven_negatives,
            "ignored_unknown_count": objectness_ignored_unknowns,
            "complete_annotation_sample_count": objectness_complete_samples,
        },
        "generalization_assessed": False,
        "resume_assessed": False,
    }


def assess_mixed_checkpoint_resume_canary(
    step_rows: Sequence[Mapping[str, object]],
    checkpoint_history: Sequence[Mapping[str, object]],
    checkpoint_publications: Sequence[Mapping[str, object]],
    contract_binding: Mapping[str, object],
    migration_evidence: Mapping[str, object],
    resume_evidence: Mapping[str, object],
) -> Mapping[str, object]:
    """Assess exact step-40 restoration and deterministic continuation to 60."""

    result = dict(
        assess_mixed_checkpoint_canary(
            step_rows,
            checkpoint_history,
            checkpoint_publications,
            contract_binding,
        )
    )
    errors = [str(value) for value in result.get("errors", ())]
    execution = contract_binding.get("execution")
    source = contract_binding.get("source_checkpoint")
    if not isinstance(execution, Mapping) or not isinstance(source, Mapping):
        raise ContractValidationError(
            "M2F-A mixed resume canary contract is incomplete"
        )
    source_step = _positive_int(
        execution.get("resume_completed_optimizer_steps"),
        "resume source optimizer step",
    )
    total_steps = _positive_int(
        execution.get("optimizer_updates"), "resume total optimizer steps"
    )
    new_steps = _positive_int(
        execution.get("new_optimizer_updates"), "resume new optimizer steps"
    )
    if source_step + new_steps != total_steps:
        raise ContractValidationError("M2F-A resume step bounds differ")
    observed_steps = result.get("observed_optimizer_steps")
    if (
        not isinstance(observed_steps, list)
        or len(observed_steps) <= source_step
        or observed_steps[source_step] != source_step + 1
    ):
        errors.append("first resumed optimizer step differs")

    expected_source = {
        "source_run_id": source.get("run_id"),
        "source_checkpoint_id": source.get("checkpoint_id"),
        "source_manifest_sha256": source.get("manifest_sha256"),
        "source_frozen_identity_sha256": source.get("frozen_identity_sha256"),
    }
    if any(
        migration_evidence.get(key) != value
        for key, value in expected_source.items()
    ):
        errors.append("checkpoint migration source binding differs")
    if (
        migration_evidence.get("completed_optimizer_steps") != source_step
        or migration_evidence.get("source_checkpoint_mutated") is not False
        or migration_evidence.get("all_rank_states_preserved_exactly") is not True
        or migration_evidence.get("all_24_source_rank_shards_authenticated")
        is not True
        or migration_evidence.get("all_48_source_artifact_bindings_authenticated")
        is not True
        or not _sha256(migration_evidence.get("target_manifest_sha256"))
        or not _sha256(migration_evidence.get("target_frozen_identity_sha256"))
    ):
        errors.append("checkpoint migration fidelity differs")
    migration_ranks = migration_evidence.get("rank_evidence")
    migration_ranks_valid = (
        isinstance(migration_ranks, list)
        and len(migration_ranks) == 24
        and all(isinstance(row, Mapping) for row in migration_ranks)
        and [row.get("rank") for row in migration_ranks]
        == list(range(24))
    )
    if not migration_ranks_valid:
        errors.append("checkpoint migration rank evidence differs")

    binding = resume_evidence.get("checkpoint_binding")
    restored_progress = resume_evidence.get("restored_progress")
    restored_state = resume_evidence.get("restored_trainable_state")
    restored_optimizer = resume_evidence.get("restored_optimizer_state")
    rank = resume_evidence.get("rank")
    if (
        not isinstance(binding, Mapping)
        or binding.get("completed_optimizer_steps") != source_step
        or binding.get("manifest_sha256")
        != migration_evidence.get("target_manifest_sha256")
        or restored_progress
        != {
            "global_step": source_step,
            "optimizer_step": source_step,
            "scheduler_step": source_step,
            "epoch_or_pass": 0,
            "gradient_accumulation_position": 0,
        }
        or resume_evidence.get("fresh_process_resume") is not True
        or resume_evidence.get("same_world_size") is not True
        or resume_evidence.get("same_rank") is not True
        or isinstance(rank, bool)
        or not isinstance(rank, int)
        or not 0 <= rank < 24
        or not isinstance(restored_state, Mapping)
        or not _sha256(restored_state.get("aggregate_sha256"))
        or not isinstance(restored_optimizer, Mapping)
        or not _sha256(restored_optimizer.get("aggregate_sha256"))
    ):
        errors.append("fresh-process resume evidence differs")
    elif migration_ranks_valid:
        assert isinstance(migration_ranks, list)
        migrated_rank = migration_ranks[rank]
        if (
            not isinstance(migrated_rank, Mapping)
            or resume_evidence.get("rank_shard_sha256")
            != migrated_rank.get("target_rank_shard_sha256")
        ):
            errors.append("resumed rank shard differs from migrated target")

    unique_errors = list(dict.fromkeys(errors))
    result.update(
        {
            "policy_id": (
                M2FA_MIXED_CHECKPOINT_RESUME_CANARY_ASSESSMENT_POLICY_ID
            ),
            "passed": not unique_errors,
            "errors": unique_errors,
            "resume_assessed": True,
            "source_completed_optimizer_steps": source_step,
            "first_resumed_optimizer_step": source_step + 1,
            "new_optimizer_steps_executed": new_steps,
            "completed_optimizer_steps": total_steps,
            "generalization_assessed": False,
        }
    )
    return result


__all__ = [
    "M2FA_MIXED_CHECKPOINT_CANARY_ASSESSMENT_POLICY_ID",
    "M2FA_MIXED_CHECKPOINT_RESUME_CANARY_ASSESSMENT_POLICY_ID",
    "assess_mixed_checkpoint_canary",
    "assess_mixed_checkpoint_resume_canary",
]
