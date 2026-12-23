"""Fail-closed assessment for the bounded M2F-A fixed-batch overfit test.

This module deliberately assesses memorization only.  It does not treat a
passing result as evidence of validation performance or generalization.
"""

from __future__ import annotations

import math
from statistics import median
from typing import Mapping, Sequence

from geoproof.exceptions import ContractValidationError


M2FA_FIXED_BATCH_OVERFIT_ASSESSMENT_POLICY_ID = (
    "geoproof-m2fa-fixed-global-batch-overfit-assessment-v1"
)
M2FA_BIDIRECTIONAL_OBJECTNESS_OVERFIT_ASSESSMENT_POLICY_ID = (
    "geoproof-m2fa-bidirectional-objectness-overfit-assessment-v2"
)


def _finite_float(value: object, label: str) -> float:
    if isinstance(value, bool):
        raise ContractValidationError(f"{label} is not a finite number")
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise ContractValidationError(f"{label} is not a finite number") from error
    if not math.isfinite(result):
        raise ContractValidationError(f"{label} is not a finite number")
    return result


def _positive_int(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ContractValidationError(f"{label} is not a positive integer")
    return value


def _nonnegative_float(value: object, label: str) -> float:
    result = _finite_float(value, label)
    if result < 0.0:
        raise ContractValidationError(f"{label} is negative")
    return result


def _ratio(tail: float, head: float) -> float:
    if head <= 0.0:
        return 1.0 if tail <= 0.0 else math.inf
    return tail / head


def assess_fixed_batch_overfit(
    step_rows: Sequence[Mapping[str, object]],
    contract_binding: Mapping[str, object],
) -> Mapping[str, object]:
    """Assess one optimizer-enabled repeat-batch diagnostic.

    The assessment verifies that the data, masking seed, temporal reset policy,
    optimizer-update count, and checkpoint prohibition were honored before it
    considers loss trends.  Head/tail medians make the gate less sensitive to a
    single noisy update while retaining a strict, predeclared pass criterion.
    """

    execution = contract_binding.get("execution")
    acceptance = contract_binding.get("acceptance")
    if not isinstance(execution, Mapping) or not isinstance(acceptance, Mapping):
        raise ContractValidationError("M2F-A overfit assessment contract is incomplete")

    expected_steps = _positive_int(execution.get("optimizer_updates"), "optimizer updates")
    component_id = execution.get("component_id")
    if not isinstance(component_id, str) or not component_id:
        raise ContractValidationError("M2F-A overfit component identity is absent")
    window_size = _positive_int(acceptance.get("trend_window_steps"), "trend window")
    minimum_batch_size = _positive_int(
        execution.get("minimum_realized_global_batch_size"),
        "minimum realized global batch size",
    )
    maximum_batch_size = _positive_int(
        execution.get("maximum_realized_global_batch_size"),
        "maximum realized global batch size",
    )
    if maximum_batch_size < minimum_batch_size:
        raise ContractValidationError("M2F-A overfit batch-size bounds differ")
    fixed_stochastic_rng_seed = _positive_int(
        execution.get("fixed_stochastic_rng_seed"),
        "fixed stochastic RNG seed",
    )
    if expected_steps < 2 * window_size:
        raise ContractValidationError("M2F-A overfit trend windows overlap")

    total_ratio_limit = _finite_float(
        acceptance.get("maximum_total_loss_tail_to_head_ratio"),
        "total-loss ratio limit",
    )
    other_ratio_limit = _finite_float(
        acceptance.get("maximum_other_active_objective_tail_to_head_ratio"),
        "other-objective ratio limit",
    )
    objective_total_tolerance = _nonnegative_float(
        acceptance.get("objective_total_consistency_relative_tolerance"),
        "objective-total consistency tolerance",
    )
    minimum_uncertainty_valid_targets = _positive_int(
        acceptance.get("minimum_uncertainty_valid_targets_per_step"),
        "minimum uncertainty valid targets per step",
    )
    minimum_uncertainty_gated_residuals = _positive_int(
        acceptance.get("minimum_uncertainty_gated_residuals_per_step"),
        "minimum uncertainty gated residuals per step",
    )
    maximum_step_uncertainty_fraction = _finite_float(
        acceptance.get("maximum_per_step_absolute_weighted_uncertainty_fraction"),
        "per-step uncertainty-fraction limit",
    )
    maximum_tail_uncertainty_fraction = _finite_float(
        acceptance.get("maximum_tail_median_absolute_weighted_uncertainty_fraction"),
        "tail uncertainty-fraction limit",
    )
    objectness_gate = acceptance.get("objectness")
    if objectness_gate is not None and not isinstance(objectness_gate, Mapping):
        raise ContractValidationError("M2F-A objectness overfit gate is malformed")
    if isinstance(objectness_gate, Mapping):
        minimum_objectness_positives = _positive_int(
            objectness_gate.get("minimum_matched_positives_per_step"),
            "minimum objectness positives per step",
        )
        minimum_objectness_negatives = _positive_int(
            objectness_gate.get("minimum_proven_negatives_per_step"),
            "minimum objectness negatives per step",
        )
        minimum_complete_samples = _positive_int(
            objectness_gate.get("minimum_complete_annotation_samples_per_step"),
            "minimum complete annotation samples per step",
        )
        minimum_match_recall = _finite_float(
            objectness_gate.get("minimum_match_recall"),
            "minimum objectness match recall",
        )
        maximum_positive_bce_ratio = _finite_float(
            objectness_gate.get("maximum_positive_bce_tail_to_head_ratio"),
            "positive BCE ratio limit",
        )
        maximum_negative_bce_ratio = _finite_float(
            objectness_gate.get("maximum_negative_bce_tail_to_head_ratio"),
            "negative BCE ratio limit",
        )
        minimum_positive_probability_increase = _nonnegative_float(
            objectness_gate.get("minimum_positive_probability_increase"),
            "minimum positive probability increase",
        )
        minimum_negative_probability_decrease = _nonnegative_float(
            objectness_gate.get("minimum_negative_probability_decrease"),
            "minimum negative probability decrease",
        )
        maximum_ignored_fraction = _finite_float(
            objectness_gate.get("maximum_ignored_unknown_fraction_per_step"),
            "maximum ignored objectness fraction",
        )
        if not 0.0 <= minimum_match_recall <= 1.0:
            raise ContractValidationError("M2F-A objectness match-recall gate differs")
        if not 0.0 <= maximum_ignored_fraction <= 1.0:
            raise ContractValidationError("M2F-A ignored objectness gate differs")
        if maximum_positive_bce_ratio <= 0.0 or maximum_negative_bce_ratio <= 0.0:
            raise ContractValidationError("M2F-A objectness BCE ratio gate differs")
    else:
        minimum_objectness_positives = 0
        minimum_objectness_negatives = 0
        minimum_complete_samples = 0
        minimum_match_recall = 0.0
        maximum_positive_bce_ratio = math.inf
        maximum_negative_bce_ratio = math.inf
        minimum_positive_probability_increase = 0.0
        minimum_negative_probability_decrease = 0.0
        maximum_ignored_fraction = 1.0
    required_ratios = acceptance.get("required_objective_tail_to_head_maximum_ratios")
    if (
        not isinstance(required_ratios, Mapping)
        or not required_ratios
        or any(not isinstance(key, str) or not key for key in required_ratios)
    ):
        raise ContractValidationError("M2F-A required overfit objectives are absent")
    required_ratio_limits = {
        str(key): _finite_float(value, f"{key} ratio limit")
        for key, value in required_ratios.items()
    }
    for value, label in (
        (total_ratio_limit, "total-loss ratio limit"),
        (other_ratio_limit, "other-objective ratio limit"),
        (maximum_step_uncertainty_fraction, "per-step uncertainty-fraction limit"),
        (maximum_tail_uncertainty_fraction, "tail uncertainty-fraction limit"),
        *(
            (value, f"{key} ratio limit")
            for key, value in required_ratio_limits.items()
        ),
    ):
        if value <= 0.0:
            raise ContractValidationError(f"{label} must be positive")

    errors: list[str] = []
    if len(step_rows) != expected_steps:
        errors.append(
            f"observed {len(step_rows)} steps instead of {expected_steps}"
        )
    observed_steps: list[int] = []
    total_losses: list[float] = []
    objective_losses: dict[str, list[float]] = {}
    objective_active_counts: dict[str, int] = {}
    uncertainty_fractions: list[float] = []
    objectness_positive_bce: list[float] = []
    objectness_negative_bce: list[float] = []
    objectness_positive_probability: list[float] = []
    objectness_negative_probability: list[float] = []
    reference_objectness_label_contract: str | None = None
    reference_global_uids: tuple[str, ...] | None = None
    reference_seed: int | None = None

    for row_index, row in enumerate(step_rows, start=1):
        try:
            observed_step = int(row.get("optimizer_step", -1))
        except (TypeError, ValueError):
            observed_step = -1
        observed_steps.append(observed_step)
        if observed_step != row_index:
            errors.append(f"step ordering differs at record {row_index}")
        if row.get("component_id") != component_id:
            errors.append(f"component differs at step {row_index}")
        if row.get("fixed_batch_overfit_iteration") != row_index:
            errors.append(f"overfit iteration marker differs at step {row_index}")
        if row.get("temporal_state_reset_before_forward") is not True:
            errors.append(f"temporal state was not reset at step {row_index}")
        if row.get("stochastic_rng_reset_before_forward") is not True:
            errors.append(f"stochastic RNG was not reset at step {row_index}")
        if row.get("fixed_stochastic_rng_seed") != fixed_stochastic_rng_seed:
            errors.append(f"stochastic RNG seed differs at step {row_index}")
        if row.get("optimizer_update_applied") is not True:
            errors.append(f"optimizer update is absent at step {row_index}")
        if row.get("scheduler_update_applied") is not True:
            errors.append(f"scheduler update is absent at step {row_index}")
        if row.get("checkpoint_publication_applied") is not False:
            errors.append(f"checkpoint publication occurred at step {row_index}")

        raw_uids = row.get("global_sample_uids")
        if (
            not isinstance(raw_uids, list)
            or not raw_uids
            or any(not isinstance(uid, str) or not uid for uid in raw_uids)
            or len(raw_uids) != len(set(raw_uids))
        ):
            errors.append(f"global fixed batch is malformed at step {row_index}")
        else:
            current_uids = tuple(raw_uids)
            if reference_global_uids is None:
                reference_global_uids = current_uids
            elif current_uids != reference_global_uids:
                errors.append(f"global fixed batch changed at step {row_index}")
            if row.get("realized_global_batch_size") != len(current_uids):
                errors.append(f"global batch cardinality differs at step {row_index}")
            if not minimum_batch_size <= len(current_uids) <= maximum_batch_size:
                errors.append(f"global batch size is out of bounds at step {row_index}")

        raw_seed = row.get("deterministic_step_seed")
        if isinstance(raw_seed, bool) or not isinstance(raw_seed, int) or raw_seed < 0:
            errors.append(f"deterministic seed is invalid at step {row_index}")
        elif reference_seed is None:
            reference_seed = raw_seed
        elif raw_seed != reference_seed:
            errors.append(f"deterministic seed changed at step {row_index}")

        try:
            total_losses.append(_finite_float(row.get("total_loss"), "total loss"))
        except ContractValidationError:
            errors.append(f"total loss is non-finite at step {row_index}")
            total_losses.append(math.nan)

        gradient = row.get("gradient_diagnostics")
        if not isinstance(gradient, Mapping):
            errors.append(f"gradient diagnostics are absent at step {row_index}")
        elif gradient.get("nonfinite_parameters") not in ([], ()):
            errors.append(f"non-finite gradients occurred at step {row_index}")
        elif gradient.get("partially_present_parameters") not in ([], ()):
            errors.append(f"partial-rank gradients occurred at step {row_index}")
        clipping = row.get("gradient_clipping")
        if not isinstance(clipping, Mapping):
            errors.append(f"gradient clipping evidence is absent at step {row_index}")
        else:
            try:
                maximum_norm = _finite_float(clipping.get("maximum_norm"), "clip maximum")
                post_norm = _finite_float(
                    clipping.get("post_clip_global_l2_norm"), "post-clip norm"
                )
                if clipping.get("finite") is not True or post_norm > maximum_norm + 1.0e-5:
                    errors.append(f"gradient clipping gate failed at step {row_index}")
            except ContractValidationError:
                errors.append(f"gradient clipping is non-finite at step {row_index}")

        if isinstance(objectness_gate, Mapping):
            objectness = row.get("objectness_learning_diagnostics")
            if not isinstance(objectness, Mapping):
                errors.append(f"objectness diagnostics are absent at step {row_index}")
                objectness_positive_bce.append(math.nan)
                objectness_negative_bce.append(math.nan)
                objectness_positive_probability.append(math.nan)
                objectness_negative_probability.append(math.nan)
            else:
                label_contract = objectness.get("global_label_contract_sha256")
                if not isinstance(label_contract, str) or len(label_contract) != 64:
                    errors.append(
                        f"objectness label contract is malformed at step {row_index}"
                    )
                elif reference_objectness_label_contract is None:
                    reference_objectness_label_contract = label_contract
                elif label_contract != reference_objectness_label_contract:
                    errors.append(
                        f"objectness label contract changed at step {row_index}"
                    )
                count_gates = (
                    (
                        "matched_positive_count",
                        minimum_objectness_positives,
                        "matched-positive",
                    ),
                    (
                        "proven_negative_count",
                        minimum_objectness_negatives,
                        "proven-negative",
                    ),
                    (
                        "complete_annotation_sample_count",
                        minimum_complete_samples,
                        "complete-annotation sample",
                    ),
                )
                for field, minimum, label in count_gates:
                    value = objectness.get(field)
                    if (
                        isinstance(value, bool)
                        or not isinstance(value, int)
                        or value < minimum
                    ):
                        errors.append(
                            f"objectness {label} count is below its gate at "
                            f"step {row_index}"
                        )
                try:
                    match_recall = _finite_float(
                        objectness.get("match_recall"), "objectness match recall"
                    )
                    if match_recall < minimum_match_recall:
                        errors.append(
                            "objectness match recall is below its gate at "
                            f"step {row_index}"
                        )
                except ContractValidationError:
                    errors.append(
                        f"objectness match recall is invalid at step {row_index}"
                    )
                positive_count = objectness.get("matched_positive_count")
                negative_count = objectness.get("proven_negative_count")
                ignored_count = objectness.get("ignored_unknown_count")
                if all(
                    isinstance(value, int)
                    and not isinstance(value, bool)
                    and value >= 0
                    for value in (positive_count, negative_count, ignored_count)
                ):
                    label_count = positive_count + negative_count + ignored_count
                    ignored_fraction = (
                        ignored_count / label_count if label_count else 1.0
                    )
                    if ignored_fraction > maximum_ignored_fraction:
                        errors.append(
                            "ignored objectness fraction exceeds its gate at "
                            f"step {row_index}"
                        )
                else:
                    errors.append(
                        f"objectness label counts are invalid at step {row_index}"
                    )

                distributions = (
                    ("positive_bce", objectness_positive_bce),
                    ("negative_bce", objectness_negative_bce),
                    ("positive_probability", objectness_positive_probability),
                    ("negative_probability", objectness_negative_probability),
                )
                for field, values in distributions:
                    distribution = objectness.get(field)
                    try:
                        if not isinstance(distribution, Mapping):
                            raise ContractValidationError(
                                f"objectness {field} distribution is absent"
                            )
                        values.append(
                            _finite_float(
                                distribution.get("mean"), f"objectness {field} mean"
                            )
                        )
                    except ContractValidationError:
                        errors.append(
                            f"objectness {field} is non-finite at step {row_index}"
                        )
                        values.append(math.nan)

        objectives = row.get("objective_accounting")
        if not isinstance(objectives, Mapping):
            errors.append(f"objective accounting is absent at step {row_index}")
            uncertainty_fractions.append(math.nan)
            continue
        active_weighted_sum = 0.0
        signed_weighted_sum = 0.0
        uncertainty_weighted: float | None = None
        uncertainty_valid_count: int | None = None
        for objective_id, objective in objectives.items():
            if not isinstance(objective_id, str) or not isinstance(objective, Mapping):
                errors.append(f"objective accounting is malformed at step {row_index}")
                continue
            if objective.get("globally_active") is not True:
                continue
            objective_active_counts[objective_id] = (
                objective_active_counts.get(objective_id, 0) + 1
            )
            try:
                normalized = _finite_float(
                    objective.get("global_normalized_loss"),
                    f"{objective_id} normalized loss",
                )
                weighted = _finite_float(
                    objective.get("weighted_loss"), f"{objective_id} weighted loss"
                )
            except ContractValidationError:
                errors.append(
                    f"objective {objective_id} is non-finite at step {row_index}"
                )
                continue
            objective_losses.setdefault(objective_id, []).append(normalized)
            active_weighted_sum += abs(weighted)
            signed_weighted_sum += weighted
            if objective_id == "learned_uncertainty_nll":
                uncertainty_weighted = weighted
                raw_valid_count = objective.get("global_valid_count")
                if (
                    isinstance(raw_valid_count, bool)
                    or not isinstance(raw_valid_count, int)
                    or raw_valid_count < minimum_uncertainty_valid_targets
                ):
                    errors.append(
                        "uncertainty valid-target count is below its gate "
                        f"at step {row_index}"
                    )
                else:
                    uncertainty_valid_count = raw_valid_count
        if math.isfinite(total_losses[-1]):
            scale = max(abs(total_losses[-1]), abs(signed_weighted_sum), 1.0)
            if (
                abs(total_losses[-1] - signed_weighted_sum)
                > objective_total_tolerance * scale
            ):
                errors.append(f"objective total differs at step {row_index}")
        uncertainty_diagnostics = row.get("learned_uncertainty_diagnostics")
        if not isinstance(uncertainty_diagnostics, Mapping):
            errors.append(f"uncertainty diagnostics are absent at step {row_index}")
        else:
            diagnostic_valid_count = uncertainty_diagnostics.get("valid_count")
            gated_residual_count = uncertainty_diagnostics.get(
                "gated_residual_count"
            )
            if (
                isinstance(diagnostic_valid_count, bool)
                or not isinstance(diagnostic_valid_count, int)
                or diagnostic_valid_count < minimum_uncertainty_valid_targets
            ):
                errors.append(
                    "uncertainty diagnostic valid-target count is below its gate "
                    f"at step {row_index}"
                )
            elif (
                uncertainty_valid_count is not None
                and diagnostic_valid_count != uncertainty_valid_count
            ):
                errors.append(
                    f"uncertainty valid-target counts differ at step {row_index}"
                )
            if (
                isinstance(gated_residual_count, bool)
                or not isinstance(gated_residual_count, int)
                or gated_residual_count < minimum_uncertainty_gated_residuals
            ):
                errors.append(
                    "uncertainty gated-residual count is below its gate "
                    f"at step {row_index}"
                )
        if uncertainty_weighted is None or active_weighted_sum <= 0.0:
            errors.append(f"uncertainty accounting is inactive at step {row_index}")
            uncertainty_fractions.append(math.nan)
        else:
            fraction = abs(uncertainty_weighted) / active_weighted_sum
            uncertainty_fractions.append(fraction)
            if fraction > maximum_step_uncertainty_fraction:
                errors.append(
                    f"uncertainty fraction exceeds its per-step gate at step {row_index}"
                )

    finite_total_losses = [value for value in total_losses if math.isfinite(value)]
    if len(finite_total_losses) == expected_steps:
        total_head = median(total_losses[:window_size])
        total_tail = median(total_losses[-window_size:])
        total_ratio = _ratio(total_tail, total_head)
        if total_ratio > total_ratio_limit:
            errors.append("total loss did not decrease enough")
    else:
        total_head = total_tail = total_ratio = math.nan

    objective_trends: dict[str, object] = {}
    for objective_id in sorted(objective_losses):
        values = objective_losses[objective_id]
        active_steps = objective_active_counts.get(objective_id, 0)
        if active_steps != expected_steps or len(values) != expected_steps:
            objective_trends[objective_id] = {
                "active_steps": active_steps,
                "head_median": None,
                "tail_median": None,
                "tail_to_head_ratio": None,
                "gated": objective_id in required_ratio_limits,
            }
            if objective_id in required_ratio_limits:
                errors.append(f"required objective {objective_id} was not active every step")
            continue
        head = median(values[:window_size])
        tail = median(values[-window_size:])
        ratio = _ratio(tail, head)
        limit = required_ratio_limits.get(objective_id, other_ratio_limit)
        gated = objective_id in required_ratio_limits
        objective_trends[objective_id] = {
            "active_steps": active_steps,
            "head_median": head,
            "tail_median": tail,
            "tail_to_head_ratio": ratio,
            "maximum_tail_to_head_ratio": limit,
            "gated": gated,
        }
        if ratio > limit:
            errors.append(
                f"objective {objective_id} tail/head ratio exceeds {limit}"
            )
    for objective_id in required_ratio_limits:
        if objective_id not in objective_trends:
            errors.append(f"required objective {objective_id} was never active")

    finite_uncertainty_fractions = [
        value for value in uncertainty_fractions if math.isfinite(value)
    ]
    if len(finite_uncertainty_fractions) == expected_steps:
        tail_uncertainty_fraction = median(
            uncertainty_fractions[-window_size:]
        )
        maximum_uncertainty_fraction = max(uncertainty_fractions)
        if tail_uncertainty_fraction > maximum_tail_uncertainty_fraction:
            errors.append("tail uncertainty fraction exceeds its gate")
    else:
        tail_uncertainty_fraction = math.nan
        maximum_uncertainty_fraction = math.nan

    objectness_trends: Mapping[str, object] | None = None
    if isinstance(objectness_gate, Mapping):
        objectness_series = (
            objectness_positive_bce,
            objectness_negative_bce,
            objectness_positive_probability,
            objectness_negative_probability,
        )
        if all(
            len(values) == expected_steps
            and all(math.isfinite(value) for value in values)
            for values in objectness_series
        ):
            positive_bce_head = median(objectness_positive_bce[:window_size])
            positive_bce_tail = median(objectness_positive_bce[-window_size:])
            negative_bce_head = median(objectness_negative_bce[:window_size])
            negative_bce_tail = median(objectness_negative_bce[-window_size:])
            positive_probability_head = median(
                objectness_positive_probability[:window_size]
            )
            positive_probability_tail = median(
                objectness_positive_probability[-window_size:]
            )
            negative_probability_head = median(
                objectness_negative_probability[:window_size]
            )
            negative_probability_tail = median(
                objectness_negative_probability[-window_size:]
            )
            positive_bce_ratio = _ratio(positive_bce_tail, positive_bce_head)
            negative_bce_ratio = _ratio(negative_bce_tail, negative_bce_head)
            positive_probability_increase = (
                positive_probability_tail - positive_probability_head
            )
            negative_probability_decrease = (
                negative_probability_head - negative_probability_tail
            )
            if positive_bce_ratio > maximum_positive_bce_ratio:
                errors.append("positive objectness BCE did not decrease enough")
            if negative_bce_ratio > maximum_negative_bce_ratio:
                errors.append("negative objectness BCE did not decrease enough")
            if positive_probability_increase < minimum_positive_probability_increase:
                errors.append("positive objectness probability did not increase enough")
            if negative_probability_decrease < minimum_negative_probability_decrease:
                errors.append("negative objectness probability did not decrease enough")
            objectness_trends = {
                "label_contract_sha256": reference_objectness_label_contract,
                "positive_bce": {
                    "head_median": positive_bce_head,
                    "tail_median": positive_bce_tail,
                    "tail_to_head_ratio": positive_bce_ratio,
                    "maximum_tail_to_head_ratio": maximum_positive_bce_ratio,
                },
                "negative_bce": {
                    "head_median": negative_bce_head,
                    "tail_median": negative_bce_tail,
                    "tail_to_head_ratio": negative_bce_ratio,
                    "maximum_tail_to_head_ratio": maximum_negative_bce_ratio,
                },
                "positive_probability": {
                    "head_median": positive_probability_head,
                    "tail_median": positive_probability_tail,
                    "increase": positive_probability_increase,
                    "minimum_increase": minimum_positive_probability_increase,
                },
                "negative_probability": {
                    "head_median": negative_probability_head,
                    "tail_median": negative_probability_tail,
                    "decrease": negative_probability_decrease,
                    "minimum_decrease": minimum_negative_probability_decrease,
                },
            }

    unique_errors = list(dict.fromkeys(errors))
    return {
        "policy_id": (
            M2FA_BIDIRECTIONAL_OBJECTNESS_OVERFIT_ASSESSMENT_POLICY_ID
            if isinstance(objectness_gate, Mapping)
            else M2FA_FIXED_BATCH_OVERFIT_ASSESSMENT_POLICY_ID
        ),
        "passed": not unique_errors,
        "errors": unique_errors,
        "expected_optimizer_steps": expected_steps,
        "observed_optimizer_steps": observed_steps,
        "component_id": component_id,
        "fixed_global_batch_size": (
            len(reference_global_uids) if reference_global_uids is not None else 0
        ),
        "fixed_global_sample_uids": list(reference_global_uids or ()),
        "fixed_deterministic_seed": reference_seed,
        "trend_window_steps": window_size,
        "total_loss": {
            "head_median": total_head if math.isfinite(total_head) else None,
            "tail_median": total_tail if math.isfinite(total_tail) else None,
            "tail_to_head_ratio": total_ratio if math.isfinite(total_ratio) else None,
            "maximum_tail_to_head_ratio": total_ratio_limit,
        },
        "objective_trends": objective_trends,
        "objectness_learning": objectness_trends,
        "learned_uncertainty_fraction": {
            "maximum_per_step": (
                maximum_uncertainty_fraction
                if math.isfinite(maximum_uncertainty_fraction)
                else None
            ),
            "maximum_per_step_allowed": maximum_step_uncertainty_fraction,
            "tail_median": (
                tail_uncertainty_fraction
                if math.isfinite(tail_uncertainty_fraction)
                else None
            ),
            "maximum_tail_median_allowed": maximum_tail_uncertainty_fraction,
            "minimum_valid_targets_per_step": minimum_uncertainty_valid_targets,
            "minimum_gated_residuals_per_step": (
                minimum_uncertainty_gated_residuals
            ),
        },
        "objective_total_consistency_relative_tolerance": (
            objective_total_tolerance
        ),
        "memorization_only": True,
        "generalization_assessed": False,
    }


__all__ = [
    "M2FA_BIDIRECTIONAL_OBJECTNESS_OVERFIT_ASSESSMENT_POLICY_ID",
    "M2FA_FIXED_BATCH_OVERFIT_ASSESSMENT_POLICY_ID",
    "assess_fixed_batch_overfit",
]
