"""Bounded optimizer-smoke execution for Milestone 2D validation.

This is deliberately a validation harness, not a training entry point.  The
hard 100-update ceiling prevents a smoke invocation from silently becoming a
pretraining run, while the ten-update floor makes the recorded loss and
optimizer behaviour meaningful.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import math

import torch
from torch import nn

from geoproof.exceptions import ContractValidationError
from geoproof.training.schedule import WarmupCosineScheduler
from geoproof.training.types import (
    LossAccounting,
    LossDisposition,
    ObjectiveDeclaration,
    ObjectiveResult,
)


MIN_BOUNDED_SMOKE_STEPS = 10
MAX_BOUNDED_SMOKE_STEPS = 100


@dataclass(frozen=True, slots=True)
class OptimizerSmokeStep:
    """Evidence captured at one completed optimizer-update boundary."""

    step_index: int
    accounting: tuple[LossAccounting, ...]
    total_loss: float
    gradient_norm: float
    parameter_update_norm: float
    learning_rates: tuple[float, ...]

    @property
    def raw_losses(self) -> Mapping[str, float]:
        """Return normalized, pre-weight objective losses by stable ID."""

        return {
            item.objective_id: item.normalized_loss for item in self.accounting
        }

    @property
    def weighted_losses(self) -> Mapping[str, float]:
        return {item.objective_id: item.weighted_loss for item in self.accounting}


@dataclass(frozen=True, slots=True)
class OptimizerSmokeResult:
    deterministic_seed: int
    requested_steps: int
    completed_steps: int
    steps: tuple[OptimizerSmokeStep, ...]


SmokeStepFunction = Callable[[int], Mapping[str, ObjectiveResult]]


def _validate_configuration(
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: WarmupCosineScheduler,
    declarations: Mapping[str, ObjectiveDeclaration],
    objective_weights: Mapping[str, float],
    steps: int,
    deterministic_seed: int,
) -> tuple[tuple[str, ...], tuple[nn.Parameter, ...]]:
    if isinstance(steps, bool) or not isinstance(steps, int):
        raise ContractValidationError("Smoke step count must be an integer")
    if not MIN_BOUNDED_SMOKE_STEPS <= steps <= MAX_BOUNDED_SMOKE_STEPS:
        raise ContractValidationError(
            "Optimizer smoke must contain between 10 and 100 updates"
        )
    if isinstance(deterministic_seed, bool) or not isinstance(deterministic_seed, int):
        raise ContractValidationError("Smoke deterministic seed must be an integer")
    if not isinstance(model, nn.Module):
        raise ContractValidationError("Optimizer smoke model must be a torch module")
    if scheduler.optimizer is not optimizer:
        raise ContractValidationError("Smoke optimizer and scheduler do not match")

    objective_ids = tuple(sorted(declarations))
    if not objective_ids or set(objective_weights) != set(objective_ids):
        raise ContractValidationError(
            "Smoke declarations and objective weights must have identical nonempty IDs"
        )
    for objective_id in objective_ids:
        declaration = declarations[objective_id]
        weight = objective_weights[objective_id]
        if declaration.objective_id != objective_id:
            raise ContractValidationError("Smoke objective declaration ID changed")
        if isinstance(weight, bool) or not isinstance(weight, (int, float)):
            raise ContractValidationError("Smoke objective weight is not numeric")
        if not math.isfinite(float(weight)) or float(weight) < 0.0:
            raise ContractValidationError("Smoke objective weight is invalid")
    if not any(float(value) > 0.0 for value in objective_weights.values()):
        raise ContractValidationError("Smoke requires a positive objective weight")

    parameters = tuple(parameter for parameter in model.parameters() if parameter.requires_grad)
    if not parameters:
        raise ContractValidationError("Smoke model has no trainable parameters")
    model_ids = {id(parameter) for parameter in parameters}
    optimizer_parameters = tuple(
        parameter
        for group in optimizer.param_groups
        for parameter in group["params"]
        if parameter.requires_grad
    )
    optimizer_ids = [id(parameter) for parameter in optimizer_parameters]
    if len(optimizer_ids) != len(set(optimizer_ids)):
        raise ContractValidationError("Smoke optimizer contains a parameter more than once")
    if set(optimizer_ids) != model_ids:
        raise ContractValidationError(
            "Smoke optimizer must contain every trainable model parameter exactly once"
        )
    return objective_ids, parameters


def _finite_scalar(value: torch.Tensor, *, field: str) -> None:
    if value.numel() != 1 or not bool(torch.isfinite(value.detach()).all().item()):
        raise ContractValidationError(f"Smoke {field} must be one finite scalar")


def run_bounded_optimizer_smoke(
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: WarmupCosineScheduler,
    declarations: Mapping[str, ObjectiveDeclaration],
    objective_weights: Mapping[str, float],
    step_function: SmokeStepFunction,
    steps: int,
    deterministic_seed: int,
) -> OptimizerSmokeResult:
    """Run 10--100 deterministic optimizer updates with fail-closed checks.

    ``step_function`` must execute the actual model/task-head/objective path and
    return one typed :class:`ObjectiveResult` per declared objective.  The
    runner owns ``zero_grad``, backward, optimizer update, and scheduler update.
    It accepts CPU or XPU-resident models and contains no distributed runtime.
    """

    objective_ids, parameters = _validate_configuration(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        declarations=declarations,
        objective_weights=objective_weights,
        steps=steps,
        deterministic_seed=deterministic_seed,
    )
    torch.manual_seed(deterministic_seed)
    if any(parameter.device.type == "xpu" for parameter in parameters):
        xpu = getattr(torch, "xpu", None)
        if xpu is None or not xpu.is_available():
            raise ContractValidationError("Smoke model is on an unavailable XPU runtime")
        xpu.manual_seed_all(deterministic_seed)

    records: list[OptimizerSmokeStep] = []
    model.train()
    for step_index in range(steps):
        optimizer.zero_grad(set_to_none=True)
        results = step_function(step_index)
        if set(results) != set(objective_ids):
            raise ContractValidationError(
                "Smoke step did not return exactly the declared objective IDs"
            )

        weighted_tensors: dict[str, torch.Tensor] = {}
        active_count = 0
        for objective_id in objective_ids:
            result = results[objective_id]
            if not isinstance(result, ObjectiveResult):
                raise ContractValidationError("Smoke step returned an untyped objective result")
            if result.objective_id != objective_id:
                raise ContractValidationError("Smoke objective result ID changed")
            _finite_scalar(result.numerator, field="objective numerator")
            _finite_scalar(result.denominator, field="objective denominator")
            _finite_scalar(result.normalized_loss, field="normalized objective loss")
            if result.disposition == LossDisposition.ACTIVE:
                active_count += 1
                if result.valid_count <= 0:
                    raise ContractValidationError(
                        "An active smoke objective has no valid supervision"
                    )
            weighted_tensors[objective_id] = (
                result.normalized_loss.to(torch.float32)
                * float(objective_weights[objective_id])
            )
        if active_count == 0:
            raise ContractValidationError("Smoke step has no active objective")

        total_loss = torch.stack(tuple(weighted_tensors.values())).sum()
        _finite_scalar(total_loss, field="total loss")
        total_loss.backward()

        gradient_square_sum = 0.0
        nonzero_gradient = False
        for parameter in parameters:
            gradient = parameter.grad
            if gradient is None:
                continue
            if not bool(torch.isfinite(gradient.detach()).all().item()):
                raise ContractValidationError("Smoke produced a non-finite gradient")
            square_sum = float(gradient.detach().to(torch.float32).square().sum().item())
            gradient_square_sum += square_sum
            nonzero_gradient |= square_sum > 0.0
        if not nonzero_gradient:
            raise ContractValidationError("Smoke produced no nonzero trainable gradient")
        gradient_norm = math.sqrt(gradient_square_sum)
        if not math.isfinite(gradient_norm):
            raise ContractValidationError("Smoke aggregate gradient norm is non-finite")

        before = tuple(parameter.detach().clone() for parameter in parameters)
        optimizer.step()
        scheduler.step()
        update_square_sum = 0.0
        for prior, parameter in zip(before, parameters, strict=True):
            if not bool(torch.isfinite(parameter.detach()).all().item()):
                raise ContractValidationError("Smoke optimizer produced a non-finite parameter")
            update_square_sum += float(
                (parameter.detach().to(torch.float32) - prior.to(torch.float32))
                .square()
                .sum()
                .item()
            )
        update_norm = math.sqrt(update_square_sum)
        if not math.isfinite(update_norm) or update_norm <= 0.0:
            raise ContractValidationError("Smoke optimizer produced no finite parameter update")

        accounting = tuple(
            LossAccounting(
                objective_id=objective_id,
                raw_numerator=float(results[objective_id].numerator.detach().item()),
                denominator=float(results[objective_id].denominator.detach().item()),
                normalized_loss=float(
                    results[objective_id].normalized_loss.detach().item()
                ),
                configured_weight=float(objective_weights[objective_id]),
                weighted_loss=float(weighted_tensors[objective_id].detach().item()),
                valid_count=results[objective_id].valid_count,
                normalization_unit=declarations[objective_id].normalization_unit,
                precision_requirement=declarations[
                    objective_id
                ].precision_requirement.value,
                disposition=results[objective_id].disposition.value,
                gradient_norm=gradient_norm,
            )
            for objective_id in objective_ids
        )
        records.append(
            OptimizerSmokeStep(
                step_index=step_index,
                accounting=accounting,
                total_loss=float(total_loss.detach().item()),
                gradient_norm=gradient_norm,
                parameter_update_norm=update_norm,
                learning_rates=tuple(scheduler.get_last_lr()),
            )
        )

    return OptimizerSmokeResult(
        deterministic_seed=deterministic_seed,
        requested_steps=steps,
        completed_steps=len(records),
        steps=tuple(records),
    )


__all__ = [
    "MAX_BOUNDED_SMOKE_STEPS",
    "MIN_BOUNDED_SMOKE_STEPS",
    "OptimizerSmokeResult",
    "OptimizerSmokeStep",
    "SmokeStepFunction",
    "run_bounded_optimizer_smoke",
]
