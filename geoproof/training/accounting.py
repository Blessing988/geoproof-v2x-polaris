"""Finite, portable loss and gradient accounting for Milestone 2D."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch
from torch import nn

from geoproof.exceptions import ContractValidationError
from geoproof.training.types import TrainingStepResult


TRAINING_ACCOUNTING_VERSION = "0.1.0"


@dataclass(frozen=True, slots=True)
class ObjectiveStepAccounting:
    objective_id: str
    raw_numerator: float
    denominator: float
    normalized_loss: float
    configured_weight: float
    weighted_loss: float
    valid_count: int
    disposition: str
    gradient_norm: float | None
    gradient_nonzero: bool | None
    finite: bool

    def __post_init__(self) -> None:
        if not self.objective_id or not self.disposition:
            raise ContractValidationError("Objective accounting identity is incomplete")
        values = (
            self.raw_numerator,
            self.denominator,
            self.normalized_loss,
            self.configured_weight,
            self.weighted_loss,
        )
        if not all(math.isfinite(value) for value in values):
            raise ContractValidationError("Objective accounting contains NaN/Inf")
        if self.denominator < 0.0 or self.configured_weight < 0.0 or self.valid_count < 0:
            raise ContractValidationError("Objective accounting contains a negative count/scale")
        if self.gradient_norm is not None and (
            not math.isfinite(self.gradient_norm) or self.gradient_norm < 0.0
        ):
            raise ContractValidationError("Objective gradient norm is invalid")
        if not self.finite:
            raise ContractValidationError("Non-finite objective accounting cannot be recorded")


@dataclass(frozen=True, slots=True)
class ModuleGradientAccounting:
    module_id: str
    parameter_element_count: int
    trainable_parameter_element_count: int
    gradient_element_count: int
    nonzero_gradient_element_count: int
    trainable_tensor_count: int
    gradient_tensor_count: int
    nonzero_gradient_tensor_count: int
    gradient_tensor_coverage: float
    nonzero_gradient_element_coverage: float
    gradient_l2_norm: float
    parameter_values_finite: bool
    gradient_values_finite: bool

    def __post_init__(self) -> None:
        if not self.module_id:
            raise ContractValidationError("Module accounting ID is empty")
        counts = (
            self.parameter_element_count,
            self.trainable_parameter_element_count,
            self.gradient_element_count,
            self.nonzero_gradient_element_count,
            self.trainable_tensor_count,
            self.gradient_tensor_count,
            self.nonzero_gradient_tensor_count,
        )
        if any(value < 0 for value in counts):
            raise ContractValidationError("Module accounting count is negative")
        if self.gradient_element_count > self.trainable_parameter_element_count:
            raise ContractValidationError("Module gradient coverage exceeds trainable size")
        if self.nonzero_gradient_element_count > self.gradient_element_count:
            raise ContractValidationError("Module nonzero-gradient count is inconsistent")
        if not all(
            math.isfinite(value) and 0.0 <= value <= 1.0
            for value in (
                self.gradient_tensor_coverage,
                self.nonzero_gradient_element_coverage,
            )
        ):
            raise ContractValidationError("Module gradient coverage is invalid")
        if not math.isfinite(self.gradient_l2_norm) or self.gradient_l2_norm < 0.0:
            raise ContractValidationError("Module gradient norm is invalid")
        if not self.parameter_values_finite or not self.gradient_values_finite:
            raise ContractValidationError("Module parameter/gradient contains NaN/Inf")


@dataclass(frozen=True, slots=True)
class TrainingAccountingReport:
    interface_version: str
    total_loss: float
    total_loss_finite: bool
    objective_gradient_accounting_complete: bool
    objectives: Mapping[str, ObjectiveStepAccounting]
    major_modules: Mapping[str, ModuleGradientAccounting]

    def __post_init__(self) -> None:
        if self.interface_version != TRAINING_ACCOUNTING_VERSION:
            raise ContractValidationError("Training accounting version mismatch")
        if not self.total_loss_finite or not math.isfinite(self.total_loss):
            raise ContractValidationError("Training accounting total loss is non-finite")
        if not self.objectives:
            raise ContractValidationError("Training accounting requires objective records")
        if not self.major_modules:
            raise ContractValidationError("Training accounting requires major-module records")
        if set(self.objectives) != {
            record.objective_id for record in self.objectives.values()
        }:
            raise ContractValidationError("Objective accounting mapping keys disagree")
        if set(self.major_modules) != {
            record.module_id for record in self.major_modules.values()
        }:
            raise ContractValidationError("Module accounting mapping keys disagree")


def _scalar_tensor(value: torch.Tensor, label: str) -> torch.Tensor:
    if not isinstance(value, torch.Tensor) or value.numel() != 1:
        raise ContractValidationError(f"{label} must be a scalar tensor")
    if not value.is_floating_point():
        raise ContractValidationError(f"{label} must be floating point")
    scalar = value.reshape(())
    if not bool(torch.isfinite(scalar).item()):
        raise ContractValidationError(f"{label} is non-finite")
    return scalar


def _trainable_parameters(
    parameters: Sequence[torch.Tensor],
) -> tuple[torch.Tensor, ...]:
    selected: list[torch.Tensor] = []
    seen: set[int] = set()
    for parameter in parameters:
        if not isinstance(parameter, torch.Tensor):
            raise ContractValidationError("Gradient-accounting parameters must be tensors")
        if id(parameter) in seen:
            raise ContractValidationError("Gradient-accounting parameters contain duplicates")
        seen.add(id(parameter))
        if parameter.requires_grad:
            if not parameter.is_floating_point():
                raise ContractValidationError("Trainable parameters must be floating point")
            selected.append(parameter)
    if not selected:
        raise ContractValidationError("Objective gradient accounting needs trainable parameters")
    return tuple(selected)


def measure_objective_gradient_norms(
    weighted_losses: Mapping[str, torch.Tensor],
    shared_parameters: Sequence[torch.Tensor],
    *,
    retain_graph: bool = True,
) -> Mapping[str, float]:
    """Measure per-objective FP32 L2 norms without mutating ``.grad`` fields."""

    if not weighted_losses:
        raise ContractValidationError("Objective gradient accounting requires losses")
    parameters = _trainable_parameters(shared_parameters)
    if len({parameter.device for parameter in parameters}) != 1:
        raise ContractValidationError("Objective gradient parameters must use one device")
    device = parameters[0].device
    norms: dict[str, float] = {}
    objective_items = tuple(weighted_losses.items())
    for index, (objective_id, raw_loss) in enumerate(objective_items):
        if not objective_id:
            raise ContractValidationError("Objective gradient ID is empty")
        loss = _scalar_tensor(raw_loss, f"weighted loss:{objective_id}")
        if loss.device != device:
            raise ContractValidationError("Losses and shared parameters must use one device")
        if not loss.requires_grad:
            norms[objective_id] = 0.0
            continue
        keep_graph = retain_graph or index < len(objective_items) - 1
        gradients = torch.autograd.grad(
            loss,
            parameters,
            allow_unused=True,
            create_graph=False,
            retain_graph=keep_graph,
        )
        squared_norm = torch.zeros((), dtype=torch.float32, device=device)
        for gradient in gradients:
            if gradient is None:
                continue
            values = gradient.coalesce().values() if gradient.is_sparse else gradient
            values = values.detach().to(torch.float32)
            if not bool(torch.isfinite(values).all().item()):
                raise ContractValidationError(
                    f"Objective gradient for {objective_id!r} contains NaN/Inf"
                )
            squared_norm = squared_norm + values.square().sum()
        norm = float(squared_norm.clamp_min(0.0).sqrt().item())
        if not math.isfinite(norm):
            raise ContractValidationError(
                f"Objective gradient norm for {objective_id!r} is non-finite"
            )
        norms[objective_id] = norm
    return norms


def _module_accounting(module_id: str, module: nn.Module) -> ModuleGradientAccounting:
    if not module_id or not isinstance(module, nn.Module):
        raise ContractValidationError("Major-module accounting entry is invalid")
    parameters = tuple(module.parameters())
    parameter_elements = sum(parameter.numel() for parameter in parameters)
    trainable = tuple(parameter for parameter in parameters if parameter.requires_grad)
    trainable_elements = sum(parameter.numel() for parameter in trainable)
    parameter_finite = all(
        bool(torch.isfinite(parameter.detach()).all().item()) for parameter in parameters
    )
    gradient_elements = 0
    nonzero_elements = 0
    gradient_tensors = 0
    nonzero_tensors = 0
    squared_norm = 0.0
    gradient_finite = True
    for parameter in trainable:
        gradient = parameter.grad
        if gradient is None:
            continue
        gradient_tensors += 1
        if gradient.is_sparse:
            coalesced = gradient.detach().coalesce()
            values = coalesced.values().to(torch.float32)
            represented_elements = parameter.numel()
        else:
            values = gradient.detach().to(torch.float32)
            represented_elements = values.numel()
        values_finite = bool(torch.isfinite(values).all().item())
        gradient_finite &= values_finite
        if not values_finite:
            continue
        nonzero = int(torch.count_nonzero(values).item())
        gradient_elements += represented_elements
        nonzero_elements += nonzero
        nonzero_tensors += int(nonzero > 0)
        squared_norm += float(values.square().sum().item())
    tensor_coverage = (
        gradient_tensors / len(trainable) if trainable else 0.0
    )
    nonzero_coverage = (
        nonzero_elements / trainable_elements if trainable_elements else 0.0
    )
    return ModuleGradientAccounting(
        module_id=module_id,
        parameter_element_count=parameter_elements,
        trainable_parameter_element_count=trainable_elements,
        gradient_element_count=gradient_elements,
        nonzero_gradient_element_count=nonzero_elements,
        trainable_tensor_count=len(trainable),
        gradient_tensor_count=gradient_tensors,
        nonzero_gradient_tensor_count=nonzero_tensors,
        gradient_tensor_coverage=tensor_coverage,
        nonzero_gradient_element_coverage=nonzero_coverage,
        gradient_l2_norm=math.sqrt(max(squared_norm, 0.0)),
        parameter_values_finite=parameter_finite,
        gradient_values_finite=gradient_finite,
    )


def build_training_accounting(
    step: TrainingStepResult,
    *,
    configured_weights: Mapping[str, float],
    major_modules: Mapping[str, nn.Module],
    objective_gradient_norms: Mapping[str, float | torch.Tensor] | None = None,
) -> TrainingAccountingReport:
    """Build serializable objective and major-module accounting after a step.

    ``objective_gradient_norms`` normally comes from
    :func:`measure_objective_gradient_norms` before ``total_loss.backward()``.
    Major-module coverage uses the current ``.grad`` buffers and therefore
    normally runs after backward.  Missing objective norms remain explicit via
    ``objective_gradient_accounting_complete=False`` rather than being treated
    as zero.
    """

    objective_ids = set(step.objective_results)
    if not objective_ids or set(step.weighted_losses) != objective_ids:
        raise ContractValidationError("Training-step objective/loss tables disagree")
    if set(configured_weights) != objective_ids:
        raise ContractValidationError("Configured objective-weight table is incomplete")
    if objective_gradient_norms is not None and set(objective_gradient_norms) != objective_ids:
        raise ContractValidationError("Objective gradient-norm table is incomplete")
    if not major_modules:
        raise ContractValidationError("Major-module accounting table is empty")

    total_loss_tensor = _scalar_tensor(step.total_loss, "total loss")
    objectives: dict[str, ObjectiveStepAccounting] = {}
    for objective_id in sorted(objective_ids):
        result = step.objective_results[objective_id]
        if result.objective_id != objective_id:
            raise ContractValidationError("Objective result identity mismatch")
        numerator = _scalar_tensor(result.numerator, f"numerator:{objective_id}")
        denominator = _scalar_tensor(result.denominator, f"denominator:{objective_id}")
        normalized = _scalar_tensor(
            result.normalized_loss, f"normalized loss:{objective_id}"
        )
        weighted = _scalar_tensor(
            step.weighted_losses[objective_id], f"weighted loss:{objective_id}"
        )
        weight = float(configured_weights[objective_id])
        if not math.isfinite(weight) or weight < 0.0:
            raise ContractValidationError("Configured objective weight is invalid")
        expected = normalized.detach().to(torch.float64) * weight
        if not bool(
            torch.allclose(
                weighted.detach().to(torch.float64),
                expected,
                atol=1.0e-8,
                rtol=1.0e-6,
            )
        ):
            raise ContractValidationError("Weighted objective loss disagrees with configuration")
        gradient_norm: float | None = None
        if objective_gradient_norms is not None:
            raw_norm = objective_gradient_norms[objective_id]
            gradient_norm = (
                float(raw_norm.detach().to(torch.float32).item())
                if isinstance(raw_norm, torch.Tensor)
                else float(raw_norm)
            )
            if not math.isfinite(gradient_norm) or gradient_norm < 0.0:
                raise ContractValidationError("Objective gradient norm is invalid")
        objectives[objective_id] = ObjectiveStepAccounting(
            objective_id=objective_id,
            raw_numerator=float(numerator.detach().to(torch.float32).item()),
            denominator=float(denominator.detach().to(torch.float32).item()),
            normalized_loss=float(normalized.detach().to(torch.float32).item()),
            configured_weight=weight,
            weighted_loss=float(weighted.detach().to(torch.float32).item()),
            valid_count=int(result.valid_count),
            disposition=str(result.disposition),
            gradient_norm=gradient_norm,
            gradient_nonzero=(gradient_norm > 0.0 if gradient_norm is not None else None),
            finite=True,
        )

    modules: dict[str, ModuleGradientAccounting] = {}
    parameter_owners: dict[int, str] = {}
    for module_id, module in major_modules.items():
        for parameter in module.parameters():
            prior = parameter_owners.get(id(parameter))
            if prior is not None:
                raise ContractValidationError(
                    f"Major modules {prior!r} and {module_id!r} overlap"
                )
            parameter_owners[id(parameter)] = module_id
        modules[module_id] = _module_accounting(module_id, module)

    return TrainingAccountingReport(
        interface_version=TRAINING_ACCOUNTING_VERSION,
        total_loss=float(total_loss_tensor.detach().to(torch.float32).item()),
        total_loss_finite=True,
        objective_gradient_accounting_complete=objective_gradient_norms is not None,
        objectives=objectives,
        major_modules=modules,
    )


__all__ = [
    "TRAINING_ACCOUNTING_VERSION",
    "ModuleGradientAccounting",
    "ObjectiveStepAccounting",
    "TrainingAccountingReport",
    "build_training_accounting",
    "measure_objective_gradient_norms",
]
