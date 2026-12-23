"""Dataset-independent AdamW parameter grouping for Milestone 2D."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

import torch
from torch import nn

from geoproof.exceptions import ContractValidationError
from geoproof.training.types import OptimizerConfig


DEFAULT_BACKBONE_PREFIXES = ("local_encoders.camera.backbone",)
DEFAULT_NEW_HEAD_PREFIXES = ("task_heads", "objectives")


@dataclass(frozen=True, slots=True)
class ParameterGroupDeclaration:
    group_id: str
    learning_rate: float
    weight_decay: float
    parameter_names: tuple[str, ...]
    parameter_count: int
    tensor_count: int

    def to_dict(self) -> dict[str, object]:
        return {
            "group_id": self.group_id,
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "parameter_names": list(self.parameter_names),
            "parameter_count": self.parameter_count,
            "tensor_count": self.tensor_count,
        }


@dataclass(frozen=True, slots=True)
class AdamWBuildResult:
    optimizer: torch.optim.AdamW
    declarations: tuple[ParameterGroupDeclaration, ...]


def _matches_prefix(name: str, prefixes: Sequence[str]) -> bool:
    return any(name == prefix or name.startswith(prefix + ".") for prefix in prefixes)


def _validated_prefixes(values: Sequence[str], *, field: str) -> tuple[str, ...]:
    result = tuple(values)
    if any(not value or value.startswith(".") or value.endswith(".") for value in result):
        raise ContractValidationError(f"{field} contains an invalid module prefix")
    if len(result) != len(set(result)):
        raise ContractValidationError(f"{field} contains duplicate module prefixes")
    return result


def build_adamw(
    model: nn.Module,
    config: OptimizerConfig,
    *,
    backbone_prefixes: Sequence[str] = DEFAULT_BACKBONE_PREFIXES,
    new_head_prefixes: Sequence[str] = DEFAULT_NEW_HEAD_PREFIXES,
) -> AdamWBuildResult:
    """Build AdamW with stable backbone, new-head, and base groups.

    Every trainable parameter appears exactly once.  Prefix classification is
    based only on architecture names and never on a dataset or training split.
    Frozen parameters remain absent.  Empty declared groups are retained so the
    optimizer/checkpoint group identity is stable across freezing policies.
    """

    if not isinstance(model, nn.Module):
        raise ContractValidationError("Optimizer model must be a torch module")
    backbones = _validated_prefixes(backbone_prefixes, field="backbone prefixes")
    heads = _validated_prefixes(new_head_prefixes, field="new-head prefixes")
    if any(_matches_prefix(prefix, heads) for prefix in backbones) or any(
        _matches_prefix(prefix, backbones) for prefix in heads
    ):
        raise ContractValidationError("Backbone and new-head prefixes overlap")

    grouped: dict[str, list[tuple[str, nn.Parameter]]] = {
        "backbone": [],
        "new_heads": [],
        "base": [],
    }
    seen_parameters: set[int] = set()
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        identity = id(parameter)
        if identity in seen_parameters:
            # ``named_parameters`` normally deduplicates shared parameters.  An
            # explicit guard makes the group-invariant independent of that detail.
            raise ContractValidationError("A trainable parameter has duplicate names")
        seen_parameters.add(identity)
        if _matches_prefix(name, backbones):
            group_id = "backbone"
        elif _matches_prefix(name, heads):
            group_id = "new_heads"
        else:
            group_id = "base"
        grouped[group_id].append((name, parameter))
    if not seen_parameters:
        raise ContractValidationError("Cannot build AdamW for a model with no trainable parameters")

    learning_rates = {
        "backbone": config.backbone_learning_rate,
        "new_heads": config.head_learning_rate,
        "base": config.learning_rate,
    }
    optimizer_groups: list[dict[str, object]] = []
    declarations: list[ParameterGroupDeclaration] = []
    for group_id in ("backbone", "new_heads", "base"):
        entries = grouped[group_id]
        parameters = [parameter for _, parameter in entries]
        names = tuple(name for name, _ in entries)
        optimizer_groups.append(
            {
                "params": parameters,
                "lr": learning_rates[group_id],
                "weight_decay": config.weight_decay,
                "group_id": group_id,
            }
        )
        declarations.append(
            ParameterGroupDeclaration(
                group_id=group_id,
                learning_rate=learning_rates[group_id],
                weight_decay=config.weight_decay,
                parameter_names=names,
                parameter_count=sum(parameter.numel() for parameter in parameters),
                tensor_count=len(parameters),
            )
        )

    optimizer = torch.optim.AdamW(
        optimizer_groups,
        betas=config.betas,
        eps=config.epsilon,
        weight_decay=config.weight_decay,
    )
    return AdamWBuildResult(optimizer=optimizer, declarations=tuple(declarations))


def parameter_group_identity(
    declarations: Iterable[ParameterGroupDeclaration],
) -> tuple[dict[str, object], ...]:
    """Return a serialization-safe, stable parameter-group declaration."""

    values = tuple(declarations)
    if tuple(value.group_id for value in values) != ("backbone", "new_heads", "base"):
        raise ContractValidationError("AdamW parameter groups are not in canonical order")
    names = [name for value in values for name in value.parameter_names]
    if len(names) != len(set(names)):
        raise ContractValidationError("AdamW parameter-group identity contains duplicates")
    return tuple(value.to_dict() for value in values)


__all__ = [
    "AdamWBuildResult",
    "DEFAULT_BACKBONE_PREFIXES",
    "DEFAULT_NEW_HEAD_PREFIXES",
    "ParameterGroupDeclaration",
    "build_adamw",
    "parameter_group_identity",
]
