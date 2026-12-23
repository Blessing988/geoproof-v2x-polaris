"""Common objective contracts and mask-aware reductions."""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch
from torch import nn

from geoproof.task_heads.types import TargetAvailabilityCode, TrainingMaskCode
from geoproof.training.types import (
    LossDisposition,
    ObjectiveContext,
    ObjectiveDeclaration,
    ObjectiveResult,
)


class FoundationObjective(nn.Module, ABC):
    def __init__(self, declaration: ObjectiveDeclaration) -> None:
        super().__init__()
        self.declaration = declaration

    def active_sample_mask(
        self, context: ObjectiveContext, *, require_training_mask: bool = False
    ) -> torch.Tensor:
        native = context.supervision.native_availability[self.declaration.objective_id]
        intervention = context.supervision.training_mask[self.declaration.objective_id]
        active = native == int(TargetAvailabilityCode.VALID)
        if require_training_mask:
            active &= intervention == int(TrainingMaskCode.MASKED_FOR_PRETRAINING)
        else:
            active &= intervention == int(TrainingMaskCode.UNMASKED)
        return active.to(device=context.predictions.center_xyz.device)

    def result(
        self,
        numerator: torch.Tensor,
        denominator: torch.Tensor | int | float,
        *,
        consumed_uids: tuple[str, ...] = (),
        valid_count: int | None = None,
        inactive_disposition: LossDisposition = LossDisposition.NO_VALID_TARGET,
    ) -> ObjectiveResult:
        denominator_tensor = torch.as_tensor(
            denominator, dtype=torch.float32, device=numerator.device
        )
        active = bool((denominator_tensor > 0).item())
        normalized = (
            numerator.to(torch.float32) / denominator_tensor.clamp_min(1.0)
            if active
            else numerator.to(torch.float32) * 0.0
        )
        return ObjectiveResult(
            objective_id=self.declaration.objective_id,
            numerator=numerator.to(torch.float32),
            denominator=denominator_tensor,
            normalized_loss=normalized,
            valid_count=(
                int(valid_count)
                if active and valid_count is not None
                else int(denominator_tensor.detach().item()) if active else 0
            ),
            disposition=(LossDisposition.ACTIVE if active else inactive_disposition),
            consumed_uids=tuple(sorted(set(consumed_uids))),
        )

    def hierarchical_result(
        self,
        context: ObjectiveContext,
        unit_losses: list[torch.Tensor],
        *,
        valid_count: int,
        consumed_uids: tuple[str, ...] = (),
        inactive_disposition: LossDisposition = LossDisposition.NO_VALID_TARGET,
    ) -> ObjectiveResult:
        """Mean already-normalized top-level units without row-count weighting.

        Objective implementations first average their declared lower-level units
        (for example hypotheses within one sample), then pass one scalar per
        declared batch unit here.  ``valid_count`` retains the primitive target
        count for accounting while the denominator records the top-level mean.
        """

        if not unit_losses:
            return self.inactive(context, inactive_disposition)
        numerator = torch.stack(
            [loss.to(device=unit_losses[0].device, dtype=torch.float32) for loss in unit_losses]
        ).sum()
        return self.result(
            numerator,
            len(unit_losses),
            consumed_uids=consumed_uids,
            valid_count=valid_count,
            inactive_disposition=inactive_disposition,
        )

    def inactive(
        self, context: ObjectiveContext, disposition: LossDisposition
    ) -> ObjectiveResult:
        zero = context.predictions.center_xyz.sum().to(torch.float32) * 0.0
        return self.result(zero, 0, inactive_disposition=disposition)

    @abstractmethod
    def forward(self, context: ObjectiveContext) -> ObjectiveResult:
        raise NotImplementedError


__all__ = ["FoundationObjective"]
