"""Portable total-step warmup/cosine scheduling for Milestone 2D."""

from __future__ import annotations

import math
from typing import Any, Mapping

import torch

from geoproof.exceptions import ContractValidationError
from geoproof.training.types import ScheduleConfig


SCHEDULER_STATE_VERSION = "0.1.0"


class WarmupCosineScheduler:
    """Small explicit scheduler whose state is fully checkpointable.

    ``completed_steps`` counts optimizer updates already performed.  On
    construction the optimizer LRs are set for optimizer update zero.  Calling
    :meth:`step` after an optimizer update advances the LR for the next update.
    This convention avoids the implicit initial step and version-dependent state
    fields of PyTorch's generic scheduler base class.
    """

    scheduler_id = "geoproof-warmup-cosine-total-step-v1"

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        config: ScheduleConfig,
    ) -> None:
        if not isinstance(optimizer, torch.optim.Optimizer):
            raise ContractValidationError("Scheduler requires a torch optimizer")
        self.optimizer = optimizer
        self.config = config
        self.base_lrs = tuple(float(group["lr"]) for group in optimizer.param_groups)
        if not self.base_lrs or any(value <= 0.0 for value in self.base_lrs):
            raise ContractValidationError("Scheduler base learning rates must be positive")
        self.completed_steps = 0
        self._apply_for_next_step()

    def _factor(self, next_step_index: int) -> float:
        if self.config.schedule == "constant":
            return 1.0
        if self.config.warmup_steps > 0 and next_step_index < self.config.warmup_steps:
            return float(next_step_index + 1) / float(self.config.warmup_steps)
        decay_steps = self.config.total_steps - self.config.warmup_steps
        decay_position = min(
            max(next_step_index - self.config.warmup_steps, 0),
            decay_steps,
        )
        progress = float(decay_position) / float(decay_steps)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        minimum = self.config.minimum_learning_rate_ratio
        return minimum + (1.0 - minimum) * cosine

    def _apply_for_next_step(self) -> None:
        factor = self._factor(self.completed_steps)
        for group, base_lr in zip(self.optimizer.param_groups, self.base_lrs, strict=True):
            group["lr"] = base_lr * factor

    def step(self) -> None:
        if self.completed_steps >= self.config.total_steps:
            raise ContractValidationError("Scheduler advanced beyond configured total steps")
        self.completed_steps += 1
        self._apply_for_next_step()

    def get_last_lr(self) -> list[float]:
        return [float(group["lr"]) for group in self.optimizer.param_groups]

    def state_dict(self) -> dict[str, Any]:
        return {
            "state_version": SCHEDULER_STATE_VERSION,
            "scheduler_id": self.scheduler_id,
            "schedule": self.config.schedule,
            "warmup_steps": self.config.warmup_steps,
            "total_steps": self.config.total_steps,
            "minimum_learning_rate_ratio": self.config.minimum_learning_rate_ratio,
            "base_lrs": list(self.base_lrs),
            "completed_steps": self.completed_steps,
            "last_lrs": self.get_last_lr(),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        required = {
            "state_version",
            "scheduler_id",
            "schedule",
            "warmup_steps",
            "total_steps",
            "minimum_learning_rate_ratio",
            "base_lrs",
            "completed_steps",
            "last_lrs",
        }
        if set(state) != required:
            raise ContractValidationError("Scheduler checkpoint fields are not exact")
        if (
            state["state_version"] != SCHEDULER_STATE_VERSION
            or state["scheduler_id"] != self.scheduler_id
            or state["schedule"] != self.config.schedule
            or state["warmup_steps"] != self.config.warmup_steps
            or state["total_steps"] != self.config.total_steps
            or state["minimum_learning_rate_ratio"]
            != self.config.minimum_learning_rate_ratio
        ):
            raise ContractValidationError("Scheduler checkpoint/configuration mismatch")
        base_lrs = tuple(float(value) for value in state["base_lrs"])
        if base_lrs != self.base_lrs:
            raise ContractValidationError("Scheduler base learning-rate identity mismatch")
        completed = state["completed_steps"]
        if (
            isinstance(completed, bool)
            or not isinstance(completed, int)
            or not 0 <= completed <= self.config.total_steps
        ):
            raise ContractValidationError("Scheduler checkpoint step is invalid")
        last_lrs = [float(value) for value in state["last_lrs"]]
        if len(last_lrs) != len(self.optimizer.param_groups):
            raise ContractValidationError("Scheduler checkpoint group count mismatch")
        self.completed_steps = completed
        self._apply_for_next_step()
        expected = self.get_last_lr()
        if any(left != right for left, right in zip(expected, last_lrs, strict=True)):
            raise ContractValidationError("Scheduler checkpoint learning rates are inconsistent")


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    config: ScheduleConfig,
) -> WarmupCosineScheduler:
    return WarmupCosineScheduler(optimizer, config)


__all__ = [
    "SCHEDULER_STATE_VERSION",
    "WarmupCosineScheduler",
    "build_scheduler",
]
