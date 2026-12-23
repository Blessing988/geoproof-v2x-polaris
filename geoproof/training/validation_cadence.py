"""Frozen tiered validation cadence for segmented M2F-A production training."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from geoproof.exceptions import ContractValidationError


VALIDATION_CADENCE_POLICY_ID = "m2fa-tiered-validation-v1"


def _positive(value: int, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ContractValidationError(f"{label} must be a positive integer")
    return value


@dataclass(frozen=True, slots=True)
class ValidationCadence:
    """Decide which read-only validation tier is due at an optimizer step.

    Lightweight validation is suitable for trend monitoring.  Only a full
    event may select the scientific best checkpoint.  Visualization is kept
    off the recurring path and is limited to full phase/end events or an
    explicitly selected candidate-best checkpoint.
    """

    lightweight_interval: int = 250
    full_interval: int = 1_000
    recovery_checkpoint_interval: int = 250
    render_sample_limit: int = 32

    def __post_init__(self) -> None:
        light = _positive(self.lightweight_interval, "Lightweight interval")
        full = _positive(self.full_interval, "Full interval")
        recovery = _positive(
            self.recovery_checkpoint_interval, "Recovery checkpoint interval"
        )
        _positive(self.render_sample_limit, "Render sample limit")
        if full % light != 0:
            raise ContractValidationError(
                "Full validation interval must be a multiple of lightweight validation"
            )
        if recovery % light != 0 and light % recovery != 0:
            raise ContractValidationError(
                "Recovery and lightweight intervals must have an exact cadence relation"
            )

    def event(
        self,
        step: int,
        *,
        terminal_step: int,
        phase_boundaries: Iterable[int] = (),
        candidate_best_selected: bool = False,
    ) -> dict[str, object]:
        current = _positive(step, "Optimizer step")
        terminal = _positive(terminal_step, "Terminal optimizer step")
        if current > terminal:
            raise ContractValidationError("Optimizer step exceeds terminal step")
        boundaries = tuple(sorted(set(phase_boundaries)))
        if any(
            isinstance(value, bool)
            or not isinstance(value, int)
            or value <= 0
            or value > terminal
            for value in boundaries
        ):
            raise ContractValidationError("Phase boundary is outside the training schedule")
        boundary = current in boundaries
        terminal_event = current == terminal
        full = current % self.full_interval == 0 or boundary or terminal_event
        lightweight = full or current % self.lightweight_interval == 0
        checkpoint = (
            current % self.recovery_checkpoint_interval == 0
            or boundary
            or terminal_event
        )
        render = full and (boundary or terminal_event or candidate_best_selected)
        return {
            "policy_id": VALIDATION_CADENCE_POLICY_ID,
            "optimizer_step": current,
            "publish_recovery_checkpoint": checkpoint,
            "validation_tier": "full" if full else "lightweight" if lightweight else "none",
            "may_select_scientific_best": full,
            "requires_prior_best_comparison": full,
            "render_artifacts": render,
            "render_sample_limit": self.render_sample_limit if render else 0,
            "validation_read_only": True,
            "validation_restartable": True,
            "validation_separate_from_training": True,
            "test_or_deep_ood_consumed": False,
        }


__all__ = ["VALIDATION_CADENCE_POLICY_ID", "ValidationCadence"]
