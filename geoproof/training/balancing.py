"""Portable multi-objective loss and shared-gradient balancing utilities.

The default policy in this module is a fixed, normalized weighted sum.  The
other algorithms are explicit bounded-study alternatives; none of them
silently changes optimizer state.  All gradient norms, dot products, and
cosines are evaluated in FP32 on the parameters' native device.  No function
assumes CUDA, XPU, a particular dataset, or a distributed backend.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum

import torch


TURBOTRAIN_TWO_GROUP_PAPER_BASELINE_POLICY_ID = (
    "geoproof-turbotrain-two-group-paper-baseline-v1"
)


@dataclass(frozen=True, slots=True)
class ObjectiveLossAccounting:
    """Differentiable accounting for one active objective."""

    objective_id: str
    raw_loss: torch.Tensor
    normalization_scale: torch.Tensor
    normalized_loss: torch.Tensor
    configured_weight: float
    normalized_weight: torch.Tensor
    weighted_loss: torch.Tensor


@dataclass(frozen=True, slots=True)
class BalancedLossResult:
    """A weighted loss and complete accounting for active objectives only."""

    total_loss: torch.Tensor
    per_objective: Mapping[str, ObjectiveLossAccounting]
    active_objectives: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class GradientDiagnostics:
    """Loss and gradient evidence for active objectives.

    ``gradient_norms`` and ``gradient_cosines`` describe the weighted losses,
    because those are the gradients presented to the optimizer.  Cosines use
    ordered objective pairs as keys, with one entry per unordered pair.
    Reported tensors are detached FP32 tensors on the shared parameters'
    native device.
    """

    raw_losses: Mapping[str, torch.Tensor]
    weighted_losses: Mapping[str, torch.Tensor]
    gradient_norms: Mapping[str, torch.Tensor]
    gradient_cosines: Mapping[tuple[str, str], torch.Tensor]


@dataclass(frozen=True, slots=True)
class GradNormProposal:
    """A diagnostic GradNorm-style reweighting proposal.

    This is intentionally a proposal rather than an in-place weight update.
    A caller may log, reject, smooth, or apply the proposed weights in a later
    training step.  The proposal is normalized to sum to one across active
    objectives, matching :func:`fixed_normalized_loss`.
    """

    proposed_weights: Mapping[str, torch.Tensor]
    target_gradient_norms: Mapping[str, torch.Tensor]
    relative_inverse_training_rates: Mapping[str, torch.Tensor]
    diagnostics: GradientDiagnostics


@dataclass(frozen=True, slots=True)
class PCGradResult:
    """Original, projected, and aggregate FP32 shared gradients."""

    original_gradients: Mapping[str, tuple[torch.Tensor, ...]]
    projected_gradients: Mapping[str, tuple[torch.Tensor, ...]]
    aggregate_gradient: tuple[torch.Tensor, ...]
    diagnostics: GradientDiagnostics


class TurboTrainPhase(StrEnum):
    FREE = "free"
    CONFLICT_SUPPRESSION = "conflict_suppression"


@dataclass(frozen=True, slots=True)
class TurboTrainTwoGroupPaperBaseline:
    """Explicit interpretation of TurboTrain's ambiguous two-block notation.

    This is a *paper baseline*, not a claim of exact upstream-code
    reproduction: the inspected upstream pin does not contain a maintained
    implementation, and the paper's ``n``/``m`` block notation is ambiguous.
    GeoProof therefore defines an unambiguous cycle of ``free_steps`` followed
    by ``conflict_suppression_steps``.  During the free block, the two ordered
    group gradients are summed.  During the suppression block, only the first
    group is projected off the second when their dot product is negative, and
    the projected first group is then summed with the unchanged second group.
    Group order is the insertion order of the supplied mapping.

    The 2,000/1,000 defaults are the paper's reported best block quantities
    under this documented GeoProof interpretation.
    """

    free_steps: int = 2_000
    conflict_suppression_steps: int = 1_000
    policy_id: str = TURBOTRAIN_TWO_GROUP_PAPER_BASELINE_POLICY_ID

    def __post_init__(self) -> None:
        if self.free_steps <= 0 or self.conflict_suppression_steps <= 0:
            raise ValueError("TurboTrain paper-baseline block lengths must be positive")
        if self.policy_id != TURBOTRAIN_TWO_GROUP_PAPER_BASELINE_POLICY_ID:
            raise ValueError("TurboTrain paper-baseline policy_id must remain canonical")

    def phase_at(self, global_step: int) -> TurboTrainPhase:
        if global_step < 0:
            raise ValueError("global_step must be non-negative")
        cycle_length = self.free_steps + self.conflict_suppression_steps
        cycle_step = global_step % cycle_length
        if cycle_step < self.free_steps:
            return TurboTrainPhase.FREE
        return TurboTrainPhase.CONFLICT_SUPPRESSION


@dataclass(frozen=True, slots=True)
class TurboTrainTwoGroupResult:
    """Evidence and aggregate gradient from the paper-baseline schedule."""

    policy_id: str
    phase: TurboTrainPhase
    active_group_members: Mapping[str, tuple[str, ...]]
    original_group_gradients: Mapping[str, tuple[torch.Tensor, ...]]
    aggregate_gradient: tuple[torch.Tensor, ...]
    projected_group: str | None
    group_dot_product: torch.Tensor | None
    group_cosine: torch.Tensor | None
    diagnostics: GradientDiagnostics


class LossScaleEMA:
    """Per-objective EMA of absolute scalar loss scale.

    Only active objectives are updated.  State is stored as ordinary floats so
    it is device-neutral and can be included in a regular training checkpoint.
    An objective's first active observation initializes its scale directly.
    """

    def __init__(self, *, decay: float = 0.99, epsilon: float = 1.0e-8) -> None:
        if not 0.0 <= decay < 1.0:
            raise ValueError("EMA decay must be in [0, 1)")
        if epsilon <= 0.0 or not math.isfinite(epsilon):
            raise ValueError("EMA epsilon must be finite and positive")
        self.decay = float(decay)
        self.epsilon = float(epsilon)
        self._scales: dict[str, float] = {}

    @property
    def scales(self) -> Mapping[str, float]:
        return dict(self._scales)

    def update(
        self,
        losses: Mapping[str, torch.Tensor],
        *,
        active: Mapping[str, bool] | None = None,
    ) -> Mapping[str, float]:
        for objective_id in _active_objective_ids(losses, active):
            raw = _validate_scalar_loss(objective_id, losses[objective_id])
            value = float(raw.detach().to(dtype=torch.float32).abs().item())
            if not math.isfinite(value):
                raise ValueError(f"Loss for {objective_id!r} is not finite")
            value = max(value, self.epsilon)
            previous = self._scales.get(objective_id)
            self._scales[objective_id] = (
                value
                if previous is None
                else self.decay * previous + (1.0 - self.decay) * value
            )
        return self.scales

    def state_dict(self) -> dict[str, object]:
        return {
            "decay": self.decay,
            "epsilon": self.epsilon,
            "scales": dict(self._scales),
        }

    def load_state_dict(self, state: Mapping[str, object]) -> None:
        decay = float(state["decay"])
        epsilon = float(state["epsilon"])
        raw_scales = state["scales"]
        if decay != self.decay or epsilon != self.epsilon:
            raise ValueError("EMA checkpoint hyperparameters do not match this instance")
        if not isinstance(raw_scales, Mapping):
            raise ValueError("EMA checkpoint scales must be a mapping")
        loaded: dict[str, float] = {}
        for objective_id, raw_scale in raw_scales.items():
            if not isinstance(objective_id, str) or not objective_id:
                raise ValueError("EMA checkpoint contains an invalid objective ID")
            scale = float(raw_scale)
            if scale <= 0.0 or not math.isfinite(scale):
                raise ValueError("EMA checkpoint contains an invalid loss scale")
            loaded[objective_id] = scale
        self._scales = loaded


def fixed_normalized_loss(
    losses: Mapping[str, torch.Tensor],
    *,
    active: Mapping[str, bool] | None = None,
    fixed_weights: Mapping[str, float] | None = None,
    normalization_scales: Mapping[str, float | torch.Tensor] | None = None,
) -> BalancedLossResult:
    """Build the default fixed normalized weighted loss.

    Active configured weights are normalized to sum to one.  Each active raw
    loss is divided by its positive normalization scale (one by default), then
    multiplied by that normalized fixed weight.  Inactive objectives do not
    enter the denominator, total, or accounting.  Loss arithmetic is FP32 on
    the loss tensors' native device and remains differentiable.
    """

    if not losses:
        raise ValueError("At least one objective loss is required")
    objective_ids = _active_objective_ids(losses, active)
    if not objective_ids:
        anchor = _validate_scalar_loss(next(iter(losses)), next(iter(losses.values())))
        return BalancedLossResult(
            total_loss=anchor.to(dtype=torch.float32) * 0.0,
            per_objective={},
            active_objectives=(),
        )

    raw_losses = {
        objective_id: _validate_scalar_loss(objective_id, losses[objective_id]).to(
            dtype=torch.float32
        )
        for objective_id in objective_ids
    }
    devices = {loss.device for loss in raw_losses.values()}
    if len(devices) != 1:
        raise ValueError("All active objective losses must be on the same device")
    device = next(iter(devices))

    configured: dict[str, float] = {}
    for objective_id in objective_ids:
        weight = 1.0 if fixed_weights is None else float(fixed_weights.get(objective_id, 1.0))
        if weight < 0.0 or not math.isfinite(weight):
            raise ValueError(f"Fixed weight for {objective_id!r} must be finite and non-negative")
        configured[objective_id] = weight
    weight_sum = sum(configured.values())
    if weight_sum <= 0.0:
        raise ValueError("At least one active fixed weight must be positive")

    accounting: dict[str, ObjectiveLossAccounting] = {}
    for objective_id in objective_ids:
        raw_loss = raw_losses[objective_id]
        scale_value: float | torch.Tensor = 1.0
        if normalization_scales is not None:
            scale_value = normalization_scales.get(objective_id, 1.0)
        scale = _positive_fp32_scalar(scale_value, device=device, label=f"scale:{objective_id}")
        normalized_weight = torch.tensor(
            configured[objective_id] / weight_sum,
            dtype=torch.float32,
            device=device,
        )
        normalized_loss = raw_loss / scale
        weighted_loss = normalized_loss * normalized_weight
        accounting[objective_id] = ObjectiveLossAccounting(
            objective_id=objective_id,
            raw_loss=raw_loss,
            normalization_scale=scale,
            normalized_loss=normalized_loss,
            configured_weight=configured[objective_id],
            normalized_weight=normalized_weight,
            weighted_loss=weighted_loss,
        )
    total_loss = torch.stack(
        [accounting[objective_id].weighted_loss for objective_id in objective_ids]
    ).sum()
    return BalancedLossResult(
        total_loss=total_loss,
        per_objective=accounting,
        active_objectives=objective_ids,
    )


def ema_normalized_loss(
    losses: Mapping[str, torch.Tensor],
    ema: LossScaleEMA,
    *,
    active: Mapping[str, bool] | None = None,
    fixed_weights: Mapping[str, float] | None = None,
    update: bool = True,
) -> BalancedLossResult:
    """Apply opt-in loss-scale EMA normalization before fixed weighting."""

    if update:
        ema.update(losses, active=active)
    objective_ids = _active_objective_ids(losses, active)
    missing = [objective_id for objective_id in objective_ids if objective_id not in ema.scales]
    if missing:
        raise ValueError(f"EMA has no initialized scale for active objectives: {missing}")
    return fixed_normalized_loss(
        losses,
        active=active,
        fixed_weights=fixed_weights,
        normalization_scales=ema.scales,
    )


def gradient_diagnostics(
    balanced: BalancedLossResult,
    shared_parameters: Sequence[torch.Tensor],
    *,
    retain_graph: bool = True,
    epsilon: float = 1.0e-12,
) -> GradientDiagnostics:
    """Measure active-objective shared gradients without modifying parameters."""

    if epsilon <= 0.0 or not math.isfinite(epsilon):
        raise ValueError("Gradient diagnostic epsilon must be finite and positive")
    parameters = _validate_shared_parameters(shared_parameters)
    flat_gradients = _objective_flat_gradients(
        balanced,
        parameters,
        retain_graph=retain_graph,
    )
    return _diagnostics_from_flat_gradients(balanced, flat_gradients, epsilon=epsilon)


def gradnorm_reweight_proposal(
    balanced: BalancedLossResult,
    shared_parameters: Sequence[torch.Tensor],
    *,
    reference_normalized_losses: Mapping[str, float | torch.Tensor],
    alpha: float = 1.5,
    retain_graph: bool = True,
    epsilon: float = 1.0e-12,
) -> GradNormProposal:
    """Return a GradNorm-style diagnostic proposal for the next fixed weights.

    ``reference_normalized_losses`` is normally captured at the first active
    step for each objective.  Relative inverse training rates and target norms
    follow the GradNorm diagnostic, while the proposed multiplicative update
    is a bounded one-step ratio heuristic.  It is not silently applied and is
    not represented as an exact reproduction of GradNorm's weight optimizer.
    """

    if alpha < 0.0 or not math.isfinite(alpha):
        raise ValueError("GradNorm alpha must be finite and non-negative")
    if epsilon <= 0.0 or not math.isfinite(epsilon):
        raise ValueError("GradNorm epsilon must be finite and positive")
    parameters = _validate_shared_parameters(shared_parameters)
    flat_gradients = _objective_flat_gradients(
        balanced,
        parameters,
        retain_graph=retain_graph,
    )
    diagnostics = _diagnostics_from_flat_gradients(
        balanced,
        flat_gradients,
        epsilon=epsilon,
    )
    if not balanced.active_objectives:
        return GradNormProposal({}, {}, {}, diagnostics)
    device = parameters[0].device

    loss_ratios: dict[str, torch.Tensor] = {}
    for objective_id in balanced.active_objectives:
        if objective_id not in reference_normalized_losses:
            raise ValueError(f"Missing GradNorm reference loss for {objective_id!r}")
        reference = _positive_fp32_scalar(
            reference_normalized_losses[objective_id],
            device=device,
            label=f"reference_loss:{objective_id}",
        )
        current = balanced.per_objective[objective_id].normalized_loss.detach().abs().clamp_min(
            epsilon
        )
        loss_ratios[objective_id] = current / reference
    mean_ratio = torch.stack(list(loss_ratios.values())).mean().clamp_min(epsilon)
    inverse_rates = {
        objective_id: ratio / mean_ratio for objective_id, ratio in loss_ratios.items()
    }
    mean_norm = torch.stack(list(diagnostics.gradient_norms.values())).mean()
    target_norms = {
        objective_id: mean_norm * inverse_rates[objective_id].pow(alpha)
        for objective_id in balanced.active_objectives
    }

    unnormalized: dict[str, torch.Tensor] = {}
    for objective_id in balanced.active_objectives:
        current_weight = balanced.per_objective[objective_id].normalized_weight.detach()
        current_norm = diagnostics.gradient_norms[objective_id].clamp_min(epsilon)
        unnormalized[objective_id] = current_weight * target_norms[objective_id] / current_norm
    proposal_sum = torch.stack(list(unnormalized.values())).sum()
    if bool((proposal_sum > epsilon).item()):
        proposed = {
            objective_id: weight / proposal_sum
            for objective_id, weight in unnormalized.items()
        }
    else:
        # With no shared-gradient signal, preserve the current normalized fixed
        # weights instead of manufacturing a numerically arbitrary proposal.
        proposed = {
            objective_id: balanced.per_objective[objective_id].normalized_weight.detach()
            for objective_id in balanced.active_objectives
        }
    return GradNormProposal(
        proposed_weights=proposed,
        target_gradient_norms=target_norms,
        relative_inverse_training_rates=inverse_rates,
        diagnostics=diagnostics,
    )


def pcgrad_shared_gradients(
    balanced: BalancedLossResult,
    shared_parameters: Sequence[torch.Tensor],
    *,
    objective_order: Sequence[str] | None = None,
    retain_graph: bool = True,
    epsilon: float = 1.0e-12,
) -> PCGradResult:
    """Project conflicting active-objective gradients using deterministic PCGrad.

    Standard PCGrad often shuffles peer-task order.  Reproducible GeoProof runs
    instead use the explicit ``objective_order`` (or active insertion order).
    Each objective is projected sequentially against the *original* peer
    gradients when the FP32 dot product is negative.  Projected gradients are
    summed, so a no-conflict result equals the fixed weighted-sum gradient.
    """

    if epsilon <= 0.0 or not math.isfinite(epsilon):
        raise ValueError("PCGrad epsilon must be finite and positive")
    parameters = _validate_shared_parameters(shared_parameters)
    original_flat = _objective_flat_gradients(
        balanced,
        parameters,
        retain_graph=retain_graph,
    )
    active = balanced.active_objectives
    order = tuple(active if objective_order is None else objective_order)
    if len(order) != len(set(order)) or set(order) != set(active):
        raise ValueError("PCGrad objective_order must contain each active objective exactly once")

    projected_flat: dict[str, torch.Tensor] = {}
    for objective_id in order:
        candidate = original_flat[objective_id].clone()
        for peer_id in order:
            if peer_id == objective_id:
                continue
            peer = original_flat[peer_id]
            dot = _fp32_dot(candidate, peer)
            peer_squared_norm = _fp32_dot(peer, peer)
            if bool((dot < 0.0).item()) and bool((peer_squared_norm > epsilon).item()):
                candidate = candidate - (dot / peer_squared_norm) * peer
        projected_flat[objective_id] = candidate

    if order:
        aggregate_flat = torch.stack([projected_flat[name] for name in order]).sum(dim=0)
    else:
        aggregate_flat = _flat_zero(parameters)
    return PCGradResult(
        original_gradients={
            name: _unflatten_gradient(original_flat[name], parameters) for name in active
        },
        projected_gradients={
            name: _unflatten_gradient(projected_flat[name], parameters) for name in order
        },
        aggregate_gradient=_unflatten_gradient(aggregate_flat, parameters),
        diagnostics=_diagnostics_from_flat_gradients(
            balanced,
            original_flat,
            epsilon=epsilon,
        ),
    )


def turbotrain_two_group_shared_gradients(
    balanced: BalancedLossResult,
    shared_parameters: Sequence[torch.Tensor],
    *,
    groups: Mapping[str, Sequence[str]],
    global_step: int,
    schedule: TurboTrainTwoGroupPaperBaseline | None = None,
    retain_graph: bool = True,
    epsilon: float = 1.0e-12,
) -> TurboTrainTwoGroupResult:
    """Apply the explicitly interpreted TurboTrain two-group paper baseline."""

    schedule = schedule or TurboTrainTwoGroupPaperBaseline()
    parameters = _validate_shared_parameters(shared_parameters)
    if len(groups) != 2:
        raise ValueError("TurboTrain paper baseline requires exactly two ordered groups")
    group_items = [(name, tuple(members)) for name, members in groups.items()]
    if any(not name or not members for name, members in group_items):
        raise ValueError("TurboTrain group names and declared member lists must be non-empty")
    declared_members = [member for _, members in group_items for member in members]
    if len(declared_members) != len(set(declared_members)):
        raise ValueError("An objective cannot belong to both TurboTrain groups")
    active_set = set(balanced.active_objectives)
    if not active_set <= set(declared_members):
        missing = sorted(active_set - set(declared_members))
        raise ValueError(f"Active objectives are not assigned to a TurboTrain group: {missing}")

    objective_flat = _objective_flat_gradients(
        balanced,
        parameters,
        retain_graph=retain_graph,
    )
    active_group_members: dict[str, tuple[str, ...]] = {}
    group_flat: dict[str, torch.Tensor] = {}
    for group_name, declared in group_items:
        members = tuple(name for name in declared if name in active_set)
        active_group_members[group_name] = members
        if members:
            group_flat[group_name] = torch.stack(
                [objective_flat[name] for name in members]
            ).sum(dim=0)

    phase = schedule.phase_at(global_step)
    active_group_names = tuple(group_flat)
    projected_group: str | None = None
    group_dot: torch.Tensor | None = None
    group_cosine: torch.Tensor | None = None
    if not active_group_names:
        aggregate_flat = _flat_zero(parameters)
    elif len(active_group_names) == 1:
        aggregate_flat = group_flat[active_group_names[0]].clone()
    else:
        first_name, second_name = (name for name, _ in group_items)
        first = group_flat[first_name]
        second = group_flat[second_name]
        group_dot = _fp32_dot(first, second)
        group_cosine = _fp32_cosine(first, second, epsilon=epsilon)
        first_for_sum = first
        second_squared_norm = _fp32_dot(second, second)
        if (
            phase is TurboTrainPhase.CONFLICT_SUPPRESSION
            and bool((group_dot < 0.0).item())
            and bool((second_squared_norm > epsilon).item())
        ):
            first_for_sum = first - (group_dot / second_squared_norm) * second
            projected_group = first_name
        aggregate_flat = first_for_sum + second

    return TurboTrainTwoGroupResult(
        policy_id=schedule.policy_id,
        phase=phase,
        active_group_members=active_group_members,
        original_group_gradients={
            name: _unflatten_gradient(flat, parameters) for name, flat in group_flat.items()
        },
        aggregate_gradient=_unflatten_gradient(aggregate_flat, parameters),
        projected_group=projected_group,
        group_dot_product=group_dot,
        group_cosine=group_cosine,
        diagnostics=_diagnostics_from_flat_gradients(
            balanced,
            objective_flat,
            epsilon=epsilon,
        ),
    )


def _active_objective_ids(
    losses: Mapping[str, torch.Tensor],
    active: Mapping[str, bool] | None,
) -> tuple[str, ...]:
    objective_ids: list[str] = []
    for objective_id in losses:
        if not isinstance(objective_id, str) or not objective_id:
            raise ValueError("Objective IDs must be non-empty strings")
        if active is None or bool(active.get(objective_id, True)):
            objective_ids.append(objective_id)
    return tuple(objective_ids)


def _validate_scalar_loss(objective_id: str, loss: torch.Tensor) -> torch.Tensor:
    if not isinstance(loss, torch.Tensor):
        raise TypeError(f"Loss for {objective_id!r} must be a torch.Tensor")
    if loss.numel() != 1:
        raise ValueError(f"Loss for {objective_id!r} must be scalar")
    if not loss.is_floating_point():
        raise TypeError(f"Loss for {objective_id!r} must be floating point")
    return loss.reshape(())


def _positive_fp32_scalar(
    value: float | torch.Tensor,
    *,
    device: torch.device,
    label: str,
) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise ValueError(f"{label} must be scalar")
        scalar = value.detach().to(device=device, dtype=torch.float32).reshape(())
    else:
        scalar = torch.tensor(float(value), device=device, dtype=torch.float32)
    if not bool(torch.isfinite(scalar).item()) or not bool((scalar > 0.0).item()):
        raise ValueError(f"{label} must be finite and positive")
    return scalar


def _validate_shared_parameters(
    shared_parameters: Sequence[torch.Tensor],
) -> tuple[torch.Tensor, ...]:
    parameters = tuple(shared_parameters)
    if not parameters:
        raise ValueError("At least one shared parameter is required")
    if any(not isinstance(parameter, torch.Tensor) for parameter in parameters):
        raise TypeError("Shared parameters must be torch.Tensor instances")
    if len({id(parameter) for parameter in parameters}) != len(parameters):
        raise ValueError("Shared parameters must not contain duplicate tensors")
    if any(not parameter.requires_grad for parameter in parameters):
        raise ValueError("Every shared parameter must require gradients")
    if any(not parameter.is_floating_point() for parameter in parameters):
        raise TypeError("Shared parameters must be floating point")
    devices = {parameter.device for parameter in parameters}
    if len(devices) != 1:
        raise ValueError("Shared parameters must be on one native device")
    return parameters


def _objective_flat_gradients(
    balanced: BalancedLossResult,
    parameters: tuple[torch.Tensor, ...],
    *,
    retain_graph: bool,
) -> dict[str, torch.Tensor]:
    gradients: dict[str, torch.Tensor] = {}
    active = balanced.active_objectives
    for index, objective_id in enumerate(active):
        loss = balanced.per_objective[objective_id].weighted_loss
        if loss.device != parameters[0].device:
            raise ValueError("Balanced losses and shared parameters must use the same device")
        if not loss.requires_grad:
            gradients[objective_id] = _flat_zero(parameters)
            continue
        keep_graph = retain_graph or index < len(active) - 1
        parts = torch.autograd.grad(
            loss,
            parameters,
            allow_unused=True,
            create_graph=False,
            retain_graph=keep_graph,
        )
        flat_parts = [
            (
                torch.zeros(parameter.shape, device=parameter.device, dtype=torch.float32)
                if part is None
                else part.detach().to(dtype=torch.float32)
            ).reshape(-1)
            for parameter, part in zip(parameters, parts, strict=True)
        ]
        gradients[objective_id] = torch.cat(flat_parts)
    return gradients


def _diagnostics_from_flat_gradients(
    balanced: BalancedLossResult,
    flat_gradients: Mapping[str, torch.Tensor],
    *,
    epsilon: float,
) -> GradientDiagnostics:
    norms = {
        objective_id: _fp32_dot(gradient, gradient).clamp_min(0.0).sqrt()
        for objective_id, gradient in flat_gradients.items()
    }
    cosines: dict[tuple[str, str], torch.Tensor] = {}
    active = balanced.active_objectives
    for left_index, left_id in enumerate(active):
        for right_id in active[left_index + 1 :]:
            cosines[(left_id, right_id)] = _fp32_cosine(
                flat_gradients[left_id],
                flat_gradients[right_id],
                epsilon=epsilon,
            )
    return GradientDiagnostics(
        raw_losses={
            objective_id: balanced.per_objective[objective_id].raw_loss.detach().to(
                dtype=torch.float32
            )
            for objective_id in active
        },
        weighted_losses={
            objective_id: balanced.per_objective[objective_id].weighted_loss.detach().to(
                dtype=torch.float32
            )
            for objective_id in active
        },
        gradient_norms=norms,
        gradient_cosines=cosines,
    )


def _fp32_dot(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    if left.device != right.device:
        raise ValueError("Gradient dot products require one native device")
    return (left.to(dtype=torch.float32) * right.to(dtype=torch.float32)).sum()


def _fp32_cosine(
    left: torch.Tensor,
    right: torch.Tensor,
    *,
    epsilon: float,
) -> torch.Tensor:
    left_norm = _fp32_dot(left, left).clamp_min(0.0).sqrt()
    right_norm = _fp32_dot(right, right).clamp_min(0.0).sqrt()
    denominator = left_norm * right_norm
    if bool((denominator <= epsilon).item()):
        return torch.zeros((), dtype=torch.float32, device=left.device)
    return _fp32_dot(left, right) / denominator


def _flat_zero(parameters: tuple[torch.Tensor, ...]) -> torch.Tensor:
    return torch.zeros(
        sum(parameter.numel() for parameter in parameters),
        dtype=torch.float32,
        device=parameters[0].device,
    )


def _unflatten_gradient(
    flat: torch.Tensor,
    parameters: tuple[torch.Tensor, ...],
) -> tuple[torch.Tensor, ...]:
    result: list[torch.Tensor] = []
    offset = 0
    for parameter in parameters:
        next_offset = offset + parameter.numel()
        result.append(flat[offset:next_offset].reshape(parameter.shape))
        offset = next_offset
    if offset != flat.numel():
        raise ValueError("Flat gradient size does not match shared parameters")
    return tuple(result)


__all__ = [
    "BalancedLossResult",
    "GradientDiagnostics",
    "GradNormProposal",
    "LossScaleEMA",
    "ObjectiveLossAccounting",
    "PCGradResult",
    "TURBOTRAIN_TWO_GROUP_PAPER_BASELINE_POLICY_ID",
    "TurboTrainPhase",
    "TurboTrainTwoGroupPaperBaseline",
    "TurboTrainTwoGroupResult",
    "ema_normalized_loss",
    "fixed_normalized_loss",
    "gradient_diagnostics",
    "gradnorm_reweight_proposal",
    "pcgrad_shared_gradients",
    "turbotrain_two_group_shared_gradients",
]
