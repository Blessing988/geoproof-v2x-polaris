"""Exact objective reduction for data-parallel GeoProof training.

Each Milestone 2D objective already exports one scalar ``numerator`` that is
the sum of its frozen, already-normalized top-level units and one scalar
``denominator`` that counts those units.  Distributed training must reduce
those exported scalars as atomic values.  It must never reopen an objective
and combine its internal term denominators differently.

PyTorch DistributedDataParallel (DDP) averages parameter gradients.  For
world size ``W``, rank-local numerator ``N_r``, and global denominator ``D``,
the differentiable rank-local proxy therefore has to be ``W * N_r / D``.
The average of those gradients is exactly the gradient of
``sum_r(N_r) / sum_r(D_r)``.  A straight-through value correction makes every
rank expose the same global scalar value without changing that gradient.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from contextvars import ContextVar
from dataclasses import dataclass, fields, is_dataclass
import hashlib
import json
import math
import time

import torch
import torch.distributed as dist
from torch import nn

from geoproof.exceptions import ContractValidationError
from geoproof.task_heads.types import BatchRootType, TaskSupervision
from geoproof.training.types import (
    LossDisposition,
    ObjectiveResult,
    TrainingStepResult,
)
from geoproof.world_ledger.snapshot import (
    serialize_world_ledger_snapshot,
    world_ledger_snapshot_sha256,
)
from geoproof.world_ledger.types import (
    WORLD_LEDGER_INTERFACE_VERSION,
    WorldLedgerBatchState,
)


# Collective order is pinned independently of mapping insertion order.  This
# is the complete Objective Registry v0.1.0 surface; accepting a subset would
# let ranks enter different collective sequences when supervision is absent.
FOUNDATION_OBJECTIVE_IDS = (
    "conflict_preservation",
    "cross_agent_world_consistency",
    "cross_modal_local_consistency",
    "evidence_strength_learning",
    "evidence_support_consistency",
    "full_partial_world_consistency",
    "learned_uncertainty_nll",
    "masked_evidence_reconstruction",
    "semantic_classification",
    "temporal_world_prediction",
    "tracking_persistence",
    "trajectory_forecasting",
    "world_detection",
    "world_state_denoising",
)
PREDICTION_TENSOR_DIGEST_SCHEME = (
    "sorted_output_name_dtype_shape_full_raw_tensor_bytes_sha256_v1"
)


@dataclass(frozen=True, slots=True)
class DetachedForwardCollectiveAccounting:
    """One labeled non-DDP forward collective and its transport payload."""

    collective_id: str
    reduction: str
    dtype: str
    element_count: int
    payload_bytes_per_rank: int
    world_size: int
    executed: bool
    host_blocking_seconds: float

    def __post_init__(self) -> None:
        if not self.collective_id or self.reduction != "sum":
            raise ContractValidationError("Forward collective identity is invalid")
        if (
            self.element_count < 0
            or self.payload_bytes_per_rank < 0
            or self.world_size <= 0
            or self.executed != (self.world_size > 1)
            or not math.isfinite(self.host_blocking_seconds)
            or self.host_blocking_seconds < 0.0
        ):
            raise ContractValidationError("Forward collective accounting is invalid")


_FORWARD_COLLECTIVE_RECORDER: ContextVar[
    list[DetachedForwardCollectiveAccounting] | None
] = ContextVar("geoproof_forward_collective_recorder", default=None)


def build_empty_local_objective_results(
    connected_zero: torch.Tensor,
) -> Mapping[str, ObjectiveResult]:
    """Build the exact all-fourteen inactive surface for an empty local rank.

    This pure helper is also used by excluded post-optimizer diagnostics that
    call :func:`reduce_objective_results` directly instead of passing through
    DDP.  The caller controls which reviewed diagnostic parameters, if any,
    are connected through the zero.
    """

    zero = _scalar(connected_zero, label="Empty-rank connected zero")
    if (
        not zero.requires_grad
        or float(zero.detach().to(torch.float32).item()) != 0.0
    ):
        raise ContractValidationError(
            "Empty-rank objective anchor must be a differentiably connected zero"
        )
    zero = zero.to(torch.float32)
    denominator = torch.zeros((), dtype=torch.float32, device=zero.device)
    return {
        objective_id: ObjectiveResult(
            objective_id=objective_id,
            numerator=zero,
            denominator=denominator,
            normalized_loss=zero * 0.0,
            valid_count=0,
            disposition=LossDisposition.INPUT_TYPE_UNAVAILABLE,
            consumed_uids=(),
        )
        for objective_id in FOUNDATION_OBJECTIVE_IDS
    }


@dataclass(frozen=True, slots=True)
class DistributedObjectiveResult:
    """Global scalar accounting plus the rank-local provenance record.

    ``normalized_loss`` has the same global value on every rank and carries
    the correctly scaled local autograd path.  ``numerator`` and
    ``denominator`` are detached global accounting scalars.  Consumed target
    UIDs remain in ``local_result`` deliberately; gathering identity strings
    is not part of the optimizer collective or its mathematical result.
    """

    objective_id: str
    numerator: torch.Tensor
    denominator: torch.Tensor
    normalized_loss: torch.Tensor
    valid_count: int
    globally_active: bool
    local_result: ObjectiveResult


@dataclass(frozen=True, slots=True)
class DistributedLossResult:
    """Globally normalized objective losses for one synchronized DDP step."""

    rank: int
    world_size: int
    root_type: BatchRootType
    objectives: Mapping[str, DistributedObjectiveResult]
    weighted_losses: Mapping[str, torch.Tensor]
    total_loss: torch.Tensor


@dataclass(frozen=True, slots=True)
class DistributedGradientDiagnostics:
    """Post-backward gradient presence/finite evidence across every rank."""

    rank: int
    world_size: int
    gradient_present_rank_count: Mapping[str, int]
    nonfinite_gradient_rank_count: Mapping[str, int]
    globally_unused_parameters: tuple[str, ...]
    partially_present_parameters: tuple[str, ...]
    nonfinite_parameters: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class DetachedObjectiveAccounting:
    """Tensor-free global/local accounting safe to retain after DDP forward."""

    objective_id: str
    global_numerator: float
    global_denominator: float
    global_normalized_loss: float
    global_valid_count: int
    globally_active: bool
    weighted_loss: float
    local_numerator: float
    local_denominator: float
    local_valid_count: int
    local_disposition: str
    local_consumed_uids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class DetachedPredictionTensorSummary:
    """Stable identity and finite check for one detached prediction tensor."""

    output_name: str
    dtype: str
    shape: tuple[int, ...]
    element_count: int
    finite: bool
    raw_tensor_sha256: str


@dataclass(frozen=True, slots=True)
class DetachedPredictionSummary:
    """Canonical aggregate of every tensor in the prediction output."""

    digest_scheme: str
    aggregate_sha256: str
    tensors: tuple[DetachedPredictionTensorSummary, ...]


@dataclass(frozen=True, slots=True)
class DetachedDistributedAccounting:
    """Tensor-free accounting for the most recent distributed forward."""

    rank: int
    world_size: int
    root_type: str
    total_loss: float
    world_snapshot_sha256: str | None
    world_snapshot_size_bytes: int | None
    prediction_summary: DetachedPredictionSummary | None
    objectives: Mapping[str, DetachedObjectiveAccounting]
    local_rank_empty: bool = False
    forward_collectives: tuple[DetachedForwardCollectiveAccounting, ...] = ()


@dataclass(frozen=True, slots=True)
class EmptyLocalRankForward:
    """Typed proof that this synchronized component occurrence has no local row.

    The component/global occurrence fields are provenance only.  They do not
    select science, supervision, or an inference path; root synchronization
    and the objective collectives remain identical to a non-empty forward.
    """

    component_id: str
    root_type: BatchRootType
    global_step: int
    local_batch_index: int

    def __post_init__(self) -> None:
        if (
            not isinstance(self.component_id, str)
            or not self.component_id
            or self.component_id != self.component_id.strip()
        ):
            raise ContractValidationError("Empty-rank component identity is incomplete")
        if not isinstance(self.root_type, BatchRootType):
            raise ContractValidationError("Empty-rank root family is not typed")
        for value, label in (
            (self.global_step, "global step"),
            (self.local_batch_index, "local batch index"),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ContractValidationError(
                    f"Empty-rank {label} must be a nonnegative integer"
                )


@dataclass(frozen=True, slots=True)
class CanonicalMicrobatchForward:
    """One sample-local forward used for partition-invariant accumulation."""

    args: tuple[object, ...]
    kwargs: Mapping[str, object]

    def __post_init__(self) -> None:
        if not isinstance(self.args, tuple) or not isinstance(self.kwargs, Mapping):
            raise ContractValidationError(
                "Canonical microbatch arguments must be a tuple and mapping"
            )
        if any(
            key in self.kwargs
            for key in (
                "empty_local_rank",
                "canonical_microbatches",
                "sequential_canonical_microbatches",
            )
        ):
            raise ContractValidationError(
                "Canonical microbatch forwards cannot be nested or empty-rank calls"
            )


@dataclass(frozen=True, slots=True)
class SequentialCanonicalMicrobatchForward:
    """Ordered sample-local forwards with a detached recurrence transition.

    The transition receives the completed preceding model step and the next
    immutable call template.  It must return the next call after publishing
    the preceding World-Ledger state into the caller-owned persistence cache
    and binding that exact detached state as the next call's prior.  Objective
    numerators and denominators remain live and are merged before the one DDP
    reduction and optimizer boundary.
    """

    microbatches: tuple[CanonicalMicrobatchForward, ...]
    transition: Callable[
        [int, TrainingStepResult, CanonicalMicrobatchForward],
        CanonicalMicrobatchForward,
    ]

    def __post_init__(self) -> None:
        if (
            not isinstance(self.microbatches, tuple)
            or len(self.microbatches) < 2
            or any(
                not isinstance(value, CanonicalMicrobatchForward)
                for value in self.microbatches
            )
            or not callable(self.transition)
        ):
            raise ContractValidationError(
                "Sequential canonical microbatches require two or more typed calls "
                "and one transition"
            )


def empty_local_rank_world_state() -> WorldLedgerBatchState:
    """Return the canonical state for a rank with no sample this occurrence."""

    return WorldLedgerBatchState(
        interface_version=WORLD_LEDGER_INTERFACE_VERSION,
        states=(),
    )


class DistributedObjectiveModel(nn.Module):
    """Training-only adapter whose DDP output is exactly the objective graph.

    ``GeoProofFoundationModel`` deliberately returns rich prediction and world
    state for local accounting.  Passing that whole dataclass through DDP with
    ``find_unused_parameters=True`` would make DDP traverse tensors that are not
    necessarily ancestors of the selected loss.  This adapter stores the rich
    accounting as tensor-free Python values, but returns only the single global
    total-loss tensor.  DDP therefore discovers unused parameters from exactly
    the graph that will be differentiated.  No live prediction, world-state,
    or objective graph is retained on the adapter.
    """

    def __init__(
        self,
        model: nn.Module,
        objective_weights: Mapping[str, float],
        *,
        process_group: dist.ProcessGroup | None = None,
    ) -> None:
        super().__init__()
        if not isinstance(model, nn.Module):
            raise ContractValidationError(
                "Distributed objective adapter requires a torch module"
            )
        if set(objective_weights) != set(FOUNDATION_OBJECTIVE_IDS):
            raise ContractValidationError(
                "Distributed objective adapter requires all fourteen weights"
            )
        self.model = model
        self.objective_weights = {
            objective_id: float(objective_weights[objective_id])
            for objective_id in FOUNDATION_OBJECTIVE_IDS
        }
        self.process_group = process_group
        self._last_accounting: DetachedDistributedAccounting | None = None
        self._last_world_snapshot_bytes: bytes | None = None
        self._last_dynamic_evidence_count: int | None = None
        self._last_training_forensics: tuple[Mapping[str, object], ...] = ()
        self._last_active_graph_parameter_rank_counts: Mapping[str, int] = {}
        self._has_active_graph_parameter_accounting = False

    @staticmethod
    def _reachable_parameter_ids(tensors: tuple[torch.Tensor, ...]) -> set[int]:
        """Find leaf parameters reachable from the exact local objective graph."""

        stack = [tensor.grad_fn for tensor in tensors if tensor.grad_fn is not None]
        # Retain the node wrappers themselves.  Tracking only ``id(node)`` lets
        # a popped wrapper be freed and its Python object ID reused by a later
        # wrapper, which can silently skip an unrelated autograd branch.
        visited: set[object] = set()
        parameter_ids: set[int] = set()
        while stack:
            node = stack.pop()
            if node is None or node in visited:
                continue
            visited.add(node)
            variable = getattr(node, "variable", None)
            if isinstance(variable, nn.Parameter):
                parameter_ids.add(id(variable))
            stack.extend(
                child
                for child, _ in getattr(node, "next_functions", ())
                if child is not None
            )
        return parameter_ids

    def _synchronized_active_parameter_zero(
        self, local_objective_tensors: tuple[torch.Tensor, ...]
    ) -> torch.Tensor:
        """Connect only the all-rank union of objective-active parameters.

        An empty rank has no local objective graph.  DDP still needs a zero
        autograd path to parameters used by a peer so its replica receives the
        averaged gradient/update.  Conversely, connecting globally-unused
        parameters would fabricate gradients and permit optimizer weight decay.
        This one deterministic usage collective resolves that exact union.
        """

        named = tuple(
            (name, parameter)
            for name, parameter in self.model.named_parameters()
            if parameter.requires_grad
        )
        if not named:
            raise ContractValidationError(
                "Distributed objective adapter requires trainable parameters"
            )
        devices = {parameter.device for _, parameter in named}
        if len(devices) != 1:
            raise ContractValidationError(
                "Distributed objective parameters must share one device"
            )
        device = next(iter(devices))
        local_ids = self._reachable_parameter_ids(local_objective_tensors)
        local_usage = torch.tensor(
            [int(id(parameter) in local_ids) for _, parameter in named],
            dtype=torch.int64,
            device=device,
        )
        _, world_size = _distributed_identity(self.process_group)
        global_usage = local_usage.clone()
        _all_reduce_sum(
            global_usage,
            world_size=world_size,
            process_group=self.process_group,
            collective_id="objective_active_parameter_usage_union",
        )
        counts = {
            name: int(global_usage[index].item())
            for index, (name, _) in enumerate(named)
        }
        self._last_active_graph_parameter_rank_counts = counts
        self._has_active_graph_parameter_accounting = True

        # The ephemeral adapter-only leaf keeps an all-inactive graph
        # differentiable but cannot enter an optimizer or checkpoint.
        anchor = torch.zeros(
            (), dtype=torch.float32, device=device, requires_grad=True
        )
        for index, (_, parameter) in enumerate(named):
            if int(global_usage[index].item()) <= 0:
                continue
            term = (
                parameter.reshape(-1)[0]
                if parameter.numel() > 0
                else parameter.sum()
            )
            anchor = anchor + term.to(torch.float32) * 0.0
        return anchor

    @staticmethod
    def _supervision(
        args: tuple[object, ...], kwargs: Mapping[str, object]
    ) -> TaskSupervision:
        value = kwargs.get("supervision")
        if value is None and len(args) >= 3:
            value = args[2]
        if not isinstance(value, TaskSupervision):
            raise ContractValidationError(
                "Distributed objective adapter requires typed TaskSupervision"
            )
        return value

    @staticmethod
    def _merge_local_objective_results(
        steps: tuple[TrainingStepResult, ...],
    ) -> Mapping[str, ObjectiveResult]:
        return merge_local_objective_results(steps)

    @staticmethod
    def _merge_world_states(
        steps: tuple[TrainingStepResult, ...],
    ) -> WorldLedgerBatchState:
        if len(steps) == 1:
            return steps[0].full_world
        versions = {step.full_world.interface_version for step in steps}
        states = tuple(
            state for step in steps for state in step.full_world.states
        )
        if len(versions) != 1 or not states or len(
            {state.sequence_uid for state in states}
        ) != len(states):
            raise ContractValidationError(
                "Canonical microbatch world states are incomplete or duplicate"
            )
        return WorldLedgerBatchState(interface_version=versions.pop(), states=states)

    @staticmethod
    def _merge_predictions(steps: tuple[TrainingStepResult, ...]) -> object:
        if len(steps) == 1:
            return steps[0].predictions
        predictions = tuple(step.predictions for step in steps)
        if all(isinstance(value, torch.Tensor) for value in predictions):
            tensors = tuple(value for value in predictions if isinstance(value, torch.Tensor))
            return (
                torch.stack(tensors)
                if tensors[0].ndim == 0
                else torch.cat(tensors, dim=0)
            )
        from geoproof.task_heads.heads import WorldStateTaskHeads

        try:
            return WorldStateTaskHeads._concatenate_sample_outputs(
                predictions  # type: ignore[arg-type]
            )
        except (AttributeError, TypeError) as error:
            raise ContractValidationError(
                "Canonical microbatch prediction outputs cannot be concatenated"
            ) from error

    def _canonical_microbatch_gradient_proxy(
        self,
        steps: tuple[TrainingStepResult, ...],
        reduced: DistributedLossResult,
    ) -> torch.Tensor:
        """Mirror virtual one-sample DDP ranks before the outer DDP average."""

        microbatch_count = len(steps)
        virtual_world_size = reduced.world_size * microbatch_count
        first_numerator = steps[0].objective_results[
            FOUNDATION_OBJECTIVE_IDS[0]
        ].numerator
        weight_tensor = torch.tensor(
            [self.objective_weights[key] for key in FOUNDATION_OBJECTIVE_IDS],
            dtype=torch.float32,
            device=first_numerator.device,
        )
        local_totals: list[torch.Tensor] = []
        for step in steps:
            local_numerators = tuple(
                step.objective_results[objective_id]
                .numerator.reshape(())
                .to(torch.float32)
                for objective_id in FOUNDATION_OBJECTIVE_IDS
            )
            local_total = torch.stack(local_numerators).sum() * 0.0
            for index, objective_id in enumerate(FOUNDATION_OBJECTIVE_IDS):
                global_objective = reduced.objectives[objective_id]
                if global_objective.globally_active:
                    normalized = (
                        local_numerators[index]
                        * float(virtual_world_size)
                        / global_objective.denominator
                    )
                else:
                    normalized = local_numerators[index] * 0.0
                local_total = local_total + normalized * weight_tensor[index]
            local_totals.append(local_total)
        proxy = torch.stack(local_totals).sum() / float(microbatch_count)
        return proxy + (reduced.total_loss.detach() - proxy.detach())

    def _forward_steps(
        self,
        steps: tuple[TrainingStepResult, ...],
        supervisions: tuple[TaskSupervision, ...],
        *,
        final_world_only: bool = False,
    ) -> torch.Tensor:
        if not steps or len(steps) != len(supervisions):
            raise ContractValidationError(
                "Canonical distributed forward has inconsistent step cardinality"
            )
        root_types = {supervision.root_type for supervision in supervisions}
        if len(root_types) != 1:
            raise ContractValidationError(
                "Canonical microbatches disagree on root family"
            )
        if len(steps) > 1:
            sample_uids = tuple(
                supervision.sample_uids[0]
                for supervision in supervisions
                if len(supervision.sample_uids) == 1
            )
            if len(sample_uids) != len(supervisions) or len(set(sample_uids)) != len(
                sample_uids
            ):
                raise ContractValidationError(
                    "Canonical microbatches require one unique sample per forward"
                )
        results = (
            steps[0].objective_results
            if len(steps) == 1
            else self._merge_local_objective_results(steps)
        )
        collective_events: list[DetachedForwardCollectiveAccounting] = []
        token = _FORWARD_COLLECTIVE_RECORDER.set(collective_events)
        try:
            synchronized_parameter_zero = self._synchronized_active_parameter_zero(
                tuple(
                    results[objective_id].numerator
                    for objective_id in FOUNDATION_OBJECTIVE_IDS
                )
            )
            reduced = reduce_objective_results(
                results,
                self.objective_weights,
                root_type=next(iter(root_types)),
                process_group=self.process_group,
            )
        finally:
            _FORWARD_COLLECTIVE_RECORDER.reset(token)
        world = steps[-1].full_world if final_world_only else self._merge_world_states(steps)
        predictions = self._merge_predictions(steps)
        snapshot = serialize_world_ledger_snapshot(world)
        prediction_summary = summarize_prediction_tensors(predictions)
        self._last_world_snapshot_bytes = snapshot
        dynamic_evidence_counts = tuple(
            step.dynamic_evidence_count for step in steps
        )
        if any(
            isinstance(value, bool) or not isinstance(value, int) or value < 0
            for value in dynamic_evidence_counts
        ):
            raise ContractValidationError(
                "Canonical distributed forward has invalid dynamic-evidence counts"
            )
        self._last_dynamic_evidence_count = sum(dynamic_evidence_counts)
        forensic_values = tuple(step.training_forensics for step in steps)
        if any(value is not None for value in forensic_values) and not all(
            isinstance(value, Mapping) for value in forensic_values
        ):
            raise ContractValidationError(
                "Canonical microbatch training-forensics presence differs"
            )
        self._last_training_forensics = tuple(
            dict(value)
            for value in forensic_values
            if isinstance(value, Mapping)
        )
        self._last_accounting = detach_distributed_accounting(
            reduced,
            world_snapshot_sha256=world_ledger_snapshot_sha256(snapshot),
            world_snapshot_size_bytes=len(snapshot),
            prediction_summary=prediction_summary,
            local_rank_empty=False,
            forward_collectives=tuple(collective_events),
        )
        loss = (
            reduced.total_loss
            if len(steps) == 1
            else self._canonical_microbatch_gradient_proxy(steps, reduced)
        )
        return loss + synchronized_parameter_zero

    def forward(self, *args: object, **kwargs: object) -> torch.Tensor:
        empty_local_rank = kwargs.pop("empty_local_rank", None)
        canonical_microbatches = kwargs.pop("canonical_microbatches", None)
        sequential_microbatches = kwargs.pop(
            "sequential_canonical_microbatches", None
        )
        if sequential_microbatches is not None:
            if (
                args
                or kwargs
                or empty_local_rank is not None
                or canonical_microbatches is not None
                or not isinstance(
                    sequential_microbatches,
                    SequentialCanonicalMicrobatchForward,
                )
            ):
                raise ContractValidationError(
                    "Sequential canonical forward accepts only one typed plan"
                )
            calls = sequential_microbatches.microbatches
            steps: list[TrainingStepResult] = []
            supervisions: list[TaskSupervision] = []
            for index, template in enumerate(calls):
                call = (
                    template
                    if index == 0
                    else sequential_microbatches.transition(
                        index, steps[-1], template
                    )
                )
                if not isinstance(call, CanonicalMicrobatchForward):
                    raise ContractValidationError(
                        "Sequential canonical transition returned an invalid call"
                    )
                supervision = self._supervision(call.args, call.kwargs)
                step = self.model(*call.args, **dict(call.kwargs))
                if not isinstance(step, TrainingStepResult):
                    raise ContractValidationError(
                        "Sequential canonical model must return TrainingStepResult"
                    )
                supervisions.append(supervision)
                steps.append(step)
            return self._forward_steps(
                tuple(steps),
                tuple(supervisions),
                final_world_only=True,
            )
        if canonical_microbatches is not None:
            if args or kwargs or empty_local_rank is not None or not isinstance(
                canonical_microbatches, tuple
            ) or len(canonical_microbatches) < 2 or any(
                not isinstance(value, CanonicalMicrobatchForward)
                for value in canonical_microbatches
            ):
                raise ContractValidationError(
                    "Canonical microbatch forward accepts only two or more typed calls"
                )
            microbatches = tuple(
                value
                for value in canonical_microbatches
                if isinstance(value, CanonicalMicrobatchForward)
            )
            supervisions = tuple(
                self._supervision(value.args, value.kwargs) for value in microbatches
            )
            steps = tuple(
                self.model(*value.args, **dict(value.kwargs))
                for value in microbatches
            )
            if any(not isinstance(step, TrainingStepResult) for step in steps):
                raise ContractValidationError(
                    "Canonical microbatch model must return TrainingStepResult"
                )
            return self._forward_steps(steps, supervisions)
        if empty_local_rank is not None:
            if args or kwargs or not isinstance(empty_local_rank, EmptyLocalRankForward):
                raise ContractValidationError(
                    "Empty-rank forward accepts only one typed empty-rank proof"
                )
            return self._forward_empty_local_rank(empty_local_rank)
        supervision = self._supervision(args, kwargs)
        step = self.model(*args, **kwargs)
        if not isinstance(step, TrainingStepResult):
            raise ContractValidationError(
                "Distributed objective adapter model must return TrainingStepResult"
            )
        return self._forward_steps((step,), (supervision,))

    def _forward_empty_local_rank(
        self, empty: EmptyLocalRankForward
    ) -> torch.Tensor:
        collective_events: list[DetachedForwardCollectiveAccounting] = []
        token = _FORWARD_COLLECTIVE_RECORDER.set(collective_events)
        try:
            connected_zero = self._synchronized_active_parameter_zero(())
            results = build_empty_local_objective_results(connected_zero)
            reduced = reduce_objective_results(
                results,
                self.objective_weights,
                root_type=empty.root_type,
                process_group=self.process_group,
            )
        finally:
            _FORWARD_COLLECTIVE_RECORDER.reset(token)
        snapshot = serialize_world_ledger_snapshot(empty_local_rank_world_state())
        self._last_world_snapshot_bytes = snapshot
        self._last_dynamic_evidence_count = 0
        self._last_training_forensics = ()
        self._last_accounting = detach_distributed_accounting(
            reduced,
            world_snapshot_sha256=world_ledger_snapshot_sha256(snapshot),
            world_snapshot_size_bytes=len(snapshot),
            prediction_summary=None,
            local_rank_empty=True,
            forward_collectives=tuple(collective_events),
        )
        return reduced.total_loss

    @property
    def last_active_graph_parameter_rank_counts(self) -> Mapping[str, int]:
        if not self._has_active_graph_parameter_accounting:
            raise ContractValidationError(
                "Distributed objective adapter has no active-graph accounting"
            )
        return dict(self._last_active_graph_parameter_rank_counts)

    @property
    def last_accounting(self) -> DetachedDistributedAccounting:
        if self._last_accounting is None:
            raise ContractValidationError(
                "Distributed objective adapter has not completed a forward step"
            )
        return self._last_accounting

    @property
    def last_world_snapshot_bytes(self) -> bytes:
        if self._last_world_snapshot_bytes is None:
            raise ContractValidationError(
                "Distributed objective adapter has no retained world snapshot"
            )
        return self._last_world_snapshot_bytes

    @property
    def last_dynamic_evidence_count(self) -> int:
        if self._last_dynamic_evidence_count is None:
            raise ContractValidationError(
                "Distributed objective adapter has no dynamic-evidence accounting"
            )
        return self._last_dynamic_evidence_count

    def consume_world_snapshot_bytes(self) -> bytes:
        """Return and clear the immutable snapshot used for recurrence/checkpoint."""

        payload = self.last_world_snapshot_bytes
        self._last_world_snapshot_bytes = None
        return payload

    def consume_training_forensics(self) -> tuple[Mapping[str, object], ...]:
        """Return and clear detached diagnostics for the most recent forward."""

        payload = tuple(dict(value) for value in self._last_training_forensics)
        self._last_training_forensics = ()
        return payload


def objective_ddp_kwargs() -> dict[str, bool]:
    """Return the mandatory DDP graph policy for the objective surface.

    Root families are synchronized, but native supervision and therefore
    objective-specific parameter use may still vary by rank.  DDP must discover
    those unused paths instead of assuming one static fully-used graph.
    """

    return {"find_unused_parameters": True, "static_graph": False}


def _distributed_identity(
    process_group: dist.ProcessGroup | None,
) -> tuple[int, int]:
    if not dist.is_available() or not dist.is_initialized():
        if process_group is not None:
            raise ContractValidationError(
                "A process group was supplied before torch.distributed initialization"
            )
        return 0, 1
    return dist.get_rank(group=process_group), dist.get_world_size(group=process_group)


def _all_reduce_sum(
    tensor: torch.Tensor,
    *,
    world_size: int,
    process_group: dist.ProcessGroup | None,
    collective_id: str,
) -> torch.Tensor:
    recorder = _FORWARD_COLLECTIVE_RECORDER.get()
    started = time.perf_counter() if recorder is not None else 0.0
    if world_size > 1:
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM, group=process_group)
    if recorder is not None:
        recorder.append(
            DetachedForwardCollectiveAccounting(
                collective_id=collective_id,
                reduction="sum",
                dtype=str(tensor.dtype),
                element_count=tensor.numel(),
                payload_bytes_per_rank=tensor.numel() * tensor.element_size(),
                world_size=world_size,
                executed=world_size > 1,
                host_blocking_seconds=time.perf_counter() - started,
            )
        )
    return tensor


def synchronize_root_family(
    root_type: BatchRootType,
    *,
    device: torch.device,
    process_group: dist.ProcessGroup | None = None,
) -> tuple[int, int]:
    """Fail closed unless every rank selected the same typed root family."""

    if not isinstance(root_type, BatchRootType):
        raise ContractValidationError("Distributed root family must be typed")
    rank, world_size = _distributed_identity(process_group)
    code = {
        BatchRootType.COOPERATIVE_PHYSICAL: 0,
        BatchRootType.TRAJECTORY_NATIVE: 1,
    }[root_type]
    observed_sum = torch.tensor(code, dtype=torch.int64, device=device)
    _all_reduce_sum(
        observed_sum,
        world_size=world_size,
        process_group=process_group,
        collective_id="root_family_consensus",
    )
    if int(observed_sum.item()) != code * world_size:
        raise ContractValidationError(
            "DDP ranks selected different physical/trajectory root families"
        )
    return rank, world_size


def _scalar(value: torch.Tensor, *, label: str) -> torch.Tensor:
    if not isinstance(value, torch.Tensor) or value.numel() != 1:
        raise ContractValidationError(f"{label} must be one scalar tensor")
    if not value.is_floating_point():
        raise ContractValidationError(f"{label} must be floating point")
    scalar = value.reshape(())
    if not bool(torch.isfinite(scalar.detach()).item()):
        raise ContractValidationError(f"{label} must be finite")
    return scalar


def _global_forward_local_gradient(
    local_proxy: torch.Tensor, global_value: torch.Tensor
) -> torch.Tensor:
    """Publish the exact global forward scalar with the rank-local gradient.

    The subtraction is deliberately evaluated before adding ``global_value``.
    ``local_proxy - local_proxy.detach()`` is bit-exact zero in the forward
    pass while retaining the local proxy's autograd path.  The algebraically
    equivalent ``local_proxy + (global_value - local_proxy.detach())`` can
    suffer rank-dependent FP32 cancellation and therefore is not acceptable
    as globally replicated accounting evidence.
    """

    return (local_proxy - local_proxy.detach()) + global_value


def _validate_local_result(
    objective_id: str,
    result: ObjectiveResult,
    *,
    device: torch.device | None,
) -> torch.device:
    if not isinstance(result, ObjectiveResult) or result.objective_id != objective_id:
        raise ContractValidationError(
            f"Distributed objective record {objective_id!r} changed identity"
        )
    numerator = _scalar(result.numerator, label=f"{objective_id}:numerator")
    denominator = _scalar(result.denominator, label=f"{objective_id}:denominator")
    normalized = _scalar(
        result.normalized_loss, label=f"{objective_id}:normalized_loss"
    )
    if numerator.device != denominator.device or numerator.device != normalized.device:
        raise ContractValidationError(
            "Distributed objective scalars must share one native device"
        )
    if device is not None and numerator.device != device:
        raise ContractValidationError(
            "All distributed objective records must share one native device"
        )
    if denominator.requires_grad:
        raise ContractValidationError(
            "Objective denominator must be detached count accounting"
        )
    denominator_value = float(denominator.detach().to(torch.float32).item())
    if denominator_value < 0.0:
        raise ContractValidationError("Objective denominator cannot be negative")
    expected = (
        numerator.detach().to(torch.float32) / denominator.detach().to(torch.float32)
        if denominator_value > 0.0
        else numerator.detach().to(torch.float32) * 0.0
    )
    if not bool(
        torch.isclose(
            normalized.detach().to(torch.float32),
            expected,
            rtol=1.0e-5,
            atol=1.0e-7,
        ).item()
    ):
        raise ContractValidationError(
            f"{objective_id!r} normalized loss is not its exported numerator/denominator"
        )
    active = denominator_value > 0.0
    if active != (result.disposition is LossDisposition.ACTIVE):
        raise ContractValidationError(
            f"{objective_id!r} disposition disagrees with its denominator"
        )
    if (
        result.valid_count < 0
        or (active and result.valid_count <= 0)
        or (not active and result.valid_count != 0)
    ):
        raise ContractValidationError(
            f"{objective_id!r} valid-count accounting is inconsistent"
        )
    if not active and float(numerator.detach().to(torch.float32).item()) != 0.0:
        raise ContractValidationError(
            f"Inactive objective {objective_id!r} must export a connected-zero numerator"
        )
    return numerator.device


def merge_local_objective_results(
    steps: tuple[TrainingStepResult, ...],
) -> Mapping[str, ObjectiveResult]:
    """Merge exact local objective ratios across canonical microbatches."""

    if not steps or any(
        set(step.objective_results) != set(FOUNDATION_OBJECTIVE_IDS)
        for step in steps
    ):
        raise ContractValidationError(
            "Canonical microbatches require all fourteen objective results"
        )
    device: torch.device | None = None
    for step in steps:
        for objective_id in FOUNDATION_OBJECTIVE_IDS:
            device = _validate_local_result(
                objective_id,
                step.objective_results[objective_id],
                device=device,
            )
    merged: dict[str, ObjectiveResult] = {}
    for objective_id in FOUNDATION_OBJECTIVE_IDS:
        values = tuple(step.objective_results[objective_id] for step in steps)
        numerator = values[0].numerator.reshape(()).to(torch.float32)
        denominator = values[0].denominator.reshape(()).to(torch.float32)
        for value in values[1:]:
            numerator = numerator + value.numerator.reshape(()).to(torch.float32)
            denominator = denominator + value.denominator.reshape(()).to(
                torch.float32
            )
        active = bool((denominator.detach() > 0.0).item())
        valid_count = sum(value.valid_count for value in values)
        if active:
            disposition = LossDisposition.ACTIVE
            if valid_count <= 0:
                raise ContractValidationError(
                    "Active canonical microbatch objective lacks valid targets"
                )
            normalized = numerator / denominator.clamp_min(1.0)
        else:
            if valid_count != 0 or any(
                value.disposition is LossDisposition.ACTIVE for value in values
            ):
                raise ContractValidationError(
                    "Inactive canonical microbatch objective accounting differs"
                )
            dispositions = {value.disposition for value in values}
            if len(dispositions) != 1:
                raise ContractValidationError(
                    "Inactive canonical microbatches disagree on disposition"
                )
            disposition = next(iter(dispositions))
            normalized = numerator * 0.0
        merged[objective_id] = ObjectiveResult(
            objective_id=objective_id,
            numerator=numerator,
            denominator=denominator,
            normalized_loss=normalized,
            valid_count=valid_count,
            disposition=disposition,
            consumed_uids=tuple(
                sorted(
                    uid
                    for value in values
                    for uid in value.consumed_uids
                )
            ),
        )
    return merged


def reduce_objective_results(
    results: Mapping[str, ObjectiveResult],
    objective_weights: Mapping[str, float],
    *,
    root_type: BatchRootType,
    process_group: dist.ProcessGroup | None = None,
) -> DistributedLossResult:
    """Reduce all fourteen exported objective ratios for a DDP optimizer step.

    Only the exported top-level numerator and denominator of each objective are
    reduced.  Internal component-term means remain frozen inside the objective
    implementation that produced the :class:`ObjectiveResult`.
    """

    expected_ids = set(FOUNDATION_OBJECTIVE_IDS)
    if set(results) != expected_ids or set(objective_weights) != expected_ids:
        raise ContractValidationError(
            "Distributed reduction requires exactly all fourteen objective IDs and weights"
        )

    device: torch.device | None = None
    weights: dict[str, float] = {}
    for objective_id in FOUNDATION_OBJECTIVE_IDS:
        device = _validate_local_result(
            objective_id,
            results[objective_id],
            device=device,
        )
        weight = objective_weights[objective_id]
        if isinstance(weight, bool) or not isinstance(weight, (int, float)):
            raise ContractValidationError("Distributed objective weight is not numeric")
        weight_value = float(weight)
        if weight_value < 0.0 or not math.isfinite(weight_value):
            raise ContractValidationError(
                "Distributed objective weights must be finite and nonnegative"
            )
        weights[objective_id] = weight_value
    assert device is not None  # the exact fourteen-objective check makes this total

    rank, world_size = synchronize_root_family(
        root_type,
        device=device,
        process_group=process_group,
    )

    local_numerators = tuple(
        results[objective_id].numerator.reshape(()).to(torch.float32)
        for objective_id in FOUNDATION_OBJECTIVE_IDS
    )
    local_denominators = tuple(
        results[objective_id].denominator.reshape(()).to(torch.float32)
        for objective_id in FOUNDATION_OBJECTIVE_IDS
    )
    # One deterministic floating-point collective and one integer collective
    # cover all objectives; no mapping iteration order reaches the backend.
    local_weight_tensor = torch.tensor(
        [weights[objective_id] for objective_id in FOUNDATION_OBJECTIVE_IDS],
        dtype=torch.float32,
        device=device,
    )
    global_statistics = torch.stack(
        tuple(value.detach().clone() for value in local_numerators)
        + tuple(value.detach().clone() for value in local_denominators)
    )
    _all_reduce_sum(
        global_statistics,
        world_size=world_size,
        process_group=process_group,
        collective_id="objective_numerator_denominator_sum",
    )
    local_valid_counts = torch.tensor(
        [
            results[objective_id].valid_count
            for objective_id in FOUNDATION_OBJECTIVE_IDS
        ],
        dtype=torch.int64,
        device=device,
    )
    local_weight_bits = local_weight_tensor.view(torch.int32).to(torch.int64)
    global_integer_statistics = torch.cat((local_valid_counts, local_weight_bits))
    _all_reduce_sum(
        global_integer_statistics,
        world_size=world_size,
        process_group=process_group,
        collective_id="objective_valid_count_weight_consensus",
    )

    count = len(FOUNDATION_OBJECTIVE_IDS)
    global_numerators = global_statistics[:count]
    global_denominators = global_statistics[count:]
    global_valid_counts = global_integer_statistics[:count]
    global_weight_bit_sums = global_integer_statistics[count:]
    if not bool(
        torch.equal(global_weight_bit_sums, local_weight_bits * world_size)
    ):
        raise ContractValidationError(
            "DDP ranks supplied different configured objective weights"
        )
    reduced: dict[str, DistributedObjectiveResult] = {}
    weighted: dict[str, torch.Tensor] = {}
    anchor = torch.stack(local_numerators).sum().to(torch.float32) * 0.0
    total = anchor
    for index, objective_id in enumerate(FOUNDATION_OBJECTIVE_IDS):
        numerator = global_numerators[index].reshape(())
        denominator = global_denominators[index].reshape(())
        valid_count = int(global_valid_counts[index].item())
        active = bool((denominator > 0.0).item())
        if active:
            if valid_count <= 0:
                raise ContractValidationError(
                    f"Global objective {objective_id!r} has denominator but no valid count"
                )
            local_proxy = (
                local_numerators[index] * float(world_size) / denominator
            )
            global_value = numerator / denominator
            normalized = _global_forward_local_gradient(local_proxy, global_value)
        else:
            if valid_count != 0 or float(numerator.item()) != 0.0:
                raise ContractValidationError(
                    f"Globally inactive objective {objective_id!r} has nonzero accounting"
                )
            normalized = local_numerators[index] * 0.0
        weighted_loss = normalized.to(torch.float32) * local_weight_tensor[index]
        reduced[objective_id] = DistributedObjectiveResult(
            objective_id=objective_id,
            numerator=numerator.detach(),
            denominator=denominator.detach(),
            normalized_loss=normalized,
            valid_count=valid_count,
            globally_active=active,
            local_result=results[objective_id],
        )
        weighted[objective_id] = weighted_loss
        total = total + weighted_loss

    return DistributedLossResult(
        rank=rank,
        world_size=world_size,
        root_type=root_type,
        objectives=reduced,
        weighted_losses=weighted,
        total_loss=total,
    )


def _raw_tensor_bytes(value: torch.Tensor) -> bytes:
    return (
        value.detach()
        .contiguous()
        .reshape(-1)
        .view(torch.uint8)
        .cpu()
        .numpy()
        .tobytes()
    )


def summarize_prediction_tensors(predictions: object) -> DetachedPredictionSummary:
    """Detach and hash every direct tensor output without retaining its graph."""

    if isinstance(predictions, torch.Tensor):
        named = (("prediction", predictions),)
    elif is_dataclass(predictions) and not isinstance(predictions, type):
        named = tuple(
            (field.name, value)
            for field in fields(predictions)
            if isinstance((value := getattr(predictions, field.name)), torch.Tensor)
        )
    else:
        raise ContractValidationError(
            "Prediction summary requires a tensor or typed dataclass output"
        )
    if not named:
        raise ContractValidationError("Prediction output contains no tensor fields")

    summaries: list[DetachedPredictionTensorSummary] = []
    for name, tensor in sorted(named, key=lambda item: item[0]):
        detached = tensor.detach()
        finite = (
            bool(torch.isfinite(detached).all().item())
            if detached.is_floating_point() or detached.is_complex()
            else True
        )
        summaries.append(
            DetachedPredictionTensorSummary(
                output_name=name,
                dtype=str(detached.dtype),
                shape=tuple(detached.shape),
                element_count=detached.numel(),
                finite=finite,
                raw_tensor_sha256=hashlib.sha256(
                    _raw_tensor_bytes(detached)
                ).hexdigest(),
            )
        )
    canonical_records = [
        {
            "dtype": item.dtype,
            "element_count": item.element_count,
            "finite": item.finite,
            "output_name": item.output_name,
            "raw_tensor_sha256": item.raw_tensor_sha256,
            "shape": list(item.shape),
        }
        for item in summaries
    ]
    encoded = json.dumps(
        {
            "digest_scheme": PREDICTION_TENSOR_DIGEST_SCHEME,
            "tensors": canonical_records,
        },
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return DetachedPredictionSummary(
        digest_scheme=PREDICTION_TENSOR_DIGEST_SCHEME,
        aggregate_sha256=hashlib.sha256(encoded).hexdigest(),
        tensors=tuple(summaries),
    )


def detach_distributed_accounting(
    reduced: DistributedLossResult,
    *,
    world_snapshot_sha256: str | None = None,
    world_snapshot_size_bytes: int | None = None,
    prediction_summary: DetachedPredictionSummary | None = None,
    local_rank_empty: bool = False,
    forward_collectives: tuple[DetachedForwardCollectiveAccounting, ...] = (),
) -> DetachedDistributedAccounting:
    """Convert a live reduced loss to canonical tensor-free step accounting."""

    if not isinstance(reduced, DistributedLossResult):
        raise ContractValidationError(
            "Detached distributed accounting requires a reduced loss result"
        )
    if (world_snapshot_sha256 is None) != (world_snapshot_size_bytes is None):
        raise ContractValidationError(
            "World snapshot detached accounting is incomplete"
        )
    if world_snapshot_sha256 is not None and (
        len(world_snapshot_sha256) != 64
        or any(character not in "0123456789abcdef" for character in world_snapshot_sha256)
        or not isinstance(world_snapshot_size_bytes, int)
        or world_snapshot_size_bytes <= 0
    ):
        raise ContractValidationError("World snapshot detached identity is invalid")
    if prediction_summary is not None and not isinstance(
        prediction_summary, DetachedPredictionSummary
    ):
        raise ContractValidationError("Detached prediction summary is invalid")
    if not isinstance(local_rank_empty, bool):
        raise ContractValidationError("Detached empty-rank identity is invalid")
    if local_rank_empty and prediction_summary is not None:
        raise ContractValidationError("Empty rank cannot retain predictions")
    if any(
        not isinstance(item, DetachedForwardCollectiveAccounting)
        for item in forward_collectives
    ):
        raise ContractValidationError("Forward collective accounting is invalid")
    objectives = {
        objective_id: DetachedObjectiveAccounting(
            objective_id=objective_id,
            global_numerator=float(objective.numerator.item()),
            global_denominator=float(objective.denominator.item()),
            global_normalized_loss=float(objective.normalized_loss.detach().item()),
            global_valid_count=objective.valid_count,
            globally_active=objective.globally_active,
            weighted_loss=float(
                reduced.weighted_losses[objective_id].detach().item()
            ),
            local_numerator=float(
                objective.local_result.numerator.detach().to(torch.float32).item()
            ),
            local_denominator=float(
                objective.local_result.denominator.detach().to(torch.float32).item()
            ),
            local_valid_count=objective.local_result.valid_count,
            local_disposition=objective.local_result.disposition.value,
            local_consumed_uids=objective.local_result.consumed_uids,
        )
        for objective_id, objective in reduced.objectives.items()
    }
    return DetachedDistributedAccounting(
        rank=reduced.rank,
        world_size=reduced.world_size,
        root_type=reduced.root_type.value,
        total_loss=float(reduced.total_loss.detach().item()),
        world_snapshot_sha256=world_snapshot_sha256,
        world_snapshot_size_bytes=world_snapshot_size_bytes,
        prediction_summary=prediction_summary,
        objectives=objectives,
        local_rank_empty=local_rank_empty,
        forward_collectives=forward_collectives,
    )


def distributed_gradient_diagnostics(
    module: nn.Module,
    *,
    process_group: dist.ProcessGroup | None = None,
) -> DistributedGradientDiagnostics:
    """Collect post-backward missing/nonfinite gradient evidence.

    With ``find_unused_parameters=True``, a parameter used on any rank normally
    receives the reduced gradient on every rank.  A zero presence count is
    therefore a globally unused trainable parameter; an intermediate count is
    retained as an explicit reducer/runtime diagnostic rather than ignored.
    """

    if not isinstance(module, nn.Module):
        raise ContractValidationError("Gradient diagnostics require a torch module")
    named = tuple(
        (name, parameter)
        for name, parameter in module.named_parameters()
        if parameter.requires_grad
    )
    if not named:
        raise ContractValidationError(
            "Gradient diagnostics require at least one trainable parameter"
        )
    devices = {parameter.device for _, parameter in named}
    if len(devices) != 1:
        raise ContractValidationError(
            "Gradient diagnostics require trainable parameters on one device"
        )
    device = next(iter(devices))
    rank, world_size = _distributed_identity(process_group)
    present = torch.tensor(
        [int(parameter.grad is not None) for _, parameter in named],
        dtype=torch.int64,
        device=device,
    )
    nonfinite = torch.tensor(
        [
            int(
                parameter.grad is not None
                and not bool(
                    torch.isfinite(
                        parameter.grad.coalesce().values()
                        if parameter.grad.is_sparse
                        else parameter.grad
                    ).all().item()
                )
            )
            for _, parameter in named
        ],
        dtype=torch.int64,
        device=device,
    )
    _all_reduce_sum(
        present,
        world_size=world_size,
        process_group=process_group,
        collective_id="gradient_presence_sum",
    )
    _all_reduce_sum(
        nonfinite,
        world_size=world_size,
        process_group=process_group,
        collective_id="gradient_nonfinite_sum",
    )

    presence = {
        name: int(present[index].item()) for index, (name, _) in enumerate(named)
    }
    nonfinite_counts = {
        name: int(nonfinite[index].item()) for index, (name, _) in enumerate(named)
    }
    return DistributedGradientDiagnostics(
        rank=rank,
        world_size=world_size,
        gradient_present_rank_count=presence,
        nonfinite_gradient_rank_count=nonfinite_counts,
        globally_unused_parameters=tuple(
            sorted(name for name, count_value in presence.items() if count_value == 0)
        ),
        partially_present_parameters=tuple(
            sorted(
                name
                for name, count_value in presence.items()
                if 0 < count_value < world_size
            )
        ),
        nonfinite_parameters=tuple(
            sorted(
                name
                for name, count_value in nonfinite_counts.items()
                if count_value > 0
            )
        ),
    )


__all__ = [
    "FOUNDATION_OBJECTIVE_IDS",
    "DistributedGradientDiagnostics",
    "DistributedLossResult",
    "DistributedObjectiveModel",
    "DistributedObjectiveResult",
    "CanonicalMicrobatchForward",
    "SequentialCanonicalMicrobatchForward",
    "EmptyLocalRankForward",
    "DetachedDistributedAccounting",
    "DetachedForwardCollectiveAccounting",
    "DetachedObjectiveAccounting",
    "DetachedPredictionSummary",
    "DetachedPredictionTensorSummary",
    "PREDICTION_TENSOR_DIGEST_SCHEME",
    "build_empty_local_objective_results",
    "detach_distributed_accounting",
    "distributed_gradient_diagnostics",
    "objective_ddp_kwargs",
    "empty_local_rank_world_state",
    "merge_local_objective_results",
    "reduce_objective_results",
    "summarize_prediction_tensors",
    "synchronize_root_family",
]
