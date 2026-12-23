"""Versioned typed-root dataset-mixture scheduling for Milestone 2D."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Mapping, Sequence

from geoproof.exceptions import ContractValidationError
from geoproof.task_heads.types import BatchRootType
from geoproof.training.types import DATASET_MIXTURE_VERSION


@dataclass(frozen=True, slots=True)
class MixtureComponent:
    component_id: str
    dataset_id: str
    product: str
    profile: str
    root_type: BatchRootType
    target_batch_type: str
    splits: tuple[str, ...]
    enabled_objectives: tuple[str, ...]
    sampling_weight: float
    hidden_or_unreleased: bool
    sequence_capable: bool


@dataclass(frozen=True, slots=True)
class MixtureSelection:
    mixture_version: str
    policy_id: str
    deterministic_seed: int
    global_step: int
    component: MixtureComponent
    normalized_probability: float
    eligible_component_ids: tuple[str, ...]


def _root_type(value: object) -> BatchRootType:
    mapping = {
        "CooperativeScene": BatchRootType.COOPERATIVE_PHYSICAL,
        "TrajectoryScene": BatchRootType.TRAJECTORY_NATIVE,
    }
    try:
        return mapping[str(value)]
    except KeyError as error:
        raise ContractValidationError(f"Unsupported mixture root type {value!r}") from error


def _component(payload: Mapping[str, object]) -> MixtureComponent:
    ground_truth = payload.get("ground_truth")
    sequence = payload.get("sequence_requirements")
    if not isinstance(ground_truth, Mapping) or not isinstance(sequence, Mapping):
        raise ContractValidationError("Mixture component policy records are incomplete")
    component = MixtureComponent(
        component_id=str(payload.get("component_id", "")),
        dataset_id=str(payload.get("dataset_id", "")),
        product=str(payload.get("product", "")),
        profile=str(payload.get("profile", "")),
        root_type=_root_type(payload.get("root_type")),
        target_batch_type=str(payload.get("target_batch_type", "")),
        splits=tuple(str(value) for value in payload.get("splits", ())),
        enabled_objectives=tuple(
            str(value) for value in payload.get("enabled_objectives", ())
        ),
        sampling_weight=float(payload.get("sampling_weight", -1.0)),
        hidden_or_unreleased=bool(ground_truth.get("hidden_or_unreleased", False)),
        sequence_capable=bool(sequence.get("sequence_capable", False)),
    )
    expected_batch = {
        BatchRootType.COOPERATIVE_PHYSICAL: "CooperativeBatch",
        BatchRootType.TRAJECTORY_NATIVE: "HistoryOnlyTrajectoryInput",
    }[component.root_type]
    if (
        not component.component_id
        or not component.dataset_id
        or not component.product
        or not component.profile
        or not component.splits
        or not component.enabled_objectives
        or component.sampling_weight <= 0.0
        or not math.isfinite(component.sampling_weight)
        or component.target_batch_type != expected_batch
    ):
        raise ContractValidationError(
            f"Invalid mixture component {component.component_id!r}"
        )
    if component.hidden_or_unreleased:
        raise ContractValidationError(
            "Hidden/unreleased supervision cannot enter the training mixture"
        )
    return component


class TypedRootMixtureScheduler:
    """Deterministically interleave homogeneous physical/trajectory inputs.

    Dataset/product identity selects sampling eligibility and objective masks;
    it never selects a neural architecture.  Trajectory components name the
    factory-issued history-only production boundary, never a raw target-bearing
    ``TrajectoryBatch``.
    """

    def __init__(
        self,
        components: tuple[MixtureComponent, ...],
        *,
        deterministic_seed: int,
        policy_id: str = "task_balanced_v0_1",
        record_counts: Mapping[str, int] | None = None,
        temperature: float = 2.0,
    ) -> None:
        if deterministic_seed < 0 or not components:
            raise ContractValidationError("Mixture seed/components are invalid")
        identities = tuple(item.component_id for item in components)
        if len(identities) != len(set(identities)):
            raise ContractValidationError("Mixture component IDs must be unique")
        allowed = {
            "task_balanced_v0_1",
            "uniform_component_v0_1",
            "raw_record_proportional_v0_1",
            "sqrt_record_count_v0_1",
            "temperature_scaled_v0_1",
        }
        if policy_id not in allowed:
            raise ContractValidationError(f"Unsupported mixture policy {policy_id!r}")
        if temperature <= 0.0 or not math.isfinite(temperature):
            raise ContractValidationError("Mixture temperature must be finite and positive")
        counts = {} if record_counts is None else dict(record_counts)
        count_policy = policy_id in {
            "raw_record_proportional_v0_1",
            "sqrt_record_count_v0_1",
            "temperature_scaled_v0_1",
        }
        if count_policy and (
            set(counts) != set(identities)
            or any(not isinstance(value, int) or value <= 0 for value in counts.values())
        ):
            raise ContractValidationError(
                "Count-derived mixture policies require one positive count per component"
            )
        self.components = components
        self.deterministic_seed = deterministic_seed
        self.policy_id = policy_id
        self.record_counts = counts
        self.temperature = float(temperature)

    @classmethod
    def from_config(
        cls,
        path: str | Path,
        *,
        deterministic_seed: int,
        policy_id: str | None = None,
        record_counts: Mapping[str, int] | None = None,
        temperature: float = 2.0,
    ) -> "TypedRootMixtureScheduler":
        source = Path(path)
        try:
            payload = json.loads(source.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ContractValidationError(
                f"Mixture must be bounded JSON-subset YAML: {source}"
            ) from error
        if payload.get("mixture_version") != DATASET_MIXTURE_VERSION:
            raise ContractValidationError("Dataset-mixture version mismatch")
        scheduler = payload.get("scheduler")
        entries = payload.get("components")
        if not isinstance(scheduler, Mapping) or not isinstance(entries, list):
            raise ContractValidationError("Dataset-mixture scheduler/components missing")
        selected_policy = policy_id or str(scheduler.get("default_policy_id", ""))
        return cls(
            tuple(_component(item) for item in entries),
            deterministic_seed=deterministic_seed,
            policy_id=selected_policy,
            record_counts=record_counts,
            temperature=temperature,
        )

    def _weights(
        self, eligible: tuple[MixtureComponent, ...]
    ) -> tuple[float, ...]:
        if self.policy_id == "task_balanced_v0_1":
            raw = tuple(item.sampling_weight for item in eligible)
        elif self.policy_id == "uniform_component_v0_1":
            raw = (1.0,) * len(eligible)
        elif self.policy_id == "raw_record_proportional_v0_1":
            raw = tuple(float(self.record_counts[item.component_id]) for item in eligible)
        elif self.policy_id == "sqrt_record_count_v0_1":
            raw = tuple(
                math.sqrt(self.record_counts[item.component_id]) for item in eligible
            )
        else:
            raw = tuple(
                self.record_counts[item.component_id] ** (1.0 / self.temperature)
                for item in eligible
            )
        total = sum(raw)
        if total <= 0.0 or not math.isfinite(total):
            raise ContractValidationError("Eligible mixture has invalid total weight")
        return tuple(value / total for value in raw)

    def probabilities(
        self,
        *,
        eligible_component_ids: Sequence[str] | None = None,
        root_type: BatchRootType | None = None,
    ) -> Mapping[str, float]:
        requested = (
            {item.component_id for item in self.components}
            if eligible_component_ids is None
            else set(eligible_component_ids)
        )
        known = {item.component_id for item in self.components}
        if not requested <= known:
            raise ContractValidationError(
                f"Unknown mixture components: {sorted(requested - known)}"
            )
        eligible = tuple(
            item
            for item in self.components
            if item.component_id in requested
            and (root_type is None or item.root_type is root_type)
        )
        if not eligible:
            raise ContractValidationError("No mixture component is eligible")
        weights = self._weights(eligible)
        return {
            item.component_id: weight
            for item, weight in zip(eligible, weights, strict=True)
        }

    def select(
        self,
        global_step: int,
        *,
        eligible_component_ids: Sequence[str] | None = None,
        root_type: BatchRootType | None = None,
    ) -> MixtureSelection:
        if global_step < 0:
            raise ContractValidationError("Mixture global step must be non-negative")
        probabilities = self.probabilities(
            eligible_component_ids=eligible_component_ids, root_type=root_type
        )
        identities = tuple(sorted(probabilities))
        digest = hashlib.sha256(
            f"{self.deterministic_seed}|{global_step}|{self.policy_id}".encode("utf-8")
        ).digest()
        draw = int.from_bytes(digest[:8], "big") / float(2**64)
        cumulative = 0.0
        selected_id = identities[-1]
        for component_id in identities:
            cumulative += probabilities[component_id]
            if draw < cumulative:
                selected_id = component_id
                break
        component = next(
            item for item in self.components if item.component_id == selected_id
        )
        return MixtureSelection(
            mixture_version=DATASET_MIXTURE_VERSION,
            policy_id=self.policy_id,
            deterministic_seed=self.deterministic_seed,
            global_step=global_step,
            component=component,
            normalized_probability=probabilities[selected_id],
            eligible_component_ids=identities,
        )

    def expected_exposure(
        self,
        steps: int,
        *,
        eligible_component_ids: Sequence[str] | None = None,
    ) -> Mapping[str, object]:
        if steps <= 0:
            raise ContractValidationError("Exposure study requires positive steps")
        probabilities = self.probabilities(
            eligible_component_ids=eligible_component_ids
        )
        component_batches = {
            component_id: probability * steps
            for component_id, probability in probabilities.items()
        }
        objective_batches: dict[str, float] = {}
        for component in self.components:
            expected = component_batches.get(component.component_id, 0.0)
            for objective_id in component.enabled_objectives:
                objective_batches[objective_id] = (
                    objective_batches.get(objective_id, 0.0) + expected
                )
        return {
            "steps": steps,
            "policy_id": self.policy_id,
            "component_batches": component_batches,
            "objective_valid_batch_upper_bounds": dict(sorted(objective_batches.items())),
            "measured_exposure": False,
        }

    def state_dict(self, *, global_step: int) -> Mapping[str, object]:
        if global_step < 0:
            raise ContractValidationError("Mixture global step must be non-negative")
        return {
            "mixture_version": DATASET_MIXTURE_VERSION,
            "policy_id": self.policy_id,
            "deterministic_seed": self.deterministic_seed,
            "global_step": global_step,
            "temperature": self.temperature,
            "component_ids": tuple(item.component_id for item in self.components),
        }

    def validate_state_dict(self, state: Mapping[str, object]) -> int:
        expected = self.state_dict(global_step=int(state.get("global_step", -1)))
        if dict(state) != dict(expected):
            raise ContractValidationError("Mixture sampler checkpoint state mismatch")
        return int(state["global_step"])


__all__ = [
    "MixtureComponent",
    "MixtureSelection",
    "TypedRootMixtureScheduler",
]
