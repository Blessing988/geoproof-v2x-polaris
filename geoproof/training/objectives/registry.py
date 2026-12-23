"""Versioned, configuration-backed objective registry."""

from __future__ import annotations

from collections.abc import Mapping
import json
from pathlib import Path

from torch import nn

from geoproof.exceptions import ContractValidationError
from geoproof.training.objectives.base import FoundationObjective
from geoproof.training.objectives.foundation import (
    ConflictPreservationObjective,
    CrossAgentWorldConsistencyObjective,
    CrossModalLocalConsistencyObjective,
    EvidenceStrengthLearningObjective,
    EvidenceSupportConsistencyObjective,
    FullPartialWorldConsistencyObjective,
    LearnedUncertaintyObjective,
    MaskedEvidenceReconstructionObjective,
    TemporalWorldPredictionObjective,
    WorldStateDenoisingObjective,
)
from geoproof.training.objectives.supervised import (
    WorldDetectionObjective,
    WorldForecastObjective,
    WorldSemanticObjective,
    WorldTrackingObjective,
)
from geoproof.training.types import (
    OBJECTIVE_REGISTRY_VERSION,
    ObjectiveContext,
    ObjectiveDeclaration,
    ObjectiveResult,
    PrecisionRequirement,
)


_IMPLEMENTATIONS: Mapping[str, type[FoundationObjective]] = {
    "masked_evidence_reconstruction": MaskedEvidenceReconstructionObjective,
    "full_partial_world_consistency": FullPartialWorldConsistencyObjective,
    "cross_modal_local_consistency": CrossModalLocalConsistencyObjective,
    "cross_agent_world_consistency": CrossAgentWorldConsistencyObjective,
    "temporal_world_prediction": TemporalWorldPredictionObjective,
    "world_state_denoising": WorldStateDenoisingObjective,
    "evidence_support_consistency": EvidenceSupportConsistencyObjective,
    "conflict_preservation": ConflictPreservationObjective,
    "evidence_strength_learning": EvidenceStrengthLearningObjective,
    "learned_uncertainty_nll": LearnedUncertaintyObjective,
    "world_detection": WorldDetectionObjective,
    "semantic_classification": WorldSemanticObjective,
    "tracking_persistence": WorldTrackingObjective,
    "trajectory_forecasting": WorldForecastObjective,
}

# One immutable implementation-side term signature per objective.  The
# registry is the only production construction path for all fourteen
# objectives, so binding the complete ordered signature here prevents a
# configuration edit from silently publishing a loss term that no module
# computes (or dropping/reordering a term without a versioned code change).
_IMPLEMENTED_OUTPUT_TERMS: Mapping[str, tuple[str, ...]] = {
    "masked_evidence_reconstruction": (
        "masked_representation_reconstruction",
        "masked_geometry_reconstruction",
    ),
    "full_partial_world_consistency": (
        "retained_support_world_consistency",
        "removed_exclusive_support_nonforcing",
    ),
    "cross_modal_local_consistency": (
        "compatible_region_embedding",
        "modality_identity_preservation",
    ),
    "cross_agent_world_consistency": ("compatible_cross_agent_belief",),
    "temporal_world_prediction": (
        "next_world_embedding",
        "next_geometry_state",
        "next_lifecycle_state",
    ),
    "world_state_denoising": (
        "denoised_world_representation",
        "denoised_geometry",
    ),
    "evidence_support_consistency": (
        "support_dependency_prediction",
        "source_removal_response",
    ),
    "conflict_preservation": (
        "conflicting_hypothesis_separation",
        "unsupported_hypothesis_suppression",
    ),
    "evidence_strength_learning": ("evidence_strength_rank_or_regression",),
    "learned_uncertainty_nll": (
        "heteroscedastic_or_mixture_nll",
        "covariance_regularization",
    ),
    "world_detection": (
        "objectness",
        "center_3d",
        "dimensions_3d",
        "orientation",
    ),
    "semantic_classification": ("semantic_closed_set_logits",),
    "tracking_persistence": (
        "persistence",
        "within_state_identity_metric",
        "lifecycle",
    ),
    "trajectory_forecasting": (
        "trajectory_mode_logits",
        "future_positions",
        "future_uncertainty",
        "mode_diversity",
    ),
}

_EMBEDDING_CONFIGURED = {
    "masked_evidence_reconstruction",
    "cross_modal_local_consistency",
    "cross_agent_world_consistency",
    "temporal_world_prediction",
    "world_state_denoising",
    "evidence_support_consistency",
}


def _reject_nonfinite_json_constant(value: str):
    raise ValueError(f"Non-finite JSON constant {value!r} is forbidden")


def _declaration(payload: Mapping[str, object]) -> ObjectiveDeclaration:
    supervision = payload["required_supervision"]
    reduction = payload["reduction_policy"]
    precision = payload["precision_requirements"]
    if not isinstance(supervision, dict) or not isinstance(reduction, dict):
        raise ContractValidationError("Objective supervision/reduction declaration is invalid")
    if not isinstance(precision, dict):
        raise ContractValidationError("Objective precision declaration is invalid")
    loss_precision = str(precision.get("loss", ""))
    accumulation = str(precision.get("accumulation", ""))
    precision_requirement = (
        PrecisionRequirement.FP32_REQUIRED
        if "fp32" in {loss_precision.lower(), accumulation.lower()}
        else PrecisionRequirement.BF16_ELIGIBLE
    )
    output_terms = payload["output_terms"]
    if not isinstance(output_terms, list):
        raise ContractValidationError("Objective output terms must be a list")
    validity = payload["validity_mask_source"]
    if not isinstance(validity, list):
        raise ContractValidationError("Objective validity sources must be a list")
    requirements = supervision.get("requirements", [])
    if not isinstance(requirements, list):
        raise ContractValidationError("Objective supervision requirements must be a list")
    return ObjectiveDeclaration(
        objective_id=str(payload["objective_id"]),
        objective_version=str(payload["objective_version"]),
        required_input_types=tuple(str(value) for value in payload["required_input_types"]),
        required_supervision=(str(supervision.get("type", "none")), *map(str, requirements)),
        output_terms=tuple(str(value["term"]) for value in output_terms),
        validity_mask_source=";".join(map(str, validity)),
        reduction_policy=(
            f"within={reduction.get('within_sample')};"
            f"batch={reduction.get('across_batch')};"
            f"zero={reduction.get('zero_valid')}"
        ),
        normalization_unit=str(reduction["normalization_unit"]),
        default_weight=float(payload["default_weight"]),
        precision_requirement=precision_requirement,
        term_weights=tuple(
            (str(value["term"]), float(value.get("weight", 1.0)))
            for value in output_terms
        ),
    )


class ObjectiveRegistry(nn.Module):
    """Own objective modules, immutable declarations, and initial weights."""

    def __init__(
        self,
        declarations: tuple[ObjectiveDeclaration, ...],
        *,
        embedding_dim: int = 512,
    ) -> None:
        super().__init__()
        identities = [item.objective_id for item in declarations]
        if len(identities) != len(set(identities)):
            raise ContractValidationError("Objective registry contains duplicate IDs")
        if set(identities) != set(_IMPLEMENTATIONS):
            missing = sorted(set(_IMPLEMENTATIONS) - set(identities))
            extra = sorted(set(identities) - set(_IMPLEMENTATIONS))
            raise ContractValidationError(
                f"Objective implementation/config mismatch; missing={missing}, extra={extra}"
            )
        if set(_IMPLEMENTED_OUTPUT_TERMS) != set(_IMPLEMENTATIONS):
            raise ContractValidationError(
                "Objective implementation term signatures are incomplete"
            )
        for declaration in declarations:
            expected_terms = _IMPLEMENTED_OUTPUT_TERMS[declaration.objective_id]
            if declaration.output_terms != expected_terms:
                raise ContractValidationError(
                    f"{declaration.objective_id} implementation output-term mismatch; "
                    f"expected={expected_terms}, declared={declaration.output_terms}"
                )
        self.declarations = {item.objective_id: item for item in declarations}
        self.objectives = nn.ModuleDict()
        for objective_id in sorted(self.declarations):
            implementation = _IMPLEMENTATIONS[objective_id]
            self.objectives[objective_id] = (
                implementation(self.declarations[objective_id], embedding_dim)
                if objective_id in _EMBEDDING_CONFIGURED
                else implementation(self.declarations[objective_id])
            )

    @classmethod
    def from_config(
        cls, path: str | Path, *, embedding_dim: int = 512
    ) -> "ObjectiveRegistry":
        source = Path(path)
        try:
            payload = json.loads(
                source.read_text(encoding="utf-8"),
                parse_constant=_reject_nonfinite_json_constant,
            )
        except (OSError, json.JSONDecodeError, ValueError) as error:
            raise ContractValidationError(
                f"Objective registry must be bounded JSON-subset YAML: {source}"
            ) from error
        if payload.get("registry_version") != OBJECTIVE_REGISTRY_VERSION:
            raise ContractValidationError("Objective registry version mismatch")
        entries = payload.get("objectives")
        if not isinstance(entries, list):
            raise ContractValidationError("Objective registry entries are missing")
        return cls(
            tuple(_declaration(item) for item in entries),
            embedding_dim=embedding_dim,
        )

    @property
    def weights(self) -> dict[str, float]:
        return {
            objective_id: declaration.default_weight
            for objective_id, declaration in self.declarations.items()
        }

    def forward(self, context: ObjectiveContext) -> dict[str, ObjectiveResult]:
        expected = set(self.declarations)
        if set(context.supervision.native_availability) != expected:
            raise ContractValidationError("Supervision native-availability registry mismatch")
        if set(context.supervision.training_mask) != expected:
            raise ContractValidationError("Supervision training-mask registry mismatch")
        return {
            objective_id: self.objectives[objective_id](context)
            for objective_id in sorted(self.objectives)
        }

    def parameter_accounting(self) -> dict[str, object]:
        components = {
            objective_id: {
                "parameters": sum(parameter.numel() for parameter in module.parameters()),
                "trainable_parameters": sum(
                    parameter.numel()
                    for parameter in module.parameters()
                    if parameter.requires_grad
                ),
            }
            for objective_id, module in self.objectives.items()
        }
        return {
            "components": components,
            "total": sum(item["parameters"] for item in components.values()),
            "trainable_total": sum(
                item["trainable_parameters"] for item in components.values()
            ),
        }


__all__ = ["ObjectiveRegistry"]
