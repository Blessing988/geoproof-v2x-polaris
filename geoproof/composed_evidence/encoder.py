"""Milestone 2B dispatch at the frozen M2A/M2B boundary."""

from __future__ import annotations

from collections.abc import Mapping

from torch import nn

from geoproof.composed_evidence.physical import PhysicalEvidenceComposer
from geoproof.composed_evidence.trajectory import TrajectoryEvidenceComposer
from geoproof.composed_evidence.types import (
    ComposedEvidenceConfig,
    GeoProofComposedEvidence,
)
from geoproof.composed_evidence.validation import validate_composed_evidence
from geoproof.exceptions import ContractValidationError
from geoproof.model_input.types import CooperativeBatch, GeoProofBatch, TrajectoryBatch
from geoproof.model_input.validation import validated_inference_view
from geoproof.neural.types import (
    CooperativeLocalEvidence,
    GeoProofLocalEvidence,
    TrajectoryLocalEvidence,
)


class LocalComposedEvidenceEncoder(nn.Module):
    """Produce bounded local evidence without cross-agent/world operations."""

    def __init__(self, config: ComposedEvidenceConfig) -> None:
        super().__init__()
        self.config = config
        self.physical = PhysicalEvidenceComposer(config)
        self.trajectory = TrajectoryEvidenceComposer(config)

    @property
    def activation_checkpointing_enabled(self) -> bool:
        physical = bool(self.physical.activation_checkpointing_enabled)
        trajectory = bool(self.trajectory.activation_checkpointing_enabled)
        if physical != trajectory:
            raise ContractValidationError(
                "Composed-evidence activation-checkpoint controls disagree"
            )
        return physical

    def set_activation_checkpointing(self, enabled: bool) -> None:
        """Configure pure tensor-block recomputation for memory-bounded training."""

        if not isinstance(enabled, bool):
            raise TypeError("Activation checkpointing control must be boolean")
        self.physical.activation_checkpointing_enabled = enabled
        self.trajectory.activation_checkpointing_enabled = enabled

    def forward(
        self, batch: GeoProofBatch, evidence: GeoProofLocalEvidence
    ) -> GeoProofComposedEvidence:
        batch = validated_inference_view(batch)
        if isinstance(batch, CooperativeBatch) and isinstance(
            evidence, CooperativeLocalEvidence
        ):
            result: GeoProofComposedEvidence = self.physical(batch, evidence)
        elif isinstance(batch, TrajectoryBatch) and isinstance(
            evidence, TrajectoryLocalEvidence
        ):
            result = self.trajectory(batch, evidence)
        else:
            raise ContractValidationError(
                "Canonical batch and frozen M2A evidence-root forms disagree"
            )
        validate_composed_evidence(result)
        return result

    def parameter_accounting(self) -> Mapping[str, Mapping[str, int]]:
        def counts(module: nn.Module) -> dict[str, int]:
            return {
                "parameters": sum(parameter.numel() for parameter in module.parameters()),
                "trainable_parameters": sum(
                    parameter.numel()
                    for parameter in module.parameters()
                    if parameter.requires_grad
                ),
            }

        geometry_time = counts(self.physical.conditioner)
        geometry_time_trajectory = counts(self.trajectory.conditioner)
        physical_composer = counts(self.physical.composer)
        trajectory_temporal = counts(self.trajectory.temporal_composer)
        trajectory_scene = counts(self.trajectory.scene_composer)
        trajectory_head_modules = (
            self.trajectory.temporal_heads,
            self.trajectory.scene_heads,
        )

        def summed(modules: tuple[nn.Module, ...]) -> dict[str, int]:
            return {
                key: sum(counts(module)[key] for module in modules)
                for key in ("parameters", "trainable_parameters")
            }

        physical_identity = summed(
            (self.physical.frame_encoder, self.physical.source_encoder)
        )
        trajectory_identity = summed(
            (self.trajectory.frame_encoder, self.trajectory.source_encoder)
        )
        physical_quality = counts(self.physical.heads.quality)
        physical_uncertainty = counts(self.physical.heads.uncertainty)
        physical_semantic = counts(self.physical.heads.semantic)
        physical_structural = counts(self.physical.heads.structural_projection)
        trajectory_quality = summed(
            tuple(module.quality for module in trajectory_head_modules)
        )
        trajectory_uncertainty = summed(
            tuple(module.uncertainty for module in trajectory_head_modules)
        )
        trajectory_semantic = summed(
            tuple(module.semantic for module in trajectory_head_modules)
        )
        trajectory_structural = summed(
            tuple(module.structural_projection for module in trajectory_head_modules)
        )
        trajectory_geometry = {
            key: geometry_time_trajectory[key]
            + counts(self.trajectory.scene_conditioner)[key]
            for key in ("parameters", "trainable_parameters")
        }
        return {
            "physical_geometry_time_conditioner": geometry_time,
            "physical_frame_source_identity_conditioners": physical_identity,
            "trajectory_geometry_time_conditioners": trajectory_geometry,
            "trajectory_frame_source_identity_conditioners": trajectory_identity,
            "physical_evidence_composer": physical_composer,
            "trajectory_temporal_composer": trajectory_temporal,
            "trajectory_scene_composer": trajectory_scene,
            "physical_structural_quality_conditioner": physical_structural,
            "physical_semantic_head": physical_semantic,
            "physical_strength_agreement_conflict_head": physical_quality,
            "physical_uncertainty_head": physical_uncertainty,
            "trajectory_structural_quality_conditioners": trajectory_structural,
            "trajectory_semantic_heads": trajectory_semantic,
            "trajectory_strength_agreement_conflict_heads": trajectory_quality,
            "trajectory_uncertainty_heads": trajectory_uncertainty,
            "total": counts(self),
        }


__all__ = ["LocalComposedEvidenceEncoder"]
