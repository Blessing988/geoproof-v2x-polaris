"""Neural and typed-geometry hypothesis update primitives."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from geoproof.exceptions import ContractValidationError
from geoproof.world_ledger.types import (
    AlignedEvidenceSet,
    MotionOriginCode,
    MotionTimeBasisCode,
    WorldGeometryKindCode,
    WorldLedgerConfig,
    WorldLedgerState,
    WorldUncertaintyKindCode,
)


@dataclass(frozen=True, slots=True)
class HypothesisValues:
    embedding: torch.Tensor
    semantic: torch.Tensor
    belief_logit: torch.Tensor
    geometry_kind: int
    geometry_parameters: torch.Tensor
    geometry_parameter_valid: torch.Tensor
    uncertainty_kind: int
    uncertainty_parameters: torch.Tensor
    uncertainty_parameter_valid: torch.Tensor
    model_covariance: torch.Tensor
    model_covariance_valid: bool
    source_physical_covariance: torch.Tensor
    source_physical_covariance_known: bool
    motion: torch.Tensor
    motion_valid: torch.Tensor
    motion_origin: MotionOriginCode
    motion_time_basis: MotionTimeBasisCode


def _lower3_to_covariance(values: torch.Tensor) -> torch.Tensor:
    lower = values.new_zeros((3, 3), dtype=torch.float32)
    lower[0, 0] = values[0]
    lower[1, 0] = values[1]
    lower[1, 1] = values[2]
    lower[2, 0] = values[3]
    lower[2, 1] = values[4]
    lower[2, 2] = values[5]
    return lower @ lower.transpose(0, 1)


def _condition_model_covariance(
    covariance: torch.Tensor, *, epsilon: float
) -> torch.Tensor:
    """Symmetrize one model covariance and impose a scale-aware FP32 floor.

    Learned Cholesky diagonals are positive, but ``L L^T`` can still lose
    numerical rank when learned off-diagonal entries make ``L`` severely
    ill-conditioned.  A covariance-space floor is therefore required in
    addition to the parameter-space softplus floor.  Scaling the floor by the
    largest variance keeps the condition number bounded when the learned
    covariance scale grows, while ``clamp_min(1)`` retains the configured
    absolute floor for ordinary metric coordinates.  The scale is detached so
    this numerical guard does not create a gradient incentive to inflate the
    largest variance.

    Non-finite values are deliberately not clamped or replaced.  They remain
    non-finite and are rejected by the public world-ledger state validator.
    """

    if covariance.shape != (3, 3):
        raise ContractValidationError("Model covariance must be one 3x3 matrix")
    if epsilon <= 0.0:
        raise ContractValidationError("Model covariance epsilon must be positive")
    values = covariance.to(torch.float32)
    symmetric = 0.5 * (values + values.transpose(0, 1))
    variance_scale = (
        torch.diagonal(symmetric).abs().amax().detach().clamp_min(1.0)
    )
    eye = torch.eye(3, dtype=torch.float32, device=values.device)
    return symmetric + (float(epsilon) * variance_scale) * eye


def _evidence_model_covariance(
    evidence: AlignedEvidenceSet, index: int, *, epsilon: float
) -> tuple[torch.Tensor, bool]:
    device = evidence.embeddings.device
    zero = torch.zeros((3, 3), dtype=torch.float32, device=device)
    kind = WorldUncertaintyKindCode(int(evidence.uncertainty.kind[index].item()))
    values = evidence.uncertainty.ledger_learned_parameters[index]
    valid = evidence.uncertainty.ledger_learned_parameter_valid[index]
    if (
        kind is WorldUncertaintyKindCode.CARTESIAN_MODEL_COVARIANCE
        and bool(valid[:6].all().item())
    ):
        with torch.autocast(device_type=device.type, enabled=False):
            covariance = _lower3_to_covariance(values[:6].to(torch.float32))
            return _condition_model_covariance(covariance, epsilon=epsilon), True
    return zero, False


def _evidence_source_covariance(
    evidence: AlignedEvidenceSet, index: int
) -> tuple[torch.Tensor, bool]:
    device = evidence.embeddings.device
    zero = torch.zeros((3, 3), dtype=torch.float32, device=device)
    known = bool(evidence.uncertainty.source_physical_known[index].item())
    valid = evidence.uncertainty.ledger_source_parameter_valid[index]
    kind = WorldUncertaintyKindCode(int(evidence.uncertainty.kind[index].item()))
    if (
        known
        and kind is WorldUncertaintyKindCode.CARTESIAN_MODEL_COVARIANCE
        and bool(valid[:6].all().item())
    ):
        with torch.autocast(device_type=device.type, enabled=False):
            return (
                _lower3_to_covariance(
                    evidence.uncertainty.ledger_source_parameters[index, :6].to(
                        torch.float32
                    )
                ),
                True,
            )
    return zero, False


def _trajectory_motion(
    evidence: AlignedEvidenceSet, index: int
) -> tuple[torch.Tensor, torch.Tensor, MotionOriginCode, MotionTimeBasisCode]:
    device = evidence.embeddings.device
    motion = torch.zeros((3,), dtype=torch.float32, device=device)
    valid = torch.zeros((3,), dtype=torch.bool, device=device)
    kind = WorldGeometryKindCode(int(evidence.ledger_geometry.kind[index].item()))
    if kind is not WorldGeometryKindCode.TRAJECTORY_POINT_STATE:
        return (
            motion,
            valid,
            MotionOriginCode.UNKNOWN,
            MotionTimeBasisCode.UNKNOWN,
        )
    geometry_valid = evidence.ledger_geometry.parameter_valid[index]
    if bool(geometry_valid[3:5].all().item()):
        motion[:2] = evidence.ledger_geometry.parameters[index, 3:5].to(
            torch.float32
        )
        valid[:2] = True
        return (
            motion,
            valid,
            MotionOriginCode.SOURCE_PUBLISHED,
            MotionTimeBasisCode.PRECISE_SECONDS,
        )
    return (
        motion,
        valid,
        MotionOriginCode.UNKNOWN,
        MotionTimeBasisCode.UNKNOWN,
    )


def _information_model_update(
    prior_mean: torch.Tensor,
    prior_covariance: torch.Tensor,
    evidence_mean: torch.Tensor,
    evidence_covariance: torch.Tensor,
    *,
    epsilon: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Stably fuse model covariances without claiming physical calibration.

    The former precision-sum implementation explicitly inverted both inputs
    and then inverted their sum.  Repeated FP32 fusion could consequently turn
    a theoretically positive-definite covariance singular.  This equivalent
    Kalman-form mean update uses one well-conditioned innovation inverse.  Its
    Joseph-form covariance is a sum of positive-semidefinite products, after
    which the declared covariance floor restores strict positive definiteness.
    """

    device = prior_mean.device
    with torch.autocast(device_type=device.type, enabled=False):
        prior_cov = _condition_model_covariance(
            prior_covariance, epsilon=epsilon
        )
        incoming_cov = _condition_model_covariance(
            evidence_covariance, epsilon=epsilon
        )
        eye = torch.eye(3, dtype=torch.float32, device=device)
        innovation_covariance = prior_cov + incoming_cov
        gain = prior_cov @ torch.linalg.inv(innovation_covariance)
        residual = evidence_mean.to(torch.float32) - prior_mean.to(torch.float32)
        mean = prior_mean.to(torch.float32) + gain @ residual
        residual_gain = eye - gain
        covariance = (
            residual_gain @ prior_cov @ residual_gain.transpose(0, 1)
            + gain @ incoming_cov @ gain.transpose(0, 1)
        )
        covariance = _condition_model_covariance(covariance, epsilon=epsilon)
    return mean.to(dtype=prior_mean.dtype), covariance


class WorldHypothesisUpdater(nn.Module):
    """Persistent feature update with geometry/uncertainty kept outside the GRU."""

    def __init__(self, config: WorldLedgerConfig) -> None:
        super().__init__()
        self.config = config
        self.evidence_projection = nn.Sequential(
            nn.LayerNorm(config.input_evidence_dim),
            nn.Linear(config.input_evidence_dim, config.world_embedding_dim),
            nn.GELU(),
        )
        self.slot_initialization = nn.Sequential(
            nn.Linear(config.world_embedding_dim, config.world_embedding_dim),
            nn.LayerNorm(config.world_embedding_dim),
        )
        self.temporal_persistence = nn.GRUCell(
            config.world_embedding_dim, config.world_embedding_dim
        )
        self.semantic_gate = nn.Sequential(
            nn.Linear(config.world_embedding_dim * 2, config.semantic_dim),
            nn.Sigmoid(),
        )
        self.belief_update = nn.Sequential(
            nn.Linear(config.world_embedding_dim * 2 + 3, config.world_embedding_dim),
            nn.GELU(),
            nn.Linear(config.world_embedding_dim, 1),
        )
        nn.init.zeros_(self.belief_update[-1].weight)
        nn.init.zeros_(self.belief_update[-1].bias)

    def _learned_values(
        self,
        evidence: AlignedEvidenceSet,
        index: int,
        prior_embedding: torch.Tensor | None,
        prior_semantic: torch.Tensor | None,
        prior_belief_logit: torch.Tensor | None,
        assignment_weight: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        projected = self.evidence_projection(evidence.embeddings[index])
        if assignment_weight is not None:
            if assignment_weight.ndim != 0 or not assignment_weight.is_floating_point():
                raise ContractValidationError(
                    "Selected association weight must be one floating scalar"
                )
            # Hard assignment determines provenance and the exact forward
            # state.  This straight-through unit gate preserves that forward
            # value bit-for-bit while allowing the selected differentiable
            # Sinkhorn weight to train the learned association scorer.
            selected = assignment_weight.to(dtype=projected.dtype)
            unit_gate = (selected - selected.detach()) + selected.new_ones(())
            projected = projected * unit_gate
        if prior_embedding is None:
            embedding = self.slot_initialization(projected)
            semantic = evidence.semantic[index]
            prior_logit = projected.new_zeros((), dtype=torch.float32)
            prior_for_head = projected.new_zeros(projected.shape)
        else:
            embedding = self.temporal_persistence(projected, prior_embedding)
            prior_for_head = prior_embedding
            if prior_semantic is None:
                raise ContractValidationError("Prior semantic state is missing")
            gate = self.semantic_gate(torch.cat((prior_embedding, projected)))
            semantic = gate * evidence.semantic[index] + (1.0 - gate) * prior_semantic
            if prior_belief_logit is None:
                raise ContractValidationError("Prior belief logit is missing")
            prior_logit = prior_belief_logit.to(torch.float32)
        structural = torch.stack(
            (
                evidence.evidence_strength[index].to(torch.float32),
                evidence.agreement_score[index].to(torch.float32),
                evidence.conflict_score[index].to(torch.float32),
            )
        ).to(dtype=embedding.dtype)
        delta = self.belief_update(
            torch.cat((prior_for_head, projected, structural))
        ).squeeze(-1)
        belief = prior_logit + delta.to(torch.float32)
        return embedding, semantic, belief

    def birth(
        self,
        evidence: AlignedEvidenceSet,
        index: int,
        *,
        assignment_weight: torch.Tensor | None = None,
    ) -> HypothesisValues:
        embedding, semantic, belief = self._learned_values(
            evidence, index, None, None, None, assignment_weight
        )
        covariance, covariance_valid = _evidence_model_covariance(
            evidence, index, epsilon=self.config.covariance_epsilon
        )
        physical_covariance, physical_known = _evidence_source_covariance(evidence, index)
        motion, motion_valid, motion_origin, time_basis = _trajectory_motion(
            evidence, index
        )
        return HypothesisValues(
            embedding=embedding,
            semantic=semantic,
            belief_logit=belief,
            geometry_kind=int(evidence.ledger_geometry.kind[index].item()),
            geometry_parameters=evidence.ledger_geometry.parameters[index].clone(),
            geometry_parameter_valid=evidence.ledger_geometry.parameter_valid[index].clone(),
            uncertainty_kind=int(evidence.uncertainty.kind[index].item()),
            uncertainty_parameters=evidence.uncertainty.ledger_learned_parameters[index].clone(),
            uncertainty_parameter_valid=evidence.uncertainty.ledger_learned_parameter_valid[index].clone(),
            model_covariance=covariance,
            model_covariance_valid=covariance_valid,
            source_physical_covariance=physical_covariance,
            source_physical_covariance_known=physical_known,
            motion=motion,
            motion_valid=motion_valid,
            motion_origin=motion_origin,
            motion_time_basis=time_basis,
        )

    def update(
        self,
        state: WorldLedgerState,
        slot: int,
        local: int,
        evidence: AlignedEvidenceSet,
        index: int,
        *,
        assignment_weight: torch.Tensor | None = None,
    ) -> HypothesisValues:
        prior = HypothesisValues(
            embedding=state.embeddings[slot, local],
            semantic=state.semantic[slot, local],
            belief_logit=state.belief_logits[slot, local],
            geometry_kind=int(state.geometry.kind[slot, local].item()),
            geometry_parameters=state.geometry.parameters[slot, local],
            geometry_parameter_valid=state.geometry.parameter_valid[slot, local],
            uncertainty_kind=int(state.uncertainty_kind[slot, local].item()),
            uncertainty_parameters=state.model_uncertainty_parameters[slot, local],
            uncertainty_parameter_valid=state.model_uncertainty_parameter_valid[slot, local],
            model_covariance=state.model_covariance[slot, local],
            model_covariance_valid=bool(state.model_covariance_valid[slot, local].item()),
            source_physical_covariance=state.source_physical_covariance[slot, local],
            source_physical_covariance_known=bool(
                state.source_physical_covariance_known[slot, local].item()
            ),
            motion=state.motion[slot, local],
            motion_valid=state.motion_valid[slot, local],
            motion_origin=MotionOriginCode(int(state.motion_origin[slot, local].item())),
            motion_time_basis=MotionTimeBasisCode(
                int(state.motion_time_basis[slot, local].item())
            ),
        )
        return self.update_values(
            prior,
            evidence,
            index,
            assignment_weight=assignment_weight,
        )

    def update_values(
        self,
        prior: HypothesisValues,
        evidence: AlignedEvidenceSet,
        index: int,
        *,
        assignment_weight: torch.Tensor | None = None,
    ) -> HypothesisValues:
        """Update an already-materialized prior, enabling multiple same-step sources."""

        embedding, semantic, belief = self._learned_values(
            evidence,
            index,
            prior.embedding,
            prior.semantic,
            prior.belief_logit,
            assignment_weight,
        )
        geometry_kind = prior.geometry_kind
        geometry_parameters = prior.geometry_parameters.clone()
        geometry_valid = prior.geometry_parameter_valid.clone()
        covariance = prior.model_covariance.clone()
        covariance_valid = prior.model_covariance_valid
        evidence_covariance, evidence_covariance_valid = _evidence_model_covariance(
            evidence, index, epsilon=self.config.covariance_epsilon
        )
        incoming_kind = WorldGeometryKindCode(
            int(evidence.ledger_geometry.kind[index].item())
        )
        prior_kind = WorldGeometryKindCode(geometry_kind)
        if (
            incoming_kind in (
                WorldGeometryKindCode.CARTESIAN_REGION,
                WorldGeometryKindCode.TRAJECTORY_POINT_STATE,
            )
            and prior_kind in (
                WorldGeometryKindCode.CARTESIAN_REGION,
                WorldGeometryKindCode.TRAJECTORY_POINT_STATE,
            )
            and bool(evidence.ledger_geometry.parameter_valid[index, :3].all().item())
            and bool(geometry_valid[:3].all().item())
        ):
            if covariance_valid and evidence_covariance_valid:
                updated_position, covariance = _information_model_update(
                    geometry_parameters[:3],
                    covariance,
                    evidence.ledger_geometry.parameters[index, :3],
                    evidence_covariance,
                    epsilon=self.config.covariance_epsilon,
                )
            else:
                # Learned residual weights are not physical sensor precisions.
                # A bounded support-score interpolation is explicitly model belief.
                weight = evidence.evidence_strength[index].to(torch.float64).clamp(0.0, 1.0)
                updated_position = (
                    (1.0 - weight) * geometry_parameters[:3]
                    + weight * evidence.ledger_geometry.parameters[index, :3]
                )
                if evidence_covariance_valid:
                    covariance = evidence_covariance
                    covariance_valid = True
            # ``updated_position`` depends on the differentiable prefix view of
            # ``geometry_parameters``.  Reconstruct the row out of place so
            # autograd never observes that saved view being overwritten.
            geometry_parameters = torch.cat(
                (
                    updated_position.to(dtype=geometry_parameters.dtype),
                    geometry_parameters[3:],
                ),
                dim=0,
            )
        physical_covariance = prior.source_physical_covariance.clone()
        physical_known = prior.source_physical_covariance_known
        incoming_physical, incoming_physical_known = _evidence_source_covariance(
            evidence, index
        )
        if not physical_known and incoming_physical_known:
            physical_covariance = incoming_physical
            physical_known = True
        motion = prior.motion.clone()
        motion_valid = prior.motion_valid.clone()
        motion_origin = prior.motion_origin
        time_basis = prior.motion_time_basis
        incoming_motion = _trajectory_motion(evidence, index)
        if bool(incoming_motion[1].any().item()):
            motion, motion_valid, motion_origin, time_basis = incoming_motion
        return HypothesisValues(
            embedding=embedding,
            semantic=semantic,
            belief_logit=belief,
            geometry_kind=geometry_kind,
            geometry_parameters=geometry_parameters,
            geometry_parameter_valid=geometry_valid,
            uncertainty_kind=prior.uncertainty_kind,
            uncertainty_parameters=(
                evidence.uncertainty.ledger_learned_parameters[index].clone()
                if bool(evidence.uncertainty.ledger_learned_parameter_valid[index].any().item())
                else prior.uncertainty_parameters.clone()
            ),
            uncertainty_parameter_valid=(
                evidence.uncertainty.ledger_learned_parameter_valid[index].clone()
                if bool(evidence.uncertainty.ledger_learned_parameter_valid[index].any().item())
                else prior.uncertainty_parameter_valid.clone()
            ),
            model_covariance=covariance,
            model_covariance_valid=covariance_valid,
            source_physical_covariance=physical_covariance,
            source_physical_covariance_known=physical_known,
            motion=motion,
            motion_valid=motion_valid,
            motion_origin=motion_origin,
            motion_time_basis=time_basis,
        )


__all__ = ["HypothesisValues", "WorldHypothesisUpdater"]
