"""GeoProof-specific task-independent foundation objectives."""

from __future__ import annotations

from collections import defaultdict
import math

import torch
from torch import nn
import torch.nn.functional as F

from geoproof.composed_evidence.types import (
    AgentEvidenceSet,
    CandidateSupportRelationCode,
)
from geoproof.exceptions import ContractValidationError
from geoproof.model_input.identity import stable_digest
from geoproof.neural.types import EvidenceModalityCode
from geoproof.neural.functional import vector_dot
from geoproof.training.objectives.base import FoundationObjective
from geoproof.training.types import (
    LossDisposition,
    ObjectiveContext,
    ObjectiveDeclaration,
    TemporalTransitionDescriptor,
    TransitionTimingBasis,
)
from geoproof.world_ledger.types import (
    AlignedEvidenceSet,
    AssignmentRouteCode,
    CandidateRelationCode,
    ConflictStateCode,
    HypothesisLifecycleCode,
    WorldLedgerState,
)


UNCERTAINTY_SCALE_REGULARIZER_VERSION = (
    "geoproof-learned-covariance-log-scale-regularizer-v2"
)
UNCERTAINTY_LOG_SCALE_BOUND = 4.0
UNCERTAINTY_NLL_DIAGONAL_FLOOR = math.exp(-UNCERTAINTY_LOG_SCALE_BOUND)
UNCERTAINTY_NLL_TARGET_DIAGONAL_MULTIPLIER = 1.0
UNCERTAINTY_NLL_MINIMUM_RESIDUAL_M = 2.0
UNCERTAINTY_NLL_MAXIMUM_RESIDUAL_M = 8.0
UNCERTAINTY_NLL_ELIGIBILITY_POLICY_ID = (
    "geoproof-learned-covariance-object-scale-curriculum-v2"
)

AUXILIARY_GEOMETRY_NORMALIZATION_POLICY_ID = (
    "geoproof-scene-centered-rms-geometry-v1"
)
AUXILIARY_GEOMETRY_SCALE_FLOOR_M = 1.0

TEMPORAL_GEOMETRY_SCALE_FLOOR = 1.0e-3
SOURCE_REMOVAL_RESPONSE_MARGIN = 0.05
CONFLICT_SEPARATION_MARGIN = 1.0

EVIDENCE_STRENGTH_PROXY_VERSION = "geoproof-structural-evidence-strength-proxy-v1"


def _uncertainty_nll_eligibility_radius_m(
    target_box: torch.Tensor,
) -> tuple[float, float]:
    """Return a detached, object-scale NLL gate for one canonical target box.

    Localization objectives may continue to use distant assignments while the
    detector is immature. Such assignments are not valid observations of
    aleatoric covariance, however. The covariance objective therefore uses one
    target-box diagonal as its curriculum radius, bounded away from both zero
    and scene-scale matching distances.
    """

    if target_box.ndim != 1 or target_box.numel() < 6:
        raise ContractValidationError(
            "Learned-uncertainty target box is malformed"
        )
    dimensions = target_box[3:6].detach().to(dtype=torch.float32)
    if not bool(torch.isfinite(dimensions).all().item()) or not bool(
        (dimensions > 0.0).all().item()
    ):
        raise ContractValidationError(
            "Learned-uncertainty target dimensions must be finite and positive"
        )
    target_diagonal = float(torch.linalg.vector_norm(dimensions).item())
    if not math.isfinite(target_diagonal) or target_diagonal <= 0.0:
        raise ContractValidationError(
            "Learned-uncertainty target diagonal is invalid"
        )
    eligibility_radius = min(
        UNCERTAINTY_NLL_MAXIMUM_RESIDUAL_M,
        max(
            UNCERTAINTY_NLL_MINIMUM_RESIDUAL_M,
            target_diagonal * UNCERTAINTY_NLL_TARGET_DIAGONAL_MULTIPLIER,
        ),
    )
    return target_diagonal, eligibility_radius


def _exact_term_weights(
    declaration: ObjectiveDeclaration,
    expected_terms: tuple[str, ...],
) -> dict[str, float]:
    """Bind a task-independent implementation to every declared loss term."""

    configured = dict(declaration.term_weights)
    if declaration.output_terms != expected_terms or tuple(configured) != expected_terms:
        raise ContractValidationError(
            f"{declaration.objective_id} task-independent term-set mismatch; "
            f"expected={expected_terms}, declared={declaration.output_terms}, "
            f"configured={tuple(configured)}"
        )
    return configured


def _mean(values: list[torch.Tensor]) -> torch.Tensor:
    if not values:
        raise ValueError("Cannot reduce an empty objective unit")
    return torch.stack([value.to(torch.float32) for value in values]).mean()


def _diagnostic_distribution(values: list[float]) -> dict[str, float | int | None]:
    """Return a compact finite-only summary for opt-in forensic telemetry."""

    if any(not math.isfinite(value) for value in values):
        raise ContractValidationError("Objective forensic telemetry is non-finite")
    if not values:
        return {
            "count": 0,
            "minimum": None,
            "maximum": None,
            "mean": None,
            "mean_absolute": None,
            "maximum_absolute": None,
        }
    absolute = [abs(value) for value in values]
    return {
        "count": len(values),
        "minimum": min(values),
        "maximum": max(values),
        "mean": sum(values) / len(values),
        "mean_absolute": sum(absolute) / len(absolute),
        "maximum_absolute": max(absolute),
    }


def _evidence_lookup(
    context: ObjectiveContext, sample: int
) -> dict[str, tuple[AlignedEvidenceSet, int]]:
    lookup: dict[str, tuple[AlignedEvidenceSet, int]] = {}
    for evidence in (
        context.full_view.dynamic[sample],
        context.full_view.context[sample],
        context.full_view.summary[sample],
    ):
        if evidence is None:
            continue
        for index, lineage in enumerate(evidence.lineage):
            lookup[lineage.stable_evidence_uid] = (evidence, index)
    return lookup


def _state_pool(state: WorldLedgerState) -> torch.Tensor | None:
    values = state.embeddings[state.hypothesis_valid]
    return values.mean(dim=0) if values.numel() else None


def _hypothesis_support_uids(
    state: WorldLedgerState, slot: int, hypothesis: int
) -> tuple[str, ...]:
    flat = slot * state.hypothesis_valid.shape[1] + hypothesis
    start = int(state.support_graph.offsets[flat].item())
    end = int(state.support_graph.offsets[flat + 1].item())
    return tuple(
        state.support_graph.evidence_lineage[int(index.item())].stable_evidence_uid
        for index in state.support_graph.evidence_lineage_index[start:end]
    )


def _masked_uids_by_sequence(context: ObjectiveContext) -> dict[str, set[str]]:
    masked: dict[str, set[str]] = defaultdict(set)
    for record in context.mask_records:
        masked[record.sequence_uid].add(record.stable_evidence_uid)
    return masked


def _shared_support_correspondence(
    full: WorldLedgerState,
    partial: WorldLedgerState,
    slot: int,
    hypothesis: int,
    removed_uids: set[str],
) -> tuple[int, int, tuple[str, ...]] | None:
    """Resolve a partial hypothesis only through shared surviving provenance.

    Geometry is deliberately absent from this correspondence.  A partial
    hypothesis with no common surviving structural support can never become a
    target merely because it happens to be spatially close.
    """

    remaining = set(_hypothesis_support_uids(full, slot, hypothesis)) - removed_uids
    if not remaining:
        return None
    candidates: list[tuple[int, float, str, int, int, tuple[str, ...]]] = []
    for candidate_slot, candidate_hypothesis in torch.nonzero(
        partial.hypothesis_valid, as_tuple=False
    ):
        candidate_slot_index = int(candidate_slot.item())
        candidate_hypothesis_index = int(candidate_hypothesis.item())
        candidate_support = set(
            _hypothesis_support_uids(
                partial, candidate_slot_index, candidate_hypothesis_index
            )
        )
        shared = tuple(sorted(remaining & candidate_support))
        if not shared:
            continue
        union_size = len(remaining | candidate_support)
        jaccard = len(shared) / max(union_size, 1)
        uid = (
            partial.hypothesis_uid_table[candidate_slot_index][candidate_hypothesis_index]
            or ""
        )
        candidates.append(
            (
                len(shared),
                jaccard,
                uid,
                candidate_slot_index,
                candidate_hypothesis_index,
                shared,
            )
        )
    if not candidates:
        return None
    # Deterministic maximum shared support/Jaccard, then stable UID ordering.
    candidates.sort(key=lambda item: (-item[0], -item[1], item[2], item[3], item[4]))
    selected = candidates[0]
    return selected[3], selected[4], selected[5]


def _transition_by_sequence(
    context: ObjectiveContext,
) -> dict[str, TemporalTransitionDescriptor]:
    result: dict[str, TemporalTransitionDescriptor] = {}
    for descriptor in context.temporal_transitions:
        if descriptor.sequence_uid in result:
            raise ValueError("Duplicate temporal transition descriptor")
        result[descriptor.sequence_uid] = descriptor
    return result


def _recorded_perturbation(
    values: torch.Tensor, *, deterministic_seed: int, magnitude: float
) -> torch.Tensor:
    """Portable deterministic perturbation with no unrecorded random state."""

    index = torch.arange(
        values.numel(), dtype=torch.float32, device=values.device
    ).reshape(values.shape)
    phase = float(deterministic_seed % 1_000_003) * 0.000_001
    return float(magnitude) * torch.sin(index * 0.017 + phase + 0.31)


def _geometry_normalization(
    state: WorldLedgerState,
) -> tuple[torch.Tensor, torch.Tensor, int] | None:
    """Return a detached, translation-invariant metric frame for one state."""

    center_valid = (
        state.hypothesis_valid
        & state.geometry.parameter_valid[..., :3].all(dim=-1)
    )
    centers = state.geometry.parameters[..., :3][center_valid].detach().to(
        torch.float64
    )
    if centers.numel() == 0:
        return None
    if not bool(torch.isfinite(centers).all().item()):
        raise ContractValidationError(
            "Auxiliary geometry normalization received non-finite world centers"
        )
    anchor = centers.mean(dim=0)
    centered = centers - anchor
    scale = torch.sqrt(centered.square().sum(dim=-1).mean()).clamp_min(
        AUXILIARY_GEOMETRY_SCALE_FLOOR_M
    )
    return anchor, scale, int(centers.shape[0])


def _normalized_geometry_target(
    parameters: torch.Tensor,
    parameter_valid: torch.Tensor,
    normalization: tuple[torch.Tensor, torch.Tensor, int] | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Center/scale positional fields while retaining non-positional fields."""

    target = parameters.detach().to(torch.float64).clone()
    valid = parameter_valid.detach().to(dtype=torch.bool).clone()
    if target.shape != valid.shape or target.ndim != 1 or target.shape[0] < 3:
        raise ContractValidationError(
            "Auxiliary geometry target and validity shapes are incompatible"
        )
    if normalization is None:
        # There is no physically meaningful origin available.  Continue to
        # train valid shape/direction fields, but never regress raw absolute
        # coordinates without a sample-local metric frame.
        valid[:3] = False
        return target.to(torch.float32), valid
    anchor, scale, _ = normalization
    anchor = anchor.to(device=target.device, dtype=torch.float64)
    scale = scale.to(device=target.device, dtype=torch.float64)
    target[:3] = (target[:3] - anchor) / scale
    return target.to(torch.float32), valid


def _geometry_normalization_diagnostics(
    normalizations: dict[
        int, tuple[torch.Tensor, torch.Tensor, int] | None
    ],
) -> list[dict[str, object]]:
    result: list[dict[str, object]] = []
    for sample in sorted(normalizations):
        normalization = normalizations[sample]
        if normalization is None:
            result.append(
                {
                    "sample_index": sample,
                    "valid_center_count": 0,
                    "anchor_xyz": None,
                    "scale_m": None,
                }
            )
            continue
        anchor, scale, count = normalization
        result.append(
            {
                "sample_index": sample,
                "valid_center_count": count,
                "anchor_xyz": [
                    float(value)
                    for value in anchor.to(device="cpu", dtype=torch.float64).tolist()
                ],
                "scale_m": float(
                    scale.to(device="cpu", dtype=torch.float64).item()
                ),
            }
        )
    return result


class MaskedEvidenceReconstructionObjective(FoundationObjective):
    _TERMS = (
        "masked_representation_reconstruction",
        "masked_geometry_reconstruction",
    )

    def __init__(self, declaration: ObjectiveDeclaration, embedding_dim: int = 512) -> None:
        super().__init__(declaration)
        self.term_weights = _exact_term_weights(declaration, self._TERMS)
        # Evidence modality masks are bitfields over codes 1..5, hence the
        # complete collision-free domain is [0, 63].
        self.modality_embedding = nn.Embedding(64, 32)
        self.decoder = nn.Sequential(
            nn.LayerNorm(embedding_dim + 32),
            nn.Linear(embedding_dim + 32, embedding_dim),
            nn.GELU(),
            nn.Linear(embedding_dim, embedding_dim),
        )
        self.geometry_decoder = nn.Linear(embedding_dim + 32, 16)

        self._diagnostics_enabled = False
        self._last_diagnostics: dict[str, object] = {}

    def enable_diagnostics(self, enabled: bool = True) -> None:
        self._diagnostics_enabled = enabled
        if not enabled:
            self._last_diagnostics = {}

    @property
    def last_diagnostics(self) -> dict[str, object]:
        return dict(self._last_diagnostics)

    def forward(self, context: ObjectiveContext):
        self._last_diagnostics = {}
        if context.partial_view is None or not context.mask_records:
            return self.inactive(context, LossDisposition.TRAINING_MASK_REQUIRED)
        active = self.active_sample_mask(context, require_training_mask=True)
        sequence_to_sample = {
            state.sequence_uid: index
            for index, state in enumerate(context.full_view.world.states)
        }
        losses_by_sample: dict[int, list[torch.Tensor]] = defaultdict(list)
        count = 0
        consumed: list[str] = []
        lookups: dict[int, dict[str, tuple[AlignedEvidenceSet, int]]] = {}
        representation_losses: list[float] = []
        geometry_losses: list[float] = []
        geometry_targets: list[float] = []
        geometry_predictions: list[float] = []
        geometry_residuals: list[float] = []
        worst_geometry_row: dict[str, object] | None = None
        normalizations: dict[
            int, tuple[torch.Tensor, torch.Tensor, int] | None
        ] = {}
        for record in context.mask_records:
            sample = sequence_to_sample.get(record.sequence_uid)
            if sample is None or not bool(active[sample].item()):
                continue
            pool = _state_pool(context.partial_view.world.states[sample])
            if pool is None:
                continue
            if sample not in normalizations:
                normalizations[sample] = _geometry_normalization(
                    context.partial_view.world.states[sample]
                )
            lookup = lookups.setdefault(sample, _evidence_lookup(context, sample))
            target_item = lookup.get(record.stable_evidence_uid)
            if target_item is None:
                continue
            evidence, index = target_item
            target = evidence.embeddings[index].detach().to(dtype=pool.dtype)
            modality_index = int(record.source_modality_mask)
            if not 0 <= modality_index < self.modality_embedding.num_embeddings:
                raise ContractValidationError(
                    "Masked-evidence modality bitfield is outside the versioned domain"
                )
            modality = self.modality_embedding(
                torch.tensor(modality_index, device=pool.device)
            )
            decoder_input = torch.cat((pool, modality), dim=-1)
            prediction = self.decoder(decoder_input)
            representation_loss = F.mse_loss(
                prediction.to(torch.float32), target.to(torch.float32), reduction="sum"
            ) / target.numel()
            representation_loss = representation_loss + (
                1.0
                - F.cosine_similarity(
                    prediction.to(torch.float32).unsqueeze(0),
                    target.to(torch.float32).unsqueeze(0),
                )[0]
            )
            if self._diagnostics_enabled:
                representation_losses.append(
                    float(representation_loss.detach().to(torch.float32).item())
                )
            loss = (
                self.term_weights["masked_representation_reconstruction"]
                * representation_loss
            )
            geometry_target, geometry_valid = _normalized_geometry_target(
                evidence.ledger_geometry.parameters[index],
                evidence.ledger_geometry.parameter_valid[index],
                normalizations[sample],
            )
            if bool(geometry_valid.any().item()):
                geometry_prediction = self.geometry_decoder(decoder_input).to(
                    torch.float32
                )
                geometry_loss = F.smooth_l1_loss(
                    geometry_prediction[geometry_valid],
                    geometry_target[geometry_valid],
                    reduction="mean",
                )
                loss = loss + (
                    self.term_weights["masked_geometry_reconstruction"]
                    * geometry_loss
                )
                if self._diagnostics_enabled:
                    detached_prediction = geometry_prediction[
                        geometry_valid
                    ].detach().to(dtype=torch.float32, device="cpu")
                    detached_target = geometry_target[geometry_valid].detach().to(
                        dtype=torch.float32, device="cpu"
                    )
                    detached_residual = detached_prediction - detached_target
                    prediction_values = [
                        float(value) for value in detached_prediction.tolist()
                    ]
                    target_values = [float(value) for value in detached_target.tolist()]
                    residual_values = [
                        float(value) for value in detached_residual.tolist()
                    ]
                    geometry_losses.append(
                        float(geometry_loss.detach().to(torch.float32).item())
                    )
                    geometry_predictions.extend(prediction_values)
                    geometry_targets.extend(target_values)
                    geometry_residuals.extend(residual_values)
                    maximum_absolute_residual = max(
                        abs(value) for value in residual_values
                    )
                    if (
                        worst_geometry_row is None
                        or maximum_absolute_residual
                        > float(worst_geometry_row["maximum_absolute_residual"])
                    ):
                        worst_geometry_row = {
                            "sample_index": sample,
                            "sample_uid": context.supervision.sample_uids[sample],
                            "stable_evidence_uid": record.stable_evidence_uid,
                            "geometry_kind": int(
                                evidence.ledger_geometry.kind[index].item()
                            ),
                            "valid_parameter_indices": [
                                int(value)
                                for value in torch.nonzero(
                                    geometry_valid, as_tuple=False
                                )
                                .flatten()
                                .to(device="cpu")
                                .tolist()
                            ],
                            "prediction": prediction_values,
                            "target": target_values,
                            "residual": residual_values,
                            "maximum_absolute_residual": maximum_absolute_residual,
                        }
            losses_by_sample[sample].append(loss)
            count += 1
            consumed.append(record.stable_evidence_uid)
        if self._diagnostics_enabled:
            self._last_diagnostics = {
                "policy_id": "geoproof-masked-reconstruction-internal-forensics-v2",
                "geometry_target_space": (
                    AUXILIARY_GEOMETRY_NORMALIZATION_POLICY_ID
                ),
                "geometry_normalization": _geometry_normalization_diagnostics(
                    normalizations
                ),
                "masked_unit_count": count,
                "representation_loss": _diagnostic_distribution(
                    representation_losses
                ),
                "geometry_loss": _diagnostic_distribution(geometry_losses),
                "geometry_target": _diagnostic_distribution(geometry_targets),
                "geometry_prediction": _diagnostic_distribution(
                    geometry_predictions
                ),
                "geometry_residual": _diagnostic_distribution(geometry_residuals),
                "worst_geometry_row": worst_geometry_row,
            }
        return self.hierarchical_result(
            context,
            [_mean(losses_by_sample[sample]) for sample in sorted(losses_by_sample)],
            valid_count=count,
            consumed_uids=tuple(consumed),
        )


class FullPartialWorldConsistencyObjective(FoundationObjective):
    _TERMS = (
        "retained_support_world_consistency",
        "removed_exclusive_support_nonforcing",
    )

    def __init__(self, declaration: ObjectiveDeclaration) -> None:
        super().__init__(declaration)
        self.term_weights = _exact_term_weights(declaration, self._TERMS)
        if self.term_weights["removed_exclusive_support_nonforcing"] != 0.0:
            raise ContractValidationError(
                "removed_exclusive_support_nonforcing is an exclusion rule and must "
                "have zero loss weight"
            )

    def forward(self, context: ObjectiveContext):
        if context.partial_view is None:
            return self.inactive(context, LossDisposition.TRAINING_MASK_REQUIRED)
        active = self.active_sample_mask(context, require_training_mask=True)
        masked = _masked_uids_by_sequence(context)
        sample_losses: list[torch.Tensor] = []
        count = 0
        consumed: list[str] = []
        for sample, (full, partial) in enumerate(
            zip(context.full_view.world.states, context.partial_view.world.states, strict=True)
        ):
            if not bool(active[sample].item()):
                continue
            relation_losses: list[torch.Tensor] = []
            removed = masked.get(full.sequence_uid, set())
            for slot, hypothesis in torch.nonzero(full.hypothesis_valid, as_tuple=False):
                slot_index = int(slot.item())
                hypothesis_index = int(hypothesis.item())
                correspondence = _shared_support_correspondence(
                    full, partial, slot_index, hypothesis_index, removed
                )
                if correspondence is None:
                    continue
                target_slot, target_hypothesis, shared = correspondence
                left = (
                    full.embeddings[slot_index, hypothesis_index]
                    .detach()
                    .to(torch.float32)
                )
                right = partial.embeddings[target_slot, target_hypothesis].to(torch.float32)
                loss = 1.0 - F.cosine_similarity(
                    left.unsqueeze(0), right.unsqueeze(0)
                )[0]
                geometry_valid = bool(
                    full.geometry.parameter_valid[slot_index, hypothesis_index, :3]
                    .all()
                    .item()
                    and partial.geometry.parameter_valid[
                        target_slot, target_hypothesis, :3
                    ]
                    .all()
                    .item()
                )
                if geometry_valid:
                    loss = loss + 0.1 * F.smooth_l1_loss(
                        full.geometry.parameters[
                            slot_index, hypothesis_index, :3
                        ].detach().to(torch.float32),
                        partial.geometry.parameters[
                            target_slot, target_hypothesis, :3
                        ].to(torch.float32),
                        reduction="sum",
                    )
                relation_losses.append(
                    self.term_weights["retained_support_world_consistency"] * loss
                )
                count += 1
                consumed.extend(shared)
            if relation_losses:
                sample_losses.append(_mean(relation_losses))
        return self.hierarchical_result(
            context,
            sample_losses,
            valid_count=count,
            consumed_uids=tuple(consumed),
        )


class CrossModalLocalConsistencyObjective(FoundationObjective):
    _TERMS = (
        "compatible_region_embedding",
        "modality_identity_preservation",
    )

    def __init__(self, declaration: ObjectiveDeclaration, embedding_dim: int = 512) -> None:
        super().__init__(declaration)
        self.term_weights = _exact_term_weights(declaration, self._TERMS)
        self.camera_projection = nn.Linear(embedding_dim, 128)
        self.lidar_projection = nn.Linear(embedding_dim, 128)
        self.modality_classifier = nn.Linear(128, 2)

    def _physical_correspondences(
        self,
        composed: AgentEvidenceSet,
    ) -> list[
        tuple[int, list[tuple[torch.Tensor, torch.Tensor, str, str]]]
    ]:
        """Resolve only M2B geometry-gated raw camera/LiDAR pairs.

        The M2B token UID binds the exact query anchor and its CSR edge records
        bind geometry-compatible candidates.  M2C hypothesis assignment is
        deliberately absent: new-birth hypotheses do not yet own a stable
        identity and are not a camera/LiDAR correspondence primitive.
        """

        evidence = composed.agent_evidence
        if (
            len(evidence.upstream_set_names) < 2
            or evidence.upstream_set_names[:2] != ("camera", "lidar")
        ):
            raise ContractValidationError(
                "Physical cross-modal evidence lacks canonical camera/LiDAR sets"
            )
        # Metadata is bounded by the frozen M2A/M2B capacities.  Copy it once
        # so the Python provenance walk does not force one XPU synchronization
        # per CSR edge.
        support_offsets = tuple(
            int(value) for value in evidence.support_offsets.detach().cpu().tolist()
        )
        support_set_indices = tuple(
            int(value)
            for value in evidence.support_set_index.detach().cpu().tolist()
        )
        if any(value not in (0, 1) for value in support_set_indices):
            raise ContractValidationError(
                "Physical cross-modal evidence references a non-agent M2A set"
            )
        support_token_indices = tuple(
            int(value)
            for value in evidence.support_token_index.detach().cpu().tolist()
        )
        support_relations = tuple(
            int(value) for value in evidence.support_relation.detach().cpu().tolist()
        )
        composed_root_indices = tuple(
            int(value) for value in evidence.root_index.detach().cpu().tolist()
        )
        upstream_metadata: list[dict[str, object]] = []
        for set_index, tokens in enumerate(evidence.upstream_sets[:2]):
            source_indices = tuple(
                int(value) for value in tokens.source_index.detach().cpu().tolist()
            )
            source_calibration_valid = tuple(
                bool(value)
                for value in (
                    tokens.source_geometry.source_to_agent_valid
                    .detach()
                    .cpu()
                    .tolist()
                )
            )
            source_ordinals: list[int] = []
            source_counts: dict[int, int] = defaultdict(int)
            for source_index in source_indices:
                source_ordinals.append(source_counts[source_index])
                source_counts[source_index] += 1
            upstream_offsets = tuple(
                int(value)
                for value in tokens.support_offsets.detach().cpu().tolist()
            )
            upstream_elements = tuple(
                int(value)
                for value in tokens.support_element_index.detach().cpu().tolist()
            )
            stable_uids: list[str] = []
            for token_index, source_index in enumerate(source_indices):
                source = tokens.sources[source_index]
                stable_key = (
                    evidence.upstream_set_names[set_index],
                    source.canonical_source_uid,
                    source_ordinals[token_index],
                    upstream_elements[
                        upstream_offsets[token_index] : upstream_offsets[
                            token_index + 1
                        ]
                    ],
                )
                stable_uids.append(
                    "geoproof-m2a-token-v1:" + stable_digest(stable_key)
                )
            upstream_metadata.append(
                {
                    "valid": tuple(
                        bool(value) for value in tokens.valid.detach().cpu().tolist()
                    ),
                    "sample_index": tuple(
                        int(value)
                        for value in tokens.sample_index.detach().cpu().tolist()
                    ),
                    "time_index": tuple(
                        int(value)
                        for value in tokens.time_index.detach().cpu().tolist()
                    ),
                    "time_index_valid": tuple(
                        bool(value)
                        for value in tokens.time_index_valid.detach().cpu().tolist()
                    ),
                    "agent_index": tuple(
                        int(value)
                        for value in tokens.agent_index.detach().cpu().tolist()
                    ),
                    "agent_valid": tuple(
                        bool(value)
                        for value in tokens.agent_valid.detach().cpu().tolist()
                    ),
                    "modality": tuple(
                        int(value)
                        for value in tokens.source_modality.detach().cpu().tolist()
                    ),
                    "calibration_valid": tuple(
                        source_calibration_valid[source_index]
                        for source_index in source_indices
                    ),
                    "stable_uid": tuple(stable_uids),
                }
            )

        def validated_route(
            set_index: int, token_index: int, root: object
        ) -> tuple[torch.Tensor, int, str, bool]:
            tokens = evidence.upstream_sets[set_index]
            metadata = upstream_metadata[set_index]
            if (
                not metadata["valid"][token_index]
                or metadata["sample_index"][token_index] != root.sample_index
                or not metadata["time_index_valid"][token_index]
                or metadata["time_index"][token_index] != root.time_index
                or not metadata["agent_valid"][token_index]
                or metadata["agent_index"][token_index] != root.agent_index
            ):
                raise ContractValidationError(
                    "Cross-modal M2A route disagrees with its physical agent/time root"
                )
            return (
                tokens.embeddings[token_index],
                metadata["modality"][token_index],
                metadata["stable_uid"][token_index],
                metadata["calibration_valid"][token_index],
            )

        groups: list[
            tuple[int, list[tuple[torch.Tensor, torch.Tensor, str, str]]]
        ] = []
        camera_code = int(EvidenceModalityCode.CAMERA)
        lidar_code = int(EvidenceModalityCode.LIDAR)
        for root_index, root in enumerate(composed.agent_roots):
            if root.token_count == 0:
                continue
            seen_pairs: set[tuple[str, str]] = set()
            root_pairs: list[tuple[torch.Tensor, torch.Tensor, str, str]] = []
            for local_slot in range(root.token_count):
                composed_index = root.token_start + local_slot
                if composed_root_indices[composed_index] != root_index:
                    raise ContractValidationError(
                        "Physical composed token disagrees with its agent root"
                    )
                expected_prefix = f"{root.root_uid}:slot:{local_slot:03d}:anchor:"
                composed_uid = evidence.token_uid_table[composed_index]
                if not composed_uid.startswith(expected_prefix):
                    raise ContractValidationError(
                        "Physical composed token lacks its canonical M2A anchor binding"
                    )
                anchor_execution_uid = composed_uid[len(expected_prefix) :]
                start = support_offsets[composed_index]
                end = support_offsets[composed_index + 1]
                anchor_matches = [
                    (
                        support_set_indices[edge],
                        support_token_indices[edge],
                    )
                    for edge in range(start, end)
                    if support_relations[edge]
                    == int(CandidateSupportRelationCode.EXACT_ROUTED_CANDIDATE)
                    and evidence.upstream_sets[
                        support_set_indices[edge]
                    ].token_uid_table[support_token_indices[edge]]
                    == anchor_execution_uid
                ]
                if len(anchor_matches) != 1:
                    raise ContractValidationError(
                        "Physical composed token has no unique exact M2A anchor"
                    )
                anchor_set_index, anchor_index = anchor_matches[0]
                (
                    anchor,
                    anchor_modality,
                    anchor_stable_uid,
                    anchor_calibration_valid,
                ) = validated_route(
                    anchor_set_index, anchor_index, root
                )
                if anchor_modality not in {camera_code, lidar_code}:
                    continue
                for edge in range(start, end):
                    if support_relations[edge] != int(
                        CandidateSupportRelationCode.CONSERVATIVE_GEOMETRIC_CANDIDATE
                    ):
                        continue
                    set_index = support_set_indices[edge]
                    token_index = support_token_indices[edge]
                    (
                        candidate,
                        candidate_modality,
                        candidate_stable_uid,
                        candidate_calibration_valid,
                    ) = validated_route(set_index, token_index, root)
                    if {anchor_modality, candidate_modality} != {
                        camera_code,
                        lidar_code,
                    }:
                        continue
                    if not (
                        anchor_calibration_valid and candidate_calibration_valid
                    ):
                        raise ContractValidationError(
                            "Cross-modal M2B relation lacks valid calibration"
                        )
                    if anchor_modality == camera_code:
                        camera, camera_uid = anchor, anchor_stable_uid
                        lidar, lidar_uid = candidate, candidate_stable_uid
                    else:
                        camera, camera_uid = candidate, candidate_stable_uid
                        lidar, lidar_uid = anchor, anchor_stable_uid
                    pair = (camera_uid, lidar_uid)
                    if pair in seen_pairs:
                        continue
                    seen_pairs.add(pair)
                    root_pairs.append(
                        (
                            camera,
                            lidar,
                            camera_uid,
                            lidar_uid,
                        )
                    )
            if root_pairs:
                groups.append((root.sample_index, root_pairs))
        return groups

    def forward(self, context: ObjectiveContext):
        active = self.active_sample_mask(context)
        agent_time_losses: list[torch.Tensor] = []
        count = 0
        consumed: list[str] = []
        if not bool(active.any().item()):
            return self.inactive(context, LossDisposition.NO_VALID_TARGET)
        composed = context.full_view.composed_evidence
        if composed is not None and not isinstance(composed, AgentEvidenceSet):
            return self.inactive(context, LossDisposition.INPUT_TYPE_UNAVAILABLE)
        if composed is None:
            return self.inactive(context, LossDisposition.INPUT_TYPE_UNAVAILABLE)
        for sample, group in self._physical_correspondences(composed):
            if sample < 0 or sample >= len(context.full_view.world.states):
                raise ContractValidationError(
                    "Cross-modal physical root sample index is out of range"
                )
            if not bool(active[sample].item()):
                continue
            cameras = torch.stack([row[0] for row in group]).to(torch.float32)
            lidars = torch.stack([row[1] for row in group]).to(torch.float32)
            left = F.normalize(self.camera_projection(cameras), dim=-1)
            right = F.normalize(self.lidar_projection(lidars), dim=-1)
            alignment = 1.0 - (left * right).sum(dim=-1)
            modality_logits = self.modality_classifier(
                torch.stack((left, right), dim=1)
            ).to(torch.float32)
            probabilities = torch.softmax(modality_logits, dim=-1)
            modality_targets = torch.eye(
                2, dtype=torch.float32, device=probabilities.device
            ).unsqueeze(0)
            # Brier loss is bounded and prevents the aligned space from
            # erasing camera/LiDAR identity completely.
            modality_preservation = (
                probabilities - modality_targets
            ).square().mean(dim=(1, 2))
            relation_losses = (
                self.term_weights["compatible_region_embedding"] * alignment
                + self.term_weights["modality_identity_preservation"]
                * modality_preservation
            )
            agent_time_losses.append(relation_losses.mean())
            count += len(group)
            for _camera, _lidar, camera_uid, lidar_uid in group:
                consumed.extend((camera_uid, lidar_uid))
        return self.hierarchical_result(
            context,
            agent_time_losses,
            valid_count=count,
            consumed_uids=tuple(consumed),
        )


class CrossAgentWorldConsistencyObjective(FoundationObjective):
    _TERMS = ("compatible_cross_agent_belief",)

    def __init__(self, declaration: ObjectiveDeclaration, embedding_dim: int = 512) -> None:
        super().__init__(declaration)
        self.term_weights = _exact_term_weights(declaration, self._TERMS)
        self.evidence_projection = nn.Linear(embedding_dim, 128)
        self.world_projection = nn.Linear(embedding_dim, 128)

    def forward(self, context: ObjectiveContext):
        active = self.active_sample_mask(context)
        sample_losses: list[torch.Tensor] = []
        count = 0
        consumed: list[str] = []
        for sample, state in enumerate(context.full_view.world.states):
            if not bool(active[sample].item()):
                continue
            relation_losses: list[torch.Tensor] = []
            lookup = _evidence_lookup(context, sample)
            for slot, hypothesis in torch.nonzero(state.hypothesis_valid, as_tuple=False):
                slot_index = int(slot.item())
                hypothesis_index = int(hypothesis.item())
                uid = state.hypothesis_uid_table[slot_index][hypothesis_index]
                if uid is None:
                    continue
                evidence_uids = list(
                    _hypothesis_support_uids(
                        state, slot_index, hypothesis_index
                    )
                )
                by_agent: dict[
                    int, list[tuple[AlignedEvidenceSet, int]]
                ] = defaultdict(list)
                for evidence_uid in evidence_uids:
                    item = lookup.get(evidence_uid)
                    if item is None:
                        continue
                    evidence, index = item
                    if bool(evidence.source_agent_valid[index].item()):
                        by_agent[
                            int(evidence.source_agent_index[index].item())
                        ].append((evidence, index))
                if len(by_agent) < 2:
                    continue
                world = F.normalize(
                    self.world_projection(
                        state.embeddings[slot_index, hypothesis_index]
                    ).to(torch.float32),
                    dim=-1,
                )
                for values in by_agent.values():
                    source = F.normalize(
                        self.evidence_projection(
                            torch.stack(
                                [evidence.embeddings[index] for evidence, index in values]
                            ).mean(dim=0)
                        ).to(torch.float32),
                        dim=-1,
                    )
                    relation_loss = 1.0 - vector_dot(world, source)
                    geometry_centers = [
                        evidence.ledger_geometry.parameters[index, :3].to(
                            torch.float32
                        )
                        for evidence, index in values
                        if bool(
                            evidence.ledger_geometry.parameter_valid[
                                index, :3
                            ].all().item()
                        )
                    ]
                    if geometry_centers and bool(
                        state.geometry.parameter_valid[
                            slot_index, hypothesis_index, :3
                        ].all().item()
                    ):
                        relation_loss = relation_loss + 0.1 * F.smooth_l1_loss(
                            state.geometry.parameters[
                                slot_index, hypothesis_index, :3
                            ].to(torch.float32),
                            torch.stack(geometry_centers).mean(dim=0),
                            reduction="mean",
                        )
                    relation_losses.append(
                        self.term_weights["compatible_cross_agent_belief"]
                        * relation_loss
                    )
                    count += 1
                consumed.extend(evidence_uids)
            if relation_losses:
                sample_losses.append(_mean(relation_losses))
        return self.hierarchical_result(
            context,
            sample_losses,
            valid_count=count,
            consumed_uids=tuple(consumed),
        )


class TemporalWorldPredictionObjective(FoundationObjective):
    _TERMS = (
        "next_world_embedding",
        "next_geometry_state",
        "next_lifecycle_state",
    )

    def __init__(self, declaration: ObjectiveDeclaration, embedding_dim: int = 512) -> None:
        super().__init__(declaration)
        self.term_weights = _exact_term_weights(declaration, self._TERMS)
        self.precise_timing = nn.Linear(1, embedding_dim)
        self.ordinal_timing = nn.Linear(1, embedding_dim)
        self.embedding_predictor = nn.Sequential(
            nn.LayerNorm(embedding_dim),
            nn.Linear(embedding_dim, embedding_dim),
            nn.GELU(),
            nn.Linear(embedding_dim, embedding_dim),
        )
        self.geometry_predictor = nn.Linear(embedding_dim, 6)
        self.lifecycle_predictor = nn.Linear(
            embedding_dim, len(HypothesisLifecycleCode)
        )

    def _timing_condition(
        self,
        descriptor: TemporalTransitionDescriptor,
        reference: torch.Tensor,
    ) -> torch.Tensor:
        if descriptor.timing_basis is TransitionTimingBasis.PRECISE_SECONDS:
            assert descriptor.delta_seconds is not None
            # Preserve seconds in float64 until the explicit learned projection.
            value = torch.log1p(
                torch.tensor(
                    descriptor.delta_seconds,
                    dtype=torch.float64,
                    device=reference.device,
                )
            ).reshape(1, 1)
            return self.precise_timing(value.to(torch.float32))[0]
        assert descriptor.delta_steps is not None
        # Ordinal counts use a distinct path and are never converted to seconds.
        value = torch.log1p(
            torch.tensor(
                float(descriptor.delta_steps),
                dtype=torch.float32,
                device=reference.device,
            )
        ).reshape(1, 1)
        return self.ordinal_timing(value)[0]

    def forward(self, context: ObjectiveContext):
        if context.previous_world is None:
            return self.inactive(context, LossDisposition.INPUT_TYPE_UNAVAILABLE)
        active = self.active_sample_mask(context)
        if not bool(active.any().item()):
            return self.inactive(context, LossDisposition.NO_VALID_TARGET)
        previous = {state.sequence_uid: state for state in context.previous_world.states}
        transitions = _transition_by_sequence(context)
        losses_by_basis: dict[TransitionTimingBasis, list[torch.Tensor]] = defaultdict(list)
        transition_count = 0
        consumed: list[str] = []
        for sample, current in enumerate(context.full_view.world.states):
            descriptor = transitions.get(current.sequence_uid)
            if (
                not bool(active[sample].item())
                or current.sequence_uid not in previous
                or descriptor is None
            ):
                continue
            prior = previous[current.sequence_uid]
            timing = self._timing_condition(descriptor, prior.embeddings)
            prior_lookup = {
                uid: (slot, hypothesis)
                for slot, row in enumerate(prior.hypothesis_uid_table)
                for hypothesis, uid in enumerate(row)
                if uid is not None and bool(prior.hypothesis_valid[slot, hypothesis].item())
            }
            hypothesis_losses: list[torch.Tensor] = []
            for slot, row in enumerate(current.hypothesis_uid_table):
                for hypothesis, uid in enumerate(row):
                    if uid is None or uid not in prior_lookup:
                        continue
                    if not bool(current.hypothesis_valid[slot, hypothesis].item()):
                        continue
                    prior_slot, prior_hypothesis = prior_lookup[uid]
                    conditioned = (
                        prior.embeddings[prior_slot, prior_hypothesis].to(torch.float32)
                        + timing
                    )
                    prediction = self.embedding_predictor(conditioned).to(torch.float32)
                    target = current.embeddings[slot, hypothesis].detach().to(torch.float32)
                    embedding_loss = _mean(
                        [
                            F.smooth_l1_loss(prediction, target, reduction="mean"),
                            1.0
                            - F.cosine_similarity(
                                prediction.unsqueeze(0), target.unsqueeze(0)
                            )[0],
                        ]
                    )
                    terms = [
                        self.term_weights["next_world_embedding"] * embedding_loss
                    ]
                    geometry_valid = bool(
                        prior.geometry.parameter_valid[
                            prior_slot, prior_hypothesis, :3
                        ].all().item()
                        and current.geometry.parameter_valid[
                            slot, hypothesis, :3
                        ].all().item()
                    )
                    if geometry_valid:
                        geometry_parameters = self.geometry_predictor(
                            prediction
                        ).to(torch.float32)
                        mean_delta, raw_scale = geometry_parameters[:3], geometry_parameters[3:]
                        predicted_center = (
                            prior.geometry.parameters[
                                prior_slot, prior_hypothesis, :3
                            ].detach().to(torch.float32)
                            + mean_delta
                        )
                        target_center = current.geometry.parameters[
                            slot, hypothesis, :3
                        ].detach().to(torch.float32)
                        scale = (
                            F.softplus(raw_scale) + TEMPORAL_GEOMETRY_SCALE_FLOOR
                        )
                        residual = (predicted_center - target_center) / scale
                        terms.append(
                            self.term_weights["next_geometry_state"]
                            * 0.5
                            * (
                                residual.square()
                                + 2.0 * torch.log(scale)
                                + math.log(2.0 * math.pi)
                            ).mean()
                        )
                    lifecycle_target = (
                        current.lifecycle[slot, hypothesis].detach().to(torch.int64) - 1
                    ).clamp(0, len(HypothesisLifecycleCode) - 1)
                    terms.append(
                        self.term_weights["next_lifecycle_state"]
                        * F.cross_entropy(
                            self.lifecycle_predictor(prediction).reshape(1, -1),
                            lifecycle_target.reshape(1),
                        )
                    )
                    hypothesis_losses.append(torch.stack(terms).sum())
                    # The prior and current tensors share this stable semantic
                    # hypothesis UID.  Sequence/timing keys route the relation
                    # but are not additional consumed semantic artifacts.
                    consumed.append(uid)
            if hypothesis_losses:
                losses_by_basis[descriptor.timing_basis].append(
                    _mean(hypothesis_losses)
                )
                transition_count += 1
        # Regimes are normalized separately so a dense precise-time family
        # cannot dominate an ordinal-only family by transition count.
        regime_losses = [
            _mean(losses_by_basis[basis])
            for basis in sorted(losses_by_basis, key=lambda item: item.value)
        ]
        return self.hierarchical_result(
            context,
            regime_losses,
            valid_count=transition_count,
            consumed_uids=tuple(consumed),
            inactive_disposition=LossDisposition.INPUT_TYPE_UNAVAILABLE,
        )


class WorldStateDenoisingObjective(FoundationObjective):
    _TERMS = (
        "denoised_world_representation",
        "denoised_geometry",
    )

    def __init__(self, declaration: ObjectiveDeclaration, embedding_dim: int = 512) -> None:
        super().__init__(declaration)
        self.term_weights = _exact_term_weights(declaration, self._TERMS)
        self.denoiser = nn.Sequential(
            nn.LayerNorm(embedding_dim),
            nn.Linear(embedding_dim, embedding_dim),
            nn.GELU(),
            nn.Linear(embedding_dim, embedding_dim),
        )
        self.geometry_decoder = nn.Linear(embedding_dim, 3)

        self._diagnostics_enabled = False
        self._last_diagnostics: dict[str, object] = {}

    def enable_diagnostics(self, enabled: bool = True) -> None:
        self._diagnostics_enabled = enabled
        if not enabled:
            self._last_diagnostics = {}

    @property
    def last_diagnostics(self) -> dict[str, object]:
        return dict(self._last_diagnostics)

    def forward(self, context: ObjectiveContext):
        self._last_diagnostics = {}
        active = self.active_sample_mask(context)
        if not bool(active.any().item()):
            return self.inactive(context, LossDisposition.NO_VALID_TARGET)
        interventions = {
            record.sequence_uid: record
            for record in context.interventions
            if record.intervention_type == "deterministic_embedding_denoising"
            and record.target_uid == "all_valid_world_hypotheses"
        }
        sample_losses: list[torch.Tensor] = []
        count = 0
        consumed: list[str] = []
        representation_losses: list[float] = []
        geometry_losses: list[float] = []
        geometry_targets: list[float] = []
        geometry_predictions: list[float] = []
        geometry_residuals: list[float] = []
        worst_geometry_row: dict[str, object] | None = None
        normalizations: dict[
            int, tuple[torch.Tensor, torch.Tensor, int] | None
        ] = {}
        for sample, state in enumerate(context.full_view.world.states):
            if not bool(active[sample].item()):
                continue
            intervention = interventions.get(state.sequence_uid)
            if intervention is None:
                continue
            normalization = _geometry_normalization(state)
            normalizations[sample] = normalization
            embeddings = state.embeddings[state.hypothesis_valid]
            if embeddings.numel() == 0:
                continue
            noise = _recorded_perturbation(
                embeddings,
                deterministic_seed=intervention.deterministic_seed,
                magnitude=intervention.magnitude,
            )
            prediction = self.denoiser(embeddings + noise.to(embeddings.dtype))
            valid_indices = torch.nonzero(state.hypothesis_valid, as_tuple=False)
            element_losses: list[torch.Tensor] = []
            for row, (slot, hypothesis) in enumerate(valid_indices):
                representation_loss = F.smooth_l1_loss(
                    prediction[row].to(torch.float32),
                    embeddings[row].detach().to(torch.float32),
                    reduction="mean",
                )
                terms = [
                    self.term_weights["denoised_world_representation"]
                    * representation_loss
                ]
                if self._diagnostics_enabled:
                    representation_losses.append(
                        float(representation_loss.detach().to(torch.float32).item())
                    )
                slot_index = int(slot.item())
                hypothesis_index = int(hypothesis.item())
                if bool(
                    state.geometry.parameter_valid[
                        slot_index, hypothesis_index, :3
                    ].all().item()
                ):
                    geometry_prediction = self.geometry_decoder(
                        prediction[row]
                    ).to(torch.float32)
                    geometry_target, geometry_target_valid = (
                        _normalized_geometry_target(
                            state.geometry.parameters[
                                slot_index, hypothesis_index, :3
                            ],
                            state.geometry.parameter_valid[
                                slot_index, hypothesis_index, :3
                            ],
                            normalization,
                        )
                    )
                    if not bool(geometry_target_valid.all().item()):
                        raise ContractValidationError(
                            "Denoising geometry unexpectedly lost a valid position"
                        )
                    geometry_loss = F.smooth_l1_loss(
                        geometry_prediction,
                        geometry_target,
                        reduction="mean",
                    )
                    terms.append(
                        self.term_weights["denoised_geometry"] * geometry_loss
                    )
                    if self._diagnostics_enabled:
                        detached_prediction = geometry_prediction.detach().to(
                            dtype=torch.float32, device="cpu"
                        )
                        detached_target = geometry_target.detach().to(
                            dtype=torch.float32, device="cpu"
                        )
                        detached_residual = detached_prediction - detached_target
                        prediction_values = [
                            float(value) for value in detached_prediction.tolist()
                        ]
                        target_values = [
                            float(value) for value in detached_target.tolist()
                        ]
                        residual_values = [
                            float(value) for value in detached_residual.tolist()
                        ]
                        geometry_losses.append(
                            float(geometry_loss.detach().to(torch.float32).item())
                        )
                        geometry_predictions.extend(prediction_values)
                        geometry_targets.extend(target_values)
                        geometry_residuals.extend(residual_values)
                        maximum_absolute_residual = max(
                            abs(value) for value in residual_values
                        )
                        if (
                            worst_geometry_row is None
                            or maximum_absolute_residual
                            > float(
                                worst_geometry_row["maximum_absolute_residual"]
                            )
                        ):
                            hypothesis_uid = state.hypothesis_uid_table[
                                slot_index
                            ][hypothesis_index]
                            worst_geometry_row = {
                                "sample_index": sample,
                                "sample_uid": context.supervision.sample_uids[sample],
                                "hypothesis_uid": hypothesis_uid,
                                "geometry_kind": int(
                                    state.geometry.kind[
                                        slot_index, hypothesis_index
                                    ].item()
                                ),
                                "prediction_xyz": prediction_values,
                                "target_xyz": target_values,
                                "residual_xyz": residual_values,
                                "maximum_absolute_residual": (
                                    maximum_absolute_residual
                                ),
                            }
                element_losses.append(torch.stack(terms).sum())
                hypothesis_uid = state.hypothesis_uid_table[
                    slot_index
                ][hypothesis_index]
                if hypothesis_uid is None:
                    raise ContractValidationError(
                        "Valid denoising hypothesis is missing its stable UID"
                    )
                # The intervention wildcard selects a policy domain; each
                # hypothesis UID names the actual semantic artifact consumed.
                consumed.append(hypothesis_uid)
            if element_losses:
                sample_losses.append(_mean(element_losses))
                count += len(element_losses)
        if self._diagnostics_enabled:
            self._last_diagnostics = {
                "policy_id": "geoproof-world-denoising-internal-forensics-v2",
                "geometry_target_space": (
                    AUXILIARY_GEOMETRY_NORMALIZATION_POLICY_ID
                ),
                "geometry_normalization": _geometry_normalization_diagnostics(
                    normalizations
                ),
                "hypothesis_count": count,
                "representation_loss": _diagnostic_distribution(
                    representation_losses
                ),
                "geometry_loss": _diagnostic_distribution(geometry_losses),
                "geometry_target": _diagnostic_distribution(geometry_targets),
                "geometry_prediction": _diagnostic_distribution(
                    geometry_predictions
                ),
                "geometry_residual": _diagnostic_distribution(geometry_residuals),
                "worst_geometry_row": worst_geometry_row,
            }
        return self.hierarchical_result(
            context,
            sample_losses,
            valid_count=count,
            consumed_uids=tuple(consumed),
            inactive_disposition=LossDisposition.INPUT_TYPE_UNAVAILABLE,
        )


class EvidenceSupportConsistencyObjective(FoundationObjective):
    _TERMS = (
        "support_dependency_prediction",
        "source_removal_response",
    )

    def __init__(self, declaration: ObjectiveDeclaration, embedding_dim: int = 512) -> None:
        super().__init__(declaration)
        self.term_weights = _exact_term_weights(declaration, self._TERMS)
        self.edge_predictor = nn.Sequential(
            nn.LayerNorm(embedding_dim * 2), nn.Linear(embedding_dim * 2, 1)
        )

    def forward(self, context: ObjectiveContext):
        active = self.active_sample_mask(context)
        removed_by_sequence = _masked_uids_by_sequence(context)
        sample_losses: list[torch.Tensor] = []
        count = 0
        consumed: list[str] = []
        for sample, state in enumerate(context.full_view.world.states):
            if not bool(active[sample].item()):
                continue
            lookup = _evidence_lookup(context, sample)
            relation_losses: list[torch.Tensor] = []
            removed = removed_by_sequence.get(state.sequence_uid, set())
            partial = (
                context.partial_view.world.states[sample]
                if context.partial_view is not None
                else None
            )
            for slot, hypothesis in torch.nonzero(
                state.hypothesis_valid, as_tuple=False
            ):
                slot_index = int(slot.item())
                hypothesis_index = int(hypothesis.item())
                support_uids = set(
                    _hypothesis_support_uids(state, slot_index, hypothesis_index)
                )
                world_embedding = state.embeddings[slot_index, hypothesis_index]
                for uid in sorted(support_uids):
                    item = lookup.get(uid)
                    if item is None:
                        continue
                    evidence, index = item
                    logit = self.edge_predictor(
                        torch.cat((world_embedding, evidence.embeddings[index]), dim=-1)
                    ).reshape(())
                    relation_losses.append(
                        self.term_weights["support_dependency_prediction"]
                        * F.binary_cross_entropy_with_logits(
                            logit.to(torch.float32), logit.new_tensor(1.0)
                        )
                    )
                    count += 1
                    consumed.append(uid)
                # One deterministic non-edge per hypothesis provides a real
                # structural negative without making dense samples quadratic.
                non_support = sorted(set(lookup) - support_uids)
                if non_support:
                    uid = non_support[0]
                    evidence, index = lookup[uid]
                    logit = self.edge_predictor(
                        torch.cat((world_embedding, evidence.embeddings[index]), dim=-1)
                    ).reshape(())
                    relation_losses.append(
                        self.term_weights["support_dependency_prediction"]
                        * F.binary_cross_entropy_with_logits(
                            logit.to(torch.float32), logit.new_tensor(0.0)
                        )
                    )
                    count += 1
                    consumed.append(uid)
                if partial is not None and removed:
                    correspondence = _shared_support_correspondence(
                        state,
                        partial,
                        slot_index,
                        hypothesis_index,
                        removed,
                    )
                    if correspondence is not None:
                        partial_slot, partial_hypothesis, _ = correspondence
                        full_belief = state.belief_logits[
                            slot_index, hypothesis_index
                        ].detach().to(torch.float32)
                        partial_belief = partial.belief_logits[
                            partial_slot, partial_hypothesis
                        ].to(torch.float32)
                        if support_uids & removed:
                            relation_losses.append(
                                self.term_weights["source_removal_response"]
                                * F.relu(
                                    partial_belief
                                    - full_belief
                                    + SOURCE_REMOVAL_RESPONSE_MARGIN
                                )
                            )
                        else:
                            relation_losses.append(
                                self.term_weights["source_removal_response"]
                                * F.smooth_l1_loss(partial_belief, full_belief)
                            )
                        count += 1
                        consumed.extend(sorted(support_uids | removed))
            if relation_losses:
                sample_losses.append(_mean(relation_losses))
        return self.hierarchical_result(
            context,
            sample_losses,
            valid_count=count,
            consumed_uids=tuple(consumed),
        )


class ConflictPreservationObjective(FoundationObjective):
    _TERMS = (
        "conflicting_hypothesis_separation",
        "unsupported_hypothesis_suppression",
    )

    def __init__(self, declaration: ObjectiveDeclaration) -> None:
        super().__init__(declaration)
        self.term_weights = _exact_term_weights(declaration, self._TERMS)

    def _separation_loss(
        self, left: torch.Tensor, right: torch.Tensor
    ) -> torch.Tensor:
        distance = torch.linalg.vector_norm(
            left.to(torch.float32) - right.to(torch.float32)
        )
        return (
            self.term_weights["conflicting_hypothesis_separation"]
            * F.relu(CONFLICT_SEPARATION_MARGIN - distance)
        )

    def _suppression_loss(self, objectness_logit: torch.Tensor) -> torch.Tensor:
        return self.term_weights["unsupported_hypothesis_suppression"] * (
            F.binary_cross_entropy_with_logits(
                objectness_logit.to(torch.float32),
                objectness_logit.new_tensor(0.0).to(torch.float32),
            )
        )

    def controlled_fixture_loss(
        self,
        world_embedding: torch.Tensor,
        unsupported_objectness_logit: torch.Tensor,
    ) -> torch.Tensor:
        """Exercise both declared terms without claiming a native conflict.

        The alternative is an immutable diagnostic target placed strictly
        inside the configured separation margin.  It is never inserted into a
        WorldLedgerState, optimizer batch, or persisted semantic identity.
        """

        if world_embedding.ndim != 1 or world_embedding.numel() == 0:
            raise ContractValidationError(
                "Controlled conflict fixture requires one world embedding"
            )
        if unsupported_objectness_logit.numel() != 1:
            raise ContractValidationError(
                "Controlled conflict fixture requires one objectness logit"
            )
        offset = torch.zeros_like(world_embedding, dtype=torch.float32)
        offset[0] = CONFLICT_SEPARATION_MARGIN / 4.0
        alternative = world_embedding.detach().to(torch.float32) + offset
        return torch.stack(
            (
                self._separation_loss(world_embedding, alternative),
                self._suppression_loss(unsupported_objectness_logit.reshape(())),
            )
        ).mean()

    def forward(self, context: ObjectiveContext):
        active = self.active_sample_mask(context)
        sample_losses: list[torch.Tensor] = []
        count = 0
        consumed: list[str] = []
        conflict_codes = {
            int(ConflictStateCode.UNRESOLVED),
            int(ConflictStateCode.SPLIT_ALTERNATIVE),
        }
        for sample, state in enumerate(context.full_view.world.states):
            if not bool(active[sample].item()):
                continue
            relation_losses: list[torch.Tensor] = []
            for slot in range(state.hypothesis_valid.shape[0]):
                candidates = [
                    hypothesis
                    for hypothesis in range(state.hypothesis_valid.shape[1])
                    if bool(state.hypothesis_valid[slot, hypothesis].item())
                    and int(state.conflict_state[slot, hypothesis].item()) in conflict_codes
                ]
                pair_count = 0
                for left_index, left in enumerate(candidates):
                    for right in candidates[left_index + 1 :]:
                        relation_losses.append(
                            self._separation_loss(
                                state.embeddings[slot, left],
                                state.embeddings[slot, right],
                            )
                        )
                        left_uid = state.hypothesis_uid_table[slot][left]
                        right_uid = state.hypothesis_uid_table[slot][right]
                        if left_uid is None or right_uid is None:
                            raise ContractValidationError(
                                "Valid conflict hypotheses require stable UIDs"
                            )
                        consumed.extend((left_uid, right_uid))
                        pair_count += 1
                        count += 1
                if pair_count == 0:
                    continue
                unused = torch.nonzero(
                    ~state.hypothesis_valid[slot], as_tuple=False
                ).flatten()
                for hypothesis in unused.tolist():
                    # Invalid capacity has an explicit no-object target only in
                    # slots where a structural conflict makes the alternatives
                    # semantically meaningful.
                    relation_losses.append(
                        self._suppression_loss(
                            context.predictions.objectness_logits[
                                sample, slot, hypothesis
                            ]
                        )
                    )
                    count += 1
            if relation_losses:
                sample_losses.append(_mean(relation_losses))
        # Invalid capacity cells have no stable hypothesis UID by contract, so
        # their suppression relations add loss/count accounting but no invented
        # semantic identity.  Every identity-bearing conflict input is reported.
        return self.hierarchical_result(
            context,
            sample_losses,
            valid_count=count,
            consumed_uids=tuple(consumed),
        )


class EvidenceStrengthLearningObjective(FoundationObjective):
    _TERMS = ("evidence_strength_rank_or_regression",)
    proxy_version = EVIDENCE_STRENGTH_PROXY_VERSION

    def __init__(self, declaration: ObjectiveDeclaration) -> None:
        super().__init__(declaration)
        self.term_weights = _exact_term_weights(declaration, self._TERMS)

    def forward(self, context: ObjectiveContext):
        active = self.active_sample_mask(context)
        sample_losses: list[torch.Tensor] = []
        count = 0
        consumed: list[str] = []
        for sample, state in enumerate(context.full_view.world.states):
            if not bool(active[sample].item()):
                continue
            lookup = _evidence_lookup(context, sample)
            evidence_losses: list[torch.Tensor] = []
            for evidence_uid, item in sorted(lookup.items()):
                evidence, index = item
                score = evidence.evidence_strength[index].to(torch.float32).clamp(1e-6, 1 - 1e-6)
                lineage = evidence.lineage[index]
                transform_support = float(bool(evidence.transform_valid[index].item()))
                geometry_support = float(
                    bool(evidence.ledger_geometry.parameter_valid[index].any().item())
                )
                source_support = float(bool(lineage.leaf_sources))
                freshness_support = float(
                    int(evidence.evidence_age_steps[index].item()) <= 1
                )
                # The proxy is computed independently of association routing,
                # predicted strength, agreement, conflict, and uncertainty.
                target = score.new_tensor(
                    0.3 * transform_support
                    + 0.3 * geometry_support
                    + 0.2 * source_support
                    + 0.2 * freshness_support
                )
                evidence_losses.append(
                    self.term_weights["evidence_strength_rank_or_regression"]
                    * F.binary_cross_entropy(score, target, reduction="sum")
                )
                count += 1
                consumed.append(evidence_uid)
            if evidence_losses:
                sample_losses.append(_mean(evidence_losses))
        return self.hierarchical_result(
            context,
            sample_losses,
            valid_count=count,
            consumed_uids=tuple(consumed),
        )


class LearnedUncertaintyObjective(FoundationObjective):
    """FP32 Gaussian NLL over learned model covariance, never source covariance."""

    _TERMS = (
        "heteroscedastic_or_mixture_nll",
        "covariance_regularization",
    )
    scale_regularizer_version = UNCERTAINTY_SCALE_REGULARIZER_VERSION

    def __init__(self, declaration: ObjectiveDeclaration) -> None:
        super().__init__(declaration)
        self.term_weights = _exact_term_weights(declaration, self._TERMS)
        self._last_diagnostics: dict[str, object] = {}

    def reset_diagnostics(self) -> None:
        """Clear rank-local telemetry before one distributed training forward."""

        self._last_diagnostics = {
            "valid_count": 0,
            "eligibility_examined_count": 0,
            "floored_diagonal_count": 0,
            "minimum_parameterized_diagonal": None,
            "maximum_parameterized_diagonal": None,
            "minimum_effective_diagonal": None,
            "maximum_residual_norm": None,
            "maximum_mahalanobis": None,
            "maximum_nll": None,
            "maximum_nll_match": None,
            "nll_diagonal_floor": UNCERTAINTY_NLL_DIAGONAL_FLOOR,
            "gated_residual_count": 0,
            "maximum_gated_residual_norm": None,
            "maximum_gated_residual_match": None,
            "minimum_nll_eligibility_radius_m": None,
            "maximum_nll_eligibility_radius_m": None,
            "nll_target_diagonal_multiplier": (
                UNCERTAINTY_NLL_TARGET_DIAGONAL_MULTIPLIER
            ),
            "nll_minimum_residual_m": UNCERTAINTY_NLL_MINIMUM_RESIDUAL_M,
            "nll_maximum_residual_m": UNCERTAINTY_NLL_MAXIMUM_RESIDUAL_M,
            "nll_eligibility_policy_id": UNCERTAINTY_NLL_ELIGIBILITY_POLICY_ID,
        }

    @property
    def last_diagnostics(self) -> dict[str, object]:
        return dict(self._last_diagnostics)

    def forward(self, context: ObjectiveContext):
        self.reset_diagnostics()
        matches = context.detection_matches
        targets = context.supervision.detection
        if matches is None or targets is None:
            return self.inactive(context, LossDisposition.NO_VALID_TARGET)
        active = self.active_sample_mask(context)
        losses_by_sample: dict[int, list[torch.Tensor]] = defaultdict(list)
        count = 0
        eligibility_examined_count = 0
        consumed: list[str] = []
        floored_diagonal_count = 0
        minimum_parameterized_diagonal: float | None = None
        maximum_parameterized_diagonal: float | None = None
        minimum_effective_diagonal: float | None = None
        maximum_residual_norm = 0.0
        maximum_mahalanobis = 0.0
        maximum_nll = float("-inf")
        maximum_nll_match: dict[str, object] | None = None
        gated_residual_count = 0
        maximum_gated_residual_norm = float("-inf")
        maximum_gated_residual_match: dict[str, object] | None = None
        minimum_nll_eligibility_radius_m: float | None = None
        maximum_nll_eligibility_radius_m: float | None = None
        device = context.predictions.center_xyz.device
        # The complete covariance parameterization, solve, determinant,
        # regularizer, and reduction form one explicit FP32 island.
        with torch.autocast(device_type=device.type, enabled=False):
            target_boxes = targets.boxes_center_size_quaternion.to(
                device=device, dtype=torch.float32
            )
            for row in range(matches.match_count):
                sample = int(matches.sample_index[row].item())
                if not bool(active[sample].item()):
                    continue
                slot = int(matches.slot_index[row].item())
                hypothesis = int(matches.hypothesis_index[row].item())
                target = int(matches.target_index[row].item())
                state = context.full_view.world.states[sample]
                residual = (
                    context.predictions.center_xyz[
                        sample, slot, hypothesis
                    ].to(torch.float32)
                    - target_boxes[target, :3]
                )
                residual_norm = float(
                    torch.linalg.vector_norm(residual.detach()).item()
                )
                if not math.isfinite(residual_norm):
                    raise ContractValidationError(
                        "Learned-uncertainty residual is non-finite"
                    )
                target_diagonal, eligibility_radius = (
                    _uncertainty_nll_eligibility_radius_m(target_boxes[target])
                )
                eligibility_examined_count += 1
                minimum_nll_eligibility_radius_m = (
                    eligibility_radius
                    if minimum_nll_eligibility_radius_m is None
                    else min(
                        minimum_nll_eligibility_radius_m,
                        eligibility_radius,
                    )
                )
                maximum_nll_eligibility_radius_m = (
                    eligibility_radius
                    if maximum_nll_eligibility_radius_m is None
                    else max(
                        maximum_nll_eligibility_radius_m,
                        eligibility_radius,
                    )
                )
                target_dimensions = target_boxes[target, 3:6].detach()
                if residual_norm > eligibility_radius:
                    gated_residual_count += 1
                    if residual_norm > maximum_gated_residual_norm:
                        maximum_gated_residual_norm = residual_norm
                        maximum_gated_residual_match = {
                            "sample_index": sample,
                            "sample_uid": context.supervision.sample_uids[sample],
                            "slot_index": slot,
                            "hypothesis_index": hypothesis,
                            "target_index": target,
                            "target_uid": targets.target_uid_table[target],
                            "residual_norm": residual_norm,
                            "target_dimensions_xyz": [
                                float(value)
                                for value in target_dimensions.to(
                                    device="cpu"
                                ).tolist()
                            ],
                            "target_diagonal_m": target_diagonal,
                            "nll_eligibility_radius_m": eligibility_radius,
                            "detached_match_cost": float(
                                matches.detached_cost[row].detach().item()
                            ),
                        }
                    continue
                if not bool(state.model_covariance_valid[slot, hypothesis].item()):
                    continue
                parameters = state.model_uncertainty_parameters[
                    slot, hypothesis, :6
                ].to(torch.float32)
                parameter_valid = state.model_uncertainty_parameter_valid[
                    slot, hypothesis, :6
                ]
                if not bool(parameter_valid.all().item()):
                    continue
                l00, l10, l11, l20, l21, l22 = parameters.unbind()
                diagonal = torch.stack((l00, l11, l22))
                if not bool((diagonal > 0).all().item()):
                    continue
                effective_diagonal = diagonal.clamp_min(
                    UNCERTAINTY_NLL_DIAGONAL_FLOOR
                )
                effective_l00, effective_l11, effective_l22 = (
                    effective_diagonal.unbind()
                )
                y0 = residual[0] / effective_l00
                y1 = (residual[1] - l10 * y0) / effective_l11
                y2 = (
                    residual[2] - l20 * y0 - l21 * y1
                ) / effective_l22
                log_scale = torch.log(diagonal)
                effective_log_scale = torch.log(effective_diagonal)
                log_determinant = 2.0 * effective_log_scale.sum()
                mahalanobis = y0.square() + y1.square() + y2.square()
                nll = 0.5 * (
                    mahalanobis
                    + log_determinant
                    + 3.0 * math.log(2.0 * math.pi)
                )
                excess = F.relu(log_scale.abs() - UNCERTAINTY_LOG_SCALE_BOUND)
                # Smooth-L1 remains differentiable outside the accepted
                # log-scale envelope.  The former square-then-clamp penalty
                # saturated at tiny scales and supplied no restorative
                # gradient precisely when covariance had collapsed.
                scale_regularizer = F.smooth_l1_loss(
                    excess,
                    torch.zeros_like(excess),
                    beta=1.0,
                    reduction="mean",
                )
                losses_by_sample[sample].append(
                    self.term_weights["heteroscedastic_or_mixture_nll"] * nll
                    + self.term_weights["covariance_regularization"]
                    * scale_regularizer
                )
                count += 1
                consumed.append(targets.target_uid_table[target])
                detached_diagonal = diagonal.detach()
                detached_effective = effective_diagonal.detach()
                local_min = float(detached_diagonal.min().item())
                local_max = float(detached_diagonal.max().item())
                local_effective_min = float(detached_effective.min().item())
                minimum_parameterized_diagonal = (
                    local_min
                    if minimum_parameterized_diagonal is None
                    else min(minimum_parameterized_diagonal, local_min)
                )
                maximum_parameterized_diagonal = (
                    local_max
                    if maximum_parameterized_diagonal is None
                    else max(maximum_parameterized_diagonal, local_max)
                )
                minimum_effective_diagonal = (
                    local_effective_min
                    if minimum_effective_diagonal is None
                    else min(minimum_effective_diagonal, local_effective_min)
                )
                floored_diagonal_count += int(
                    (detached_diagonal < UNCERTAINTY_NLL_DIAGONAL_FLOOR)
                    .sum()
                    .item()
                )
                maximum_residual_norm = max(
                    maximum_residual_norm,
                    residual_norm,
                )
                maximum_mahalanobis = max(
                    maximum_mahalanobis, float(mahalanobis.detach().item())
                )
                detached_nll = float(nll.detach().item())
                if detached_nll > maximum_nll:
                    detached_residual = residual.detach()
                    detached_whitened = torch.stack((y0, y1, y2)).detach()
                    maximum_nll = detached_nll
                    maximum_nll_match = {
                        "sample_index": sample,
                        "sample_uid": context.supervision.sample_uids[sample],
                        "slot_index": slot,
                        "hypothesis_index": hypothesis,
                        "target_index": target,
                        "target_uid": targets.target_uid_table[target],
                        "target_dimensions_xyz": [
                            float(value)
                            for value in target_dimensions.to(
                                device="cpu"
                            ).tolist()
                        ],
                        "target_diagonal_m": target_diagonal,
                        "nll_eligibility_radius_m": eligibility_radius,
                        "detached_match_cost": float(
                            matches.detached_cost[row].detach().item()
                        ),
                        "residual_xyz": [
                            float(value) for value in detached_residual.tolist()
                        ],
                        "prediction_center_xyz": [
                            float(value)
                            for value in context.predictions.center_xyz[
                                sample, slot, hypothesis
                            ]
                            .detach()
                            .to(dtype=torch.float32, device="cpu")
                            .tolist()
                        ],
                        "target_center_xyz": [
                            float(value)
                            for value in target_boxes[target, :3]
                            .detach()
                            .to(dtype=torch.float32, device="cpu")
                            .tolist()
                        ],
                        "residual_norm": float(
                            torch.linalg.vector_norm(detached_residual).item()
                        ),
                        "cholesky_parameters": [
                            float(value) for value in parameters.detach().tolist()
                        ],
                        "parameterized_diagonal": [
                            float(value) for value in detached_diagonal.tolist()
                        ],
                        "effective_diagonal": [
                            float(value) for value in detached_effective.tolist()
                        ],
                        "model_covariance": [
                            [float(value) for value in covariance_row]
                            for covariance_row in state.model_covariance[
                                slot, hypothesis
                            ]
                            .detach()
                            .to(dtype=torch.float32, device="cpu")
                            .tolist()
                        ],
                        "whitened_residual": [
                            float(value) for value in detached_whitened.tolist()
                        ],
                        "mahalanobis": float(mahalanobis.detach().item()),
                        "log_determinant": float(
                            log_determinant.detach().item()
                        ),
                        "nll": detached_nll,
                    }
        self._last_diagnostics = {
            "valid_count": count,
            "eligibility_examined_count": eligibility_examined_count,
            "floored_diagonal_count": floored_diagonal_count,
            "minimum_parameterized_diagonal": minimum_parameterized_diagonal,
            "maximum_parameterized_diagonal": maximum_parameterized_diagonal,
            "minimum_effective_diagonal": minimum_effective_diagonal,
            "maximum_residual_norm": maximum_residual_norm if count else None,
            "maximum_mahalanobis": maximum_mahalanobis if count else None,
            "maximum_nll": maximum_nll if count else None,
            "maximum_nll_match": maximum_nll_match,
            "nll_diagonal_floor": UNCERTAINTY_NLL_DIAGONAL_FLOOR,
            "gated_residual_count": gated_residual_count,
            "maximum_gated_residual_norm": (
                maximum_gated_residual_norm
                if gated_residual_count
                else None
            ),
            "maximum_gated_residual_match": maximum_gated_residual_match,
            "minimum_nll_eligibility_radius_m": (
                minimum_nll_eligibility_radius_m
            ),
            "maximum_nll_eligibility_radius_m": (
                maximum_nll_eligibility_radius_m
            ),
            "nll_target_diagonal_multiplier": (
                UNCERTAINTY_NLL_TARGET_DIAGONAL_MULTIPLIER
            ),
            "nll_minimum_residual_m": UNCERTAINTY_NLL_MINIMUM_RESIDUAL_M,
            "nll_maximum_residual_m": UNCERTAINTY_NLL_MAXIMUM_RESIDUAL_M,
            "nll_eligibility_policy_id": UNCERTAINTY_NLL_ELIGIBILITY_POLICY_ID,
        }
        return self.hierarchical_result(
            context,
            [_mean(losses_by_sample[sample]) for sample in sorted(losses_by_sample)],
            valid_count=count,
            consumed_uids=tuple(consumed),
        )


__all__ = [
    "AUXILIARY_GEOMETRY_NORMALIZATION_POLICY_ID",
    "AUXILIARY_GEOMETRY_SCALE_FLOOR_M",
    "ConflictPreservationObjective",
    "CrossAgentWorldConsistencyObjective",
    "CrossModalLocalConsistencyObjective",
    "EvidenceStrengthLearningObjective",
    "EvidenceSupportConsistencyObjective",
    "FullPartialWorldConsistencyObjective",
    "LearnedUncertaintyObjective",
    "MaskedEvidenceReconstructionObjective",
    "TemporalWorldPredictionObjective",
    "UNCERTAINTY_NLL_ELIGIBILITY_POLICY_ID",
    "UNCERTAINTY_NLL_MINIMUM_RESIDUAL_M",
    "UNCERTAINTY_NLL_MAXIMUM_RESIDUAL_M",
    "UNCERTAINTY_NLL_TARGET_DIAGONAL_MULTIPLIER",
    "WorldStateDenoisingObjective",
]
