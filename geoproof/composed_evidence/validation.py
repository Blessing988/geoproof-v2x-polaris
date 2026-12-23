"""Fail-closed validation for GeoProof Composed Evidence Interface v0.1."""

from __future__ import annotations

import torch

from geoproof.composed_evidence.common import cholesky6_to_covariance
from geoproof.composed_evidence.types import (
    COMPOSED_EVIDENCE_INTERFACE_VERSION,
    GEOMETRY_PARAMETER_WIDTH,
    UNCERTAINTY_PARAMETER_WIDTH,
    AgentEvidenceSet,
    CandidateSupportRelationCode,
    ComposedEvidenceSet,
    ComposedUncertaintyKindCode,
    EvidenceTimeKindCode,
    GeoProofComposedEvidence,
    TrajectoryEvidenceSet,
)
from geoproof.exceptions import ContractValidationError
from geoproof.neural.validation import validate_evidence_token_set


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ContractValidationError(message)


def _in_range(values: torch.Tensor, upper: int) -> bool:
    return values.numel() == 0 or bool(((values >= 0) & (values < upper)).all().item())


def _positive_definite_3x3(matrices: torch.Tensor) -> torch.Tensor:
    """Validate symmetric 3x3 SPD matrices without a backend host fallback.

    For a real symmetric matrix, Sylvester's criterion (positive leading
    principal minors) is mathematically equivalent to positive definiteness.
    The implementation deliberately uses only native FP32 elementwise tensor
    operations so the training hot path never invokes XPU->CPU ``eigvalsh``.
    """

    values = matrices.to(dtype=torch.float32)
    transpose = values.transpose(-1, -2)
    tolerance = 1.0e-7 + 1.0e-5 * torch.maximum(values.abs(), transpose.abs())
    symmetric = ((values - transpose).abs() <= tolerance).all(dim=(-2, -1))
    a = values[:, 0, 0]
    b = values[:, 0, 1]
    c = values[:, 0, 2]
    d = values[:, 1, 0]
    e = values[:, 1, 1]
    f = values[:, 1, 2]
    g = values[:, 2, 0]
    h = values[:, 2, 1]
    i = values[:, 2, 2]
    leading_two = a * e - b * d
    determinant = a * (e * i - f * h) - b * (d * i - f * g) + c * (
        d * h - e * g
    )
    return (
        torch.isfinite(values).all(dim=(-2, -1))
        & torch.isfinite(leading_two)
        & torch.isfinite(determinant)
        & symmetric
        & (a > 0.0)
        & (leading_two > 0.0)
        & (determinant > 0.0)
    )


def _validate_uncertainty(evidence: ComposedEvidenceSet) -> None:
    count = evidence.token_count
    uncertainty = evidence.uncertainty
    vectors = (
        uncertainty.kind,
        uncertainty.source_physical_known,
        uncertainty.calibration_transform_valid,
    )
    _require(all(value.shape == (count,) for value in vectors), "Uncertainty vector shape mismatch")
    for values, validity, label in (
        (
            uncertainty.source_parameters,
            uncertainty.source_parameter_valid,
            "source physical uncertainty",
        ),
        (
            uncertainty.learned_parameters,
            uncertainty.learned_parameter_valid,
            "learned uncertainty",
        ),
    ):
        _require(
            values.shape == (count, UNCERTAINTY_PARAMETER_WIDTH)
            and validity.shape == (count, UNCERTAINTY_PARAMETER_WIDTH),
            f"{label} shape mismatch",
        )
        _require(values.dtype is torch.float32, f"{label} must use stable FP32 storage")
        _require(
            bool((values[~validity] == 0).all().item()),
            f"Invalid {label} fields require masked zero storage",
        )
        _require(
            bool(torch.isfinite(values[validity]).all().item()),
            f"Valid {label} contains NaN/Inf",
        )
    _require(
        bool(
            (
                uncertainty.source_physical_known
                == uncertainty.source_parameter_valid.any(dim=1)
            ).all().item()
        ),
        "Source-known uncertainty must exactly reflect published parameter availability",
    )

    kind = uncertainty.kind
    learned = uncertainty.learned_parameters
    valid = uncertainty.learned_parameter_valid
    cartesian = kind == int(ComposedUncertaintyKindCode.CARTESIAN_GAUSSIAN_3D)
    if bool(cartesian.any().item()):
        _require(
            bool(valid[cartesian, :6].all().item()),
            "Cartesian uncertainty requires six Cholesky parameters",
        )
        cholesky = learned[cartesian, :6]
        _require(
            bool((cholesky[:, (0, 2, 5)] > 0).all().item()),
            "Cartesian Cholesky diagonal must be positive",
        )
        covariance = cholesky6_to_covariance(cholesky)
        _require(
            bool(torch.isfinite(covariance).all().item()),
            "Cartesian covariance contains NaN/Inf",
        )
        _require(
            bool(
                torch.allclose(
                    covariance,
                    covariance.transpose(-1, -2),
                    atol=1.0e-6,
                    rtol=1.0e-6,
                )
            ),
            "Cartesian covariance must be symmetric",
        )
        _require(
            bool(_positive_definite_3x3(covariance).all().item()),
            "Cartesian covariance must be positive definite",
        )
    for uncertainty_kind, width, diagonal in (
        (ComposedUncertaintyKindCode.CAMERA_RAY_DEPTH, 3, (0, 1, 2)),
        (ComposedUncertaintyKindCode.TRAJECTORY_STATE_2P5D, 3, (0, 2)),
        (ComposedUncertaintyKindCode.SPATIAL_REGION, 3, (0, 1, 2)),
        (ComposedUncertaintyKindCode.SIGNAL_POINT_2P5D, 3, (0, 2)),
    ):
        selected = kind == int(uncertainty_kind)
        if bool(selected.any().item()):
            _require(
                bool(valid[selected, :width].all().item()),
                f"{uncertainty_kind.name} learned parameters are incomplete",
            )
            _require(
                bool((learned[selected][:, diagonal] > 0).all().item()),
                f"{uncertainty_kind.name} positive scales are invalid",
            )
    no_metric = kind == int(ComposedUncertaintyKindCode.CONTEXT_NO_METRIC_GEOMETRY)
    _require(
        bool((~valid[no_metric]).all().item()),
        "Reference-only context cannot claim metric uncertainty",
    )


def validate_composed_evidence_set(
    evidence: ComposedEvidenceSet, *, root_count: int
) -> None:
    _require(
        evidence.interface_version == COMPOSED_EVIDENCE_INTERFACE_VERSION,
        "Composed-evidence interface version mismatch",
    )
    count = evidence.token_count
    _require(
        evidence.embeddings.shape == (count, evidence.embedding_dim)
        and evidence.semantic.shape == (count, evidence.semantic_dim),
        "Composed learned feature shape mismatch",
    )
    _require(
        bool(torch.isfinite(evidence.embeddings).all().item())
        and bool(torch.isfinite(evidence.semantic).all().item()),
        "Composed learned features contain NaN/Inf",
    )
    vectors = (
        evidence.valid,
        evidence.root_index,
        evidence.evidence_type,
        evidence.source_modality_mask,
        evidence.time_kind,
        evidence.time_index,
        evidence.time_index_valid,
        evidence.time_seconds,
        evidence.time_valid,
        evidence.physical_agent_index,
        evidence.physical_agent_valid,
        evidence.geometry.kind,
        evidence.geometry.composition_frame_index,
        evidence.geometry.transformed_to_composition_frame,
        evidence.evidence_strength,
        evidence.agreement_score,
        evidence.conflict_score,
        evidence.support_count,
        evidence.source_diversity,
    )
    _require(all(value.shape == (count,) for value in vectors), "Composed vector shape mismatch")
    _require(evidence.valid.dtype is torch.bool, "Composed validity must be bool")
    _require(bool(evidence.valid.all().item()), "Packed composed output may contain only valid tokens")
    _require(_in_range(evidence.root_index, root_count), "Composed root route is out of range")
    _require(
        len(evidence.token_uid_table) == count
        and len(set(evidence.token_uid_table)) == count,
        "Composed token identities must be unique and complete",
    )
    geometry = evidence.geometry
    _require(
        geometry.parameters.shape == (count, GEOMETRY_PARAMETER_WIDTH)
        and geometry.parameter_valid.shape == (count, GEOMETRY_PARAMETER_WIDTH),
        "Composed geometry shape mismatch",
    )
    _require(
        geometry.composition_frame_table
        == tuple(sorted(set(geometry.composition_frame_table))),
        "Composition frame identities must be exact and deterministic",
    )
    _require(
        _in_range(
            geometry.composition_frame_index, len(geometry.composition_frame_table)
        ),
        "Composition-frame route is out of range",
    )
    _require(
        bool((geometry.parameters[~geometry.parameter_valid] == 0).all().item()),
        "Invalid geometry parameters require masked zero storage",
    )
    _require(
        bool(torch.isfinite(geometry.parameters[geometry.parameter_valid]).all().item()),
        "Valid composed geometry contains NaN/Inf",
    )
    _require(
        bool(
            (
                ~geometry.transformed_to_composition_frame
                | evidence.uncertainty.calibration_transform_valid
            ).all().item()
        ),
        "Geometry cannot be transformed through an invalid calibration route",
    )
    _validate_uncertainty(evidence)

    for score, label in (
        (evidence.evidence_strength, "evidence strength"),
        (evidence.agreement_score, "agreement score"),
        (evidence.conflict_score, "conflict score"),
    ):
        _require(
            bool(torch.isfinite(score).all().item())
            and bool(((score >= 0) & (score <= 1)).all().item()),
            f"{label} must be a finite bounded model score",
        )
    _require(
        bool((evidence.support_count > 0).all().item()),
        "A valid composed token requires authoritative support",
    )
    _require(
        bool((evidence.source_diversity > 0).all().item()),
        "A valid composed token requires at least one source",
    )
    precise = evidence.time_kind == int(EvidenceTimeKindCode.PRECISE_SECONDS)
    ordinal = evidence.time_kind == int(EvidenceTimeKindCode.ORDINAL_ONLY)
    missing = evidence.time_kind == int(EvidenceTimeKindCode.MISSING)
    _require(bool((precise | ordinal | missing).all().item()), "Unknown composed time semantics")
    _require(
        bool(evidence.time_valid[precise].all().item())
        and bool((~evidence.time_valid[ordinal | missing]).all().item()),
        "Precise, ordinal, and missing time semantics were collapsed",
    )
    _require(
        bool((evidence.time_seconds[~evidence.time_valid] == 0).all().item()),
        "Invalid precise time requires masked zero storage",
    )
    _require(
        bool((evidence.time_index[~evidence.time_index_valid] == -1).all().item()),
        "Invalid time index requires -1 storage",
    )
    _require(
        bool((evidence.physical_agent_index[~evidence.physical_agent_valid] == -1).all().item()),
        "Non-agent evidence cannot fabricate a physical agent index",
    )

    edge_count = evidence.support_token_index.numel()
    _require(
        evidence.support_offsets.shape == (count + 1,)
        and int(evidence.support_offsets[0].item()) == 0
        and int(evidence.support_offsets[-1].item()) == edge_count
        and bool((evidence.support_offsets[1:] >= evidence.support_offsets[:-1]).all().item()),
        "Composed support CSR offsets are malformed",
    )
    edge_vectors = (
        evidence.support_set_index,
        evidence.support_token_index,
        evidence.support_relation,
        evidence.attention_weight,
        evidence.attention_weight_valid,
    )
    _require(all(value.shape == (edge_count,) for value in edge_vectors), "Support edge shape mismatch")
    _require(
        len(evidence.upstream_set_names) == len(evidence.upstream_sets)
        and len(set(evidence.upstream_set_names)) == len(evidence.upstream_set_names),
        "Upstream M2A set table is malformed",
    )
    for upstream in evidence.upstream_sets:
        validate_evidence_token_set(upstream)
    _require(
        _in_range(evidence.support_set_index, len(evidence.upstream_sets)),
        "Composed support set route is out of range",
    )
    allowed_relations = torch.tensor(
        [int(value) for value in CandidateSupportRelationCode],
        dtype=evidence.support_relation.dtype,
        device=evidence.support_relation.device,
    )
    if edge_count:
        _require(
            bool((evidence.support_relation[:, None] == allowed_relations[None]).any(dim=1).all().item()),
            "Composed support relation is unknown",
        )
        for set_index, upstream in enumerate(evidence.upstream_sets):
            selected = evidence.support_set_index == set_index
            _require(
                _in_range(evidence.support_token_index[selected], upstream.token_count),
                "Composed M2A token route is out of range",
            )
        _require(
            bool(torch.isfinite(evidence.attention_weight[evidence.attention_weight_valid]).all().item()),
            "Valid learned attention diagnostics contain NaN/Inf",
        )
        _require(
            bool((evidence.attention_weight[~evidence.attention_weight_valid] == 0).all().item()),
            "Unavailable attention diagnostics require masked zero storage",
        )
    lengths = evidence.support_offsets[1:] - evidence.support_offsets[:-1]
    _require(
        bool((lengths == evidence.support_count).all().item()),
        "Composed support counts disagree with CSR",
    )

    computed_masks = torch.zeros(
        (count,),
        dtype=evidence.source_modality_mask.dtype,
        device=evidence.support_offsets.device,
    )
    computed_diversity: list[int] = []
    for token_index in range(count):
        start = int(evidence.support_offsets[token_index].item())
        end = int(evidence.support_offsets[token_index + 1].item())
        sources: set[tuple[int, int]] = set()
        mask = 0
        for edge in range(start, end):
            set_index = int(evidence.support_set_index[edge].item())
            upstream_token_index = int(evidence.support_token_index[edge].item())
            upstream = evidence.upstream_sets[set_index]
            mask |= 1 << int(upstream.source_modality[upstream_token_index].item())
            sources.add(
                (set_index, int(upstream.source_index[upstream_token_index].item()))
            )
        computed_masks[token_index] = mask
        computed_diversity.append(len(sources))
    _require(
        bool((computed_masks == evidence.source_modality_mask).all().item()),
        "Composed modality masks disagree with complete source support",
    )
    _require(
        bool(
            (
                evidence.source_diversity
                == torch.tensor(
                    computed_diversity,
                    dtype=torch.int64,
                    device=evidence.source_diversity.device,
                )
            ).all().item()
        ),
        "Composed source diversity disagrees with support routes",
    )


def _validate_root_spans(roots: tuple[object, ...], evidence: ComposedEvidenceSet) -> None:
    expected_start = 0
    root_uids: list[str] = []
    for root in roots:
        root_uid = getattr(root, "root_uid")
        token_start = getattr(root, "token_start")
        token_count = getattr(root, "token_count")
        capacity = getattr(root, "capacity")
        _require(bool(root_uid), "Evidence root UID is required")
        _require(token_start == expected_start, "Evidence root spans are not contiguous")
        _require(0 <= token_count <= capacity, "Evidence root exceeds its query capacity")
        root_uids.append(root_uid)
        expected_start += token_count
    _require(len(root_uids) == len(set(root_uids)), "Evidence root UIDs must be unique")
    _require(expected_start == evidence.token_count, "Evidence root spans do not cover output")


def _supported_leaf_pairs(evidence: ComposedEvidenceSet) -> set[tuple[int, int]]:
    return set(
        zip(
            evidence.support_set_index.tolist(),
            evidence.support_token_index.tolist(),
            strict=True,
        )
    )


def _leaf_pairs_for_token(
    evidence: ComposedEvidenceSet, token_index: int
) -> set[tuple[int, int]]:
    start = int(evidence.support_offsets[token_index].item())
    end = int(evidence.support_offsets[token_index + 1].item())
    return {
        (
            int(evidence.support_set_index[edge].item()),
            int(evidence.support_token_index[edge].item()),
        )
        for edge in range(start, end)
    }


def validate_agent_evidence_set(evidence: AgentEvidenceSet) -> None:
    _require(
        evidence.interface_version == COMPOSED_EVIDENCE_INTERFACE_VERSION,
        "Agent evidence interface version mismatch",
    )
    validate_composed_evidence_set(
        evidence.agent_evidence, root_count=len(evidence.agent_roots)
    )
    validate_composed_evidence_set(
        evidence.context_evidence, root_count=len(evidence.context_roots)
    )
    _validate_root_spans(evidence.agent_roots, evidence.agent_evidence)
    _validate_root_spans(evidence.context_roots, evidence.context_evidence)
    canonical_upstream_names = ("camera", "lidar", "map", "traffic_signal")
    _require(
        evidence.agent_evidence.upstream_set_names == canonical_upstream_names
        and evidence.context_evidence.upstream_set_names == canonical_upstream_names,
        "Physical evidence lacks the canonical M2A upstream order",
    )
    _require(
        bool(evidence.agent_evidence.physical_agent_valid.all().item()),
        "Physical agent evidence requires an explicit physical agent",
    )
    _require(
        bool((~evidence.context_evidence.physical_agent_valid).all().item()),
        "Scene context cannot fabricate physical agent identity",
    )

    for token_index in range(evidence.agent_evidence.token_count):
        root = evidence.agent_roots[
            int(evidence.agent_evidence.root_index[token_index].item())
        ]
        local_slot = token_index - root.token_start
        prefix = f"{root.root_uid}:slot:{local_slot:03d}:anchor:"
        token_uid = evidence.agent_evidence.token_uid_table[token_index]
        _require(
            token_uid.startswith(prefix) and len(token_uid) > len(prefix),
            "Physical composed token lacks its canonical M2A anchor binding",
        )
        anchor_uid = token_uid[len(prefix) :]
        start = int(evidence.agent_evidence.support_offsets[token_index].item())
        end = int(evidence.agent_evidence.support_offsets[token_index + 1].item())
        exact_anchor_matches = 0
        for edge in range(start, end):
            set_index = int(evidence.agent_evidence.support_set_index[edge].item())
            _require(set_index in (0, 1), "Agent root may support only camera/LiDAR M2A sets")
            upstream = evidence.agent_evidence.upstream_sets[set_index]
            source_token = int(evidence.agent_evidence.support_token_index[edge].item())
            if (
                int(evidence.agent_evidence.support_relation[edge].item())
                == int(CandidateSupportRelationCode.EXACT_ROUTED_CANDIDATE)
                and upstream.token_uid_table[source_token] == anchor_uid
            ):
                exact_anchor_matches += 1
            _require(
                int(upstream.sample_index[source_token].item()) == root.sample_index
                and int(upstream.time_index[source_token].item()) == root.time_index
                and int(upstream.agent_index[source_token].item()) == root.agent_index,
                "Cross-agent/time evidence leaked into a pre-cooperative root",
            )
        _require(
            exact_anchor_matches == 1,
            "Physical composed token has no unique exact M2A anchor",
        )
    expected_agent_support = {
        (set_index, token_index)
        for set_index in (0, 1)
        for token_index in range(evidence.agent_evidence.upstream_sets[set_index].token_count)
    }
    _require(
        _supported_leaf_pairs(evidence.agent_evidence) == expected_agent_support,
        "Agent composition did not preserve complete physical M2A-token support",
    )
    expected_context_support = {
        (set_index, token_index)
        for set_index in (2, 3)
        for token_index in range(evidence.context_evidence.upstream_sets[set_index].token_count)
    }
    _require(
        _supported_leaf_pairs(evidence.context_evidence) == expected_context_support,
        "Physical context composition did not preserve complete M2A-token support",
    )


def validate_trajectory_evidence_set(evidence: TrajectoryEvidenceSet) -> None:
    """Validate track-first hierarchy, transitive leaf support, and no fake agents."""

    _require(
        evidence.interface_version == COMPOSED_EVIDENCE_INTERFACE_VERSION,
        "Trajectory evidence interface version mismatch",
    )
    for roots, values in (
        (evidence.track_roots, evidence.track_evidence),
        (evidence.context_roots, evidence.context_evidence),
        (evidence.scene_roots, evidence.scene_evidence),
    ):
        validate_composed_evidence_set(values, root_count=len(roots))
        _validate_root_spans(roots, values)
        _require(
            bool((~values.physical_agent_valid).all().item()),
            "Trajectory-native evidence cannot fabricate sensor-agent identity",
        )

    for token_index in range(evidence.track_evidence.token_count):
        start = int(evidence.track_evidence.support_offsets[token_index].item())
        end = int(evidence.track_evidence.support_offsets[token_index + 1].item())
        _require(
            bool((evidence.track_evidence.support_set_index[start:end] == 0).all().item()),
            "Track-level temporal composition may use only trajectory-state tokens",
        )
    expected_track_support = {
        (0, token_index)
        for token_index in range(evidence.track_evidence.upstream_sets[0].token_count)
    }
    _require(
        _supported_leaf_pairs(evidence.track_evidence) == expected_track_support,
        "Track hierarchy did not preserve every native trajectory-state token",
    )
    expected_context_support = {
        (set_index, token_index)
        for set_index in (1, 2)
        for token_index in range(evidence.context_evidence.upstream_sets[set_index].token_count)
    }
    _require(
        _supported_leaf_pairs(evidence.context_evidence) == expected_context_support,
        "Trajectory context hierarchy did not preserve every map/signal token",
    )
    expected_scene_support = expected_track_support | expected_context_support
    _require(
        _supported_leaf_pairs(evidence.scene_evidence) == expected_scene_support,
        "Final trajectory scene evidence lost authoritative M2A support",
    )

    hierarchy = evidence.scene_intermediate_support
    edge_count = hierarchy.parent_token_index.numel()
    _require(
        hierarchy.offsets.shape == (evidence.scene_evidence.token_count + 1,)
        and int(hierarchy.offsets[0].item()) == 0
        and int(hierarchy.offsets[-1].item()) == edge_count
        and bool((hierarchy.offsets[1:] >= hierarchy.offsets[:-1]).all().item()),
        "Trajectory scene/intermediate CSR offsets are malformed",
    )
    _require(
        hierarchy.parent_set_index.shape == (edge_count,)
        and hierarchy.relation.shape == (edge_count,)
        and hierarchy.attention_weight.shape == (edge_count,),
        "Trajectory scene/intermediate edge shape mismatch",
    )
    _require(
        bool(
            (
                (hierarchy.parent_set_index == 0)
                | (hierarchy.parent_set_index == 1)
            ).all().item()
        ),
        "Trajectory hierarchy parent set is unknown",
    )
    _require(
        bool(
            (
                hierarchy.relation
                == int(CandidateSupportRelationCode.EXACT_ROUTED_CANDIDATE)
            ).all().item()
        ),
        "Trajectory hierarchy must retain its exact computational candidates",
    )
    _require(
        bool(torch.isfinite(hierarchy.attention_weight).all().item()),
        "Trajectory hierarchy attention diagnostics contain NaN/Inf",
    )
    parents = (evidence.track_evidence, evidence.context_evidence)
    supported_parents: set[tuple[int, int]] = set()
    for final_token in range(evidence.scene_evidence.token_count):
        hierarchy_start = int(hierarchy.offsets[final_token].item())
        hierarchy_end = int(hierarchy.offsets[final_token + 1].item())
        _require(
            hierarchy_end > hierarchy_start,
            "A valid trajectory scene token requires an intermediate candidate",
        )
        expected_leaves: set[tuple[int, int]] = set()
        for edge in range(hierarchy_start, hierarchy_end):
            parent_set = int(hierarchy.parent_set_index[edge].item())
            parent_token = int(hierarchy.parent_token_index[edge].item())
            _require(
                0 <= parent_token < parents[parent_set].token_count,
                "Trajectory hierarchy parent route is out of range",
            )
            supported_parents.add((parent_set, parent_token))
            expected_leaves.update(_leaf_pairs_for_token(parents[parent_set], parent_token))
        actual_leaves = _leaf_pairs_for_token(evidence.scene_evidence, final_token)
        _require(
            actual_leaves == expected_leaves,
            "Final trajectory leaf support disagrees with the exact intermediate union",
        )
        root = evidence.scene_roots[
            int(evidence.scene_evidence.root_index[final_token].item())
        ]
        for set_index, leaf_token in actual_leaves:
            upstream = evidence.scene_evidence.upstream_sets[set_index]
            _require(
                int(upstream.sample_index[leaf_token].item()) == root.sample_index,
                "Trajectory scene composition crossed canonical roots",
            )
    expected_parents = {
        (parent_set, token_index)
        for parent_set, parent in enumerate(parents)
        for token_index in range(parent.token_count)
    }
    _require(
        supported_parents == expected_parents,
        "Final trajectory routing did not preserve every intermediate hypothesis",
    )


def validate_composed_evidence(evidence: GeoProofComposedEvidence) -> None:
    if isinstance(evidence, AgentEvidenceSet):
        validate_agent_evidence_set(evidence)
    elif isinstance(evidence, TrajectoryEvidenceSet):
        validate_trajectory_evidence_set(evidence)
    else:
        raise ContractValidationError(f"Unsupported composed evidence {type(evidence)!r}")


__all__ = [
    "validate_agent_evidence_set",
    "validate_composed_evidence",
    "validate_composed_evidence_set",
    "validate_trajectory_evidence_set",
]
