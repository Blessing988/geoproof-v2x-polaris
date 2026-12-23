"""Deterministic provenance-aware training interventions."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from typing import TypeAlias

from geoproof.neural.types import EvidenceModalityCode
from geoproof.training.types import TrainingMaskRecord, TrainingMaskUnit
from geoproof.world_ledger.alignment import select_aligned_evidence
from geoproof.world_ledger.types import AlignedEvidenceSet


@dataclass(frozen=True, slots=True)
class MaskedAlignedInputs:
    dynamic: tuple[AlignedEvidenceSet, ...]
    context: tuple[AlignedEvidenceSet, ...]
    summary: tuple[AlignedEvidenceSet | None, ...]
    records: tuple[TrainingMaskRecord, ...]


def _leaf_uids(evidence: AlignedEvidenceSet, index: int) -> frozenset[str]:
    return frozenset(
        leaf.canonical_uid for leaf in evidence.lineage[index].leaf_sources
    )


def _group_keys(
    evidence: AlignedEvidenceSet, index: int, unit: TrainingMaskUnit
) -> tuple[tuple[object, ...], ...]:
    lineage = evidence.lineage[index]
    mask = int(evidence.source_modality_mask[index].item())
    camera = 1 << int(EvidenceModalityCode.CAMERA)
    lidar = 1 << int(EvidenceModalityCode.LIDAR)
    if unit is TrainingMaskUnit.EVIDENCE_TOKEN:
        return (("evidence", lineage.stable_evidence_uid),)
    if unit is TrainingMaskUnit.CAMERA_OBSERVATION:
        return (("camera", lineage.m2b_root_uid),) if mask & camera else ()
    if unit is TrainingMaskUnit.LIDAR_OBSERVATION:
        return (("lidar", lineage.m2b_root_uid),) if mask & lidar else ()
    if unit is TrainingMaskUnit.MODALITY:
        # A composed token may carry multiple modality memberships.  Each
        # membership is independently selectable; the combined integer mask is
        # provenance, not a sixth synthetic modality.
        return tuple(
            ("modality", int(modality))
            for modality in EvidenceModalityCode
            if mask & (1 << int(modality))
        )
    if unit is TrainingMaskUnit.AGENT:
        return (
            (("agent", int(evidence.source_agent_index[index].item())),)
            if bool(evidence.source_agent_valid[index].item())
            else ()
        )
    if unit is TrainingMaskUnit.TEMPORAL_EVIDENCE:
        return (("time", int(evidence.source_time_index[index].item())),)
    return ()


def _score(sequence_uid: str, group: tuple[object, ...], seed: int) -> str:
    payload = f"{sequence_uid}|{seed}|{group!r}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


_UniverseRef: TypeAlias = tuple[int, int]


def _removed_by_leaves(
    evidence: AlignedEvidenceSet | None, selected_leaves: frozenset[str]
) -> set[int]:
    if evidence is None or not selected_leaves:
        return set()
    return {
        index
        for index in range(evidence.evidence_count)
        if _leaf_uids(evidence, index).intersection(selected_leaves)
    }


def _select_leaves(
    dynamic: AlignedEvidenceSet,
    context: AlignedEvidenceSet,
    summary: AlignedEvidenceSet | None,
    *,
    unit: TrainingMaskUnit,
    fraction: float,
    seed: int,
) -> frozenset[str]:
    universe: tuple[AlignedEvidenceSet, ...] = (
        (dynamic, context)
        if summary is None
        else (dynamic, context, summary)
    )
    groups: dict[tuple[object, ...], list[_UniverseRef]] = {}
    for source_index, evidence in enumerate(universe):
        for evidence_index in range(evidence.evidence_count):
            for key in _group_keys(evidence, evidence_index, unit):
                groups.setdefault(key, []).append((source_index, evidence_index))
    if not groups:
        return frozenset()
    requested = max(1, math.ceil(len(groups) * fraction))
    ordered_groups = sorted(
        groups,
        key=lambda group: (_score(dynamic.sequence_uid, group, seed), repr(group)),
    )
    selected_groups: list[tuple[object, ...]] = []
    selected_leaves = frozenset[str]()
    for group in ordered_groups:
        candidate_groups = (*selected_groups, group)
        candidate_leaves = frozenset(
            leaf
            for selected_group in candidate_groups
            for source_index, evidence_index in groups[selected_group]
            for leaf in _leaf_uids(universe[source_index], evidence_index)
        )
        removed_dynamic = _removed_by_leaves(dynamic, candidate_leaves)
        if (
            dynamic.evidence_count > 0
            and len(removed_dynamic) >= dynamic.evidence_count
        ):
            # This synthetic intervention is unsafe, so consider the next
            # deterministic group rather than conflating masking with native
            # absence or returning an empty dynamic world input.
            continue
        selected_groups.append(group)
        selected_leaves = candidate_leaves
        if len(selected_groups) >= requested:
            break
    return selected_leaves


def build_training_mask(
    dynamic: tuple[AlignedEvidenceSet, ...],
    context: tuple[AlignedEvidenceSet, ...],
    summary: tuple[AlignedEvidenceSet | None, ...],
    *,
    unit: TrainingMaskUnit = TrainingMaskUnit.EVIDENCE_TOKEN,
    fraction: float = 0.25,
    deterministic_seed: int = 2026,
) -> MaskedAlignedInputs:
    if not 0.0 < fraction < 1.0:
        raise ValueError("Training mask fraction must be inside (0,1)")
    if not (len(dynamic) == len(context) == len(summary)):
        raise ValueError("Aligned evidence sample counts differ")
    partial_dynamic: list[AlignedEvidenceSet] = []
    partial_context: list[AlignedEvidenceSet] = []
    partial_summary: list[AlignedEvidenceSet | None] = []
    records: list[TrainingMaskRecord] = []
    for sample, dynamic_evidence in enumerate(dynamic):
        selected_leaves = _select_leaves(
            dynamic_evidence,
            context[sample],
            summary[sample],
            unit=unit,
            fraction=fraction,
            seed=deterministic_seed,
        )
        removed_dynamic = _removed_by_leaves(dynamic_evidence, selected_leaves)
        removed_context = _removed_by_leaves(context[sample], selected_leaves)
        removed_summary = _removed_by_leaves(summary[sample], selected_leaves)
        if (
            dynamic_evidence.evidence_count > 0
            and len(removed_dynamic) >= dynamic_evidence.evidence_count
        ):
            removed_dynamic.clear()
            removed_context.clear()
            removed_summary.clear()
        for evidence, indices in (
            (dynamic_evidence, removed_dynamic),
            (context[sample], removed_context),
            (summary[sample], removed_summary),
        ):
            if evidence is None:
                continue
            for index in sorted(indices):
                records.append(
                    TrainingMaskRecord(
                        sequence_uid=evidence.sequence_uid,
                        stable_evidence_uid=evidence.lineage[index].stable_evidence_uid,
                        unit=unit,
                        source_modality_mask=int(
                            evidence.source_modality_mask[index].item()
                        ),
                        source_agent_index=(
                            int(evidence.source_agent_index[index].item())
                            if bool(evidence.source_agent_valid[index].item())
                            else None
                        ),
                        source_time_index=int(evidence.source_time_index[index].item()),
                        native_source_was_valid=True,
                    )
                )
        partial_dynamic.append(
            select_aligned_evidence(
                dynamic_evidence,
                [
                    index
                    for index in range(dynamic_evidence.evidence_count)
                    if index not in removed_dynamic
                ],
            )
        )
        context_evidence = context[sample]
        partial_context.append(
            select_aligned_evidence(
                context_evidence,
                [
                    index
                    for index in range(context_evidence.evidence_count)
                    if index not in removed_context
                ],
            )
        )
        summary_evidence = summary[sample]
        partial_summary.append(
            None
            if summary_evidence is None
            else select_aligned_evidence(
                summary_evidence,
                [
                    index
                    for index in range(summary_evidence.evidence_count)
                    if index not in removed_summary
                ],
            )
        )
    return MaskedAlignedInputs(
        dynamic=tuple(partial_dynamic),
        context=tuple(partial_context),
        summary=tuple(partial_summary),
        records=tuple(records),
    )


__all__ = ["MaskedAlignedInputs", "build_training_mask"]
