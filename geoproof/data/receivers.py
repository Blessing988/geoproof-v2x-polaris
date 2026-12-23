"""Receiver selection independent of in-memory agent ordering."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from geoproof.contracts.v1_4_1 import (
    AgentRole,
    CooperationMode,
    ProvenanceRef,
    ReceiverSelectionProvenance,
    ReceiverSourceKind,
)
from geoproof.exceptions import ReceiverSelectionError


@dataclass(frozen=True, slots=True)
class ReceiverSelection:
    receiver_id: str
    receiver_role: AgentRole
    provenance: ReceiverSelectionProvenance


def select_explicit_receiver(
    agent_roles: Mapping[str, AgentRole],
    *,
    receiver_id: str,
    cooperation_mode: CooperationMode,
    source_kind: ReceiverSourceKind,
    source_reference: ProvenanceRef | None,
    selector_description: str,
) -> ReceiverSelection:
    if source_kind is ReceiverSourceKind.UNKNOWN:
        raise ReceiverSelectionError("Unknown receiver provenance cannot select a receiver")
    try:
        role = agent_roles[receiver_id]
    except KeyError as error:
        raise ReceiverSelectionError(
            f"Explicit receiver {receiver_id!r} is absent from the agent set"
        ) from error
    provenance = ReceiverSelectionProvenance(
        source_kind=source_kind,
        cooperation_mode=cooperation_mode,
        selector=selector_description,
        source_reference=source_reference,
        stable_under_agent_reordering=True,
        training_receiver_randomized=(
            source_kind is ReceiverSourceKind.EXPERIMENTAL_POLICY
            and "random" in selector_description.lower()
        ),
    )
    return ReceiverSelection(receiver_id, role, provenance)


def select_protocol_first_role(
    agent_roles: Mapping[str, AgentRole],
    *,
    protocol_agent_order: tuple[str, ...],
    receiver_role: AgentRole,
    cooperation_mode: CooperationMode,
    source_reference: ProvenanceRef,
) -> ReceiverSelection:
    """Select from explicit protocol order, never current mapping/list order."""

    candidates = [
        agent_id
        for agent_id in protocol_agent_order
        if agent_id in agent_roles and agent_roles[agent_id] is receiver_role
    ]
    if not candidates:
        raise ReceiverSelectionError(
            f"Protocol has no {receiver_role.value} receiver candidate"
        )
    return select_explicit_receiver(
        agent_roles,
        receiver_id=candidates[0],
        cooperation_mode=cooperation_mode,
        source_kind=ReceiverSourceKind.OFFICIAL_EVALUATION_PROTOCOL,
        source_reference=source_reference,
        selector_description=(
            f"first {receiver_role.value} in explicit official protocol_agent_order"
        ),
    )
