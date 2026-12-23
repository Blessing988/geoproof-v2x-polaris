"""Geometry-aware, provenance-preserving local evidence composition."""

from geoproof.composed_evidence.encoder import LocalComposedEvidenceEncoder
from geoproof.composed_evidence.types import *  # noqa: F403
from geoproof.composed_evidence.types import __all__ as _types_all
from geoproof.composed_evidence.validation import (
    validate_agent_evidence_set,
    validate_composed_evidence,
    validate_composed_evidence_set,
    validate_trajectory_evidence_set,
)

__all__ = [
    *_types_all,
    "LocalComposedEvidenceEncoder",
    "validate_agent_evidence_set",
    "validate_composed_evidence",
    "validate_composed_evidence_set",
    "validate_trajectory_evidence_set",
]
