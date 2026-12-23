"""Authoritative GeoProof-V2X Dataset Contract v1.4.1 domain types.

The corrected domain model was developed as a narrow amendment to the original
Milestone 1A implementation.  The implementation remains in ``v1_4`` so the
historical import path and Git history stay recoverable; all production code
from Milestone 1B onward imports this authoritative facade instead.
"""

from geoproof.contracts.v1_4 import *  # noqa: F403
from geoproof.contracts.v1_4 import (
    JSONValue,
    Matrix3,
    Matrix4,
    Matrix6,
    __all__ as _V1_4_EXPORTS,
)

CONTRACT_VERSION = "1.4.1"

__all__ = (*_V1_4_EXPORTS, "JSONValue", "Matrix3", "Matrix4", "Matrix6")
