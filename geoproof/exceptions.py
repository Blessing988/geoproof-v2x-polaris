"""Fail-closed exception hierarchy for GeoProof data infrastructure."""


class GeoProofError(Exception):
    """Base exception for an explicit GeoProof contract failure."""


class ContractValidationError(GeoProofError):
    """A canonical contract object violates a semantic invariant."""


class UnknownRawLayoutError(GeoProofError):
    """A raw layout was not explicitly registered by an adapter."""


class PayloadRootResolutionError(GeoProofError):
    """A logical payload role cannot be resolved unambiguously."""


class OverlayValidationError(GeoProofError):
    """An overlay is malformed, unsafe, or incompatible."""


class SplitAssignmentError(GeoProofError):
    """An official split manifest is internally inconsistent."""


class ReceiverSelectionError(GeoProofError):
    """Receiver identity is unavailable or conflicts with the protocol."""


class MetadataDecodingError(GeoProofError):
    """Metadata cannot be decoded under the bounded policy."""


class HiddenGroundTruthError(GeoProofError):
    """Unavailable ground truth was requested for local evaluation."""


class MissingAssetError(GeoProofError):
    """A required raw asset is missing without an approved exception."""


class TransformGraphError(GeoProofError):
    """A transform graph query is invalid, ambiguous, or disconnected."""


class AdapterValidationError(GeoProofError):
    """A raw record cannot be adapted without violating the contract."""

