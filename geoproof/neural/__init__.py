"""Dataset-agnostic local neural observation encoders for GeoProof-V2X."""

from geoproof.neural.camera import CameraEvidenceEncoder, Siglip2VisionBackbone
from geoproof.neural.context import (
    MapEvidenceEncoder,
    TrafficSignalEvidenceEncoder,
    TrajectoryEvidenceEncoder,
)
from geoproof.neural.encoder import LocalEvidenceEncoders
from geoproof.neural.lidar import PortablePointPillarEvidenceEncoder
from geoproof.neural.types import *  # noqa: F403
from geoproof.neural.validation import validate_evidence_token_set, validate_local_evidence

__all__ = [
    "CameraEvidenceEncoder",
    "LocalEvidenceEncoders",
    "MapEvidenceEncoder",
    "PortablePointPillarEvidenceEncoder",
    "Siglip2VisionBackbone",
    "TrafficSignalEvidenceEncoder",
    "TrajectoryEvidenceEncoder",
    "validate_evidence_token_set",
    "validate_local_evidence",
]
