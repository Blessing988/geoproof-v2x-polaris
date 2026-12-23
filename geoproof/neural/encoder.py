"""Unfused Milestone 2A encoder bundle at the model-input/neural boundary."""

from __future__ import annotations

from collections.abc import Mapping

from torch import nn

from geoproof.exceptions import ContractValidationError
from geoproof.model_input.types import CooperativeBatch, GeoProofBatch, TrajectoryBatch
from geoproof.model_input.validation import validated_inference_view
from geoproof.neural.camera import CameraEvidenceEncoder
from geoproof.neural.context import (
    MapEvidenceEncoder,
    TrafficSignalEvidenceEncoder,
    TrajectoryEvidenceEncoder,
)
from geoproof.neural.lidar import PortablePointPillarEvidenceEncoder
from geoproof.neural.types import (
    CooperativeLocalEvidence,
    EvidenceEncoderConfig,
    GeoProofLocalEvidence,
    TrajectoryLocalEvidence,
)
from geoproof.neural.validation import validate_local_evidence


class LocalEvidenceEncoders(nn.Module):
    """Run only source-local encoders; deliberately contains no modality or agent fusion."""

    def __init__(self, config: EvidenceEncoderConfig, *, camera_backbone: nn.Module) -> None:
        super().__init__()
        self.config = config
        self.camera = CameraEvidenceEncoder(config, camera_backbone)
        self.lidar = PortablePointPillarEvidenceEncoder(config)
        self.trajectory = TrajectoryEvidenceEncoder(config)
        self.map = MapEvidenceEncoder(config)
        self.traffic_signal = TrafficSignalEvidenceEncoder(config)

    def forward(self, batch: GeoProofBatch) -> GeoProofLocalEvidence:
        batch = validated_inference_view(batch)
        if isinstance(batch, CooperativeBatch):
            result: GeoProofLocalEvidence = CooperativeLocalEvidence(
                cameras=self.camera(batch),
                lidars=self.lidar(batch),
                maps=self.map(batch),
                traffic_signals=self.traffic_signal(batch),
            )
        elif isinstance(batch, TrajectoryBatch):
            result = TrajectoryLocalEvidence(
                trajectories=self.trajectory(batch),
                maps=self.map(batch),
                traffic_signals=self.traffic_signal(batch),
            )
        else:  # pragma: no cover - GeoProofBatch type alias runtime guard
            raise ContractValidationError(f"Unsupported canonical batch {type(batch)!r}")
        validate_local_evidence(result)
        return result

    def parameter_accounting(self) -> Mapping[str, Mapping[str, int]]:
        """Stable module-level count for the Milestone 2A report and run artifacts."""

        def counts(module: nn.Module) -> dict[str, int]:
            return {
                "parameters": sum(parameter.numel() for parameter in module.parameters()),
                "trainable_parameters": sum(
                    parameter.numel() for parameter in module.parameters() if parameter.requires_grad
                ),
            }
        camera = counts(self.camera)
        camera_backbone = counts(self.camera.backbone)
        return {
            "camera_backbone": camera_backbone,
            "camera_projection_and_pooling": {
                "parameters": camera["parameters"] - camera_backbone["parameters"],
                "trainable_parameters": (
                    camera["trainable_parameters"]
                    - camera_backbone["trainable_parameters"]
                ),
            },
            "lidar": counts(self.lidar),
            "trajectory": counts(self.trajectory),
            "map": counts(self.map),
            "traffic_signal": counts(self.traffic_signal),
            # D_e is a common interface width; M2A deliberately has no shared
            # cross-modality projection/fusion parameter block.
            "shared_token_projection": {
                "parameters": 0,
                "trainable_parameters": 0,
            },
            "total": counts(self),
        }


__all__ = ["LocalEvidenceEncoders"]
