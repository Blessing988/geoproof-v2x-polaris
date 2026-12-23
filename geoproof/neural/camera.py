"""Independent SigLIP2 camera encoding with exact spatial/source traceability."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from geoproof.contracts.serialization import file_sha256
from geoproof.exceptions import ContractValidationError
from geoproof.model_input.types import CooperativeBatch, ObservationStatus
from geoproof.model_input.validation import validated_inference_view
from geoproof.neural.common import (
    GEOMETRY_DESCRIPTOR_WIDTH,
    FourierTimeEncoder,
    RegionalQueryResampler,
    empty_token_set,
    exact_coordinate_frame_table,
    regional_attention_mask,
    regional_supports,
    retain_inference_provenance,
)
from geoproof.neural.types import (
    EVIDENCE_TOKEN_INTERFACE_VERSION,
    EvidenceEncoderConfig,
    EvidenceEffectiveSupportScopeCode,
    EvidenceGeometry,
    EvidenceModalityCode,
    EvidenceSourceAvailabilityCode,
    EvidenceSourceGeometry,
    EvidenceSourceRecord,
    EvidenceTokenSet,
    EvidenceTokenTypeCode,
    GeometryKindCode,
)
from geoproof.neural.validation import validate_evidence_token_set


SIGLIP2_MODEL_ID = "google/siglip2-so400m-patch14-384"
SIGLIP2_REVISION = "e8e487298228002f3d8a82e0cd5c8ea9c567f57f"
SIGLIP2_WEIGHT_SHA256 = "9f4f4a49f908ef0c979bce8ff5a5c0e88882dc6c5dc4304387cbbd152558e2c2"
SIGLIP2_WEIGHT_SIZE_BYTES = 4_544_143_072
SIGLIP2_VISION_PARAMETER_COUNT = 428_225_600


@dataclass(frozen=True, slots=True)
class Siglip2ArtifactIdentity:
    model_id: str = SIGLIP2_MODEL_ID
    revision: str = SIGLIP2_REVISION
    weight_sha256: str = SIGLIP2_WEIGHT_SHA256
    weight_size_bytes: int = SIGLIP2_WEIGHT_SIZE_BYTES
    vision_parameter_count: int = SIGLIP2_VISION_PARAMETER_COUNT
    license: str = "Apache-2.0"
    image_size: int = 384
    patch_size: int = 14
    hidden_size: int = 1152
    hidden_layers: int = 27
    attention_heads: int = 16


@dataclass(frozen=True, slots=True)
class _BackboneLetterbox:
    """Exact model-input-pixel to backbone-canvas geometry for one packed tensor."""

    source_height: int
    source_width: int
    scale: float
    top: int
    left: int
    resized_height: int
    resized_width: int

    @property
    def bottom(self) -> int:
        return self.top + self.resized_height

    @property
    def right(self) -> int:
        return self.left + self.resized_width

    def canvas_region_to_source(
        self, *, x_min: float, y_min: float, x_max: float, y_max: float
    ) -> tuple[tuple[float, float, float, float], bool]:
        """Clip a canvas region to genuine model-input pixels, never invented padding."""

        clipped_x_min = max(x_min, float(self.left))
        clipped_y_min = max(y_min, float(self.top))
        clipped_x_max = min(x_max, float(self.right))
        clipped_y_max = min(y_max, float(self.bottom))
        if clipped_x_max <= clipped_x_min or clipped_y_max <= clipped_y_min:
            return (0.0, 0.0, 0.0, 0.0), False
        return (
            (
                (clipped_x_min - self.left) / self.scale,
                (clipped_y_min - self.top) / self.scale,
                (clipped_x_max - self.left) / self.scale,
                (clipped_y_max - self.top) / self.scale,
            ),
            True,
        )

    def canvas_point_to_source(self, *, x: float, y: float) -> tuple[float, float, bool]:
        if not (self.left <= x < self.right and self.top <= y < self.bottom):
            return 0.0, 0.0, False
        return (x - self.left) / self.scale, (y - self.top) / self.scale, True


class Siglip2VisionBackbone(nn.Module):
    """Pinned vision-only wrapper; Transformers remains an optional dependency."""

    output_dim = 1152
    input_size = 384
    patch_size = 14

    def __init__(
        self,
        model: nn.Module,
        *,
        frozen: bool = True,
        weight_artifact_path: str | Path | None = None,
    ) -> None:
        super().__init__()
        self.model = model
        self.frozen = frozen
        self.weight_artifact_path = (
            None if weight_artifact_path is None else Path(weight_artifact_path).resolve()
        )
        config = getattr(getattr(model, "config", None), "vision_config", None)
        if config is None:
            config = getattr(model, "config", None)
        for name, expected in (
            ("hidden_size", self.output_dim),
            ("image_size", self.input_size),
            ("patch_size", self.patch_size),
        ):
            actual = getattr(config, name, None)
            if actual != expected:
                raise ContractValidationError(
                    f"Pinned SigLIP2 {name} mismatch: expected {expected}, observed {actual}"
                )
        if frozen:
            for parameter in self.model.parameters():
                parameter.requires_grad_(False)
            self.model.eval()

    @staticmethod
    def verify_weight_artifact(path: str | Path) -> Path:
        """Fail closed unless the pinned immutable SigLIP2 weight blob is exact."""

        artifact = Path(path).resolve()
        if not artifact.is_file():
            raise ContractValidationError(f"Pinned SigLIP2 weight artifact is absent: {artifact}")
        actual_size = artifact.stat().st_size
        if actual_size != SIGLIP2_WEIGHT_SIZE_BYTES:
            raise ContractValidationError(
                "Pinned SigLIP2 weight size mismatch: "
                f"expected {SIGLIP2_WEIGHT_SIZE_BYTES}, observed {actual_size}"
            )
        actual_sha256 = file_sha256(artifact)
        if actual_sha256 != SIGLIP2_WEIGHT_SHA256:
            raise ContractValidationError(
                "Pinned SigLIP2 weight SHA-256 mismatch: "
                f"expected {SIGLIP2_WEIGHT_SHA256}, observed {actual_sha256}"
            )
        return artifact

    @classmethod
    def from_pretrained(
        cls,
        *,
        cache_dir: str | Path | None = None,
        local_files_only: bool = False,
        frozen: bool = True,
    ) -> "Siglip2VisionBackbone":
        try:
            from transformers import SiglipVisionModel
            from huggingface_hub import hf_hub_download
        except ImportError as error:  # pragma: no cover - optional environment
            raise ContractValidationError(
                "SigLIP2 requires pinned Transformers and Hugging Face Hub dependencies"
            ) from error
        weight_artifact = hf_hub_download(
            repo_id=SIGLIP2_MODEL_ID,
            filename="model.safetensors",
            revision=SIGLIP2_REVISION,
            cache_dir=None if cache_dir is None else str(cache_dir),
            local_files_only=local_files_only,
        )
        verified_artifact = cls.verify_weight_artifact(weight_artifact)
        model = SiglipVisionModel.from_pretrained(
            SIGLIP2_MODEL_ID,
            revision=SIGLIP2_REVISION,
            cache_dir=None if cache_dir is None else str(cache_dir),
            local_files_only=local_files_only,
            use_safetensors=True,
        )
        count = sum(parameter.numel() for parameter in model.parameters())
        if count != SIGLIP2_VISION_PARAMETER_COUNT:
            raise ContractValidationError(
                f"Pinned SigLIP2 vision parameter mismatch: {count}"
            )
        return cls(
            model,
            frozen=frozen,
            weight_artifact_path=verified_artifact,
        )

    def train(self, mode: bool = True) -> "Siglip2VisionBackbone":
        super().train(mode)
        if self.frozen:
            self.model.eval()
        return self

    def forward(self, normalized_images: torch.Tensor) -> torch.Tensor:
        context = torch.no_grad() if self.frozen else torch.enable_grad()
        with context:
            output = self.model(
                pixel_values=normalized_images,
                interpolate_pos_encoding=False,
                return_dict=True,
            ).last_hidden_state
        patch_height = normalized_images.shape[-2] // self.patch_size
        patch_width = normalized_images.shape[-1] // self.patch_size
        if output.shape[1:] != (patch_height * patch_width, self.output_dim):
            raise ContractValidationError(
                "SigLIP2 patch output is inconsistent with the pinned configuration"
            )
        return output.reshape(
            normalized_images.shape[0], patch_height, patch_width, self.output_dim
        )


class CameraEvidenceEncoder(nn.Module):
    """SigLIP2 spatial local tokens, independently encoded before any fusion stage."""

    _sensor_descriptor_input_dim = 18

    def __init__(self, config: EvidenceEncoderConfig, backbone: nn.Module) -> None:
        super().__init__()
        self.config = config
        self.backbone = backbone
        input_dim = getattr(backbone, "output_dim", None)
        input_size = getattr(backbone, "input_size", None)
        patch_size = getattr(backbone, "patch_size", None)
        if not all(
            isinstance(value, int) and value > 0
            for value in (input_dim, input_size, patch_size)
        ):
            raise ContractValidationError(
                "Camera backbone must publish positive output_dim/input_size/patch_size"
            )
        self.backbone_output_dim = int(input_dim)
        self.backbone_input_size = int(input_size)
        self.backbone_patch_size = int(patch_size)
        if self.backbone_input_size < self.backbone_patch_size:
            raise ContractValidationError(
                "Camera backbone input size must contain at least one patch"
            )
        self.sensor_descriptor = nn.Sequential(
            nn.Linear(self._sensor_descriptor_input_dim, config.sensor_descriptor_dim),
            nn.LayerNorm(config.sensor_descriptor_dim),
            nn.GELU(),
            nn.Linear(config.sensor_descriptor_dim, config.sensor_descriptor_dim),
            nn.LayerNorm(config.sensor_descriptor_dim),
        )
        self.feature_norm = nn.LayerNorm(self.backbone_output_dim)
        self.film = nn.Linear(config.sensor_descriptor_dim, 2 * self.backbone_output_dim)
        self.time_encoder = FourierTimeEncoder()
        patch_geometry_dim = 3 + 1 + 9 + 1 + self.time_encoder.output_dim
        self.patch_geometry_projection = nn.Sequential(
            nn.Linear(patch_geometry_dim, config.evidence_dim),
            nn.GELU(),
            nn.Linear(config.evidence_dim, config.evidence_dim),
            nn.LayerNorm(config.evidence_dim),
        )
        self.visual_projection = nn.Sequential(
            nn.Linear(self.backbone_output_dim, config.evidence_dim),
            nn.GELU(),
            nn.Linear(config.evidence_dim, config.evidence_dim),
            nn.LayerNorm(config.evidence_dim),
        )
        rows, columns = self._query_shape
        self.resampler = RegionalQueryResampler(
            embedding_dim=config.evidence_dim,
            query_count=rows * columns,
            layer_count=config.camera_resampler_layers,
            attention_heads=config.attention_heads,
            ffn_dim=config.attention_ffn_dim,
            dropout=config.attention_dropout,
        )

    @property
    def _query_shape(self) -> tuple[int, int]:
        layouts = {16: (4, 4), 32: (4, 8), 64: (8, 8)}
        return layouts[self.config.camera_token_budget]

    def _backbone_letterbox(
        self, images: torch.Tensor
    ) -> tuple[torch.Tensor, _BackboneLetterbox]:
        if images.dtype is not torch.uint8 or images.ndim != 4 or images.shape[1] != 3:
            raise ContractValidationError("Camera encoder requires canonical uint8 NCHW RGB")
        source_height, source_width = int(images.shape[-2]), int(images.shape[-1])
        scale = min(
            self.backbone_input_size / source_height,
            self.backbone_input_size / source_width,
        )
        resized_height = max(1, min(self.backbone_input_size, round(source_height * scale)))
        resized_width = max(1, min(self.backbone_input_size, round(source_width * scale)))
        top = (self.backbone_input_size - resized_height) // 2
        left = (self.backbone_input_size - resized_width) // 2
        values = images.to(dtype=torch.float32).div(255.0)
        resized = F.interpolate(
            values,
            size=(resized_height, resized_width),
            mode="bilinear",
            align_corners=False,
        )
        canvas = torch.zeros(
            (
                images.shape[0],
                3,
                self.backbone_input_size,
                self.backbone_input_size,
            ),
            dtype=resized.dtype,
            device=images.device,
        )
        canvas[:, :, top : top + resized_height, left : left + resized_width] = resized
        return canvas.sub(0.5).div(0.5), _BackboneLetterbox(
            source_height=source_height,
            source_width=source_width,
            scale=scale,
            top=top,
            left=left,
            resized_height=resized_height,
            resized_width=resized_width,
        )

    @staticmethod
    def _rotation_6d(matrix: torch.Tensor) -> torch.Tensor:
        return matrix[:3, :2].reshape(-1)

    def _sensor_descriptor_inputs(
        self, batch: CooperativeBatch, *, camera_index: int
    ) -> torch.Tensor:
        record = batch.cameras.records[camera_index]
        observation = batch.observations[record.observation_index]
        device = batch.cameras.images.device
        intrinsic_valid = bool(batch.cameras.intrinsic_valid[camera_index].item())
        transform_valid = bool(batch.cameras.sensor_to_agent_valid[camera_index].item())
        intrinsics = (
            batch.cameras.model_intrinsics[camera_index].to(device=device, dtype=torch.float32)
            if intrinsic_valid
            else torch.zeros((3, 3), dtype=torch.float32, device=device)
        )
        transform = (
            batch.cameras.sensor_to_agent[camera_index].to(device=device, dtype=torch.float32)
            if transform_valid
            else torch.zeros((4, 4), dtype=torch.float32, device=device)
        )
        role = batch.agents.role[
            observation.batch_index, observation.agent_index
        ].to(dtype=torch.float32)
        values = torch.cat(
            (
                torch.tensor(
                    [
                        math.log1p(record.output_height),
                        math.log1p(record.output_width),
                        float(intrinsics[0, 0].item()) / max(record.output_width, 1),
                        float(intrinsics[1, 1].item()) / max(record.output_height, 1),
                        float(intrinsics[0, 2].item()) / max(record.output_width, 1),
                        float(intrinsics[1, 2].item()) / max(record.output_height, 1),
                        float(intrinsic_valid),
                    ],
                    dtype=torch.float32,
                    device=device,
                ),
                self._rotation_6d(transform),
                transform[:3, 3],
                torch.tensor(
                    [float(transform_valid), float(role.item())],
                    dtype=torch.float32,
                    device=device,
                ),
            )
        )
        if values.shape != (self._sensor_descriptor_input_dim,):
            raise ContractValidationError("Camera sensor descriptor has an invalid width")
        return values

    def _patch_metadata(
        self,
        batch: CooperativeBatch,
        *,
        camera_index: int,
        patch_height: int,
        patch_width: int,
        letterbox: _BackboneLetterbox,
    ) -> torch.Tensor:
        record = batch.cameras.records[camera_index]
        observation = batch.observations[record.observation_index]
        device = batch.cameras.images.device
        intrinsic_valid = bool(batch.cameras.intrinsic_valid[camera_index].item())
        optical_basis_valid = bool(
            batch.cameras.optical_to_sensor_basis_valid[camera_index].item()
        )
        transform_valid = bool(batch.cameras.sensor_to_agent_valid[camera_index].item())
        intrinsics = batch.cameras.model_intrinsics[camera_index].to(
            device=device, dtype=torch.float64
        )
        optical_to_sensor_basis = (
            batch.cameras.optical_to_sensor_basis[camera_index].to(
                device=device, dtype=torch.float64
            )
        )
        transform = batch.cameras.sensor_to_agent[camera_index].to(
            device=device, dtype=torch.float32
        )
        if not transform_valid:
            transform = torch.zeros((4, 4), dtype=torch.float32, device=device)
        pose = torch.cat((self._rotation_6d(transform), transform[:3, 3]))
        delta = observation.signed_sensor_reference_delta
        delta_valid = delta is not None and math.isfinite(delta)
        time = self.time_encoder(
            torch.tensor([float(delta) if delta_valid else 0.0], device=device),
            torch.tensor([delta_valid], dtype=torch.bool, device=device),
        ).to(dtype=torch.float32)
        rows: list[torch.Tensor] = []
        # SigLIP2 uses a 384-pixel canvas with a 14-pixel stride.  Its 27x27
        # patch grid therefore covers [0, 378) in each axis; it does not
        # create a fictional fractional patch for the remaining six pixels.
        # Other conforming convolutional patch backbones use the same explicit
        # patch-stride geometry.
        patch_extent_x = float(self.backbone_patch_size)
        patch_extent_y = float(self.backbone_patch_size)
        for row in range(patch_height):
            for column in range(patch_width):
                source_x, source_y, content_valid = letterbox.canvas_point_to_source(
                    x=(column + 0.5) * patch_extent_x,
                    y=(row + 0.5) * patch_extent_y,
                )
                ray_valid = content_valid and intrinsic_valid and optical_basis_valid
                if ray_valid:
                    pixel = torch.tensor(
                        [source_x, source_y, 1.0], dtype=torch.float64, device=device
                    )
                    ray = optical_to_sensor_basis @ torch.linalg.solve(
                        intrinsics, pixel
                    )
                    ray = (ray / torch.linalg.vector_norm(ray)).to(dtype=torch.float32)
                else:
                    ray = torch.zeros((3,), dtype=torch.float32, device=device)
                rows.append(
                    torch.cat(
                        (
                            ray,
                            torch.tensor([float(ray_valid)], dtype=torch.float32, device=device),
                            pose,
                            torch.tensor(
                                [float(transform_valid)], dtype=torch.float32, device=device
                            ),
                            time[0],
                        )
                    )
                )
        return torch.stack(rows, dim=0)

    def _region_descriptors(
        self,
        *,
        patch_height: int,
        patch_width: int,
        letterbox: _BackboneLetterbox,
    ) -> tuple[list[tuple[float, ...]], list[tuple[bool, ...]]]:
        rows, columns = self._query_shape
        descriptors: list[tuple[float, ...]] = []
        validities: list[tuple[bool, ...]] = []
        patch_extent_x = float(self.backbone_patch_size)
        patch_extent_y = float(self.backbone_patch_size)
        for row_start, row_end in (
            (math.floor(index * patch_height / rows), math.ceil((index + 1) * patch_height / rows))
            for index in range(rows)
        ):
            for column_start, column_end in (
                (
                    math.floor(index * patch_width / columns),
                    math.ceil((index + 1) * patch_width / columns),
                )
                for index in range(columns)
            ):
                (u_min, v_min, u_max, v_max), has_source = (
                    letterbox.canvas_region_to_source(
                        x_min=column_start * patch_extent_x,
                        y_min=row_start * patch_extent_y,
                        x_max=column_end * patch_extent_x,
                        y_max=row_end * patch_extent_y,
                    )
                )
                if has_source:
                    descriptors.append(
                        (
                            u_min,
                            v_min,
                            u_max,
                            v_max,
                            (u_min + u_max) / 2.0,
                            (v_min + v_max) / 2.0,
                            float(row_start),
                            float(column_start),
                        )
                    )
                    validities.append((True,) * GEOMETRY_DESCRIPTOR_WIDTH)
                else:
                    descriptors.append((0.0,) * GEOMETRY_DESCRIPTOR_WIDTH)
                    validities.append((False,) * GEOMETRY_DESCRIPTOR_WIDTH)
        return descriptors, validities

    def _encode_camera_group(
        self,
        batch: CooperativeBatch,
        *,
        camera_indices: tuple[int, ...],
    ) -> tuple[torch.Tensor, int, int, _BackboneLetterbox]:
        """Encode the cameras belonging to one canonical sample only."""

        if not camera_indices:
            raise ContractValidationError("Camera sample group must not be empty")
        index = torch.tensor(
            camera_indices, dtype=torch.long, device=batch.cameras.images.device
        )
        normalized, letterbox = self._backbone_letterbox(
            batch.cameras.images.index_select(0, index)
        )
        features = self.backbone(normalized)
        if features.ndim != 4 or features.shape[-1] != self.backbone_output_dim:
            raise ContractValidationError(
                "Camera backbone must return [N,H_patch,W_patch,C]"
            )
        if features.shape[0] != len(camera_indices):
            raise ContractValidationError(
                "Camera backbone feature batch does not match its sample group"
            )
        patch_height, patch_width = int(features.shape[1]), int(features.shape[2])
        descriptor_inputs = torch.stack(
            [
                self._sensor_descriptor_inputs(batch, camera_index=camera_index)
                for camera_index in camera_indices
            ]
        )
        sensor_descriptor = self.sensor_descriptor(descriptor_inputs).to(
            dtype=features.dtype
        )
        gamma, beta = self.film(sensor_descriptor).chunk(2, dim=-1)
        conditioned = (
            (1.0 + gamma[:, None, None, :]) * self.feature_norm(features)
            + beta[:, None, None, :]
        )
        patch_metadata = torch.stack(
            [
                self._patch_metadata(
                    batch,
                    camera_index=camera_index,
                    patch_height=patch_height,
                    patch_width=patch_width,
                    letterbox=letterbox,
                )
                for camera_index in camera_indices
            ]
        )
        keys = self.visual_projection(conditioned) + self.patch_geometry_projection(
            patch_metadata.to(dtype=conditioned.dtype)
        ).reshape(
            len(camera_indices),
            patch_height,
            patch_width,
            self.config.evidence_dim,
        )
        keys = keys.reshape(
            len(camera_indices),
            patch_height * patch_width,
            self.config.evidence_dim,
        )
        query_rows, query_columns = self._query_shape
        attention_mask = regional_attention_mask(
            input_rows=patch_height,
            input_columns=patch_width,
            output_rows=query_rows,
            output_columns=query_columns,
            device=batch.cameras.images.device,
        )
        return (
            self.resampler(keys, attention_mask=attention_mask),
            patch_height,
            patch_width,
            letterbox,
        )

    def forward(self, batch: CooperativeBatch) -> EvidenceTokenSet:
        batch = validated_inference_view(batch)
        device = batch.cameras.images.device
        if not batch.cameras.records:
            return empty_token_set(
                embedding_dim=self.config.evidence_dim,
                source_root_uids=batch.identity.source_root_uids,
                provenance=batch.provenance,
                device=device,
                dtype=next(self.parameters()).dtype,
            )
        grouped_indices: dict[int, list[int]] = {}
        for camera_index, camera_record in enumerate(batch.cameras.records):
            observation = batch.observations[camera_record.observation_index]
            if not 0 <= observation.batch_index < len(batch.identity.sample_uids):
                raise ContractValidationError(
                    "Camera observation has an invalid canonical sample index"
                )
            grouped_indices.setdefault(observation.batch_index, []).append(camera_index)

        # Isolate the learnable camera path by canonical sample.  This makes a
        # W1 packed B=2 invocation use the same per-sample backbone, FiLM, and
        # attention shapes as W2's two independent B=1 ranks.  Stack the
        # outputs back into their original camera-record order without
        # detaching the gradient graph.
        encoded_by_camera: list[torch.Tensor | None] = [
            None for _ in batch.cameras.records
        ]
        patch_shape: tuple[int, int] | None = None
        letterbox: _BackboneLetterbox | None = None
        for sample_index in sorted(grouped_indices):
            camera_indices = tuple(grouped_indices[sample_index])
            group, group_height, group_width, group_letterbox = (
                self._encode_camera_group(
                    batch,
                    camera_indices=camera_indices,
                )
            )
            if patch_shape is None:
                patch_shape = (group_height, group_width)
                letterbox = group_letterbox
            elif patch_shape != (group_height, group_width) or letterbox != group_letterbox:
                raise ContractValidationError(
                    "Canonical camera sample groups disagree on backbone geometry"
                )
            for group_index, camera_index in enumerate(camera_indices):
                encoded_by_camera[camera_index] = group[group_index]
        if (
            patch_shape is None
            or letterbox is None
            or any(value is None for value in encoded_by_camera)
        ):
            raise ContractValidationError("Canonical camera sample grouping is incomplete")
        patch_height, patch_width = patch_shape
        resampled = torch.stack(
            [value for value in encoded_by_camera if value is not None], dim=0
        )
        query_rows, query_columns = self._query_shape
        region_supports = regional_supports(
            input_rows=patch_height,
            input_columns=patch_width,
            output_rows=query_rows,
            output_columns=query_columns,
        )
        per_camera_descriptors, per_camera_descriptor_valid = self._region_descriptors(
            patch_height=patch_height,
            patch_width=patch_width,
            letterbox=letterbox,
        )
        token_budget = self.config.camera_token_budget
        if resampled.shape[1] != token_budget:
            raise ContractValidationError("Camera token count disagrees with configured budget")

        sources: list[EvidenceSourceRecord] = []
        token_uids: list[str] = []
        sample_indices: list[int] = []
        time_indices: list[int] = []
        time_seconds: list[float] = []
        time_valid: list[bool] = []
        agent_indices: list[int] = []
        source_indices: list[int] = []
        provenance_indices: list[int] = []
        token_frames: list[str] = []
        geometry_descriptors: list[tuple[float, ...]] = []
        geometry_descriptor_valid: list[tuple[bool, ...]] = []
        support_offsets = [0]
        support_elements: list[int] = []
        source_to_agent: list[torch.Tensor] = []
        source_to_agent_valid: list[bool] = []
        source_to_world: list[torch.Tensor] = []
        source_to_world_valid: list[bool] = []
        calibration_ids: list[str | None] = []

        for camera_index, camera_record in enumerate(batch.cameras.records):
            observation = batch.observations[camera_record.observation_index]
            if observation.status is not ObservationStatus.VALID or observation.modality != "camera":
                raise ContractValidationError("Only valid canonical cameras may be encoded")
            timestamp_valid = observation.reference_timestamp is not None and math.isfinite(
                observation.reference_timestamp
            )
            source_uid = (
                f"packed_sample:{observation.batch_index:04d}:"
                f"sample:{batch.identity.sample_uids[observation.batch_index]}:"
                f"observation:{observation.observation_uid}"
            )
            sources.append(
                EvidenceSourceRecord(
                    source_uid=source_uid,
                    canonical_source_uid=observation.observation_uid,
                    canonical_root_uid=batch.identity.source_root_uids[observation.batch_index],
                    sample_index=observation.batch_index,
                    time_index=observation.time_index,
                    time_seconds=observation.reference_timestamp if timestamp_valid else None,
                    agent_index=observation.agent_index,
                    source_record_index=camera_index,
                    observation_index=camera_record.observation_index,
                    modality=EvidenceModalityCode.CAMERA,
                    availability=EvidenceSourceAvailabilityCode.VALID,
                    effective_support_scope=(
                        EvidenceEffectiveSupportScopeCode.SOURCE_ENCODED_UNION_CONSERVATIVE
                    ),
                    observation_status=observation.status,
                    coordinate_frame=observation.frame_id,
                    provenance_index=observation.provenance_index,
                    source_element_count=patch_height * patch_width,
                    encoded_element_count=patch_height * patch_width,
                )
            )
            agent_valid = bool(batch.cameras.sensor_to_agent_valid[camera_index].item())
            world_valid = bool(batch.cameras.sensor_to_world_valid[camera_index].item())
            source_to_agent.append(
                batch.cameras.sensor_to_agent[camera_index]
                if agent_valid
                else torch.zeros((4, 4), dtype=torch.float64, device=device)
            )
            source_to_agent_valid.append(agent_valid)
            source_to_world.append(
                batch.cameras.sensor_to_world[camera_index]
                if world_valid
                else torch.zeros((4, 4), dtype=torch.float64, device=device)
            )
            source_to_world_valid.append(world_valid)
            calibration_ids.append(observation.calibration_id)
            for region_index, support in enumerate(region_supports):
                token_uids.append(
                    f"camera:{source_uid}:region:{region_index:03d}"
                )
                sample_indices.append(observation.batch_index)
                time_indices.append(observation.time_index)
                time_seconds.append(
                    observation.reference_timestamp if timestamp_valid else 0.0
                )
                time_valid.append(timestamp_valid)
                agent_indices.append(observation.agent_index)
                source_indices.append(camera_index)
                provenance_indices.append(observation.provenance_index)
                token_frames.append(observation.frame_id)
                geometry_descriptors.append(per_camera_descriptors[region_index])
                geometry_descriptor_valid.append(per_camera_descriptor_valid[region_index])
                support_elements.extend(support)
                support_offsets.append(len(support_elements))

        count = len(token_uids)
        integer = lambda values, dtype=torch.int64: torch.tensor(  # noqa: E731
            values, dtype=dtype, device=device
        )
        frame_names = exact_coordinate_frame_table(token_frames)
        frame_to_index = {frame: index for index, frame in enumerate(frame_names)}
        frame_indices = [frame_to_index[frame] for frame in token_frames]
        result = EvidenceTokenSet(
            interface_version=EVIDENCE_TOKEN_INTERFACE_VERSION,
            embedding_dim=self.config.evidence_dim,
            embeddings=resampled.reshape(count, self.config.evidence_dim),
            valid=torch.ones((count,), dtype=torch.bool, device=device),
            sample_index=integer(sample_indices),
            source_root_index=integer(sample_indices),
            time_index=integer(time_indices),
            time_index_valid=torch.ones((count,), dtype=torch.bool, device=device),
            time_seconds=torch.tensor(time_seconds, dtype=torch.float64, device=device),
            time_valid=torch.tensor(time_valid, dtype=torch.bool, device=device),
            agent_index=integer(agent_indices),
            agent_valid=torch.ones((count,), dtype=torch.bool, device=device),
            source_index=integer(source_indices),
            source_modality=torch.full(
                (count,), int(EvidenceModalityCode.CAMERA), dtype=torch.int8, device=device
            ),
            token_type=torch.full(
                (count,),
                int(EvidenceTokenTypeCode.CAMERA_SPATIAL_REGION),
                dtype=torch.int8,
                device=device,
            ),
            source_availability=torch.full(
                (count,),
                int(EvidenceSourceAvailabilityCode.VALID),
                dtype=torch.int8,
                device=device,
            ),
            provenance_index=integer(provenance_indices),
            geometry=EvidenceGeometry(
                kind=torch.full(
                    (count,),
                    int(GeometryKindCode.CAMERA_IMAGE_REGION),
                    dtype=torch.int8,
                    device=device,
                ),
                coordinate_frame_index=integer(frame_indices),
                descriptor=torch.tensor(
                    geometry_descriptors, dtype=torch.float64, device=device
                ).reshape(count, GEOMETRY_DESCRIPTOR_WIDTH),
                descriptor_valid=torch.tensor(
                    geometry_descriptor_valid, dtype=torch.bool, device=device
                ).reshape(count, GEOMETRY_DESCRIPTOR_WIDTH),
                coordinate_frame_table=frame_names,
            ),
            source_geometry=EvidenceSourceGeometry(
                source_to_agent=torch.stack(source_to_agent),
                source_to_agent_valid=torch.tensor(
                    source_to_agent_valid, dtype=torch.bool, device=device
                ),
                source_to_world=torch.stack(source_to_world),
                source_to_world_valid=torch.tensor(
                    source_to_world_valid, dtype=torch.bool, device=device
                ),
                calibration_id_table=tuple(calibration_ids),
            ),
            support_offsets=integer(support_offsets),
            support_element_index=integer(support_elements),
            token_uid_table=tuple(token_uids),
            source_root_uid_table=batch.identity.source_root_uids,
            sources=tuple(sources),
            input_provenance=batch.provenance,
        )
        result = retain_inference_provenance(result)
        validate_evidence_token_set(result)
        return result


__all__ = [
    "SIGLIP2_MODEL_ID",
    "SIGLIP2_REVISION",
    "SIGLIP2_VISION_PARAMETER_COUNT",
    "SIGLIP2_WEIGHT_SHA256",
    "SIGLIP2_WEIGHT_SIZE_BYTES",
    "CameraEvidenceEncoder",
    "Siglip2ArtifactIdentity",
    "Siglip2VisionBackbone",
]
