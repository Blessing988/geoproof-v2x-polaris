"""Portable PointPillar-style local LiDAR evidence encoder for CPU and Intel XPU."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from geoproof.exceptions import ContractValidationError
from geoproof.model_input.types import CooperativeBatch, ObservationStatus
from geoproof.model_input.validation import validated_inference_view
from geoproof.neural.common import (
    GEOMETRY_DESCRIPTOR_WIDTH,
    RegionalQueryResampler,
    StableStringEncoder,
    deterministic_adaptive_average_pool2d,
    empty_token_set,
    exact_coordinate_frame_table,
    lidar_grid_shape,
    regional_attention_mask,
    retain_inference_provenance,
    signed_log1p,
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


LIDAR_POINT_SELECTION_POLICY_ID = "geoproof-pointpillar-source-order-pillar-cap-v1"


def _group_norm(channels: int) -> nn.GroupNorm:
    for groups in (16, 8, 4, 2, 1):
        if channels % groups == 0:
            return nn.GroupNorm(groups, channels)
    raise AssertionError("A GroupNorm group count must divide the channel count")


class _BEVStage(nn.Module):
    def __init__(self, input_channels: int, output_channels: int, *, stride: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(input_channels, output_channels, 3, stride=stride, padding=1),
            _group_norm(output_channels),
            nn.GELU(),
            nn.Conv2d(output_channels, output_channels, 3, padding=1),
            _group_norm(output_channels),
            nn.GELU(),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.layers(values)


class PortablePointPillarEvidenceEncoder(nn.Module):
    """Independent LiDAR encoder with no CUDA-only sparse/convolution dependencies."""

    _query_key_grid = (32, 32)

    def __init__(
        self,
        config: EvidenceEncoderConfig,
        *,
        channel_embedding_dim: int = 24,
        pillar_feature_dim: int = 64,
    ) -> None:
        super().__init__()
        self.config = config
        self.channel_embedding_dim = channel_embedding_dim
        self.pillar_feature_dim = pillar_feature_dim
        self.channel_name_encoder = StableStringEncoder(channel_embedding_dim)
        self.native_scalar_encoder = nn.Sequential(
            nn.Linear(channel_embedding_dim + 2, channel_embedding_dim),
            nn.GELU(),
            nn.Linear(channel_embedding_dim, channel_embedding_dim),
        )
        point_input_dim = 3 + 3 + 2 + channel_embedding_dim + 1
        self.point_encoder = nn.Sequential(
            nn.Linear(point_input_dim, pillar_feature_dim),
            nn.LayerNorm(pillar_feature_dim),
            nn.GELU(),
            nn.Linear(pillar_feature_dim, pillar_feature_dim),
            nn.GELU(),
        )
        # Frozen v1 channel progression: 64 -> 128 -> 256 -> 256.
        self.bev_stage_1 = _BEVStage(pillar_feature_dim, 128, stride=2)
        self.bev_stage_2 = _BEVStage(128, 256, stride=2)
        self.bev_stage_3 = _BEVStage(256, 256, stride=2)
        self.fpn_lateral_1 = nn.Conv2d(128, 256, 1)
        self.fpn_lateral_2 = nn.Conv2d(256, 256, 1)
        self.fpn_lateral_3 = nn.Conv2d(256, 256, 1)
        self.key_projection = nn.Sequential(
            nn.Linear(256, config.evidence_dim),
            nn.GELU(),
            nn.Linear(config.evidence_dim, config.evidence_dim),
            nn.LayerNorm(config.evidence_dim),
        )
        self.key_position_projection = nn.Sequential(
            nn.Linear(2, config.evidence_dim),
            nn.GELU(),
            nn.Linear(config.evidence_dim, config.evidence_dim),
        )
        rows, columns = lidar_grid_shape(config.lidar_token_budget)
        self.resampler = RegionalQueryResampler(
            embedding_dim=config.evidence_dim,
            query_count=rows * columns,
            layer_count=config.lidar_query_layers,
            attention_heads=config.attention_heads,
            ffn_dim=config.attention_ffn_dim,
            dropout=config.attention_dropout,
        )

    @staticmethod
    def _mean_by_index(
        values: torch.Tensor, inverse: torch.Tensor, group_count: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        sums = torch.zeros(
            (group_count, values.shape[-1]), dtype=values.dtype, device=values.device
        )
        sums.index_add_(0, inverse, values)
        counts = torch.zeros((group_count,), dtype=values.dtype, device=values.device)
        counts.index_add_(0, inverse, torch.ones_like(inverse, dtype=values.dtype))
        return sums / counts.clamp_min(1.0).unsqueeze(-1), counts

    def _native_point_features(
        self,
        batch: CooperativeBatch,
        *,
        point_start: int,
        point_count: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Keep generic native channels generic; no implicit intensity/time assumption."""

        summaries = torch.zeros(
            (point_count, self.channel_embedding_dim), dtype=torch.float32, device=device
        )
        counts = torch.zeros((point_count,), dtype=torch.float32, device=device)
        if batch.lidars.native_feature_values.numel() == 0:
            return summaries, counts
        point_indices = batch.lidars.native_feature_point_index
        selected = (point_indices >= point_start) & (
            point_indices < point_start + point_count
        )
        if not bool(selected.any().item()):
            return summaries, counts
        local_indices = point_indices[selected] - point_start
        values = batch.lidars.native_feature_values[selected]
        name_indices = batch.lidars.native_feature_name_index[selected]
        finite = torch.isfinite(values)
        local_indices = local_indices[finite]
        values = values[finite].to(dtype=torch.float32)
        name_indices = name_indices[finite]
        if values.numel() == 0:
            return summaries, counts
        name_features = self.channel_name_encoder(
            batch.lidars.native_feature_name_table, device=device
        )
        scalar_features = self.native_scalar_encoder(
            torch.cat(
                (
                    name_features[name_indices],
                    signed_log1p(values).unsqueeze(-1),
                    torch.ones_like(values).unsqueeze(-1),
                ),
                dim=-1,
            )
        )
        # Autocast may produce BF16 scalar embeddings while source-value
        # aggregation is intentionally accumulated in FP32.  index_add_ does
        # not implicitly promote its source, so make the numerically sensitive
        # accumulation dtype explicit without detaching gradients.
        summaries.index_add_(
            0, local_indices, scalar_features.to(dtype=summaries.dtype)
        )
        counts.index_add_(0, local_indices, torch.ones_like(values))
        summaries = summaries / counts.clamp_min(1.0).unsqueeze(-1)
        return summaries, counts

    def _cap_points_per_pillar(
        self,
        *,
        encoded_indices: torch.Tensor,
        pillar_key: torch.Tensor,
    ) -> torch.Tensor:
        """Select canonical row order within each pillar and make the cap auditable."""

        if encoded_indices.numel() == 0:
            return torch.empty((0,), dtype=torch.bool, device=encoded_indices.device)
        multiplier = int(encoded_indices.max().item()) + 1
        order = torch.argsort(pillar_key * multiplier + encoded_indices)
        ordered_key = pillar_key[order]
        starts = torch.zeros_like(ordered_key, dtype=torch.bool)
        starts[0] = True
        starts[1:] = ordered_key[1:] != ordered_key[:-1]
        group_index = starts.to(dtype=torch.int64).cumsum(dim=0) - 1
        group_start = torch.nonzero(starts, as_tuple=False).flatten()
        rank = torch.arange(order.numel(), device=order.device) - group_start[group_index]
        kept = rank < self.config.lidar_max_points_per_pillar
        result = torch.zeros_like(kept, dtype=torch.bool)
        result[order] = kept
        return result

    def _empty_dense_bev(self, *, device: torch.device) -> tuple[torch.Tensor, int, int]:
        grid_columns, grid_rows = self.config.lidar_grid_shape_xy
        return (
            torch.zeros(
                (1, self.pillar_feature_dim, grid_rows, grid_columns),
                dtype=torch.float32,
                device=device,
            ),
            grid_rows,
            grid_columns,
        )

    def _encode_observation(
        self,
        batch: CooperativeBatch,
        *,
        lidar_record_index: int,
    ) -> tuple[
        torch.Tensor,
        list[tuple[float, ...]],
        list[tuple[int, ...]],
        int,
        int,
    ]:
        record = batch.lidars.records[lidar_record_index]
        start, source_count = record.point_start, record.point_count
        xyz = batch.lidars.xyz[start : start + source_count]
        point_valid = batch.lidars.point_valid[start : start + source_count]
        device = xyz.device
        xmin, ymin, zmin, xmax, ymax, zmax = self.config.lidar_roi_xyzxyz
        finite = torch.isfinite(xyz).all(dim=-1)
        in_roi = (
            (xyz[:, 0] >= xmin)
            & (xyz[:, 0] < xmax)
            & (xyz[:, 1] >= ymin)
            & (xyz[:, 1] < ymax)
            & (xyz[:, 2] >= zmin)
            & (xyz[:, 2] < zmax)
        )
        eligible = point_valid & finite & in_roi
        encoded_indices = torch.nonzero(eligible, as_tuple=False).flatten()
        selected_xyz = xyz[eligible].to(dtype=torch.float32)
        dense_bev, grid_rows, grid_columns = self._empty_dense_bev(device=device)
        region_rows, region_columns = lidar_grid_shape(self.config.lidar_token_budget)
        region_count = region_rows * region_columns
        occupied_pillars = torch.zeros((region_count,), dtype=torch.float32, device=device)
        point_region = torch.empty((0,), dtype=torch.int64, device=device)

        if selected_xyz.numel() > 0:
            pillar_x_size, pillar_y_size = self.config.lidar_pillar_size_xy
            pillar_x = torch.floor((selected_xyz[:, 0] - xmin) / pillar_x_size).long()
            pillar_y = torch.floor((selected_xyz[:, 1] - ymin) / pillar_y_size).long()
            pillar_key = pillar_y * grid_columns + pillar_x
            keep = self._cap_points_per_pillar(
                encoded_indices=encoded_indices, pillar_key=pillar_key
            )
            encoded_indices = encoded_indices[keep]
            selected_xyz = selected_xyz[keep]
            pillar_x = pillar_x[keep]
            pillar_y = pillar_y[keep]
            pillar_key = pillar_key[keep]

            unique_key, inverse = torch.unique(
                pillar_key, sorted=True, return_inverse=True
            )
            pillar_count = int(unique_key.numel())
            if pillar_count > self.config.max_nonempty_pillars:
                observation = batch.observations[record.observation_index]
                raise ContractValidationError(
                    "LiDAR non-empty pillar count exceeds configured capacity; "
                    f"observation={observation.observation_uid!r}, "
                    f"observed={pillar_count}, "
                    f"capacity={self.config.max_nonempty_pillars}; truncation is forbidden"
                )
            xyz_mean, _ = self._mean_by_index(selected_xyz, inverse, pillar_count)
            cluster_offset = selected_xyz - xyz_mean[inverse]
            center_x = xmin + (pillar_x.to(dtype=torch.float32) + 0.5) * pillar_x_size
            center_y = ymin + (pillar_y.to(dtype=torch.float32) + 0.5) * pillar_y_size
            center_offset = torch.stack(
                (selected_xyz[:, 0] - center_x, selected_xyz[:, 1] - center_y), dim=-1
            )
            native_features, native_counts = self._native_point_features(
                batch, point_start=start, point_count=source_count, device=device
            )
            native_selected = native_features[encoded_indices]
            native_present = (native_counts[encoded_indices] > 0).to(dtype=torch.float32)
            scale = selected_xyz.new_tensor(
                ((xmax - xmin) / 2.0, (ymax - ymin) / 2.0, (zmax - zmin) / 2.0)
            )
            midpoint = selected_xyz.new_tensor(
                ((xmax + xmin) / 2.0, (ymax + ymin) / 2.0, (zmax + zmin) / 2.0)
            )
            point_input = torch.cat(
                (
                    (selected_xyz - midpoint) / scale,
                    cluster_offset
                    / selected_xyz.new_tensor((pillar_x_size, pillar_y_size, zmax - zmin)),
                    center_offset / selected_xyz.new_tensor((pillar_x_size, pillar_y_size)),
                    native_selected,
                    native_present.unsqueeze(-1),
                ),
                dim=-1,
            )
            point_features = self.point_encoder(point_input)
            pillar_features, _ = self._mean_by_index(point_features, inverse, pillar_count)
            unique_x = unique_key % grid_columns
            unique_y = torch.div(unique_key, grid_columns, rounding_mode="floor")
            # Keep the dense BEV accumulation/scatter in FP32 under autocast.
            # XPU index_put, like index_add_, requires an exact dtype match.
            dense_bev[0, :, unique_y, unique_x] = pillar_features.transpose(
                0, 1
            ).to(dtype=dense_bev.dtype)
            pillar_region_x = torch.clamp(
                torch.div(unique_x * region_columns, grid_columns, rounding_mode="floor"),
                max=region_columns - 1,
            )
            pillar_region_y = torch.clamp(
                torch.div(unique_y * region_rows, grid_rows, rounding_mode="floor"),
                max=region_rows - 1,
            )
            pillar_region = pillar_region_y * region_columns + pillar_region_x
            occupied_pillars = torch.bincount(
                pillar_region, minlength=region_count
            ).to(dtype=torch.float32)
            point_region = pillar_region[inverse]

        stage_1 = self.bev_stage_1(dense_bev)
        stage_2 = self.bev_stage_2(stage_1)
        stage_3 = self.bev_stage_3(stage_2)
        target_size = stage_3.shape[-2:]
        fpn = self.fpn_lateral_3(stage_3)
        fpn = fpn + F.interpolate(
            self.fpn_lateral_2(stage_2), size=target_size, mode="bilinear", align_corners=False
        )
        fpn = fpn + F.interpolate(
            self.fpn_lateral_1(stage_1), size=target_size, mode="bilinear", align_corners=False
        )
        key_rows, key_columns = self._query_key_grid
        keys = deterministic_adaptive_average_pool2d(
            fpn, (key_rows, key_columns)
        ).permute(0, 2, 3, 1)
        key_positions_y = torch.arange(key_rows, dtype=torch.float32, device=device)
        key_positions_x = torch.arange(key_columns, dtype=torch.float32, device=device)
        key_y, key_x = torch.meshgrid(key_positions_y, key_positions_x, indexing="ij")
        key_positions = torch.stack(
            (
                (key_x + 0.5) / key_columns * 2.0 - 1.0,
                (key_y + 0.5) / key_rows * 2.0 - 1.0,
            ),
            dim=-1,
        ).reshape(1, key_rows * key_columns, 2)
        key_features = self.key_projection(keys.reshape(1, key_rows * key_columns, 256))
        key_features = key_features + self.key_position_projection(key_positions)
        attention_mask = regional_attention_mask(
            input_rows=key_rows,
            input_columns=key_columns,
            output_rows=region_rows,
            output_columns=region_columns,
            device=device,
        )
        tokens = self.resampler(key_features, attention_mask=attention_mask).squeeze(0)

        region_width = (xmax - xmin) / region_columns
        region_height = (ymax - ymin) / region_rows
        descriptors: list[tuple[float, ...]] = []
        for region_index in range(region_count):
            row = region_index // region_columns
            column = region_index % region_columns
            point_count_in_region = (
                int((point_region == region_index).sum().item())
                if point_region.numel()
                else 0
            )
            descriptors.append(
                (
                    xmin + column * region_width,
                    ymin + row * region_height,
                    zmin,
                    xmin + (column + 1) * region_width,
                    ymin + (row + 1) * region_height,
                    zmax,
                    float(occupied_pillars[region_index].item()),
                    float(point_count_in_region),
                )
            )

        supports: list[tuple[int, ...]] = [tuple() for _ in range(region_count)]
        if point_region.numel():
            order = torch.argsort(point_region)
            sorted_regions = point_region[order]
            sorted_points = encoded_indices[order]
            counts = torch.bincount(sorted_regions, minlength=region_count)
            offsets = torch.cat(
                (
                    torch.zeros((1,), dtype=torch.int64, device=device),
                    counts.cumsum(dim=0),
                )
            )
            supports = [
                tuple(
                    int(value)
                    for value in sorted_points[
                        int(offsets[index].item()) : int(offsets[index + 1].item())
                    ].tolist()
                )
                for index in range(region_count)
            ]
        return tokens, descriptors, supports, source_count, int(encoded_indices.numel())

    def forward(self, batch: CooperativeBatch) -> EvidenceTokenSet:
        batch = validated_inference_view(batch)
        device = batch.lidars.xyz.device
        if not batch.lidars.records:
            return empty_token_set(
                embedding_dim=self.config.evidence_dim,
                source_root_uids=batch.identity.source_root_uids,
                provenance=batch.provenance,
                device=device,
                dtype=next(self.parameters()).dtype,
            )
        token_groups: list[torch.Tensor] = []
        descriptors: list[tuple[float, ...]] = []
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
        support_offsets = [0]
        support_elements: list[int] = []
        source_to_agent: list[torch.Tensor] = []
        source_to_agent_valid: list[bool] = []
        source_to_world: list[torch.Tensor] = []
        source_to_world_valid: list[bool] = []
        calibration_ids: list[str | None] = []

        for lidar_index, lidar_record in enumerate(batch.lidars.records):
            observation = batch.observations[lidar_record.observation_index]
            if observation.status is not ObservationStatus.VALID or observation.modality != "lidar":
                raise ContractValidationError("Only valid canonical LiDAR may be encoded")
            tokens, local_descriptors, local_supports, source_count, encoded_count = (
                self._encode_observation(batch, lidar_record_index=lidar_index)
            )
            emitted_source_index = len(sources)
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
                    source_record_index=lidar_index,
                    observation_index=lidar_record.observation_index,
                    modality=EvidenceModalityCode.LIDAR,
                    availability=EvidenceSourceAvailabilityCode.VALID,
                    # Spatial GroupNorm spans H/W in every BEV stage.  One
                    # selected point can therefore influence every regional
                    # key/query through normalization statistics even when it
                    # lies outside that token's direct metric region.
                    effective_support_scope=(
                        EvidenceEffectiveSupportScopeCode.SOURCE_ENCODED_UNION_EXACT
                        if encoded_count > 0
                        else EvidenceEffectiveSupportScopeCode.PROVENANCE_ONLY
                    ),
                    observation_status=observation.status,
                    coordinate_frame=observation.frame_id,
                    provenance_index=observation.provenance_index,
                    source_element_count=source_count,
                    encoded_element_count=encoded_count,
                    selection_policy_id=LIDAR_POINT_SELECTION_POLICY_ID,
                )
            )
            agent_transform_valid = bool(batch.lidars.sensor_to_agent_valid[lidar_index].item())
            world_transform_valid = bool(batch.lidars.sensor_to_world_valid[lidar_index].item())
            source_to_agent.append(
                batch.lidars.sensor_to_agent[lidar_index]
                if agent_transform_valid
                else torch.zeros((4, 4), dtype=torch.float64, device=device)
            )
            source_to_agent_valid.append(agent_transform_valid)
            source_to_world.append(
                batch.lidars.sensor_to_world[lidar_index]
                if world_transform_valid
                else torch.zeros((4, 4), dtype=torch.float64, device=device)
            )
            source_to_world_valid.append(world_transform_valid)
            calibration_ids.append(observation.calibration_id)
            # Learned queries, positional projections, convolution biases, and
            # normalization can produce nonzero internal states even when no
            # authoritative point survives validity/ROI/pillar selection. Such
            # query-only states are not evidence, but the valid canonical
            # source and its provenance remain explicitly retained.
            if encoded_count == 0:
                continue
            token_groups.append(tokens)
            descriptors.extend(local_descriptors)
            for token_index, local_support in enumerate(local_supports):
                token_uids.append(
                    f"lidar:{source_uid}:region:{token_index:03d}"
                )
                sample_indices.append(observation.batch_index)
                time_indices.append(observation.time_index)
                time_seconds.append(
                    observation.reference_timestamp if timestamp_valid else 0.0
                )
                time_valid.append(timestamp_valid)
                agent_indices.append(observation.agent_index)
                source_indices.append(emitted_source_index)
                provenance_indices.append(observation.provenance_index)
                token_frames.append(observation.frame_id)
                support_elements.extend(local_support)
                support_offsets.append(len(support_elements))

        if not token_groups:
            return empty_token_set(
                embedding_dim=self.config.evidence_dim,
                source_root_uids=batch.identity.source_root_uids,
                provenance=batch.provenance,
                device=device,
                dtype=next(self.parameters()).dtype,
                sources=tuple(sources),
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
            )
        embeddings = torch.cat(token_groups, dim=0)
        count = embeddings.shape[0]
        integer = lambda values, dtype=torch.int64: torch.tensor(  # noqa: E731
            values, dtype=dtype, device=device
        )
        frame_names = exact_coordinate_frame_table(token_frames)
        frame_to_index = {frame: index for index, frame in enumerate(frame_names)}
        frame_indices = [frame_to_index[frame] for frame in token_frames]
        result = EvidenceTokenSet(
            interface_version=EVIDENCE_TOKEN_INTERFACE_VERSION,
            embedding_dim=self.config.evidence_dim,
            embeddings=embeddings,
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
                (count,), int(EvidenceModalityCode.LIDAR), dtype=torch.int8, device=device
            ),
            token_type=torch.full(
                (count,),
                int(EvidenceTokenTypeCode.LIDAR_BEV_REGION),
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
                    int(GeometryKindCode.LIDAR_METRIC_REGION),
                    dtype=torch.int8,
                    device=device,
                ),
                coordinate_frame_index=integer(frame_indices),
                descriptor=torch.tensor(
                    descriptors, dtype=torch.float64, device=device
                ).reshape(count, GEOMETRY_DESCRIPTOR_WIDTH),
                descriptor_valid=torch.ones(
                    (count, GEOMETRY_DESCRIPTOR_WIDTH), dtype=torch.bool, device=device
                ),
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


__all__ = ["LIDAR_POINT_SELECTION_POLICY_ID", "PortablePointPillarEvidenceEncoder"]
