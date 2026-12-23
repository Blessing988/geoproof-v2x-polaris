"""Trajectory-native, map, and traffic-signal local evidence encoders."""

from __future__ import annotations

import math

import torch
from torch import nn

from geoproof.exceptions import ContractValidationError
from geoproof.model_input.types import CooperativeBatch, GeoProofBatch, TrajectoryBatch
from geoproof.model_input.validation import validated_inference_view
from geoproof.neural.common import (
    GEOMETRY_DESCRIPTOR_WIDTH,
    FourierTimeEncoder,
    StableStringEncoder,
    empty_token_set,
    exact_coordinate_frame_table,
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


def _empty_source_geometry(*, source_count: int, device: torch.device) -> EvidenceSourceGeometry:
    return EvidenceSourceGeometry(
        source_to_agent=torch.zeros((source_count, 4, 4), dtype=torch.float64, device=device),
        source_to_agent_valid=torch.zeros((source_count,), dtype=torch.bool, device=device),
        source_to_world=torch.zeros((source_count, 4, 4), dtype=torch.float64, device=device),
        source_to_world_valid=torch.zeros((source_count,), dtype=torch.bool, device=device),
        calibration_id_table=(None,) * source_count,
    )


def _cooperative_reference_time(
    batch: CooperativeBatch, *, sample_index: int, time_index: int
) -> float | None:
    if time_index < 0:
        return None
    if not bool(batch.temporal.precise_time_valid[sample_index, time_index].item()):
        return None
    value = float(batch.temporal.reference_timestamp[sample_index, time_index].item())
    return value if math.isfinite(value) else None


def _batch_map_time(
    batch: GeoProofBatch, *, sample_index: int, time_index: int
) -> float | None:
    if isinstance(batch, CooperativeBatch):
        return _cooperative_reference_time(
            batch, sample_index=sample_index, time_index=time_index
        )
    return None


def _map_reference_only(
    batch: GeoProofBatch, *, batch_index: int, time_index: int
) -> bool:
    if isinstance(batch, CooperativeBatch):
        expected = (len(batch.identity.sample_uids), batch.temporal.valid.shape[1])
        if batch.maps.reference_only.shape != expected or not 0 <= time_index < expected[1]:
            raise ContractValidationError(
                "Cooperative map reference-only routing must be indexed by batch and time"
            )
        return bool(batch.maps.reference_only[batch_index, time_index].item())
    if isinstance(batch, TrajectoryBatch):
        expected = (len(batch.identity.sample_uids),)
        if batch.maps.reference_only.shape != expected:
            raise ContractValidationError(
                "Trajectory map reference-only routing must be indexed by batch"
            )
        return bool(batch.maps.reference_only[batch_index].item())
    raise ContractValidationError(f"Unsupported map batch {type(batch)!r}")


class TrajectoryEvidenceEncoder(nn.Module):
    """Encode native trajectory states without turning them into sensor detections."""

    def __init__(self, config: EvidenceEncoderConfig, *, string_embedding_dim: int = 64) -> None:
        super().__init__()
        self.config = config
        self.time_encoder = FourierTimeEncoder()
        self.class_encoder = StableStringEncoder(string_embedding_dim)
        self.subtype_encoder = StableStringEncoder(string_embedding_dim)
        # Physical trajectory state only: xy, nullable z, optional
        # geometry/motion values, and their validity masks.  Source row
        # numbers remain provenance/source identities and must never become a
        # learned numeric shortcut.
        numeric_dim = 17
        self.projection = nn.Sequential(
            nn.Linear(
                numeric_dim + self.time_encoder.output_dim + 2 * string_embedding_dim,
                config.evidence_dim,
            ),
            nn.LayerNorm(config.evidence_dim),
            nn.GELU(),
            nn.Linear(config.evidence_dim, config.evidence_dim),
            nn.LayerNorm(config.evidence_dim),
        )

    def forward(self, batch: TrajectoryBatch) -> EvidenceTokenSet:
        batch = validated_inference_view(batch)
        states = batch.trajectories
        device = states.xy.device
        count = int(states.xy.shape[0])
        if count == 0:
            return empty_token_set(
                embedding_dim=self.config.evidence_dim,
                source_root_uids=batch.identity.source_root_uids,
                provenance=batch.provenance,
                device=device,
                dtype=next(self.parameters()).dtype,
            )
        class_names: list[str] = []
        subtype_names: list[str] = []
        frames: list[str] = []
        source_uids: list[str] = []
        canonical_source_uids: list[str] = []
        routing_metadata = torch.stack(
            (
                states.state_scene_index,
                states.state_timestamp_index,
                states.class_mapping_index,
                states.state_track_index,
                states.coordinate_frame_index,
                states.provenance_index,
            ),
            dim=-1,
        ).detach().cpu().tolist()
        # Row numbers are read separately and used only below to preserve the
        # canonical source identity.  They never enter routing tensors or the
        # learned numeric/string feature path.
        source_row_values = states.source_row_number.detach().cpu().tolist()
        sample_indices = [int(row[0]) for row in routing_metadata]
        time_indices = [int(row[1]) for row in routing_metadata]
        for index, metadata in enumerate(routing_metadata):
            class_mapping = batch.ontology.observed_mappings[
                int(metadata[2])
            ]
            class_names.append(class_mapping.canonical_class)
            subtype_names.append(states.native_sub_type_table[index] or "")
            track = states.tracks[int(metadata[3])]
            canonical_source_uid = (
                f"trajectory:{track.canonical_track_uid}:"
                f"row:{int(source_row_values[index])}"
            )
            canonical_source_uids.append(canonical_source_uid)
            source_uids.append(
                f"packed_sample:{sample_indices[index]:04d}:"
                f"sample:{batch.identity.sample_uids[sample_indices[index]]}:"
                f"{canonical_source_uid}"
            )
            frames.append(
                batch.coordinate_frames.resolve(int(metadata[4]))
            )
        raw_state_time = states.state_timestamp_seconds
        time_valid = torch.isfinite(raw_state_time)
        if not bool(time_valid.all().item()):
            raise ContractValidationError("Canonical trajectory timestamps must be finite")
        raw_state_time_values = raw_state_time.detach().cpu().tolist()
        time_features = self.time_encoder(raw_state_time.to(dtype=torch.float32), time_valid)
        numeric = torch.cat(
            (
                states.xy.to(dtype=torch.float32),
                states.z.to(dtype=torch.float32).unsqueeze(-1),
                states.z_valid.to(dtype=torch.float32).unsqueeze(-1),
                states.dimensions_lwh.to(dtype=torch.float32),
                states.dimensions_valid.to(dtype=torch.float32).unsqueeze(-1),
                states.heading.to(dtype=torch.float32).unsqueeze(-1),
                states.heading_valid.to(dtype=torch.float32).unsqueeze(-1),
                states.velocity_xy.to(dtype=torch.float32),
                states.velocity_valid.to(dtype=torch.float32).unsqueeze(-1),
                states.acceleration_xyz.to(dtype=torch.float32),
                states.acceleration_valid.to(dtype=torch.float32).unsqueeze(-1),
            ),
            dim=-1,
        )
        if numeric.shape != (count, 17):
            raise ContractValidationError("Trajectory numeric state encoding has an invalid width")
        embeddings = self.projection(
            torch.cat(
                (
                    numeric,
                    time_features,
                    self.class_encoder(class_names, device=device),
                    self.subtype_encoder(subtype_names, device=device),
                ),
                dim=-1,
            )
        )
        descriptor = torch.zeros((count, GEOMETRY_DESCRIPTOR_WIDTH), dtype=torch.float64, device=device)
        descriptor[:, :2] = states.xy
        descriptor[:, 2] = states.z
        descriptor[:, 3:5] = states.velocity_xy.to(dtype=torch.float64)
        descriptor[:, 5] = states.heading.to(dtype=torch.float64)
        descriptor_valid = torch.zeros(
            (count, GEOMETRY_DESCRIPTOR_WIDTH), dtype=torch.bool, device=device
        )
        descriptor_valid[:, :2] = True
        descriptor_valid[:, 2] = states.z_valid
        descriptor_valid[:, 3:5] = states.velocity_valid.unsqueeze(-1).expand(-1, 2)
        descriptor_valid[:, 5] = states.heading_valid
        frame_table = exact_coordinate_frame_table(frames)
        frame_index = {frame: index for index, frame in enumerate(frame_table)}
        sources = tuple(
            EvidenceSourceRecord(
                source_uid=source_uids[index],
                canonical_source_uid=canonical_source_uids[index],
                canonical_root_uid=batch.identity.source_root_uids[sample_indices[index]],
                sample_index=sample_indices[index],
                time_index=time_indices[index],
                time_seconds=float(raw_state_time_values[index]),
                agent_index=-1,
                source_record_index=index,
                observation_index=-1,
                modality=EvidenceModalityCode.TRAJECTORY,
                availability=EvidenceSourceAvailabilityCode.VALID,
                effective_support_scope=(
                    EvidenceEffectiveSupportScopeCode.DIRECT_CSR_EXACT
                ),
                observation_status=None,
                coordinate_frame=frames[index],
                provenance_index=int(routing_metadata[index][5]),
                source_element_count=1,
                encoded_element_count=1,
            )
            for index in range(count)
        )
        result = EvidenceTokenSet(
            interface_version=EVIDENCE_TOKEN_INTERFACE_VERSION,
            embedding_dim=self.config.evidence_dim,
            embeddings=embeddings,
            valid=torch.ones((count,), dtype=torch.bool, device=device),
            sample_index=states.state_scene_index,
            source_root_index=states.state_scene_index,
            time_index=states.state_timestamp_index,
            time_index_valid=torch.ones((count,), dtype=torch.bool, device=device),
            time_seconds=states.state_timestamp_seconds,
            time_valid=torch.ones((count,), dtype=torch.bool, device=device),
            agent_index=torch.full((count,), -1, dtype=torch.int64, device=device),
            agent_valid=torch.zeros((count,), dtype=torch.bool, device=device),
            source_index=torch.arange(count, dtype=torch.int64, device=device),
            source_modality=torch.full(
                (count,), int(EvidenceModalityCode.TRAJECTORY), dtype=torch.int8, device=device
            ),
            token_type=torch.full(
                (count,), int(EvidenceTokenTypeCode.TRAJECTORY_STATE), dtype=torch.int8, device=device
            ),
            source_availability=torch.full(
                (count,),
                int(EvidenceSourceAvailabilityCode.VALID),
                dtype=torch.int8,
                device=device,
            ),
            provenance_index=states.provenance_index,
            geometry=EvidenceGeometry(
                kind=torch.full(
                    (count,),
                    int(GeometryKindCode.TRAJECTORY_POINT_STATE),
                    dtype=torch.int8,
                    device=device,
                ),
                coordinate_frame_index=torch.tensor(
                    [frame_index[frame] for frame in frames], dtype=torch.int64, device=device
                ),
                descriptor=descriptor,
                descriptor_valid=descriptor_valid,
                coordinate_frame_table=frame_table,
            ),
            source_geometry=_empty_source_geometry(source_count=count, device=device),
            support_offsets=torch.arange(count + 1, dtype=torch.int64, device=device),
            support_element_index=torch.zeros((count,), dtype=torch.int64, device=device),
            token_uid_table=tuple(source_uids),
            source_root_uid_table=batch.identity.source_root_uids,
            sources=sources,
            input_provenance=batch.provenance,
        )
        result = retain_inference_provenance(result)
        validate_evidence_token_set(result)
        return result


class MapEvidenceEncoder(nn.Module):
    """Encode typed canonical map features without flattening them into unlabeled points."""

    def __init__(self, config: EvidenceEncoderConfig, *, string_embedding_dim: int = 64) -> None:
        super().__init__()
        self.config = config
        self.type_encoder = StableStringEncoder(string_embedding_dim)
        self.time_encoder = FourierTimeEncoder()
        # mean/min/max XYZ, source point count, and reference-only validity.
        self.projection = nn.Sequential(
            nn.Linear(11 + string_embedding_dim + self.time_encoder.output_dim, config.evidence_dim),
            nn.LayerNorm(config.evidence_dim),
            nn.GELU(),
            nn.Linear(config.evidence_dim, config.evidence_dim),
            nn.LayerNorm(config.evidence_dim),
        )

    def forward(self, batch: GeoProofBatch) -> EvidenceTokenSet:
        if isinstance(batch, CooperativeBatch):
            batch = validated_inference_view(batch)
        elif isinstance(batch, TrajectoryBatch):
            batch = validated_inference_view(batch)
        else:  # pragma: no cover - type alias runtime guard
            raise ContractValidationError(f"Unsupported map batch {type(batch)!r}")
        maps = batch.maps
        device = maps.geometry_xyz.device
        count = len(maps.records)
        if count == 0:
            return empty_token_set(
                embedding_dim=self.config.evidence_dim,
                source_root_uids=batch.identity.source_root_uids,
                provenance=batch.provenance,
                device=device,
                dtype=next(self.parameters()).dtype,
            )
        numeric_rows: list[torch.Tensor] = []
        type_names: list[str] = []
        time_values: list[float] = []
        time_is_valid: list[bool] = []
        source_uids: list[str] = []
        frames: list[str] = []
        supports: list[tuple[int, ...]] = []
        descriptors: list[tuple[float, ...]] = []
        descriptor_valid: list[tuple[bool, ...]] = []
        reference_only_flags: list[bool] = []
        sources: list[EvidenceSourceRecord] = []
        for index, record in enumerate(maps.records):
            points = maps.geometry_xyz[record.point_start : record.point_start + record.point_count]
            reference_only = _map_reference_only(
                batch,
                batch_index=record.batch_index,
                time_index=record.time_index,
            )
            reference_only_flags.append(reference_only)
            if record.point_count and not bool(torch.isfinite(points).all().item()):
                raise ContractValidationError("Canonical map geometry contains NaN/Inf")
            if reference_only and record.point_count:
                raise ContractValidationError(
                    "Reference-only map context cannot be emitted as inline geometry"
                )
            if record.point_count:
                points64 = points.to(dtype=torch.float64)
                mean = points64.mean(dim=0)
                minimum = points64.amin(dim=0)
                maximum = points64.amax(dim=0)
                numeric_rows.append(
                    torch.cat(
                        (
                            mean.to(dtype=torch.float32),
                            minimum.to(dtype=torch.float32),
                            maximum.to(dtype=torch.float32),
                            torch.tensor(
                                [math.log1p(record.point_count), 0.0],
                                dtype=torch.float32,
                                device=device,
                            ),
                        )
                    )
                )
                descriptors.append(
                    (
                        float(minimum[0].item()),
                        float(minimum[1].item()),
                        float(minimum[2].item()),
                        float(maximum[0].item()),
                        float(maximum[1].item()),
                        float(maximum[2].item()),
                        float(record.point_count),
                        0.0,
                    )
                )
                descriptor_valid.append((True, True, True, True, True, True, True, False))
                supports.append(tuple(range(record.point_count)))
            else:
                numeric_rows.append(
                    torch.tensor(
                        [0.0] * 9 + [0.0, 1.0 if reference_only else 0.0],
                        dtype=torch.float32,
                        device=device,
                    )
                )
                descriptors.append((0.0,) * GEOMETRY_DESCRIPTOR_WIDTH)
                descriptor_valid.append((False,) * GEOMETRY_DESCRIPTOR_WIDTH)
                supports.append(())
            time_value = _batch_map_time(
                batch, sample_index=record.batch_index, time_index=record.time_index
            )
            time_values.append(time_value if time_value is not None else 0.0)
            time_is_valid.append(time_value is not None)
            type_names.append(f"{record.canonical_type}:{record.native_type}")
            canonical_provenance_uid = batch.provenance.records[
                record.provenance_index
            ].canonical_uid
            canonical_source_uid = (
                f"map:{record.feature_uid}:time:{record.time_index}:"
                f"canonical_provenance:{canonical_provenance_uid}"
            )
            source_uid = (
                f"packed_sample:{record.batch_index:04d}:"
                f"sample:{batch.identity.sample_uids[record.batch_index]}:"
                f"{canonical_source_uid}"
            )
            source_uids.append(source_uid)
            frames.append(record.coordinate_frame)
            sources.append(
                EvidenceSourceRecord(
                    source_uid=source_uid,
                    canonical_source_uid=canonical_source_uid,
                    canonical_root_uid=batch.identity.source_root_uids[record.batch_index],
                    sample_index=record.batch_index,
                    time_index=record.time_index,
                    time_seconds=time_value,
                    agent_index=-1,
                    source_record_index=index,
                    observation_index=-1,
                    modality=EvidenceModalityCode.MAP,
                    availability=EvidenceSourceAvailabilityCode.VALID,
                    effective_support_scope=(
                        EvidenceEffectiveSupportScopeCode.DIRECT_CSR_EXACT
                        if record.point_count
                        else EvidenceEffectiveSupportScopeCode.PROVENANCE_ONLY
                    ),
                    observation_status=None,
                    coordinate_frame=record.coordinate_frame,
                    provenance_index=record.provenance_index,
                    source_element_count=max(1, record.point_count),
                    encoded_element_count=1,
                )
            )
        time_tensor = torch.tensor(time_values, dtype=torch.float32, device=device)
        time_valid = torch.tensor(time_is_valid, dtype=torch.bool, device=device)
        embeddings = self.projection(
            torch.cat(
                (
                    torch.stack(numeric_rows),
                    self.type_encoder(type_names, device=device),
                    self.time_encoder(time_tensor, time_valid),
                ),
                dim=-1,
            )
        )
        frame_table = exact_coordinate_frame_table(frames)
        frame_index = {frame: index for index, frame in enumerate(frame_table)}
        support_offsets = [0]
        support_elements: list[int] = []
        for support in supports:
            support_elements.extend(support)
            support_offsets.append(len(support_elements))
        result = EvidenceTokenSet(
            interface_version=EVIDENCE_TOKEN_INTERFACE_VERSION,
            embedding_dim=self.config.evidence_dim,
            embeddings=embeddings,
            valid=torch.ones((count,), dtype=torch.bool, device=device),
            sample_index=torch.tensor(
                [record.batch_index for record in maps.records], dtype=torch.int64, device=device
            ),
            source_root_index=torch.tensor(
                [record.batch_index for record in maps.records], dtype=torch.int64, device=device
            ),
            time_index=torch.tensor(
                [record.time_index for record in maps.records], dtype=torch.int64, device=device
            ),
            time_index_valid=torch.tensor(
                [record.time_index >= 0 for record in maps.records],
                dtype=torch.bool,
                device=device,
            ),
            time_seconds=torch.tensor(time_values, dtype=torch.float64, device=device),
            time_valid=time_valid,
            agent_index=torch.full((count,), -1, dtype=torch.int64, device=device),
            agent_valid=torch.zeros((count,), dtype=torch.bool, device=device),
            source_index=torch.arange(count, dtype=torch.int64, device=device),
            source_modality=torch.full(
                (count,), int(EvidenceModalityCode.MAP), dtype=torch.int8, device=device
            ),
            token_type=torch.full(
                (count,), int(EvidenceTokenTypeCode.MAP_FEATURE), dtype=torch.int8, device=device
            ),
            source_availability=torch.full(
                (count,),
                int(EvidenceSourceAvailabilityCode.VALID),
                dtype=torch.int8,
                device=device,
            ),
            provenance_index=torch.tensor(
                [record.provenance_index for record in maps.records],
                dtype=torch.int64,
                device=device,
            ),
            geometry=EvidenceGeometry(
                kind=torch.tensor(
                    [
                        int(
                            GeometryKindCode.MAP_REFERENCE_ONLY
                            if reference_only
                            else GeometryKindCode.MAP_GEOMETRY_BOUNDS
                        )
                        for reference_only in reference_only_flags
                    ],
                    dtype=torch.int8,
                    device=device,
                ),
                coordinate_frame_index=torch.tensor(
                    [frame_index[frame] for frame in frames], dtype=torch.int64, device=device
                ),
                descriptor=torch.tensor(descriptors, dtype=torch.float64, device=device),
                descriptor_valid=torch.tensor(
                    descriptor_valid, dtype=torch.bool, device=device
                ),
                coordinate_frame_table=frame_table,
            ),
            source_geometry=_empty_source_geometry(source_count=count, device=device),
            support_offsets=torch.tensor(support_offsets, dtype=torch.int64, device=device),
            support_element_index=torch.tensor(
                support_elements, dtype=torch.int64, device=device
            ),
            token_uid_table=tuple(source_uids),
            source_root_uid_table=batch.identity.source_root_uids,
            sources=tuple(sources),
            input_provenance=batch.provenance,
        )
        result = retain_inference_provenance(result)
        validate_evidence_token_set(result)
        return result


class TrafficSignalEvidenceEncoder(nn.Module):
    """Encode native signal state and nullable position without fabricating a 3D object."""

    def __init__(self, config: EvidenceEncoderConfig, *, string_embedding_dim: int = 64) -> None:
        super().__init__()
        self.config = config
        self.state_encoder = StableStringEncoder(string_embedding_dim)
        self.time_encoder = FourierTimeEncoder()
        self.projection = nn.Sequential(
            nn.Linear(5 + string_embedding_dim + self.time_encoder.output_dim, config.evidence_dim),
            nn.LayerNorm(config.evidence_dim),
            nn.GELU(),
            nn.Linear(config.evidence_dim, config.evidence_dim),
            nn.LayerNorm(config.evidence_dim),
        )

    def forward(self, batch: GeoProofBatch) -> EvidenceTokenSet:
        if isinstance(batch, CooperativeBatch):
            batch = validated_inference_view(batch)
        elif isinstance(batch, TrajectoryBatch):
            batch = validated_inference_view(batch)
        else:  # pragma: no cover - type alias runtime guard
            raise ContractValidationError(f"Unsupported signal batch {type(batch)!r}")
        signals = batch.signals
        device = signals.position_xyz.device
        count = len(signals.records)
        if count == 0:
            return empty_token_set(
                embedding_dim=self.config.evidence_dim,
                source_root_uids=batch.identity.source_root_uids,
                provenance=batch.provenance,
                device=device,
                dtype=next(self.parameters()).dtype,
            )
        raw_timestamp = signals.timestamp
        timestamp = raw_timestamp.to(dtype=torch.float32)
        timestamp_valid = signals.timestamp_valid & torch.isfinite(raw_timestamp)
        if not bool((~signals.timestamp_valid | timestamp_valid).all().item()):
            raise ContractValidationError("Valid canonical signal timestamps must be finite")
        position = signals.position_xyz.to(dtype=torch.float32)
        numeric = torch.cat(
            (
                position,
                signals.xy_valid.to(dtype=torch.float32).unsqueeze(-1),
                signals.z_valid.to(dtype=torch.float32).unsqueeze(-1),
            ),
            dim=-1,
        )
        signal_metadata = torch.stack(
            (signals.state_index, signals.coordinate_frame_index), dim=-1
        ).detach().cpu().tolist()
        state_names = [signals.state_table[int(row[0])] for row in signal_metadata]
        embeddings = self.projection(
            torch.cat(
                (
                    numeric,
                    self.state_encoder(state_names, device=device),
                    self.time_encoder(timestamp, timestamp_valid),
                ),
                dim=-1,
            )
        )
        frames = [
            batch.coordinate_frames.resolve(int(row[1])) for row in signal_metadata
        ]
        frame_table = exact_coordinate_frame_table(frames)
        frame_index = {frame: index for index, frame in enumerate(frame_table)}
        descriptor = torch.zeros((count, GEOMETRY_DESCRIPTOR_WIDTH), dtype=torch.float64, device=device)
        descriptor[:, :3] = signals.position_xyz
        descriptor_valid = torch.zeros(
            (count, GEOMETRY_DESCRIPTOR_WIDTH), dtype=torch.bool, device=device
        )
        descriptor_valid[:, :2] = signals.xy_valid.unsqueeze(-1).expand(-1, 2)
        descriptor_valid[:, 2] = signals.z_valid
        timestamp_valid_values = timestamp_valid.detach().cpu().tolist()
        raw_timestamp_values = raw_timestamp.detach().cpu().tolist()
        source_uids: list[str] = []
        sources: list[EvidenceSourceRecord] = []
        for index, record in enumerate(signals.records):
            canonical_provenance_uid = batch.provenance.records[
                record.provenance_index
            ].canonical_uid
            canonical_source_uid = (
                f"signal:{record.signal_uid}:time:{record.time_index}:"
                f"canonical_provenance:{canonical_provenance_uid}"
            )
            source_uid = (
                f"packed_sample:{record.batch_index:04d}:"
                f"sample:{batch.identity.sample_uids[record.batch_index]}:"
                f"{canonical_source_uid}"
            )
            source_uids.append(source_uid)
            is_time_valid = bool(timestamp_valid_values[index])
            sources.append(
                EvidenceSourceRecord(
                    source_uid=source_uid,
                    canonical_source_uid=canonical_source_uid,
                    canonical_root_uid=batch.identity.source_root_uids[record.batch_index],
                    sample_index=record.batch_index,
                    time_index=record.time_index,
                    time_seconds=(
                        float(raw_timestamp_values[index]) if is_time_valid else None
                    ),
                    agent_index=-1,
                    source_record_index=index,
                    observation_index=-1,
                    modality=EvidenceModalityCode.TRAFFIC_SIGNAL,
                    availability=EvidenceSourceAvailabilityCode.VALID,
                    effective_support_scope=(
                        EvidenceEffectiveSupportScopeCode.DIRECT_CSR_EXACT
                    ),
                    observation_status=None,
                    coordinate_frame=frames[index],
                    provenance_index=record.provenance_index,
                    source_element_count=1,
                    encoded_element_count=1,
                )
            )
        result = EvidenceTokenSet(
            interface_version=EVIDENCE_TOKEN_INTERFACE_VERSION,
            embedding_dim=self.config.evidence_dim,
            embeddings=embeddings,
            valid=torch.ones((count,), dtype=torch.bool, device=device),
            sample_index=torch.tensor(
                [record.batch_index for record in signals.records], dtype=torch.int64, device=device
            ),
            source_root_index=torch.tensor(
                [record.batch_index for record in signals.records], dtype=torch.int64, device=device
            ),
            time_index=torch.tensor(
                [record.time_index for record in signals.records], dtype=torch.int64, device=device
            ),
            time_index_valid=torch.tensor(
                [record.time_index >= 0 for record in signals.records],
                dtype=torch.bool,
                device=device,
            ),
            time_seconds=torch.where(
                timestamp_valid,
                signals.timestamp,
                torch.zeros_like(signals.timestamp),
            ),
            time_valid=timestamp_valid,
            agent_index=torch.full((count,), -1, dtype=torch.int64, device=device),
            agent_valid=torch.zeros((count,), dtype=torch.bool, device=device),
            source_index=torch.arange(count, dtype=torch.int64, device=device),
            source_modality=torch.full(
                (count,),
                int(EvidenceModalityCode.TRAFFIC_SIGNAL),
                dtype=torch.int8,
                device=device,
            ),
            token_type=torch.full(
                (count,),
                int(EvidenceTokenTypeCode.TRAFFIC_SIGNAL_STATE),
                dtype=torch.int8,
                device=device,
            ),
            source_availability=torch.full(
                (count,),
                int(EvidenceSourceAvailabilityCode.VALID),
                dtype=torch.int8,
                device=device,
            ),
            provenance_index=torch.tensor(
                [record.provenance_index for record in signals.records],
                dtype=torch.int64,
                device=device,
            ),
            geometry=EvidenceGeometry(
                kind=torch.full(
                    (count,),
                    int(GeometryKindCode.TRAFFIC_SIGNAL_POINT),
                    dtype=torch.int8,
                    device=device,
                ),
                coordinate_frame_index=torch.tensor(
                    [frame_index[frame] for frame in frames], dtype=torch.int64, device=device
                ),
                descriptor=descriptor,
                descriptor_valid=descriptor_valid,
                coordinate_frame_table=frame_table,
            ),
            source_geometry=_empty_source_geometry(source_count=count, device=device),
            support_offsets=torch.arange(count + 1, dtype=torch.int64, device=device),
            support_element_index=torch.zeros((count,), dtype=torch.int64, device=device),
            token_uid_table=tuple(source_uids),
            source_root_uid_table=batch.identity.source_root_uids,
            sources=tuple(sources),
            input_provenance=batch.provenance,
        )
        result = retain_inference_provenance(result)
        validate_evidence_token_set(result)
        return result


__all__ = [
    "MapEvidenceEncoder",
    "TrafficSignalEvidenceEncoder",
    "TrajectoryEvidenceEncoder",
]
