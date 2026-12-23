"""Fail-closed tensor schema and index validation for model-input v1."""

from __future__ import annotations

from typing import overload

import torch

from geoproof.contracts.camera_distortion import (
    CAMERA_DISTORTION_DESCRIPTOR_VERSION,
    CAMERA_DISTORTION_PROVENANCE_PREFIX,
    CameraDistortionModel,
    CameraPixelDomainState,
    camera_distortion_from_canonical_payload,
)
from geoproof.contracts.camera_geometry import (
    CAMERA_GEOMETRY_DESCRIPTOR_VERSION,
    CAMERA_GEOMETRY_PROVENANCE_PREFIX,
    CameraOpticalConvention,
    camera_geometry_evidence_from_canonical_payload,
)
from geoproof.exceptions import ContractValidationError
from geoproof.model_input.identity import batch_uid, stable_digest
from geoproof.model_input.inference import target_free_inference_view
from geoproof.model_input.types import (
    CooperativeBatch,
    GeoProofBatch,
    MODEL_INPUT_VERSION,
    MODEL_INPUT_VERSION_V1_0_0,
    MODEL_INPUT_VERSION_V1_0_1,
    MODEL_INPUT_VERSION_V1_0_2,
    ObservationStatus,
    PCD_EXACT_BOUNDARY_DISPOSITION,
    PCD_ZERO_TAIL_DISPOSITION,
    PCD_ZERO_TAIL_POLICY_ID,
    TrajectoryBatch,
)


TRANSFORM_ATOL = 1.0e-7


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ContractValidationError(message)


def _indices_in_range(values: torch.Tensor, upper: int, *, allow_negative: bool = False) -> bool:
    if values.numel() == 0:
        return True
    lower = -1 if allow_negative else 0
    return bool(((values >= lower) & (values < upper)).all().item())


def _determinant_3x3(matrices: torch.Tensor) -> torch.Tensor:
    """Return batched 3x3 determinants without a backend solver/JIT path.

    Camera bases are fixed-width contract tensors, so the closed-form
    determinant is both exact for the supported shape and portable across
    CPU, CUDA, and XPU.  Avoiding ``torch.linalg.det`` here also keeps schema
    validation independent of backend-specific batched linear-algebra
    kernels; this check is executed inside every model forward.
    """

    a = matrices[:, 0, 0]
    b = matrices[:, 0, 1]
    c = matrices[:, 0, 2]
    d = matrices[:, 1, 0]
    e = matrices[:, 1, 1]
    f = matrices[:, 1, 2]
    g = matrices[:, 2, 0]
    h = matrices[:, 2, 1]
    i = matrices[:, 2, 2]
    return (
        a * (e * i - f * h)
        - b * (d * i - f * g)
        + c * (d * h - e * g)
    )


def _validate_coordinate_frame_indices(
    values: torch.Tensor,
    *,
    row_count: int,
    table_size: int,
    label: str,
) -> None:
    _require(values.dtype == torch.int64, f"{label} coordinate-frame index must be int64")
    _require(
        values.shape == (row_count,),
        f"{label} coordinate-frame index must have shape [{row_count}]",
    )
    _require(
        _indices_in_range(values, table_size),
        f"{label} coordinate-frame index is out of range",
    )


_LEGACY_MODEL_INPUT_VERSIONS = {
    MODEL_INPUT_VERSION_V1_0_0,
    MODEL_INPUT_VERSION_V1_0_1,
    MODEL_INPUT_VERSION_V1_0_2,
}


def validate_cooperative_batch(
    batch: CooperativeBatch,
    *,
    interface_version: str = MODEL_INPUT_VERSION,
) -> None:
    if interface_version in _LEGACY_MODEL_INPUT_VERSIONS:
        from geoproof.model_input.frozen_validation import (
            validate_frozen_cooperative_batch,
        )

        validate_frozen_cooperative_batch(
            batch, interface_version=interface_version
        )
        return
    _require(
        interface_version == MODEL_INPUT_VERSION,
        f"Unsupported model-input validation interface {interface_version!r}",
    )
    batch_size = len(batch.identity.sample_uids)
    _require(batch_size > 0, "Batch identity cannot be empty")
    _require(
        len(batch.identity.source_root_uids) == batch_size,
        "Batch source-root identity count differs from its sample count",
    )
    _require(
        batch.identity.interface_version == MODEL_INPUT_VERSION,
        "Batch identity does not match the active model-input interface",
    )
    _require(
        batch.identity.camera_geometry_descriptor_version
        == CAMERA_GEOMETRY_DESCRIPTOR_VERSION,
        "Batch identity does not bind the active camera-geometry descriptor",
    )
    _require(
        batch.identity.camera_distortion_descriptor_version
        == CAMERA_DISTORTION_DESCRIPTOR_VERSION,
        "Batch identity does not bind the active camera-distortion descriptor",
    )
    _require(batch.temporal.valid.ndim == 2, "Temporal validity must have shape [B,T]")
    _require(batch.temporal.valid.shape[0] == batch_size, "Temporal B mismatch")
    time_size = batch.temporal.valid.shape[1]
    _require(
        batch.agents.valid.ndim == 3
        and batch.agents.valid.shape[:2] == (batch_size, time_size),
        "Agent validity must have shape [B,T,A]",
    )
    agent_size = batch.agents.valid.shape[2]
    _require(
        batch.agents.receiver.shape == batch.agents.valid.shape,
        "Receiver mask shape mismatch",
    )
    _require(
        batch.agents.physical.shape == batch.agents.valid.shape,
        "Physical-agent mask shape mismatch",
    )
    _require(
        bool((batch.agents.valid <= batch.agents.physical).all().item()),
        "A valid agent must be a physical canonical agent",
    )
    for batch_index in range(batch_size):
        for time_index in range(time_size):
            if batch.temporal.valid[batch_index, time_index]:
                _require(
                    int(batch.agents.receiver[batch_index, time_index].sum().item()) == 1,
                    "Every real cooperative time step requires one canonical receiver",
                )
            else:
                _require(
                    not bool(batch.agents.valid[batch_index, time_index].any().item()),
                    "Padded time steps cannot contain agents",
                )

    expected_transform_shape = (batch_size, time_size, agent_size, 4, 4)
    _require(
        tuple(batch.transforms.agent_to_world.shape) == expected_transform_shape,
        "agent_to_world shape mismatch",
    )
    _require(
        tuple(batch.transforms.pairwise_transform.shape)
        == (batch_size, time_size, agent_size, agent_size, 4, 4),
        "pairwise transform shape mismatch",
    )
    identity = torch.eye(4, dtype=torch.float64, device=batch.transforms.agent_to_world.device)
    for batch_index, time_index, agent_index in torch.nonzero(
        batch.transforms.agent_to_world_valid, as_tuple=False
    ).tolist():
        product = (
            batch.transforms.world_to_agent[batch_index, time_index, agent_index]
            @ batch.transforms.agent_to_world[batch_index, time_index, agent_index]
        )
        _require(
            torch.allclose(product, identity, rtol=0.0, atol=TRANSFORM_ATOL),
            "agent_to_world/world_to_agent inverse consistency failed",
        )
    for batch_index, time_index, source, target in torch.nonzero(
        batch.transforms.pairwise_transform_valid, as_tuple=False
    ).tolist():
        expected = (
            batch.transforms.world_to_agent[batch_index, time_index, target]
            @ batch.transforms.agent_to_world[batch_index, time_index, source]
        )
        actual = batch.transforms.pairwise_transform[
            batch_index, time_index, source, target
        ]
        _require(
            torch.allclose(actual, expected, rtol=0.0, atol=TRANSFORM_ATOL),
            "Pairwise source-to-target direction is inconsistent",
        )

    camera_count = len(batch.cameras.records)
    _require(batch.cameras.images.shape[0] == camera_count, "Camera row mismatch")
    _require(
        batch.cameras.index.dtype == torch.int64
        and batch.cameras.index.shape == (camera_count, 4),
        "Camera index mismatch",
    )
    _require(
        batch.cameras.raw_intrinsics.shape == (camera_count, 3, 3)
        and batch.cameras.model_intrinsics.shape == (camera_count, 3, 3),
        "Camera intrinsic shape mismatch",
    )
    _require(
        batch.cameras.optical_to_sensor_basis.shape == (camera_count, 3, 3),
        "Camera optical-to-sensor basis shape mismatch",
    )
    _require(
        batch.cameras.optical_to_sensor_basis.dtype == torch.float64,
        "Camera optical-to-sensor basis must use float64",
    )
    _require(
        batch.cameras.optical_to_sensor_basis_valid.dtype == torch.bool
        and batch.cameras.optical_to_sensor_basis_valid.shape == (camera_count,),
        "Camera optical-to-sensor basis validity mask mismatch",
    )
    _require(
        bool(batch.cameras.optical_to_sensor_basis_valid.all().item()),
        "Every packed camera requires authenticated optical-basis geometry",
    )
    if camera_count:
        bases = batch.cameras.optical_to_sensor_basis
        _require(
            bool(torch.isfinite(bases).all().item()),
            "Camera optical-to-sensor basis contains a non-finite value",
        )
        basis_identity = torch.eye(3, dtype=torch.float64, device=bases.device)
        products = torch.transpose(bases, 1, 2) @ bases
        _require(
            torch.allclose(
                products,
                basis_identity.expand_as(products),
                rtol=0.0,
                atol=TRANSFORM_ATOL,
            ),
            "Camera optical-to-sensor basis must be orthonormal",
        )
        determinants = _determinant_3x3(bases)
        _require(
            torch.allclose(
                determinants.abs(),
                torch.ones_like(determinants),
                rtol=0.0,
                atol=TRANSFORM_ATOL,
            ),
            "Camera optical-to-sensor basis determinant must have magnitude one",
        )
    lidar_count = len(batch.lidars.records)
    _require(
        batch.lidars.observation_index.shape == (lidar_count, 4),
        "LiDAR observation index mismatch",
    )
    _require(
        batch.lidars.xyz.shape[0] == batch.lidars.point_valid.shape[0]
        == batch.lidars.point_observation_index.shape[0],
        "LiDAR packed point arrays disagree",
    )
    _require(
        _indices_in_range(batch.lidars.point_observation_index, lidar_count),
        "LiDAR point observation index is out of range",
    )
    _require(
        batch.lidars.native_feature_values.numel()
        == batch.lidars.native_feature_point_index.numel()
        == batch.lidars.native_feature_name_index.numel(),
        "Native LiDAR feature coordinate arrays disagree",
    )
    _require(
        _indices_in_range(
            batch.lidars.native_feature_point_index, batch.lidars.xyz.shape[0]
        ),
        "Native LiDAR feature point index is out of range",
    )
    _require(
        _indices_in_range(
            batch.lidars.native_feature_name_index,
            len(batch.lidars.native_feature_name_table),
        ),
        "Native LiDAR feature name index is out of range",
    )
    camera_geometry_sidecars: list[list[tuple[str, str]]] = [
        [] for _ in range(batch_size)
    ]
    camera_distortion_sidecars: list[list[tuple[str, str]]] = [
        [] for _ in range(batch_size)
    ]
    for camera_row, record in enumerate(batch.cameras.records):
        _require(
            record.optical_convention
            == CameraOpticalConvention.OPENCV_PINHOLE_XYZ.value,
            "Camera record uses an unsupported optical convention",
        )
        _require(
            record.camera_geometry_descriptor_version
            == CAMERA_GEOMETRY_DESCRIPTOR_VERSION,
            "Camera record uses an unsupported geometry descriptor",
        )
        _require(
            len(record.camera_geometry_sha256) == 64
            and all(
                character in "0123456789abcdef"
                for character in record.camera_geometry_sha256
            ),
            "Camera record has an invalid geometry digest",
        )
        _require(
            record.camera_distortion_descriptor_version
            == CAMERA_DISTORTION_DESCRIPTOR_VERSION,
            "Camera record uses an unsupported distortion descriptor",
        )
        _require(
            len(record.camera_distortion_sha256) == 64
            and all(
                character in "0123456789abcdef"
                for character in record.camera_distortion_sha256
            ),
            "Camera record has an invalid distortion digest",
        )
        try:
            distortion_model = CameraDistortionModel(record.distortion_model)
            pixel_domain = CameraPixelDomainState(record.pixel_domain_state)
        except ValueError as error:
            raise ContractValidationError(
                "Camera record has an unsupported pixel-domain policy"
            ) from error
        _require(
            pixel_domain is CameraPixelDomainState.RECTIFIED_PINHOLE
            or (
                distortion_model is CameraDistortionModel.NONE
                and pixel_domain is CameraPixelDomainState.IDEAL_PINHOLE
            ),
            "Camera record is not ready for calibrated pinhole projection",
        )
        _require(
            0 <= record.observation_index < len(batch.observations),
            "Camera record observation route is invalid",
        )
        observation = batch.observations[record.observation_index]
        _require(
            observation.status is ObservationStatus.VALID
            and observation.modality == "camera",
            "Camera record must route to a valid camera observation",
        )
        packed_index = tuple(
            int(value) for value in batch.cameras.index[camera_row].tolist()
        )
        _require(
            packed_index
            == (
                observation.batch_index,
                observation.time_index,
                observation.agent_index,
                observation.sensor_slot,
            ),
            "Packed camera index differs from its observation route",
        )
        _require(
            0 <= observation.provenance_index < len(batch.provenance.records),
            "Camera observation provenance route is invalid",
        )
        observation_provenance = batch.provenance.records[
            observation.provenance_index
        ]
        _require(
            f"{CAMERA_GEOMETRY_PROVENANCE_PREFIX}{observation.observation_uid}"
            in observation_provenance.source_ids,
            "Camera observation provenance omits its geometry sidecar",
        )
        _require(
            f"{CAMERA_DISTORTION_PROVENANCE_PREFIX}{observation.observation_uid}"
            in observation_provenance.source_ids,
            "Camera observation provenance omits its distortion sidecar",
        )

        geometry_evidence = camera_geometry_evidence_from_canonical_payload(
            observation_id=observation.observation_uid,
            physical_sensor_frame_id=observation.frame_id,
            sha256=record.camera_geometry_sha256,
            canonical_payload_json=record.camera_geometry_payload_json,
        )
        geometry = geometry_evidence.descriptor
        expected_basis = torch.tensor(
            geometry.optical_to_sensor_basis,
            dtype=torch.float64,
            device=batch.cameras.optical_to_sensor_basis.device,
        )
        _require(
            torch.equal(
                batch.cameras.optical_to_sensor_basis[camera_row], expected_basis
            ),
            "Packed camera optical basis differs from its authenticated sidecar",
        )
        _require(
            record.optical_convention == geometry.optical_convention.value
            and record.camera_geometry_descriptor_version
            == geometry.descriptor_version,
            "Packed camera geometry fields differ from their authenticated sidecar",
        )

        distortion = camera_distortion_from_canonical_payload(
            observation_id=observation.observation_uid,
            sha256=record.camera_distortion_sha256,
            canonical_payload_json=record.camera_distortion_payload_json,
        )
        _require(
            record.distortion_model == distortion.distortion_model.value
            and record.pixel_domain_state == distortion.pixel_domain_state.value
            and record.camera_distortion_descriptor_version
            == distortion.descriptor_version,
            "Packed camera readiness fields differ from their authenticated sidecar",
        )
        _require(
            distortion.pinhole_projection_ready,
            "Authenticated camera sidecar is not pinhole-projection ready",
        )
        camera_geometry_sidecars[observation.batch_index].append(
            (observation.observation_uid, record.camera_geometry_sha256)
        )
        camera_distortion_sidecars[observation.batch_index].append(
            (observation.observation_uid, record.camera_distortion_sha256)
        )

    for batch_index in range(batch_size):
        selected_scene_uids = batch.temporal.scene_uid_table[batch_index]
        _require(
            len(selected_scene_uids) == time_size
            and selected_scene_uids[-1] is not None,
            "Cooperative sample identity has an invalid selected-scene route",
        )
        _require(
            batch.identity.source_root_uids[batch_index]
            == selected_scene_uids[-1],
            "Cooperative source-root identity differs from the selected current scene",
        )
        sample_payload = {
            "interface_version": batch.identity.interface_version,
            "root_kind": "cooperative",
            "source_canonical_uid": selected_scene_uids[-1],
            "selected_scene_uids": selected_scene_uids,
            "selected_time_indices": tuple(range(time_size)),
            "window_policy_id": batch.identity.sampling_policy_id,
            "preprocessing_policy_id": batch.identity.preprocessing_policy_id,
            "camera_geometry_descriptor_version": (
                batch.identity.camera_geometry_descriptor_version
            ),
            "camera_geometry_sidecars": tuple(
                sorted(camera_geometry_sidecars[batch_index])
            ),
            "camera_distortion_descriptor_version": (
                batch.identity.camera_distortion_descriptor_version
            ),
            "camera_distortion_sidecars": tuple(
                sorted(camera_distortion_sidecars[batch_index])
            ),
        }
        expected_sample_uid = (
            f"geoproof-sample-v1:{stable_digest(sample_payload)}"
        )
        _require(
            batch.identity.sample_uids[batch_index] == expected_sample_uid,
            "Cooperative sample identity does not commit its camera sidecars",
        )
    _require(
        batch.identity.batch_uid == batch_uid(batch.identity.sample_uids),
        "Batch identity does not commit its ordered sample identities",
    )
    for record in batch.lidars.records:
        _require(
            0 <= record.observation_index < len(batch.observations),
            "LiDAR record observation route is invalid",
        )
        observation = batch.observations[record.observation_index]
        _require(
            observation.status is ObservationStatus.VALID
            and observation.modality == "lidar",
            "LiDAR record must route to a valid LiDAR observation",
        )
        _require(
            0 <= observation.provenance_index < len(batch.provenance.records),
            "LiDAR observation provenance route is invalid",
        )
        provenance = batch.provenance.records[observation.provenance_index]
        compatibility = provenance.payload_compatibility
        if compatibility is not None:
            _require(
                compatibility.policy_id == PCD_ZERO_TAIL_POLICY_ID,
                "LiDAR compatibility policy is unknown",
            )
            _require(
                compatibility.raw_data_ref == observation.data_ref
                and compatibility.raw_sha256 == observation.raw_sha256,
                "LiDAR compatibility provenance does not identify the raw observation",
            )
            expected_disposition = (
                PCD_EXACT_BOUNDARY_DISPOSITION
                if compatibility.tail_length == 0
                else PCD_ZERO_TAIL_DISPOSITION
            )
            _require(
                compatibility.disposition == expected_disposition,
                "LiDAR compatibility disposition disagrees with the verified tail",
            )

    provenance_size = len(batch.provenance.records)
    object_count = int(batch.objects.boxes_center_size_quaternion.shape[0])
    _require(
        batch.objects.boxes_center_size_quaternion.shape == (object_count, 10)
        and batch.objects.valid.shape == (object_count,)
        and batch.objects.index.shape == (object_count, 4),
        "Object tensor rows do not align",
    )
    _validate_coordinate_frame_indices(
        batch.objects.coordinate_frame_index,
        row_count=object_count,
        table_size=len(batch.coordinate_frames.frame_ids),
        label="Object",
    )
    signal_count = len(batch.signals.records)
    _require(
        batch.signals.position_xyz.shape == (signal_count, 3),
        "Signal position row mismatch",
    )
    _validate_coordinate_frame_indices(
        batch.signals.coordinate_frame_index,
        row_count=signal_count,
        table_size=len(batch.coordinate_frames.frame_ids),
        label="Signal",
    )
    for record in batch.observations:
        _require(
            0 <= record.provenance_index < provenance_size,
            "Observation provenance route is invalid",
        )
    for tensor in (
        batch.objects.provenance_index,
        torch.tensor(
            [record.provenance_index for record in batch.maps.records],
            dtype=torch.int64,
        ),
        torch.tensor(
            [record.provenance_index for record in batch.signals.records],
            dtype=torch.int64,
        ),
    ):
        _require(
            _indices_in_range(tensor, provenance_size),
            "Major tensor row has an invalid provenance route",
        )
    _require(
        _indices_in_range(
            batch.objects.class_mapping_index,
            len(batch.ontology.observed_mappings),
        ),
        "Object class mapping index is invalid",
    )


def validate_trajectory_batch(
    batch: TrajectoryBatch,
    *,
    interface_version: str = MODEL_INPUT_VERSION,
) -> None:
    if interface_version in _LEGACY_MODEL_INPUT_VERSIONS:
        from geoproof.model_input.frozen_validation import (
            validate_frozen_trajectory_batch,
        )

        validate_frozen_trajectory_batch(
            batch, interface_version=interface_version
        )
        return
    _require(
        interface_version == MODEL_INPUT_VERSION,
        f"Unsupported model-input validation interface {interface_version!r}",
    )
    batch_size = len(batch.identity.sample_uids)
    _require(
        batch.identity.interface_version == MODEL_INPUT_VERSION,
        "Batch identity does not match the active model-input interface",
    )
    _require(
        batch.identity.camera_geometry_descriptor_version
        == CAMERA_GEOMETRY_DESCRIPTOR_VERSION,
        "Batch identity does not bind the active camera-geometry descriptor",
    )
    _require(
        batch.identity.camera_distortion_descriptor_version
        == CAMERA_DISTORTION_DESCRIPTOR_VERSION,
        "Batch identity does not bind the active camera-distortion descriptor",
    )
    trajectories = batch.trajectories
    state_count = trajectories.xy.shape[0]
    _require(
        trajectories.scene_offsets.shape == (batch_size + 1,),
        "Trajectory scene offsets must have shape [B+1]",
    )
    _require(
        int(trajectories.scene_offsets[-1].item()) == state_count,
        "Trajectory scene offsets do not cover all states",
    )
    _require(
        trajectories.timestamp_axis_offsets.shape == (batch_size + 1,),
        "Trajectory timestamp offsets must have shape [B+1]",
    )
    aligned = (
        trajectories.state_scene_index,
        trajectories.state_track_index,
        trajectories.state_timestamp_index,
        trajectories.state_timestamp_seconds,
        trajectories.coordinate_frame_index,
        trajectories.z,
        trajectories.z_valid,
        trajectories.dimensions_valid,
        trajectories.heading,
        trajectories.heading_valid,
        trajectories.velocity_valid,
        trajectories.acceleration_valid,
        trajectories.model_class_id,
        trajectories.class_mapping_index,
        trajectories.provenance_index,
        trajectories.source_row_number,
    )
    _require(
        all(tensor.shape[0] == state_count for tensor in aligned),
        "Trajectory state tensors do not align",
    )
    _require(trajectories.xy.shape == (state_count, 2), "Trajectory xy shape mismatch")
    _require(
        trajectories.dimensions_lwh.shape == (state_count, 3),
        "Trajectory dimension shape mismatch",
    )
    _require(
        trajectories.velocity_xy.shape == (state_count, 2),
        "Trajectory velocity shape mismatch",
    )
    _require(
        trajectories.acceleration_xyz.shape == (state_count, 3),
        "Trajectory acceleration shape mismatch",
    )
    for values, valid in (
        (trajectories.z, trajectories.z_valid),
        (trajectories.dimensions_lwh, trajectories.dimensions_valid),
        (trajectories.heading, trajectories.heading_valid),
        (trajectories.velocity_xy, trajectories.velocity_valid),
        (trajectories.acceleration_xyz, trajectories.acceleration_valid),
    ):
        missing = ~valid
        if missing.any():
            _require(
                bool((values[missing] == 0).all().item()),
                "Nullable trajectory placeholders must be zero and masked invalid",
            )
    _require(
        _indices_in_range(trajectories.state_scene_index, batch_size),
        "Trajectory scene index is out of range",
    )
    _validate_coordinate_frame_indices(
        trajectories.coordinate_frame_index,
        row_count=state_count,
        table_size=len(batch.coordinate_frames.frame_ids),
        label="Trajectory state",
    )
    _require(
        _indices_in_range(
            trajectories.provenance_index, len(batch.provenance.records)
        ),
        "Trajectory provenance index is out of range",
    )
    _require(
        _indices_in_range(
            trajectories.class_mapping_index, len(batch.ontology.observed_mappings)
        ),
        "Trajectory class mapping index is invalid",
    )
    _require(
        len(trajectories.native_sub_type_table) == state_count,
        "Trajectory native subtype table must align with states",
    )
    signal_count = len(batch.signals.records)
    _require(
        batch.signals.position_xyz.shape == (signal_count, 3),
        "Signal position row mismatch",
    )
    _validate_coordinate_frame_indices(
        batch.signals.coordinate_frame_index,
        row_count=signal_count,
        table_size=len(batch.coordinate_frames.frame_ids),
        label="Signal",
    )
    for record in batch.maps.records + batch.signals.records:
        _require(
            0 <= record.provenance_index < len(batch.provenance.records),
            "Trajectory context provenance route is invalid",
        )


def validate_batch(
    batch: GeoProofBatch,
    *,
    interface_version: str = MODEL_INPUT_VERSION,
) -> None:
    if isinstance(batch, CooperativeBatch):
        validate_cooperative_batch(batch, interface_version=interface_version)
    elif isinstance(batch, TrajectoryBatch):
        validate_trajectory_batch(batch, interface_version=interface_version)
    else:  # pragma: no cover
        raise ContractValidationError(f"Unsupported batch type {type(batch).__name__}")


@overload
def validated_inference_view(batch: CooperativeBatch) -> CooperativeBatch: ...


@overload
def validated_inference_view(batch: TrajectoryBatch) -> TrajectoryBatch: ...


def validated_inference_view(batch: GeoProofBatch) -> GeoProofBatch:
    """Return and validate the frozen target-free neural/inference view."""

    view = target_free_inference_view(batch)
    if isinstance(view, CooperativeBatch):
        validate_cooperative_batch(view)
    elif isinstance(view, TrajectoryBatch):
        validate_trajectory_batch(view)
    else:  # pragma: no cover
        raise ContractValidationError(
            f"Unsupported inference batch type {type(view).__name__}"
        )
    return view


__all__ = [
    "TRANSFORM_ATOL",
    "validate_batch",
    "validate_cooperative_batch",
    "validate_trajectory_batch",
    "validated_inference_view",
]
