"""Canonical-derived persistent ledger-frame descriptors.

Model Input v1.0.1 intentionally preserved numeric agent/world transforms but
did not intern the destination global-frame string.  M2C therefore consumes a
sidecar built from the same canonical windows.  This module never consults
object annotations or receiver designation to choose a persistent frame.
"""

from __future__ import annotations

from collections.abc import Iterable
import math

import numpy as np

from geoproof.contracts.v1_5 import CooperativeScene, TrajectoryScene
from geoproof.exceptions import ContractValidationError, TransformGraphError
from geoproof.geometry.se3 import as_transform, identity_transform
from geoproof.geometry.transform_graph import TransformGraph
from geoproof.model_input.types import (
    CooperativeBatch,
    CooperativeWindow,
    TrajectoryBatch,
    TrajectoryTaskWindow,
)
from geoproof.world_ledger.types import (
    EvidenceOriginCode,
    LedgerFrameSource,
    LedgerFrameTransform,
    LedgerSampleDescriptor,
)


def m2b_agent_local_frame_id(
    sample_uid: str, time_index: int, physical_agent_uid: str
) -> str:
    """Exact frozen M2B destination-frame identity, reproduced by specification."""

    if not sample_uid or not physical_agent_uid or time_index < 0:
        raise ContractValidationError("M2B agent-local frame identity is incomplete")
    return (
        "geoproof-agent-local://"
        f"{sample_uid}/time/{time_index}/agent/{physical_agent_uid}"
    )


def _matrix_tuple(matrix: np.ndarray) -> tuple[tuple[float, float, float, float], ...]:
    value = as_transform(np.asarray(matrix, dtype=np.float64))
    return tuple(tuple(float(item) for item in row) for row in value)  # type: ignore[return-value]


def _covariance_tuple(
    covariance: np.ndarray | None,
) -> tuple[tuple[float, ...], ...] | None:
    if covariance is None:
        return None
    value = np.asarray(covariance, dtype=np.float64)
    if value.shape != (6, 6) or not np.isfinite(value).all():
        raise ContractValidationError("Ledger transform covariance must be finite 6x6")
    return tuple(tuple(float(item) for item in row) for row in value)


def _real_scenes(window: CooperativeWindow) -> tuple[CooperativeScene, ...]:
    return tuple(scene for scene in window.scenes if scene is not None)


def _sequence_identity(scenes: tuple[CooperativeScene, ...]) -> str:
    explicit = {
        scene.sequence_uid or scene.provenance.dataset.sequence_id
        for scene in scenes
        if scene.sequence_uid or scene.provenance.dataset.sequence_id
    }
    if len(explicit) > 1:
        raise ContractValidationError("One ledger window crosses sequence identities")
    if explicit:
        return next(iter(explicit))
    if len(scenes) == 1:
        return scenes[0].scene_uid
    raise ContractValidationError(
        "A multi-scene persistent ledger requires an authoritative sequence identity"
    )


def _inference_context_frames(scene: CooperativeScene) -> tuple[str, ...]:
    """Frames supplied to inference independently of physical annotations.

    Object boxes are target-only supervision.  Their coordinate frames must
    therefore never affect persistent-frame selection or appear in the M2C
    inference descriptor.  Map and signal context, by contrast, are observed
    model inputs and retain their exact canonical frame identities here.
    """

    frames: set[str] = {
        *(signal.frame_id for signal in scene.traffic_signals),
    }
    if scene.map_data is not None:
        frames.add(scene.map_data.coordinate_frame_id)
    return tuple(sorted(frames))


def _moving_frames(scene: CooperativeScene) -> set[str]:
    return {
        frame
        for agent in scene.agents
        for frame in (
            agent.pose_frame_id,
            *(sensor.frame_id for sensor in agent.sensors),
        )
    }


def _route_supported(scene: CooperativeScene, target: str) -> bool:
    if target not in scene.transform_graph.frames:
        return False
    graph = TransformGraph(scene.transform_graph)
    sources = {
        *(agent.pose_frame_id for agent in scene.agents),
        *_inference_context_frames(scene),
    }
    try:
        for source in sources:
            graph.resolve(source, target)
    except TransformGraphError:
        return False
    return True


def _common_declared_value(
    scenes: tuple[CooperativeScene, ...], values: Iterable[str | None]
) -> str | None:
    present = tuple(value for value in values if value)
    if len(present) != len(scenes) or len(set(present)) != 1:
        return None
    return present[0]


def _select_frame(
    scenes: tuple[CooperativeScene, ...],
    sequence_uid: str,
    *,
    sequence_scoped: bool,
) -> tuple[str, str, LedgerFrameSource, str]:
    """Return public frame ID, canonical graph target, source code, derivation."""

    moving = set().union(*(_moving_frames(scene) for scene in scenes))
    declarations = (
        (
            _common_declared_value(
                scenes,
                (scene.annotation_policy.annotation_coordinate_frame for scene in scenes),
            ),
            LedgerFrameSource.AUTHORITATIVE_GLOBAL,
            "canonical AnnotationPolicy.annotation_coordinate_frame",
        ),
        (
            _common_declared_value(
                scenes,
                (
                    scene.map_data.coordinate_frame_id if scene.map_data is not None else None
                    for scene in scenes
                ),
            ),
            LedgerFrameSource.AUTHORITATIVE_SEQUENCE_LOCAL,
            "canonical MapContext.coordinate_frame_id",
        ),
        (
            _common_declared_value(
                scenes,
                (scene.evaluation_protocol.evaluation_frame for scene in scenes),
            ),
            LedgerFrameSource.AUTHORITATIVE_GLOBAL,
            "canonical EvaluationProtocol.evaluation_frame",
        ),
    )
    for candidate, source, derivation in declarations:
        if candidate is None:
            continue
        if candidate in moving and (sequence_scoped or len(scenes) > 1):
            # Receiver/sensor evaluation frames may move.  They are legitimate
            # readout frames but not persistent ledger coordinates.  An
            # explicitly sequence-scoped first window may contain only one
            # real scene because the frozen history policy left-pads it.  It
            # must nevertheless choose the same stable frame as later windows
            # before a prior ledger can ever be cached for CONTINUE.
            continue
        if all(_route_supported(scene, candidate) for scene in scenes):
            return candidate, candidate, source, derivation

    common_frames = set(scenes[0].transform_graph.frames)
    for scene in scenes[1:]:
        common_frames.intersection_update(scene.transform_graph.frames)
    stable_candidates = tuple(
        frame
        for frame in sorted(common_frames - moving)
        if all(_route_supported(scene, frame) for scene in scenes)
    )
    if stable_candidates:
        selected = stable_candidates[0]
        return (
            selected,
            selected,
            LedgerFrameSource.CANONICAL_GRAPH_STABLE,
            "deterministic common non-agent TransformGraph frame with complete routes",
        )

    if len(scenes) != 1:
        raise ContractValidationError(
            "Canonical geometry has no stable receiver-independent common ledger frame"
        )
    anchor = min(
        scenes[0].agents,
        key=lambda agent: (agent.role.value, agent.agent_id),
    )
    public = (
        "geoproof-scene-anchor://"
        f"{sequence_uid}/scene/{scenes[0].scene_uid}/agent/{anchor.agent_id}"
    )
    if not _route_supported(scenes[0], anchor.pose_frame_id):
        raise ContractValidationError("Scene-local anchor does not have complete transform routes")
    return (
        public,
        anchor.pose_frame_id,
        LedgerFrameSource.DERIVED_SCENE_LOCAL_ANCHOR,
        (
            "receiver-independent single-scene anchor at canonical pose frame "
            f"{anchor.pose_frame_id!r} of sorted physical agent {anchor.agent_id!r}"
        ),
    )


def _resolved_record(
    *,
    scene: CooperativeScene,
    time_index: int,
    source_frame_id: str,
    canonical_source_frame_id: str,
    public_target_frame: str,
    canonical_target_frame: str,
    derivation_prefix: str,
) -> LedgerFrameTransform:
    graph = TransformGraph(scene.transform_graph)
    try:
        resolved = graph.resolve(canonical_source_frame_id, canonical_target_frame)
    except TransformGraphError as error:
        raise ContractValidationError(
            "No authoritative M2C frame route for "
            f"{canonical_source_frame_id!r}->{canonical_target_frame!r}"
        ) from error
    return LedgerFrameTransform(
        scene_uid=scene.scene_uid,
        time_index=time_index,
        source_frame_id=source_frame_id,
        canonical_source_frame_id=canonical_source_frame_id,
        target_frame_id=public_target_frame,
        transform_4x4=_matrix_tuple(resolved.matrix),
        transform_valid=True,
        covariance_6x6=_covariance_tuple(resolved.covariance),
        covariance_known=resolved.covariance_known,
        edge_ids=resolved.edge_ids,
        derivation=(
            f"{derivation_prefix}; canonical graph route "
            f"{canonical_source_frame_id!r}->{canonical_target_frame!r}"
        ),
    )


def build_cooperative_ledger_descriptors(
    windows: Iterable[CooperativeWindow], batch: CooperativeBatch
) -> tuple[LedgerSampleDescriptor, ...]:
    selected = tuple(windows)
    if len(selected) != len(batch.identity.sample_uids):
        raise ContractValidationError("Ledger windows and CooperativeBatch samples disagree")
    descriptors: list[LedgerSampleDescriptor] = []
    for sample_index, window in enumerate(selected):
        if window.sample_uid != batch.identity.sample_uids[sample_index]:
            raise ContractValidationError("Canonical window order differs from packed batch order")
        scenes = _real_scenes(window)
        if not scenes:
            raise ContractValidationError("Ledger descriptor cannot be built from padding only")
        sequence_uid = _sequence_identity(scenes)
        sequence_scoped = any(
            scene.sequence_uid or scene.provenance.dataset.sequence_id
            for scene in scenes
        )
        dataset_ids = {scene.provenance.dataset.dataset_id for scene in scenes}
        splits = {scene.split or "__unassigned__" for scene in scenes}
        if len(dataset_ids) != 1 or len(splits) != 1:
            raise ContractValidationError("One ledger sample crosses dataset or split boundaries")
        public_frame, canonical_target, source, derivation = _select_frame(
            scenes,
            sequence_uid,
            sequence_scoped=sequence_scoped,
        )
        routes: list[LedgerFrameTransform] = []
        for time_index, scene in enumerate(window.scenes):
            if scene is None:
                continue
            for agent in sorted(scene.agents, key=lambda item: (item.role.value, item.agent_id)):
                pseudo_frame = m2b_agent_local_frame_id(
                    window.sample_uid, time_index, agent.agent_id
                )
                routes.append(
                    _resolved_record(
                        scene=scene,
                        time_index=time_index,
                        source_frame_id=pseudo_frame,
                        canonical_source_frame_id=agent.pose_frame_id,
                        public_target_frame=public_frame,
                        canonical_target_frame=canonical_target,
                        derivation_prefix=(
                            "frozen M2B agent-local destination is definitionally the "
                            f"canonical AgentFrame.pose_frame_id {agent.pose_frame_id!r}"
                        ),
                    )
                )
            for frame in _inference_context_frames(scene):
                routes.append(
                    _resolved_record(
                        scene=scene,
                        time_index=time_index,
                        source_frame_id=frame,
                        canonical_source_frame_id=frame,
                        public_target_frame=public_frame,
                        canonical_target_frame=canonical_target,
                        derivation_prefix="canonical context frame retained exactly by M2B",
                    )
                )
        descriptors.append(
            LedgerSampleDescriptor(
                sample_uid=window.sample_uid,
                sequence_uid=sequence_uid,
                dataset_id=next(iter(dataset_ids)),
                split=next(iter(splits)),
                origin=EvidenceOriginCode.SENSOR_OBSERVATION,
                ledger_frame_id=public_frame,
                ledger_frame_source=source,
                ledger_frame_valid=True,
                frame_derivation=derivation,
                scene_uid_table=batch.temporal.scene_uid_table[sample_index],
                native_time_identity_table=(
                    batch.temporal.native_time_identity_table[sample_index]
                ),
                transforms=tuple(
                    sorted(routes, key=lambda item: (item.time_index, item.source_frame_id))
                ),
            )
        )
    return tuple(descriptors)


def build_trajectory_ledger_descriptors(
    windows: Iterable[TrajectoryTaskWindow], batch: TrajectoryBatch
) -> tuple[LedgerSampleDescriptor, ...]:
    selected = tuple(windows)
    if len(selected) != len(batch.identity.sample_uids):
        raise ContractValidationError("Trajectory windows and packed samples disagree")
    descriptors: list[LedgerSampleDescriptor] = []
    for sample_index, window in enumerate(selected):
        scene: TrajectoryScene = window.scene
        if window.sample_uid != batch.identity.sample_uids[sample_index]:
            raise ContractValidationError("Trajectory window order differs from batch order")
        frame = scene.coordinate_frame_id
        route_time_indices = tuple(sorted({-1, *window.selected_timestamp_indices}))
        routes = tuple(
            LedgerFrameTransform(
                scene_uid=scene.trajectory_scene_uid,
                time_index=int(time_index),
                source_frame_id=frame,
                canonical_source_frame_id=frame,
                target_frame_id=frame,
                transform_4x4=_matrix_tuple(identity_transform()),
                transform_valid=True,
                covariance_6x6=tuple(tuple(0.0 for _ in range(6)) for _ in range(6)),
                covariance_known=True,
                edge_ids=(),
                derivation="identity in authoritative TrajectoryScene.coordinate_frame_id",
            )
            for time_index in route_time_indices
        )
        identities = tuple(
            scene.native_timestamp_identities[index]
            for index in window.selected_timestamp_indices
        )
        descriptors.append(
            LedgerSampleDescriptor(
                sample_uid=window.sample_uid,
                sequence_uid=scene.trajectory_scene_uid,
                dataset_id=scene.provenance.dataset_id,
                split=scene.split,
                origin=EvidenceOriginCode.TRAJECTORY_NATIVE,
                ledger_frame_id=frame,
                ledger_frame_source=LedgerFrameSource.TRAJECTORY_NATIVE,
                ledger_frame_valid=True,
                frame_derivation="authoritative TrajectoryScene.coordinate_frame_id",
                scene_uid_table=(scene.trajectory_scene_uid,),
                native_time_identity_table=identities,
                transforms=routes,
            )
        )
    return tuple(descriptors)


__all__ = [
    "build_cooperative_ledger_descriptors",
    "build_trajectory_ledger_descriptors",
    "m2b_agent_local_frame_id",
]
