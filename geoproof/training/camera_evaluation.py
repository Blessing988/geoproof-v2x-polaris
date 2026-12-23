"""Read-only camera-policy materialization for checkpoint evaluation.

Pilot-B checkpoints were trained against Model Input 1.1 camera views.  The
production evaluation catalog deliberately selects physical rows through the
conservative Model Input 1.0.2 identity surface, so evaluation must explicitly
recreate the accepted 1.1 view before inference.  This module is separate from
the frozen training implementation: it cannot make a component trainable,
alter a checkpoint, or write into a dataset root.
"""

from __future__ import annotations

from dataclasses import replace
import hashlib
from pathlib import Path
from types import MappingProxyType
from typing import Iterable

from geoproof.contracts.serialization import canonical_json_bytes
from geoproof.contracts.v1_5 import SensorModality
from geoproof.exceptions import ContractValidationError
from geoproof.model_input.identity import cooperative_sample_uid
from geoproof.model_input.types import (
    CooperativeWindow,
    MODEL_INPUT_VERSION_V1_0_2,
    MODEL_INPUT_VERSION_V1_1_0,
)
from geoproof.training.camera_eligibility import (
    CAMERA_TRAINING_PREPROCESSING_POLICY_ID,
    DEFAULT_CAMERA_TRAINING_ELIGIBILITY_PATH,
    CameraTrainingMaterialization,
    _camera_decision,
    _intentional_camera_absence,
    _qa_accepted_camera_observation,
    _qa_accepted_dair_direct_camera_observation,
    _qa_accepted_tumtraf_camera_observation,
    camera_training_component_policy,
    load_camera_training_eligibility_policy,
)


def _empty_materialization_evidence(policy: object) -> dict[str, object]:
    decisions: list[object] = []
    return {
        "camera_training_eligibility_policy_id": policy.policy_id,
        "camera_training_eligibility_policy_sha256": (
            policy.canonical_json_sha256
        ),
        "camera_training_preprocessing_policy_id": (
            policy.preprocessing_policy_id
        ),
        "camera_training_included_observation_count": 0,
        "camera_training_excluded_observation_count": 0,
        "camera_training_included_observation_ids": [],
        "camera_training_excluded_observation_ids": [],
        "camera_training_excluded_derived_observation_count": 0,
        "camera_training_excluded_derived_observation_ids": [],
        "camera_training_decisions": decisions,
        "camera_training_decisions_canonical_sha256": hashlib.sha256(
            canonical_json_bytes(decisions)
        ).hexdigest(),
    }


def materialize_camera_evaluation_windows(
    component_id: str,
    windows: Iterable[CooperativeWindow],
    *,
    policy_path: str | Path = DEFAULT_CAMERA_TRAINING_ELIGIBILITY_PATH,
) -> CameraTrainingMaterialization:
    """Create the policy-equivalent, read-only Model Input 1.1 view.

    The 16 effective Pilot-B components receive their exact training camera
    policy.  LiDAR-only views strip any camera sidecars before rebinding sample
    identity.  The zero-step DAIR-C camera-only component receives real camera
    inference through its multimodal sibling's authenticated projection rule,
    but remains excluded from every performance claim.
    """

    policy = load_camera_training_eligibility_policy(policy_path)
    source_component = camera_training_component_policy(
        component_id, path=policy_path
    )
    component = source_component
    if not component.component_training_eligible:
        if not (
            component.component_id == "dair_c_camera_train"
            and component.camera_action == "exclude_component"
        ):
            raise ContractValidationError(
                f"Evaluation policy cannot materialize {component_id!r}"
            )
        accepted = policy.by_component_id["dair_c_multimodal_train"]
        component = replace(
            component,
            camera_action=accepted.camera_action,
            required_lidar_for_training=False,
            reason=(
                "Read-only camera-only interface diagnostic using the same "
                "authenticated DAIR-C projection acceptance as the multimodal "
                "view; no checkpoint-performance claim is permitted."
            ),
        )
    if component.camera_action == "not_applicable":
        raise ContractValidationError(
            "Trajectory-native components do not materialize camera windows"
        )

    selected = tuple(windows)
    if not selected:
        raise ContractValidationError(
            "Camera evaluation materialization requires at least one window"
        )
    scene_cache: dict[str, object] = {}
    decision_by_observation: dict[str, dict[str, object]] = {}
    included: set[str] = set()
    excluded: set[str] = set()
    excluded_derived: set[str] = set()

    def transform_scene(scene: object) -> object:
        cached = scene_cache.get(scene.scene_uid)
        if cached is not None:
            return cached
        transformed_agents = []
        lidar_count = 0
        for agent in scene.agents:
            retained_sensors = []
            removed_camera = False
            for observation in agent.sensors:
                if observation.modality is SensorModality.LIDAR:
                    lidar_count += 1
                if observation.modality is not SensorModality.CAMERA:
                    retained_sensors.append(observation)
                    continue
                if source_component.camera_action == "require_no_camera":
                    decision = {
                        "observation_id": str(observation.observation_id),
                        "sensor_id": str(observation.sensor_id),
                        "action": "excluded_by_lidar_only_evaluation_view",
                        "reason": source_component.reason,
                        "pinhole_projection_ready": False,
                        "camera_geometry_sha256": None,
                        "camera_distortion_sha256": None,
                    }
                else:
                    decision = _camera_decision(
                        observation,
                        component,
                        agent_pose_frame_id=getattr(
                            agent, "pose_frame_id", None
                        ),
                    )
                previous = decision_by_observation.setdefault(
                    observation.observation_id, decision
                )
                if previous != decision:
                    raise ContractValidationError(
                        "Camera evaluation decision changed across history"
                    )
                action = decision["action"]
                if action == "included":
                    retained_sensors.append(observation)
                    included.add(observation.observation_id)
                elif action == "included_qa_accepted_rectified_pinhole":
                    retained_sensors.append(
                        _qa_accepted_camera_observation(observation)
                    )
                    included.add(observation.observation_id)
                elif action == "included_qa_accepted_tumtraf_direct_p":
                    retained_sensors.append(
                        _qa_accepted_tumtraf_camera_observation(
                            observation,
                            agent_pose_frame_id=str(agent.pose_frame_id),
                        )
                    )
                    included.add(observation.observation_id)
                elif action == "included_qa_accepted_dair_direct_p":
                    retained_sensors.append(
                        _qa_accepted_dair_direct_camera_observation(
                            observation,
                            agent_pose_frame_id=str(agent.pose_frame_id),
                        )
                    )
                    included.add(observation.observation_id)
                else:
                    removed_camera = True
                    excluded.add(observation.observation_id)
            try:
                transformed_agent = replace(
                    agent, sensors=tuple(retained_sensors)
                )
            except TypeError as error:
                raise ContractValidationError(
                    "Camera evaluation requires immutable agent records"
                ) from error
            if removed_camera and not any(
                sensor.modality is SensorModality.CAMERA
                for sensor in retained_sensors
            ):
                transformed_agent = _intentional_camera_absence(
                    transformed_agent
                )
            transformed_agents.append(transformed_agent)
        if component.required_lidar_for_training and lidar_count == 0:
            raise ContractValidationError(
                f"Camera policy for {component_id!r} cannot preserve LiDAR"
            )
        retained_observation_ids = {
            observation.observation_id
            for agent in transformed_agents
            for observation in agent.sensors
        }
        retained_derived = []
        known_observation_ids = set(retained_observation_ids)
        for derived in scene.derived_observations:
            if all(
                parent in known_observation_ids
                for parent in derived.parent_observation_ids
            ):
                retained_derived.append(derived)
                known_observation_ids.add(derived.observation_id)
            else:
                excluded_derived.add(derived.observation_id)
        try:
            transformed_scene = replace(
                scene,
                agents=tuple(transformed_agents),
                derived_observations=tuple(retained_derived),
            )
        except TypeError as error:
            raise ContractValidationError(
                "Camera evaluation requires immutable scene records"
            ) from error
        scene_cache[scene.scene_uid] = transformed_scene
        return transformed_scene

    output_windows = []
    for window in selected:
        scenes = tuple(
            transform_scene(scene) if scene is not None else None
            for scene in window.scenes
        )
        output_windows.append(
            CooperativeWindow(
                scenes=scenes,
                policy_id=window.policy_id,
                sample_uid=cooperative_sample_uid(
                    scenes,
                    window_policy_id=window.policy_id,
                    preprocessing_policy_id=(
                        CAMERA_TRAINING_PREPROCESSING_POLICY_ID
                    ),
                    interface_version=MODEL_INPUT_VERSION_V1_1_0,
                ),
            )
        )
    decisions = tuple(
        MappingProxyType(dict(decision_by_observation[key]))
        for key in sorted(decision_by_observation)
    )
    return CameraTrainingMaterialization(
        component_id=component_id,
        windows=tuple(output_windows),
        included_observation_ids=tuple(sorted(included)),
        excluded_observation_ids=tuple(sorted(excluded)),
        excluded_derived_observation_ids=tuple(sorted(excluded_derived)),
        decisions=decisions,
        policy_sha256=policy.canonical_json_sha256,
    )


def prepare_camera_evaluation_component(
    component_id: str,
    *,
    split: str | None,
    dataset_root: str | Path,
    reference_root: str | Path,
    rank: int,
    world_size: int,
    required_local_samples: int,
    local_batch_size: int,
    owner_seed: int,
    mixture_path: str | Path | None = None,
    task_matrix_path: str | Path | None = None,
    allow_uneven_owner_partition: bool = True,
    policy_path: str | Path = DEFAULT_CAMERA_TRAINING_ELIGIBILITY_PATH,
) -> object:
    """Prepare a published-split, policy-equivalent read-only catalog."""

    from geoproof.task_heads.types import BatchRootType
    from geoproof.training.production_catalog import (
        DEFAULT_MIXTURE_PATH,
        DEFAULT_TASK_MATRIX_PATH,
        PRODUCTION_COMPONENT_BINDINGS,
        PreparedProductionCatalog,
        prepare_owned_evaluation_component,
    )

    policy = load_camera_training_eligibility_policy(policy_path)
    production_ids = tuple(
        binding.component_id for binding in PRODUCTION_COMPONENT_BINDINGS
    )
    policy_ids = tuple(component.component_id for component in policy.components)
    if policy_ids != production_ids:
        raise ContractValidationError(
            "Camera policy order differs from production bindings"
        )
    component = camera_training_component_policy(
        component_id, path=policy_path
    )
    binding = next(
        (
            item
            for item in PRODUCTION_COMPONENT_BINDINGS
            if item.component_id == component_id
        ),
        None,
    )
    if binding is None:
        raise ContractValidationError(
            f"Unknown production component {component_id!r}"
        )
    selected_mixture = (
        DEFAULT_MIXTURE_PATH if mixture_path is None else mixture_path
    )
    selected_matrix = (
        DEFAULT_TASK_MATRIX_PATH
        if task_matrix_path is None
        else task_matrix_path
    )
    common = {
        "split": split,
        "dataset_root": dataset_root,
        "reference_root": reference_root,
        "rank": rank,
        "world_size": world_size,
        "required_local_samples": required_local_samples,
        "local_batch_size": local_batch_size,
        "owner_seed": owner_seed,
        "mixture_path": selected_mixture,
        "task_matrix_path": selected_matrix,
        "allow_uneven_owner_partition": allow_uneven_owner_partition,
    }
    if binding.root_type is BatchRootType.TRAJECTORY_NATIVE:
        prepared = prepare_owned_evaluation_component(component_id, **common)
        refs = prepared.local_refs
        rows = prepared.local_rows
        source_interface = MODEL_INPUT_VERSION_V1_1_0
        materialization_evidence = _empty_materialization_evidence(policy)
    else:
        prepared = prepare_owned_evaluation_component(
            component_id,
            _physical_interface_version=MODEL_INPUT_VERSION_V1_0_2,
            **common,
        )
        source_windows = tuple(
            prepared.local_rows[reference.sample_uid]
            for reference in prepared.local_refs
        )
        if source_windows:
            materialized = materialize_camera_evaluation_windows(
                component_id, source_windows, policy_path=policy_path
            )
            if len(materialized.windows) != len(prepared.local_refs):
                raise ContractValidationError(
                    "Camera evaluation changed the catalog row count"
                )
            refs = tuple(
                replace(reference, sample_uid=window.sample_uid)
                for reference, window in zip(
                    prepared.local_refs,
                    materialized.windows,
                    strict=True,
                )
            )
            rows = MappingProxyType(
                {window.sample_uid: window for window in materialized.windows}
            )
            if len(rows) != len(materialized.windows):
                raise ContractValidationError(
                    "Camera evaluation sample identities are duplicated"
                )
            materialization_evidence = materialized.evidence_payload()
        else:
            refs = ()
            rows = MappingProxyType({})
            materialization_evidence = _empty_materialization_evidence(policy)
        source_interface = MODEL_INPUT_VERSION_V1_0_2

    effective_action = component.camera_action
    if not component.component_training_eligible:
        effective_action = policy.by_component_id[
            "dair_c_multimodal_train"
        ].camera_action
    preparation = dict(prepared.preparation)
    preparation.update(materialization_evidence)
    preparation.update(
        {
            "materialization_purpose": (
                "camera_policy_read_only_evaluation"
            ),
            "training_eligible": False,
            "evaluation_eligible": True,
            "source_sample_identity_interface_version": source_interface,
            "sample_identity_interface_version": MODEL_INPUT_VERSION_V1_1_0,
            "camera_evaluation_training_policy_excluded": (
                not component.component_training_eligible
            ),
            "camera_evaluation_performance_claim_allowed": (
                component.component_training_eligible
            ),
            "camera_evaluation_source_component_action": (
                component.camera_action
            ),
            "camera_evaluation_effective_camera_action": effective_action,
            "camera_evaluation_checkpoint_mutation_allowed": False,
            "camera_evaluation_raw_dataset_mutation_allowed": False,
        }
    )
    return PreparedProductionCatalog(
        component_id=prepared.component_id,
        root_type=prepared.root_type,
        local_refs=tuple(refs),
        local_rows=MappingProxyType(dict(rows)),
        preparation=MappingProxyType(preparation),
        collision_inventory=prepared.collision_inventory,
    )


__all__ = [
    "materialize_camera_evaluation_windows",
    "prepare_camera_evaluation_component",
]
