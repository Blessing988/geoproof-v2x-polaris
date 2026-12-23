"""Versioned fail-closed validation profile for corrected camera training.

This profile does not mutate the frozen Milestone 2E contract.  It binds the
active Model Input 1.1 camera semantics to the unchanged runtime topology and
requires a fresh ordered validation ladder before any new checkpoint may be
treated as training-ready.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Any, Mapping

from geoproof.composed_evidence.types import COMPOSED_EVIDENCE_INTERFACE_VERSION
from geoproof.contracts.serialization import canonical_json_bytes
from geoproof.exceptions import ContractValidationError
from geoproof.model_input.types import MODEL_INPUT_VERSION_V1_1_0
from geoproof.neural.types import EVIDENCE_TOKEN_INTERFACE_VERSION
from geoproof.task_heads.types import TASK_HEAD_INTERFACE_VERSION
from geoproof.training.camera_eligibility import (
    CAMERA_TRAINING_ELIGIBILITY_CANONICAL_JSON_SHA256,
    CAMERA_TRAINING_ELIGIBILITY_POLICY_ID,
    CAMERA_TRAINING_PREPROCESSING_POLICY_ID,
    load_camera_training_eligibility_policy,
)
from geoproof.training.types import (
    OBJECTIVE_REGISTRY_VERSION,
    TRAINING_INTERFACE_VERSION,
)
from geoproof.world_ledger.types import (
    WORLD_LEDGER_INTERFACE_VERSION,
    WORLD_LEDGER_SNAPSHOT_VERSION,
)


CAMERA_TRAINING_VALIDATION_PROFILE_VERSION = "0.1.0"
CAMERA_TRAINING_VALIDATION_PROFILE_ID = (
    "geoproof-camera-training-validation-v0.1"
)
CAMERA_TRAINING_VALIDATION_CANONICAL_JSON_SHA256 = (
    "2a525e46d8392832ff8c280b5a800fc51a0b74bb38c665f242eec04f29fabc55"
)
CAMERA_TRAINING_VALIDATION_SCOPE = (
    "bounded_camera_geometry_scientific_validation_only"
)

_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CAMERA_TRAINING_VALIDATION_PATH = (
    _ROOT / "configs/training/geoproof_camera_training_validation_v0_1.yaml"
)
_EXPECTED_INTERFACE_VERSIONS = MappingProxyType(
    {
        "dataset_contract": "1.5",
        "model_input_interface": MODEL_INPUT_VERSION_V1_1_0,
        "evidence_token_interface": EVIDENCE_TOKEN_INTERFACE_VERSION,
        "composed_evidence_interface": COMPOSED_EVIDENCE_INTERFACE_VERSION,
        "world_ledger_interface": WORLD_LEDGER_INTERFACE_VERSION,
        "world_ledger_snapshot": WORLD_LEDGER_SNAPSHOT_VERSION,
        "task_head_interface": TASK_HEAD_INTERFACE_VERSION,
        "objective_registry": OBJECTIVE_REGISTRY_VERSION,
        "training_interface": TRAINING_INTERFACE_VERSION,
    }
)
_EXPECTED_STAGE_ROWS = (
    ("local_cpu_forward_backward", 1, 1, 1),
    ("aurora_w1_forward_backward", 1, 1, 3),
    ("aurora_w2_partition_equivalence", 2, 1, 3),
    ("aurora_w12_activation_preflight", 12, 3, 20),
    ("aurora_w12_stability", 12, 100, 100),
)


@dataclass(frozen=True, slots=True)
class CameraTrainingValidationStage:
    stage_id: str
    world_size: int
    optimizer_steps_minimum: int
    optimizer_steps_maximum: int

    def __post_init__(self) -> None:
        if (
            not self.stage_id
            or isinstance(self.world_size, bool)
            or self.world_size <= 0
            or isinstance(self.optimizer_steps_minimum, bool)
            or isinstance(self.optimizer_steps_maximum, bool)
            or self.optimizer_steps_minimum <= 0
            or self.optimizer_steps_maximum < self.optimizer_steps_minimum
        ):
            raise ContractValidationError(
                "Camera-training validation stage bounds are invalid"
            )


@dataclass(frozen=True, slots=True)
class CameraTrainingValidationProfile:
    profile_version: str
    profile_id: str
    scope: str
    canonical_json_sha256: str
    scientific_stack: Mapping[str, str]
    stages: tuple[CameraTrainingValidationStage, ...]
    base_runtime_repository_relative_path: str
    base_runtime_raw_sha256: str
    camera_policy_repository_relative_path: str
    camera_policy_raw_sha256: str
    change_classification: Mapping[str, bool]
    full_pretraining_allowed: bool
    checkpoint_publication_stage: str

    def evidence_payload(self) -> dict[str, object]:
        return {
            "camera_training_validation_profile_version": self.profile_version,
            "camera_training_validation_profile_id": self.profile_id,
            "camera_training_validation_profile_sha256": (
                self.canonical_json_sha256
            ),
            "camera_training_validation_scope": self.scope,
            "camera_training_scientific_stack": dict(self.scientific_stack),
            "camera_training_change_classification": dict(
                self.change_classification
            ),
            "camera_training_full_pretraining_allowed": (
                self.full_pretraining_allowed
            ),
            "camera_training_checkpoint_publication_stage": (
                self.checkpoint_publication_stage
            ),
            "camera_training_acceptance_stages": [
                {
                    "stage_id": stage.stage_id,
                    "world_size": stage.world_size,
                    "optimizer_steps_minimum": stage.optimizer_steps_minimum,
                    "optimizer_steps_maximum": stage.optimizer_steps_maximum,
                }
                for stage in self.stages
            ],
        }

    def require_stage(
        self, stage_id: str, *, world_size: int, optimizer_steps: int
    ) -> CameraTrainingValidationStage:
        if (
            not isinstance(stage_id, str)
            or not stage_id
            or isinstance(world_size, bool)
            or not isinstance(world_size, int)
            or world_size <= 0
            or isinstance(optimizer_steps, bool)
            or not isinstance(optimizer_steps, int)
            or optimizer_steps <= 0
        ):
            raise ContractValidationError(
                "Camera-training validation stage selection is malformed"
            )
        try:
            stage = next(item for item in self.stages if item.stage_id == stage_id)
        except StopIteration as error:
            raise ContractValidationError(
                f"Unknown camera-training validation stage {stage_id!r}"
            ) from error
        if (
            world_size != stage.world_size
            or optimizer_steps < stage.optimizer_steps_minimum
            or optimizer_steps > stage.optimizer_steps_maximum
        ):
            raise ContractValidationError(
                "Camera-training validation stage topology/step bound differs"
            )
        return stage


def _reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ContractValidationError(
                f"Camera-training validation profile repeats {key!r}"
            )
        result[key] = value
    return result


def _mapping(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ContractValidationError(f"{label} must be a JSON object")
    return value


def _repository_file(relative: object, *, label: str) -> tuple[str, Path]:
    if not isinstance(relative, str) or not relative:
        raise ContractValidationError(f"{label} path is absent")
    pure = PurePosixPath(relative)
    if pure.is_absolute() or ".." in pure.parts or "\\" in relative:
        raise ContractValidationError(f"{label} path is not repository relative")
    path = (_ROOT / Path(*pure.parts)).resolve()
    try:
        path.relative_to(_ROOT.resolve())
    except ValueError as error:
        raise ContractValidationError(f"{label} path escapes the repository") from error
    if not path.is_file():
        raise ContractValidationError(f"{label} file is absent")
    return relative, path


def _raw_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_camera_training_validation_profile(
    path: str | Path = DEFAULT_CAMERA_TRAINING_VALIDATION_PATH,
) -> CameraTrainingValidationProfile:
    source = Path(path)
    try:
        payload = json.loads(
            source.read_text(encoding="utf-8"),
            object_pairs_hook=_reject_duplicates,
            parse_constant=lambda value: (_ for _ in ()).throw(
                ContractValidationError(
                    f"Camera-training validation profile contains {value}"
                )
            ),
        )
    except ContractValidationError:
        raise
    except (OSError, json.JSONDecodeError, TypeError, ValueError) as error:
        raise ContractValidationError(
            "Camera-training validation profile is unreadable"
        ) from error
    top = _mapping(payload, "Camera-training validation profile")
    if set(top) != {
        "profile_version",
        "profile_id",
        "scope",
        "base_runtime",
        "scientific_stack",
        "camera_eligibility",
        "change_classification",
        "acceptance",
    }:
        raise ContractValidationError(
            "Camera-training validation profile has an unexpected field set"
        )
    if (
        top["profile_version"] != CAMERA_TRAINING_VALIDATION_PROFILE_VERSION
        or top["profile_id"] != CAMERA_TRAINING_VALIDATION_PROFILE_ID
        or top["scope"] != CAMERA_TRAINING_VALIDATION_SCOPE
    ):
        raise ContractValidationError(
            "Camera-training validation profile identity changed"
        )

    base = _mapping(top["base_runtime"], "base_runtime")
    if set(base) != {
        "repository_relative_path",
        "raw_sha256",
        "inherited_sections",
    } or base["inherited_sections"] != [
        "backbone",
        "runtime",
        "global_step_contract",
        "persistence_stream",
        "sampling",
        "precision",
        "measurement",
        "forbidden",
    ]:
        raise ContractValidationError("Base runtime binding changed")
    base_relative, base_path = _repository_file(
        base["repository_relative_path"], label="Base runtime"
    )
    if base["raw_sha256"] != _raw_sha256(base_path):
        raise ContractValidationError("Base runtime raw digest changed")

    stack = _mapping(top["scientific_stack"], "scientific_stack")
    if dict(stack) != dict(_EXPECTED_INTERFACE_VERSIONS):
        raise ContractValidationError(
            "Camera-training scientific interface stack changed"
        )

    eligibility = _mapping(top["camera_eligibility"], "camera_eligibility")
    if set(eligibility) != {
        "repository_relative_path",
        "raw_sha256",
        "canonical_json_sha256",
        "policy_id",
        "preprocessing_policy_id",
    }:
        raise ContractValidationError("Camera eligibility binding changed")
    policy_relative, policy_path = _repository_file(
        eligibility["repository_relative_path"], label="Camera eligibility"
    )
    policy = load_camera_training_eligibility_policy(policy_path)
    if (
        eligibility["raw_sha256"] != _raw_sha256(policy_path)
        or eligibility["canonical_json_sha256"]
        != CAMERA_TRAINING_ELIGIBILITY_CANONICAL_JSON_SHA256
        or eligibility["policy_id"] != CAMERA_TRAINING_ELIGIBILITY_POLICY_ID
        or eligibility["preprocessing_policy_id"]
        != CAMERA_TRAINING_PREPROCESSING_POLICY_ID
        or policy.canonical_json_sha256
        != CAMERA_TRAINING_ELIGIBILITY_CANONICAL_JSON_SHA256
    ):
        raise ContractValidationError("Camera eligibility identity differs")

    classification = _mapping(
        top["change_classification"], "change_classification"
    )
    expected_classification = {
        "raw_dataset_changed": False,
        "canonical_adapter_payload_changed": False,
        "network_topology_changed": False,
        "parameter_shape_changed": False,
        "optimizer_definition_changed": False,
        "camera_geometry_semantics_changed": True,
        "sample_identity_changed": True,
        "loss_and_gradient_surface_changed": True,
        "legacy_checkpoint_resume_allowed": False,
        "fresh_parameter_initialization_required": True,
    }
    if dict(classification) != expected_classification:
        raise ContractValidationError(
            "Camera-training scientific change classification changed"
        )

    acceptance = _mapping(top["acceptance"], "acceptance")
    if (
        set(acceptance)
        != {
            "ordered",
            "full_pretraining_allowed",
            "checkpoint_publication_stage",
            "stages",
        }
        or acceptance["ordered"] is not True
        or acceptance["full_pretraining_allowed"] is not False
        or acceptance["checkpoint_publication_stage"]
        != "aurora_w12_stability"
        or not isinstance(acceptance["stages"], list)
    ):
        raise ContractValidationError("Camera-training acceptance policy changed")
    stages: list[CameraTrainingValidationStage] = []
    for raw in acceptance["stages"]:
        stage = _mapping(raw, "validation stage")
        if set(stage) != {
            "stage_id",
            "world_size",
            "optimizer_steps_minimum",
            "optimizer_steps_maximum",
        }:
            raise ContractValidationError(
                "Camera-training validation stage fields changed"
            )
        stages.append(
            CameraTrainingValidationStage(
                stage_id=str(stage["stage_id"]),
                world_size=stage["world_size"],
                optimizer_steps_minimum=stage["optimizer_steps_minimum"],
                optimizer_steps_maximum=stage["optimizer_steps_maximum"],
            )
        )
    observed_rows = tuple(
        (
            stage.stage_id,
            stage.world_size,
            stage.optimizer_steps_minimum,
            stage.optimizer_steps_maximum,
        )
        for stage in stages
    )
    if observed_rows != _EXPECTED_STAGE_ROWS:
        raise ContractValidationError(
            "Camera-training validation ladder order/bounds changed"
        )

    canonical_sha256 = hashlib.sha256(canonical_json_bytes(top)).hexdigest()
    if canonical_sha256 != CAMERA_TRAINING_VALIDATION_CANONICAL_JSON_SHA256:
        raise ContractValidationError(
            "Camera-training validation profile canonical digest changed"
        )
    return CameraTrainingValidationProfile(
        profile_version=CAMERA_TRAINING_VALIDATION_PROFILE_VERSION,
        profile_id=CAMERA_TRAINING_VALIDATION_PROFILE_ID,
        scope=CAMERA_TRAINING_VALIDATION_SCOPE,
        canonical_json_sha256=canonical_sha256,
        scientific_stack=MappingProxyType(dict(stack)),
        stages=tuple(stages),
        base_runtime_repository_relative_path=base_relative,
        base_runtime_raw_sha256=str(base["raw_sha256"]),
        camera_policy_repository_relative_path=policy_relative,
        camera_policy_raw_sha256=str(eligibility["raw_sha256"]),
        change_classification=MappingProxyType(dict(classification)),
        full_pretraining_allowed=bool(acceptance["full_pretraining_allowed"]),
        checkpoint_publication_stage=str(
            acceptance["checkpoint_publication_stage"]
        ),
    )


__all__ = [
    "CAMERA_TRAINING_VALIDATION_CANONICAL_JSON_SHA256",
    "CAMERA_TRAINING_VALIDATION_PROFILE_ID",
    "CAMERA_TRAINING_VALIDATION_PROFILE_VERSION",
    "CAMERA_TRAINING_VALIDATION_SCOPE",
    "DEFAULT_CAMERA_TRAINING_VALIDATION_PATH",
    "CameraTrainingValidationProfile",
    "CameraTrainingValidationStage",
    "load_camera_training_validation_profile",
]
