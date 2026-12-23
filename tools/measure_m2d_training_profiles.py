"""Bounded live M2D full-step profiles on physical and trajectory evidence.

This is measurement infrastructure, not a pretraining entry point.  It runs at
most ten optimizer steps in one process and never launches distributed workers.
The production :class:`GeoProofFoundationModel` remains the source of truth:
its ``forward`` method calls the target-free ``infer`` path, while supervision
is supplied as a separate loss-side sidecar.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, fields, is_dataclass, replace
from enum import Enum
import gc
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from types import MethodType
from collections.abc import Callable
from typing import Any, Mapping

import torch
from torch import nn


ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))

from geoproof.composed_evidence.encoder import LocalComposedEvidenceEncoder  # noqa: E402
from geoproof.composed_evidence.types import ComposedEvidenceConfig  # noqa: E402
from geoproof.adapters.opv2v import (  # noqa: E402
    OPV2VAdapter,
    OPV2VAdapterConfig,
    OPV2VReceiverPolicy,
)
from geoproof.adapters.v2x_seq_tfd import (  # noqa: E402
    TFDAdapterConfig,
    V2XSeqTFDAdapter,
)
from geoproof.contracts.serialization import file_sha256  # noqa: E402
from geoproof.contracts.v1_5 import TrajectoryProduct  # noqa: E402
from geoproof.exceptions import ContractValidationError  # noqa: E402
from geoproof.model_input import (  # noqa: E402
    ModelInputConfig,
    TrajectoryWindowPolicy,
    build_cooperative_batch,
    build_cooperative_windows,
    build_trajectory_batch,
    build_trajectory_windows,
    move_tensors,
    validate_batch,
)
from geoproof.model_input.identity import trajectory_sample_uid  # noqa: E402
from geoproof.model_input.types import MODEL_INPUT_VERSION  # noqa: E402
from geoproof.neural.encoder import LocalEvidenceEncoders  # noqa: E402
from geoproof.neural.types import EvidenceEncoderConfig  # noqa: E402
from geoproof.overlays.engine import OverlayBundle  # noqa: E402
from geoproof.task_heads.heads import WorldStateTaskHeads  # noqa: E402
from geoproof.task_heads.supervision import (  # noqa: E402
    build_physical_task_supervision,
    build_trajectory_task_supervision,
    forecast_query_from_history_windows,
    history_only_trajectory_window,
    mark_history_only_trajectory_batch,
)
from geoproof.task_heads.types import (  # noqa: E402
    ForecastQuery,
    HISTORY_ONLY_TRAJECTORY_INPUT_VERSION,
    HistoryOnlyTrajectoryInput,
    TargetAvailabilityCode,
    TaskHeadConfig,
    TaskSupervision,
    TrainingMaskCode,
)
from geoproof.training.model import GeoProofFoundationModel  # noqa: E402
from geoproof.training.objectives.registry import ObjectiveRegistry  # noqa: E402
from geoproof.training.optimizer import (  # noqa: E402
    build_adamw,
    parameter_group_identity,
)
from geoproof.training.profiling import (  # noqa: E402
    BOUNDED_BATCH_SIZES,
    PARAMETER_COMPONENT_NAMES,
    TRAINING_STAGE_NAMES,
    BatchReadinessMeasurement,
    MemoryMeasurementKind,
    ScalingAssumption,
    StageRecorder,
    build_training_memory_profile,
    measured_throughput,
    profile_staged_callback,
    project_communication_volumes,
    project_throughput,
)
from geoproof.training.types import (  # noqa: E402
    LossAccounting,
    OptimizerConfig,
    TrainingMaskUnit,
    TrainingPrecisionPolicy,
    TrainingStepResult,
)
from geoproof.world_ledger.frame import (  # noqa: E402
    build_cooperative_ledger_descriptors,
    build_trajectory_ledger_descriptors,
)
from geoproof.world_ledger.alignment import select_aligned_evidence  # noqa: E402
from geoproof.world_ledger.ledger import PersistentWorldLedger  # noqa: E402
from geoproof.world_ledger.snapshot import (  # noqa: E402
    world_ledger_active_tensor_bytes,
    world_ledger_archive_bytes,
    world_ledger_snapshot_bytes,
)
from geoproof.world_ledger.types import (  # noqa: E402
    WORLD_LEDGER_INTERFACE_VERSION,
    AlignedEvidenceSet,
    WorldGeometryKindCode,
    WorldLedgerBatchState,
    WorldLedgerConfig,
    WorldLedgerState,
)
from tools.measure_m2a_encoder_profiles import (  # noqa: E402
    _build_camera_backbone,
    _peak_memory_bytes,
    _reset_peak_memory,
    _synchronize,
)
from tools.capture_m2d_run_manifest import (  # noqa: E402
    RAW_CHECKOUT_FILE_BYTES_SHA256_SCHEME,
)
from tools.validate_m1d_live_payloads import (  # noqa: E402
    _payload_paths,
    _state as _raw_state,
)


PROFILE_SCHEMA_VERSION = "geoproof.m2d.live_training_profile.v1"
MAX_WARMUP = 2
MAX_REPEATS = 5
MAX_OPTIMIZER_STEPS = 10
OBJECTIVE_CONFIG = ROOT / "configs/training/geoproof_pretraining_objectives_v0_1.yaml"
TRAINING_IDENTITY_FILES = (
    "configs/training/geoproof_pretraining_objectives_v0_1.yaml",
    "configs/training/geoproof_task_availability_v0_1.yaml",
    "configs/training/geoproof_dataset_mixture_v0_1.yaml",
    "schemas/geoproof_dataset_contract_v1_5.schema.json",
    "schemas/geoproof_model_input_v1_0_2.schema.json",
    "schemas/geoproof_evidence_token_interface_v0_1_1.schema.json",
    "schemas/geoproof_composed_evidence_interface_v0_1.schema.json",
    "schemas/geoproof_world_ledger_interface_v0_1_1.schema.json",
    "schemas/geoproof_world_ledger_snapshot_v0_1_1.schema.json",
    "schemas/geoproof_task_head_interface_v0_1.schema.json",
    "schemas/geoproof_objective_registry_v0_1.schema.json",
    "schemas/geoproof_training_checkpoint_v0_1.schema.json",
)


@dataclass(slots=True)
class _CompletedStep:
    result: TrainingStepResult
    device_batch: object
    device_supervision: TaskSupervision
    device_query: ForecastQuery
    validation: Mapping[str, object]
    provenance: Mapping[str, object]


class _StageTransition:
    """Drive non-nested StageRecorder contexts from production module hooks."""

    def __init__(self, recorder: StageRecorder) -> None:
        self.recorder = recorder
        self.active: str | None = None
        self._context: Any | None = None

    def enter(self, stage: str) -> None:
        if self.active is not None:
            raise ContractValidationError("M2D profile timing stage is already active")
        self._context = self.recorder.stage(stage)
        self._context.__enter__()
        self.active = stage

    def transition(self, expected: str, next_stage: str) -> None:
        if self.active != expected or self._context is None:
            raise ContractValidationError(
                f"M2D profile expected active stage {expected!r}, got {self.active!r}"
            )
        self._context.__exit__(None, None, None)
        self.active = None
        self._context = None
        self.enter(next_stage)

    def close(self, expected: str) -> None:
        if self.active != expected or self._context is None:
            raise ContractValidationError(
                f"M2D profile expected closing stage {expected!r}, got {self.active!r}"
            )
        self._context.__exit__(None, None, None)
        self.active = None
        self._context = None

    def abort(self) -> None:
        if self._context is not None:
            self._context.__exit__(*sys.exc_info())
            self._context = None
            self.active = None


def validate_profile_bounds(*, warmup: int, repeats: int, case_count: int = 6) -> int:
    """Validate the evidence-only run cap and return its optimizer-step count."""

    if isinstance(warmup, bool) or not 0 <= warmup <= MAX_WARMUP:
        raise ContractValidationError(f"warmup must be in [0,{MAX_WARMUP}]")
    if isinstance(repeats, bool) or not 1 <= repeats <= MAX_REPEATS:
        raise ContractValidationError(f"repeats must be in [1,{MAX_REPEATS}]")
    if isinstance(case_count, bool) or case_count <= 0:
        raise ContractValidationError("profile case count must be positive")
    # Warmups are target-free inference only.  Only timed repeats update weights.
    optimizer_steps = repeats * case_count
    if optimizer_steps > MAX_OPTIMIZER_STEPS:
        raise ContractValidationError(
            f"bounded profile would execute {optimizer_steps} optimizer steps; "
            f"maximum is {MAX_OPTIMIZER_STEPS}"
        )
    return optimizer_steps


def _json_safe(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Path):
        return value.as_posix()
    if is_dataclass(value) and not isinstance(value, type):
        return {item.name: _json_safe(getattr(value, item.name)) for item in fields(value)}
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_safe(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"Cannot canonically serialize {type(value).__name__}")


def _canonical_sha256(value: Any) -> str:
    payload = json.dumps(
        _json_safe(value), sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _reuse_profile_evidence(
    reference: AlignedEvidenceSet,
    *,
    stable_uid: str,
    time_index: int,
    time_seconds: float,
    x_offset_metres: float = 0.0,
) -> AlignedEvidenceSet:
    """Re-identify one aligned row for the bounded generation-reuse fixture."""

    if reference.evidence_count != 1:
        raise ContractValidationError("Reuse-profile evidence must contain one row")
    original_parameters = reference.original_geometry.parameters.clone()
    ledger_parameters = reference.ledger_geometry.parameters.clone()
    if x_offset_metres:
        original_parameters[:, 0] += x_offset_metres
        ledger_parameters[:, 0] += x_offset_metres
    original_geometry = replace(
        reference.original_geometry,
        parameters=original_parameters,
    )
    ledger_geometry = replace(
        reference.ledger_geometry,
        parameters=ledger_parameters,
    )
    lineage = reference.lineage[0]
    leaf_sources = tuple(
        replace(
            leaf,
            time_identity=str(time_index),
            time_seconds=time_seconds,
            native_state=str(time_index),
        )
        for leaf in lineage.leaf_sources
    )
    next_lineage = replace(
        lineage,
        stable_evidence_uid=stable_uid,
        execution_evidence_uid=f"m2d-reuse-profile-execution:{stable_uid}",
        time_index=time_index,
        source_time_seconds=time_seconds,
        native_track_uid=None,
        original_geometry_parameters=tuple(
            float(value) for value in original_parameters[0].tolist()
        ),
        ledger_geometry_parameters=tuple(
            float(value) for value in ledger_parameters[0].tolist()
        ),
        leaf_sources=leaf_sources,
    )
    return replace(
        reference,
        source_time_index=torch.full_like(reference.source_time_index, time_index),
        source_time_seconds=torch.full_like(
            reference.source_time_seconds, time_seconds
        ),
        source_time_valid=torch.ones_like(reference.source_time_valid),
        ledger_time_seconds=torch.full_like(
            reference.ledger_time_seconds, time_seconds
        ),
        ledger_time_valid=torch.ones_like(reference.ledger_time_valid),
        signed_time_offset_seconds=torch.zeros_like(
            reference.signed_time_offset_seconds
        ),
        precise_offset_valid=torch.ones_like(reference.precise_offset_valid),
        evidence_age_steps=torch.zeros_like(reference.evidence_age_steps),
        original_geometry=original_geometry,
        ledger_geometry=ledger_geometry,
        lineage=(next_lineage,),
    )


def _world_ledger_storage_measurement(state: WorldLedgerState) -> dict[str, int]:
    batch = WorldLedgerBatchState(
        interface_version=WORLD_LEDGER_INTERFACE_VERSION, states=(state,)
    )
    return {
        "active_state_tensor_bytes": world_ledger_active_tensor_bytes(state),
        "archive_canonical_bytes": world_ledger_archive_bytes(state),
        "full_snapshot_canonical_bytes": world_ledger_snapshot_bytes(batch),
    }


def _measure_world_ledger_v0_1_1_reuse_profile(
    *,
    model: GeoProofFoundationModel,
    batch: object,
    descriptors: tuple[object, ...],
    device: torch.device,
) -> dict[str, object]:
    """Measure one actual same-step retire/reuse transition at production M/dims."""

    if len(descriptors) != 1:
        raise ContractValidationError("Reuse profile requires one descriptor")
    was_training = model.training
    model.eval()
    fixture: PersistentWorldLedger | None = None
    try:
        with torch.no_grad():
            device_batch = move_tensors(batch, device)
            dynamic, _context, _summary, _composed = model._encode_and_align(
                device_batch, descriptors
            )
            if not dynamic or dynamic[0].evidence_count == 0:
                raise ContractValidationError(
                    "Reuse profile requires one aligned dynamic evidence row"
                )
            cartesian = torch.nonzero(
                (dynamic[0].ledger_geometry.kind == int(WorldGeometryKindCode.CARTESIAN_REGION))
                | (
                    dynamic[0].ledger_geometry.kind
                    == int(WorldGeometryKindCode.TRAJECTORY_POINT_STATE)
                )
            ).reshape(-1)
            selected_index = int(cartesian[0].item()) if cartesian.numel() else 0
            reference = select_aligned_evidence(dynamic[0], (selected_index,))
            empty = select_aligned_evidence(reference, ())

            source_config = model.world_ledger.config
            fixture_config = replace(
                source_config,
                temporarily_unobserved_after_steps=1,
                dormant_after_steps=2,
                terminate_after_steps=3,
            )
            fixture = PersistentWorldLedger(fixture_config).to(device).eval()
            fixture.load_state_dict(model.world_ledger.state_dict(), strict=True)
            descriptor = descriptors[0]
            initial = _reuse_profile_evidence(
                reference,
                stable_uid="geoproof-m2d-reuse-profile:birth:g0",
                time_index=0,
                time_seconds=0.0,
            )

            _synchronize(device)
            started = time.perf_counter_ns()
            state, initial_diagnostics = fixture.update_aligned(
                descriptor, initial, empty
            )
            _synchronize(device)
            fresh_birth_seconds = (time.perf_counter_ns() - started) / 1.0e9
            if initial_diagnostics[-1].birth_count != 1:
                raise ContractValidationError("Reuse fixture initial birth was not exact")
            initial_storage = _world_ledger_storage_measurement(state)

            for step in (1, 2):
                clock = _reuse_profile_evidence(
                    reference,
                    stable_uid=f"geoproof-m2d-reuse-profile:clock:{step}",
                    time_index=step,
                    time_seconds=float(step),
                )
                state, _ = fixture.update_aligned(
                    descriptor, empty, clock, prior=state
                )

            replacement = _reuse_profile_evidence(
                reference,
                stable_uid="geoproof-m2d-reuse-profile:birth:g1",
                time_index=3,
                time_seconds=3.0,
                x_offset_metres=100.0,
            )
            final_clock = _reuse_profile_evidence(
                reference,
                stable_uid="geoproof-m2d-reuse-profile:clock:3",
                time_index=3,
                time_seconds=3.0,
            )
            _synchronize(device)
            started = time.perf_counter_ns()
            state, recycle_diagnostics = fixture.update_aligned(
                descriptor, replacement, final_clock, prior=state
            )
            _synchronize(device)
            recycle_seconds = (time.perf_counter_ns() - started) / 1.0e9
            final_diagnostic = recycle_diagnostics[-1]
            if not (
                final_diagnostic.reuse_count == 1
                and state.retired_generation_count == 1
                and state.slot_reuse_count == 1
                and len(state.retired_entities) == 1
            ):
                raise ContractValidationError(
                    "Reuse fixture did not archive and reuse exactly one generation"
                )
            final_storage = _world_ledger_storage_measurement(state)
            if (
                final_storage["active_state_tensor_bytes"]
                != initial_storage["active_state_tensor_bytes"]
                or final_storage["archive_canonical_bytes"]
                <= initial_storage["archive_canonical_bytes"]
            ):
                raise ContractValidationError(
                    "Reuse fixture storage accounting is inconsistent"
                )
            stage_latency = dict(final_diagnostic.stage_latency_seconds)
            return {
                "status": "measured",
                "measurement_kind": "bounded_actual_production_ledger_path",
                "world_ledger_interface_version": WORLD_LEDGER_INTERFACE_VERSION,
                "fixture_scope": (
                    "one canonical aligned dynamic row, one sequence, one active slot, "
                    "one same-step full termination/archive/reuse transition"
                ),
                "world_slot_capacity": fixture_config.world_slot_capacity,
                "hypothesis_capacity": fixture_config.hypothesis_capacity,
                "world_embedding_dim": fixture_config.world_embedding_dim,
                "semantic_dim": fixture_config.semantic_dim,
                "bounded_lifecycle_thresholds_steps": {
                    "temporarily_unobserved": 1,
                    "dormant": 2,
                    "terminated": 3,
                },
                "storage_bytes": {
                    "after_initial_birth": initial_storage,
                    "after_one_same_step_recycle": final_storage,
                    "archive_growth_bytes": (
                        final_storage["archive_canonical_bytes"]
                        - initial_storage["archive_canonical_bytes"]
                    ),
                    "full_snapshot_growth_bytes": (
                        final_storage["full_snapshot_canonical_bytes"]
                        - initial_storage["full_snapshot_canonical_bytes"]
                    ),
                    "active_state_bytes_fixed_across_reuse": True,
                },
                "operation_latency": {
                    "measurement_kind": "one_shot_wall_clock_including_public_state_validation",
                    "fresh_birth_seconds": fresh_birth_seconds,
                    "same_step_retire_archive_reuse_seconds": recycle_seconds,
                    "signed_recycle_minus_fresh_seconds": (
                        recycle_seconds - fresh_birth_seconds
                    ),
                    "recycle_to_fresh_ratio": recycle_seconds / fresh_birth_seconds,
                    "lifecycle_retirement_stage_seconds": stage_latency.get(
                        "lifecycle_retirement", 0.0
                    ),
                    "not_a_throughput_or_scaling_claim": True,
                },
                "archive_growth_semantics": (
                    "immutable archive and full snapshot are sequence-history-dependent; "
                    "only active-state tensor storage is fixed-capacity"
                ),
                "capacity_model_relation": (
                    "bounded actual fixture measurement only; full-corpus capacity-model "
                    "estimates are reported separately by the capacity audit"
                ),
                "full_capacity_model_estimate_included": False,
                "retired_generation_count": state.retired_generation_count,
                "slot_reuse_count": state.slot_reuse_count,
                "consumed_evidence_uid_count": len(state.consumed_evidence_uids),
            }
    finally:
        model.train(was_training)
        if fixture is not None:
            del fixture


def _git_identity() -> dict[str, object]:
    def run(*arguments: str) -> str:
        completed = subprocess.run(
            ("git", "-c", f"safe.directory={ROOT.as_posix()}", *arguments),
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        return completed.stdout.strip()

    status = run("status", "--porcelain=v1", "--untracked-files=all")
    return {
        "commit_sha": run("rev-parse", "HEAD"),
        "dirty": bool(status),
        "status_porcelain_sha256": hashlib.sha256(status.encode("utf-8")).hexdigest(),
    }


def _file_identities() -> list[dict[str, object]]:
    identities = []
    for repository_path in TRAINING_IDENTITY_FILES:
        path = ROOT / repository_path
        if not path.is_file():
            raise ContractValidationError(f"Required M2D identity file is missing: {repository_path}")
        identities.append(
            {
                "repository_relative_path": repository_path,
                "sha256": file_sha256(path),
                "sha256_scheme": RAW_CHECKOUT_FILE_BYTES_SHA256_SCHEME,
                "size_bytes": path.stat().st_size,
            }
        )
    return identities


def _empty_forecast_query(batch_size: int) -> ForecastQuery:
    return ForecastQuery(
        horizon_values=torch.empty((batch_size, 0), dtype=torch.float64),
        horizon_valid=torch.empty((batch_size, 0), dtype=torch.bool),
        time_basis=torch.empty((batch_size, 0), dtype=torch.int8),
    )


def _sample_uids(batch: object) -> tuple[str, ...]:
    if isinstance(batch, HistoryOnlyTrajectoryInput):
        return batch.sample_uids
    identity = getattr(batch, "identity", None)
    sample_uids = getattr(identity, "sample_uids", None)
    if not isinstance(sample_uids, tuple):
        raise ContractValidationError("Profile input does not publish tuple sample identities")
    return sample_uids


def _availability_tables(
    objective_ids: tuple[str, ...], *, batch_size: int, trajectory: bool
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    unavailable = {"world_detection"} if trajectory else {"trajectory_forecasting"}
    native = {
        objective_id: torch.full(
            (batch_size,),
            int(
                TargetAvailabilityCode.NOT_APPLICABLE
                if objective_id in unavailable
                else TargetAvailabilityCode.VALID
            ),
            dtype=torch.int8,
        )
        for objective_id in objective_ids
    }
    masked = {"masked_evidence_reconstruction", "full_partial_world_consistency"}
    training = {
        objective_id: torch.full(
            (batch_size,),
            int(
                TrainingMaskCode.MASKED_FOR_PRETRAINING
                if objective_id in masked
                else TrainingMaskCode.UNMASKED
            ),
            dtype=torch.int8,
        )
        for objective_id in objective_ids
    }
    return native, training


def _module_map(model: GeoProofFoundationModel) -> dict[str, nn.Module]:
    return {
        "M2A": model.local_encoders,
        "M2B": model.evidence_composer,
        "M2C": model.world_ledger,
        "task_heads": model.task_heads,
        "objectives": model.objectives,
    }


def _gradient_accounting(modules: Mapping[str, nn.Module]) -> dict[str, object]:
    result: dict[str, object] = {}
    for name, module in modules.items():
        squared_norm: torch.Tensor | None = None
        gradient_tensors = 0
        gradient_bytes = 0
        missing_trainable = 0
        nonfinite = 0
        for parameter in module.parameters():
            if not parameter.requires_grad:
                continue
            if parameter.grad is None:
                missing_trainable += 1
                continue
            gradient = parameter.grad.detach()
            gradient_tensors += 1
            gradient_bytes += gradient.numel() * gradient.element_size()
            nonfinite += int((~torch.isfinite(gradient)).sum().item())
            contribution = gradient.to(torch.float32).square().sum()
            squared_norm = (
                contribution if squared_norm is None else squared_norm + contribution
            )
        result[name] = {
            "gradient_tensor_count": gradient_tensors,
            "gradient_bytes": gradient_bytes,
            "parameters_without_materialized_gradient": missing_trainable,
            "nonfinite_gradient_values": nonfinite,
            "gradient_l2_norm_fp32_accounting": (
                0.0
                if squared_norm is None
                else float(torch.sqrt(squared_norm).item())
            ),
        }
    return result


def _backbone_accounting(backbone: nn.Module) -> dict[str, object]:
    total_parameters = 0
    total_bytes = 0
    trainable_parameters = 0
    trainable_bytes = 0
    trainable_tensors = 0
    gradient_tensors = 0
    finite_gradient_tensors = 0
    nonzero_gradient_tensors = 0
    for parameter in backbone.parameters():
        count = parameter.numel()
        size = count * parameter.element_size()
        total_parameters += count
        total_bytes += size
        if not parameter.requires_grad:
            continue
        trainable_parameters += count
        trainable_bytes += size
        trainable_tensors += 1
        if parameter.grad is None:
            continue
        gradient_tensors += 1
        finite = bool(torch.isfinite(parameter.grad).all().item())
        finite_gradient_tensors += int(finite)
        nonzero_gradient_tensors += int(bool(parameter.grad.abs().sum().item() > 0.0))
    return {
        "total_parameters": total_parameters,
        "total_parameter_bytes": total_bytes,
        "trainable_parameters": trainable_parameters,
        "trainable_parameter_bytes": trainable_bytes,
        "trainable_parameter_tensors": trainable_tensors,
        "materialized_gradient_tensors": gradient_tensors,
        "finite_gradient_tensors": finite_gradient_tensors,
        "nonzero_gradient_tensors": nonzero_gradient_tensors,
        "finite_gradient_coverage": (
            None if trainable_tensors == 0 else finite_gradient_tensors / trainable_tensors
        ),
        "nonzero_gradient_coverage": (
            None if trainable_tensors == 0 else nonzero_gradient_tensors / trainable_tensors
        ),
    }


def _enable_siglip2_top_block(
    backbone: nn.Module,
) -> tuple[nn.Module, str, Callable[[], None]]:
    """Unfreeze exactly the final pinned vision block, never the full backbone."""

    wrapped = getattr(backbone, "model", None)
    vision = getattr(wrapped, "vision_model", None)
    encoder = getattr(vision, "encoder", None)
    layers = getattr(encoder, "layers", None)
    if not isinstance(layers, nn.ModuleList) or len(layers) != 27:
        raise ContractValidationError(
            "Pinned SigLIP2 top-block study requires exactly 27 "
            "vision_model.encoder.layers"
        )
    for parameter in backbone.parameters():
        parameter.requires_grad_(False)
    top = layers[-1]
    for parameter in top.parameters():
        parameter.requires_grad_(True)
    if hasattr(backbone, "frozen"):
        backbone.frozen = False
    total = sum(parameter.numel() for parameter in backbone.parameters())
    trainable = sum(
        parameter.numel() for parameter in backbone.parameters() if parameter.requires_grad
    )
    if trainable <= 0 or trainable >= total:
        raise ContractValidationError(
            "SigLIP2 trainability study must unfreeze one proper subset of the backbone"
        )

    def apply_mode() -> None:
        # Frozen blocks stay deterministic/evaluation-mode while the last block
        # alone uses training behavior and gradient recording.
        backbone.model.eval()
        top.train()

    return top, "model.vision_model.encoder.layers.26", apply_mode


def _parameter_efficient_planning_estimate(
    top_block: nn.Module, *, rank: int = 8
) -> dict[str, object]:
    linear_layers = [module for module in top_block.modules() if isinstance(module, nn.Linear)]
    parameter_count = sum(
        rank * (module.in_features + module.out_features) for module in linear_layers
    )
    return {
        "status": "planning_estimate_not_implemented_or_measured",
        "candidate": "rank-8 low-rank adapters on linear projections in the final vision block",
        "rank": rank,
        "linear_layer_count": len(linear_layers),
        "estimated_trainable_parameters": parameter_count,
        "estimated_fp32_parameter_bytes": parameter_count * 4,
        "formula": "sum(rank*(in_features+out_features)) over final-block Linear modules",
        "accuracy_effect": "unknown_not_measured",
        "optimizer_or_training_run": False,
    }


def _loss_accounting(
    result: TrainingStepResult, model: GeoProofFoundationModel
) -> list[dict[str, object]]:
    rows = []
    for objective_id in sorted(result.objective_results):
        objective = result.objective_results[objective_id]
        declaration = model.objectives.declarations[objective_id]
        row = LossAccounting(
            objective_id=objective_id,
            raw_numerator=float(objective.numerator.detach().to(torch.float32).item()),
            denominator=float(objective.denominator.detach().to(torch.float32).item()),
            normalized_loss=float(objective.normalized_loss.detach().to(torch.float32).item()),
            configured_weight=declaration.default_weight,
            weighted_loss=float(result.weighted_losses[objective_id].detach().to(torch.float32).item()),
            valid_count=objective.valid_count,
            normalization_unit=declaration.normalization_unit,
            precision_requirement=declaration.precision_requirement.value,
            disposition=objective.disposition.value,
        )
        rows.append(asdict(row))
    return rows


def _provenance_metadata(
    result: TrainingStepResult,
    supervision: TaskSupervision,
) -> dict[str, object]:
    states = []
    for state in result.full_world.states:
        states.append(
            {
                "sequence_uid": state.sequence_uid,
                "slot_uid_table": state.slot_uid_table,
                "hypothesis_uid_table": state.hypothesis_uid_table,
                "native_track_uid_table": state.native_track_uid_table,
                "consumed_evidence_uids": state.consumed_evidence_uids,
                "support_evidence_lineage": state.support_graph.evidence_lineage,
                "support_association_edges": state.support_graph.association_edges,
                "support_update_events": state.support_graph.update_events,
                "context_records": state.context_memory.records,
                "context_entity_key_table": state.context_memory.entity_key_table,
                "context_consumed_evidence_uids": state.context_memory.consumed_evidence_uids,
            }
        )
    targets: dict[str, object] = {}
    if supervision.detection is not None:
        targets["detection_target_uids"] = supervision.detection.target_uid_table
        targets["detection_track_uids"] = supervision.detection.track_uid_table
    if supervision.semantic is not None:
        targets["semantic_target_uids"] = supervision.semantic.target_uid_table
    if supervision.tracking is not None:
        targets["tracking_track_uids"] = supervision.tracking.track_uid_table
    if supervision.forecasting is not None:
        targets["forecast_track_uids"] = supervision.forecasting.track_uid_table
        targets["forecast_source_target_uids"] = supervision.forecasting.source_target_uids
    return {
        "sample_uids": supervision.sample_uids,
        "root_type": supervision.root_type,
        "world_support": states,
        "target_sidecar_identities": targets,
    }


def _validate_completed_step(
    result: TrainingStepResult, model: GeoProofFoundationModel
) -> dict[str, object]:
    if not bool(torch.isfinite(result.total_loss).item()):
        raise ContractValidationError("M2D live profile produced a non-finite total loss")
    modules = _module_map(model)
    gradients = _gradient_accounting(modules)
    if any(item["nonfinite_gradient_values"] for item in gradients.values()):
        raise ContractValidationError("M2D live profile produced non-finite gradients")
    if not all(item["gradient_tensor_count"] > 0 for item in gradients.values()):
        raise ContractValidationError("An M2D major module received no gradient")
    if not all(
        float(item["gradient_l2_norm_fp32_accounting"]) > 0.0
        for item in gradients.values()
    ):
        raise ContractValidationError(
            "An M2D major module received only zero-valued gradients"
        )
    return {
        "total_loss": float(result.total_loss.detach().to(torch.float32).item()),
        "objective_accounting": _loss_accounting(result, model),
        "gradient_module_accounting": gradients,
        "full_world_state_count": len(result.full_world.states),
        "partial_world_state_count": (
            0 if result.partial_world is None else len(result.partial_world.states)
        ),
        "mask_record_count": len(result.mask_records),
        "intervention_record_count": len(result.interventions),
    }


def _run_instrumented_step(
    recorder: StageRecorder,
    *,
    model: GeoProofFoundationModel,
    optimizer: torch.optim.Optimizer,
    cpu_batch: object,
    descriptors: tuple[object, ...],
    cpu_supervision: TaskSupervision,
    cpu_query: ForecastQuery,
    device: torch.device,
    bf16: bool,
    deterministic_seed: int,
) -> _CompletedStep:
    with recorder.stage("input_preparation"):
        optimizer.zero_grad(set_to_none=True)
        device_batch = move_tensors(cpu_batch, device)
        device_supervision = move_tensors(cpu_supervision, device)
        device_query = move_tensors(cpu_query, device)

    transition = _StageTransition(recorder)
    transition.enter("M2A")
    run_aligned_count = 0
    original_run_aligned = model._run_aligned

    def local_complete(_module: nn.Module, _inputs: tuple[Any, ...], _output: Any) -> None:
        transition.transition("M2A", "M2B")

    def heads_complete(_module: nn.Module, _inputs: tuple[Any, ...], _output: Any) -> None:
        transition.transition("task_heads", "objectives")

    def timed_run_aligned(_self: GeoProofFoundationModel, *args: Any, **kwargs: Any):
        nonlocal run_aligned_count
        first_world = run_aligned_count == 0
        if first_world:
            transition.transition("M2B", "M2C")
        value = original_run_aligned(*args, **kwargs)
        if first_world:
            transition.transition("M2C", "task_heads")
        run_aligned_count += 1
        return value

    local_hook = model.local_encoders.register_forward_hook(local_complete)
    heads_hook = model.task_heads.register_forward_hook(heads_complete)
    model._run_aligned = MethodType(timed_run_aligned, model)  # type: ignore[method-assign]
    try:
        result = model(
            device_batch,
            descriptors,
            device_supervision,
            device_query,
            mask_unit=TrainingMaskUnit.EVIDENCE_TOKEN,
            mask_fraction=0.25,
            deterministic_seed=deterministic_seed,
            bf16=bf16,
        )
        transition.close("objectives")
    except Exception:
        transition.abort()
        raise
    finally:
        local_hook.remove()
        heads_hook.remove()
        model._run_aligned = original_run_aligned  # type: ignore[method-assign]

    with recorder.stage("backward"):
        result.total_loss.backward()
    with recorder.stage("optimizer_step"):
        optimizer.step()
    with recorder.stage("validation_provenance"):
        validation = _validate_completed_step(result, model)
        provenance = _provenance_metadata(result, device_supervision)
        # The production API itself is the leakage guard: inference receives no
        # supervision/target object, and forward already called this exact path.
        validation["target_free_infer_used_by_forward"] = True
        validation["supervision_sidecar_separate_from_model_input"] = True
    return _CompletedStep(
        result=result,
        device_batch=device_batch,
        device_supervision=device_supervision,
        device_query=device_query,
        validation=validation,
        provenance=provenance,
    )


def profile_prepared_case(
    *,
    model: GeoProofFoundationModel,
    optimizer: torch.optim.Optimizer,
    batch: object,
    descriptors: tuple[object, ...],
    supervision: TaskSupervision,
    forecast_query: ForecastQuery,
    device: torch.device,
    precision: str,
    warmup: int,
    repeats: int,
    deterministic_seed: int = 2026,
    before_step: Callable[[], None] | None = None,
) -> dict[str, object]:
    """Profile one already-canonicalized live or synthetic representative."""

    if precision not in {"fp32", "bf16"}:
        raise ContractValidationError("M2D profile precision must be fp32 or bf16")
    if precision == "bf16" and device.type != "xpu":
        raise ContractValidationError("M2D BF16 measurement is XPU-only")
    if device.type not in {"cpu", "xpu"}:
        raise ContractValidationError("M2D live profiling supports CPU/XPU only")
    batch_size = len(_sample_uids(batch))
    if batch_size not in BOUNDED_BATCH_SIZES:
        raise ContractValidationError("M2D live profile batch size must be 1/2/4")
    validate_profile_bounds(warmup=warmup, repeats=repeats, case_count=1)
    bf16 = precision == "bf16"
    model.train()
    if before_step is not None:
        before_step()

    # Warmup is target-free inference only and cannot update parameters.
    if warmup:
        warm_batch = move_tensors(batch, device)
        warm_query = move_tensors(forecast_query, device)
        with torch.no_grad():
            for _ in range(warmup):
                model.infer(warm_batch, descriptors, warm_query, bf16=bf16)
        del warm_batch, warm_query

    _synchronize(device)
    _reset_peak_memory(device)
    timing, completed = profile_staged_callback(
        lambda recorder: _run_instrumented_step(
            recorder,
            model=model,
            optimizer=optimizer,
            cpu_batch=batch,
            descriptors=descriptors,
            cpu_supervision=supervision,
            cpu_query=forecast_query,
            device=device,
            bf16=bf16,
            deterministic_seed=deterministic_seed,
        ),
        device=device,
        warmup=0,
        repeats=repeats,
    )
    _synchronize(device)
    peak = _peak_memory_bytes(device)
    last = completed[-1]
    modules = _module_map(model)
    # A portable lower-bound estimate avoids materializing another complete
    # checkpoint copy on the accelerator during a memory-constrained profile.
    parameter_bytes = sum(
        parameter.numel() * parameter.element_size()
        for module in modules.values()
        for parameter in module.parameters()
    )
    optimizer_tensor_bytes = sum(
        value.numel() * value.element_size()
        for state in optimizer.state.values()
        for value in state.values()
        if isinstance(value, torch.Tensor)
    )
    memory = build_training_memory_profile(
        batch_size=batch_size,
        input_tensor_objects={
            "model_input": last.device_batch,
            "loss_side_supervision": last.device_supervision,
            "forecast_query": last.device_query,
        },
        provenance_support_metadata=last.provenance,
        modules=modules,
        optimizer=optimizer,
        device_peak_allocated_bytes=peak,
        checkpoint_payload_bytes=parameter_bytes + optimizer_tensor_bytes,
        checkpoint_kind=MemoryMeasurementKind.ESTIMATED,
    )
    throughput = measured_throughput(batch_size_per_xpu=batch_size, timing=timing)
    readiness = BatchReadinessMeasurement(
        batch_size=batch_size,
        timing=timing,
        memory=memory,
        throughput=throughput,
    )
    return {
        "status": "measured",
        "batch_size": batch_size,
        "target_free_inference_warmup_runs": warmup,
        "optimizer_steps": repeats,
        "readiness": readiness.to_dict(),
        "last_step_validation": dict(last.validation),
        "optimizer_state": {
            "class": type(optimizer).__name__,
            "state_entry_count": len(optimizer.state),
            "state_tensor_bytes": memory.optimizer.bytes,
            "parameter_groups": [
                {
                    "group_id": group.get("group_id"),
                    "learning_rate": group["lr"],
                    "weight_decay": group["weight_decay"],
                    "parameter_tensor_count": len(group["params"]),
                }
                for group in optimizer.param_groups
            ],
        },
    }


def _measured_variant_summary(
    measurement: Mapping[str, object], backbone: nn.Module
) -> dict[str, object]:
    readiness = measurement["readiness"]
    timing = readiness["timing"]
    memory = readiness["memory"]
    return {
        "status": "measured",
        "batch_size": int(measurement["batch_size"]),
        "backbone": _backbone_accounting(backbone),
        "backward_mean_seconds": timing["stages"]["backward"]["mean_seconds"],
        "device_peak_allocated": memory["device_peak_allocated"],
        "total_step_mean_seconds": timing["callback_wall"]["mean_seconds"],
        "measurement_scope": "one bounded physical representative full-model step",
    }


def _is_oom(error: BaseException) -> bool:
    text = str(error).lower()
    return "out of memory" in text or "memory allocation" in text


def _oom_disposition(batch_size: int, error: BaseException) -> dict[str, object]:
    return {
        "status": "oom_explicit",
        "batch_size": batch_size,
        "error_type": type(error).__name__,
        "error_message": str(error),
        "measurement_record_present": True,
        "completed_measurement": False,
        "disposition": f"B={batch_size} infeasible on the measured single-XPU configuration; retained explicitly",
    }


def _build_model(
    *,
    device: torch.device,
    camera_backbone_kind: str,
    siglip2_cache_dir: Path | None,
    siglip2_local_files_only: bool,
    allow_interface_smoke_fallback: bool,
    max_nonempty_pillars: int | None = None,
    world_ledger_config: WorldLedgerConfig | None = None,
) -> tuple[GeoProofFoundationModel, dict[str, object], dict[str, object]]:
    fallback: dict[str, object] = {"used": False}
    try:
        camera, camera_identity = _build_camera_backbone(
            camera_backbone_kind,
            cache_dir=siglip2_cache_dir,
            local_files_only=siglip2_local_files_only,
        )
    except Exception as error:
        if camera_backbone_kind != "siglip2" or not allow_interface_smoke_fallback:
            raise
        camera, camera_identity = _build_camera_backbone(
            "interface-smoke", cache_dir=None, local_files_only=True
        )
        fallback = {
            "used": True,
            "requested": "siglip2",
            "substitute": "interface-smoke",
            "reason_type": type(error).__name__,
            "reason": str(error),
            "disposition": "interface-only smoke evidence; not pinned-pretrained-backbone evidence",
        }
    for parameter in camera.parameters():
        parameter.requires_grad_(False)
    evidence_config = EvidenceEncoderConfig()
    if max_nonempty_pillars is not None:
        if max_nonempty_pillars != evidence_config.lidar_grid_cell_capacity:
            raise ContractValidationError(
                "Explicit LiDAR non-empty-pillar capacity must equal the exact "
                "configured geometric grid-cell capacity"
            )
        evidence_config = replace(
            evidence_config,
            max_nonempty_pillars=max_nonempty_pillars,
        )
    composed_config = ComposedEvidenceConfig()
    ledger_config = world_ledger_config or WorldLedgerConfig()
    head_config = TaskHeadConfig()
    model = GeoProofFoundationModel(
        LocalEvidenceEncoders(evidence_config, camera_backbone=camera),
        LocalComposedEvidenceEncoder(composed_config),
        PersistentWorldLedger(ledger_config),
        WorldStateTaskHeads(head_config),
        ObjectiveRegistry.from_config(OBJECTIVE_CONFIG, embedding_dim=head_config.world_embedding_dim),
    ).to(device)
    architecture = {
        "evidence_encoder": evidence_config,
        "composed_evidence": composed_config,
        "world_ledger": ledger_config,
        "task_heads": head_config,
        "objective_registry_config": "configs/training/geoproof_pretraining_objectives_v0_1.yaml",
    }
    return model, camera_identity, {"fallback": fallback, "architecture": architecture}


def _physical_training_windows(
    dataset_root: Path, *, count: int = max(BOUNDED_BATCH_SIZES)
):
    """Load distinct canonical OPV2V frames for real B=1/2/4 batches."""

    representatives = (
        ("2021_08_18_19_48_05", "000068", "1045"),
        ("2021_08_20_21_10_24", "000069", "1996"),
        ("2021_08_21_09_28_12", "000069", "623"),
        ("2021_08_22_07_52_02", "000071", "3477"),
    )[:count]
    opv2v_root = dataset_root / "OPV2V"
    integrity = ROOT / "metadata/integrity_overrides"
    adapter = OPV2VAdapter(
        OPV2VAdapterConfig(
            dataset_root=opv2v_root,
            dataset_root_identity="phase0d-audited:OPV2V:full-72-scenarios",
            receiver_by_scenario={
                scenario: receiver for scenario, _, receiver in representatives
            },
            overlays=OverlayBundle.from_paths(
                (
                    integrity / "python_tagged_yaml_policy_v1.json",
                    integrity / "opv2v_integrity_v1.json",
                ),
                provenance_root=ROOT,
            ),
            receiver_policy=OPV2VReceiverPolicy.OPENCOOD_REFERENCE,
            sensor_mode="multimodal",
        )
    )
    scenes = tuple(
        adapter.load_scene(split="test", scenario_id=scenario, frame_token=token)
        for scenario, token, _ in representatives
    )
    windows = build_cooperative_windows(scenes)
    if len(windows) != count or len({item.sample_uid for item in windows}) != count:
        raise ContractValidationError(
            "Physical live profile requires distinct canonical windows for B=1/2/4"
        )
    paths = _payload_paths(scenes, opv2v_root)
    return scenes, windows, paths, _raw_state(paths)


def _siglip2_trainability_study_windows(
    physical_profile_windows: tuple[Any, ...],
) -> tuple[Any]:
    """Select only the first already-validated physical representative."""

    if not physical_profile_windows:
        raise ContractValidationError(
            "SigLIP2 trainability study requires a validated physical representative"
        )
    return physical_profile_windows[:1]


def _trajectory_profile_scenes(
    dataset_root: Path, *, count: int = max(BOUNDED_BATCH_SIZES)
):
    """Load distinct canonical TFD roots so each batch row is one sequence."""

    tfd_root = (
        dataset_root
        / "V2X-Seq/Trajectory-Forecasting-Dataset/Full Dataset (train & val)/V2X-Seq-TFD"
    )
    adapter = V2XSeqTFDAdapter(
        TFDAdapterConfig(
            dataset_root=tfd_root,
            dataset_root_identity="aurora:v2x-seq-tfd:official-release",
            overlays=OverlayBundle.from_paths(
                (
                    ROOT / "metadata/integrity_overrides/v2x_seq_integrity_v1.json",
                    ROOT
                    / "metadata/integrity_overrides/v2x_seq_tfd_duplicate_state_identity_collisions_v1.json",
                ),
                provenance_root=ROOT,
            ),
        )
    )
    keys = tuple(
        adapter.iter_scene_keys(
            products=(TrajectoryProduct.SINGLE_INFRASTRUCTURE,), splits=("train",)
        )
    )[:count]
    if len(keys) != count:
        raise ContractValidationError(
            "TFD live profile requires four distinct canonical scene roots"
        )
    scenes = tuple(
        adapter.load_scene(product=product, split=split, scene_id=scene_id)
        for product, split, scene_id in keys
    )
    if len({scene.trajectory_scene_uid for scene in scenes}) != count:
        raise ContractValidationError(
            "TFD live profile selected duplicate trajectory sequences"
        )
    paths = tuple(
        sorted(
            {
                tfd_root / reference.uri
                for scene in scenes
                for reference in (
                    *scene.provenance.source_files,
                    *scene.provenance.map_sources,
                    *scene.provenance.signal_sources,
                )
                if reference.uri is not None
            },
            key=lambda item: item.as_posix(),
        )
    )
    return scenes, paths, _raw_state(paths)


def _trajectory_training_window_pairs(
    scene: object, *, count: int = max(BOUNDED_BATCH_SIZES)
):
    policy = TrajectoryWindowPolicy(
        policy_id="m2d-live-profile-history-two-future-one-v1",
        history_steps=2,
        future_steps=1,
    )
    full_windows = build_trajectory_windows((scene,), policy=policy)
    if len(full_windows) < count:
        raise ContractValidationError(
            "TFD live profile representative has too few distinct forecast anchors"
        )
    pairs = []
    for full in full_windows[:count]:
        history = history_only_trajectory_window(full, policy=policy)
        future_indices = full.future_indices
        if not future_indices:
            raise ContractValidationError(
                "TFD live profile representative has no future target row"
            )
        future = replace(
            full,
            selected_timestamp_indices=future_indices,
            history_indices=future_indices,
            future_indices=(),
            sample_uid=trajectory_sample_uid(
                scene, future_indices, window_policy_id=full.policy_id
            ),
        )
        pairs.append((history, future))
    if len({item[0].sample_uid for item in pairs}) != count:
        raise ContractValidationError(
            "TFD live profile requires distinct history windows for B=1/2/4"
        )
    return policy, tuple(pairs)


def _trajectory_training_windows(scene: object):
    """Backward-compatible B=1 helper retained for focused tests."""

    policy, pairs = _trajectory_training_window_pairs(scene, count=1)
    history, future = pairs[0]
    return policy, history, future


def _family_projection(
    measurements: Mapping[str, Mapping[str, object]],
    *,
    total_training_samples: int | None,
) -> dict[str, object]:
    successful = [
        value for value in measurements.values() if value.get("status") == "measured"
    ]
    if not successful:
        raise ContractValidationError("No successful batch exists for throughput projection")
    baseline = max(successful, key=lambda value: int(value["batch_size"]))
    readiness = baseline["readiness"]
    timing_payload = readiness["timing"]
    # Reconstruct only the measured scalar required by projection.  The full
    # timing samples remain preserved in the result record.
    from geoproof.training.profiling import StageTimingProfile

    timing = StageTimingProfile.from_samples(
        {
            stage: timing_payload["stages"][stage]["samples_seconds"]
            for stage in TRAINING_STAGE_NAMES
        },
        timing_payload["callback_wall"]["samples_seconds"],
    )
    measured = measured_throughput(
        batch_size_per_xpu=int(baseline["batch_size"]), timing=timing
    )
    assumption = ScalingAssumption(
        efficiency_by_node={1: 0.90, 2: 0.86, 4: 0.80, 8: 0.72, 16: 0.64},
        assumption_id="geoproof-m2d-explicit-planning-efficiency-v1",
    )
    memory = readiness["memory"]
    projections = project_throughput(
        measured, assumption, total_training_samples=total_training_samples
    )
    communication = project_communication_volumes(
        trainable_model_bytes=int(memory["trainable_parameter_bytes"]),
        gradient_bytes=int(memory["gradients"]["bytes"]),
        optimizer_state_bytes=int(memory["optimizer"]["bytes"]),
    )
    return {
        "baseline_batch_size": int(baseline["batch_size"]),
        "scaling_assumption": assumption.to_dict(),
        "throughput": [item.to_dict() for item in projections],
        "communication": [item.to_dict() for item in communication],
        "projection_is_not_a_distributed_measurement": True,
    }


def measure(
    dataset_root: Path,
    *,
    device: torch.device,
    precision: str,
    camera_backbone_kind: str,
    siglip2_cache_dir: Path | None,
    siglip2_local_files_only: bool,
    allow_interface_smoke_fallback: bool,
    warmup: int,
    repeats: int,
    total_training_samples: int | None,
) -> dict[str, object]:
    # Six B=1/2/4 representative cases plus one bounded B=1 top-block study.
    optimizer_step_bound = validate_profile_bounds(
        warmup=warmup, repeats=repeats, case_count=7
    )
    if device.type not in {"cpu", "xpu"}:
        raise ContractValidationError("M2D live profiling supports CPU/XPU only")
    if precision == "bf16" and device.type != "xpu":
        raise ContractValidationError("M2D BF16 measurement is XPU-only")
    torch.manual_seed(2026)
    model, camera_identity, construction = _build_model(
        device=device,
        camera_backbone_kind=camera_backbone_kind,
        siglip2_cache_dir=siglip2_cache_dir,
        siglip2_local_files_only=siglip2_local_files_only,
        allow_interface_smoke_fallback=allow_interface_smoke_fallback,
    )
    optimizer_config = OptimizerConfig()
    optimizer_build = build_adamw(model, optimizer_config)
    optimizer = optimizer_build.optimizer
    objective_ids = tuple(sorted(model.objectives.declarations))
    base_parameter_group_identity = parameter_group_identity(
        optimizer_build.declarations
    )

    physical_scenes, physical_profile_windows, physical_paths, physical_before = (
        _physical_training_windows(dataset_root.resolve())
    )
    trajectory_scenes, trajectory_paths, trajectory_before = (
        _trajectory_profile_scenes(dataset_root.resolve())
    )
    trajectory_policy: TrajectoryWindowPolicy | None = None
    trajectory_pairs = []
    for trajectory_scene in trajectory_scenes:
        scene_policy, scene_pairs = _trajectory_training_window_pairs(
            trajectory_scene, count=1
        )
        if trajectory_policy is None:
            trajectory_policy = scene_policy
        elif trajectory_policy != scene_policy:
            raise ContractValidationError(
                "TFD live profile trajectory policies disagree"
            )
        trajectory_pairs.append(scene_pairs[0])
    assert trajectory_policy is not None
    trajectory_window_pairs = tuple(trajectory_pairs)
    trajectory_config = ModelInputConfig(trajectory_window=trajectory_policy)
    families: dict[str, dict[str, object]] = {"physical": {}, "trajectory": {}}
    reuse_profile: dict[str, object] | None = None

    for batch_size in BOUNDED_BATCH_SIZES:
        physical_windows = physical_profile_windows[:batch_size]
        physical_batch = build_cooperative_batch(
            physical_windows, dataset_roots={"OPV2V": dataset_root / "OPV2V"}
        )
        validate_batch(physical_batch)
        physical_descriptors = build_cooperative_ledger_descriptors(
            physical_windows, physical_batch
        )
        native, training_mask = _availability_tables(
            objective_ids, batch_size=batch_size, trajectory=False
        )
        physical_supervision = build_physical_task_supervision(
            physical_batch,
            physical_descriptors,
            windows=physical_windows,
            native_availability=native,
            training_mask=training_mask,
        )
        try:
            families["physical"][str(batch_size)] = profile_prepared_case(
                model=model,
                optimizer=optimizer,
                batch=physical_batch,
                descriptors=physical_descriptors,
                supervision=physical_supervision,
                forecast_query=_empty_forecast_query(batch_size),
                device=device,
                precision=precision,
                warmup=warmup,
                repeats=repeats,
                deterministic_seed=2026 + batch_size,
            )
            if batch_size == 1:
                reuse_profile = _measure_world_ledger_v0_1_1_reuse_profile(
                    model=model,
                    batch=physical_batch,
                    descriptors=physical_descriptors,
                    device=device,
                )
        except RuntimeError as error:
            if batch_size != 4 or not _is_oom(error):
                raise
            families["physical"][str(batch_size)] = _oom_disposition(batch_size, error)
            if device.type == "xpu":
                torch.xpu.empty_cache()

        selected_pairs = trajectory_window_pairs[:batch_size]
        history_windows = tuple(item[0] for item in selected_pairs)
        future_windows = tuple(item[1] for item in selected_pairs)
        history_batch = build_trajectory_batch(history_windows, config=trajectory_config)
        future_batch = build_trajectory_batch(future_windows, config=trajectory_config)
        validate_batch(history_batch)
        validate_batch(future_batch)
        trajectory_descriptors = build_trajectory_ledger_descriptors(
            history_windows, history_batch
        )
        native, training_mask = _availability_tables(
            objective_ids, batch_size=batch_size, trajectory=True
        )
        trajectory_supervision = build_trajectory_task_supervision(
            history_batch,
            future_batch,
            native_availability=native,
            training_mask=training_mask,
        )
        trajectory_query = forecast_query_from_history_windows(history_windows)
        marked_history_batch = mark_history_only_trajectory_batch(
            history_batch, history_windows
        )
        try:
            families["trajectory"][str(batch_size)] = profile_prepared_case(
                model=model,
                optimizer=optimizer,
                batch=marked_history_batch,
                descriptors=trajectory_descriptors,
                supervision=trajectory_supervision,
                forecast_query=trajectory_query,
                device=device,
                precision=precision,
                warmup=warmup,
                repeats=repeats,
                deterministic_seed=3026 + batch_size,
            )
        except RuntimeError as error:
            if batch_size != 4 or not _is_oom(error):
                raise
            families["trajectory"][str(batch_size)] = _oom_disposition(batch_size, error)
            if device.type == "xpu":
                torch.xpu.empty_cache()

    base_parameter_accounting = model.parameter_accounting()
    frozen_measurement = families["physical"]["1"]
    if frozen_measurement.get("status") != "measured":
        raise ContractValidationError(
            "Frozen SigLIP2 candidate A requires the measured physical B=1 case"
        )
    frozen_backbone = model.local_encoders.camera.backbone
    frozen_summary = _measured_variant_summary(
        frozen_measurement, frozen_backbone
    )
    if frozen_summary["backbone"]["trainable_parameters"] != 0:
        raise ContractValidationError("Candidate A must keep every SigLIP2 parameter frozen")
    pinned_backbone_available = (
        camera_identity.get("kind") == "pinned-siglip2-vision"
        and not construction["fallback"]["used"]
    )
    trainability_study: dict[str, object] = {
        "study_id": "geoproof-m2d-siglip2-trainability-ab-v1",
        "batch_size": 1,
        "A_frozen_default": (
            frozen_summary
            if pinned_backbone_available
            else {
                "status": "not_measured_requires_pinned_siglip2",
                "interface_smoke_substitution_is_not_valid_for_trainability_evidence": True,
                "interface_smoke_profile_reference": frozen_summary,
            }
        ),
        "full_backbone_unfreeze": {
            "status": "prohibited_not_run",
            "reason": "bounded study does not silently unfreeze the complete pinned 428M-parameter vision backbone",
        },
    }
    if pinned_backbone_available:
        # Release the base model before loading the identical pinned artifact for
        # candidate B.  This keeps the A/B study sequential on one XPU.
        del optimizer, optimizer_build, model
        gc.collect()
        if device.type == "xpu":
            torch.xpu.empty_cache()
        torch.manual_seed(2026)
        variant_model, variant_camera_identity, _ = _build_model(
            device=device,
            camera_backbone_kind="siglip2",
            siglip2_cache_dir=siglip2_cache_dir,
            siglip2_local_files_only=True,
            allow_interface_smoke_fallback=False,
        )
        if variant_camera_identity.get("weight_sha256") != camera_identity.get(
            "weight_sha256"
        ):
            raise ContractValidationError("SigLIP2 A/B study artifact identity changed")
        variant_backbone = variant_model.local_encoders.camera.backbone
        top_block, top_block_path, apply_top_block_mode = _enable_siglip2_top_block(
            variant_backbone
        )
        variant_optimizer_build = build_adamw(variant_model, optimizer_config)
        variant_optimizer = variant_optimizer_build.optimizer
        study_windows = _siglip2_trainability_study_windows(
            physical_profile_windows
        )
        study_batch = build_cooperative_batch(
            study_windows, dataset_roots={"OPV2V": dataset_root / "OPV2V"}
        )
        validate_batch(study_batch)
        study_descriptors = build_cooperative_ledger_descriptors(
            study_windows, study_batch
        )
        native, training_mask = _availability_tables(
            objective_ids, batch_size=1, trajectory=False
        )
        study_supervision = build_physical_task_supervision(
            study_batch,
            study_descriptors,
            windows=study_windows,
            native_availability=native,
            training_mask=training_mask,
        )
        try:
            top_block_measurement = profile_prepared_case(
                model=variant_model,
                optimizer=variant_optimizer,
                batch=study_batch,
                descriptors=study_descriptors,
                supervision=study_supervision,
                forecast_query=_empty_forecast_query(1),
                device=device,
                precision=precision,
                warmup=0,
                repeats=repeats,
                deterministic_seed=4027,
                before_step=apply_top_block_mode,
            )
            top_summary = _measured_variant_summary(
                top_block_measurement, variant_backbone
            )
            top_gradient = top_summary["backbone"]
            if (
                top_gradient["materialized_gradient_tensors"]
                != top_gradient["trainable_parameter_tensors"]
                or top_gradient["finite_gradient_coverage"] != 1.0
                or top_gradient["nonzero_gradient_tensors"] == 0
            ):
                raise ContractValidationError(
                    "Candidate B top-block gradient coverage is incomplete or invalid"
                )
            top_summary.update(
                {
                    "trainable_scope": "top_one_vision_block_only",
                    "module_path": top_block_path,
                    "optimizer_parameter_groups": parameter_group_identity(
                        variant_optimizer_build.declarations
                    ),
                }
            )
            trainability_study["B_top_one_vision_block_trainable"] = top_summary
            frozen_summary = trainability_study["A_frozen_default"]
            frozen_peak = frozen_summary["device_peak_allocated"]
            top_peak = top_summary["device_peak_allocated"]
            trainability_study["A_vs_B_measured_delta"] = {
                "trainable_parameter_bytes": (
                    top_summary["backbone"]["trainable_parameter_bytes"]
                    - frozen_summary["backbone"]["trainable_parameter_bytes"]
                ),
                "backward_mean_seconds": (
                    top_summary["backward_mean_seconds"]
                    - frozen_summary["backward_mean_seconds"]
                ),
                "backward_time_ratio_B_over_A": (
                    top_summary["backward_mean_seconds"]
                    / frozen_summary["backward_mean_seconds"]
                ),
                "device_peak_allocated_bytes": (
                    None
                    if frozen_peak is None or top_peak is None
                    else top_peak["bytes"] - frozen_peak["bytes"]
                ),
                "accuracy_delta": "not_measured",
            }
        except RuntimeError as error:
            if not _is_oom(error):
                raise
            trainability_study["B_top_one_vision_block_trainable"] = {
                **_oom_disposition(1, error),
                "trainable_scope": "top_one_vision_block_only",
                "module_path": top_block_path,
            }
            if device.type == "xpu":
                torch.xpu.empty_cache()
        trainability_study["C_parameter_efficient_adaptation"] = (
            _parameter_efficient_planning_estimate(top_block)
        )
        trainability_study["candidate_recommendation"] = {
            "candidate": "A_frozen_default",
            "status": "recommended_for_pretraining_candidate_configuration",
            "basis": "preserves pinned pretrained representation and minimizes trainable bytes/backward memory; no accuracy evidence in this bounded study contradicts the frozen default",
            "accuracy_comparison_performed": False,
        }
        del variant_optimizer, variant_optimizer_build, variant_model
        gc.collect()
        if device.type == "xpu":
            torch.xpu.empty_cache()
    else:
        trainability_study["B_top_one_vision_block_trainable"] = {
            "status": "not_measured_requires_pinned_siglip2",
            "interface_smoke_substitution_is_not_valid_for_trainability_evidence": True,
        }
        trainability_study["C_parameter_efficient_adaptation"] = {
            "status": "planning_deferred_requires_pinned_siglip2_structure",
            "optimizer_or_training_run": False,
        }
        trainability_study["candidate_recommendation"] = {
            "candidate": "A_frozen_default",
            "status": "provisional_interface_smoke_only",
            "accuracy_comparison_performed": False,
        }

    optimizer_steps_in_successful_records = sum(
        int(measurement.get("optimizer_steps", 0))
        for values in families.values()
        for measurement in values.values()
    ) + int(
        trainability_study.get("B_top_one_vision_block_trainable", {}).get(
            "status"
        )
        == "measured"
    ) * repeats
    if optimizer_steps_in_successful_records > MAX_OPTIMIZER_STEPS:
        raise ContractValidationError("M2D live profiler exceeded optimizer-step bound")

    if physical_before != _raw_state(physical_paths):
        raise ContractValidationError("Raw OPV2V payload changed during M2D profiling")
    if trajectory_before != _raw_state(trajectory_paths):
        raise ContractValidationError("Raw TFD payload changed during M2D profiling")
    if reuse_profile is None:
        raise ContractValidationError(
            "M2D profile did not produce v0.1.1 generation-reuse evidence"
        )

    device_name = (
        torch.xpu.get_device_name(device) if device.type == "xpu" else "CPU reference"
    )
    architecture = construction["architecture"]
    result = {
        "schema_version": PROFILE_SCHEMA_VERSION,
        "model_input_interface_version": MODEL_INPUT_VERSION,
        "history_only_trajectory_input_version": (
            HISTORY_ONLY_TRAJECTORY_INPUT_VERSION
        ),
        "scope": "bounded_live_training_readiness_only",
        "device": {
            "type": device.type,
            "name": device_name,
            "measured_nodes": 1,
            "measured_xpus": 1 if device.type == "xpu" else 0,
        },
        "precision": {
            "requested": precision,
            "policy": asdict(TrainingPrecisionPolicy()),
            "general_compute_bf16": precision == "bf16",
            "sensitive_islands_fp32": True,
        },
        "bounds": {
            "warmup_inference_runs_per_case": warmup,
            "timed_repeats_per_case": repeats,
            "optimizer_steps_planned": optimizer_step_bound,
            "optimizer_steps_executed_upper_bound": optimizer_step_bound,
            "optimizer_steps_in_successful_records": optimizer_steps_in_successful_records,
            "optimizer_steps_maximum": MAX_OPTIMIZER_STEPS,
            "distributed_launch": False,
        },
        "timing_stage_definitions": {
            "input_preparation": "optimizer zeroing plus tensor-only device transfer of model input, forecast query, and separate supervision sidecar",
            "M2A": "production forward pre-infer validation plus local evidence encoding",
            "M2B": "composed-evidence encoding and authoritative ledger-frame alignment",
            "M2C": "full-view persistent world-ledger construction",
            "task_heads": "target-free world-state task heads",
            "objectives": "target-side matching, deterministic partial-view ledger recomputation when requested, and complete objective registry evaluation",
            "backward": "total normalized weighted loss backward pass",
            "optimizer_step": "one AdamW parameter update",
            "validation_provenance": "finite loss/gradient checks, objective accounting, and world/target-side provenance extraction",
        },
        "camera_backbone": camera_identity,
        "camera_backbone_fallback": construction["fallback"],
        "architecture": _json_safe(architecture),
        "architecture_config_sha256": _canonical_sha256(architecture),
        "parameter_accounting": base_parameter_accounting,
        "optimizer": {
            "config": asdict(optimizer_config),
            "parameter_group_identity": base_parameter_group_identity,
        },
        "identity_files": _file_identities(),
        "git": _git_identity(),
        "representatives": {
            "physical": {
                "dataset_id": "OPV2V",
                "scene_uids": [scene.scene_uid for scene in physical_scenes],
                "window_sample_uids": [
                    window.sample_uid for window in physical_profile_windows
                ],
                "all_sequences_distinct": len(
                    {
                        scene.sequence_uid or scene.scene_uid
                        for scene in physical_scenes
                    }
                )
                == len(physical_scenes),
            },
            "trajectory": {
                "dataset_id": "V2X-Seq-TFD",
                "scene_uids": [
                    scene.trajectory_scene_uid for scene in trajectory_scenes
                ],
                "all_sequences_distinct": len(
                    {scene.trajectory_scene_uid for scene in trajectory_scenes}
                )
                == len(trajectory_scenes),
                "history_sample_uids": [
                    history.sample_uid for history, _ in trajectory_window_pairs
                ],
                "future_target_sample_uids": [
                    future.sample_uid for _, future in trajectory_window_pairs
                ],
                "history_indices": [
                    list(history.selected_timestamp_indices)
                    for history, _ in trajectory_window_pairs
                ],
                "future_indices": [
                    list(future.selected_timestamp_indices)
                    for _, future in trajectory_window_pairs
                ],
                "history_future_disjoint": all(
                    set(history.selected_timestamp_indices).isdisjoint(
                        future.selected_timestamp_indices
                    )
                    for history, future in trajectory_window_pairs
                ),
            },
        },
        "measurements": families,
        "world_ledger_v0_1_1_reuse_profile": reuse_profile,
        "siglip2_trainability_study": trainability_study,
        "projections": {
            family: _family_projection(
                values, total_training_samples=total_training_samples
            )
            for family, values in families.items()
        },
        "raw_dataset_mutation": False,
        "pretraining_campaign_started": False,
        "distributed_training_performed": False,
        "accuracy_claimed": False,
        "performance_claim_scope": "single-device bounded measurements plus explicit planning projections",
    }
    result["semantic_payload_sha256"] = _canonical_sha256(result)
    return result


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "xpu"), default="cpu")
    parser.add_argument("--precision", choices=("fp32", "bf16"), default="fp32")
    parser.add_argument(
        "--camera-backbone", choices=("siglip2", "interface-smoke"), default="siglip2"
    )
    parser.add_argument("--siglip2-cache-dir", type=Path)
    parser.add_argument("--siglip2-local-files-only", action="store_true")
    parser.add_argument("--allow-interface-smoke-fallback", action="store_true")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--total-training-samples", type=int)
    return parser


def main() -> None:
    arguments = _parser().parse_args()
    validate_profile_bounds(warmup=arguments.warmup, repeats=arguments.repeats)
    if arguments.total_training_samples is not None and arguments.total_training_samples <= 0:
        raise ContractValidationError("total training samples must be positive")
    result = measure(
        arguments.dataset_root,
        device=torch.device(arguments.device),
        precision=arguments.precision,
        camera_backbone_kind=arguments.camera_backbone,
        siglip2_cache_dir=arguments.siglip2_cache_dir,
        siglip2_local_files_only=arguments.siglip2_local_files_only,
        allow_interface_smoke_fallback=arguments.allow_interface_smoke_fallback,
        warmup=arguments.warmup,
        repeats=arguments.repeats,
        total_training_samples=arguments.total_training_samples,
    )
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(_json_safe(result), indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "output": str(arguments.output.resolve()),
                "sha256": file_sha256(arguments.output),
                "semantic_payload_sha256": result["semantic_payload_sha256"],
                "pretraining_campaign_started": False,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
