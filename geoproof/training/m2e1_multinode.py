"""Fail-closed contract boundary for post-M2E two-node qualification.

Milestone 2E remains an immutable Model Input 1.0.2 historical result.  This
module defines a separate Model Input 1.1 systems qualification and deliberately
contains no fallback into the historical M2E runner.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Any, Mapping, Sequence
import math

from geoproof.composed_evidence.types import COMPOSED_EVIDENCE_INTERFACE_VERSION
from geoproof.contracts.serialization import canonical_json_bytes
from geoproof.exceptions import ContractValidationError
from geoproof.model_input.types import MODEL_INPUT_VERSION_V1_1_0
from geoproof.neural.types import EVIDENCE_TOKEN_INTERFACE_VERSION
from geoproof.task_heads.types import TASK_HEAD_INTERFACE_VERSION
from geoproof.training.types import OBJECTIVE_REGISTRY_VERSION, TRAINING_INTERFACE_VERSION
from geoproof.world_ledger.types import (
    WORLD_LEDGER_INTERFACE_VERSION,
    WORLD_LEDGER_SNAPSHOT_VERSION,
)


M2E1_PROFILE_VERSION = "0.2.0"
M2E1_PROFILE_ID = "geoproof-m2e1-multinode-qualification-v0.2"
M2E1_PROFILE_SCOPE = (
    "post_m2e_model_input_1_1_source_grouped_world_two_node_qualification_only"
)
M2E1_PROFILE_CANONICAL_JSON_SHA256 = (
    "269bd1df9fe79dbc7aa34da50d1813c8b97e6e76a339f3a9cfaea641e361c4bc"
)
M2E1_WORLD_SIZE = 24
M2E1_NODE_COUNT = 2
M2E1_RANKS_PER_NODE = 12
M2E1_OWNER_SEED = 8_102_031
M2E1_ACCEPTED_M2E_COMMIT = "6eb0a03587590184155bc153868e6a0b282ee973"
M2E1_CAMERA_QUALIFICATION_COMMIT = "eb5edecbfc0d0bf866650ae9d9765077c22c2a5a"

_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_M2E1_PROFILE_PATH = (
    _ROOT / "configs/training/geoproof_m2e1_multinode_qualification_v0_2.yaml"
)
_EXPECTED_SCIENTIFIC_STACK = MappingProxyType(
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
        "world_slot_capacity_M": 512,
        "hypotheses_per_entity_K_h": 3,
        "evidence_dimension_D_e": 512,
        "world_dimension_D_w": 512,
    }
)
_EXPECTED_ASSOCIATION_REVISION = MappingProxyType(
    {
        "policy_id": "authenticated-source-grouped-real-column-capacity-v1",
        "supersedes_policy": "global-real-hypothesis-column-capacity-v0.1.1",
        "forensic_job_id": (
            "8769517.aurora-pbs-0001.hostmgmt.cm.aurora.alcf.anl.gov"
        ),
        "forensic_commit_sha": "23c6288d8fb0dab9fad65a4b8dfa79c3cbd2b29c",
        "forensic_job_log_sha256": (
            "fa42d87483d9564d1a1665c0c5523da97dc72c943cd5de7bb852814f11f48340"
        ),
        "classification": (
            "global Sinkhorn hypothesis-column contention redirected compatible "
            "multi-agent evidence to false NEW births"
        ),
        "capacity_group_identity": (
            "authenticated root source_agent_uid; exact nonempty leaf-agent set "
            "fallback; one conservative unresolved group"
        ),
        "dataset_specific_branches": False,
        "world_slot_capacity_changed": False,
        "evidence_skipping_or_substitution": False,
        "cross_version_checkpoint_resume_allowed": False,
        "failed_attempt_job_ids": [
            "8768865.aurora-pbs-0001.hostmgmt.cm.aurora.alcf.anl.gov",
            "8768908.aurora-pbs-0001.hostmgmt.cm.aurora.alcf.anl.gov",
            "8768977.aurora-pbs-0001.hostmgmt.cm.aurora.alcf.anl.gov",
            "8769212.aurora-pbs-0001.hostmgmt.cm.aurora.alcf.anl.gov",
            "8769517.aurora-pbs-0001.hostmgmt.cm.aurora.alcf.anl.gov",
        ],
    }
)
_EXPECTED_COMPONENTS = (
    "v2xset_multimodal_train",
    "opv2v_multimodal_train",
    "v2v4real_lidar_train",
    "v2x_real_vc_train",
    "v2x_real_ic_train",
    "v2x_real_v2v_train",
    "v2x_real_i2i_train",
    "dair_c_lidar_train",
    "dair_c_camera_train",
    "dair_c_multimodal_train",
    "dair_i_multimodal_train",
    "dair_v_multimodal_train",
    "spd_multimodal_train",
    "tumtraf_multimodal_train",
    "tfd_cooperative_train",
    "tfd_single_infrastructure_train",
    "tfd_single_vehicle_train",
)
_EXPECTED_STAGE_ROWS = (
    ("w24_ownership_census", "ownership_census", 24, 0, 1),
    ("w24_physical_multimodal_correctness", "training_correctness", 24, 3, 1),
    ("w24_trajectory_correctness", "training_correctness", 24, 3, 1),
    ("w24_mixed_component_stability", "training_correctness", 24, 20, 1),
    ("w24_checkpoint_control", "checkpoint_control", 24, 8, 1),
    ("w24_checkpoint_split_save", "checkpoint_split_save", 24, 4, 1),
    ("w24_checkpoint_resume", "checkpoint_resume", 24, 4, 1),
    ("w12_strong_scaling_reference", "scaling_measurement", 12, 6, 2),
    ("w24_strong_scaling_measurement", "scaling_measurement", 24, 6, 1),
    ("w24_scaled_batch_measurement", "scaling_measurement", 24, 6, 2),
)


def _authorized_component_owner_seed(
    profile_owner_seed: int, *, m2fa_census_surface: bool
) -> int:
    """Return the exact owner seed authorized for this component surface."""

    if m2fa_census_surface:
        # Import lazily so the immutable M2E.1 profile remains independent of
        # its successor while the explicit M2F-A opt-in binds the successor's
        # frozen persistence-owner domain.
        from geoproof.training.m2fa import M2FA_PERSISTENCE_OWNER_SEED

        return M2FA_PERSISTENCE_OWNER_SEED
    return profile_owner_seed


@dataclass(frozen=True, slots=True)
class M2E1Stage:
    stage_id: str
    kind: str
    world_size: int
    optimizer_steps: int
    local_batch_size: int
    components: tuple[str, ...]
    warmup_steps: int = 0
    measured_steps: int = 0

    def __post_init__(self) -> None:
        if (
            not self.stage_id
            or not self.kind
            or isinstance(self.world_size, bool)
            or self.world_size <= 0
            or isinstance(self.optimizer_steps, bool)
            or self.optimizer_steps < 0
            or isinstance(self.local_batch_size, bool)
            or self.local_batch_size <= 0
            or not self.components
        ):
            raise ContractValidationError("M2E.1 stage bounds are invalid")
        if self.kind == "ownership_census":
            if self.optimizer_steps != 0 or self.warmup_steps or self.measured_steps:
                raise ContractValidationError("M2E.1 census stage must perform no update")
        elif self.optimizer_steps <= 0:
            raise ContractValidationError("M2E.1 training stage has no optimizer step")
        if self.kind == "scaling_measurement":
            if (
                self.warmup_steps <= 0
                or self.measured_steps <= 0
                or self.warmup_steps + self.measured_steps != self.optimizer_steps
            ):
                raise ContractValidationError("M2E.1 scaling windows are invalid")
        elif self.warmup_steps or self.measured_steps:
            raise ContractValidationError("Non-scaling M2E.1 stage has timing windows")
        if self.kind not in {"ownership_census", "training_correctness"} and len(
            self.components
        ) != self.optimizer_steps:
            if self.kind != "scaling_measurement":
                raise ContractValidationError("M2E.1 scheduled stage length differs")


@dataclass(frozen=True, slots=True)
class M2E1Profile:
    profile_version: str
    profile_id: str
    scope: str
    canonical_json_sha256: str
    scientific_stack: Mapping[str, object]
    stages: tuple[M2E1Stage, ...]
    owner_seed: int
    accepted_m2e: Mapping[str, object]
    camera_qualification: Mapping[str, object]
    association_revision: Mapping[str, object]
    mandatory_gate_count: int
    nonclaims: tuple[str, ...]

    @property
    def by_stage_id(self) -> Mapping[str, M2E1Stage]:
        return MappingProxyType({stage.stage_id: stage for stage in self.stages})

    def require_stage(
        self,
        stage_id: str,
        *,
        world_size: int,
        optimizer_steps: int,
        local_batch_size: int,
    ) -> M2E1Stage:
        try:
            stage = self.by_stage_id[stage_id]
        except KeyError as error:
            raise ContractValidationError(f"Unknown M2E.1 stage {stage_id!r}") from error
        if (
            stage.world_size != world_size
            or stage.optimizer_steps != optimizer_steps
            or stage.local_batch_size != local_batch_size
        ):
            raise ContractValidationError("M2E.1 stage topology or work differs")
        return stage

    def evidence_payload(self) -> dict[str, object]:
        return {
            "m2e1_profile_version": self.profile_version,
            "m2e1_profile_id": self.profile_id,
            "m2e1_profile_sha256": self.canonical_json_sha256,
            "m2e1_scope": self.scope,
            "m2e1_scientific_stack": dict(self.scientific_stack),
            "m2e1_accepted_m2e_boundary": dict(self.accepted_m2e),
            "m2e1_camera_qualification_boundary": dict(
                self.camera_qualification
            ),
            "m2e1_association_revision": dict(self.association_revision),
            "m2e1_owner_seed": self.owner_seed,
            "m2e1_mandatory_gate_count": self.mandatory_gate_count,
            "m2e1_full_pretraining_allowed": False,
            "m2f_a_allowed": False,
        }


def validate_m2e1_topology(
    rows: Sequence[Mapping[str, object]],
    *,
    expected_world_size: int = M2E1_WORLD_SIZE,
) -> dict[str, object]:
    """Validate an exact one- or two-host, twelve-ranks-per-host Aurora mapping."""

    if expected_world_size not in {M2E1_RANKS_PER_NODE, M2E1_WORLD_SIZE} or len(
        rows
    ) != expected_world_size:
        raise ContractValidationError("M2E.1 topology row count differs")
    expected_node_count = expected_world_size // M2E1_RANKS_PER_NODE
    expected_fields = {
        "runtime_version",
        "topology_policy_id",
        "backend",
        "rank",
        "world_size",
        "local_rank",
        "local_world_size",
        "hostname",
        "device_type",
        "device_index",
        "device_name",
        "device_uuid",
        "ze_flat_device_hierarchy",
        "oneapi_device_selector",
    }
    by_host: dict[str, list[Mapping[str, object]]] = {}
    ranks: list[int] = []
    for row in rows:
        if not isinstance(row, Mapping) or set(row) != expected_fields:
            raise ContractValidationError("M2E.1 topology fields differ")
        rank = _integer(row["rank"], "topology rank")
        local_rank = _integer(row["local_rank"], "topology local rank")
        hostname = row["hostname"]
        if (
            row["backend"] != "xccl"
            or row["device_type"] != "xpu"
            or row["world_size"] != expected_world_size
            or row["local_world_size"] != M2E1_RANKS_PER_NODE
            or row["device_index"] != local_rank
            or not isinstance(hostname, str)
            or not hostname
            or local_rank >= M2E1_RANKS_PER_NODE
        ):
            raise ContractValidationError("M2E.1 topology placement differs")
        ranks.append(rank)
        by_host.setdefault(hostname, []).append(row)
    if sorted(ranks) != list(range(expected_world_size)):
        raise ContractValidationError("M2E.1 global rank set differs")
    if len(by_host) != expected_node_count:
        raise ContractValidationError("M2E.1 node count differs from the stage")
    host_rows: list[dict[str, object]] = []
    all_device_uuids: list[str] = []
    for hostname in sorted(by_host):
        selected = by_host[hostname]
        local_ranks = sorted(int(row["local_rank"]) for row in selected)
        global_ranks = sorted(int(row["rank"]) for row in selected)
        uuids = [row["device_uuid"] for row in selected]
        if local_ranks != list(range(M2E1_RANKS_PER_NODE)):
            raise ContractValidationError("M2E.1 host local-rank set differs")
        if any(not isinstance(value, str) or not value for value in uuids):
            raise ContractValidationError("M2E.1 XPU UUID is absent")
        if len(set(uuids)) != len(uuids):
            raise ContractValidationError("M2E.1 host repeats an XPU UUID")
        all_device_uuids.extend(str(value) for value in uuids)
        host_rows.append(
            {
                "hostname": hostname,
                "global_ranks": global_ranks,
                "local_ranks": local_ranks,
                "device_uuids": sorted(str(value) for value in uuids),
            }
        )
    if len(set(all_device_uuids)) != expected_world_size:
        raise ContractValidationError("M2E.1 topology repeats an XPU across hosts")
    return {
        "world_size": expected_world_size,
        "node_count": expected_node_count,
        "ranks_per_node": M2E1_RANKS_PER_NODE,
        "hosts": host_rows,
    }


def nonnegative_distribution_statistics(
    values: Sequence[int], *, label: str
) -> dict[str, int | float]:
    """Return exact min/mean/max/CV evidence for a rank distribution."""

    selected = tuple(values)
    if not selected or any(
        isinstance(value, bool) or not isinstance(value, int) or value < 0
        for value in selected
    ):
        raise ContractValidationError(f"{label} distribution is invalid")
    mean = math.fsum(selected) / len(selected)
    variance = math.fsum((value - mean) ** 2 for value in selected) / len(selected)
    coefficient = 0.0 if mean == 0.0 else math.sqrt(variance) / mean
    if not all(math.isfinite(value) for value in (mean, variance, coefficient)):
        raise ContractValidationError(f"{label} distribution is not finite")
    return {
        "minimum": min(selected),
        "mean": mean,
        "maximum": max(selected),
        "coefficient_of_variation": coefficient,
        "sum": sum(selected),
        "rank_count": len(selected),
    }


def summarize_m2e1_ownership_rows(
    rows: Sequence[Mapping[str, object]],
) -> dict[str, object]:
    """Validate rank ownership rows and compute the required imbalance table."""

    if len(rows) != M2E1_WORLD_SIZE:
        raise ContractValidationError("M2E.1 ownership rank count differs")
    fields = {"rank", "streams", "states", "samples", "persistent_bytes"}
    ordered = sorted(rows, key=lambda row: int(row.get("rank", -1)))
    if [row.get("rank") for row in ordered] != list(range(M2E1_WORLD_SIZE)):
        raise ContractValidationError("M2E.1 ownership rank set differs")
    for row in ordered:
        if not isinstance(row, Mapping) or set(row) != fields:
            raise ContractValidationError("M2E.1 ownership fields differ")
        for field in fields - {"rank"}:
            _integer(row[field], f"ownership {field}")
    return {
        field: nonnegative_distribution_statistics(
            tuple(int(row[field]) for row in ordered), label=field
        )
        for field in ("streams", "states", "samples", "persistent_bytes")
    }


def _reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ContractValidationError(f"M2E.1 profile repeats {key!r}")
        result[key] = value
    return result


def _mapping(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ContractValidationError(f"{label} must be a JSON object")
    return value


def _integer(value: object, label: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ContractValidationError(f"{label} is invalid")
    return value


def _repository_file(relative: object, sha256: object, label: str) -> None:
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
    if not path.is_file() or not isinstance(sha256, str):
        raise ContractValidationError(f"{label} binding is absent")
    observed = hashlib.sha256(path.read_bytes()).hexdigest()
    if observed != sha256:
        raise ContractValidationError(f"{label} raw SHA-256 differs")


def _parse_stage(value: object) -> M2E1Stage:
    row = _mapping(value, "M2E.1 stage")
    expected = {
        "stage_id",
        "kind",
        "world_size",
        "optimizer_steps",
        "local_batch_size",
        "components",
    }
    scaling = row.get("kind") == "scaling_measurement"
    if scaling:
        expected.update({"warmup_steps", "measured_steps"})
    if set(row) != expected:
        raise ContractValidationError("M2E.1 stage fields differ")
    components = row["components"]
    if (
        not isinstance(components, list)
        or not components
        or any(not isinstance(item, str) or not item for item in components)
    ):
        raise ContractValidationError("M2E.1 stage component schedule is invalid")
    return M2E1Stage(
        stage_id=str(row["stage_id"]),
        kind=str(row["kind"]),
        world_size=_integer(row["world_size"], "stage world_size", minimum=1),
        optimizer_steps=_integer(row["optimizer_steps"], "stage optimizer_steps"),
        local_batch_size=_integer(
            row["local_batch_size"], "stage local_batch_size", minimum=1
        ),
        components=tuple(components),
        warmup_steps=_integer(row.get("warmup_steps", 0), "stage warmup_steps"),
        measured_steps=_integer(row.get("measured_steps", 0), "stage measured_steps"),
    )


def load_m2e1_profile(
    path: str | Path = DEFAULT_M2E1_PROFILE_PATH,
) -> M2E1Profile:
    source = Path(path)
    def read_payload(selected: Path, *, label: str) -> object:
        try:
            return json.loads(
                selected.read_text(encoding="utf-8"),
                object_pairs_hook=_reject_duplicates,
                parse_constant=lambda value: (_ for _ in ()).throw(
                    ContractValidationError(f"{label} contains {value}")
                ),
            )
        except ContractValidationError:
            raise
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, TypeError) as error:
            raise ContractValidationError(f"{label} is unreadable") from error

    payload = read_payload(source, label="M2E.1 profile")
    top = _mapping(payload, "M2E.1 profile")
    overlay_fields = {
        "overlay_version",
        "base_profile_repository_relative_path",
        "base_profile_raw_sha256",
        "effective_overrides",
    }
    if set(top) == overlay_fields:
        base_relative = "configs/training/geoproof_m2e1_multinode_qualification_v0_1.yaml"
        base_sha256 = (
            "8a2527e16fe1d4b623e4ff1586e201d477f6c476a953c7afcc24b4968f810275"
        )
        if (
            top["overlay_version"] != M2E1_PROFILE_VERSION
            or top["base_profile_repository_relative_path"] != base_relative
            or top["base_profile_raw_sha256"] != base_sha256
        ):
            raise ContractValidationError("M2E.1 profile overlay boundary differs")
        base_path = _ROOT / base_relative
        try:
            observed_base_sha256 = hashlib.sha256(base_path.read_bytes()).hexdigest()
        except OSError as error:
            raise ContractValidationError("M2E.1 base profile is unreadable") from error
        if observed_base_sha256 != base_sha256:
            raise ContractValidationError("M2E.1 base profile raw digest differs")
        base = _mapping(
            read_payload(base_path, label="M2E.1 base profile"),
            "M2E.1 base profile",
        )
        overrides = _mapping(top["effective_overrides"], "effective_overrides")
        if set(overrides) != {
            "profile_version",
            "profile_id",
            "scope",
            "scientific_stack",
            "association_revision",
        }:
            raise ContractValidationError("M2E.1 profile override fields differ")
        expected_override_stack = {
            "world_ledger_interface": WORLD_LEDGER_INTERFACE_VERSION,
            "world_ledger_snapshot": WORLD_LEDGER_SNAPSHOT_VERSION,
        }
        if (
            overrides["profile_version"] != M2E1_PROFILE_VERSION
            or overrides["profile_id"] != M2E1_PROFILE_ID
            or overrides["scope"] != M2E1_PROFILE_SCOPE
            or dict(_mapping(overrides["scientific_stack"], "override stack"))
            != expected_override_stack
            or dict(
                _mapping(overrides["association_revision"], "association revision")
            )
            != dict(_EXPECTED_ASSOCIATION_REVISION)
        ):
            raise ContractValidationError("M2E.1 profile override differs")
        effective = deepcopy(dict(base))
        effective["profile_version"] = M2E1_PROFILE_VERSION
        effective["profile_id"] = M2E1_PROFILE_ID
        effective["scope"] = M2E1_PROFILE_SCOPE
        effective_stack = dict(
            _mapping(effective["scientific_stack"], "base scientific stack")
        )
        effective_stack.update(expected_override_stack)
        effective["scientific_stack"] = effective_stack
        effective["association_revision"] = deepcopy(
            dict(_EXPECTED_ASSOCIATION_REVISION)
        )
        top = _mapping(effective, "effective M2E.1 profile")
    if set(top) != {
        "profile_version",
        "profile_id",
        "scope",
        "historical_boundaries",
        "scientific_stack",
        "topology",
        "sampling",
        "stages",
        "checkpoint_resume",
        "measurement",
        "acceptance",
        "nonclaims",
        "association_revision",
    }:
        raise ContractValidationError("M2E.1 profile fields differ")
    canonical_sha256 = hashlib.sha256(canonical_json_bytes(top)).hexdigest()
    if (
        top["profile_version"] != M2E1_PROFILE_VERSION
        or top["profile_id"] != M2E1_PROFILE_ID
        or top["scope"] != M2E1_PROFILE_SCOPE
        or canonical_sha256 != M2E1_PROFILE_CANONICAL_JSON_SHA256
    ):
        raise ContractValidationError("M2E.1 profile identity changed")

    boundaries = _mapping(top["historical_boundaries"], "historical_boundaries")
    if set(boundaries) != {"accepted_m2e", "post_m2e_camera_qualification"}:
        raise ContractValidationError("M2E.1 historical boundaries differ")
    accepted = _mapping(boundaries["accepted_m2e"], "accepted_m2e")
    camera = _mapping(
        boundaries["post_m2e_camera_qualification"],
        "post_m2e_camera_qualification",
    )
    if (
        accepted.get("reporting_commit_sha") != M2E1_ACCEPTED_M2E_COMMIT
        or accepted.get("manifest_outcome") != "pass"
        or accepted.get("pretraining_started") is not False
        or accepted.get("immutable_and_not_reopened") is not True
        or camera.get("validation_commit_sha") != M2E1_CAMERA_QUALIFICATION_COMMIT
        or camera.get("outcome") != "pass"
        or camera.get("checkpoint_published") is not False
        or camera.get("pretraining_started") is not False
    ):
        raise ContractValidationError("M2E.1 predecessor evidence differs")
    _repository_file(
        accepted.get("report_repository_relative_path"),
        accepted.get("report_raw_sha256"),
        "accepted M2E report",
    )
    _repository_file(
        camera.get("validation_profile_repository_relative_path"),
        camera.get("validation_profile_raw_sha256"),
        "camera validation profile",
    )
    _repository_file(
        camera.get("eligibility_profile_repository_relative_path"),
        camera.get("eligibility_profile_raw_sha256"),
        "camera eligibility profile",
    )

    stack = _mapping(top["scientific_stack"], "scientific_stack")
    if dict(stack) != dict(_EXPECTED_SCIENTIFIC_STACK):
        raise ContractValidationError("M2E.1 scientific stack differs")
    association_revision = _mapping(
        top["association_revision"], "association_revision"
    )
    if dict(association_revision) != dict(_EXPECTED_ASSOCIATION_REVISION):
        raise ContractValidationError("M2E.1 association revision differs")
    topology = _mapping(top["topology"], "topology")
    if dict(topology) != {
        "backend": "xccl",
        "device_type": "xpu",
        "aurora_nodes": M2E1_NODE_COUNT,
        "world_size": M2E1_WORLD_SIZE,
        "ranks_per_node": M2E1_RANKS_PER_NODE,
        "one_rank_per_xpu": True,
        "exact_distinct_host_count_required": M2E1_NODE_COUNT,
        "exact_local_rank_set_per_host": list(range(M2E1_RANKS_PER_NODE)),
    }:
        raise ContractValidationError("M2E.1 topology changed")
    sampling = _mapping(top["sampling"], "sampling")
    if dict(sampling) != {
        "owner_seed": M2E1_OWNER_SEED,
        "ownership_policy_id": "sha256_persistence_stream_affinity_mod_world_size_v1",
        "persistence_stream_policy_id": "geoproof-m2e-component-scoped-persistent-stream-v1",
        "last_batch_policy": "exact_denominator_aware_uneven",
        "duplicate_global_samples_allowed": False,
        "cross_rank_stream_migration_allowed": False,
        "sample_padding_or_repetition_allowed": False,
        "empty_owner_rank_supported": True,
    }:
        raise ContractValidationError("M2E.1 sampling policy changed")

    raw_stages = top["stages"]
    if not isinstance(raw_stages, list):
        raise ContractValidationError("M2E.1 stages are absent")
    stages = tuple(_parse_stage(item) for item in raw_stages)
    stage_rows = tuple(
        (
            stage.stage_id,
            stage.kind,
            stage.world_size,
            stage.optimizer_steps,
            stage.local_batch_size,
        )
        for stage in stages
    )
    if stage_rows != _EXPECTED_STAGE_ROWS or len({row[0] for row in stage_rows}) != len(
        stage_rows
    ):
        raise ContractValidationError("M2E.1 ordered stages changed")
    if stages[0].components != _EXPECTED_COMPONENTS:
        raise ContractValidationError("M2E.1 census component surface differs")
    production_component_set = set(_EXPECTED_COMPONENTS)
    if any(set(stage.components) - production_component_set for stage in stages):
        raise ContractValidationError("M2E.1 stage names a non-production component")
    for stage in stages:
        if stage.kind == "training_correctness" and len(stage.components) not in {
            1,
            stage.optimizer_steps,
        }:
            raise ContractValidationError("M2E.1 training schedule length differs")

    checkpoint = _mapping(top["checkpoint_resume"], "checkpoint_resume")
    if dict(checkpoint) != {
        "checkpoint_at_completed_global_step": 4,
        "control_total_optimizer_steps": 8,
        "same_world_size_required": True,
        "same_rank_required": True,
        "different_world_size_resume_allowed": False,
        "source_and_target_world_size": 24,
        "fresh_process_resume_required": True,
        "immutable_manifest_published_last": True,
        "independent_reopen_required": True,
    }:
        raise ContractValidationError("M2E.1 checkpoint/resume policy changed")
    measurement = _mapping(top["measurement"], "measurement")
    if (
        measurement.get("logical_collective_bytes_are_not_wire_bytes") is not True
        or not isinstance(measurement.get("required_timing_surfaces"), list)
        or len(measurement["required_timing_surfaces"]) != 9
        or not isinstance(measurement.get("required_memory_surfaces"), list)
        or len(measurement["required_memory_surfaces"]) != 9
        or measurement.get("ownership_statistics")
        != ["minimum", "mean", "maximum", "coefficient_of_variation"]
    ):
        raise ContractValidationError("M2E.1 measurement contract changed")
    acceptance = _mapping(top["acceptance"], "acceptance")
    if dict(acceptance) != {
        "mandatory_gate_count": 20,
        "all_mandatory_gates_must_pass": True,
        "architecture_mutation_allowed": False,
        "raw_dataset_mutation_allowed": False,
        "full_pretraining_allowed": False,
        "m2f_a_allowed_before_pass": False,
        "failed_attempts_preserved": True,
    }:
        raise ContractValidationError("M2E.1 acceptance gate changed")
    nonclaims = top["nonclaims"]
    if (
        not isinstance(nonclaims, list)
        or len(nonclaims) != 6
        or any(not isinstance(item, str) or not item for item in nonclaims)
    ):
        raise ContractValidationError("M2E.1 nonclaims changed")
    return M2E1Profile(
        profile_version=M2E1_PROFILE_VERSION,
        profile_id=M2E1_PROFILE_ID,
        scope=M2E1_PROFILE_SCOPE,
        canonical_json_sha256=canonical_sha256,
        scientific_stack=MappingProxyType(dict(stack)),
        stages=stages,
        owner_seed=M2E1_OWNER_SEED,
        accepted_m2e=MappingProxyType(dict(accepted)),
        camera_qualification=MappingProxyType(dict(camera)),
        association_revision=MappingProxyType(dict(association_revision)),
        mandatory_gate_count=20,
        nonclaims=tuple(nonclaims),
    )


def _strong_scaling_virtual_owner_catalog_plan(
    virtual_catalogs: Sequence[object], *, optimizer_steps: int
) -> tuple[object, tuple[object, ...], Mapping[str, object], tuple[int, ...]]:
    """Fold fixed W24 owner lanes without padding or stream migration.

    The frozen owner hash legitimately leaves some W24 ranks empty.  A W12
    strong-scaling rank owns the union of virtual lanes ``r`` and ``r+12``;
    each lane therefore contributes either one sample per step or no sample.
    The returned flat references remain grouped by logical step and the step
    counts preserve those empty lanes explicitly for the runtime selector.
    """

    catalogs = tuple(virtual_catalogs)
    if not catalogs:
        raise ContractValidationError(
            "M2E.1 strong-scaling virtual-owner catalogs are absent"
        )
    if isinstance(optimizer_steps, bool) or optimizer_steps <= 0:
        raise ContractValidationError(
            "M2E.1 strong-scaling optimizer-step count differs"
        )
    reference_inventory = catalogs[0].collision_inventory
    for catalog in catalogs:
        refs = tuple(catalog.local_refs)
        if (
            len(refs) not in {0, optimizer_steps}
            or catalog.collision_inventory != reference_inventory
            or set(catalog.local_rows)
            != {reference.sample_uid for reference in refs}
        ):
            raise ContractValidationError(
                "M2E.1 strong-scaling virtual-owner catalog differs"
            )

    step_rows: list[tuple[object, ...]] = []
    for step_index in range(optimizer_steps):
        step_rows.append(
            tuple(
                catalog.local_refs[step_index]
                for catalog in catalogs
                if catalog.local_refs
            )
        )
    flat_refs = tuple(reference for rows in step_rows for reference in rows)
    sample_uids = tuple(reference.sample_uid for reference in flat_refs)
    if len(sample_uids) != len(set(sample_uids)):
        raise ContractValidationError(
            "M2E.1 strong-scaling virtual-owner samples are duplicated"
        )
    native_rows = {
        reference.sample_uid: catalog.local_rows[reference.sample_uid]
        for catalog in catalogs
        for reference in catalog.local_refs
    }
    if set(native_rows) != set(sample_uids):
        raise ContractValidationError(
            "M2E.1 strong-scaling virtual-owner row closure differs"
        )
    return (
        catalogs[0],
        flat_refs,
        MappingProxyType(native_rows),
        tuple(len(rows) for rows in step_rows),
    )


def _sequential_microbatch_catalog_plan(
    catalog: object,
    *,
    optimizer_steps: int,
    local_batch_size: int,
) -> tuple[
    tuple[object, ...],
    Mapping[str, object],
    tuple[tuple[int, ...], ...],
]:
    """Split each scaled owner lane into chronological singleton microbatches.

    Some fixed W24 owners legitimately own fewer rows than the nominal B2
    capacity.  Every selected row is retained exactly once by spreading the
    chronological owner-local prefix across the requested optimizer steps and
    representing each available B2 slot as a singleton microbatch.  Empty and
    partially populated owner slots stay explicit; no row is padded, repeated,
    dropped, or migrated.
    """

    if (
        isinstance(optimizer_steps, bool)
        or not isinstance(optimizer_steps, int)
        or optimizer_steps <= 0
        or isinstance(local_batch_size, bool)
        or not isinstance(local_batch_size, int)
        or local_batch_size <= 0
    ):
        raise ContractValidationError(
            "M2E.1 sequential-microbatch plan bounds differ"
        )
    if local_batch_size != 2:
        raise ContractValidationError(
            "M2E.1 scaled sequential microbatch plan requires local batch two"
        )
    references = tuple(catalog.local_refs)
    sample_uids = tuple(reference.sample_uid for reference in references)
    local_rows = catalog.local_rows
    if (
        len(sample_uids) != len(set(sample_uids))
        or set(local_rows) != set(sample_uids)
    ):
        raise ContractValidationError(
            "M2E.1 sequential-microbatch candidate catalog closure differs"
        )
    required = optimizer_steps * local_batch_size
    if len(references) > required:
        raise ContractValidationError(
            "M2E.1 scaled owner lane exceeds the bounded doubled workload"
        )
    previous_index_by_stream: dict[object, int] = {}
    for reference in references:
        stream = reference.persistence_stream_key
        chronological_index = int(reference.chronological_index)
        previous_index = previous_index_by_stream.get(stream)
        if previous_index is not None and chronological_index <= previous_index:
            raise ContractValidationError(
                "M2E.1 sequential-microbatch candidate chronology differs"
            )
        previous_index_by_stream[stream] = chronological_index
    base_count, leading_remainder = divmod(len(references), optimizer_steps)
    if base_count > local_batch_size or (
        base_count == local_batch_size and leading_remainder
    ):
        raise ContractValidationError(
            "M2E.1 scaled owner lane slot accounting differs"
        )
    step_counts = tuple(
        base_count + (1 if step_index < leading_remainder else 0)
        for step_index in range(optimizer_steps)
    )
    if sum(step_counts) != len(references) or any(
        count < 0 or count > local_batch_size for count in step_counts
    ):
        raise ContractValidationError(
            "M2E.1 scaled owner lane distribution differs"
    )
    microbatch_counts = tuple(
        tuple(
            1 if slot_index < step_count else 0
            for slot_index in range(local_batch_size)
        )
        for step_count in step_counts
    )
    return (
        references,
        MappingProxyType(dict(local_rows)),
        microbatch_counts,
    )


def prepare_m2e1_training_component(
    component_id: str,
    *,
    dataset_root: str | Path,
    reference_root: str | Path,
    rank: int,
    world_size: int,
    required_local_samples: int,
    local_batch_size: int,
    owner_seed: int,
    stage_id: str,
    stage_optimizer_steps: int,
    mixture_path: str | Path | None = None,
    allow_uneven_owner_partition: bool = True,
    allow_census_component_surface_for_m2fa: bool = False,
    m2fa_sequential_microbatch_optimizer_steps: int | None = None,
    catalog_selection_horizon_local_samples: int | None = None,
    profile_path: str | Path = DEFAULT_M2E1_PROFILE_PATH,
) -> object:
    """Prepare one owner-local Model Input 1.1 M2E.1 component.

    Physical ownership and chronology are selected on the historical 1.0.2
    sample surface, then re-materialized through the authenticated camera
    eligibility policy. Empty owner ranks remain explicit instead of padding or
    migrating a sample. Trajectory roots already use the active interface.
    """

    from geoproof.model_input.types import MODEL_INPUT_VERSION_V1_0_2
    from geoproof.task_heads.types import BatchRootType
    from geoproof.training.distributed_sampling import stable_owner_rank
    from geoproof.training.persistence_stream import PersistenceStreamKey
    from geoproof.training.camera_eligibility import (
        camera_training_component_policy,
        load_camera_training_eligibility_policy,
        materialize_camera_training_windows,
    )
    from geoproof.training.production_catalog import (
        DEFAULT_MIXTURE_PATH,
        PRODUCTION_COMPONENT_BINDINGS,
        PreparedProductionCatalog,
        prepare_owned_training_component,
    )

    m2fa_scaling_overlay = m2fa_sequential_microbatch_optimizer_steps is not None
    if m2fa_scaling_overlay and (
        isinstance(m2fa_sequential_microbatch_optimizer_steps, bool)
        or not isinstance(m2fa_sequential_microbatch_optimizer_steps, int)
        or m2fa_sequential_microbatch_optimizer_steps <= 0
        or local_batch_size != 2
        or required_local_samples
        != m2fa_sequential_microbatch_optimizer_steps * local_batch_size
        or allow_census_component_surface_for_m2fa is not True
    ):
        raise ContractValidationError(
            "M2F-A sequential-microbatch scaling overlay bounds differ"
        )
    profile = load_m2e1_profile(profile_path)
    stage = profile.require_stage(
        stage_id,
        world_size=world_size,
        optimizer_steps=stage_optimizer_steps,
        # The immutable M2F-A source surface is the W24-B1 census.  A bounded
        # systems qualification may overlay ordered B2 execution while each
        # physical model call remains an authenticated singleton microbatch.
        local_batch_size=1 if m2fa_scaling_overlay else local_batch_size,
    )
    m2fa_census_surface = (
        allow_census_component_surface_for_m2fa is True
        and stage.stage_id == "w24_ownership_census"
        and stage.kind == "ownership_census"
        and stage.optimizer_steps == 0
        and stage.world_size == M2E1_WORLD_SIZE
        and stage.local_batch_size == 1
    )
    if component_id not in stage.components or (
        stage.kind == "ownership_census" and not m2fa_census_surface
    ):
        raise ContractValidationError(
            "M2E.1 training component is outside the selected training stage"
        )
    if allow_census_component_surface_for_m2fa is not m2fa_census_surface:
        raise ContractValidationError(
            "M2F-A census component-surface authorization is not exact"
        )
    authorized_owner_seed = _authorized_component_owner_seed(
        profile.owner_seed,
        m2fa_census_surface=m2fa_census_surface,
    )
    if owner_seed != authorized_owner_seed or allow_uneven_owner_partition is not True:
        raise ContractValidationError(
            "M2E.1 requires exact uneven owner-local sampling without migration"
        )
    policy = load_camera_training_eligibility_policy()
    component = camera_training_component_policy(component_id)
    if not component.component_training_eligible:
        raise ContractValidationError(
            f"Component {component_id!r} is excluded from camera training"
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
        raise ContractValidationError(f"Unknown production component {component_id!r}")
    selected_mixture = DEFAULT_MIXTURE_PATH if mixture_path is None else mixture_path
    common = {
        "dataset_root": dataset_root,
        "reference_root": reference_root,
        "rank": rank,
        "world_size": world_size,
        "required_local_samples": required_local_samples,
        "local_batch_size": local_batch_size,
        "owner_seed": owner_seed,
        "mixture_path": selected_mixture,
        "allow_uneven_owner_partition": True,
        "selection_horizon_local_samples": (
            catalog_selection_horizon_local_samples
        ),
    }
    strong_scaling_stage_ids = {
        "w12_strong_scaling_reference",
        "w24_strong_scaling_measurement",
    }
    scaling_virtual_rank_ids: tuple[int, ...] | None = None
    scaling_step_local_counts: tuple[int, ...] | None = None
    sequential_microbatch_step_counts: tuple[tuple[int, ...], ...] | None = None
    materialization_evidence: dict[str, object]
    if binding.root_type is BatchRootType.TRAJECTORY_NATIVE:
        prepared = prepare_owned_training_component(component_id, **common)
        if m2fa_scaling_overlay:
            assert m2fa_sequential_microbatch_optimizer_steps is not None
            (
                refs,
                rows,
                sequential_microbatch_step_counts,
            ) = _sequential_microbatch_catalog_plan(
                prepared,
                optimizer_steps=m2fa_sequential_microbatch_optimizer_steps,
                local_batch_size=local_batch_size,
            )
        else:
            refs = prepared.local_refs
            rows = prepared.local_rows
        source_interface = MODEL_INPUT_VERSION_V1_1_0
        materialization_evidence = {
            "camera_training_included_observation_count": 0,
            "camera_training_excluded_observation_count": 0,
            "camera_training_included_observation_ids": [],
            "camera_training_excluded_observation_ids": [],
            "camera_training_excluded_derived_observation_count": 0,
            "camera_training_excluded_derived_observation_ids": [],
            "camera_training_decisions": [],
            "camera_training_decisions_canonical_sha256": hashlib.sha256(
                canonical_json_bytes([])
            ).hexdigest(),
        }
    else:
        if stage.stage_id in strong_scaling_stage_ids:
            # Strong scaling must compare the same global samples, not two
            # independently selected owner-local prefixes.  Select one lane
            # for each logical W24 owner and fold ranks r and r+12 onto W12
            # rank r.  Modulo ownership makes both lanes genuinely owned by
            # that W12 rank; no stream is migrated or padded.
            if component_id != "opv2v_multimodal_train" or world_size not in {
                M2E1_RANKS_PER_NODE,
                M2E1_WORLD_SIZE,
            }:
                raise ContractValidationError(
                    "M2E.1 strong-scaling virtual-owner plan differs"
                )
            scaling_virtual_rank_ids = tuple(
                range(rank, M2E1_WORLD_SIZE, world_size)
            )
            virtual_catalogs = tuple(
                prepare_owned_training_component(
                    component_id,
                    dataset_root=dataset_root,
                    reference_root=reference_root,
                    rank=virtual_rank,
                    world_size=M2E1_WORLD_SIZE,
                    required_local_samples=stage.optimizer_steps,
                    local_batch_size=1,
                    owner_seed=owner_seed,
                    mixture_path=selected_mixture,
                    allow_uneven_owner_partition=True,
                    _physical_interface_version=MODEL_INPUT_VERSION_V1_0_2,
                )
                for virtual_rank in scaling_virtual_rank_ids
            )
            (
                prepared,
                native_refs,
                native_rows,
                scaling_step_local_counts,
            ) = _strong_scaling_virtual_owner_catalog_plan(
                virtual_catalogs, optimizer_steps=stage.optimizer_steps
            )
            if (
                len(native_refs) > required_local_samples
                or any(count > local_batch_size for count in scaling_step_local_counts)
            ):
                raise ContractValidationError(
                    "M2E.1 strong-scaling sample lane accounting differs"
                )
        else:
            prepared = prepare_owned_training_component(
                component_id,
                _physical_interface_version=MODEL_INPUT_VERSION_V1_0_2,
                **common,
            )
            native_refs = prepared.local_refs
            native_rows = prepared.local_rows
            if (
                stage.stage_id == "w24_scaled_batch_measurement"
                or m2fa_scaling_overlay
            ):
                sequential_optimizer_steps = (
                    m2fa_sequential_microbatch_optimizer_steps
                    if m2fa_scaling_overlay
                    else stage.optimizer_steps
                )
                if sequential_optimizer_steps is None:
                    raise ContractValidationError(
                        "M2F-A sequential-microbatch scaling steps are absent"
                    )
                (
                    native_refs,
                    native_rows,
                    sequential_microbatch_step_counts,
                ) = _sequential_microbatch_catalog_plan(
                    prepared,
                    optimizer_steps=sequential_optimizer_steps,
                    local_batch_size=local_batch_size,
                )
                if len(native_refs) > required_local_samples:
                    raise ContractValidationError(
                        "M2E.1 scaled-batch sequential accounting differs"
                    )
        source_windows = tuple(
            native_rows[reference.sample_uid]
            for reference in native_refs
        )
        if source_windows:
            materialized = materialize_camera_training_windows(
                component_id, source_windows
            )
            if len(materialized.windows) != len(native_refs):
                raise ContractValidationError(
                    "M2E.1 camera materialization changed the row count"
                )
            refs = tuple(
                replace(reference, sample_uid=window.sample_uid)
                for reference, window in zip(
                    native_refs, materialized.windows, strict=True
                )
            )
            rows = MappingProxyType(
                {window.sample_uid: window for window in materialized.windows}
            )
            if len(rows) != len(materialized.windows):
                raise ContractValidationError(
                    "M2E.1 materialized sample identities are duplicated"
                )
            materialization_evidence = materialized.evidence_payload()
        else:
            refs = ()
            rows = MappingProxyType({})
            materialization_evidence = {
                "camera_training_included_observation_count": 0,
                "camera_training_excluded_observation_count": 0,
                "camera_training_included_observation_ids": [],
                "camera_training_excluded_observation_ids": [],
                "camera_training_excluded_derived_observation_count": 0,
                "camera_training_excluded_derived_observation_ids": [],
                "camera_training_decisions": [],
                "camera_training_decisions_canonical_sha256": hashlib.sha256(
                    canonical_json_bytes([])
                ).hexdigest(),
            }
        source_interface = MODEL_INPUT_VERSION_V1_0_2

    preparation = dict(prepared.preparation)
    if scaling_step_local_counts is not None:
        step_sample_uids: list[list[str]] = []
        reference_offset = 0
        for count in scaling_step_local_counts:
            selected = refs[reference_offset : reference_offset + count]
            step_sample_uids.append([reference.sample_uid for reference in selected])
            reference_offset += count
        if reference_offset != len(refs):
            raise ContractValidationError(
                "M2E.1 materialized rank-local step plan differs"
            )
        step_plan_policy_id = (
            "fixed_w24_virtual_owner_lanes_folded_modulo_world_size_v1"
            if scaling_virtual_rank_ids is not None
            else None
        )
        if step_plan_policy_id is None:
            raise ContractValidationError(
                "M2E.1 rank-local step-plan policy is absent"
            )
        preparation.update(
            {
                "rank_local_step_plan_policy_id": step_plan_policy_id,
                "rank_local_step_stream_uniqueness_enforced": True,
                "rank_local_step_local_sample_counts": list(
                    scaling_step_local_counts
                ),
                "rank_local_step_sample_uids": step_sample_uids,
                "rank_local_step_sample_uids_canonical_sha256": hashlib.sha256(
                    canonical_json_bytes(step_sample_uids)
                ).hexdigest(),
                "cross_world_stream_migration_performed": False,
                "sample_padding_performed": False,
            }
        )

    if sequential_microbatch_step_counts is not None:
        microbatch_sample_uids: list[list[list[str]]] = []
        step_sample_uids: list[list[str]] = []
        reference_offset = 0
        for counts in sequential_microbatch_step_counts:
            microbatch_rows: list[list[str]] = []
            for count in counts:
                selected = refs[reference_offset : reference_offset + count]
                microbatch_rows.append(
                    [reference.sample_uid for reference in selected]
                )
                reference_offset += count
            microbatch_sample_uids.append(microbatch_rows)
            step_sample_uids.append(
                [uid for row in microbatch_rows for uid in row]
            )
        if reference_offset != len(refs):
            raise ContractValidationError(
                "M2E.1 materialized sequential microbatch plan differs"
            )
        preparation.update(
            {
                "rank_local_step_plan_policy_id": (
                    "owner_affine_chronological_sequential_microbatch_accumulation_v1"
                ),
                "rank_local_microbatch_size": 1,
                "rank_local_microbatches_per_optimizer_step": local_batch_size,
                "rank_local_optimizer_step_sample_capacity": local_batch_size,
                "rank_local_microbatch_stream_uniqueness_enforced": True,
                "rank_local_partial_owner_slots_explicit": True,
                "rank_local_optimizer_step_stream_reuse_allowed_only_across_ordered_microbatches": True,
                "rank_local_sequential_microbatch_sample_uids": (
                    microbatch_sample_uids
                ),
                "rank_local_sequential_microbatch_sample_uids_canonical_sha256": (
                    hashlib.sha256(
                        canonical_json_bytes(microbatch_sample_uids)
                    ).hexdigest()
                ),
                "rank_local_step_local_sample_counts": [
                    sum(counts) for counts in sequential_microbatch_step_counts
                ],
                "rank_local_step_sample_uids": step_sample_uids,
                "rank_local_step_sample_uids_canonical_sha256": hashlib.sha256(
                    canonical_json_bytes(step_sample_uids)
                ).hexdigest(),
                "gradient_accumulation_semantics": (
                    "objective_numerator_denominator_merge_before_one_ddp_reduction_v1"
                ),
                "persistence_transition_semantics": (
                    "detached_world_state_advanced_between_ordered_microbatches_v1"
                ),
                "cross_world_stream_migration_performed": False,
                "sample_padding_performed": False,
                "sample_repetition_performed": False,
                "sample_drop_performed": False,
            }
        )

    if scaling_virtual_rank_ids is not None:
        if scaling_step_local_counts is None:
            raise ContractValidationError(
                "M2E.1 strong-scaling step ownership plan is absent"
            )
        inventory = prepared.collision_inventory
        actual_owner_uids = tuple(
            uid
            for uid in inventory.native_sequence_uids
            if stable_owner_rank(
                PersistenceStreamKey(
                    dataset_id=inventory.dataset_id,
                    product_id=inventory.product_id,
                    split=inventory.split,
                    native_sequence_uid=uid,
                    training_component_id=inventory.component_id,
                    observation_profile_id=inventory.observation_profile_id,
                ),
                world_size=world_size,
                owner_seed=owner_seed,
            )
            == rank
        )
        preparation.update(
            {
                "rank": rank,
                "world_size": world_size,
                "requested_local_sample_cap": required_local_samples,
                "local_batch_size": local_batch_size,
                "local_selected_sample_count": len(refs),
                "local_selected_distinct_native_sequence_count": len(
                    {item.sequence_key for item in refs}
                ),
                "local_selected_distinct_persistence_stream_count": len(
                    {item.persistence_stream_key for item in refs}
                ),
                "owner_train_native_sequence_count": len(actual_owner_uids),
                "owner_train_native_row_count": sum(
                    int(item.preparation["owner_train_native_row_count"])
                    for item in virtual_catalogs
                ),
                "owner_train_native_sequence_uid_canonical_sha256": hashlib.sha256(
                    canonical_json_bytes(list(actual_owner_uids))
                ).hexdigest(),
                "owner_partition_empty": not refs,
                "owner_partition_underfilled": len(refs) < required_local_samples,
                "selection_scheme": (
                    "fixed_w24_virtual_owner_lanes_folded_modulo_world_size_v1"
                ),
                "selected_reset_candidate_count": sum(
                    int(item.preparation["selected_reset_candidate_count"])
                    for item in virtual_catalogs
                ),
                "selected_continue_candidate_count": sum(
                    int(item.preparation["selected_continue_candidate_count"])
                    for item in virtual_catalogs
                ),
                "selected_real_history_at_least_two_count": sum(
                    int(
                        item.preparation[
                            "selected_real_history_at_least_two_count"
                        ]
                    )
                    for item in virtual_catalogs
                ),
                "strong_scaling_sample_selection_policy_id": (
                    "fixed_w24_virtual_owner_lanes_folded_modulo_world_size_v1"
                ),
                "strong_scaling_virtual_world_size": M2E1_WORLD_SIZE,
                "strong_scaling_virtual_rank_ids": list(
                    scaling_virtual_rank_ids
                ),
                "strong_scaling_virtual_lane_sample_counts": [
                    len(item.local_refs) for item in virtual_catalogs
                ],
                "strong_scaling_step_local_sample_counts": list(
                    scaling_step_local_counts
                ),
                "strong_scaling_step_sample_uids": step_sample_uids,
                "strong_scaling_step_sample_uids_canonical_sha256": (
                    hashlib.sha256(canonical_json_bytes(step_sample_uids)).hexdigest()
                ),
                "virtual_lane_preparation_sha256": [
                    hashlib.sha256(
                        canonical_json_bytes(dict(item.preparation))
                    ).hexdigest()
                    for item in virtual_catalogs
                ],
            }
        )
    elif sequential_microbatch_step_counts is not None:
        expected_sequential_optimizer_steps = (
            m2fa_sequential_microbatch_optimizer_steps
            if m2fa_scaling_overlay
            else stage.optimizer_steps
        )
        if (
            expected_sequential_optimizer_steps is None
            or len(sequential_microbatch_step_counts)
            != expected_sequential_optimizer_steps
        ):
            raise ContractValidationError(
                "M2E.1 scaled-batch sequential step plan is absent"
            )
        distinct_stream_count = len(
            {item.persistence_stream_key for item in refs}
        )
        real_history_count = sum(
            sum(scene is not None for scene in getattr(row, "scenes", ())) >= 2
            for row in rows.values()
        )
        preparation.update(
            {
                "local_selected_sample_count": len(refs),
                "local_selected_distinct_native_sequence_count": len(
                    {item.sequence_key for item in refs}
                ),
                "local_selected_distinct_persistence_stream_count": (
                    distinct_stream_count
                ),
                "owner_partition_empty": not refs,
                "owner_partition_underfilled": len(refs) < required_local_samples,
                "selection_scheme": (
                    "owner_affine_chronological_sequential_microbatch_accumulation_v1"
                ),
                "selected_reset_candidate_count": distinct_stream_count,
                "selected_continue_candidate_count": (
                    len(refs) - distinct_stream_count
                ),
                "selected_real_history_at_least_two_count": real_history_count,
                "scaled_batch_candidate_sample_count": len(refs),
                "scaled_batch_scheduled_sample_count": len(refs),
                "scaled_batch_unscheduled_sample_count": 0,
                "scaled_batch_unscheduled_source_sample_uids": [],
                "scaled_batch_unscheduled_source_sample_uids_canonical_sha256": (
                    hashlib.sha256(canonical_json_bytes([])).hexdigest()
                ),
                "scaled_batch_underfill_reason": (
                    "explicit_empty_fixed_owner_lane" if not refs else None
                ),
            }
        )
    source_objectives = tuple(
        str(item) for item in preparation.get("enabled_objectives", ())
    )
    disabled = set(component.disabled_objectives)
    preparation.update(materialization_evidence)
    preparation.update(profile.evidence_payload())
    preparation.update(
        {
            "materialization_purpose": "m2e1_multinode_qualification",
            "training_eligible": True,
            "source_sample_identity_interface_version": source_interface,
            "sample_identity_interface_version": MODEL_INPUT_VERSION_V1_1_0,
            "camera_training_eligibility_policy_id": policy.policy_id,
            "camera_training_eligibility_policy_sha256": (
                policy.canonical_json_sha256
            ),
            "camera_training_preprocessing_policy_id": (
                policy.preprocessing_policy_id
            ),
            "camera_training_component_action": component.camera_action,
            "camera_training_component_reason": component.reason,
            "camera_training_required_lidar": component.required_lidar_for_training,
            "camera_training_disabled_objectives": list(
                component.disabled_objectives
            ),
            "source_mixture_enabled_objectives": list(source_objectives),
            "enabled_objectives": [
                objective for objective in source_objectives if objective not in disabled
            ],
            "m2e1_selected_stage": {
                "stage_id": stage.stage_id,
                "kind": stage.kind,
                "world_size": stage.world_size,
                "optimizer_steps": stage.optimizer_steps,
                "local_batch_size": stage.local_batch_size,
            },
            "m2fa_scaling_overlay": (
                {
                    "policy_id": (
                        "m2fa_census_surface_ordered_b2_systems_qualification_v1"
                    ),
                    "source_profile_local_batch_size": stage.local_batch_size,
                    "runtime_local_batch_size": local_batch_size,
                    "optimizer_steps": m2fa_sequential_microbatch_optimizer_steps,
                    "model_call_microbatch_size": 1,
                    "full_training_authorized": False,
                }
                if m2fa_scaling_overlay
                else None
            ),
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


def build_m2e1_cooperative_batch(
    prepared: object,
    *,
    dataset_roots: Mapping[object, Path],
    sample_uids: Sequence[str],
    profile_path: str | Path = DEFAULT_M2E1_PROFILE_PATH,
) -> object:
    """Build a non-empty physical batch bound to the M2E.1 profile."""

    from geoproof.model_input import build_cooperative_batch, validate_batch
    from geoproof.task_heads.types import BatchRootType
    from geoproof.training.camera_eligibility import (
        camera_training_model_input_config,
        load_camera_training_eligibility_policy,
    )

    profile = load_m2e1_profile(profile_path)
    policy = load_camera_training_eligibility_policy()
    preparation = dict(prepared.preparation)
    stage = preparation.get("m2e1_selected_stage")
    if not isinstance(stage, Mapping):
        raise ContractValidationError("Prepared catalog has no M2E.1 stage binding")
    profile.require_stage(
        str(stage.get("stage_id")),
        world_size=_integer(stage.get("world_size"), "stage world size", minimum=1),
        optimizer_steps=_integer(stage.get("optimizer_steps"), "stage steps"),
        local_batch_size=_integer(
            stage.get("local_batch_size"), "stage batch size", minimum=1
        ),
    )
    if (
        set(stage)
        != {
            "stage_id",
            "kind",
            "world_size",
            "optimizer_steps",
            "local_batch_size",
        }
        or prepared.root_type is not BatchRootType.COOPERATIVE_PHYSICAL
        or preparation.get("materialization_purpose")
        != "m2e1_multinode_qualification"
        or preparation.get("training_eligible") is not True
        or preparation.get("m2e1_profile_sha256")
        != profile.canonical_json_sha256
        or preparation.get("camera_training_eligibility_policy_id")
        != policy.policy_id
        or preparation.get("camera_training_eligibility_policy_sha256")
        != policy.canonical_json_sha256
    ):
        raise ContractValidationError(
            "Prepared catalog is not bound to the M2E.1 camera policy"
        )
    selected = tuple(sample_uids)
    if not selected or len(selected) != len(set(selected)):
        raise ContractValidationError("M2E.1 physical batch identities are invalid")
    try:
        windows = tuple(prepared.local_rows[uid] for uid in selected)
    except KeyError as error:
        raise ContractValidationError(
            "M2E.1 physical batch requested a foreign row"
        ) from error
    batch = build_cooperative_batch(
        windows,
        dataset_roots=dataset_roots,
        config=camera_training_model_input_config(),
    )
    validate_batch(batch)
    if batch.identity.interface_version != MODEL_INPUT_VERSION_V1_1_0:
        raise ContractValidationError("M2E.1 physical batch is not Model Input 1.1")
    return batch


__all__ = [
    "DEFAULT_M2E1_PROFILE_PATH",
    "M2E1_ACCEPTED_M2E_COMMIT",
    "M2E1_CAMERA_QUALIFICATION_COMMIT",
    "M2E1_NODE_COUNT",
    "M2E1_OWNER_SEED",
    "M2E1_PROFILE_CANONICAL_JSON_SHA256",
    "M2E1_PROFILE_ID",
    "M2E1_PROFILE_SCOPE",
    "M2E1_PROFILE_VERSION",
    "M2E1_RANKS_PER_NODE",
    "M2E1_WORLD_SIZE",
    "M2E1Profile",
    "M2E1Stage",
    "build_m2e1_cooperative_batch",
    "load_m2e1_profile",
    "nonnegative_distribution_statistics",
    "prepare_m2e1_training_component",
    "summarize_m2e1_ownership_rows",
    "validate_m2e1_topology",
]
