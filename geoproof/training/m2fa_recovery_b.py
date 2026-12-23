"""Owner-bound Recovery-B validation contract from authenticated step 200."""

from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

from geoproof.contracts.serialization import canonical_json_bytes, file_sha256
from geoproof.exceptions import ContractValidationError
from geoproof.training.m2fa import M2FAPilotA
from geoproof.training.m2fa_pilot_b import (
    M2FAPilotBProfile,
    load_m2fa_pilot_b_profile,
)
from geoproof.world_ledger.recovery import (
    CAPACITY_POLICY_CONTINUATION_ID,
    CapacityPolicyMigrationEvidence,
    authenticate_capacity_policy_continuation,
)
from geoproof.world_ledger.types import WorldLedgerConfig


_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_M2FA_RECOVERY_B_PROFILE_PATH = (
    _ROOT / "configs/training/geoproof_m2fa_pilot_b_recovery_b_v0_4.yaml"
)
M2FA_RECOVERY_B_CHECKPOINT_CONFIG_PATH = (
    _ROOT
    / "configs/training/geoproof_m2fa_pilot_b_recovery_b_distributed_checkpoint_v0_2.yaml"
)
M2FA_RECOVERY_B_SOURCE_PROFILE_PATH = (
    _ROOT / "configs/training/geoproof_m2fa_pilot_b_recovery_b_v0_2.yaml"
)
M2FA_RECOVERY_B_SOURCE_CHECKPOINT_CONFIG_PATH = (
    _ROOT
    / "configs/training/geoproof_m2fa_pilot_b_recovery_b_distributed_checkpoint_v0_1.yaml"
)
M2FA_RECOVERY_B_SOURCE_COMMIT_SHA = "fdf6778f271919a71a788b28b5afcf3af823e845"
M2FA_RECOVERY_B_SOURCE_TREE_SHA = "1d9c23646611e3fa36938fe52e7de1d98323442d"
M2FA_RECOVERY_B_SOURCE_PARENT_SHA = "16e500d94495bf7591b1d5893cfcf42b8eb6cc28"
M2FA_RECOVERY_B_SOURCE_RUN_ID = (
    "m2fa-pilot-b-recovery-b-hypothesis-fix-48h-w24-b1-n1000-fdf6778"
)
M2FA_RECOVERY_B_SOURCE_CHECKPOINT_ID = "step-000200-attempt-8794977"
M2FA_RECOVERY_B_SOURCE_MANIFEST_RELATIVE_PATH = (
    "manifests/step-000200-attempt-8794977.json"
)
M2FA_RECOVERY_B_SOURCE_MANIFEST_SHA256 = (
    "0e6908208224b11c5315dc37cd4f763a51d79ac7d8f7c45d32d5e21c44a5a8fe"
)
M2FA_RECOVERY_B_SOURCE_FROZEN_IDENTITY_SHA256 = (
    "f2e159e5eefd4eb4e2f1cbe073116fc4a9f0b46c448fb3cc511249841ad2c1de"
)
M2FA_RECOVERY_B_SOURCE_COMPLETED_STEPS = 200
M2FA_RECOVERY_B_WORLD_SIZE = 24
M2FA_RECOVERY_B_BASE_SEED = 2_032_100
M2FA_RECOVERY_B_CAPACITY_CEILING = 1_024
M2FA_RECOVERY_B_HYPOTHESIS_CAPACITY_CEILING = 5


@dataclass(frozen=True, slots=True)
class M2FARecoveryBProfile:
    profile_version: str
    profile_id: str
    raw_sha256: str
    canonical_json_sha256: str
    predecessor: Mapping[str, object]
    objective_weights: Mapping[str, float]
    mixture_probabilities: Mapping[str, float]
    pilot_a: M2FAPilotA
    payload: Mapping[str, object]
    recovery_contract_profile_id: str
    recovery_contract_raw_sha256: str
    recovery_contract_canonical_json_sha256: str
    recovery_contract_payload: Mapping[str, object]

    def evidence_payload(self) -> Mapping[str, object]:
        """Retain the exact Pilot-B scientific-profile evidence surface.

        Recovery-B is bound separately by the distributed checkpoint identity;
        rewriting this surface would also rewrite the preserved sampler
        continuation's initial boundary.
        """

        scientific = M2FAPilotBProfile(
            profile_version=self.profile_version,
            profile_id=self.profile_id,
            raw_sha256=self.raw_sha256,
            canonical_json_sha256=self.canonical_json_sha256,
            predecessor=self.predecessor,
            objective_weights=self.objective_weights,
            mixture_probabilities=self.mixture_probabilities,
            pilot_a=self.pilot_a,
            payload=self.payload,
        )
        return scientific.evidence_payload()


@dataclass(frozen=True, slots=True)
class MigratedRecoveryBRankState:
    model_state: Mapping[str, object]
    optimizer_state: Mapping[str, object]
    scheduler_state: Mapping[str, object]
    rng_state: Mapping[str, object]
    sampler_state: Mapping[str, object]
    ownership_state: Mapping[str, object]
    world_ledger_snapshot_bytes: bytes
    world_ledger_archive_bytes: bytes
    capacity_migration: CapacityPolicyMigrationEvidence


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ContractValidationError(message)


def _load_json(path: Path, label: str) -> Mapping[str, object]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ContractValidationError(f"{label} is unreadable") from error
    if not isinstance(value, Mapping):
        raise ContractValidationError(f"{label} must be an object")
    return value


def recovery_b_world_ledger_config(
    source: WorldLedgerConfig | None = None,
) -> WorldLedgerConfig:
    base = source or WorldLedgerConfig()
    _require(
        base.world_slot_capacity == 512
        and base.effective_world_slot_capacity_ceiling == 512
        and base.capacity_growth_policy == "fixed_strict_capacity_v1",
        "Recovery-B requires the frozen fixed M=512 source policy",
    )
    _require(
        base.hypothesis_capacity == 3
        and base.effective_hypothesis_capacity_ceiling == 3
        and base.hypothesis_capacity_growth_policy
        == "fixed_strict_hypothesis_capacity_v1",
        "Recovery-B requires the frozen fixed K_h=3 source policy",
    )
    return replace(
        base,
        world_slot_capacity_ceiling=M2FA_RECOVERY_B_CAPACITY_CEILING,
        capacity_growth_policy="deterministic_double_to_strict_ceiling_v1",
        hypothesis_capacity_ceiling=(
            M2FA_RECOVERY_B_HYPOTHESIS_CAPACITY_CEILING
        ),
        hypothesis_capacity_growth_policy=(
            "deterministic_next_approved_to_strict_ceiling_v1"
        ),
    )


def load_m2fa_recovery_b_profile(
    path: str | Path = DEFAULT_M2FA_RECOVERY_B_PROFILE_PATH,
) -> M2FARecoveryBProfile:
    source = Path(path).resolve()
    payload = _load_json(source, "Recovery-B profile")
    _require(
        set(payload)
        == {
            "schema_version",
            "profile_version",
            "profile_id",
            "status",
            "scope",
            "scientific_recipe_basis",
            "source_checkpoint",
            "source_git",
            "capacity_recovery",
            "target_lineage",
            "validation",
            "nonclaims",
        },
        "Recovery-B profile fields differ",
    )
    source_checkpoint = payload["source_checkpoint"]
    source_git = payload["source_git"]
    capacity = payload["capacity_recovery"]
    lineage = payload["target_lineage"]
    scientific_basis = payload["scientific_recipe_basis"]
    validation = payload["validation"]
    nonclaims = payload["nonclaims"]
    _require(
        isinstance(source_checkpoint, Mapping)
        and isinstance(source_git, Mapping)
        and isinstance(capacity, Mapping)
        and isinstance(lineage, Mapping)
        and isinstance(scientific_basis, Mapping)
        and isinstance(validation, Mapping)
        and isinstance(nonclaims, Mapping),
        "Recovery-B nested contract is malformed",
    )
    _require(
        payload["schema_version"] == "geoproof.m2fa_pilot_b_recovery_b.v0.4"
        and payload["profile_version"] == "0.4.0"
        and payload["profile_id"]
        == "geoproof-m2fa-pilot-b-recovery-b-from-step-200-v0.4"
        and payload["status"]
        == "owner_authorized_recovery_implementation_pending_validation"
        and payload["scope"]
        == "bounded_uncertainty_forensics_and_update_safety_from_step_200_not_m2fa_closure"
        and scientific_basis.get("repository_relative_path")
        == "configs/training/geoproof_m2fa_pilot_b_recovery_b_v0_2.yaml"
        and scientific_basis.get("source_commit_sha")
        == M2FA_RECOVERY_B_SOURCE_COMMIT_SHA
        and scientific_basis.get("scientific_recipe_changed") is True
        and scientific_basis.get("change_scope")
        == [
            "learned_uncertainty_nll_numerical_safeguard",
            "non_saturating_uncertainty_scale_regularizer",
            "checkpoint_storage_preflight_and_single_extent_alias",
            "exact_worst_match_uncertainty_diagnostics",
            "recovery_only_global_l2_gradient_clipping",
            "post_checkpoint_memory_reclamation",
        ]
        and source_checkpoint.get("run_id") == M2FA_RECOVERY_B_SOURCE_RUN_ID
        and source_checkpoint.get("checkpoint_id")
        == M2FA_RECOVERY_B_SOURCE_CHECKPOINT_ID
        and source_checkpoint.get("manifest_repository_relative_path")
        == M2FA_RECOVERY_B_SOURCE_MANIFEST_RELATIVE_PATH
        and source_checkpoint.get("manifest_sha256")
        == M2FA_RECOVERY_B_SOURCE_MANIFEST_SHA256
        and source_checkpoint.get("frozen_identity_sha256")
        == M2FA_RECOVERY_B_SOURCE_FROZEN_IDENTITY_SHA256
        and source_checkpoint.get("completed_optimizer_steps")
        == M2FA_RECOVERY_B_SOURCE_COMPLETED_STEPS
        and source_checkpoint.get("world_size") == M2FA_RECOVERY_B_WORLD_SIZE
        and source_checkpoint.get("base_seed") == M2FA_RECOVERY_B_BASE_SEED
        and source_git.get("commit_sha") == M2FA_RECOVERY_B_SOURCE_COMMIT_SHA
        and source_git.get("tree_sha") == M2FA_RECOVERY_B_SOURCE_TREE_SHA
        and source_git.get("parent_sha") == M2FA_RECOVERY_B_SOURCE_PARENT_SHA,
        "Recovery-B exact source binding differs",
    )
    _require(
        capacity.get("policy_id") == CAPACITY_POLICY_CONTINUATION_ID
        and capacity.get("initial_world_slot_capacity") == 512
        and capacity.get("strict_world_slot_capacity_ceiling")
        == M2FA_RECOVERY_B_CAPACITY_CEILING
        and capacity.get("growth_policy")
        == "deterministic_double_to_strict_ceiling_v1"
        and capacity.get("initial_hypothesis_capacity") == 3
        and capacity.get("strict_hypothesis_capacity_ceiling")
        == M2FA_RECOVERY_B_HYPOTHESIS_CAPACITY_CEILING
        and capacity.get("hypothesis_growth_policy")
        == "deterministic_next_approved_to_strict_ceiling_v1"
        and capacity.get("growth_scope")
        == "only_the_exhausted_persistence_stream_or_entity_hypothesis_axis"
        and capacity.get("source_policy_already_dynamic") is True
        and capacity.get("source_snapshot_bytes_preserved_at_migration") is True
        and capacity.get("existing_rows_preserved_as_exact_prefix") is True
        and capacity.get("slot_or_hypothesis_reindexing_allowed") is False
        and capacity.get("silent_drop_eviction_or_truncation_allowed") is False
        and capacity.get("strict_overflow_at_ceiling") is True,
        "Recovery-B capacity contract differs",
    )
    _require(
        lineage.get("new_clean_immutable_commit_required") is True
        and lineage.get("new_run_id_required") is True
        and lineage.get("new_checkpoint_root_required") is True
        and lineage.get("source_checkpoint_root_mutation_allowed") is False
        and lineage.get("ordinary_cross_commit_resume_allowed") is False
        and lineage.get("only_explicit_source_bound_migration_allowed") is True
        and nonclaims.get("m2f_a_closed") is False
        and nonclaims.get("m2f_b_started") is False,
        "Recovery-B lineage/nonclaim contract differs",
    )
    _require(
        validation == {
            "all_24_source_rank_shards_and_48_artifacts_verified_before_migration": True,
            "model_optimizer_scheduler_rng_sampler_and_ownership_preserved": True,
            "checkpoint_storage_collective_preflight_required": True,
            "snapshot_archive_single_extent_required": True,
            "post_checkpoint_memory_reclamation_required": True,
            "checkpoint_220_and_240_publication_required": True,
            "uncertainty_scale_regularizer_version": (
                "geoproof-learned-covariance-log-scale-regularizer-v2"
            ),
            "uncertainty_nll_diagonal_floor": 0.01831563888873418,
            "exact_worst_match_uncertainty_diagnostics_required": True,
            "gradient_clipping_policy_id": (
                "geoproof-recovery-b-gradient-global-l2-clip-v1"
            ),
            "maximum_gradient_l2_norm": 1.0,
            "finite_per_objective_and_total_losses_required": True,
            "maximum_global_normalized_uncertainty_nll": 1000.0,
            "maximum_total_loss": 10000.0,
            "long_continuation_requires_explicit_owner_approval": True,
            "raw_dataset_immutability_required": True,
        }
        and lineage.get("subsequent_resume_requires_same_target_commit_and_run_id")
        is True
        and nonclaims
        == {
            "m2f_a_closed": False,
            "pilot_c_authorized": False,
            "pilot_d_authorized": False,
            "m2f_b_started": False,
            "full_foundation_pretraining_started": False,
        },
        "Recovery-B validation/nonclaim fields differ",
    )
    checkpoint_config = _load_json(
        M2FA_RECOVERY_B_CHECKPOINT_CONFIG_PATH,
        "Recovery-B checkpoint config",
    )
    _require(
        set(checkpoint_config)
        == {
            "config_version",
            "policy_id",
            "scope",
            "source_binding",
            "migration",
            "target_resume",
            "nonclaims",
        },
        "Recovery-B checkpoint config fields differ",
    )
    checkpoint_source = checkpoint_config.get("source_binding")
    checkpoint_migration = checkpoint_config.get("migration")
    target_resume = checkpoint_config.get("target_resume")
    checkpoint_nonclaims = checkpoint_config.get("nonclaims")
    _require(
        checkpoint_config.get("config_version") == "0.2.0"
        and checkpoint_config.get("policy_id")
        == "geoproof-m2fa-pilot-b-recovery-b-explicit-migration-v2"
        and checkpoint_config.get("scope")
        == "bounded_source_200_republication_then_validation_through_step_240"
        and isinstance(checkpoint_source, Mapping)
        and isinstance(checkpoint_migration, Mapping)
        and isinstance(target_resume, Mapping)
        and isinstance(checkpoint_nonclaims, Mapping)
        and checkpoint_source
        == {
            "run_id": M2FA_RECOVERY_B_SOURCE_RUN_ID,
            "checkpoint_id": M2FA_RECOVERY_B_SOURCE_CHECKPOINT_ID,
            "manifest_sha256": M2FA_RECOVERY_B_SOURCE_MANIFEST_SHA256,
            "frozen_identity_sha256": (
                M2FA_RECOVERY_B_SOURCE_FROZEN_IDENTITY_SHA256
            ),
            "git_commit_sha": M2FA_RECOVERY_B_SOURCE_COMMIT_SHA,
            "completed_optimizer_steps": M2FA_RECOVERY_B_SOURCE_COMPLETED_STEPS,
            "world_size": M2FA_RECOVERY_B_WORLD_SIZE,
            "base_seed": M2FA_RECOVERY_B_BASE_SEED,
        },
        "Recovery-B checkpoint config source binding differs",
    )
    _require(
        checkpoint_migration
        == {
            "source_complete_global_manifest_verified_first": True,
            "all_source_rank_shards_and_referenced_artifacts_verified_first": True,
            "restore_source_rng_before_verification": False,
            "source_world_ledger_snapshot_bytes_preserved_exactly": True,
            "model_optimizer_scheduler_rng_sampler_ownership_preserved_exactly": True,
            "target_rank_artifacts_published_before_target_manifest": True,
            "target_manifest_published_last": True,
            "collective_storage_preflight_before_any_target_write": True,
            "snapshot_and_archive_share_one_immutable_extent": True,
            "source_files_mutated_renamed_moved_or_deleted": False,
        }
        and target_resume
        == {
            "same_git_commit_required": True,
            "same_frozen_profile_required": True,
            "same_world_size_required": True,
            "same_rank_required": True,
            "cross_commit_resume_allowed": False,
            "additional_migration_after_target_publication_allowed": False,
            "incomplete_target_rank_artifacts_without_manifest_ignored": True,
            "corrupt_or_ambiguous_target_manifest_fails_closed": True,
            "bounded_validation_stop_step": 240,
        }
        and checkpoint_nonclaims
        == {
            "partial_source_attempt_closes_m2f_a": False,
            "bounded_validation_closes_m2f_a": False,
            "long_continuation_authorized": False,
            "pilot_c_authorized": False,
            "m2f_b_started": False,
        },
        "Recovery-B checkpoint migration/resume contract differs",
    )
    scientific = load_m2fa_pilot_b_profile()
    return M2FARecoveryBProfile(
        profile_version=scientific.profile_version,
        profile_id=scientific.profile_id,
        raw_sha256=scientific.raw_sha256,
        canonical_json_sha256=scientific.canonical_json_sha256,
        predecessor=scientific.predecessor,
        objective_weights=scientific.objective_weights,
        mixture_probabilities=scientific.mixture_probabilities,
        pilot_a=scientific.pilot_a,
        payload=scientific.payload,
        recovery_contract_profile_id=(
            "geoproof-m2fa-pilot-b-recovery-b-from-step-200-v0.4"
        ),
        recovery_contract_raw_sha256=file_sha256(source),
        recovery_contract_canonical_json_sha256=hashlib.sha256(
            canonical_json_bytes(payload)
        ).hexdigest(),
        recovery_contract_payload=MappingProxyType(dict(payload)),
    )


def validate_recovery_b_source_manifest(
    manifest_bytes: bytes,
) -> Mapping[str, object]:
    _require(
        hashlib.sha256(manifest_bytes).hexdigest()
        == M2FA_RECOVERY_B_SOURCE_MANIFEST_SHA256,
        "Recovery-B source manifest SHA-256 differs",
    )
    _require(
        not manifest_bytes.startswith(b"\xef\xbb\xbf")
        and b"\r" not in manifest_bytes
        and manifest_bytes.endswith(b"\n"),
        "Recovery-B source manifest encoding differs",
    )
    try:
        manifest = json.loads(manifest_bytes.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError) as error:
        raise ContractValidationError(
            "Recovery-B source manifest is malformed"
        ) from error
    _require(isinstance(manifest, Mapping), "Recovery-B source manifest is not an object")
    identity = manifest.get("frozen_identity")
    training = (
        identity.get("training_checkpoint_identity")
        if isinstance(identity, Mapping)
        else None
    )
    git = training.get("git") if isinstance(training, Mapping) else None
    publication = manifest.get("publication")
    entries = manifest.get("rank_entries")
    _require(
        manifest.get("run_id") == M2FA_RECOVERY_B_SOURCE_RUN_ID
        and manifest.get("checkpoint_id") == M2FA_RECOVERY_B_SOURCE_CHECKPOINT_ID
        and manifest.get("base_seed") == M2FA_RECOVERY_B_BASE_SEED
        and manifest.get("frozen_identity_sha256")
        == M2FA_RECOVERY_B_SOURCE_FROZEN_IDENTITY_SHA256
        and manifest.get("progress")
        == {
            "epoch_or_pass": 0,
            "global_step": M2FA_RECOVERY_B_SOURCE_COMPLETED_STEPS,
            "gradient_accumulation_position": 0,
            "optimizer_step": M2FA_RECOVERY_B_SOURCE_COMPLETED_STEPS,
            "scheduler_step": M2FA_RECOVERY_B_SOURCE_COMPLETED_STEPS,
        }
        and isinstance(git, Mapping)
        and git.get("commit_sha") == M2FA_RECOVERY_B_SOURCE_COMMIT_SHA
        and isinstance(publication, Mapping)
        and publication.get("complete") is True
        and publication.get("verified_rank_shard_count") == 24
        and publication.get("verified_referenced_artifact_count") == 48
        and publication.get("manifest_published_last") is True
        and isinstance(entries, list)
        and len(entries) == 24
        and tuple(row.get("rank") for row in entries) == tuple(range(24)),
        "Recovery-B source manifest semantics differ",
    )
    return manifest


def migrate_loaded_recovery_b_rank(
    loaded: object,
    *,
    source_config: WorldLedgerConfig,
    target_config: WorldLedgerConfig,
) -> MigratedRecoveryBRankState:
    _require(
        getattr(loaded, "world_size", None) == M2FA_RECOVERY_B_WORLD_SIZE
        and getattr(loaded, "manifest_sha256", None)
        == M2FA_RECOVERY_B_SOURCE_MANIFEST_SHA256
        and getattr(getattr(loaded, "progress", None), "optimizer_step", None)
        == M2FA_RECOVERY_B_SOURCE_COMPLETED_STEPS,
        "Recovery-B loaded source rank binding differs",
    )
    snapshot = getattr(loaded, "world_ledger_snapshot_bytes", None)
    archive = getattr(loaded, "world_ledger_archive_bytes", None)
    _require(
        isinstance(snapshot, bytes) and archive == snapshot,
        "Recovery-B source ledger/archive bytes differ",
    )
    _require(
        source_config == target_config,
        "Recovery-B step-200 source and target capacity policies differ",
    )
    migrated, evidence = authenticate_capacity_policy_continuation(
        snapshot,
        config=target_config,
    )
    rng_state = getattr(loaded, "rng_state", None)
    _require(isinstance(rng_state, Mapping), "Recovery-B source RNG state is absent")
    return MigratedRecoveryBRankState(
        model_state=getattr(loaded, "model_state"),
        optimizer_state=getattr(loaded, "optimizer_state"),
        scheduler_state=getattr(loaded, "scheduler_state"),
        rng_state=rng_state,
        sampler_state=getattr(loaded, "sampler_state"),
        ownership_state=getattr(loaded, "ownership_state"),
        world_ledger_snapshot_bytes=migrated,
        world_ledger_archive_bytes=migrated,
        capacity_migration=evidence,
    )


__all__ = [
    "DEFAULT_M2FA_RECOVERY_B_PROFILE_PATH",
    "M2FA_RECOVERY_B_BASE_SEED",
    "M2FA_RECOVERY_B_CAPACITY_CEILING",
    "M2FA_RECOVERY_B_CHECKPOINT_CONFIG_PATH",
    "M2FA_RECOVERY_B_HYPOTHESIS_CAPACITY_CEILING",
    "M2FA_RECOVERY_B_SOURCE_CHECKPOINT_ID",
    "M2FA_RECOVERY_B_SOURCE_COMMIT_SHA",
    "M2FA_RECOVERY_B_SOURCE_COMPLETED_STEPS",
    "M2FA_RECOVERY_B_SOURCE_FROZEN_IDENTITY_SHA256",
    "M2FA_RECOVERY_B_SOURCE_MANIFEST_RELATIVE_PATH",
    "M2FA_RECOVERY_B_SOURCE_MANIFEST_SHA256",
    "M2FA_RECOVERY_B_SOURCE_PROFILE_PATH",
    "M2FA_RECOVERY_B_SOURCE_CHECKPOINT_CONFIG_PATH",
    "M2FA_RECOVERY_B_SOURCE_RUN_ID",
    "M2FA_RECOVERY_B_WORLD_SIZE",
    "M2FARecoveryBProfile",
    "MigratedRecoveryBRankState",
    "load_m2fa_recovery_b_profile",
    "migrate_loaded_recovery_b_rank",
    "recovery_b_world_ledger_config",
    "validate_recovery_b_source_manifest",
]
