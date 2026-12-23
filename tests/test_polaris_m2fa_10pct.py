from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import os
from types import MappingProxyType

import pytest

from geoproof.exceptions import ContractValidationError
from tools import run_ccast_m2fa_systems_pilot as systems
from tools import run_polaris_m2fa_10pct as tenpct


ROOT = Path(__file__).resolve().parents[1]
PBS_PATH = ROOT / "jobs" / "polaris" / "m2fa_10pct_all8_segment.pbs"
RANK_LAUNCHER_PATH = ROOT / "jobs" / "polaris" / "m2fa_10pct_rank_launcher.sh"


def _arguments(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> argparse.Namespace:
    monkeypatch.setattr(
        systems,
        "PHASES",
        MappingProxyType({"tenpct-steps-000-to-020": (0, 20)}),
    )
    return systems._parser().parse_args(
        [
            "--dataset-root", str(tmp_path),
            "--reference-root", str(tmp_path),
            "--dataset-gate-receipt", str(tmp_path / "gate.json"),
            "--selected-samples-manifest", str(tmp_path / "selected.jsonl"),
            "--transfer-manifest", str(tmp_path / "manifest.json"),
            "--output-root", str(tmp_path / "out"),
            "--checkpoint-root", str(tmp_path / "checkpoints"),
            "--device", "cuda",
            "--backend", "nccl",
            "--precision", "bf16",
            "--siglip2-cache-dir", str(tmp_path / "cache"),
            "--siglip2-local-files-only",
            "--phase", "tenpct-steps-000-to-020",
            "--start-step", "0",
            "--stop-step", "20",
            "--resume-mode", "fresh",
            "--activation-checkpointing",
            "--world-ledger-capacity-profile",
            tenpct._world_ledger_capacity_profile(os.environ["GEOPROOF_GEOMETRY_ID"]),
            "--skip-functional-diagnostics",
            "--distributed-timeout-seconds", "2700",
        ]
    )


def test_ten_percent_schedule_is_exact_and_all_family() -> None:
    assert tenpct.TOTAL_OPTIMIZER_STEPS == 713
    assert sum(tenpct.TRAINING_SAMPLE_QUOTAS.values()) == 16942
    assert Counter(tenpct.TEN_PERCENT_SCHEDULE) == Counter(tenpct.STEP_QUOTAS)
    assert len(set(tenpct.TEN_PERCENT_SCHEDULE[:16])) == 16
    first_twenty = set(tenpct.TEN_PERCENT_SCHEDULE[:20])
    assert any(item.startswith("dair_") for item in first_twenty)
    assert "opv2v_multimodal_train" in first_twenty
    assert "spd_multimodal_train" in first_twenty
    assert "tumtraf_multimodal_train" in first_twenty
    assert "v2v4real_lidar_train" in first_twenty
    assert any(item.startswith("v2x_real_") for item in first_twenty)
    assert "v2xset_multimodal_train" in first_twenty
    assert any(item.startswith("tfd_") for item in first_twenty)
    global_batch_32_schedule = tenpct._build_schedule(tenpct._step_quotas(32))
    assert len(global_batch_32_schedule) == 536
    assert len(set(global_batch_32_schedule[:16])) == 16


def test_geometry_policies_are_unique_and_preserve_submitted_w4_lineage() -> None:
    policies = {key: tenpct._policy_id(key) for key in tenpct.GEOMETRIES}
    assert len(set(policies.values())) == len(policies)
    for world_size, microbatch_size, microsteps, _global_batch in (
        tenpct.GEOMETRIES.values()
    ):
        assert (
            world_size,
            microsteps,
            microbatch_size,
        ) in systems._EXECUTION_PROFILES
    assert policies["w4-b1-ga6"] == (
        "polaris-cuda-nccl-w4-b1-ga6-tenpct-all8-segmented-"
        "rank-safe-capacity-growth-v2"
    )
    assert tenpct.GEOMETRIES["w1-b4-ga6"] == (1, 4, 6, 24)
    assert tenpct.GEOMETRIES["w1-b4-ga8"] == (1, 4, 8, 32)
    assert tenpct.GEOMETRIES["w2-b4-ga4"] == (2, 4, 4, 32)
    assert tenpct.GEOMETRIES["w4-b4-ga2"] == (4, 4, 2, 32)
    assert tenpct.GEOMETRIES["w8-b4-ga1"] == (8, 4, 1, 32)
    assert tenpct.GEOMETRIES["w1-b8-ga3"] == (1, 8, 3, 24)
    for geometry_id in ("w1-b4-ga8", "w2-b4-ga4", "w4-b4-ga2", "w8-b4-ga1"):
        profile = "deterministic-growth-512-to-1024-v1"
        assert tenpct._world_ledger_capacity_profile(geometry_id) == profile
        pbs_row = next(
            line for line in PBS_PATH.read_text(encoding="utf-8").splitlines()
            if line.strip().startswith(f"{geometry_id})")
        )
        assert f"world_ledger_capacity_profile='{profile}'" in pbs_row


def test_endurance_schedule_uses_all_components_in_first_segment(monkeypatch):
    monkeypatch.setenv("GEOPROOF_POOL", "50pct")
    monkeypatch.setattr(tenpct, "_validated_geometry_id", lambda: "w8-b4-ga1")
    schedule, _ = tenpct._load_schedule(None)
    assert len(schedule) == 100
    assert set(schedule[:20]) == set(tenpct.TRAINING_SAMPLE_QUOTAS)


@pytest.mark.parametrize(
    (
        "geometry_id",
        "world_size",
        "microbatch_size",
        "microsteps",
        "effective_global_batch",
    ),
    tuple(
        (geometry_id, *geometry)
        for geometry_id, geometry in tenpct.GEOMETRIES.items()
    ),
)
def test_initial_runtime_requires_approved_matched_geometry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    geometry_id: str,
    world_size: int,
    microbatch_size: int,
    microsteps: int,
    effective_global_batch: int,
) -> None:
    monkeypatch.setattr(systems, "WORLD_SIZE", world_size)
    monkeypatch.setattr(systems, "MICROSTEPS", microsteps)
    monkeypatch.setattr(systems, "RANK_LOCAL_MICROBATCH_SIZE", microbatch_size)
    monkeypatch.setattr(systems, "_require_pbs_run_count", lambda: 1)
    for name, value in {
        "PBS_JOBID": "tenpct.polaris",
        "WORLD_SIZE": str(world_size),
        "GEOPROOF_LOCAL_WORLD_SIZE": str(min(world_size, 4)),
        "GEOPROOF_GEOMETRY_ID": geometry_id,
        "GEOPROOF_MEMORY_PROFILE_ID": "ac-on-es-on",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("NCCL_P2P_DISABLE", raising=False)
    monkeypatch.delenv("NCCL_CUMEM_ENABLE", raising=False)
    assert world_size * microbatch_size * microsteps == effective_global_batch
    assert tenpct._require_runtime(_arguments(tmp_path, monkeypatch)) == (0, 20, 1)
    monkeypatch.setattr(systems, "MICROSTEPS", microsteps + 1)
    with pytest.raises(ContractValidationError, match="approved matched geometry"):
        tenpct._require_runtime(_arguments(tmp_path, monkeypatch))


@pytest.mark.parametrize(
    ("memory_profile_id", "checkpointing", "expandable_segments"),
    tuple(
        (memory_profile_id, *settings)
        for memory_profile_id, settings in tenpct.MEMORY_PROFILES.items()
    ),
)
def test_memory_control_profiles_are_explicit_and_fail_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    memory_profile_id: str,
    checkpointing: bool,
    expandable_segments: bool,
) -> None:
    monkeypatch.setattr(systems, "WORLD_SIZE", 1)
    monkeypatch.setattr(systems, "MICROSTEPS", 6)
    monkeypatch.setattr(systems, "RANK_LOCAL_MICROBATCH_SIZE", 4)
    monkeypatch.setattr(systems, "_require_pbs_run_count", lambda: 1)
    for name, value in {
        "PBS_JOBID": "tenpct.polaris",
        "WORLD_SIZE": "1",
        "GEOPROOF_LOCAL_WORLD_SIZE": "1",
        "GEOPROOF_GEOMETRY_ID": "w1-b4-ga6",
        "GEOPROOF_MEMORY_PROFILE_ID": memory_profile_id,
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("NCCL_P2P_DISABLE", raising=False)
    monkeypatch.delenv("NCCL_CUMEM_ENABLE", raising=False)
    if expandable_segments:
        monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    else:
        monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    arguments = _arguments(tmp_path, monkeypatch)
    arguments.activation_checkpointing = checkpointing
    assert tenpct._require_runtime(arguments) == (0, 20, 1)
    arguments.activation_checkpointing = not checkpointing
    with pytest.raises(ContractValidationError, match="memory controls"):
        tenpct._require_runtime(arguments)


def test_ten_percent_pbs_uses_every_family_and_restartable_segment() -> None:
    text = PBS_PATH.read_text(encoding="utf-8")
    assert "#PBS -N GP10_GEOM" in text
    assert "capacity|preemptable" in text
    assert '"queue": os.environ["GEOPROOF_PBS_QUEUE"]' in text
    for geometry_id in tenpct.GEOMETRIES:
        assert geometry_id in text
    assert "GEOPROOF_SYSTEMS_PILOT_WORLD_SIZE=${GEOPROOF_WORLD_SIZE}" in text
    assert "GEOPROOF_SYSTEMS_PILOT_MICROSTEPS=${GEOPROOF_GRADIENT_ACCUMULATION}" in text
    assert "GEOPROOF_SYSTEMS_PILOT_RANK_LOCAL_MICROBATCH_SIZE=${GEOPROOF_MICROBATCH_SIZE}" in text
    assert '--nproc-per-node="${GEOPROOF_WORLD_SIZE}"' in text
    assert 'mpiexec -n "${GEOPROOF_WORLD_SIZE}"' in text
    assert "--ppn \"${local_world_size}\"" in text
    assert "NCCL_NET='AWS Libfabric'" in text
    assert "w8-b1-ga3" in text
    assert "w8-b2-ga2" in text
    assert "effective_global_batch=32" in text
    assert "--phase tenpct-steps-000-to-020" in text
    assert "--start-step 0 --stop-step 20" in text
    for memory_profile_id in tenpct.MEMORY_PROFILES:
        assert memory_profile_id in text
    assert "training_arguments+=(--activation-checkpointing)" in text
    assert "--world-ledger-capacity-profile" in text
    assert "deterministic-growth-512-to-1024-v1" in text
    assert "GEOPROOF_BOUNDED_OWNER_WORLD_SIZE" in text
    assert "GEOPROOF_BOUNDED_OWNER_REPLICA_FACTOR" in text
    assert 'GEOPROOF_POOL_TRAIN=16942' in text
    assert 'GEOPROOF_POOL_TRAIN=84739' in text
    assert '"total_optimizer_steps": int(os.environ["GEOPROOF_TOTAL_OPTIMIZER_STEPS"])' in text
    assert '"all_eight_dataset_families": True' in text
    assert "qsub" not in text.lower()


def test_two_node_rank_launcher_binds_pmi_rank_and_node_telemetry() -> None:
    text = RANK_LAUNCHER_PATH.read_text(encoding="utf-8")
    assert "export RANK=${PMI_RANK}" in text
    assert "export WORLD_SIZE=${PMI_SIZE}" in text
    assert "export LOCAL_RANK=${PMI_LOCAL_RANK}" in text
    assert "test \"${WORLD_SIZE}\" -eq 8" in text
    assert 'if [[ "${LOCAL_RANK}" -eq 0 ]]' in text
    assert "gpu-telemetry-${hostname_short}.csv" in text
    assert "node-vmstat-${hostname_short}.txt" in text
