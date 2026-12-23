"""Fail-closed W24-B1 fallback after the authenticated R11 HBM fault."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Mapping

from geoproof.contracts.serialization import canonical_json_bytes, file_sha256
from geoproof.exceptions import ContractValidationError
from geoproof.training.full_training_segment import (
    FULL_TRAINING_SEGMENT_FORMAT_ID,
    load_full_training_segment_contract,
)


W24_B1_FALLBACK_FORMAT_ID = "geoproof.m2fa_full_training_w24_b1_fallback.v0.1"
R11_JOB_ID = "8856554.aurora-pbs-0001.hostmgmt.cm.aurora.alcf.anl.gov"
R11_LOG_RAW_SHA256 = (
    "ef9836969e03fd8c2437f48215f76bf56ffee04536e265205443d022d244a546"
)
R11_TELEMETRY_RAW_SHA256 = (
    "2fbceb738daeee979fe518cadbbdef372ab524b1d801aecd3df2d99e45816823"
)
R11_FAULTING_RANK = 18
R11_FAULT_PHASE = "second_microbatch_forward_start"
R11_DEVICE_FREE_BYTES = 678_883_328
R11_DEVICE_TOTAL_BYTES = 68_702_699_520
R11_MEMORY_RESERVED_BYTES = 62_929_240_064
R11_MEMORY_ALLOCATED_BYTES = 41_534_646_784
W24_B1_TOPOLOGY = {
    "world_size": 24,
    "rank_local_batch_size": 1,
    "sequential_singleton_microbatches": 1,
    "gradient_accumulation_steps": 1,
    "nominal_global_batch_capacity": 24,
    "precision": "bf16",
}


def _sha(value: object) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def _authenticate_r11_fault(
    *,
    log_path: str | Path,
    log_raw_sha256: str,
    telemetry_path: str | Path,
    telemetry_raw_sha256: str,
) -> Mapping[str, object]:
    log_source = Path(log_path)
    telemetry_source = Path(telemetry_path)
    if (
        log_raw_sha256 != R11_LOG_RAW_SHA256
        or file_sha256(log_source) != R11_LOG_RAW_SHA256
        or telemetry_raw_sha256 != R11_TELEMETRY_RAW_SHA256
        or file_sha256(telemetry_source) != R11_TELEMETRY_RAW_SHA256
    ):
        raise ContractValidationError("R11 GPU-fault evidence identity differs")
    log_text = log_source.read_text(encoding="utf-8", errors="strict")
    fault_phase: Mapping[str, object] | None = None
    for line in log_text.splitlines():
        if not line.startswith("{"):
            continue
        try:
            candidate = json.loads(line)
        except json.JSONDecodeError:
            continue
        if (
            isinstance(candidate, Mapping)
            and candidate.get("event") == "m2fa_gpu_fault_probe_phase"
            and candidate.get("optimizer_step") == 12
            and candidate.get("phase") == R11_FAULT_PHASE
            and candidate.get("rank") == R11_FAULTING_RANK
        ):
            fault_phase = candidate
            break
    allocator = fault_phase.get("xpu_allocator") if fault_phase else None
    expected_allocator_fields = {
        "device_free_bytes": R11_DEVICE_FREE_BYTES,
        "device_total_bytes": R11_DEVICE_TOTAL_BYTES,
        "memory_allocated_bytes": R11_MEMORY_ALLOCATED_BYTES,
        "memory_reserved_bytes": R11_MEMORY_RESERVED_BYTES,
    }
    if not isinstance(allocator, Mapping) or any(
        allocator.get(field) != expected
        for field, expected in expected_allocator_fields.items()
    ):
        raise ContractValidationError("R11 GPU-fault allocator evidence differs")
    required_text_markers = (
        "Segmentation fault from GPU",
        "type: 0 (NotPresent)",
        "access: 1 (Write)",
        "rank 18 died from signal 6",
    )
    if any(marker not in log_text for marker in required_text_markers):
        raise ContractValidationError("R11 GPU-fault evidence content differs")
    return {
        "job_id": R11_JOB_ID,
        "outcome": "terminal_gpu_page_fault",
        "log_raw_sha256": R11_LOG_RAW_SHA256,
        "telemetry_raw_sha256": R11_TELEMETRY_RAW_SHA256,
        "completed_optimizer_steps": 11,
        "fault_optimizer_step": 12,
        "faulting_rank": R11_FAULTING_RANK,
        "last_completed_phase": R11_FAULT_PHASE,
        "device_free_bytes": R11_DEVICE_FREE_BYTES,
        "device_total_bytes": R11_DEVICE_TOTAL_BYTES,
        "memory_reserved_bytes": R11_MEMORY_RESERVED_BYTES,
        "memory_allocated_bytes": R11_MEMORY_ALLOCATED_BYTES,
        "w24_b2_ga1_safe_for_continuation": False,
    }


def load_w24_b1_fallback_segment_contract(
    plan_path: str | Path,
    *,
    plan_raw_sha256: str,
    dress_report_path: str | Path,
    dress_report_raw_sha256: str,
    r11_log_path: str | Path,
    r11_log_raw_sha256: str,
    r11_telemetry_path: str | Path,
    r11_telemetry_raw_sha256: str,
    segment_index: int,
    start_optimizer_step: int,
    stop_optimizer_step: int,
) -> Mapping[str, object]:
    """Derive only the memory-safe B1 topology from the frozen production plan."""

    source = load_full_training_segment_contract(
        plan_path,
        plan_raw_sha256=plan_raw_sha256,
        dress_report_path=dress_report_path,
        dress_report_raw_sha256=dress_report_raw_sha256,
        segment_index=segment_index,
        start_optimizer_step=start_optimizer_step,
        stop_optimizer_step=stop_optimizer_step,
    )
    if source.get("format_id") != FULL_TRAINING_SEGMENT_FORMAT_ID or source.get(
        "topology"
    ) != {
        "world_size": 24,
        "rank_local_batch_size": 2,
        "sequential_singleton_microbatches": 2,
        "gradient_accumulation_steps": 1,
        "nominal_global_batch_capacity": 48,
        "precision": "bf16",
    }:
        raise ContractValidationError("W24-B1 fallback source plan differs")
    fault = _authenticate_r11_fault(
        log_path=r11_log_path,
        log_raw_sha256=r11_log_raw_sha256,
        telemetry_path=r11_telemetry_path,
        telemetry_raw_sha256=r11_telemetry_raw_sha256,
    )
    result = {
        **dict(source),
        "format_id": W24_B1_FALLBACK_FORMAT_ID,
        "source_plan_topology": dict(source["topology"]),
        "topology": dict(W24_B1_TOPOLOGY),
        "memory_fallback_evidence": dict(fault),
        "sample_budget_decision": {
            "optimizer_horizon_unchanged": True,
            "optimizer_steps": len(source["full_schedule"]),
            "source_nominal_global_batch_capacity": 48,
            "fallback_nominal_global_batch_capacity": 24,
            "automatic_learning_rate_scaling": False,
            "reason": (
                "preserve_the_previously_proven_w24_b1_optimizer_and_scheduler_"
                "recipe_while_removing_the_r11_second_microbatch_hbm_peak"
            ),
        },
        "w24_b2_continuation_authorized": False,
        "w24_b1_continuation_authorized": True,
    }
    payload = dict(result)
    payload.pop("fallback_contract_sha256", None)
    result["fallback_contract_sha256"] = _sha(payload)
    return result


__all__ = [
    "R11_DEVICE_FREE_BYTES",
    "R11_DEVICE_TOTAL_BYTES",
    "R11_FAULTING_RANK",
    "R11_FAULT_PHASE",
    "R11_JOB_ID",
    "R11_LOG_RAW_SHA256",
    "R11_MEMORY_ALLOCATED_BYTES",
    "R11_MEMORY_RESERVED_BYTES",
    "R11_TELEMETRY_RAW_SHA256",
    "W24_B1_FALLBACK_FORMAT_ID",
    "W24_B1_TOPOLOGY",
    "load_w24_b1_fallback_segment_contract",
]
