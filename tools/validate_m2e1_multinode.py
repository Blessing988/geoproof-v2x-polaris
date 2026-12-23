"""Ordered Aurora M2E.1 multi-node qualification runner.

The initial implemented stage is a read-only W24 ownership/topology census.
Training, checkpoint, resume, and scaling stages remain unavailable until this
preflight publishes a passing immutable predecessor. This tool is separate from
the accepted Model Input 1.0.2 Milestone 2E runner.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Mapping, Sequence


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from geoproof.contracts.serialization import canonical_json_bytes, file_sha256  # noqa: E402
from geoproof.exceptions import ContractValidationError  # noqa: E402
from geoproof.model_input.types import (  # noqa: E402
    MODEL_INPUT_VERSION_V1_0_2,
    MODEL_INPUT_VERSION_V1_1_0,
)
from geoproof.training.distributed_runtime import (  # noqa: E402
    all_gather_canonical_json,
    initialize_distributed_runtime,
)
from geoproof.training.distributed_sampling import stable_owner_rank  # noqa: E402
from geoproof.training.m2e1_multinode import (  # noqa: E402
    M2E1_OWNER_SEED,
    M2E1_WORLD_SIZE,
    load_m2e1_profile,
    summarize_m2e1_ownership_rows,
    validate_m2e1_topology,
)
from geoproof.training.production_catalog import (  # noqa: E402
    DEFAULT_MIXTURE_PATH,
    prepare_owned_training_component,
)


FORMAT_ID = "geoproof.m2e1_multinode_qualification.v0.1"
POLICY_ID = "ordered-w24-fail-closed-qualification-v1"
OWNERSHIP_STAGE_ID = "w24_ownership_census"


def _canonical_sha256(value: object) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def _git_identity() -> Mapping[str, object]:
    commit = subprocess.run(
        ["git", "-c", f"safe.directory={ROOT.as_posix()}", "rev-parse", "HEAD"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    tracked_dirty = subprocess.run(
        [
            "git",
            "-c",
            f"safe.directory={ROOT.as_posix()}",
            "diff-index",
            "--quiet",
            "HEAD",
            "--",
        ],
        cwd=ROOT,
        check=False,
    ).returncode
    if len(commit) != 40 or tracked_dirty != 0:
        raise ContractValidationError(
            "M2E.1 qualification requires a clean tracked Git candidate"
        )
    return {"commit_sha": commit, "tracked_worktree_clean": True}


def _publish_json(path: Path, payload: Mapping[str, object]) -> Mapping[str, object]:
    resolved = path.resolve()
    try:
        resolved.relative_to(ROOT.resolve())
    except ValueError as error:
        raise ContractValidationError(
            "M2E.1 evidence must remain inside the repository"
        ) from error
    resolved.parent.mkdir(parents=True, exist_ok=True)
    if resolved.exists():
        raise ContractValidationError("M2E.1 evidence path is immutable")
    complete = dict(payload)
    complete["payload_sha256"] = _canonical_sha256(complete)
    encoded = (
        json.dumps(complete, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode("utf-8")
    temporary = resolved.with_name(f".{resolved.name}.tmp-{os.getpid()}")
    try:
        with temporary.open("xb") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, resolved)
    finally:
        temporary.unlink(missing_ok=True)
    reopened = json.loads(resolved.read_text(encoding="utf-8"))
    claimed = reopened.pop("payload_sha256", None)
    if claimed != _canonical_sha256(reopened):
        raise ContractValidationError("M2E.1 evidence self-digest differs")
    return {"raw_sha256": file_sha256(resolved), "payload_sha256": claimed}


def _component_rank_row(
    prepared: object,
    *,
    rank: int,
    world_size: int,
    owner_seed: int,
) -> dict[str, object]:
    inventory = prepared.collision_inventory
    preparation = dict(prepared.preparation)
    owner_uids = tuple(
        uid
        for uid in inventory.native_sequence_uids
        if stable_owner_rank(
            inventory.stream_key(uid),
            world_size=world_size,
            owner_seed=owner_seed,
        )
        == rank
    )
    selected_refs = tuple(prepared.local_refs)
    if any(
        stable_owner_rank(
            reference.persistence_stream_key,
            world_size=world_size,
            owner_seed=owner_seed,
        )
        != rank
        for reference in selected_refs
    ):
        raise ContractValidationError("M2E.1 selected a non-owner sample")
    owner_sequence_count = preparation.get("owner_train_native_sequence_count")
    owner_native_row_count = preparation.get("owner_train_native_row_count")
    if (
        owner_sequence_count != len(owner_uids)
        or isinstance(owner_native_row_count, bool)
        or not isinstance(owner_native_row_count, int)
        or owner_native_row_count < 0
        or len(selected_refs) > 1
    ):
        raise ContractValidationError("M2E.1 owner-local catalog accounting differs")
    return {
        "rank": rank,
        "component_id": prepared.component_id,
        "inventory": inventory.summary_payload(),
        "inventory_sha256": _canonical_sha256(inventory.summary_payload()),
        "owned_stream_count": len(owner_uids),
        "owned_native_row_count": owner_native_row_count,
        "selected_sample_uids": [ref.sample_uid for ref in selected_refs],
        "selected_stream_keys": [
            ref.persistence_stream_key.canonical_payload() for ref in selected_refs
        ],
        "source_sample_identity_interface_version": (
            MODEL_INPUT_VERSION_V1_0_2
            if prepared.root_type.value == "cooperative_physical"
            else MODEL_INPUT_VERSION_V1_1_0
        ),
    }


def _validate_component_rows(
    rows: Sequence[Mapping[str, object]],
    *,
    component_id: str,
) -> dict[str, object]:
    expected_fields = {
        "rank",
        "component_id",
        "inventory",
        "inventory_sha256",
        "owned_stream_count",
        "owned_native_row_count",
        "selected_sample_uids",
        "selected_stream_keys",
        "source_sample_identity_interface_version",
    }
    ordered = sorted(rows, key=lambda row: int(row.get("rank", -1)))
    if (
        len(ordered) != M2E1_WORLD_SIZE
        or [row.get("rank") for row in ordered] != list(range(M2E1_WORLD_SIZE))
    ):
        raise ContractValidationError("M2E.1 component census rank set differs")
    inventory_digests: set[str] = set()
    selected_uids: list[str] = []
    owned_stream_counts: list[int] = []
    owned_native_row_counts: list[int] = []
    inventory: Mapping[str, object] | None = None
    for row in ordered:
        if not isinstance(row, Mapping) or set(row) != expected_fields:
            raise ContractValidationError("M2E.1 component census fields differ")
        if row["component_id"] != component_id:
            raise ContractValidationError("M2E.1 component census mixed components")
        current_inventory = row["inventory"]
        if not isinstance(current_inventory, Mapping):
            raise ContractValidationError("M2E.1 component inventory is malformed")
        if _canonical_sha256(current_inventory) != row["inventory_sha256"]:
            raise ContractValidationError("M2E.1 component inventory digest differs")
        inventory_digests.add(str(row["inventory_sha256"]))
        inventory = current_inventory
        streams = row["owned_stream_count"]
        native_rows = row["owned_native_row_count"]
        samples = row["selected_sample_uids"]
        keys = row["selected_stream_keys"]
        if (
            isinstance(streams, bool)
            or not isinstance(streams, int)
            or streams < 0
            or isinstance(native_rows, bool)
            or not isinstance(native_rows, int)
            or native_rows < 0
            or not isinstance(samples, list)
            or not isinstance(keys, list)
            or len(samples) != len(keys)
            or len(samples) > 1
            or any(not isinstance(uid, str) or not uid for uid in samples)
        ):
            raise ContractValidationError("M2E.1 component census values differ")
        owned_stream_counts.append(streams)
        owned_native_row_counts.append(native_rows)
        selected_uids.extend(samples)
    assert inventory is not None
    if (
        len(inventory_digests) != 1
        or sum(owned_stream_counts) != inventory.get("native_sequence_count")
        or len(selected_uids) != len(set(selected_uids))
    ):
        raise ContractValidationError(
            "M2E.1 component ownership is incomplete or duplicated"
        )
    ownership_rows = [
        {
            "rank": rank,
            "streams": streams,
            "states": 0,
            "samples": samples,
            "persistent_bytes": 0,
        }
        for rank, (streams, samples) in enumerate(
            zip(owned_stream_counts, owned_native_row_counts, strict=True)
        )
    ]
    return {
        "component_id": component_id,
        "inventory": dict(inventory),
        "inventory_sha256": next(iter(inventory_digests)),
        "selected_global_sample_count": len(selected_uids),
        "selected_global_sample_uids_sha256": _canonical_sha256(sorted(selected_uids)),
        "rank_ownership": [dict(row) for row in ordered],
        "ownership_statistics": summarize_m2e1_ownership_rows(ownership_rows),
    }


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument("--stage", choices=(OWNERSHIP_STAGE_ID,), required=True)
    result.add_argument("--dataset-root", type=Path, required=True)
    result.add_argument("--reference-root", type=Path, required=True)
    result.add_argument("--output", type=Path, required=True)
    result.add_argument("--backend", choices=("xccl",), required=True)
    result.add_argument("--device", choices=("xpu",), required=True)
    return result


def run(arguments: argparse.Namespace) -> Mapping[str, object] | None:
    profile = load_m2e1_profile()
    stage = profile.require_stage(
        arguments.stage,
        world_size=M2E1_WORLD_SIZE,
        optimizer_steps=0,
        local_batch_size=1,
    )
    if stage.kind != "ownership_census":
        raise ContractValidationError("M2E.1 ownership runner selected a training stage")
    runtime = initialize_distributed_runtime(
        backend=arguments.backend,
        device_type=arguments.device,
        expected_world_size=M2E1_WORLD_SIZE,
    )
    rank = runtime.topology.rank
    started = time.perf_counter()
    try:
        topology = validate_m2e1_topology(runtime.gathered_topology)
        component_summaries: list[dict[str, object]] = []
        aggregate_streams = [0 for _ in range(M2E1_WORLD_SIZE)]
        aggregate_samples = [0 for _ in range(M2E1_WORLD_SIZE)]
        for component_id in stage.components:
            prepared = prepare_owned_training_component(
                component_id,
                dataset_root=arguments.dataset_root,
                reference_root=arguments.reference_root,
                rank=rank,
                world_size=M2E1_WORLD_SIZE,
                required_local_samples=1,
                local_batch_size=1,
                owner_seed=M2E1_OWNER_SEED,
                mixture_path=DEFAULT_MIXTURE_PATH,
                allow_uneven_owner_partition=True,
                _physical_interface_version=MODEL_INPUT_VERSION_V1_0_2,
            )
            local = _component_rank_row(
                prepared,
                rank=rank,
                world_size=M2E1_WORLD_SIZE,
                owner_seed=M2E1_OWNER_SEED,
            )
            gathered = all_gather_canonical_json(local, device=runtime.device)
            summary = _validate_component_rows(gathered, component_id=component_id)
            component_summaries.append(summary)
            for row in summary["rank_ownership"]:
                current_rank = int(row["rank"])
                aggregate_streams[current_rank] += int(row["owned_stream_count"])
                aggregate_samples[current_rank] += int(row["owned_native_row_count"])
        aggregate_rows = [
            {
                "rank": current_rank,
                "streams": aggregate_streams[current_rank],
                "states": 0,
                "samples": aggregate_samples[current_rank],
                "persistent_bytes": 0,
            }
            for current_rank in range(M2E1_WORLD_SIZE)
        ]
        runtime.barrier()
        payload: dict[str, object] = {
            "format_id": FORMAT_ID,
            "policy_id": POLICY_ID,
            "outcome": "pass",
            "selected_stage": {
                "stage_id": stage.stage_id,
                "kind": stage.kind,
                "world_size": stage.world_size,
                "optimizer_steps": stage.optimizer_steps,
                "local_batch_size": stage.local_batch_size,
            },
            "profile": profile.evidence_payload(),
            "git": _git_identity(),
            "topology": topology,
            "components": component_summaries,
            "aggregate_ownership_statistics": summarize_m2e1_ownership_rows(
                aggregate_rows
            ),
            "owner_seed": M2E1_OWNER_SEED,
            "component_count": len(component_summaries),
            "wall_seconds": time.perf_counter() - started,
            "optimizer_steps_executed": 0,
            "checkpoint_published": False,
            "pretraining_campaign_started": False,
            "m2f_a_started": False,
            "raw_dataset_mutated": False,
        }
        if rank != 0:
            return None
        binding = _publish_json(arguments.output, payload)
        print(
            json.dumps(
                {
                    "event": "m2e1_ownership_census_completed",
                    "output": str(arguments.output.resolve()),
                    **binding,
                },
                sort_keys=True,
            ),
            flush=True,
        )
        return payload
    finally:
        runtime.close()


def main() -> None:
    run(parser().parse_args())


if __name__ == "__main__":
    main()
