"""Dataset Contract v1.5 root-union serialization utilities."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import TypeAdapter, ValidationError

from geoproof.contracts.serialization import (
    canonical_json_bytes,
    canonical_sha256,
    file_sha256,
    to_primitive,
)
from geoproof.contracts.v1_4_1 import CooperativeScene
from geoproof.contracts.v1_5 import (
    CONTRACT_VERSION,
    CanonicalSample,
    CooperativeCanonicalSample,
    TrajectoryCanonicalSample,
    TrajectoryScene,
    canonical_sample,
)
from geoproof.exceptions import ContractValidationError

CONTRACT_SCHEMA_ID = "urn:geoproof-v2x:dataset-contract:1.5"


def canonical_payload_sha256(
    value: CooperativeScene | TrajectoryScene | CooperativeCanonicalSample | TrajectoryCanonicalSample,
) -> str:
    """Digest only the canonical payload, never an outer root discriminator."""

    payload = value.payload if hasattr(value, "payload") else value
    return canonical_sha256(payload)


def canonical_envelope_sha256(value: CooperativeScene | TrajectoryScene | Any) -> str:
    """Digest the v1.5 tagged envelope independently from its payload digest."""

    envelope = value if hasattr(value, "root_kind") else canonical_sample(value)
    return canonical_sha256(envelope)


def validate_contract_json_v1_5(
    payload: str | bytes,
    target: Any = CanonicalSample,
    *,
    source_contract_version: str,
) -> Any:
    if source_contract_version != CONTRACT_VERSION:
        raise ContractValidationError(
            f"Cannot validate {source_contract_version!r} as Dataset Contract {CONTRACT_VERSION}"
        )
    if target not in {CanonicalSample, TrajectoryScene}:
        raise ContractValidationError(
            "v1.5 validation accepts CanonicalSample or TrajectoryScene; "
            "bare CooperativeScene payloads remain validated by the frozen v1.4.1 utility"
        )
    try:
        return TypeAdapter(target).validate_json(payload)
    except (ValidationError, ValueError, TypeError) as error:
        raise ContractValidationError(str(error)) from error


def contract_json_schema_v1_5(target: Any = CanonicalSample) -> dict[str, Any]:
    schema = TypeAdapter(target).json_schema(mode="validation")
    schema["$id"] = CONTRACT_SCHEMA_ID
    schema["title"] = "GeoProof-V2X Dataset Contract v1.5 CanonicalSample"
    schema["x-geoproof-contract-version"] = CONTRACT_VERSION
    schema["x-geoproof-cooperative-payload-version"] = "1.4.1"
    return schema


def write_contract_json_schema_v1_5(path: str | Path) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(
            contract_json_schema_v1_5(), indent=2, sort_keys=True, ensure_ascii=False
        )
        + "\n",
        encoding="utf-8",
    )


__all__ = [
    "CONTRACT_SCHEMA_ID",
    "canonical_envelope_sha256",
    "canonical_json_bytes",
    "canonical_payload_sha256",
    "canonical_sha256",
    "contract_json_schema_v1_5",
    "file_sha256",
    "to_primitive",
    "validate_contract_json_v1_5",
    "write_contract_json_schema_v1_5",
]
