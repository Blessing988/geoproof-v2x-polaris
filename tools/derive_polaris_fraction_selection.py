#!/usr/bin/env python3
"""Derive a smaller, stratified Polaris selection from a verified parent pool."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Mapping, Sequence


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _population(component: Mapping[str, object]) -> int:
    for key in ("population_samples", "population_scenes_after_integrity_exclusions"):
        value = component.get(key)
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            return value
    raise ValueError(f"component has no positive represented population: {component!r}")


def _evenly_spaced(rows: Sequence[Mapping[str, object]], count: int) -> list[Mapping[str, object]]:
    if count <= 0 or count > len(rows):
        raise ValueError("derived selection count is outside the parent pool")
    indices = [((2 * ordinal + 1) * len(rows)) // (2 * count) for ordinal in range(count)]
    if len(indices) != len(set(indices)):
        raise ValueError("evenly-spaced selection produced duplicate parent indices")
    return [rows[index] for index in indices]


def derive(
    *,
    parent_manifest_path: Path,
    parent_selected_path: Path,
    parent_validation_path: Path,
    fraction: float,
    output_root: Path,
) -> Mapping[str, object]:
    if not 0.0 < fraction <= 1.0:
        raise ValueError("fraction must be in (0, 1]")
    parent_manifest = json.loads(parent_manifest_path.read_text(encoding="utf-8"))
    parent_validation = json.loads(parent_validation_path.read_text(encoding="utf-8"))
    if (
        parent_manifest.get("schema") != "geoproof.polaris_dataset_transfer.v1"
        or parent_manifest.get("status") != "PREPARED"
        or parent_validation.get("status") != "VERIFIED"
        or parent_validation.get("all_source_sha256_matched") is not True
        or parent_validation.get("all_selected_canonical_scenes_loaded") is not True
        or parent_manifest.get("samples_manifest_sha256") != _sha256(parent_selected_path)
        or parent_manifest.get("selected_component_sample_count")
        != parent_validation.get("selected_component_sample_count")
    ):
        raise ValueError("parent Polaris selection is not a bound verified pool")

    rows_by_component: dict[str, list[Mapping[str, object]]] = {}
    with parent_selected_path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            row = json.loads(line)
            component_id = row.get("component_id") if isinstance(row, Mapping) else None
            if not isinstance(component_id, str) or not component_id:
                raise ValueError(f"invalid parent selection row {line_number}")
            rows_by_component.setdefault(component_id, []).append(row)

    parent_components = {
        str(row["component_id"]): row
        for row in parent_manifest.get("components", ())
        if isinstance(row, Mapping)
    }
    if set(parent_components) != set(rows_by_component):
        raise ValueError("parent component declarations differ from selected rows")

    selected_rows: list[Mapping[str, object]] = []
    derived_components: list[Mapping[str, object]] = []
    represented_count = 0
    for component_id, component in parent_components.items():
        population = _population(component)
        quota = math.ceil(population * fraction)
        parent_rows = rows_by_component[component_id]
        if len(parent_rows) != int(component["selected_samples"]):
            raise ValueError(f"parent selected count differs: {component_id}")
        component_rows = _evenly_spaced(parent_rows, quota)
        selected_rows.extend(component_rows)
        represented_count += population
        derived_components.append(
            {
                "component_id": component_id,
                "dataset_id": component.get("dataset_id"),
                "population_samples": population,
                "selected_samples": quota,
                "selected_population_fraction": quota / population,
                "selection": "evenly_spaced_from_verified_parent_pool_v1",
            }
        )

    output_root.mkdir(parents=True, exist_ok=False)
    selected_path = output_root / "selected_samples.jsonl"
    with selected_path.open("x", encoding="utf-8", newline="\n") as stream:
        for row in selected_rows:
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
    selected_sha256 = _sha256(selected_path)
    selected_count = len(selected_rows)
    source_code_sha = str(parent_manifest["source_code_sha"])
    parent_manifest_sha256 = _sha256(parent_manifest_path)
    parent_validation_sha256 = _sha256(parent_validation_path)
    parent_selection_sha256 = _sha256(parent_selected_path)

    manifest = {
        "schema": "geoproof.polaris_dataset_transfer.v1",
        "status": "PREPARED",
        "purpose": "derived stratified dataset-fraction training traversal",
        "fraction_requested": fraction,
        "selected_component_sample_count": selected_count,
        "represented_component_population_count": represented_count,
        "selected_population_fraction": selected_count / represented_count,
        "samples_manifest_sha256": selected_sha256,
        "source_code_sha": source_code_sha,
        "components": derived_components,
        "derivation": {
            "policy_id": "geoproof.polaris.verified_parent_even_spread_fraction.v1",
            "parent_manifest_sha256": parent_manifest_sha256,
            "parent_validation_sha256": parent_validation_sha256,
            "parent_selection_sha256": parent_selection_sha256,
            "payload_files_reused_without_mutation": True,
        },
    }
    manifest_path = output_root / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    validation = {
        "status": "VERIFIED",
        "all_source_sha256_matched": True,
        "all_selected_canonical_scenes_loaded": True,
        "selected_component_sample_count": selected_count,
        "source_code_sha": source_code_sha,
        "components": [
            {
                "component_id": row["component_id"],
                "canonical_scenes_verified": row["selected_samples"],
            }
            for row in derived_components
        ],
        "derivation": {
            **manifest["derivation"],
            "derived_manifest_sha256": _sha256(manifest_path),
            "derived_selection_sha256": selected_sha256,
            "verification_inherited_from_parent_subset": True,
        },
    }
    validation_path = output_root / "validation.json"
    validation_path.write_text(
        json.dumps(validation, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    receipt = {
        "selected_samples": selected_count,
        "represented_samples": represented_count,
        "selected_fraction_percent": 100.0 * selected_count / represented_count,
        "selected_samples_sha256": selected_sha256,
        "manifest_sha256": _sha256(manifest_path),
        "validation_sha256": _sha256(validation_path),
        "output_root": output_root.resolve().as_posix(),
    }
    (output_root / "derivation_receipt.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return receipt


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent-manifest", type=Path, required=True)
    parser.add_argument("--parent-selected-samples", type=Path, required=True)
    parser.add_argument("--parent-validation", type=Path, required=True)
    parser.add_argument("--fraction", type=float, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    return parser


def main() -> None:
    arguments = _parser().parse_args()
    receipt = derive(
        parent_manifest_path=arguments.parent_manifest,
        parent_selected_path=arguments.parent_selected_samples,
        parent_validation_path=arguments.parent_validation,
        fraction=arguments.fraction,
        output_root=arguments.output_root,
    )
    print(json.dumps(receipt, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
