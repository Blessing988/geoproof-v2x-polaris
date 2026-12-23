from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from tools.derive_polaris_fraction_selection import derive


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_derivation_selects_each_component_and_binds_parent(tmp_path: Path) -> None:
    selected = tmp_path / "parent.jsonl"
    rows = [
        {
            "component_id": component,
            "dataset_id": dataset,
            "split": "train",
            "native_key": ["train", index],
        }
        for component, dataset in (("a", "family-a"), ("b", "family-b"))
        for index in range(10)
    ]
    selected.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "schema": "geoproof.polaris_dataset_transfer.v1",
                "status": "PREPARED",
                "samples_manifest_sha256": _sha256(selected),
                "selected_component_sample_count": 20,
                "source_code_sha": "a" * 40,
                "components": [
                    {
                        "component_id": "a",
                        "dataset_id": "family-a",
                        "population_samples": 20,
                        "selected_samples": 10,
                    },
                    {
                        "component_id": "b",
                        "dataset_id": "family-b",
                        "population_scenes_after_integrity_exclusions": 19,
                        "selected_samples": 10,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    validation = tmp_path / "validation.json"
    validation.write_text(
        json.dumps(
            {
                "status": "VERIFIED",
                "all_source_sha256_matched": True,
                "all_selected_canonical_scenes_loaded": True,
                "selected_component_sample_count": 20,
            }
        ),
        encoding="utf-8",
    )
    output = tmp_path / "derived"
    receipt = derive(
        parent_manifest_path=manifest,
        parent_selected_path=selected,
        parent_validation_path=validation,
        fraction=0.1,
        output_root=output,
    )
    assert receipt["selected_samples"] == math.ceil(20 * 0.1) + math.ceil(19 * 0.1)
    derived_rows = [
        json.loads(line)
        for line in (output / "selected_samples.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert {row["component_id"] for row in derived_rows} == {"a", "b"}
    assert len(
        {
            (row["component_id"], tuple(row["native_key"]))
            for row in derived_rows
        }
    ) == len(derived_rows)
    derived_manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert derived_manifest["samples_manifest_sha256"] == _sha256(
        output / "selected_samples.jsonl"
    )
    assert derived_manifest["derivation"]["parent_validation_sha256"] == _sha256(
        validation
    )
