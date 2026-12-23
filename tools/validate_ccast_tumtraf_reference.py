from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
from typing import Any, Mapping, Sequence
from zipfile import ZipFile

from geoproof.adapters.tumtraf_v2x import DEVKIT_COMMIT, _auxiliary_artifact_sha256
from geoproof.exceptions import ContractValidationError


FORMAT_ID = "geoproof.ccast_tumtraf_reference_preflight.v0.2"
OVERLAY_PATH = (
    Path(__file__).resolve().parents[1]
    / "metadata"
    / "integrity_overrides"
    / "tumtraf_official_auxiliary_assets_v1.json"
)


def _git_text(checkout: Path, *arguments: str) -> str:
    result = subprocess.run(
        ("git", "-c", f"safe.directory={checkout}", "-C", str(checkout), *arguments),
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _require_mapping(value: object, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ContractValidationError(f"{label} must be a JSON object")
    return value


def _asset_rows(overlay: Mapping[str, Any]) -> tuple[Mapping[str, Any], ...]:
    camera_rows = overlay.get("camera_calibration_assets")
    if not isinstance(camera_rows, list):
        raise ContractValidationError("TUMTraf camera calibration asset list is missing")
    rows = tuple(_require_mapping(row, "TUMTraf camera calibration asset") for row in camera_rows)
    return rows + (_require_mapping(overlay.get("hd_map_asset"), "TUMTraf HD-map asset"),)


def _authenticate_checkout(
    checkout: Path,
    expected_paths: set[Path],
    *,
    allow_materialized_snapshot: bool,
) -> dict[str, Any]:
    git_metadata = checkout / ".git"
    if git_metadata.exists():
        try:
            commit = _git_text(checkout, "rev-parse", "HEAD")
            status = _git_text(checkout, "status", "--porcelain")
        except (OSError, subprocess.CalledProcessError) as error:
            raise ContractValidationError(
                f"Pinned TUMTraf devkit checkout cannot be authenticated: {checkout}"
            ) from error
        if commit != DEVKIT_COMMIT:
            raise ContractValidationError(
                f"Pinned TUMTraf devkit commit mismatch: {commit} != {DEVKIT_COMMIT}"
            )
        if status:
            raise ContractValidationError("Pinned TUMTraf devkit checkout is not clean")
        return {
            "devkit_commit": commit,
            "devkit_clean": True,
            "devkit_git_metadata_present": True,
            "materialized_snapshot_exact": False,
            "reference_authentication_mode": "clean_git_checkout_v1",
        }

    if not allow_materialized_snapshot:
        raise ContractValidationError(
            f"Pinned TUMTraf devkit checkout cannot be authenticated without Git metadata: "
            f"{checkout}"
        )

    observed_paths: set[Path] = set()
    for path in checkout.rglob("*"):
        if path.is_symlink():
            raise ContractValidationError(
                f"Materialized TUMTraf snapshot contains a symbolic link: {path}"
            )
        if path.is_file():
            observed_paths.add(path.relative_to(checkout))
        elif not path.is_dir():
            raise ContractValidationError(
                f"Materialized TUMTraf snapshot contains a special entry: {path}"
            )
    if observed_paths != expected_paths:
        missing = sorted(path.as_posix() for path in expected_paths - observed_paths)
        extra = sorted(path.as_posix() for path in observed_paths - expected_paths)
        raise ContractValidationError(
            "Materialized TUMTraf snapshot file set mismatch: "
            f"missing={missing}, extra={extra}"
        )
    return {
        "devkit_commit": DEVKIT_COMMIT,
        "devkit_clean": None,
        "devkit_git_metadata_present": False,
        "materialized_snapshot_exact": True,
        "reference_authentication_mode": "exact_overlay_asset_snapshot_v1",
    }


def validate_reference(
    reference_root: Path,
    *,
    allow_materialized_snapshot: bool = False,
) -> dict[str, Any]:
    reference_root = reference_root.resolve()
    checkout = reference_root / "tum_devkit"
    if not checkout.is_dir():
        raise ContractValidationError(f"Pinned TUMTraf devkit checkout is missing: {checkout}")
    overlay_bytes = OVERLAY_PATH.read_bytes()
    overlay = _require_mapping(json.loads(overlay_bytes), "TUMTraf auxiliary overlay")
    official_root = _require_mapping(
        overlay.get("official_auxiliary_root"), "TUMTraf official auxiliary root"
    )
    if official_root.get("commit") != DEVKIT_COMMIT:
        raise ContractValidationError("TUMTraf auxiliary overlay commit binding changed")

    rows = _asset_rows(overlay)
    expected_paths = {Path(str(row.get("path", ""))) for row in rows}
    authentication = _authenticate_checkout(
        checkout,
        expected_paths,
        allow_materialized_snapshot=allow_materialized_snapshot,
    )

    assets: list[dict[str, Any]] = []
    for row in rows:
        relative = Path(str(row.get("path", "")))
        expected = str(row.get("sha256", ""))
        if relative.is_absolute() or ".." in relative.parts or len(expected) != 64:
            raise ContractValidationError("TUMTraf auxiliary overlay contains an invalid asset row")
        path = checkout / relative
        if not path.is_file() or path.stat().st_size <= 0:
            raise ContractValidationError(f"Required TUMTraf auxiliary asset is missing: {path}")
        observed = _auxiliary_artifact_sha256(path)
        if observed != expected:
            raise ContractValidationError(
                f"TUMTraf auxiliary digest mismatch for {relative}: {observed} != {expected}"
            )
        member = row.get("member")
        if member is not None:
            with ZipFile(path) as archive:
                if str(member) not in archive.namelist():
                    raise ContractValidationError(
                        f"TUMTraf auxiliary archive member is missing: {relative}!{member}"
                    )
        assets.append(
            {
                "path": relative.as_posix(),
                "sha256": observed,
                "size_bytes": path.stat().st_size,
                "archive_member": member,
            }
        )

    return {
        "format_id": FORMAT_ID,
        "status": "pass",
        "reference_root": str(reference_root),
        "devkit_checkout": str(checkout),
        **authentication,
        "overlay_path": str(OVERLAY_PATH),
        "overlay_sha256": hashlib.sha256(overlay_bytes).hexdigest(),
        "asset_count": len(assets),
        "assets": assets,
        "raw_dataset_mutation": False,
        "training_authorized": False,
    }


def _write_receipt(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Authenticate the CCAST TUMTraf devkit checkout")
    parser.add_argument("--reference-root", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument(
        "--allow-materialized-snapshot",
        action="store_true",
        help=(
            "accept an exact asset-only snapshot without Git metadata; every regular file must "
            "be declared by the pinned integrity overlay"
        ),
    )
    return parser


def main(arguments: Sequence[str] | None = None) -> None:
    parsed = _parser().parse_args(arguments)
    payload = validate_reference(
        parsed.reference_root,
        allow_materialized_snapshot=parsed.allow_materialized_snapshot,
    )
    _write_receipt(parsed.receipt, payload)
    print(json.dumps(payload, sort_keys=True))


if __name__ == "__main__":
    main()
