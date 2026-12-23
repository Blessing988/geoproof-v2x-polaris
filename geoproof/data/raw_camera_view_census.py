"""Independent raw camera-view completeness evidence for bounded visual QA.

The canonical adapters decide how a native sample is represented.  That is
not, by itself, evidence that every camera published for the same raw sample
was represented.  This module therefore re-opens the selected release
metadata and inspects the immediately associated raw directory structure.  It
then compares the resulting native view inventory with the adapter-emitted
``SensorObservation`` objects.

Every supported layout has an explicit rule below.  There is deliberately no
fallback based on a fuzzy filename search: an unknown dataset/component/layout
is a blocking census error rather than a false pass.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Mapping, Sequence
from urllib.parse import unquote, urlparse

from geoproof.contracts.v1_5 import SensorModality
from geoproof.exceptions import ContractValidationError, MetadataDecodingError
from geoproof.metadata.safe_yaml import load_bounded_yaml


RAW_CAMERA_VIEW_CENSUS_SCHEMA = "geoproof.raw_camera_view_census.v1"
RAW_CAMERA_VIEW_CENSUS_POLICY = (
    "selected-raw-metadata-and-directory-to-adapter-camera-bijection-v1"
)

_OPENCOOD_CAMERAS = ("camera0", "camera1", "camera2", "camera3")
_V2XREAL_CAMERAS = ("cam1", "cam2", "cam3", "cam4")
_V2XREAL_MANDATORY_CAMERAS = frozenset(("cam1", "cam2"))
_V2XREAL_ALIAS_SCENARIO = "2023-04-04-15-58-18_30_0"
_V2XREAL_ALIAS_AGENT = "2"
_V2XREAL_ALIAS_FRAMES = frozenset(("000142", "000143"))
_V2XREAL_ALIAS_DECLARATION = ",".join(
    f"{camera}_left->{camera}" for camera in _V2XREAL_CAMERAS
)
_TUMTRAF_INFRASTRUCTURE_AGENT = "s110_infrastructure"
_TUMTRAF_VEHICLE_AGENT = "vehicle"
_TUMTRAF_INFRASTRUCTURE_CAMERAS = (
    "s110_camera_basler_south1_8mm",
    "s110_camera_basler_south2_8mm",
    "s110_camera_basler_north_8mm",
    "s110_camera_basler_east_8mm",
)
_TUMTRAF_VEHICLE_CAMERAS = ("vehicle_camera_basler_16mm",)
_TUMTRAF_CAMERAS = (
    *_TUMTRAF_INFRASTRUCTURE_CAMERAS,
    *_TUMTRAF_VEHICLE_CAMERAS,
)
_TUMTRAF_TIMESTAMPED_IMAGE = re.compile(
    r"^(?P<seconds>\d+)_(?P<nanoseconds>\d{9})_(?P<sensor>.+)\.jpg$"
)
_MAX_JSON_METADATA_BYTES = 256 * 1024 * 1024
_MAX_BOUNDED_MATCHES = 64

_SUPPORTED_COMPONENTS = frozenset(
    {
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
    }
)
_EXPECTED_LAYOUT_BY_COMPONENT = {
    "v2xset_multimodal_train": "v2xset.opencood.release.v1",
    "opv2v_multimodal_train": "opv2v.opencood.release.v1",
    "v2v4real_lidar_train": "v2v4real.opencood.lidar_only.observed.v1",
    "v2x_real_vc_train": "v2xreal.lidar_cameras.release.v1",
    "v2x_real_ic_train": "v2xreal.lidar_cameras.release.v1",
    "v2x_real_v2v_train": "v2xreal.lidar_cameras.release.v1",
    "v2x_real_i2i_train": "v2xreal.lidar_cameras.release.v1",
    "dair_c_lidar_train": "dair_v2x.c.extracted_product.v1",
    "dair_c_camera_train": "dair_v2x.c.extracted_product.v1",
    "dair_c_multimodal_train": "dair_v2x.c.extracted_product.v1",
    "dair_i_multimodal_train": "dair_v2x.i.extracted_product.v1",
    "dair_v_multimodal_train": "dair_v2x.v.extracted_product.v1",
    "spd_multimodal_train": "v2x_seq.spd.extracted_products.v1",
    "tumtraf_multimodal_train": (
        "tumtraf_v2x.r4.raw_openlabel_with_official_aux.v1"
    ),
}


class _DuplicateJSONMemberError(ValueError):
    def __init__(self, key: str) -> None:
        super().__init__(key)
        self.key = key


def _reject_duplicate_json_members(
    pairs: list[tuple[str, Any]],
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise _DuplicateJSONMemberError(key)
        result[key] = value
    return result


@dataclass(frozen=True, slots=True)
class _LoadedMetadata:
    path: Path
    value: Any
    sha256: str
    size_bytes: int


@dataclass(frozen=True, slots=True)
class _RawView:
    agent_id: str
    logical_view_id: str
    metadata_key: str | None
    metadata_declared: bool
    metadata_reference: str | None
    payload_path: Path
    required: bool
    state: str
    association_rule: str


def _enum_value(value: object) -> str:
    return str(getattr(value, "value", value))


def _error(
    errors: list[dict[str, object]],
    code: str,
    message: str,
    **evidence: object,
) -> None:
    errors.append({"code": code, "message": message, **evidence})


def _safe_segment(
    raw: object,
    *,
    field: str,
    errors: list[dict[str, object]],
) -> str | None:
    value = str(raw) if raw is not None else ""
    if (
        not value
        or value in {".", ".."}
        or Path(value).name != value
        or "/" in value
        or "\\" in value
    ):
        _error(
            errors,
            "raw_camera_census_invalid_identity_segment",
            f"Raw {field} is not one safe path segment",
            field=field,
            observed=value,
        )
        return None
    return value


def _uri_path(reference: str) -> Path | None:
    parsed = urlparse(reference)
    if parsed.scheme and parsed.scheme != "file":
        return None
    raw = unquote(parsed.path if parsed.scheme == "file" else reference.split("#", 1)[0])
    raw = raw.split("?", 1)[0]
    return Path(raw) if raw else None


def _resolved_below_root(reference: str, root: Path) -> Path | None:
    raw = _uri_path(reference)
    if raw is None:
        return None
    candidate = raw.resolve() if raw.is_absolute() else (root / raw).resolve()
    try:
        candidate.relative_to(root.resolve())
    except ValueError:
        return None
    return candidate


def _relative(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def _file_state(path: Path) -> tuple[str, int | None]:
    try:
        stat = path.stat()
    except OSError:
        return "absent", None
    if not path.is_file():
        return "not_a_file", int(stat.st_size)
    if stat.st_size <= 0:
        return "empty", int(stat.st_size)
    return "present", int(stat.st_size)


def _metadata_evidence(metadata: _LoadedMetadata, root: Path) -> dict[str, object]:
    return {
        "relative_path": _relative(metadata.path, root),
        "size_bytes": metadata.size_bytes,
        "sha256": metadata.sha256,
    }


def _bounded_glob(
    directory: Path,
    pattern: str,
    *,
    errors: list[dict[str, object]],
    agent_id: str,
) -> tuple[Path, ...]:
    try:
        matches = tuple(sorted(directory.glob(pattern), key=lambda item: item.name))
    except OSError as error:
        _error(
            errors,
            "raw_camera_census_directory_inspection_failed",
            "Raw camera directory could not be inspected",
            agent_id=agent_id,
            directory=str(directory),
            detail=str(error),
        )
        return ()
    if len(matches) > _MAX_BOUNDED_MATCHES:
        _error(
            errors,
            "raw_camera_census_match_bound_exceeded",
            "Same-frame raw camera match count exceeds the closed census bound",
            agent_id=agent_id,
            directory=str(directory),
            pattern=pattern,
            observed_count=len(matches),
            maximum_count=_MAX_BOUNDED_MATCHES,
        )
    return matches[:_MAX_BOUNDED_MATCHES]


class RawCameraViewCensus:
    """Cache-aware, read-only camera census for selected physical scenes."""

    def __init__(self) -> None:
        self._json_cache: dict[Path, _LoadedMetadata] = {}
        self._yaml_cache: dict[Path, _LoadedMetadata] = {}

    def _load_json(
        self,
        path: Path,
        *,
        errors: list[dict[str, object]],
        description: str,
    ) -> _LoadedMetadata | None:
        source = path.resolve()
        cached = self._json_cache.get(source)
        if cached is not None:
            return cached
        try:
            payload = source.read_bytes()
            if not payload or len(payload) > _MAX_JSON_METADATA_BYTES:
                raise ValueError(
                    f"JSON byte count {len(payload)} is outside 1..{_MAX_JSON_METADATA_BYTES}"
                )
            value = json.loads(
                payload,
                object_pairs_hook=_reject_duplicate_json_members,
            )
        except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as error:
            _error(
                errors,
                "raw_camera_census_metadata_unreadable",
                f"{description} could not be decoded under the bounded JSON policy",
                metadata_path=str(source),
                detail=str(error),
            )
            return None
        result = _LoadedMetadata(
            path=source,
            value=value,
            sha256=hashlib.sha256(payload).hexdigest(),
            size_bytes=len(payload),
        )
        self._json_cache[source] = result
        return result

    def _load_yaml(
        self,
        path: Path,
        *,
        errors: list[dict[str, object]],
        description: str,
    ) -> _LoadedMetadata | None:
        source = path.resolve()
        cached = self._yaml_cache.get(source)
        if cached is not None:
            return cached
        try:
            decoded = load_bounded_yaml(source)
        except (MetadataDecodingError, OSError) as error:
            _error(
                errors,
                "raw_camera_census_metadata_unreadable",
                f"{description} could not be decoded under the bounded YAML policy",
                metadata_path=str(source),
                detail=str(error),
            )
            return None
        result = _LoadedMetadata(
            path=source,
            value=decoded.value,
            sha256=decoded.source_sha256,
            size_bytes=decoded.source_bytes,
        )
        self._yaml_cache[source] = result
        return result

    @staticmethod
    def _primary_root(
        release_roots: Mapping[str, Path],
        *,
        errors: list[dict[str, object]],
    ) -> Path | None:
        candidates = tuple(
            Path(path).resolve()
            for role, path in release_roots.items()
            if role
            in {
                "authoritative_release",
                "spd_trainval_extraction",
                "tumtraf_r4_raw_split_tree",
            }
        )
        if len(candidates) != 1:
            _error(
                errors,
                "raw_camera_census_primary_root_ambiguous",
                "Exactly one raw camera release root is required",
                release_root_roles=sorted(release_roots),
            )
            return None
        return candidates[0]

    def audit_scene(
        self,
        scene: object,
        binding: object,
        *,
        release_roots: Mapping[str, Path],
    ) -> dict[str, object]:
        """Return exact raw/emitted view evidence for one selected scene."""

        errors: list[dict[str, object]] = []
        component_id = str(getattr(binding, "component_id", ""))
        dataset_id = str(getattr(binding, "dataset_id", ""))
        profile = str(getattr(binding, "profile", ""))
        raw_layout_id = str(scene.provenance.dataset.raw_layout_variant.layout_id)
        if component_id not in _SUPPORTED_COMPONENTS:
            _error(
                errors,
                "raw_camera_census_unsupported_component",
                "No exact raw camera census policy is registered for this component",
                component_id=component_id,
                dataset_id=dataset_id,
                profile=profile,
            )
        elif raw_layout_id != _EXPECTED_LAYOUT_BY_COMPONENT[component_id]:
            _error(
                errors,
                "raw_camera_census_layout_mismatch",
                "Selected scene raw layout is not the exact registered camera census layout",
                component_id=component_id,
                expected_layout_id=_EXPECTED_LAYOUT_BY_COMPONENT[component_id],
                observed_layout_id=raw_layout_id,
            )
        root = self._primary_root(release_roots, errors=errors)
        agent_rows: list[dict[str, object]] = []
        raw_agent_inventory: dict[str, object] | None = None
        semantics = "unsupported"
        route = "include_raw_available_views"
        if root is not None and component_id in _SUPPORTED_COMPONENTS:
            raw_agent_inventory = self._raw_agent_inventory(
                scene,
                component_id=component_id,
                root=root,
                errors=errors,
            )
            if component_id in {
                "v2xset_multimodal_train",
                "opv2v_multimodal_train",
            }:
                semantics = "opencood_fixed_four_same_frame_png_views"
                agent_rows = self._opencood_agents(
                    scene,
                    root=root,
                    expected_camera_ids=_OPENCOOD_CAMERAS,
                    route=route,
                    errors=errors,
                )
            elif component_id == "v2v4real_lidar_train":
                semantics = "audited_v2v4real_lidar_only_no_camera_surface"
                route = "camera_surface_must_be_empty"
                agent_rows = self._opencood_agents(
                    scene,
                    root=root,
                    expected_camera_ids=(),
                    route=route,
                    errors=errors,
                )
            elif dataset_id == "V2X-Real":
                semantics = "v2xreal_role_dependent_cam1_cam4_jpeg_views"
                agent_rows = self._v2xreal_agents(
                    scene,
                    root=root,
                    route=route,
                    expected_profile=profile,
                    errors=errors,
                )
            elif component_id.startswith("dair_"):
                semantics = "dair_side_data_info_single_camera_view"
                if component_id == "dair_c_lidar_train":
                    route = "raw_views_intentionally_excluded_by_component_profile"
                agent_rows = self._dair_agents(
                    scene,
                    component_id=component_id,
                    root=root,
                    route=route,
                    errors=errors,
                )
            elif component_id == "spd_multimodal_train":
                semantics = "spd_side_data_info_single_camera_view"
                agent_rows = self._spd_agents(
                    scene, root=root, route=route, errors=errors
                )
            elif component_id == "tumtraf_multimodal_train":
                semantics = "tumtraf_openlabel_exact_five_image_associations"
                agent_rows = self._tumtraf_agents(
                    scene, root=root, route=route, errors=errors
                )

        raw_available_count = sum(
            len(row.get("raw_available_view_ids", ())) for row in agent_rows
        )
        emitted_count = sum(
            len(row.get("adapter_emitted_view_ids", ())) for row in agent_rows
        )
        return {
            "schema_version": RAW_CAMERA_VIEW_CENSUS_SCHEMA,
            "policy_id": RAW_CAMERA_VIEW_CENSUS_POLICY,
            "component_id": component_id,
            "dataset_id": dataset_id,
            "profile": profile,
            "raw_layout_id": raw_layout_id,
            "dataset_specific_semantics": semantics,
            "component_camera_route": route,
            "raw_available_view_count": raw_available_count,
            "adapter_emitted_view_count": emitted_count,
            "raw_agent_inventory": raw_agent_inventory,
            "agent_count": len(agent_rows),
            "agents": agent_rows,
            "errors": errors,
            "outcome": "pass" if not errors else "fail",
        }

    @staticmethod
    def _immediate_directory_names(
        directory: Path,
        *,
        errors: list[dict[str, object]],
    ) -> tuple[str, ...]:
        try:
            names = tuple(
                sorted(path.name for path in directory.iterdir() if path.is_dir())
            )
        except OSError as error:
            _error(
                errors,
                "raw_camera_census_agent_directory_inspection_failed",
                "Native scenario agent directory could not be inspected",
                directory=str(directory),
                detail=str(error),
            )
            return ()
        if len(names) > _MAX_BOUNDED_MATCHES:
            _error(
                errors,
                "raw_camera_census_agent_bound_exceeded",
                "Native scenario agent count exceeds the closed census bound",
                directory=str(directory),
                observed_count=len(names),
                maximum_count=_MAX_BOUNDED_MATCHES,
            )
        return names[:_MAX_BOUNDED_MATCHES]

    def _raw_agent_inventory(
        self,
        scene: object,
        *,
        component_id: str,
        root: Path,
        errors: list[dict[str, object]],
    ) -> dict[str, object]:
        raw = scene.provenance.raw_record_ids
        observed = tuple(sorted(str(agent.agent_id) for agent in scene.agents))
        inventory_rule: str
        native_all: tuple[str, ...]
        expected: tuple[str, ...]
        if component_id in {
            "v2xset_multimodal_train",
            "opv2v_multimodal_train",
            "v2v4real_lidar_train",
        } or component_id.startswith("v2x_real_"):
            split = _safe_segment(
                raw.get("native_split", scene.split),
                field="native_split",
                errors=errors,
            )
            scenario = _safe_segment(
                raw.get("scenario_id"), field="scenario_id", errors=errors
            )
            if split is None or scenario is None:
                native_all = ()
            else:
                native_all = self._immediate_directory_names(
                    root / split / scenario,
                    errors=errors,
                )
            if component_id.startswith("v2x_real_"):
                mode = str(raw.get("dataset_mode", ""))
                try:
                    signed = {agent_id: int(agent_id) for agent_id in native_all}
                except ValueError:
                    signed = {}
                    _error(
                        errors,
                        "raw_camera_census_v2xreal_unsigned_agent_directory",
                        "V2X-Real native agent directories are not signed integers",
                        native_agent_ids=list(native_all),
                    )
                expected = tuple(
                    sorted(
                        agent_id
                        for agent_id, value in signed.items()
                        if mode in {"vc", "ic"}
                        or mode == "v2v"
                        and value >= 0
                        or mode == "i2i"
                        and value < 0
                    )
                )
                inventory_rule = (
                    "all immediate signed-agent directories for VC/IC; nonnegative "
                    "only for V2V; negative only for I2I"
                )
            else:
                expected = native_all
                inventory_rule = "all immediate native scenario agent directories"
        elif component_id.startswith("dair_c_") or component_id == "spd_multimodal_train":
            native_all = ("infrastructure", "vehicle")
            expected = native_all
            inventory_rule = "exact cooperative side data_info products"
        elif component_id == "dair_i_multimodal_train":
            native_all = ("infrastructure",)
            expected = native_all
            inventory_rule = "exact DAIR-I single-side product"
        elif component_id == "dair_v_multimodal_train":
            native_all = ("vehicle",)
            expected = native_all
            inventory_rule = "exact DAIR-V single-side product"
        elif component_id == "tumtraf_multimodal_train":
            native_all = (_TUMTRAF_INFRASTRUCTURE_AGENT, _TUMTRAF_VEHICLE_AGENT)
            expected = native_all
            inventory_rule = "exact R4 physical infrastructure and vehicle agents"
        else:
            native_all = ()
            expected = ()
            inventory_rule = "unsupported"
        if observed != tuple(sorted(expected)):
            _error(
                errors,
                "raw_camera_census_adapter_agent_set_mismatch",
                "Adapter agent set differs from the independently selected native agent inventory",
                native_all_agent_ids=list(native_all),
                expected_selected_agent_ids=list(expected),
                adapter_agent_ids=list(observed),
                inventory_rule=inventory_rule,
            )
        return {
            "inventory_rule": inventory_rule,
            "native_all_agent_ids": list(native_all),
            "expected_selected_agent_ids": list(expected),
            "adapter_agent_ids": list(observed),
            "exact_match": observed == tuple(sorted(expected)),
        }

    def _opencood_agents(
        self,
        scene: object,
        *,
        root: Path,
        expected_camera_ids: Sequence[str],
        route: str,
        errors: list[dict[str, object]],
    ) -> list[dict[str, object]]:
        raw = scene.provenance.raw_record_ids
        split = _safe_segment(
            raw.get("native_split", scene.split), field="native_split", errors=errors
        )
        scenario = _safe_segment(
            raw.get("scenario_id"), field="scenario_id", errors=errors
        )
        frame = _safe_segment(
            raw.get("frame_token"), field="frame_token", errors=errors
        )
        if split is None or scenario is None or frame is None:
            return []
        rows: list[dict[str, object]] = []
        for agent in scene.agents:
            agent_id = _safe_segment(agent.agent_id, field="agent_id", errors=errors)
            if agent_id is None:
                continue
            agent_root = root / split / scenario / agent_id
            metadata_path = agent_root / f"{frame}.yaml"
            metadata = self._load_yaml(
                metadata_path,
                errors=errors,
                description="OpenCOOD same-agent frame metadata",
            )
            value = metadata.value if metadata is not None else None
            mapping = value if isinstance(value, Mapping) else {}
            if metadata is not None and not isinstance(value, Mapping):
                _error(
                    errors,
                    "raw_camera_census_metadata_not_mapping",
                    "OpenCOOD frame metadata is not a mapping",
                    agent_id=agent_id,
                    metadata_path=str(metadata_path),
                )
            raw_matches = _bounded_glob(
                agent_root,
                f"{frame}_camera*",
                errors=errors,
                agent_id=agent_id,
            )
            expected_names = {
                f"{frame}_{camera_id}.png" for camera_id in expected_camera_ids
            }
            unexpected_files = tuple(
                _relative(path, root)
                for path in raw_matches
                if path.name not in expected_names
            )
            unexpected_keys = tuple(
                sorted(
                    str(key)
                    for key in mapping
                    if isinstance(key, str)
                    and re.fullmatch(r"camera\d+", key)
                    and key not in expected_camera_ids
                )
            )
            if unexpected_files or unexpected_keys:
                _error(
                    errors,
                    "raw_camera_census_unexpected_opencood_view",
                    "OpenCOOD metadata/directory contains a camera outside the exact component surface",
                    agent_id=agent_id,
                    unexpected_metadata_keys=list(unexpected_keys),
                    unexpected_files=list(unexpected_files),
                )
            views: list[_RawView] = []
            for camera_id in expected_camera_ids:
                path = agent_root / f"{frame}_{camera_id}.png"
                declared = isinstance(mapping.get(camera_id), Mapping)
                file_state, _size = _file_state(path)
                state = "present" if declared and file_state == "present" else "missing_or_incomplete"
                if state != "present":
                    _error(
                        errors,
                        "raw_camera_census_required_opencood_view_missing",
                        "Required same-frame OpenCOOD camera metadata/payload pair is incomplete",
                        agent_id=agent_id,
                        logical_view_id=camera_id,
                        metadata_declared=declared,
                        payload_state=file_state,
                    )
                views.append(
                    _RawView(
                        agent_id=agent_id,
                        logical_view_id=camera_id,
                        metadata_key=camera_id,
                        metadata_declared=declared,
                        metadata_reference=None,
                        payload_path=path,
                        required=True,
                        state=state,
                        association_rule=(
                            "same agent/frame YAML cameraN mapping plus exact "
                            "<frame>_cameraN.png sibling"
                        ),
                    )
                )
            if not expected_camera_ids:
                present_camera_keys = tuple(
                    sorted(
                        str(key)
                        for key in mapping
                        if isinstance(key, str) and re.fullmatch(r"camera\d+", key)
                    )
                )
                if raw_matches or present_camera_keys:
                    _error(
                        errors,
                        "raw_camera_census_lidar_only_release_contains_camera",
                        "The registered V2V4Real LiDAR-only surface contains an unexpected camera",
                        agent_id=agent_id,
                        metadata_keys=list(present_camera_keys),
                        files=[_relative(path, root) for path in raw_matches],
                    )
            rows.append(
                self._reconcile_agent(
                    agent,
                    views=views,
                    root=root,
                    route=route,
                    metadata=(
                        _metadata_evidence(metadata, root) if metadata is not None else None
                    ),
                    unexpected_raw_artifacts=unexpected_files,
                    errors=errors,
                )
            )
        return rows

    def _v2xreal_agents(
        self,
        scene: object,
        *,
        root: Path,
        route: str,
        expected_profile: str,
        errors: list[dict[str, object]],
    ) -> list[dict[str, object]]:
        raw = scene.provenance.raw_record_ids
        split = _safe_segment(raw.get("native_split", scene.split), field="native_split", errors=errors)
        scenario = _safe_segment(raw.get("scenario_id"), field="scenario_id", errors=errors)
        frame = _safe_segment(raw.get("frame_token"), field="frame_token", errors=errors)
        mode_by_profile = {
            "vc_multimodal": "vc",
            "ic_multimodal": "ic",
            "v2v_multimodal": "v2v",
            "i2i_multimodal": "i2i",
        }
        observed_mode = str(raw.get("dataset_mode", ""))
        expected_mode = mode_by_profile.get(expected_profile)
        if observed_mode != expected_mode:
            _error(
                errors,
                "raw_camera_census_v2xreal_mode_mismatch",
                "V2X-Real scene mode differs from the frozen component profile",
                observed_mode=observed_mode,
                expected_mode=expected_mode,
                profile=expected_profile,
            )
        if split is None or scenario is None or frame is None:
            return []
        roles = tuple(_enum_value(agent.role) for agent in scene.agents)
        role_set = set(roles)
        topology_valid = (
            expected_mode == "vc"
            and "vehicle" in role_set
            and role_set.issubset({"vehicle", "infrastructure"})
            or expected_mode == "ic"
            and "infrastructure" in role_set
            and role_set.issubset({"vehicle", "infrastructure"})
            or expected_mode == "v2v"
            and role_set == {"vehicle"}
            and len(roles) >= 1
            or expected_mode == "i2i"
            and role_set == {"infrastructure"}
            and len(roles) >= 1
        )
        if not topology_valid:
            _error(
                errors,
                "raw_camera_census_v2xreal_mode_agent_topology_mismatch",
                "V2X-Real selected agents do not satisfy the native mode topology",
                observed_roles=list(roles),
                expected_mode=expected_mode,
            )
        approved_missing = self._approved_missing_paths(scene, root)
        rows: list[dict[str, object]] = []
        for agent in scene.agents:
            agent_id = _safe_segment(agent.agent_id, field="agent_id", errors=errors)
            if agent_id is None:
                continue
            agent_root = root / split / scenario / agent_id
            metadata_path = agent_root / f"{frame}.yaml"
            metadata = self._load_yaml(
                metadata_path,
                errors=errors,
                description="V2X-Real same-agent frame metadata",
            )
            value = metadata.value if metadata is not None else None
            mapping = value if isinstance(value, Mapping) else {}
            if metadata is not None and not isinstance(value, Mapping):
                _error(
                    errors,
                    "raw_camera_census_metadata_not_mapping",
                    "V2X-Real frame metadata is not a mapping",
                    agent_id=agent_id,
                    metadata_path=str(metadata_path),
                )
            logical_keys = tuple(camera for camera in _V2XREAL_CAMERAS if camera in mapping)
            left_keys = tuple(
                f"{camera}_left"
                for camera in _V2XREAL_CAMERAS
                if f"{camera}_left" in mapping
            )
            alias_selector_matches = (
                split == "train"
                and scenario == _V2XREAL_ALIAS_SCENARIO
                and agent_id == _V2XREAL_ALIAS_AGENT
                and frame in _V2XREAL_ALIAS_FRAMES
                and raw.get("camera_key_aliases") == _V2XREAL_ALIAS_DECLARATION
            )
            if left_keys and (
                not alias_selector_matches
                or left_keys != tuple(f"{camera}_left" for camera in _V2XREAL_CAMERAS)
                or logical_keys
            ):
                _error(
                    errors,
                    "raw_camera_census_v2xreal_alias_not_authorized",
                    "V2X-Real _left camera keys do not match the exact approved singleton selector",
                    agent_id=agent_id,
                    logical_keys=list(logical_keys),
                    left_keys=list(left_keys),
                    alias_selector_matches=alias_selector_matches,
                )
            raw_matches = _bounded_glob(
                agent_root,
                f"{frame}_cam*",
                errors=errors,
                agent_id=agent_id,
            )
            expected_names = {f"{frame}_{camera}.jpeg" for camera in _V2XREAL_CAMERAS}
            unexpected_files = tuple(
                _relative(path, root)
                for path in raw_matches
                if path.name not in expected_names
            )
            unexpected_keys = tuple(
                sorted(
                    str(key)
                    for key in mapping
                    if isinstance(key, str)
                    and key.startswith("cam")
                    and key not in set(_V2XREAL_CAMERAS)
                    | {f"{camera}_left" for camera in _V2XREAL_CAMERAS}
                )
            )
            if unexpected_files or unexpected_keys:
                _error(
                    errors,
                    "raw_camera_census_unexpected_v2xreal_view",
                    "V2X-Real metadata/directory contains an unregistered camera view",
                    agent_id=agent_id,
                    unexpected_metadata_keys=list(unexpected_keys),
                    unexpected_files=list(unexpected_files),
                )
            views: list[_RawView] = []
            for camera in _V2XREAL_CAMERAS:
                metadata_key = f"{camera}_left" if alias_selector_matches else camera
                declared = isinstance(mapping.get(metadata_key), Mapping)
                path = agent_root / f"{frame}_{camera}.jpeg"
                payload_state, _size = _file_state(path)
                required = camera in _V2XREAL_MANDATORY_CAMERAS
                relative = _relative(path, root)
                if declared and payload_state == "present":
                    state = "present"
                elif not declared and payload_state == "absent" and not required:
                    state = "not_published_for_agent"
                elif relative in approved_missing:
                    state = "approved_missing_raw_asset"
                else:
                    state = "missing_or_incomplete"
                    _error(
                        errors,
                        "raw_camera_census_v2xreal_view_incomplete",
                        "V2X-Real camera metadata/payload availability is inconsistent",
                        agent_id=agent_id,
                        logical_view_id=camera,
                        metadata_key=metadata_key,
                        metadata_declared=declared,
                        payload_state=payload_state,
                        mandatory=required,
                    )
                views.append(
                    _RawView(
                        agent_id=agent_id,
                        logical_view_id=camera,
                        metadata_key=metadata_key,
                        metadata_declared=declared,
                        metadata_reference=None,
                        payload_path=path,
                        required=required,
                        state=state,
                        association_rule=(
                            "role-dependent raw cam1..cam4 YAML mapping plus exact "
                            "same-frame JPEG; optional cam3/cam4 may be absent as a pair"
                        ),
                    )
                )
            rows.append(
                self._reconcile_agent(
                    agent,
                    views=views,
                    root=root,
                    route=route,
                    metadata=(
                        _metadata_evidence(metadata, root) if metadata is not None else None
                    ),
                    unexpected_raw_artifacts=unexpected_files,
                    errors=errors,
                )
            )
        return rows

    @staticmethod
    def _approved_missing_paths(scene: object, root: Path) -> set[str]:
        result: set[str] = set()
        for item in scene.missing_raw_assets:
            if "camera" not in str(item.asset_kind).lower():
                continue
            path = _resolved_below_root(str(item.expected_ref), root)
            if path is not None:
                result.add(_relative(path, root))
        return result

    def _data_info_row(
        self,
        path: Path,
        *,
        frame_id: str,
        root: Path,
        description: str,
        errors: list[dict[str, object]],
    ) -> tuple[Mapping[str, Any] | None, dict[str, object] | None]:
        metadata = self._load_json(path, errors=errors, description=description)
        if metadata is None:
            return None, None
        if not isinstance(metadata.value, list):
            _error(
                errors,
                "raw_camera_census_data_info_not_array",
                f"{description} is not a JSON array",
                metadata_path=str(path),
            )
            return None, _metadata_evidence(metadata, root)
        matches: list[Mapping[str, Any]] = []
        for item in metadata.value:
            if not isinstance(item, Mapping):
                continue
            explicit = item.get("frame_id")
            pointcloud_path = item.get("pointcloud_path")
            identity = (
                str(explicit)
                if explicit is not None
                else Path(str(pointcloud_path)).stem
                if isinstance(pointcloud_path, str)
                else ""
            )
            if identity == frame_id:
                matches.append(item)
        if len(matches) != 1:
            _error(
                errors,
                "raw_camera_census_data_info_row_not_unique",
                "Selected side frame does not resolve to exactly one native data_info row",
                frame_id=frame_id,
                metadata_path=str(path),
                match_count=len(matches),
            )
            return None, _metadata_evidence(metadata, root)
        return matches[0], _metadata_evidence(metadata, root)

    def _dair_agents(
        self,
        scene: object,
        *,
        component_id: str,
        root: Path,
        route: str,
        errors: list[dict[str, object]],
    ) -> list[dict[str, object]]:
        raw = scene.provenance.raw_record_ids
        if component_id.startswith("dair_c_"):
            layouts = {
                "vehicle": (
                    "cooperative-vehicle-infrastructure/vehicle-side/data_info.json",
                    "cooperative-vehicle-infrastructure-vehicle-side-image",
                    raw.get("vehicle_frame_id"),
                ),
                "infrastructure": (
                    "cooperative-vehicle-infrastructure/infrastructure-side/data_info.json",
                    "cooperative-vehicle-infrastructure-infrastructure-side-image",
                    raw.get("infrastructure_frame_id"),
                ),
            }
            pair_evidence = self._cooperative_pair_evidence(
                root / "cooperative-vehicle-infrastructure/cooperative/data_info.json",
                root=root,
                row_index=raw.get("cooperative_data_info_index"),
                expected_frame_ids={
                    "vehicle_pointcloud_path": raw.get("vehicle_frame_id"),
                    "infrastructure_pointcloud_path": raw.get(
                        "infrastructure_frame_id"
                    ),
                },
                values_are_paths=True,
                description="DAIR-V2X-C cooperative data_info",
                errors=errors,
            )
        elif component_id == "dair_i_multimodal_train":
            layouts = {
                "infrastructure": (
                    "single-infrastructure-side/data_info.json",
                    "single-infrastructure-side-image",
                    raw.get("frame_id"),
                )
            }
            pair_evidence = None
        elif component_id == "dair_v_multimodal_train":
            layouts = {
                "vehicle": (
                    "single-vehicle-side/data_info.json",
                    "single-vehicle-side-image",
                    raw.get("frame_id"),
                )
            }
            pair_evidence = None
        else:
            _error(
                errors,
                "raw_camera_census_unsupported_dair_component",
                "DAIR component has no exact side-layout census",
                component_id=component_id,
            )
            return []
        return self._side_data_info_agents(
            scene,
            root=root,
            layouts=layouts,
            route=route,
            errors=errors,
            dataset_family="DAIR-V2X",
            cooperative_pair_evidence=pair_evidence,
        )

    def _spd_agents(
        self,
        scene: object,
        *,
        root: Path,
        route: str,
        errors: list[dict[str, object]],
    ) -> list[dict[str, object]]:
        raw = scene.provenance.raw_record_ids
        product = str(raw.get("physical_product", ""))
        if product != "trainval":
            _error(
                errors,
                "raw_camera_census_spd_product_unsupported",
                "The production train census requires the authoritative SPD trainval extraction",
                observed_product=product,
            )
        layouts = {
            "vehicle": (
                "V2X-Seq-SPD/vehicle-side/data_info.json",
                "V2X-Seq-SPD-vehicle-side-image",
                raw.get("vehicle_frame_id"),
            ),
            "infrastructure": (
                "V2X-Seq-SPD/infrastructure-side/data_info.json",
                "V2X-Seq-SPD-infrastructure-side-image",
                raw.get("infrastructure_frame_id"),
            ),
        }
        pair_evidence = self._cooperative_pair_evidence(
            root / "V2X-Seq-SPD/cooperative/data_info.json",
            root=root,
            row_index=raw.get("cooperative_data_info_index"),
            expected_frame_ids={
                "vehicle_frame": raw.get("vehicle_frame_id"),
                "infrastructure_frame": raw.get("infrastructure_frame_id"),
            },
            values_are_paths=False,
            description="V2X-Seq-SPD cooperative data_info",
            errors=errors,
        )
        return self._side_data_info_agents(
            scene,
            root=root,
            layouts=layouts,
            route=route,
            errors=errors,
            dataset_family="V2X-Seq-SPD",
            cooperative_pair_evidence=pair_evidence,
        )

    def _cooperative_pair_evidence(
        self,
        path: Path,
        *,
        root: Path,
        row_index: object,
        expected_frame_ids: Mapping[str, object],
        values_are_paths: bool,
        description: str,
        errors: list[dict[str, object]],
    ) -> dict[str, object] | None:
        metadata = self._load_json(path, errors=errors, description=description)
        if metadata is None:
            return None
        try:
            index = int(str(row_index))
        except (TypeError, ValueError):
            index = -1
        row: Mapping[str, Any] | None = None
        if (
            isinstance(metadata.value, list)
            and 0 <= index < len(metadata.value)
            and isinstance(metadata.value[index], Mapping)
        ):
            row = metadata.value[index]
        else:
            _error(
                errors,
                "raw_camera_census_cooperative_pair_row_invalid",
                "Selected cooperative data_info index does not resolve to one mapping row",
                metadata_path=str(path),
                row_index=row_index,
            )
        observed_fields: dict[str, object] = {}
        if row is not None:
            for field, expected_raw in expected_frame_ids.items():
                expected = str(expected_raw) if expected_raw is not None else ""
                raw_value = row.get(field)
                observed = (
                    Path(str(raw_value)).stem
                    if values_are_paths and isinstance(raw_value, str)
                    else str(raw_value)
                    if raw_value is not None
                    else ""
                )
                observed_fields[field] = raw_value
                if not expected or observed != expected:
                    _error(
                        errors,
                        "raw_camera_census_cooperative_pair_identity_mismatch",
                        "Native cooperative pair row differs from selected side frame identity",
                        metadata_path=str(path),
                        row_index=index,
                        field=field,
                        expected_frame_id=expected,
                        observed_frame_id=observed,
                        raw_value=raw_value,
                    )
        return {
            **_metadata_evidence(metadata, root),
            "selected_row_index": index,
            "selected_binding_fields": observed_fields,
            "binding_value_interpretation": (
                "path_stem" if values_are_paths else "exact_frame_identity"
            ),
        }

    def _side_data_info_agents(
        self,
        scene: object,
        *,
        root: Path,
        layouts: Mapping[str, tuple[str, str, object]],
        route: str,
        errors: list[dict[str, object]],
        dataset_family: str,
        cooperative_pair_evidence: Mapping[str, object] | None,
    ) -> list[dict[str, object]]:
        agents = {str(agent.agent_id): agent for agent in scene.agents}
        if set(agents) != set(layouts):
            _error(
                errors,
                "raw_camera_census_side_agent_set_mismatch",
                f"{dataset_family} selected scene agent set differs from its exact side layout",
                expected_agent_ids=sorted(layouts),
                observed_agent_ids=sorted(agents),
            )
        approved_missing = self._approved_missing_paths(scene, root)
        rows: list[dict[str, object]] = []
        for agent_id, (info_relative, payload_directory, raw_frame_id) in layouts.items():
            agent = agents.get(agent_id)
            if agent is None:
                continue
            frame_id = _safe_segment(raw_frame_id, field=f"{agent_id}_frame_id", errors=errors)
            if frame_id is None:
                continue
            record, metadata_evidence = self._data_info_row(
                root / info_relative,
                frame_id=frame_id,
                root=root,
                description=f"{dataset_family} {agent_id} data_info",
                errors=errors,
            )
            image_reference = (
                record.get("image_path") if isinstance(record, Mapping) else None
            )
            declared = isinstance(image_reference, str) and bool(image_reference)
            if declared and Path(str(image_reference)).stem != frame_id:
                _error(
                    errors,
                    "raw_camera_census_data_info_image_identity_mismatch",
                    "Native side data_info image_path does not match the selected frame identity",
                    agent_id=agent_id,
                    frame_id=frame_id,
                    image_path=image_reference,
                )
            if not declared:
                _error(
                    errors,
                    "raw_camera_census_data_info_image_path_missing",
                    "Native side data_info row has no explicit image_path",
                    agent_id=agent_id,
                    frame_id=frame_id,
                )
            path = root / payload_directory / f"{frame_id}.jpg"
            payload_state, _size = _file_state(path)
            relative = _relative(path, root)
            if declared and payload_state == "present":
                state = "present"
            elif relative in approved_missing:
                state = "approved_missing_raw_asset"
            else:
                state = "missing_or_incomplete"
                _error(
                    errors,
                    "raw_camera_census_side_camera_incomplete",
                    f"{dataset_family} native side camera metadata/payload pair is incomplete",
                    agent_id=agent_id,
                    frame_id=frame_id,
                    metadata_declared=declared,
                    payload_state=payload_state,
                )
            view = _RawView(
                agent_id=agent_id,
                logical_view_id="camera",
                metadata_key="image_path",
                metadata_declared=declared,
                metadata_reference=str(image_reference) if declared else None,
                payload_path=path,
                required=True,
                state=state,
                association_rule=(
                    "exact side data_info frame_id/pointcloud identity plus native "
                    "image_path basename and registered extracted side-image root"
                ),
            )
            row = self._reconcile_agent(
                agent,
                views=(view,),
                root=root,
                route=route,
                metadata=metadata_evidence,
                unexpected_raw_artifacts=(),
                errors=errors,
            )
            row["raw_cooperative_pair_artifact"] = (
                dict(cooperative_pair_evidence)
                if cooperative_pair_evidence is not None
                else None
            )
            rows.append(row)
        return rows

    def _tumtraf_agents(
        self,
        scene: object,
        *,
        root: Path,
        route: str,
        errors: list[dict[str, object]],
    ) -> list[dict[str, object]]:
        raw = scene.provenance.raw_record_ids
        split = _safe_segment(scene.split, field="split", errors=errors)
        label_filename = _safe_segment(
            raw.get("label_filename"), field="label_filename", errors=errors
        )
        if split is None or label_filename is None:
            return []
        label_path = (
            root
            / split
            / "labels_point_clouds"
            / "s110_lidar_ouster_south_and_vehicle_lidar_robosense_registered"
            / label_filename
        )
        metadata = self._load_json(
            label_path,
            errors=errors,
            description="TUMTraf R4 OpenLABEL frame",
        )
        associations: dict[str, str] = {}
        if metadata is not None:
            try:
                openlabel = metadata.value["openlabel"]
                frames = openlabel["frames"]
                frame_key = str(raw.get("openlabel_frame_key", ""))
                if set(str(key) for key in frames) != {frame_key}:
                    raise ContractValidationError(
                        "OpenLABEL frame member set differs from scene provenance"
                    )
                names = frames[frame_key]["frame_properties"]["image_file_names"]
                if not isinstance(names, list):
                    raise ContractValidationError("image_file_names is not an array")
                for name in names:
                    if not isinstance(name, str):
                        raise ContractValidationError("image filename is not a string")
                    match = _TUMTRAF_TIMESTAMPED_IMAGE.fullmatch(name)
                    if match is None:
                        raise ContractValidationError(
                            f"malformed TUMTraf image filename {name!r}"
                        )
                    sensor = match.group("sensor")
                    if sensor in associations:
                        raise ContractValidationError(
                            f"duplicate TUMTraf image association for {sensor}"
                        )
                    associations[sensor] = name
            except (KeyError, TypeError, ContractValidationError) as error:
                _error(
                    errors,
                    "raw_camera_census_tumtraf_openlabel_invalid",
                    "TUMTraf OpenLABEL image associations are incomplete or ambiguous",
                    metadata_path=str(label_path),
                    detail=str(error),
                )
        if set(associations) != set(_TUMTRAF_CAMERAS):
            _error(
                errors,
                "raw_camera_census_tumtraf_view_set_mismatch",
                "TUMTraf OpenLABEL must associate exactly all five registered R4 camera streams",
                expected_view_ids=sorted(_TUMTRAF_CAMERAS),
                observed_view_ids=sorted(associations),
            )
        agent_camera_ids = {
            _TUMTRAF_INFRASTRUCTURE_AGENT: _TUMTRAF_INFRASTRUCTURE_CAMERAS,
            _TUMTRAF_VEHICLE_AGENT: _TUMTRAF_VEHICLE_CAMERAS,
        }
        agents = {str(agent.agent_id): agent for agent in scene.agents}
        if set(agents) != set(agent_camera_ids):
            _error(
                errors,
                "raw_camera_census_tumtraf_agent_set_mismatch",
                "TUMTraf selected scene must contain exactly the physical infrastructure and vehicle agents",
                expected_agent_ids=sorted(agent_camera_ids),
                observed_agent_ids=sorted(agents),
            )
        rows: list[dict[str, object]] = []
        for agent_id, camera_ids in agent_camera_ids.items():
            agent = agents.get(agent_id)
            if agent is None:
                continue
            views: list[_RawView] = []
            for camera in camera_ids:
                name = associations.get(camera)
                path = (
                    root / split / "images" / camera / name
                    if name is not None
                    else root / split / "images" / camera / "__missing_association__"
                )
                payload_state, _size = _file_state(path)
                state = "present" if name is not None and payload_state == "present" else "missing_or_incomplete"
                if state != "present":
                    _error(
                        errors,
                        "raw_camera_census_tumtraf_payload_missing",
                        "TUMTraf OpenLABEL camera association has no nonempty raw payload",
                        agent_id=agent_id,
                        logical_view_id=camera,
                        associated_filename=name,
                        payload_state=payload_state,
                    )
                views.append(
                    _RawView(
                        agent_id=agent_id,
                        logical_view_id=camera,
                        metadata_key="frame_properties.image_file_names",
                        metadata_declared=name is not None,
                        metadata_reference=name,
                        payload_path=path,
                        required=True,
                        state=state,
                        association_rule=(
                            "exact OpenLABEL image_file_names sensor suffix plus "
                            "split/images/<sensor>/<associated filename>"
                        ),
                    )
                )
            rows.append(
                self._reconcile_agent(
                    agent,
                    views=views,
                    root=root,
                    route=route,
                    metadata=(
                        _metadata_evidence(metadata, root) if metadata is not None else None
                    ),
                    unexpected_raw_artifacts=(),
                    errors=errors,
                )
            )
        return rows

    def _reconcile_agent(
        self,
        agent: object,
        *,
        views: Sequence[_RawView],
        root: Path,
        route: str,
        metadata: Mapping[str, object] | None,
        unexpected_raw_artifacts: Sequence[str],
        errors: list[dict[str, object]],
    ) -> dict[str, object]:
        agent_id = str(agent.agent_id)
        emitted = tuple(
            sensor
            for sensor in agent.sensors
            if _enum_value(sensor.modality) == SensorModality.CAMERA.value
        )
        emitted_by_id: dict[str, object] = {}
        duplicates: list[str] = []
        for sensor in emitted:
            sensor_id = str(sensor.sensor_id)
            if sensor_id in emitted_by_id:
                duplicates.append(sensor_id)
            else:
                emitted_by_id[sensor_id] = sensor
        if duplicates:
            _error(
                errors,
                "raw_camera_census_duplicate_adapter_view",
                "Adapter emitted duplicate camera sensor IDs for one agent",
                agent_id=agent_id,
                duplicated_view_ids=sorted(set(duplicates)),
            )
        raw_available = {
            view.logical_view_id for view in views if view.state == "present"
        }
        emitted_ids = set(emitted_by_id)
        if route == "include_raw_available_views":
            missing = sorted(raw_available - emitted_ids)
            extra = sorted(emitted_ids - raw_available)
            if missing or extra:
                _error(
                    errors,
                    "raw_camera_census_adapter_view_bijection_mismatch",
                    "Adapter camera observations are not a bijection with raw available views",
                    agent_id=agent_id,
                    missing_adapter_view_ids=missing,
                    extra_adapter_view_ids=extra,
                )
        else:
            if emitted_ids:
                _error(
                    errors,
                    "raw_camera_census_profile_exclusion_violated",
                    "Camera-excluding component emitted camera observations",
                    agent_id=agent_id,
                    emitted_view_ids=sorted(emitted_ids),
                    route=route,
                )

        view_rows: list[dict[str, object]] = []
        for view in views:
            payload_state, payload_size = _file_state(view.payload_path)
            sensor = emitted_by_id.get(view.logical_view_id)
            adapter_row: dict[str, object]
            if sensor is None:
                adapter_row = {
                    "state": (
                        "intentionally_not_emitted"
                        if route != "include_raw_available_views"
                        else "not_emitted"
                    ),
                    "observation_id": None,
                    "data_ref": None,
                    "resolved_relative_path": None,
                    "raw_payload_path_match": None,
                }
            else:
                resolved = _resolved_below_root(str(sensor.data_ref), root)
                path_match = resolved is not None and resolved == view.payload_path.resolve()
                if not path_match:
                    _error(
                        errors,
                        "raw_camera_census_adapter_payload_path_mismatch",
                        "Adapter camera observation does not reference the exact raw view payload",
                        agent_id=agent_id,
                        logical_view_id=view.logical_view_id,
                        expected_relative_path=_relative(view.payload_path, root),
                        adapter_data_ref=str(sensor.data_ref),
                    )
                adapter_row = {
                    "state": "emitted",
                    "observation_id": str(sensor.observation_id),
                    "data_ref": str(sensor.data_ref),
                    "resolved_relative_path": (
                        _relative(resolved, root) if resolved is not None else None
                    ),
                    "raw_payload_path_match": path_match,
                }
            view_rows.append(
                {
                    "logical_view_id": view.logical_view_id,
                    "raw_metadata_key": view.metadata_key,
                    "raw_metadata_declared": view.metadata_declared,
                    "raw_metadata_reference": view.metadata_reference,
                    "raw_payload": {
                        "relative_path": _relative(view.payload_path, root),
                        "state": payload_state,
                        "size_bytes": payload_size,
                    },
                    "required_by_native_layout": view.required,
                    "raw_view_state": view.state,
                    "raw_association_rule": view.association_rule,
                    "component_disposition": (
                        "must_emit_exactly_once"
                        if route == "include_raw_available_views"
                        and view.state == "present"
                        else "intentionally_excluded_by_component_profile"
                        if route != "include_raw_available_views"
                        else "not_available_in_selected_raw_agent_frame"
                    ),
                    "adapter_observation": adapter_row,
                }
            )
        return {
            "agent_id": agent_id,
            "role": _enum_value(agent.role),
            "raw_metadata_artifact": dict(metadata) if metadata is not None else None,
            "raw_available_view_ids": sorted(raw_available),
            "adapter_emitted_view_ids": sorted(emitted_ids),
            "raw_view_count": len(views),
            "unexpected_raw_artifacts": list(unexpected_raw_artifacts),
            "views": view_rows,
        }


__all__ = [
    "RAW_CAMERA_VIEW_CENSUS_POLICY",
    "RAW_CAMERA_VIEW_CENSUS_SCHEMA",
    "RawCameraViewCensus",
]
