"""Canonical adapter for the audited, incomplete OPV2V release inventory."""

from __future__ import annotations

from dataclasses import dataclass, replace

from geoproof.adapters.v2xset import (
    OPENCOOD_REFERENCE_COMMIT,
    V2XSetAdapter,
    V2XSetAdapterConfig,
    V2XSetReceiverPolicy,
)
from geoproof.contracts.v1_4_1 import (
    CooperativeScene,
    IntegrityClassification,
    IntegrityException,
    ProvenanceRef,
    RawLayoutVariant,
    ReviewStatus,
)
from geoproof.exceptions import AdapterValidationError

ADAPTER_ID = "geoproof.adapters.opv2v"
ADAPTER_VERSION = "1.2.0"
LAYOUT_ID = "opv2v.opencood.release.v1"
SPLIT_NAMES = ("train", "validate", "test", "test_culver_city")
CAMERA_IDS = ("camera0", "camera1", "camera2", "camera3")
VARIANT = "full"
OFFICIAL_DOCUMENTED_SCENARIOS = 73
AUDITED_ON_DISK_SCENARIOS = 72
MISSING_PROTOCOL_SCENARIOS = frozenset(
    {
        "2021_08_18_09_02_56",
        "2021_08_18_18_33_56",
        "2021_08_18_19_11_02",
    }
)

OPV2VReceiverPolicy = V2XSetReceiverPolicy


@dataclass(frozen=True, slots=True)
class OPV2VAdapterConfig(V2XSetAdapterConfig):
    expected_layout_id: str = LAYOUT_ID


def opv2v_layout_descriptor() -> RawLayoutVariant:
    return RawLayoutVariant(
        layout_id=LAYOUT_ID,
        dataset_id="OPV2V",
        release_id="OPV2V-observed-72-scenarios",
        description=(
            "Observed native OPV2V OpenCOOD hierarchy: "
            "split/scenario/agent/frame.{yaml,pcd,png}; inventory is not claimed "
            "equivalent to the documented 73-scenario release"
        ),
        native_format="OpenCOOD YAML + PCD + PNG",
        authoritative_root_roles=("cooperative_payload",),
        detector_version="1.0.0",
        source_reference=ProvenanceRef(
            source_id="DerrickXuNu/OpenCOOD",
            uri="https://github.com/DerrickXuNu/OpenCOOD",
            revision=OPENCOOD_REFERENCE_COMMIT,
            note=(
                "Pinned loader conventions; local audit found 72 scenarios and "
                "11,074 logical frames versus the documented 73/11,464"
            ),
        ),
    )


class OPV2VAdapter(V2XSetAdapter):
    """Reuse only verified simulator-format behavior; keep OPV2V policy explicit."""

    DATASET_ID = "OPV2V"
    VARIANT = VARIANT
    RELEASE_ID = "OPV2V-observed-72-scenarios"
    ADAPTER_ID = ADAPTER_ID
    ADAPTER_VERSION = ADAPTER_VERSION
    LAYOUT_ID = LAYOUT_ID
    SPLIT_NAMES = SPLIT_NAMES
    CAMERA_IDS = CAMERA_IDS
    EVALUATOR_REFERENCE = "DerrickXuNu/OpenCOOD"
    RECEIVER_MAP_SOURCE_ID = "geoproof.opv2v.receiver_by_scenario"
    ENCODING_ID = "opv2v-yaml-audited-python-tags-v1"

    def __init__(self, config: OPV2VAdapterConfig) -> None:
        super().__init__(config)
        matching = [
            document
            for document in config.overlays.documents_for(self.DATASET_ID, self.VARIANT)
            if document.overlay_id == "opv2v_integrity_v1"
        ]
        if len(matching) != 1:
            raise AdapterValidationError(
                "Exactly one opv2v_integrity_v1 overlay is required"
            )
        self._integrity_overlay = matching[0]

    def layout_descriptor(self) -> RawLayoutVariant:
        return opv2v_layout_descriptor()

    def load_scene(
        self, *, split: str, scenario_id: str, frame_token: str
    ) -> CooperativeScene:
        scene = super().load_scene(
            split=split, scenario_id=scenario_id, frame_token=frame_token
        )
        if scenario_id not in MISSING_PROTOCOL_SCENARIOS:
            return scene
        exception = IntegrityException(
            exception_id=f"opv2v_integrity_v1:missing_data_protocol:{scenario_id}",
            selector={"split": split, "scenario_id": scenario_id},
            classification=IntegrityClassification.RECOVERABLE_ACQUISITION_DEFECT,
            evidence=(
                ProvenanceRef(
                    source_id="DerrickXuNu/OpenCOOD",
                    revision=OPENCOOD_REFERENCE_COMMIT,
                    note=(
                        "Pinned detector loader does not consume data_protocol.yaml; "
                        "the audited local scenario lacks that file"
                    ),
                ),
            ),
            rationale=(
                "data_protocol.yaml is absent. Ordinary detection remains valid, "
                "but replay and protocol-provenance claims are unavailable."
            ),
            allowed_uses=("lidar_only_training", "lidar_only_evaluation", "camera_training", "camera_evaluation", "multimodal_training", "multimodal_evaluation"),
            blocked_uses=("log_replay", "simulation_replay", "protocol_provenance"),
            action="Reacquire the authoritative file; never synthesize protocol contents.",
            review_status=ReviewStatus.APPROVED,
            supersedes=None,
        )
        return replace(
            scene,
            integrity_exceptions=scene.integrity_exceptions + (exception,),
        )


def observed_release_completeness() -> dict[str, int | bool]:
    """Machine-readable guard against accidental complete-release claims."""

    return {
        "official_documented_scenarios": OFFICIAL_DOCUMENTED_SCENARIOS,
        "audited_on_disk_scenarios": AUDITED_ON_DISK_SCENARIOS,
        "complete_official_release_claim_allowed": False,
    }
