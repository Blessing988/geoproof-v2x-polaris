# Proposed GeoProof-V2X Dataset Contract v1.4 Amendments

Status: proposal for review only. This document does not modify the authoritative v1.3 contract.

## 1. Motivation and compatibility rule

Phase 0C/0D showed that a dataset name and split string are insufficient to reproduce the physical payload actually loaded. Official products can be distributed across multiple roots, official split manifests can live outside the downloaded payload, a raw release can omit auxiliary calibration or maps that are shipped in an official dev-kit, and absent labels can mean hidden supervision rather than a negative scene.

The v1.4 proposal therefore adds explicit descriptors without weakening any v1.3 invariant. Raw data remains immutable; overlays are declarative, provenance-pinned, and applied before an adapter emits a `CooperativeScene`. An omitted new field means **unknown/not yet declared**, never “healthy,” “available,” or “official.”

## 2. `raw_layout_variant`

Add a required descriptor to dataset-version provenance:

```python
@dataclass(frozen=True)
class RawLayoutVariant:
    layout_id: str
    dataset_id: str
    release_id: str
    description: str
    native_format: str
    authoritative_root_roles: tuple[str, ...]
    detector_version: str | None
    source_reference: ProvenanceRef

DatasetVariantProvenance.raw_layout_variant: RawLayoutVariant
```

`layout_id` identifies physical organization, not scientific identity. Examples are `dair_c_split_products_v1`, `v2xreal_lidar_cameras`, and `tumtraf_r4_raw_openlabel`. Adapters must reject a layout they do not explicitly recognize. Directory-name similarity is not sufficient evidence of compatibility.

## 3. `payload_root_overrides`

Extend the acquisition/adapter configuration with an ordered, immutable mapping from a logical payload role to a physical root:

```python
@dataclass(frozen=True)
class PayloadRootOverride:
    logical_role: str
    physical_root: str
    applies_to_split: str | None
    applies_to_variant: str | None
    reason: str
    priority: int
    provenance: ProvenanceRef
    expected_inventory_digest: str | None

DatasetVariantProvenance.payload_root_overrides: tuple[PayloadRootOverride, ...]
```

Rules:

1. Overrides are read-only path resolution, never copy/move instructions.
2. A role may resolve to only one root after selector evaluation; ambiguity is an error.
3. Cross-dataset substitution is forbidden unless an authoritative source explicitly declares shared payload identity and a digest verifies it.
4. A missing override target remains a `MissingRawAsset`; the adapter must not search arbitrary sibling directories.

## 4. `split_assignment_provenance`

Replace a bare split label with a structured assignment record:

```python
class SplitSourceKind(str, Enum):
    DOWNLOAD_DIRECTORY = "download_directory"
    OFFICIAL_MANIFEST = "official_manifest"
    OFFICIAL_PROTOCOL = "official_protocol"
    DOCUMENTED_EXPERIMENT = "documented_experiment"

@dataclass(frozen=True)
class SplitAssignmentProvenance:
    assigned_split: str
    raw_split: str
    source_kind: SplitSourceKind
    manifest_ref: ProvenanceRef | None
    manifest_sha256: str | None
    assignment_key: str
    manifest_record_granularity: "ManifestRecordGranularity"
    assignment_rule: str
    official: bool
```

An experimental split must never overwrite the official/raw split. Both must survive collation and export. A record absent from an applicable official manifest is unassigned and must be quarantined or explicitly reviewed; it cannot be assigned by hashing or random seed merely to complete a partition.

## 5. `receiver_selection_provenance`

Add to `CooperativeScene` beside `receiver_id` and `receiver_role`:

```python
class ReceiverSourceKind(str, Enum):
    NATIVE_METADATA = "native_metadata"
    OFFICIAL_EVALUATION_PROTOCOL = "official_evaluation_protocol"
    OFFICIAL_MANIFEST = "official_manifest"
    EXPERIMENTAL_POLICY = "experimental_policy"
    UNKNOWN = "unknown"

@dataclass(frozen=True)
class ReceiverSelectionProvenance:
    source_kind: ReceiverSourceKind
    cooperation_mode: CooperationMode
    selector: str
    source_reference: ProvenanceRef | None
    stable_under_agent_reordering: bool
    training_receiver_randomized: bool
```

The selected receiver must be invariant to dictionary/filesystem order unless the official protocol itself defines an ordered selector. V2X-Real’s VC/IC/V2V/I2I receiver is evaluation-protocol-derived; training-time shuffle is augmentation, not raw receiver evidence.

## 6. `manifest_record_granularity`

Introduce a closed enumeration:

```python
class ManifestRecordGranularity(str, Enum):
    DATASET = "dataset"
    SPLIT = "split"
    SCENE = "scene"
    SEQUENCE = "sequence"
    COOPERATIVE_PAIR_RECORD = "cooperative_pair_record"
    LOGICAL_FRAME = "logical_frame"
    AGENT_FRAME = "agent_frame"
    SENSOR_OBSERVATION = "sensor_observation"
    TRAJECTORY_SCENE_MANIFEST = "trajectory_scene_manifest"
```

The enumeration prevents DAIR cooperative pair rows from collapsing into “unique frame IDs,” and prevents a V2X-Seq TFD scene manifest containing an exact timestamp array from being miscounted as one sensor frame. Duplicate assignment keys are legal only when the granularity and tie-break identity make the records distinct and all duplicates receive the same official split.

## 7. `derived_observations`

Promote the existing conceptual field to a normative schema:

```python
@dataclass(frozen=True)
class DerivedObservation:
    observation_id: str
    modality: str
    data_ref: str | None
    coordinate_frame_id: str
    reference_timestamp: float | None
    parent_observation_ids: tuple[str, ...]
    derivation_name: str
    derivation_version: str
    derivation_parameters: Mapping[str, JSONValue]
    transform_chain_ids: tuple[str, ...]
    provenance: ProvenanceRef
    payload_digest: str | None
    is_physical_agent: Literal[False] = False

CooperativeScene.derived_observations: tuple[DerivedObservation, ...]
```

Every parent must resolve to a native or already-provenanced observation. A registered cooperative cloud, merged HD map, projected depth image, or pseudo-label is not allowed to create another `AgentFrame`. Derived observations and native observations must remain separable in supervision, ablations, communication accounting, and export.

## 8. `unsafe_or_opaque_metadata_encoding`

Add to any source record whose metadata cannot be handled by the baseline safe parser:

```python
@dataclass(frozen=True)
class MetadataEncodingDescriptor:
    format: str
    encoding_id: str
    observed_tags_or_types: tuple[str, ...]
    decoder_id: str | None
    decoder_version: str | None
    decoder_policy_digest: str | None
    unknown_tag_behavior: Literal["fail"]
    source_digest: str | None
    decoded: bool

SensorObservation.unsafe_or_opaque_metadata_encoding: MetadataEncodingDescriptor | None
```

For Python-tagged YAML, production adapters may use only a bounded explicit constructor allowlist. Unrestricted object construction, dynamic import, `yaml.unsafe_load`, and silent fallback to `None` are contract violations. Reference-equivalence tests may run the upstream unsafe loader only in an isolated, offline test subprocess over pinned fixtures.

## 9. `ground_truth_availability`

Ground-truth availability must be declared by dataset variant, split, task, annotation scope, and modality:

```python
class GroundTruthState(str, Enum):
    AVAILABLE = "available"
    PARTIAL = "partial"
    HIDDEN = "hidden"
    UNRELEASED = "unreleased"
    NOT_APPLICABLE = "not_applicable"
    UNKNOWN = "unknown"

@dataclass(frozen=True)
class GroundTruthAvailability:
    state: GroundTruthState
    task: str
    scope: AnnotationScope | None
    modalities: tuple[str, ...]
    source_reference: ProvenanceRef
    evaluation_route: str | None
```

`HIDDEN`, `UNRELEASED`, `PARTIAL`, and `UNKNOWN` must never produce negative targets. Evaluation code must refuse local ground-truth metrics when the applicable state is not `AVAILABLE`.

## 10. `integrity_exception`

Define a reviewable overlay object instead of embedding ad hoc exclusions in loaders:

```python
@dataclass(frozen=True)
class IntegrityException:
    exception_id: str
    selector: Mapping[str, JSONValue]
    classification: str
    evidence: tuple[ProvenanceRef, ...]
    rationale: str
    allowed_uses: tuple[str, ...]
    blocked_uses: tuple[str, ...]
    action: str
    review_status: Literal["proposed", "approved", "superseded"]
    supersedes: str | None
```

Selectors must use canonical record identities, not substring matching. Exceptions are applied before sampling and their IDs must be emitted in scene provenance. Training/evaluation runs must record the digest of the complete exception set.

## 11. `missing_raw_asset`

Add an explicit source-integrity record:

```python
class MissingAssetState(str, Enum):
    ABSENT = "absent"
    ZERO_BYTE = "zero_byte"
    CORRUPT = "corrupt"
    UNREADABLE = "unreadable"

@dataclass(frozen=True)
class MissingRawAsset:
    expected_ref: str
    asset_kind: str
    state: MissingAssetState
    record_selector: Mapping[str, JSONValue]
    expectation_provenance: ProvenanceRef
    detection_method: str
    recovery_status: str
    integrity_exception_id: str | None
```

Missing assets are distinct from intentional modality absence and synthetic dropout. An adapter may emit a masked sensor only when an approved integrity exception permits that use; otherwise it must fail or exclude the selected record.

## 12. Clarified annotation-count semantics

Replace the ambiguous scalar `num_annotations` in audit/acquisition summaries with a structured count:

```python
@dataclass(frozen=True)
class AnnotationCount:
    value: int
    unit: Literal[
        "annotation_rows", "boxes", "unique_object_ids", "unique_track_ids",
        "trajectories", "trajectory_states", "scene_manifests"
    ]
    task: str
    scope: str
    coordinate_frame_id: str | None
    temporal_basis: str
    supervision_origin: SupervisionOrigin
    ground_truth_state: GroundTruthState
    deduplication_key: str | None
```

Normative rules:

1. Local, cooperative, and world annotations are reported separately; they are not added unless the report explicitly requests source rows.
2. The same physical object visible to two agents counts as two local source rows but not two unique world objects.
3. Boxes at multiple timestamps are `boxes` or `trajectory_states`, not `unique_track_ids`.
4. Hidden/unreleased labels contribute no observed count and retain their non-available state.
5. Native, derived, synthetic, and pseudo supervision are counted separately.
6. A TFD scene manifest and every trajectory state inside it are different units.
7. ROI filtering, class remapping, and confidence filtering must produce additional post-policy counts without overwriting raw-source counts.

## 13. Overlay application order

The required deterministic order is:

1. identify `raw_layout_variant`;
2. resolve declared `payload_root_overrides`;
3. load the native/source manifest at its declared granularity;
4. apply official split assignments and receiver protocol provenance;
5. attach missing-asset records and approved integrity exceptions;
6. parse metadata with the declared bounded decoder;
7. construct native `AgentFrame`/`SensorObservation` records;
8. attach `derived_observations` without creating agents;
9. apply ground-truth availability and annotation-scope masks;
10. emit scene provenance containing all overlay IDs and digests.

## 14. Migration and acceptance tests

v1.3 records may be read in compatibility mode, but any missing v1.4 field remains unknown and blocks claims that depend on it. No migration may infer availability, official split status, or receiver identity from folder order.

Required new tests:

1. an unrecognized raw layout fails before payload loading;
2. ambiguous payload-root overrides fail;
3. DAIR duplicate vehicle IDs preserve distinct cooperative pair records and share one official split;
4. official-manifest-absent records remain unassigned;
5. receiver selection is invariant to input agent order;
6. a registered TUMTraf cloud cannot become an `AgentFrame`;
7. unknown Python YAML tags fail explicitly;
8. hidden test ground truth cannot create negatives or local metrics;
9. zero-byte and absent assets remain distinguishable from intentional modality absence;
10. every sampled scene records the exact integrity/split overlay digests;
11. raw, policy-filtered, and derived annotation counts remain independently reproducible.

## 15. Decisions requested before adoption

1. Approve the structured descriptors above versus using string-only fields.
2. Approve `COOPERATIVE_PAIR_RECORD` as DAIR split granularity, with `cooperative_data_info_index` as the tie-break identity.
3. Approve the rule that hidden/unreleased/unknown supervision always blocks local evaluation and never creates negatives.
4. Approve mandatory whole-overlay digests in every run manifest.
5. Approve the proposed decoder resource ceilings as defaults, subject to fixture-driven reduction or increase before adapter implementation.

