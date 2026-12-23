# GeoProof-V2X Phase 0D Remediation Report

Status: completed evidence review and proposed metadata overlays; awaiting project-owner approval.  
Scope: dataset remediation, split recovery, semantic resolution, and environment proposal only.  
Raw-data mutation: **none**.  
Adapter/model implementation: **not started**.

## 1. Executive disposition

Phase 0D converts the Phase 0C audit from a collection of warnings into explicit, reviewable policies. The raw dataset trees on Aurora remain immutable. Every recovered split, exclusion, payload exception, hidden-ground-truth declaration, and auxiliary-asset resolution is represented by a metadata overlay with source provenance.

The 37 Phase 0C aggregate issue rows, representing 40,287 occurrences, now each have exactly one primary classification in `metadata/remediation_actions.json`:

| Primary classification | Aggregate rows |
|---|---:|
| resolved | 10 |
| expected release behavior | 13 |
| recoverable acquisition defect | 8 |
| quarantined | 4 |
| safe to mask during training | 1 |
| still unresolved | 1 |
| blocks training | 0 |
| blocks evaluation | 0 |
| **Total** | **37** |

`blocks training` and `blocks evaluation` are not used as primary row classifications because the defects are narrower than their aggregate audit rows. The action ledger instead records exact allowed and blocked uses. Examples: one zero-byte V2X-Real test camera blocks camera/multimodal use of that record but does not block an otherwise-valid LiDAR-only observation; hidden test ground truth blocks local evaluation but is expected release behavior rather than corruption.

Two authoritative-provenance questions remain open:

1. The exact missing OPV2V scenario cannot be named from an official manifest because neither the maintained repository nor the presently accessible official download metadata exposes the 73-scenario list.
2. V2V4Real's duplicate train/test scenario is locally proven and safely quarantined, but authoritative archive member listings are not accessible from the official download endpoint, so its upstream-versus-acquisition origin remains unresolved.

Neither open question permits leakage or silent sampling: the V2V4Real copies are both quarantined, and no invented OPV2V scenario or split is introduced.

## 2. Evidence and decision method

Evidence was ranked as follows:

1. official split files and code at a pinned upstream commit;
2. official release/download documentation;
3. exact local inventory, metadata joins, hashes, and byte comparisons on Aurora;
4. maintained baseline loader behavior when the release documentation is silent;
5. inference, always labeled and never used to invent a missing asset or split.

Pinned upstream references used in this review:

| Reference | Commit |
|---|---|
| [AIR-THU/DAIR-V2X](https://github.com/AIR-THU/DAIR-V2X) | `c885c54af0c34bc515fa9ca8b5e8fda76a15462c` |
| [AIR-THU/DAIR-V2X-Seq](https://github.com/AIR-THU/DAIR-V2X-Seq) | `8a5b4f82da5ab5c6eeacbf961aafbf2c883f437c` |
| [DerrickXuNu/OpenCOOD](https://github.com/DerrickXuNu/OpenCOOD) | `31ba16025da27ffe4e336f011290dfbc66f9a1f1` |
| [ucla-mobility/V2V4Real](https://github.com/ucla-mobility/V2V4Real) | `5a821e13753bafc611f95c47bc1a306acdcb0f7c` |
| [ucla-mobility/V2X-Real](https://github.com/ucla-mobility/V2X-Real) | `2b8acd5c15b22fdb47326e30b8805e172d9b1259` |
| [ucla-mobility/QuantV2X](https://github.com/ucla-mobility/QuantV2X) | `de0d482ac23d8dadf4ce5bc37ab47fa37f4f5aa3` |
| [tum-traffic-dataset/tum-traffic-dataset-dev-kit](https://github.com/tum-traffic-dataset/tum-traffic-dataset-dev-kit) | `efa1963dd64277ac9de9251e449bdc1f47e765b1` |
| [tum-traffic-dataset/coopdet3d](https://github.com/tum-traffic-dataset/coopdet3d) | `85d1216d7d6930a33d78f89d8a69dddedf8ee15f` |

Machine-actionable overlays also retain the content hashes needed by the relevant decision. No upstream code was copied into GeoProof.

## 3. Dataset-by-dataset findings

### 3.1 V2V4Real

#### Train/test overlap

`testoutput_CAV_data_2022-03-15-09-54-40_0` occurs under both `train` and `test`. A complete relative-path inventory and SHA-256 comparison under PBS job `8744230` found 588 files in each copy, identical path sets, all 588 files byte-identical, no size/hash mismatches, and 640,585,413 identical bytes per copy. This is a critical leakage condition regardless of which copy is canonical.

The official repository contains no authoritative scenario manifest. The official UCLA download pages expose archive names, sizes, and SHA-1 metadata, but their anonymous endpoint did not permit central-directory/range inspection during this review. Therefore the evidence does not support claiming whether the duplicate exists in the authoritative archives or was introduced by acquisition/extraction.

Policy: preserve both raw copies and exclude both copies from all training, validation, and evaluation sample sets. This is encoded in `integrity_overrides/v2v4real_integrity_v1.json`.

#### Validation agent tail

In validation scenario `testoutput_CAV_data_2022-03-15-15-20-01_0`, reference agent `0` has frames `000000`-`000408` (409 frames), while agent `1` additionally has `000409`-`000426` (18 frames). The official loader defines the scenario length from the first/reference agent, so these 18 agent-1-only tail frames are not sampled as cooperative frames. Masking only this tail is safe; frames `000000`-`000408` remain usable.

This does not authorize general intersection-based truncation. Any other agent-set mismatch requires its own integrity decision.

### 3.2 DAIR-V2X-C

#### Official split recovery

The official cooperative split manifest was recovered from the pinned DAIR-V2X repository:

- manifest: `data/split_datas/cooperative-split-data.json`
- SHA-256: `eec0e4fd5956ce3f26845f729ab049047a8074a8e8e6dfeb005294ddcb5ebac2`
- official counts: train 4,813; validation 1,783; test 2,688; test-A 851.

Of the 6,616 local cooperative records, 6,612 resolve to the official train/validation assignment. Four local records are not assigned by that manifest and remain quarantined/unassigned:

| Cooperative record index | Vehicle frame | Infrastructure frame |
|---:|---:|---:|
| 486 | `012472` | `012563` |
| 488 | `011689` | `014515` |
| 3501 | `011690` | `014516` |
| 4832 | `000416` | `006908` |

There are 6,600 unique vehicle frame IDs for 6,616 cooperative records. The 16 repeated vehicle IDs each represent two distinct cooperative-pair records, and both records resolve to the same official split. The canonical manifest granularity must therefore be the cooperative pair record, with `cooperative_data_info_index` as a tie-break identity; a vehicle-frame ID alone is not a unique record key.

The complete assignment and provenance are in `split_overrides/dair_v2x_c_official_v1.json`. No random or hash split was invented.

#### Missing infrastructure images

The local DAIR-C infrastructure-side metadata/LiDAR product contains 12,424 frames but only 8,577 images. The 3,847 audited missing image paths are exactly the set difference, not a path-normalization artifact. No residual archive or acquisition log on Aurora establishes that these images were intentionally omitted, and no separate official product inspected during this review establishes a safe alternate payload root.

Classification: recoverable acquisition defect. The exact 3,847 expected paths are recorded in `integrity_overrides/dair_v2x_c_integrity_v1.json`.

Use policy:

- permit LiDAR-only use when all required LiDAR, calibration, synchronization, and annotation inputs pass validation;
- exclude affected records from camera and multimodal training/evaluation;
- never turn the missing cameras into synthetic modality-dropout examples;
- reacquire or verify the authoritative cooperative infrastructure-side image product before enabling those uses.

#### Broken cooperative pair

Cooperative record index 2,146 references vehicle `002234` and infrastructure `006315`. DAIR-C has no matching infrastructure-side metadata/payload. A frame with ID `006315` in DAIR-I is a different observation: representative cross-product checks show different location/timestamp metadata and byte-different payloads. It must not be substituted merely because the string ID matches.

Policy: quarantine the cooperative pair in all modes pending authoritative DAIR-C recovery.

#### DAIR-I/DAIR-V test declarations

The 3,026 infrastructure-side and 6,698 vehicle-side declared test frames are not present in the acquired train/validation products. This matches product-boundary behavior, not evidence that train/validation extraction is corrupt. They are marked expected release behavior and unavailable locally; their IDs must not be interpreted as loaded samples.

### 3.3 V2X-Seq SPD

The official SPD split manifest was recovered:

- manifest: `data/split_datas/cooperative-split-data-spd.json`
- SHA-256: `0a59332221f3618639f34fb70678d03c5221ab80fd69f2cf41acffca0d8859fd`
- counts: train 7,445; validation 3,316; test 4,610; test-A 1,182.

All local train/validation records resolve to the manifest, and the recovered train/validation/test assignments are disjoint. The full mapping is in `split_overrides/v2x_seq_spd_official_v1.json`.

The unreferenced 3,488-file tree under the nested `Full Dataset (train & val)` extraction path is not train/validation data. Every frame ID is a member of the official SPD test set, and a complete SHA-256 comparison found all 3,488 files byte-identical to their corresponding files in the test image tree, with no missing, size-mismatched, or hash-mismatched entries.

Policy: do not delete it; quarantine/ignore that nested tree as a misplaced partial duplicate of test. It must never be searched as a fallback payload root.

SPD test ground truth is hidden/unreleased and is therefore expected release behavior. It cannot generate negative labels or local ground-truth metrics.

### 3.4 V2X-Seq TFD

The 11 training and 5 validation “missing HD-map” audit rows are false positives caused by treating `intersect_id` suffixes as map filename suffixes. All 28 official native maps are present. Official preprocessing merges the native map components into the global map and queries spatially by trajectory position; it does not require fabricated paths such as `yizhuang_hdmap81`.

Both issue rows are resolved by correcting the semantic interpretation, not by adding files. Scene-level trajectory manifests must retain their exact timestamp arrays. A future adapter must not flatten, resample, or infer a fixed cadence merely to simplify collation.

### 3.5 OPV2V

The local logical inventory contains 72 scenarios and 11,074 frames:

- train: 43 scenarios;
- validation: 9 scenarios;
- test: 16 scenarios;
- `test_culver_city`: 4 scenarios.

Official OpenCOOD documentation describes 73 scenarios and 11,464 frames. The maintained repository does not contain an authoritative scenario-name manifest, and the original official download link available through the documentation is no longer sufficient to enumerate archive members. Consequently, the exact absent scenario cannot be named reliably and no blind archive-chunk reacquisition can yet be prescribed. The count mismatch remains unresolved.

Three local train scenarios lack `data_protocol.yaml`:

- `2021_08_18_09_02_56`;
- `2021_08_18_18_33_56`;
- `2021_08_18_19_11_02`.

Official documentation states that each scenario includes the protocol. This is a recoverable acquisition defect. Detector data may remain usable if all detector inputs validate, but log-replay/protocol-dependent use and full provenance claims are blocked. The files must not be synthesized.

### 3.6 V2X-Real

#### Exact damage inventory

The affected train agent is:

`train/2023-04-04-14-07-53_24_0/1`

It is the only agent in that scenario. Across the union of 139 observed frame IDs, present-file counts are YAML 43, LiDAR BIN 46, cam1 40, cam2 44, cam3 29, and cam4 38. Relative to that observed universe, 594 expected artifacts are absent:

| Artifact | Missing |
|---|---:|
| frame metadata (`.yaml`) | 96 |
| LiDAR (`.bin`) | 93 |
| cam1 | 99 |
| cam2 | 95 |
| cam3 | 110 |
| cam4 | 101 |
| **Total** | **594** |

Two zero-byte files were verified:

- `train/2023-04-04-14-07-53_24_0/1/000035.yaml`;
- `test/2023-04-03-18-28-32_22_0/-1/000031_cam1.jpeg`.

The exact frame universe and all 594 absent relative paths are recorded in `integrity_overrides/v2x_real_integrity_v1.json`.

#### Interpretation and use policy

The 139 reduced-camera-count frames are not legitimate random modality dropout. The maintained V2X-Real/QuantV2X loader treats cam1 and cam2 as required and only conditionally loads cam3/cam4 when present. More importantly, the affected sequence is missing metadata and LiDAR as well as cameras. It is broad acquisition corruption.

Policy:

- quarantine the entire affected train agent/one-agent scenario for every use until authoritative reacquisition;
- for the isolated zero-byte test cam1 record, block camera/multimodal use;
- allow LiDAR-only use of that test record only if all independent LiDAR, metadata, calibration, and annotation checks pass;
- never relabel corruption as intentional modality dropout.

#### LiDAR field layout

Official V2X-Real code reads `.bin` with `numpy.fromfile(dtype=float32).reshape(-1, 4)`, drops rows with NaN XYZ, and consumes XYZ. The fourth float exists physically but the upstream source describes the data as having no usable intensity. GeoProof must therefore record the native layout as little-endian/native float32 `N x 4`, with columns 0-2 = XYZ and column 3 = present but unused/non-intensity. It must not advertise column 3 as calibrated intensity without new authoritative evidence.

#### Receiver/evaluation semantics

Receiver selection comes from the official evaluation protocol, not raw folder ordering:

| Mode | Included agents | Receiver |
|---|---|---|
| VC | nonnegative vehicle IDs, then negative infrastructure IDs | first vehicle in protocol ordering |
| IC | negative infrastructure IDs, then nonnegative vehicles | first infrastructure in protocol ordering |
| V2V | nonnegative vehicle IDs only | first vehicle in protocol ordering |
| I2I | negative infrastructure IDs only | first infrastructure in protocol ordering |

Training code may shuffle agents, so list position after loading cannot become receiver provenance. The proposed v1.4 contract adds `receiver_selection_provenance` to preserve the protocol selector.

### 3.7 V2XSet

All 1,884 reduced-camera observations belong to train scenario `2021_09_09_13_20_58` and expose cameras 0, 1, and 2 only. The maintained official QuantV2X/OpenCOOD behavior explicitly excludes this complete scenario when camera data is requested because it has only three cameras.

Classification: expected release behavior.

Policy:

- LiDAR-only use remains allowed if all LiDAR inputs pass validation;
- camera, multimodal, and four-camera evaluation exclude the entire scenario;
- do not interpret the absent fourth camera as stochastic modality dropout;
- do not partially retain camera records in a way that differs from official scenario-level behavior without a separately approved experiment.

### 3.8 TUMTraf-V2X

Camera calibration and HD-map assets absent from the downloaded R4 raw tree are available in the official TUM traffic dataset dev-kit. The overlay pins the auxiliary source commit and asset digests, including:

- official `src/map/map.zip`, SHA-256 `08a90aee654aadcdca6b60e3876aaa55b1130d0502d92c1517ccec6b1497db91`;
- R4 camera calibration assets for south1, south2, east, north, and vehicle cameras;
- south and vehicle LiDAR calibration assets.

This is a provenance-pinned auxiliary-root resolution, not a raw R4 edit. CoopDet3D's hard-coded transforms are supporting baseline evidence but are not the canonical calibration source.

Test ground truth is hidden and is marked expected hidden supervision, never corruption or a set of negative scenes.

The registered cooperative point cloud is a derived observation built from physical agents. It must be represented in `derived_observations` and must never instantiate a third physical `AgentFrame`.

### 3.9 Python-tagged YAML

The affected OPV2V, V2XSet, and V2V4Real YAML files use native NumPy/Python tags. The exact observed tag family is:

- `!!python/tuple`;
- `!!python/name:numpy.ndarray`;
- `!!python/object/apply:numpy.dtype`;
- `!!python/object/apply:numpy.core.multiarray.scalar`;
- `!!python/object/apply:numpy.core.multiarray._reconstruct`;
- standard `!!binary` nodes inside the encoded values.

These rows are expected native metadata encoding, not evidence that the YAML is corrupt. They are not permission to run a general Python object loader.

PBS job `8744230` scanned all 89,201 YAML/YML files under the three affected roots and found no Python tag outside that five-tag allowlist:

| Dataset | YAML files | Python-tagged files | Per-file tag counts |
|---|---:|---:|---|
| OPV2V | 37,552 | 931 | tuple 931; dtype 931; scalar 931 |
| V2V4Real | 19,710 | 19,710 | tuple 19,710; ndarray name 19,710; dtype 19,710; scalar 17,376; reconstruct 19,710 |
| V2XSet | 31,939 | 508 | tuple 508; dtype 508; scalar 508 |

The proposed production decoder is a `SafeLoader` subclass with constructors registered only for the exact allowlist. It validates primitive dtype, byte order, scalar payload length, ndarray sentinel/state/shape/order, total elements and bytes, alias count, input size, and nesting depth. Unknown Python tags, object/structured dtypes, malformed payloads, and resource-limit violations fail explicitly with file and node context. `yaml.Loader`, `UnsafeLoader`, `unsafe_load`, dynamic imports, and generic object construction remain prohibited in production.

Reference-equivalence tests may execute the pinned upstream loader only in an isolated, offline subprocess over controlled fixtures. The test compares nested structure, tuple behavior, NumPy dtype/shape/order, scalars, arrays, aliases, exact integer/boolean values, and floats with explicit NaN handling. Negative fixtures cover unknown tags, object/structured dtypes, oversized shapes, byte-length mismatches, invalid sentinels, and alias/depth limits.

The declarative design and proposed resource ceilings are in `integrity_overrides/python_tagged_yaml_policy_v1.json`. Implementing the decoder belongs to a later authorized adapter phase, not Phase 0D.

## 4. Split and integrity overlay inventory

### Split overlays

| File | Purpose |
|---|---|
| `split_overrides/dair_v2x_c_official_v1.json` | Full official DAIR-C cooperative assignment, original manifest hash, record granularity, duplicate-ID handling, and four unassigned local records |
| `split_overrides/v2x_seq_spd_official_v1.json` | Full official SPD train/validation/test assignment and manifest provenance |

### Integrity/semantic overlays

| File | Purpose |
|---|---|
| `integrity_overrides/dair_v2x_c_integrity_v1.json` | Exact 3,847 missing image paths, broken pair, and official-split exceptions |
| `integrity_overrides/v2x_real_integrity_v1.json` | Exact 594 missing paths, zero-byte files, quarantine policy, LiDAR layout, and receiver semantics |
| `integrity_overrides/v2v4real_integrity_v1.json` | Train/test quarantine and validation tail mask |
| `integrity_overrides/v2x_seq_integrity_v1.json` | Misplaced SPD test duplicate and TFD map-key resolution |
| `integrity_overrides/v2xset_camera_exception_v1.json` | Official three-camera scenario policy |
| `integrity_overrides/opv2v_integrity_v1.json` | Scenario-count uncertainty and missing protocols |
| `integrity_overrides/tumtraf_official_auxiliary_assets_v1.json` | Pinned calibration/map auxiliary source and derived-cloud semantics |
| `integrity_overrides/release_ground_truth_availability_v1.json` | Explicit hidden/unreleased test supervision states |
| `integrity_overrides/python_tagged_yaml_policy_v1.json` | Bounded decoder specification and equivalence-test plan |

All overlays are proposals until approved. A later adapter must verify the overlay schema and digest, apply selectors by canonical identity, emit the applied overlay IDs/digests in scene/run provenance, and fail closed on ambiguity.

## 5. Proposed Dataset Contract v1.4 amendments

`proposed_dataset_contract_v1.4_amendments.md` proposes, without modifying v1.3:

1. `raw_layout_variant` so physical organization is explicit and adapters reject unknown layouts;
2. `payload_root_overrides` as provenance-pinned, read-only logical-role resolution, never an arbitrary sibling search;
3. `split_assignment_provenance`, preserving raw and experimental split identity separately;
4. `receiver_selection_provenance`, separating official protocol selection from input order;
5. `manifest_record_granularity`, including cooperative pair records and scene trajectory manifests;
6. `derived_observations`, which cannot create physical agents;
7. `unsafe_or_opaque_metadata_encoding`, declaring the bounded decoder and its security policy;
8. `ground_truth_availability`, distinguishing available, partial, hidden, unreleased, not-applicable, and unknown states;
9. `integrity_exception`, a reviewable selector with allowed/blocked uses and evidence;
10. `missing_raw_asset`, distinguishing absent, zero-byte, corrupt, and unreadable source assets from intentional modality absence;
11. clarified annotation-count semantics with unit, task, scope, coordinate frame, temporal basis, supervision origin, and deduplication key.

The proposed deterministic application order is layout -> payload roots -> native manifest -> official split/receiver provenance -> missing assets/exceptions -> bounded metadata decode -> native agent/sensor construction -> derived observations -> ground-truth/annotation masks -> complete provenance emission.

## 6. Aurora environment and reproducibility proposal

Git was initialized locally on branch `main` before Phase 0D metadata work. No commit was created and no raw dataset content is part of the repository.

The audit's historical Python 3.6 environment is not acceptable for GeoProof implementation. The proposal below follows the current official [ALCF Aurora PyTorch guidance](https://docs.alcf.anl.gov/aurora/data-science/frameworks/pytorch/), [Python environment guidance](https://docs.alcf.anl.gov/aurora/data-science/python/), and [PBS execution guidance](https://docs.alcf.anl.gov/aurora/running-jobs-aurora/).

A one-node compute probe under PBS job `8744230` verified the proposed module rather than assuming login-node behavior:

- Python `3.12.12` (conda-forge build);
- PyTorch `2.10.0a0+git449b176`;
- `torch.xpu.is_available() == True`;
- 12 visible XPU devices, all reported as Intel(R) Data Center GPU Max 1550;
- NumPy 2.2.6, PyYAML 6.0.3, SciPy 1.17.0, scikit-learn 1.8.0, pandas 3.0.0, pyarrow 23.0.0, pydantic 2.12.5, transformers 4.57.6, accelerate 1.12.0, DeepSpeed 0.18.5, mpi4py 4.1.1, and Intel Extension for PyTorch 2.10.10+gitd0f992f present;
- Lightning is not module-provided and must not be assumed available.

For the current Aurora software stack, the proposed baseline is:

- load `frameworks/2025.3.1` and pin that module name in run manifests;
- use the module-provided Python/PyTorch/torchvision/XPU stack, accessed through `torch.xpu`;
- treat Intel Extension for PyTorch as module compatibility content, not an application import requirement; current Aurora guidance says its functionality is upstreamed/deprecated for direct use;
- use `xccl` for distributed XPU collectives; do not add legacy `torch_ccl` assumptions;
- do not reinstall or shadow the module's PyTorch, torchvision, or Intel extension packages;
- if GeoProof needs extra pure-Python packages, create a project-scoped virtual environment with `--system-site-packages` and install from an approved lock file;
- run XPU validation and training through PBS compute nodes, not on login nodes;
- preserve `ZE_FLAT_DEVICE_HIERARCHY=FLAT` and the module's device-selector policy unless an approved experiment documents a change;
- use project storage for source and small environments, campaign/approved data paths for immutable datasets, and the Aurora-recommended large-scale environment mechanism only when scaling requires it.

Every run manifest should capture: GeoProof Git SHA and dirty status, context/contract version, all split/integrity overlay IDs and SHA-256 digests, module list, Python/PyTorch/XPU versions, resolved dependency lock, PBS job ID/resource request, environment variables that affect device topology/collectives, dataset root identities, and seeds/determinism settings.

The local-Codex -> SSH -> Aurora -> PBS -> Flare workflow remains:

1. inspect/edit/version only repository artifacts locally;
2. use the single authenticated SSH control session for read-only inspection and explicit submission;
3. stage approved source/configuration to the Aurora project path without modifying raw datasets;
4. submit reproducible PBS scripts with explicit account, queue, walltime, node count, and module load;
5. perform heavy scans, tests, and XPU execution on compute nodes;
6. write logs, inventories, checkpoints, and run manifests to declared Flare project paths;
7. retrieve compact results and provenance for local review before the next phase.

No GeoProof implementation environment was created in Phase 0D; this is a proposal for approval.

## 7. Complete 37-row disposition

The machine-readable action ledger retains each original row's ordinal, fingerprint, dataset, variant, split, issue code, severity, message, occurrence count, classification, rationale, overlay references, allowed/blocked uses, and next action.

| # | Dataset | Audit issue | Classification | Occurrences |
|---:|---|---|---|---:|
| 1 | V2V4Real | representative split payloads byte-identical | quarantined | 1 |
| 2 | DAIR-V2X-C | cooperative pair missing side metadata | quarantined | 1 |
| 3 | DAIR-V2X-C | referenced infrastructure image absent | recoverable acquisition defect | 3,847 |
| 4 | DAIR-V2X-C | native split manifest missing | resolved | 1 |
| 5 | OPV2V | official scenario-count mismatch | still unresolved | 1 |
| 6 | V2V4Real | scenario identifier overlaps train/test | quarantined | 1 |
| 7 | V2X-Real | zero-byte file (audit view 1) | recoverable acquisition defect | 1 |
| 8 | V2X-Real | zero-byte file (audit view 2) | recoverable acquisition defect | 1 |
| 9 | V2X-Real | missing referenced file | recoverable acquisition defect | 1 |
| 10 | V2X-Real | unexpected camera count | recoverable acquisition defect | 139 |
| 11 | V2X-Real | zero-byte file (audit view 3) | recoverable acquisition defect | 1 |
| 12 | V2X-Real | zero-byte file (audit view 4) | recoverable acquisition defect | 1 |
| 13 | V2X-Seq SPD | native split manifest missing | resolved | 1 |
| 14 | V2X-Seq SPD | duplicate/cross-root extraction tree | quarantined | 3,488 |
| 15 | V2X-Seq TFD train | missing referenced HD map | resolved | 11 |
| 16 | V2X-Seq TFD validation | missing referenced HD map | resolved | 5 |
| 17 | V2XSet | unexpected camera count | expected release behavior | 1,884 |
| 18 | DAIR-V2X-I | declared test frames not downloaded | expected release behavior | 3,026 |
| 19 | DAIR-V2X-V | declared test frames not downloaded | expected release behavior | 6,698 |
| 20 | OPV2V | Python-tagged YAML not deserialized | expected release behavior | 392 |
| 21 | OPV2V | Python-tagged YAML not deserialized | expected release behavior | 539 |
| 22 | OPV2V | scenario protocol missing | recoverable acquisition defect | 3 |
| 23 | TUMTraf test | camera calibration absent from raw tree | resolved | 1 |
| 24 | TUMTraf test | published HD map absent from raw tree | resolved | 1 |
| 25 | TUMTraf test | test ground truth unavailable | expected release behavior | 1 |
| 26 | TUMTraf train | camera calibration absent from raw tree | resolved | 1 |
| 27 | TUMTraf train | published HD map absent from raw tree | resolved | 1 |
| 28 | TUMTraf validation | camera calibration absent from raw tree | resolved | 1 |
| 29 | TUMTraf validation | published HD map absent from raw tree | resolved | 1 |
| 30 | V2V4Real train | Python-tagged YAML not deserialized | expected release behavior | 3,986 |
| 31 | V2V4Real test | Python-tagged YAML not deserialized | expected release behavior | 14,210 |
| 32 | V2V4Real validation | agent frame-set mismatch | safe to mask during training | 18 |
| 33 | V2V4Real validation | Python-tagged YAML not deserialized | expected release behavior | 1,514 |
| 34 | V2X-Seq SPD test | test ground truth unavailable | expected release behavior | 1 |
| 35 | V2XSet train | Python-tagged YAML not deserialized | expected release behavior | 248 |
| 36 | V2XSet test | Python-tagged YAML not deserialized | expected release behavior | 246 |
| 37 | V2XSet validation | Python-tagged YAML not deserialized | expected release behavior | 14 |

Rows 7/8 and 11/12 are retained separately because Phase 0C emitted multiple aggregate audit views of the same two physical zero-byte files. The overlay deduplicates the physical files; the action ledger preserves one classification per original aggregate as requested.

## 8. Non-negotiable requirements carried forward

1. Raw dataset trees are immutable; repair is by versioned overlays only.
2. Official splits are recovered from authoritative manifests; absent records stay unassigned. Never invent a split.
3. Split identity and experimental sampling identity remain separate provenance.
4. Train/test leakage is fail-closed. Both V2V4Real copies remain quarantined until authority is established.
5. Cross-product frame-ID equality is not payload identity. DAIR-I data cannot fill a DAIR-C hole without authoritative shared-identity evidence and digest verification.
6. Missing, zero-byte, corrupt, hidden, unreleased, intentionally absent, and synthetically dropped modalities are distinct states.
7. Hidden/unreleased ground truth never becomes a negative target and blocks local ground-truth evaluation.
8. Receiver identity is protocol provenance, never inferred from raw folder/list order.
9. Manifest granularity must preserve the scientific record: DAIR cooperative pairs and TFD scene/timestamp arrays cannot be collapsed into convenient keys.
10. Derived observations cannot create physical agents; specifically, the registered TUMTraf cloud is not a third agent.
11. Python-tagged YAML must use a bounded exact-tag decoder. Unknown tags fail. General object construction is prohibited.
12. Integrity exceptions have canonical selectors, evidence, allowed/blocked uses, approval status, and overlay/run digests.
13. Missing raw assets are never silently converted to intentional or stochastic modality dropout.
14. Annotation counts declare unit, task, scope, temporal basis, coordinate frame, supervision origin, and deduplication semantics.
15. Aurora implementation must target the current supported Python/PyTorch/XPU stack, use PBS for compute, and record complete reproducibility provenance.
16. No adapter, neural model, or authoritative context/contract modification begins before explicit approval.

## 9. Remaining risks and implementation blockers

| Item | Current state | Impact | Required resolution |
|---|---|---|---|
| V2V4Real authoritative duplicate origin | unresolved | Does not block safety because both copies are quarantined; prevents stating whether release or acquisition caused it | Obtain official archive member listings/checksums through authenticated download access or publisher confirmation |
| OPV2V missing scenario identity | unresolved | Prevents complete official inventory and targeted reacquisition | Obtain authoritative 73-scenario manifest or inspect all official archive members |
| DAIR-C 3,847 images | acquisition defect | Blocks affected camera/multimodal use | Reacquire/verify official DAIR-C infrastructure image product and re-run exact inventory |
| DAIR-C pair 2,146 | acquisition defect, quarantined | Blocks that pair in every mode | Recover authoritative DAIR-C metadata/payload or publisher confirmation |
| V2X-Real affected train sequence | acquisition defect, quarantined | Blocks the sequence in every mode | Reacquire and verify all six artifact families against an authoritative inventory |
| OPV2V protocol files | acquisition defect | Blocks protocol/log-replay claims for three scenarios | Reacquire the exact official files; do not synthesize |
| Python decoder ceilings | proposed | Could reject a legitimate extreme fixture or permit unnecessarily large allocations | Approve provisionally, then tune only from the complete observed census and adversarial tests |
| Overlay schema | proposed | Adapters cannot consume it normatively until reviewed | Approve v1.4 direction and freeze a machine schema before Milestone 1 adapter work |

## 10. Decisions requested before implementation

1. Approve the two recovered official split overlays and DAIR cooperative-pair record granularity.
2. Approve the conservative V2V4Real policy that excludes both duplicate copies from all use while origin remains unresolved.
3. Approve whole-sequence quarantine for the corrupted V2X-Real train agent and modality-specific exclusion for the isolated test cam1 failure.
4. Approve LiDAR-only use of records with missing cameras only when all independent required inputs validate and an explicit overlay permits it; such records must not serve as synthetic-dropout examples.
5. Approve whole-scenario camera/multimodal exclusion for V2XSet `2021_09_09_13_20_58`.
6. Approve the official TUM dev-kit as a separate provenance-pinned auxiliary root for R4 calibration/map assets.
7. Approve the v1.4 structured descriptors, overlay application order, and mandatory overlay digests proposed in the amendment document.
8. Approve the hidden/unreleased-ground-truth rule and clarified annotation-count semantics.
9. Approve the bounded YAML decoder design and provisional resource ceilings for later implementation/testing.
10. Approve `frameworks/2025.3.1` plus a project-scoped `--system-site-packages` extension environment as the initial Aurora baseline, subject to a compute-node smoke test at implementation time.
11. Decide whether authenticated publisher/download access should be pursued now for the two unresolved official-inventory questions, or whether their fail-closed quarantines are sufficient to begin Milestone 1 after all other approvals.

Phase 0D stops here for review. No Milestone 1 adapters or neural components have been implemented.
