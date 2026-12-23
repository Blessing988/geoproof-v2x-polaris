# GeoProof-V2X Phase 0C Dataset Audit Report

Generated `2026-08-08T14:40:27+00:00` on `x4311c2s5b0n0`. The scan was metadata-driven and raw-data read-only. No dataset files were renamed, moved, deleted, converted, or preprocessed; no model or adapter code was executed.

## 1. Exact discovered root structure

| Dataset | Observed structure |
|---|---|
| OPV2V | train\|validate\|test\|test_culver_city / scenario / positive vehicle agent / frame.{pcd,yaml} + frame_camera0..3.png; scenario data_protocol.yaml |
| V2XSet | train\|validate\|test / scenario / signed agent (negative infrastructure, nonnegative vehicle) / frame.{pcd,yaml} + frame_camera0..3.png; scenario data_protocol.yaml |
| V2V4Real | train\|val\|test / recording scenario / agents 0 and 1 / frame.{pcd,yaml}; downloaded release has no camera files |
| V2X-Real | train\|val\|test / recording scenario / signed agents (-1,-2 infrastructure; 1,2 vehicle, with subsets) / frame.bin + frame.yaml + role-dependent frame_camN.jpeg |
| DAIR-V2X | three products C/I/V. Metadata/calibration/labels remain in side-specific trees; image and velodyne payload archives are sibling directories. C pairs sides through cooperative/data_info.json |
| V2X-Seq | two products: SPD (DAIR-like vehicle/infrastructure/cooperative trees, per-frame calibration, maps, native track IDs) and TFD (single/cooperative trajectory CSVs, traffic lights, vector maps) |
| TUMTraf-V2X | train\|val\|test / named image and point-cloud streams / point-cloud OpenLABEL stream. Frame properties associate 5 cameras, 2 raw LiDAR clouds, and 1 registered derived cloud |

## 2. Split names and counts

Counts below use logical cooperative frames. For TFD, `num_frames` is the sum of exact unique timestamps in trajectory-scene CSVs while `num_manifest_records` is the number of indexed scene files.

| Dataset | Variant | Split | Scenes | Sequences | Frames | Agents | LiDAR | Cameras | Annotations | Status |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| DAIR-V2X | C_cooperative | trainval_unspecified | 76 | 76 | 6616 | 152 | 13232 | 11213 | 115641 | failed |
| DAIR-V2X | I_single_side | test | 0 | 0 | 0 | 0 | 0 | 0 | 0 | warning |
| DAIR-V2X | I_single_side | train | 5 | 0 | 5042 | 5 | 5042 | 5042 | 232408 | pass |
| DAIR-V2X | I_single_side | val | 5 | 0 | 2016 | 5 | 2016 | 2016 | 93434 | pass |
| DAIR-V2X | V_single_side | test | 0 | 0 | 0 | 0 | 0 | 0 | 0 | warning |
| DAIR-V2X | V_single_side | train | 1 | 0 | 11163 | 1 | 11163 | 11163 | 118496 | pass |
| DAIR-V2X | V_single_side | val | 1 | 0 | 4464 | 1 | 4464 | 4464 | 46299 | pass |
| OPV2V | full | test | 16 | 16 | 2170 | 45 | 5985 | 23940 | 98477 | failed |
| OPV2V | full | test_culver_city | 4 | 4 | 550 | 10 | 1442 | 5768 | 59931 | failed |
| OPV2V | full | train | 43 | 43 | 6374 | 119 | 19575 | 78300 | 321059 | failed |
| OPV2V | full | validate | 9 | 9 | 1980 | 32 | 10478 | 41912 | 512188 | failed |
| TUMTraf-V2X | full_raw_openlabel | test | 10 | 10 | 100 | 20 | 200 | 500 | 0 | warning |
| TUMTraf-V2X | full_raw_openlabel | train | 10 | 10 | 800 | 20 | 1600 | 4000 | 23512 | warning |
| TUMTraf-V2X | full_raw_openlabel | val | 10 | 10 | 100 | 20 | 200 | 500 | 2856 | warning |
| V2V4Real | opv2v_format_lidar_only_observed | test | 9 | 9 | 1993 | 18 | 3986 | 0 | 51555 | failed |
| V2V4Real | opv2v_format_lidar_only_observed | train | 32 | 32 | 7105 | 64 | 14210 | 0 | 145278 | failed |
| V2V4Real | opv2v_format_lidar_only_observed | val | 3 | 3 | 766 | 6 | 1514 | 0 | 16898 | warning |
| V2X-Real | full_lidar_cameras | test | 14 | 14 | 2172 | 46 | 6850 | 22387 | 241002 | failed |
| V2X-Real | full_lidar_cameras | train | 32 | 32 | 3735 | 109 | 12788 | 39035 | 513065 | failed |
| V2X-Real | full_lidar_cameras | val | 6 | 6 | 717 | 23 | 2770 | 8212 | 106689 | pass |
| V2X-Seq | SPD | test | 28 | 28 | 4610 | 56 | 9220 | 9220 | 0 | warning |
| V2X-Seq | SPD | trainval | 67 | 67 | 10761 | 134 | 21522 | 21522 | 250535 | failed |
| V2X-Seq | TFD_cooperative | train | 25574 | 25574 | 2557400 | 51148 | 0 | 0 | 11791200 | failed |
| V2X-Seq | TFD_cooperative | val | 10229 | 10229 | 1022900 | 20458 | 0 | 0 | 4670300 | failed |
| V2X-Seq | TFD_single_infrastructure | train | 39427 | 39427 | 3942700 | 39427 | 0 | 0 | 133783448 | pass |
| V2X-Seq | TFD_single_infrastructure | val | 15770 | 15770 | 1577000 | 15770 | 0 | 0 | 53420158 | pass |
| V2X-Seq | TFD_single_vehicle | train | 40001 | 40001 | 3999873 | 40001 | 0 | 0 | 179866417 | pass |
| V2X-Seq | TFD_single_vehicle | val | 16000 | 16000 | 1599920 | 16000 | 0 | 0 | 71832002 | pass |
| V2XSet | full | test | 19 | 19 | 2834 | 57 | 8756 | 35024 | 199109 | warning |
| V2XSet | full | train | 33 | 33 | 6694 | 96 | 20990 | 82076 | 399226 | failed |
| V2XSet | full | validate | 6 | 6 | 609 | 20 | 2135 | 8540 | 31258 | warning |

## 3. Scene, sequence, and frame interpretation

OpenCOOD-family scenario directories are both scene and temporal-sequence boundaries; numeric filename prefixes remain source frame offsets because the raw metadata does not publish physical timestamps. DAIR-C and SPD logical frames are explicit cooperative pair records. DAIR I/V records remain standalone. TUMTraf recording sequences are derived reproducibly from greater-than-10-second gaps between native timestamps and are marked derived. TFD JSONL records are scene-level trajectory manifests with their exact timestamp arrays, avoiding a many-gigabyte repetition of the same CSV paths.

## 4. Agent topology and counts

- **OPV2V:** Vehicle-only V2V. The raw release does not designate a receiver per logical frame.
- **V2XSet:** Mixed synthetic vehicle/infrastructure scenarios. Negative IDs are retained; role is a separate field.
- **V2V4Real:** Two real vehicles per recording. Raw receiver identity is not encoded.
- **V2X-Real:** Real heterogeneous signed agents. VC/IC/V2V/I2I are official evaluator selections, not raw folder-order semantics.
- **DAIR-V2X:** C is one vehicle plus one infrastructure observation under the official vehicle-centric VIC protocol; I/V are standalone products.
- **V2X-Seq:** SPD is vehicle/infrastructure paired tracking; TFD has cooperative and single-view trajectory products.
- **TUMTraf-V2X:** One moving vehicle and one static S110 infrastructure installation. The registered combined cloud is derived, never a third agent.

`num_agents` means distinct `(scene_id, agent_id)` identities, not per-frame agent observations.

## 5. Modalities

- **DAIR-V2X / C_cooperative / trainval_unspecified:** LiDAR, camera
- **DAIR-V2X / I_single_side / test:** metadata/labels only
- **DAIR-V2X / I_single_side / train:** LiDAR, camera
- **DAIR-V2X / I_single_side / val:** LiDAR, camera
- **DAIR-V2X / V_single_side / test:** metadata/labels only
- **DAIR-V2X / V_single_side / train:** LiDAR, camera
- **DAIR-V2X / V_single_side / val:** LiDAR, camera
- **OPV2V / full / test:** LiDAR, camera
- **OPV2V / full / test_culver_city:** LiDAR, camera
- **OPV2V / full / train:** LiDAR, camera
- **OPV2V / full / validate:** LiDAR, camera
- **TUMTraf-V2X / full_raw_openlabel / test:** LiDAR, camera
- **TUMTraf-V2X / full_raw_openlabel / train:** LiDAR, camera
- **TUMTraf-V2X / full_raw_openlabel / val:** LiDAR, camera
- **V2V4Real / opv2v_format_lidar_only_observed / test:** LiDAR
- **V2V4Real / opv2v_format_lidar_only_observed / train:** LiDAR
- **V2V4Real / opv2v_format_lidar_only_observed / val:** LiDAR
- **V2X-Real / full_lidar_cameras / test:** LiDAR, camera
- **V2X-Real / full_lidar_cameras / train:** LiDAR, camera
- **V2X-Real / full_lidar_cameras / val:** LiDAR, camera
- **V2X-Seq / SPD / test:** LiDAR, camera, maps
- **V2X-Seq / SPD / trainval:** LiDAR, camera, maps
- **V2X-Seq / TFD_cooperative / train:** maps, trajectories/signals
- **V2X-Seq / TFD_cooperative / val:** maps, trajectories/signals
- **V2X-Seq / TFD_single_infrastructure / train:** maps, trajectories/signals
- **V2X-Seq / TFD_single_infrastructure / val:** maps, trajectories/signals
- **V2X-Seq / TFD_single_vehicle / train:** maps, trajectories/signals
- **V2X-Seq / TFD_single_vehicle / val:** maps, trajectories/signals
- **V2XSet / full / test:** LiDAR, camera
- **V2XSet / full / train:** LiDAR, camera
- **V2XSet / full / validate:** LiDAR, camera

## 6. Calibration and pose organization

OPV2V/V2XSet and V2X-Real embed camera intrinsics/extrinsics and agent/LiDAR poses in per-frame YAML. V2V4Real stores NumPy-tagged pose matrices in YAML; the auditor records their path/locator without unsafe construction. DAIR and SPD use explicit per-frame JSON transform chains (vehicle LiDAR→NovAtel→world; infrastructure virtual-LiDAR→world; LiDAR/virtual-LiDAR→camera plus intrinsics). TUMTraf stores the vehicle-LiDAR→S110-LiDAR transform inside each OpenLABEL frame; standalone camera calibration files are absent from the downloaded tree.

## 7. Timing and synchronization

- **DAIR-V2X / C_cooperative / trainval_unspecified:** native_per_sensor_integer_timestamps_near_sync_or_async
- **DAIR-V2X / I_single_side / test:** per-sensor native timestamps when published; no cooperative pairing
- **DAIR-V2X / I_single_side / train:** per-sensor native timestamps when published; no cooperative pairing
- **DAIR-V2X / I_single_side / val:** per-sensor native timestamps when published; no cooperative pairing
- **DAIR-V2X / V_single_side / test:** per-sensor native timestamps when published; no cooperative pairing
- **DAIR-V2X / V_single_side / train:** per-sensor native timestamps when published; no cooperative pairing
- **DAIR-V2X / V_single_side / val:** per-sensor native timestamps when published; no cooperative pairing
- **OPV2V / full / test:** simulator_frame_index_no_absolute_timestamp
- **OPV2V / full / test_culver_city:** simulator_frame_index_no_absolute_timestamp
- **OPV2V / full / train:** simulator_frame_index_no_absolute_timestamp
- **OPV2V / full / validate:** simulator_frame_index_no_absolute_timestamp
- **TUMTraf-V2X / full_raw_openlabel / test:** ros_timestamps_with_native_frame_property_associations
- **TUMTraf-V2X / full_raw_openlabel / train:** ros_timestamps_with_native_frame_property_associations
- **TUMTraf-V2X / full_raw_openlabel / val:** ros_timestamps_with_native_frame_property_associations
- **V2V4Real / opv2v_format_lidar_only_observed / test:** ordered_frame_index_no_absolute_timestamp
- **V2V4Real / opv2v_format_lidar_only_observed / train:** ordered_frame_index_no_absolute_timestamp
- **V2V4Real / opv2v_format_lidar_only_observed / val:** ordered_frame_index_no_absolute_timestamp
- **V2X-Real / full_lidar_cameras / test:** gps_synchronized_lidar_with_post_matched_cameras_no_raw_timestamp_field
- **V2X-Real / full_lidar_cameras / train:** gps_synchronized_lidar_with_post_matched_cameras_no_raw_timestamp_field
- **V2X-Real / full_lidar_cameras / val:** gps_synchronized_lidar_with_post_matched_cameras_no_raw_timestamp_field
- **V2X-Seq / SPD / test:** native_per_sensor_integer_timestamps_with_explicit_cooperative_pairs
- **V2X-Seq / SPD / trainval:** native_per_sensor_integer_timestamps_with_explicit_cooperative_pairs
- **V2X-Seq / TFD_cooperative / train:** native_decimal_seconds_in_trajectory_tables
- **V2X-Seq / TFD_cooperative / val:** native_decimal_seconds_in_trajectory_tables
- **V2X-Seq / TFD_single_infrastructure / train:** native_decimal_seconds_in_trajectory_tables
- **V2X-Seq / TFD_single_infrastructure / val:** native_decimal_seconds_in_trajectory_tables
- **V2X-Seq / TFD_single_vehicle / train:** native_decimal_seconds_in_trajectory_tables
- **V2X-Seq / TFD_single_vehicle / val:** native_decimal_seconds_in_trajectory_tables
- **V2XSet / full / test:** simulator_frame_index_no_absolute_timestamp
- **V2XSet / full / train:** simulator_frame_index_no_absolute_timestamp
- **V2XSet / full / validate:** simulator_frame_index_no_absolute_timestamp

DAIR/SPD sensor timestamps and pairing offsets are preserved as published strings; they are not rounded to floating point. TUMTraf preserves every sensor filename timestamp and its signed delta from the OpenLABEL reference timestamp. No nominal rate is invented where only an ordinal frame prefix exists.

## 8. Annotation formats and source classes

| Dataset | Variant | Split | Format | Source classes | World labels | Local labels |
|---|---|---|---|---|---|---|
| DAIR-V2X | C_cooperative | trainval_unspecified | DAIR JSON side labels plus cooperative world labels | barrow, bus, car, truck, unknowns_movable, van | True | True |
| DAIR-V2X | I_single_side | test | DAIR local JSON labels | none/hidden | False | False |
| DAIR-V2X | I_single_side | train | DAIR local JSON labels | Barrowlist, Bus, Car, Cyclist, Motorcyclist, Pedestrian, Trafficcone, Truck, Van | False | True |
| DAIR-V2X | I_single_side | val | DAIR local JSON labels | Barrowlist, Bus, Car, Cyclist, Motorcyclist, Pedestrian, Trafficcone, Truck, Van | False | True |
| DAIR-V2X | V_single_side | test | DAIR local JSON labels | none/hidden | False | False |
| DAIR-V2X | V_single_side | train | DAIR local JSON labels | Bus, Car, Cyclist, Motorcyclist, Pedestrian, Trafficcone, Tricyclist, Truck, Van | False | True |
| DAIR-V2X | V_single_side | val | DAIR local JSON labels | Bus, Car, Cyclist, Motorcyclist, Pedestrian, Trafficcone, Tricyclist, Truck, Van | False | True |
| OPV2V | full | test | per-agent YAML with embedded annotations/calibration | vehicle | False | True |
| OPV2V | full | test_culver_city | per-agent YAML with embedded annotations/calibration | vehicle | False | True |
| OPV2V | full | train | per-agent YAML with embedded annotations/calibration | vehicle | False | True |
| OPV2V | full | validate | per-agent YAML with embedded annotations/calibration | vehicle | False | True |
| TUMTraf-V2X | full_raw_openlabel | test | ASAM OpenLABEL JSON | none/hidden | False | False |
| TUMTraf-V2X | full_raw_openlabel | train | ASAM OpenLABEL JSON | BICYCLE, BUS, CAR, EMERGENCY_VEHICLE, MOTORCYCLE, PEDESTRIAN, TRAILER, TRUCK, VAN | False | False |
| TUMTraf-V2X | full_raw_openlabel | val | ASAM OpenLABEL JSON | BICYCLE, BUS, CAR, EMERGENCY_VEHICLE, MOTORCYCLE, PEDESTRIAN, TRAILER, TRUCK, VAN | False | False |
| V2V4Real | opv2v_format_lidar_only_observed | test | per-agent YAML with embedded annotations/calibration | BicycleRider, Bus, Car, ConcreteTruck, Pedestrian, Scooter, Truck, Van | False | True |
| V2V4Real | opv2v_format_lidar_only_observed | train | per-agent YAML with embedded annotations/calibration | Bus, Car, ConcreteTruck, Pedestrian, ScooterRider, Truck, Van | False | True |
| V2V4Real | opv2v_format_lidar_only_observed | val | per-agent YAML with embedded annotations/calibration | Car, ConcreteTruck | False | True |
| V2X-Real | full_lidar_cameras | test | per-agent YAML with embedded annotations/calibration | BicycleRider, Bus, Car, ConcreteTruck, Motorcycle, MotorcyleRider, Pedestrian, ScooterRider, TrashCan, Truck, Van | False | True |
| V2X-Real | full_lidar_cameras | train | per-agent YAML with embedded annotations/calibration | BicycleRider, Bus, Car, ConcreteTruck, ConstructionCart, Motorcycle, MotorcyleRider, Pedestrian, RoadWorker, Scooter, ScooterRider, TrashCan, Truck, Van | False | True |
| V2X-Real | full_lidar_cameras | val | per-agent YAML with embedded annotations/calibration | BicycleRider, Bus, Car, ConcreteTruck, Pedestrian, Scooter, ScooterRider, TrashCan, Truck, Van | False | True |
| V2X-Seq | SPD | test | DAIR-style JSON with native track IDs and cooperative reference-frame labels | none/hidden | False | False |
| V2X-Seq | SPD | trainval | DAIR-style JSON with native track IDs and cooperative reference-frame labels | Barrowlist, Bus, Car, Cyclist, Motorcyclist, Pedestrian, Tricyclist, Truck, Van | False | True |
| V2X-Seq | TFD_cooperative | train | CSV trajectories, traffic lights, and JSON vector maps | BUS, CAR, TRUCK, UNKNOWN, VAN, VEHICLE | False | False |
| V2X-Seq | TFD_cooperative | val | CSV trajectories, traffic lights, and JSON vector maps | BUS, CAR, TRUCK, UNKNOWN, VAN, VEHICLE | False | False |
| V2X-Seq | TFD_single_infrastructure | train | CSV trajectories, traffic lights, and JSON vector maps | BUS, CAR, CYCLIST, MOTORCYCLIST, PEDESTRIAN, TRAFFICCONE, TRICYCLIST, TRUCK, UNKNOWN, UNKNOWN_UNMOVABLE, VAN | False | False |
| V2X-Seq | TFD_single_infrastructure | val | CSV trajectories, traffic lights, and JSON vector maps | BUS, CAR, CYCLIST, MOTORCYCLIST, PEDESTRIAN, TRAFFICCONE, TRICYCLIST, TRUCK, UNKNOWN, UNKNOWN_UNMOVABLE, VAN | False | False |
| V2X-Seq | TFD_single_vehicle | train | CSV trajectories, traffic lights, and JSON vector maps | BUS, CAR, CYCLIST, MOTORCYCLIST, PEDESTRIAN, TRICYCLIST, TRUCK, UNKNOWN, VAN, VEHICLE | False | False |
| V2X-Seq | TFD_single_vehicle | val | CSV trajectories, traffic lights, and JSON vector maps | BUS, CAR, CYCLIST, MOTORCYCLIST, PEDESTRIAN, TRICYCLIST, TRUCK, UNKNOWN, VAN, VEHICLE | False | False |
| V2XSet | full | test | per-agent YAML with embedded annotations/calibration | vehicle | False | True |
| V2XSet | full | train | per-agent YAML with embedded annotations/calibration | vehicle | False | True |
| V2XSet | full | validate | per-agent YAML with embedded annotations/calibration | vehicle | False | True |

Raw class names are never collapsed to benchmark superclasses. DAIR occlusion/truncation fields, SPD track IDs and side provenance, V2X-Real full Euler orientation, and TUMTraf cuboid attributes/UUIDs remain explicit.

## 9. Temporal, tracking, and forecasting availability

- **DAIR-V2X / C_cooperative / trainval_unspecified:** temporal=True, tracking=False (unique IDs=0), trajectories=False
- **DAIR-V2X / I_single_side / test:** temporal=False, tracking=False (unique IDs=0), trajectories=False
- **DAIR-V2X / I_single_side / train:** temporal=False, tracking=False (unique IDs=0), trajectories=False
- **DAIR-V2X / I_single_side / val:** temporal=False, tracking=False (unique IDs=0), trajectories=False
- **DAIR-V2X / V_single_side / test:** temporal=False, tracking=False (unique IDs=0), trajectories=False
- **DAIR-V2X / V_single_side / train:** temporal=False, tracking=False (unique IDs=0), trajectories=False
- **DAIR-V2X / V_single_side / val:** temporal=False, tracking=False (unique IDs=0), trajectories=False
- **OPV2V / full / test:** temporal=True, tracking=False (unique IDs=0), trajectories=False
- **OPV2V / full / test_culver_city:** temporal=True, tracking=False (unique IDs=0), trajectories=False
- **OPV2V / full / train:** temporal=True, tracking=False (unique IDs=0), trajectories=False
- **OPV2V / full / validate:** temporal=True, tracking=False (unique IDs=0), trajectories=False
- **TUMTraf-V2X / full_raw_openlabel / test:** temporal=True, tracking=False (unique IDs=0), trajectories=False
- **TUMTraf-V2X / full_raw_openlabel / train:** temporal=True, tracking=True (unique IDs=366), trajectories=False
- **TUMTraf-V2X / full_raw_openlabel / val:** temporal=True, tracking=True (unique IDs=352), trajectories=False
- **V2V4Real / opv2v_format_lidar_only_observed / test:** temporal=True, tracking=True (unique IDs=378), trajectories=False
- **V2V4Real / opv2v_format_lidar_only_observed / train:** temporal=True, tracking=True (unique IDs=1419), trajectories=False
- **V2V4Real / opv2v_format_lidar_only_observed / val:** temporal=True, tracking=True (unique IDs=102), trajectories=False
- **V2X-Real / full_lidar_cameras / test:** temporal=True, tracking=False (unique IDs=0), trajectories=False
- **V2X-Real / full_lidar_cameras / train:** temporal=True, tracking=False (unique IDs=0), trajectories=False
- **V2X-Real / full_lidar_cameras / val:** temporal=True, tracking=False (unique IDs=0), trajectories=False
- **V2X-Seq / SPD / test:** temporal=True, tracking=True (unique IDs=0), trajectories=False
- **V2X-Seq / SPD / trainval:** temporal=True, tracking=True (unique IDs=7594), trajectories=False
- **V2X-Seq / TFD_cooperative / train:** temporal=True, tracking=True (unique IDs=117912), trajectories=True
- **V2X-Seq / TFD_cooperative / val:** temporal=True, tracking=True (unique IDs=46703), trajectories=True
- **V2X-Seq / TFD_single_infrastructure / train:** temporal=True, tracking=True (unique IDs=2689382), trajectories=True
- **V2X-Seq / TFD_single_infrastructure / val:** temporal=True, tracking=True (unique IDs=1072971), trajectories=True
- **V2X-Seq / TFD_single_vehicle / train:** temporal=True, tracking=True (unique IDs=6046529), trajectories=True
- **V2X-Seq / TFD_single_vehicle / val:** temporal=True, tracking=True (unique IDs=2418700), trajectories=True
- **V2XSet / full / test:** temporal=True, tracking=False (unique IDs=0), trajectories=False
- **V2XSet / full / train:** temporal=True, tracking=False (unique IDs=0), trajectories=False
- **V2XSet / full / validate:** temporal=True, tracking=False (unique IDs=0), trajectories=False

## 10. Integrity problems

| Severity | Dataset | Variant | Split | Code | Count | Finding |
|---|---|---|---|---|---:|---|
| critical | V2V4Real | opv2v_format_lidar_only_observed | train|test | `representative_split_payloads_byte_identical` | 1 | A bounded YAML/PCD comparison confirms byte-identical payloads for an overlapping train/test scenario. |
| error | DAIR-V2X | C_cooperative | trainval_unspecified | `cooperative_pair_missing_side_metadata` | 1 | A cooperative pair cannot be joined to one or both side metadata records. |
| error | DAIR-V2X | C_cooperative | trainval_unspecified | `missing_referenced_file` | 3847 | A metadata record or frame references a file that is absent. |
| error | DAIR-V2X | C_cooperative | trainval_unspecified | `native_split_manifest_missing` | 1 | The downloaded DAIR-V2X-C tree is labeled train&val but contains no native C split manifest; frames remain trainval_unspecified. |
| error | OPV2V | full | all | `official_scenario_count_mismatch` | 1 | The total on-disk scenario count differs from the official documented release count. |
| error | V2V4Real | opv2v_format_lidar_only_observed | train|test | `scenario_identifier_split_overlap` | 1 | The same raw scenario identifier occurs in multiple splits. |
| error | V2X-Real | full_lidar_cameras | test | `zero_byte_file` | 1 | A source frame file has zero bytes. |
| error | V2X-Real | full_lidar_cameras | test | `zero_byte_file` | 1 | A referenced file has zero bytes. |
| error | V2X-Real | full_lidar_cameras | train | `missing_referenced_file` | 1 | A metadata record or frame references a file that is absent. |
| error | V2X-Real | full_lidar_cameras | train | `unexpected_camera_count` | 139 | A frame's observed camera count differs from the release/role expectation. |
| error | V2X-Real | full_lidar_cameras | train | `zero_byte_file` | 1 | A source frame file has zero bytes. |
| error | V2X-Real | full_lidar_cameras | train | `zero_byte_file` | 1 | A referenced file has zero bytes. |
| error | V2X-Seq | SPD | trainval | `native_split_manifest_missing` | 1 | SPD train & val is combined on disk and no native split manifest is present; split remains trainval. |
| error | V2X-Seq | SPD | trainval | `unexpected_duplicate_or_cross_dataset_extraction_tree` | 3488 | An extra image tree exists outside the documented SPD payload roots and is not referenced by SPD data_info. |
| error | V2X-Seq | TFD_cooperative | train | `missing_referenced_file` | 11 | A metadata record or frame references a file that is absent. |
| error | V2X-Seq | TFD_cooperative | val | `missing_referenced_file` | 5 | A metadata record or frame references a file that is absent. |
| error | V2XSet | full | train | `unexpected_camera_count` | 1884 | A frame's observed camera count differs from the release/role expectation. |
| warning | DAIR-V2X | I_single_side | test | `declared_split_frames_not_downloaded` | 3026 | Native split_data declares frame identifiers absent from the downloaded train&val product metadata. |
| warning | DAIR-V2X | V_single_side | test | `declared_split_frames_not_downloaded` | 6698 | Native split_data declares frame identifiers absent from the downloaded train&val product metadata. |
| warning | OPV2V | full | test | `python_tagged_yaml_not_deserialized` | 392 | Python/NumPy YAML tags were observed and intentionally not constructed. |
| warning | OPV2V | full | train | `python_tagged_yaml_not_deserialized` | 539 | Python/NumPy YAML tags were observed and intentionally not constructed. |
| warning | OPV2V | full | train | `scenario_protocol_missing` | 3 | Synthetic scenario is missing data_protocol.yaml. |
| warning | TUMTraf-V2X | full_raw_openlabel | test | `camera_calibration_files_not_present` | 1 | No standalone camera calibration files were discovered; camera calibration remains unavailable in this raw OpenLABEL tree. |
| warning | TUMTraf-V2X | full_raw_openlabel | test | `published_hd_maps_absent_from_downloaded_tree` | 1 | Official TUMTraf documentation describes HD maps, but no map directory is present in this downloaded release tree. |
| warning | TUMTraf-V2X | full_raw_openlabel | test | `test_ground_truth_unavailable` | 1 | Downloaded test OpenLABEL frame files contain no object ground truth; test labels must be treated as hidden/unavailable. |
| warning | TUMTraf-V2X | full_raw_openlabel | train | `camera_calibration_files_not_present` | 1 | No standalone camera calibration files were discovered; camera calibration remains unavailable in this raw OpenLABEL tree. |
| warning | TUMTraf-V2X | full_raw_openlabel | train | `published_hd_maps_absent_from_downloaded_tree` | 1 | Official TUMTraf documentation describes HD maps, but no map directory is present in this downloaded release tree. |
| warning | TUMTraf-V2X | full_raw_openlabel | val | `camera_calibration_files_not_present` | 1 | No standalone camera calibration files were discovered; camera calibration remains unavailable in this raw OpenLABEL tree. |
| warning | TUMTraf-V2X | full_raw_openlabel | val | `published_hd_maps_absent_from_downloaded_tree` | 1 | Official TUMTraf documentation describes HD maps, but no map directory is present in this downloaded release tree. |
| warning | V2V4Real | opv2v_format_lidar_only_observed | test | `python_tagged_yaml_not_deserialized` | 3986 | Python/NumPy YAML tags were observed and intentionally not constructed. |
| warning | V2V4Real | opv2v_format_lidar_only_observed | train | `python_tagged_yaml_not_deserialized` | 14210 | Python/NumPy YAML tags were observed and intentionally not constructed. |
| warning | V2V4Real | opv2v_format_lidar_only_observed | val | `agent_frame_set_mismatch` | 18 | Agent frame identifiers do not cover the scenario's logical-frame union. |
| warning | V2V4Real | opv2v_format_lidar_only_observed | val | `python_tagged_yaml_not_deserialized` | 1514 | Python/NumPy YAML tags were observed and intentionally not constructed. |
| warning | V2X-Seq | SPD | test | `test_ground_truth_unavailable` | 1 | SPD test metadata references label paths, but local/cooperative ground truth is intentionally absent from the downloaded test release. |
| warning | V2XSet | full | test | `python_tagged_yaml_not_deserialized` | 248 | Python/NumPy YAML tags were observed and intentionally not constructed. |
| warning | V2XSet | full | train | `python_tagged_yaml_not_deserialized` | 246 | Python/NumPy YAML tags were observed and intentionally not constructed. |
| warning | V2XSet | full | validate | `python_tagged_yaml_not_deserialized` | 14 | Python/NumPy YAML tags were observed and intentionally not constructed. |

Full bounded examples are in `dataset_issues.json`.

## 11. Unresolved semantics

- Physical timestamps and nominal sampling rates are unresolved for OPV2V, V2XSet, V2V4Real, and V2X-Real raw frame prefixes.
- Raw receiver identity is unresolved for OPV2V, V2XSet, V2V4Real, TUMTraf, and V2X-Real; V2X-Real receiver modes are evaluator selections.
- V2V4Real axis names and safe numeric decoding of Python-tagged pose matrices require a separately validated reference decoder; no unsafe YAML loader is used.
- V2X-Real binary LiDAR field layout, padding policy, and world/map axis names are not declared by the raw files and remain unresolved in this metadata audit.
- DAIR-C and SPD train/validation membership cannot be recovered from the downloaded trees because the required native split manifests are absent.
- TUMTraf camera calibration is absent from this raw tree; OpenLABEL coordinate_systems is empty in representative files, so only explicit per-frame LiDAR registration is asserted.
- TFD global coordinate axis/EPSG semantics are not encoded in the CSV header and are not guessed.

## 12. Adapter normalization required

- **OPV2V:** Preserve scenario and actor IDs; expose frame prefix as source_frame_offset; retain embedded camera calibration and local-visibility object scope; leave physical time/receiver unknown.
- **V2XSet:** Apply signed-ID role mapping with independent RSU evidence; otherwise retain OPV2V organization and unresolved receiver.
- **V2V4Real:** Use bounded schema parsing for Python-tagged YAML; preserve 4x4 pose reference and native object IDs; treat observed release as LiDAR-only.
- **V2X-Real:** Preserve 9D orientation, original multi-class names, role-dependent camera counts, raw signed IDs, and evaluator-selected receiver modes.
- **DAIR-V2X:** Join C through cooperative metadata, not numeric proximity; retain separate camera/LiDAR timestamps, side-local labels, world labels, transform chains, and system_error_offset.
- **V2X-Seq:** Keep SPD and TFD separate. SPD uses vehicle-LiDAR reference annotations with native track IDs; TFD is indexed as trajectory scenes with exact timestamp lists and native maps/signals.
- **TUMTraf-V2X:** Use frame_properties as native association authority; keep physical stream names; keep raw clouds under agents and registered cloud as derived; retain OpenLABEL UUID tracks.

## 13. Differences from Dataset Contract v1.3

- The downloaded OPV2V release contains 72 scenarios, while the official OpenCOOD documentation states 73.
- The downloaded V2V4Real OPV2V-format variant is LiDAR-only on disk and contains one byte-identical scenario in both train and test.
- DAIR payloads are sibling extraction roots rather than the nested layout expected by official code; DAIR-C has missing referenced infrastructure images and lacks a cooperative split manifest.
- V2X-Seq SPD payloads are also sibling roots, and an additional unreferenced image extraction tree exists. SPD train/val is not separable from current raw metadata.
- TUMTraf R4 raw OpenLABEL is present, but the downloaded tree contains no HD-map/calibration directory and test object ground truth is empty/hidden.
- V2X-Real's VC/IC/V2V/I2I mode is not stored per scenario; a future adapter must require an explicit evaluator-mode argument rather than deriving receiver from folder order.

## 14. Recommended Dataset Contract amendments before Milestone 1

1. Add `raw_layout_variant` and `payload_root_overrides` so archive extraction layout is distinct from dataset semantics.
2. Add `split_assignment_provenance` with values such as native manifest, directory-native, evaluator-derived, combined-unspecified, and hidden-test.
3. Add `receiver_selection_provenance`; distinguish a raw receiver from an evaluation-protocol receiver and an unbound topology.
4. Add `manifest_record_granularity` so sensor frames and trajectory scenes can coexist without pretending a TFD scene is one physical sensor frame.
5. Add `derived_observations` to the canonical audit/index layer for registered/fused clouds that are not physical agents.
6. Add explicit `unsafe_or_opaque_metadata_encoding` for NumPy/Python-tagged YAML and require safe reference-equivalence decoding tests before adapter use.
7. Add `ground_truth_availability` per split/annotation scope so empty hidden-test OpenLABEL files are not interpreted as negative scenes.
8. Add `integrity_exception`/`missing_raw_asset` masks so known download defects cannot silently become modality dropout training examples.
9. Clarify that `num_annotations` counts the primary evaluation scope and must not double-count local and cooperative copies of the same object.
10. Require exact version/checksum manifests from acquisition for releases whose published counts or split files do not match the extracted tree; payload hashing remains a separately authorized operation.

## Reproducibility and reference validation

Configs used:

- `DAIR-V2X` — https://github.com/AIR-THU/DAIR-V2X/blob/main/docs/get_started.md
- `OPV2V` — https://github.com/DerrickXuNu/OpenCOOD/blob/main/docs/md_files/data_intro.md
- `TUMTraf-V2X` — https://github.com/tum-traffic-dataset/coopdet3d
- `V2V4Real` — https://github.com/ucla-mobility/v2v4real
- `V2X-Real` — https://github.com/ucla-mobility/V2X-Real
- `V2X-Seq` — https://github.com/AIR-THU/DAIR-V2X-Seq/blob/main/docs/get_started.md
- `V2XSet` — https://github.com/DerrickXuNu/OpenCOOD/blob/main/docs/md_files/data_intro.md

The official repositories were used as semantic validators only. No upstream loader or model repository is imported into GeoProof production code.
