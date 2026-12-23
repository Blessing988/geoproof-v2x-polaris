"""Strict deterministic camera and LiDAR payload decoding without encoders."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import io
import os
from pathlib import Path
import struct
from typing import BinaryIO, Iterator, Literal

import numpy as np
from PIL import Image, UnidentifiedImageError
import torch

from geoproof.contracts.v1_5 import CooperativeScene
from geoproof.exceptions import AdapterValidationError, MissingAssetError
from geoproof.model_input.timing import (
    CAMERA_DECODE,
    CAMERA_PREPROCESS,
    CAMERA_RAW_FILE_HASH_READ,
    CAMERA_SENSOR_PATH_OPEN,
    CAMERA_VERIFY,
    LIDAR_BIN_DECODE,
    LIDAR_PCD_DECODE,
    LIDAR_RAW_FILE_HASH_READ,
    LIDAR_SENSOR_PATH_OPEN,
    OTHER_FILE_PATH_OPEN,
    OTHER_RAW_FILE_HASH_READ,
    record_decoded_payload,
    record_payload_stage,
)
from geoproof.model_input.types import (
    CameraPreprocessingPolicy,
    PCD_EXACT_BOUNDARY_DISPOSITION,
    PCD_ZERO_TAIL_DISPOSITION,
    PCD_ZERO_TAIL_POLICY_ID,
)


MAX_PCD_HEADER_BYTES = 65_536
MAX_IMAGE_PIXELS = 100_000_000
PayloadRootKey = tuple[str, str, str]
_PayloadKind = Literal["camera", "lidar", "other"]


@dataclass(frozen=True, slots=True)
class DecodedCamera:
    rgb_chw: torch.Tensor
    original_height: int
    original_width: int
    raw_mode: str
    raw_sha256: str


@dataclass(frozen=True, slots=True)
class PreprocessedCamera:
    rgb_chw: torch.Tensor
    resize_scale_y: float
    resize_scale_x: float
    crop_top: int
    crop_left: int
    pad_top: int
    pad_bottom: int
    pad_left: int
    pad_right: int


@dataclass(frozen=True, slots=True)
class PCDPayloadBoundary:
    policy_id: str
    disposition: str
    declared_compressed_size: int
    declared_uncompressed_size: int
    tail_length: int


@dataclass(frozen=True, slots=True)
class DecodedLidar:
    values: np.ndarray
    feature_names: tuple[str, ...]
    feature_dtypes: tuple[str, ...]
    xyz_column_indices: tuple[int, int, int]
    point_valid: np.ndarray
    storage_format: str
    raw_sha256: str
    raw_file_size_bytes: int
    payload_boundary: PCDPayloadBoundary | None


def payload_root_key(scene: CooperativeScene) -> PayloadRootKey:
    """Return the canonical runtime payload-root selector for one scene.

    ``data_ref`` is relative to the adapter's declared extracted product root,
    not necessarily to a dataset-family directory. Dataset ID alone is
    insufficient when a batch contains multiple physical products from the
    same dataset family, such as SPD train/validation and test.
    """

    dataset = scene.provenance.dataset
    return (
        dataset.dataset_id,
        dataset.raw_layout_variant.layout_id,
        dataset.raw_split,
    )


def _path_open_stage(kind: _PayloadKind) -> str:
    return {
        "camera": CAMERA_SENSOR_PATH_OPEN,
        "lidar": LIDAR_SENSOR_PATH_OPEN,
        "other": OTHER_FILE_PATH_OPEN,
    }[kind]


def _hash_read_stage(kind: _PayloadKind) -> str:
    return {
        "camera": CAMERA_RAW_FILE_HASH_READ,
        "lidar": LIDAR_RAW_FILE_HASH_READ,
        "other": OTHER_RAW_FILE_HASH_READ,
    }[kind]


@contextmanager
def _open_payload(path: Path, *, kind: _PayloadKind) -> Iterator[BinaryIO]:
    """Open one payload while measuring only the actual ``Path.open`` call."""

    with record_payload_stage(_path_open_stage(kind)):
        stream = path.open("rb")
    try:
        yield stream
    finally:
        stream.close()


def _file_sha256(path: Path, *, kind: _PayloadKind) -> str:
    digest = hashlib.sha256()
    with record_payload_stage(_hash_read_stage(kind)) as measurement:
        with _open_payload(path, kind=kind) as stream:
            while chunk := stream.read(1024 * 1024):
                measurement.add_bytes_read(len(chunk))
                digest.update(chunk)
    return digest.hexdigest()


def file_sha256(path: Path) -> str:
    return _file_sha256(path, kind="other")


def resolve_data_ref(dataset_root: Path, data_ref: str) -> Path:
    if not data_ref or Path(data_ref).is_absolute():
        raise AdapterValidationError(
            f"Canonical data_ref must be a non-empty root-relative path: {data_ref!r}"
        )
    root = dataset_root.resolve()
    candidate = (root / Path(*data_ref.split("/"))).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as error:
        raise AdapterValidationError(
            f"Canonical data_ref escapes its registered dataset root: {data_ref!r}"
        ) from error
    return candidate


def _require_payload(path: Path) -> None:
    if not path.is_file():
        raise MissingAssetError(f"Sensor payload is absent: {path}")
    if path.stat().st_size <= 0:
        raise MissingAssetError(f"Sensor payload is empty: {path}")


def decode_camera(path: Path) -> DecodedCamera:
    _require_payload(path)
    raw_digest = _file_sha256(path, kind="camera")
    previous_limit = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
    try:
        with record_payload_stage(CAMERA_VERIFY):
            with _open_payload(path, kind="camera") as probe_stream:
                with Image.open(probe_stream) as probe:
                    probe.verify()
        with record_payload_stage(CAMERA_DECODE):
            with _open_payload(path, kind="camera") as source_stream:
                with Image.open(source_stream) as source:
                    raw_mode = source.mode
                    rgb = source.convert("RGB")
                    width, height = rgb.size
                    array = np.asarray(rgb, dtype=np.uint8).copy()
    except (UnidentifiedImageError, OSError, ValueError) as error:
        # ``Image.open(path)`` historically exposed the path in Pillow's
        # UnidentifiedImageError text.  Passing an already-open stream is
        # necessary to isolate actual path-open latency, but Pillow would then
        # expose the stream repr instead.  Preserve the predecessor public
        # error exactly without performing a second probe or changing policy.
        detail = (
            f"cannot identify image file {os.fspath(path)!r}"
            if isinstance(error, UnidentifiedImageError)
            else str(error)
        )
        raise AdapterValidationError(
            f"Malformed camera payload {path}: {detail}"
        ) from error
    finally:
        Image.MAX_IMAGE_PIXELS = previous_limit
    if array.shape != (height, width, 3) or height <= 0 or width <= 0:
        raise AdapterValidationError(f"Decoded camera payload has invalid shape: {path}")
    decoded = DecodedCamera(
        rgb_chw=torch.from_numpy(array).permute(2, 0, 1).contiguous(),
        original_height=height,
        original_width=width,
        raw_mode=raw_mode,
        raw_sha256=raw_digest,
    )
    record_decoded_payload("camera")
    return decoded


def preprocess_camera(
    decoded: DecodedCamera,
    policy: CameraPreprocessingPolicy,
) -> PreprocessedCamera:
    with record_payload_stage(CAMERA_PREPROCESS):
        return _preprocess_camera(decoded, policy)


def _preprocess_camera(
    decoded: DecodedCamera,
    policy: CameraPreprocessingPolicy,
) -> PreprocessedCamera:
    source = decoded.rgb_chw.permute(1, 2, 0).cpu().numpy()
    image = Image.fromarray(source, mode="RGB")
    scale = min(
        policy.output_width / decoded.original_width,
        policy.output_height / decoded.original_height,
    )
    resized_width = max(
        1, min(policy.output_width, int(round(decoded.original_width * scale)))
    )
    resized_height = max(
        1, min(policy.output_height, int(round(decoded.original_height * scale)))
    )
    resized = image.resize(
        (resized_width, resized_height), resample=Image.Resampling.BILINEAR
    )
    pad_left = (policy.output_width - resized_width) // 2
    pad_top = (policy.output_height - resized_height) // 2
    pad_right = policy.output_width - resized_width - pad_left
    pad_bottom = policy.output_height - resized_height - pad_top
    canvas = Image.new(
        "RGB",
        (policy.output_width, policy.output_height),
        color=(policy.pad_value,) * 3,
    )
    canvas.paste(resized, (pad_left, pad_top))
    output = np.asarray(canvas, dtype=np.uint8).copy()
    return PreprocessedCamera(
        rgb_chw=torch.from_numpy(output).permute(2, 0, 1).contiguous(),
        resize_scale_y=resized_height / decoded.original_height,
        resize_scale_x=resized_width / decoded.original_width,
        crop_top=0,
        crop_left=0,
        pad_top=pad_top,
        pad_bottom=pad_bottom,
        pad_left=pad_left,
        pad_right=pad_right,
    )


def _read_pcd_header(stream: BinaryIO) -> tuple[dict[str, tuple[str, ...]], str]:
    header: dict[str, tuple[str, ...]] = {}
    consumed = 0
    storage_format: str | None = None
    while consumed < MAX_PCD_HEADER_BYTES:
        line = stream.readline(MAX_PCD_HEADER_BYTES - consumed + 1)
        if not line:
            break
        consumed += len(line)
        if len(line) > MAX_PCD_HEADER_BYTES or consumed > MAX_PCD_HEADER_BYTES:
            raise AdapterValidationError("PCD header exceeds the bounded decoder limit")
        try:
            text = line.decode("ascii").strip()
        except UnicodeDecodeError as error:
            raise AdapterValidationError("PCD header is not ASCII") from error
        if not text or text.startswith("#"):
            continue
        parts = text.split()
        key = parts[0].upper()
        values = tuple(parts[1:])
        if key in header:
            raise AdapterValidationError(f"Duplicate PCD header field {key}")
        header[key] = values
        if key == "DATA":
            if len(values) != 1:
                raise AdapterValidationError("Malformed PCD DATA declaration")
            storage_format = values[0].lower()
            break
    if storage_format is None:
        raise AdapterValidationError("PCD header has no DATA declaration")
    return header, storage_format


def _pcd_layout(
    header: dict[str, tuple[str, ...]],
) -> tuple[tuple[str, ...], tuple[int, ...], tuple[str, ...], tuple[int, ...], int]:
    required = {"FIELDS", "SIZE", "TYPE", "COUNT", "WIDTH", "HEIGHT", "POINTS"}
    missing = required - header.keys()
    if missing:
        raise AdapterValidationError(f"PCD header is missing {sorted(missing)}")
    fields = header["FIELDS"]
    try:
        sizes = tuple(int(value) for value in header["SIZE"])
        types = tuple(value.upper() for value in header["TYPE"])
        counts = tuple(int(value) for value in header["COUNT"])
        if any(len(header[key]) != 1 for key in ("WIDTH", "HEIGHT", "POINTS")):
            raise ValueError("WIDTH/HEIGHT/POINTS must be scalar")
        width = int(header["WIDTH"][0])
        height = int(header["HEIGHT"][0])
        points = int(header["POINTS"][0])
    except (ValueError, IndexError) as error:
        raise AdapterValidationError("PCD layout contains invalid numeric metadata") from error
    if not fields or not (len(fields) == len(sizes) == len(types) == len(counts)):
        raise AdapterValidationError("PCD FIELDS/SIZE/TYPE/COUNT lengths disagree")
    if (
        points <= 0
        or width <= 0
        or height <= 0
        or any(size <= 0 for size in sizes)
        or any(count <= 0 for count in counts)
    ):
        raise AdapterValidationError("PCD layout dimensions must be positive")
    if width * height != points:
        raise AdapterValidationError("PCD WIDTH * HEIGHT does not equal POINTS")
    if len(set(fields)) != len(fields):
        raise AdapterValidationError("PCD native field names must be unique")
    return fields, sizes, types, counts, points


def _numpy_dtype(type_code: str, size: int) -> np.dtype:
    mapping = {
        ("F", 4): np.dtype("<f4"),
        ("F", 8): np.dtype("<f8"),
        ("I", 1): np.dtype("i1"),
        ("I", 2): np.dtype("<i2"),
        ("I", 4): np.dtype("<i4"),
        ("I", 8): np.dtype("<i8"),
        ("U", 1): np.dtype("u1"),
        ("U", 2): np.dtype("<u2"),
        ("U", 4): np.dtype("<u4"),
        ("U", 8): np.dtype("<u8"),
    }
    try:
        return mapping[(type_code, size)]
    except KeyError as error:
        raise AdapterValidationError(
            f"Unsupported PCD scalar type TYPE={type_code} SIZE={size}"
        ) from error


def _expanded_layout(
    fields: tuple[str, ...],
    sizes: tuple[int, ...],
    types: tuple[str, ...],
    counts: tuple[int, ...],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    names: list[str] = []
    dtypes: list[str] = []
    for name, size, type_code, count in zip(fields, sizes, types, counts):
        dtype_name = _numpy_dtype(type_code, size).str
        for component in range(count):
            names.append(name if count == 1 else f"{name}[{component}]")
            dtypes.append(dtype_name)
    return tuple(names), tuple(dtypes)


def _decode_ascii(
    stream: BinaryIO,
    *,
    points: int,
    columns: int,
) -> np.ndarray:
    try:
        values = np.loadtxt(stream, dtype=np.float64, ndmin=2)
    except (ValueError, OSError) as error:
        raise AdapterValidationError(f"Malformed ASCII PCD payload: {error}") from error
    if values.shape != (points, columns):
        raise AdapterValidationError(
            f"ASCII PCD shape mismatch: declared {(points, columns)}, decoded {values.shape}"
        )
    return values


def _decode_binary(
    stream: BinaryIO,
    *,
    fields: tuple[str, ...],
    sizes: tuple[int, ...],
    types: tuple[str, ...],
    counts: tuple[int, ...],
    points: int,
) -> np.ndarray:
    dtype_fields = []
    for name, size, type_code, count in zip(fields, sizes, types, counts):
        dtype = _numpy_dtype(type_code, size)
        dtype_fields.append((name, dtype, (count,)) if count > 1 else (name, dtype))
    dtype = np.dtype(dtype_fields, align=False)
    expected = points * dtype.itemsize
    payload = stream.read()
    if len(payload) != expected:
        raise AdapterValidationError(
            f"Binary PCD byte mismatch: declared {expected}, observed {len(payload)}"
        )
    rows = np.frombuffer(payload, dtype=dtype, count=points)
    columns: list[np.ndarray] = []
    for name, count in zip(fields, counts):
        field = rows[name]
        if count == 1:
            columns.append(np.asarray(field, dtype=np.float64).reshape(points, 1))
        else:
            columns.append(np.asarray(field, dtype=np.float64).reshape(points, count))
    return np.concatenate(columns, axis=1)


def _lzf_decompress(payload: bytes, expected_size: int) -> bytes:
    output = bytearray()
    position = 0
    while position < len(payload):
        control = payload[position]
        position += 1
        if control < 32:
            length = control + 1
            end = position + length
            if end > len(payload):
                raise AdapterValidationError("Truncated LZF literal run")
            output.extend(payload[position:end])
            position = end
            continue
        length = control >> 5
        reference = len(output) - ((control & 0x1F) << 8) - 1
        if length == 7:
            if position >= len(payload):
                raise AdapterValidationError("Truncated LZF extended length")
            length += payload[position]
            position += 1
        if position >= len(payload):
            raise AdapterValidationError("Truncated LZF back-reference")
        reference -= payload[position]
        position += 1
        length += 2
        if reference < 0:
            raise AdapterValidationError("Invalid LZF back-reference")
        for _ in range(length):
            if reference >= len(output):
                raise AdapterValidationError("Invalid overlapping LZF back-reference")
            output.append(output[reference])
            reference += 1
    if len(output) != expected_size:
        raise AdapterValidationError(
            f"LZF size mismatch: declared {expected_size}, decoded {len(output)}"
        )
    return bytes(output)


def _decode_binary_compressed(
    stream: BinaryIO,
    *,
    fields: tuple[str, ...],
    sizes: tuple[int, ...],
    types: tuple[str, ...],
    counts: tuple[int, ...],
    points: int,
) -> tuple[np.ndarray, PCDPayloadBoundary]:
    prefix = stream.read(8)
    if len(prefix) != 8:
        raise AdapterValidationError("Truncated binary_compressed PCD prefix")
    compressed_size, uncompressed_size = struct.unpack("<II", prefix)
    if compressed_size <= 0:
        raise AdapterValidationError("binary_compressed PCD compressed size must be positive")
    compressed = stream.read(compressed_size)
    if len(compressed) != compressed_size:
        raise AdapterValidationError(
            "binary_compressed PCD declared compressed slice is truncated"
        )
    tail_length = 0
    while tail := stream.read(1024 * 1024):
        tail_length += len(tail)
        if any(tail):
            raise AdapterValidationError(
                "binary_compressed PCD has nonzero bytes after the declared payload"
            )
    expected_size = points * sum(size * count for size, count in zip(sizes, counts))
    if uncompressed_size != expected_size:
        raise AdapterValidationError(
            "binary_compressed PCD uncompressed-size declaration disagrees with layout"
        )
    raw = _lzf_decompress(compressed, uncompressed_size)
    columns: list[np.ndarray] = []
    offset = 0
    for size, type_code, count in zip(sizes, types, counts):
        byte_count = points * size * count
        block = raw[offset : offset + byte_count]
        offset += byte_count
        values = np.frombuffer(block, dtype=_numpy_dtype(type_code, size))
        if values.size != points * count:
            raise AdapterValidationError("Malformed field-major compressed PCD block")
        columns.append(np.asarray(values, dtype=np.float64).reshape(points, count))
    if offset != len(raw):
        raise AdapterValidationError("Compressed PCD decoder did not consume all bytes")
    boundary = PCDPayloadBoundary(
        policy_id=PCD_ZERO_TAIL_POLICY_ID,
        disposition=(
            PCD_EXACT_BOUNDARY_DISPOSITION
            if tail_length == 0
            else PCD_ZERO_TAIL_DISPOSITION
        ),
        declared_compressed_size=compressed_size,
        declared_uncompressed_size=uncompressed_size,
        tail_length=tail_length,
    )
    return np.concatenate(columns, axis=1), boundary


def decode_pcd(path: Path) -> DecodedLidar:
    _require_payload(path)
    raw_digest = _file_sha256(path, kind="lidar")
    raw_file_size = path.stat().st_size
    with record_payload_stage(LIDAR_PCD_DECODE):
        payload_boundary: PCDPayloadBoundary | None = None
        with _open_payload(path, kind="lidar") as stream:
            header, storage_format = _read_pcd_header(stream)
            fields, sizes, types, counts, points = _pcd_layout(header)
            names, dtype_names = _expanded_layout(fields, sizes, types, counts)
            if storage_format == "ascii":
                values = _decode_ascii(stream, points=points, columns=len(names))
            elif storage_format == "binary":
                values = _decode_binary(
                    stream,
                    fields=fields,
                    sizes=sizes,
                    types=types,
                    counts=counts,
                    points=points,
                )
            elif storage_format == "binary_compressed":
                values, payload_boundary = _decode_binary_compressed(
                    stream,
                    fields=fields,
                    sizes=sizes,
                    types=types,
                    counts=counts,
                    points=points,
                )
            else:
                raise AdapterValidationError(
                    f"Unsupported PCD DATA mode {storage_format!r}"
                )
        try:
            xyz = tuple(names.index(axis) for axis in ("x", "y", "z"))
        except ValueError as error:
            raise AdapterValidationError(
                "PCD payload does not contain canonical XYZ fields"
            ) from error
        point_valid = np.isfinite(values[:, xyz]).all(axis=1)
        decoded = DecodedLidar(
            values=values,
            feature_names=names,
            feature_dtypes=dtype_names,
            xyz_column_indices=xyz,
            point_valid=point_valid,
            storage_format=f"pcd:{storage_format}",
            raw_sha256=raw_digest,
            raw_file_size_bytes=raw_file_size,
            payload_boundary=payload_boundary,
        )
    record_decoded_payload("lidar")
    return decoded


def decode_float32_bin(path: Path, feature_schema: tuple[str, ...]) -> DecodedLidar:
    _require_payload(path)
    with record_payload_stage(LIDAR_BIN_DECODE):
        if len(feature_schema) < 3 or tuple(feature_schema[:3]) != ("x", "y", "z"):
            raise AdapterValidationError(
                "Raw float32 LiDAR requires an explicit XYZ-leading native feature schema"
            )
        row_bytes = len(feature_schema) * np.dtype("<f4").itemsize
        size = path.stat().st_size
        if size % row_bytes != 0:
            raise AdapterValidationError(
                f"Raw LiDAR byte count {size} is not divisible by row width {row_bytes}"
            )
        with _open_payload(path, kind="lidar") as stream:
            values = np.fromfile(stream, dtype="<f4").reshape(-1, len(feature_schema))
        if values.shape[0] == 0:
            raise AdapterValidationError("Raw float32 LiDAR contains no points")
        point_valid = np.isfinite(values[:, :3]).all(axis=1)
        decoded = DecodedLidar(
            values=np.asarray(values, dtype=np.float64),
            feature_names=feature_schema,
            feature_dtypes=tuple("<f4" for _ in feature_schema),
            xyz_column_indices=(0, 1, 2),
            point_valid=point_valid,
            storage_format="raw:little-endian-float32",
            raw_sha256=_file_sha256(path, kind="lidar"),
            raw_file_size_bytes=size,
            payload_boundary=None,
        )
    record_decoded_payload("lidar")
    return decoded


def decode_lidar(
    path: Path,
    *,
    declared_feature_schema: tuple[str, ...] | None,
) -> DecodedLidar:
    suffix = path.suffix.lower()
    if suffix == ".pcd":
        return decode_pcd(path)
    if suffix == ".bin":
        if declared_feature_schema is None:
            raise AdapterValidationError(
                "Headerless .bin LiDAR requires a canonical native feature schema"
            )
        return decode_float32_bin(path, declared_feature_schema)
    raise AdapterValidationError(f"Unsupported validated LiDAR payload suffix {suffix!r}")


__all__ = [
    "DecodedCamera",
    "DecodedLidar",
    "PCDPayloadBoundary",
    "PayloadRootKey",
    "PreprocessedCamera",
    "decode_camera",
    "decode_float32_bin",
    "decode_lidar",
    "decode_pcd",
    "file_sha256",
    "payload_root_key",
    "preprocess_camera",
    "resolve_data_ref",
]
