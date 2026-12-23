"""Closed-world decoder for the five audited Python YAML tags.

This module deliberately never registers PyYAML's generic Python constructors.
The supported encodings are data formats, not an authorization to construct
arbitrary Python objects.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
import yaml
from yaml.constructor import ConstructorError
from yaml.events import AliasEvent
from yaml.nodes import MappingNode, Node, ScalarNode, SequenceNode

from geoproof.exceptions import MetadataDecodingError

TAG_TUPLE: Final = "tag:yaml.org,2002:python/tuple"
TAG_NDARRAY_NAME: Final = "tag:yaml.org,2002:python/name:numpy.ndarray"
TAG_DTYPE: Final = "tag:yaml.org,2002:python/object/apply:numpy.dtype"
TAG_SCALAR: Final = (
    "tag:yaml.org,2002:python/object/apply:numpy.core.multiarray.scalar"
)
TAG_RECONSTRUCT: Final = (
    "tag:yaml.org,2002:python/object/apply:numpy.core.multiarray._reconstruct"
)
ALLOWED_PYTHON_TAGS: Final = frozenset(
    (TAG_TUPLE, TAG_NDARRAY_NAME, TAG_DTYPE, TAG_SCALAR, TAG_RECONSTRUCT)
)


@dataclass(frozen=True, slots=True)
class YamlDecodeLimits:
    max_yaml_bytes: int = 16_777_216
    max_aliases: int = 10_000
    max_nesting_depth: int = 128
    max_ndarray_rank: int = 8
    max_ndarray_elements: int = 1_000_000
    max_binary_bytes_per_node: int = 67_108_864

    def __post_init__(self) -> None:
        if min(
            self.max_yaml_bytes,
            self.max_aliases,
            self.max_nesting_depth,
            self.max_ndarray_rank,
            self.max_ndarray_elements,
            self.max_binary_bytes_per_node,
        ) <= 0:
            raise MetadataDecodingError("All YAML decoding bounds must be positive")


DEFAULT_YAML_LIMITS: Final = YamlDecodeLimits()


@dataclass(frozen=True, slots=True)
class DecodedYaml:
    value: Any
    source_sha256: str
    source_bytes: int
    python_tags_seen: tuple[str, ...]
    aliases_seen: int
    maximum_nesting_depth: int


class _NdarraySentinel:
    __slots__ = ()


_NDARRAY_SENTINEL: Final = _NdarraySentinel()


def _node_context(node: Node) -> str:
    mark = node.start_mark
    return f"tag={node.tag!r} at line {mark.line + 1}, column {mark.column + 1}"


class _BoundedLoader(yaml.SafeLoader):
    def __init__(self, stream: str | bytes, *, limits: YamlDecodeLimits) -> None:
        self._limits = limits
        self._alias_count = 0
        self._compose_depth = 0
        self._maximum_depth = 0
        self._python_tags_seen: set[str] = set()
        super().__init__(stream)

    def compose_node(self, parent: Node | None, index: int | None) -> Node:
        if self.check_event(AliasEvent):
            self._alias_count += 1
            if self._alias_count > self._limits.max_aliases:
                event = self.peek_event()
                raise ConstructorError(
                    None,
                    None,
                    f"YAML alias count exceeds {self._limits.max_aliases}",
                    event.start_mark,
                )
        self._compose_depth += 1
        self._maximum_depth = max(self._maximum_depth, self._compose_depth)
        if self._compose_depth > self._limits.max_nesting_depth:
            event = self.peek_event()
            raise ConstructorError(
                None,
                None,
                f"YAML nesting exceeds {self._limits.max_nesting_depth}",
                event.start_mark,
            )
        try:
            return super().compose_node(parent, index)
        finally:
            self._compose_depth -= 1


def _record_python_tag(loader: _BoundedLoader, node: Node) -> None:
    if node.tag not in ALLOWED_PYTHON_TAGS:
        raise ConstructorError(None, None, "Unsupported Python YAML tag", node.start_mark)
    loader._python_tags_seen.add(node.tag)


def _construct_tuple(loader: _BoundedLoader, node: Node) -> tuple[Any, ...]:
    _record_python_tag(loader, node)
    if not isinstance(node, SequenceNode):
        raise ConstructorError(None, None, "Python tuple must be a sequence", node.start_mark)
    return tuple(loader.construct_sequence(node, deep=True))


def _construct_ndarray_name(loader: _BoundedLoader, node: Node) -> _NdarraySentinel:
    _record_python_tag(loader, node)
    if not isinstance(node, ScalarNode) or node.value != "":
        raise ConstructorError(
            None, None, "numpy.ndarray name must use the empty scalar form", node.start_mark
        )
    return _NDARRAY_SENTINEL


def _validated_dtype(value: Any, node: Node) -> np.dtype[Any]:
    try:
        dtype = np.dtype(value)
    except (TypeError, ValueError) as error:
        raise ConstructorError(None, None, f"Invalid NumPy dtype: {error}", node.start_mark) from error
    if dtype.fields is not None or dtype.subdtype is not None:
        raise ConstructorError(None, None, "Structured/subarray dtypes are forbidden", node.start_mark)
    if dtype.kind not in "biufc" or dtype.hasobject or dtype.itemsize > 8:
        raise ConstructorError(
            None,
            None,
            "Only primitive bool/integer/float/complex dtypes up to 8 bytes are allowed",
            node.start_mark,
        )
    if dtype.byteorder not in ("=", "<", ">", "|"):
        raise ConstructorError(None, None, "Invalid dtype byte order", node.start_mark)
    return dtype


def _apply_args_state(loader: _BoundedLoader, node: Node) -> tuple[list[Any], Any]:
    if isinstance(node, SequenceNode):
        return loader.construct_sequence(node, deep=True), None
    if not isinstance(node, MappingNode):
        raise ConstructorError(None, None, "Apply node must be a sequence or mapping", node.start_mark)
    mapping = loader.construct_mapping(node, deep=True)
    if not set(mapping).issubset({"args", "state"}) or "args" not in mapping:
        raise ConstructorError(None, None, "Apply mapping accepts only args and state", node.start_mark)
    args = mapping["args"]
    if not isinstance(args, list):
        raise ConstructorError(None, None, "Apply args must be a sequence", node.start_mark)
    return args, mapping.get("state")


def _construct_dtype(loader: _BoundedLoader, node: Node) -> np.dtype[Any]:
    _record_python_tag(loader, node)
    args, state = _apply_args_state(loader, node)
    if not 1 <= len(args) <= 3:
        raise ConstructorError(None, None, "numpy.dtype requires one to three args", node.start_mark)
    dtype = _validated_dtype(args[0], node)
    if state is not None:
        if not isinstance(state, tuple) or len(state) != 8:
            raise ConstructorError(None, None, "numpy.dtype state must be an 8-tuple", node.start_mark)
        version, byteorder, subarray, names, fields, itemsize, alignment, flags = state
        if version != 3 or subarray is not None or names is not None or fields is not None:
            raise ConstructorError(None, None, "Unsupported numpy.dtype state", node.start_mark)
        if byteorder not in ("=", "<", ">", "|"):
            raise ConstructorError(None, None, "Invalid numpy.dtype state byte order", node.start_mark)
        if not all(isinstance(item, int) for item in (itemsize, alignment, flags)):
            raise ConstructorError(None, None, "Malformed numpy.dtype state", node.start_mark)
        if dtype.itemsize != itemsize and itemsize != -1:
            raise ConstructorError(None, None, "dtype itemsize conflicts with state", node.start_mark)
        if dtype.byteorder not in ("|", byteorder) and byteorder != "=":
            dtype = dtype.newbyteorder(byteorder)
            dtype = _validated_dtype(dtype, node)
    return dtype


def _require_binary(value: Any, loader: _BoundedLoader, node: Node) -> bytes:
    if not isinstance(value, bytes):
        raise ConstructorError(None, None, "Expected a !!binary payload", node.start_mark)
    if len(value) > loader._limits.max_binary_bytes_per_node:
        raise ConstructorError(None, None, "Binary node exceeds configured bound", node.start_mark)
    return value


def _construct_scalar(loader: _BoundedLoader, node: Node) -> np.generic:
    _record_python_tag(loader, node)
    if not isinstance(node, SequenceNode):
        raise ConstructorError(None, None, "NumPy scalar must be a sequence", node.start_mark)
    values = loader.construct_sequence(node, deep=True)
    if len(values) != 2 or not isinstance(values[0], np.dtype):
        raise ConstructorError(None, None, "NumPy scalar requires [dtype, binary]", node.start_mark)
    dtype = _validated_dtype(values[0], node)
    payload = _require_binary(values[1], loader, node)
    if len(payload) != dtype.itemsize:
        raise ConstructorError(None, None, "NumPy scalar payload length mismatch", node.start_mark)
    return np.frombuffer(payload, dtype=dtype, count=1)[0]


def _construct_reconstruct(loader: _BoundedLoader, node: Node) -> np.ndarray:
    _record_python_tag(loader, node)
    args, state = _apply_args_state(loader, node)
    if len(args) != 3 or args[0] is not _NDARRAY_SENTINEL or args[1] != (0,):
        raise ConstructorError(None, None, "Invalid ndarray reconstruct sentinel/shape", node.start_mark)
    _require_binary(args[2], loader, node)
    if not isinstance(state, tuple) or len(state) != 5:
        raise ConstructorError(None, None, "ndarray state must be a 5-tuple", node.start_mark)
    version, shape, raw_dtype, fortran_order, raw_payload = state
    if version != 1 or not isinstance(shape, tuple):
        raise ConstructorError(None, None, "Unsupported ndarray state version/shape", node.start_mark)
    if not isinstance(fortran_order, bool) or not isinstance(raw_dtype, np.dtype):
        raise ConstructorError(None, None, "Malformed ndarray state", node.start_mark)
    if len(shape) > loader._limits.max_ndarray_rank:
        raise ConstructorError(None, None, "ndarray rank exceeds configured bound", node.start_mark)
    if not all(isinstance(dimension, int) and dimension > 0 for dimension in shape):
        raise ConstructorError(None, None, "ndarray dimensions must be positive integers", node.start_mark)
    element_count = 1
    for dimension in shape:
        element_count *= dimension
        if element_count > loader._limits.max_ndarray_elements:
            raise ConstructorError(None, None, "ndarray element count exceeds bound", node.start_mark)
    dtype = _validated_dtype(raw_dtype, node)
    payload = _require_binary(raw_payload, loader, node)
    if len(payload) != element_count * dtype.itemsize:
        raise ConstructorError(None, None, "ndarray payload length mismatch", node.start_mark)
    order = "F" if fortran_order else "C"
    return np.frombuffer(payload, dtype=dtype, count=element_count).copy().reshape(shape, order=order)


def _reject_unknown_python_tag(
    loader: _BoundedLoader, tag_suffix: str, node: Node
) -> None:
    del loader
    raise ConstructorError(
        None,
        None,
        f"Unknown Python YAML tag tag:yaml.org,2002:python/{tag_suffix}",
        node.start_mark,
    )


_BoundedLoader.add_constructor(TAG_TUPLE, _construct_tuple)
_BoundedLoader.add_constructor(TAG_NDARRAY_NAME, _construct_ndarray_name)
_BoundedLoader.add_constructor(TAG_DTYPE, _construct_dtype)
_BoundedLoader.add_constructor(TAG_SCALAR, _construct_scalar)
_BoundedLoader.add_constructor(TAG_RECONSTRUCT, _construct_reconstruct)
_BoundedLoader.add_multi_constructor(
    "tag:yaml.org,2002:python/", _reject_unknown_python_tag
)


def load_bounded_yaml_bytes(
    payload: bytes, *, source: str = "<bytes>", limits: YamlDecodeLimits = DEFAULT_YAML_LIMITS
) -> DecodedYaml:
    if len(payload) > limits.max_yaml_bytes:
        raise MetadataDecodingError(
            f"{source}: YAML byte size {len(payload)} exceeds {limits.max_yaml_bytes}"
        )
    loader = _BoundedLoader(payload, limits=limits)
    try:
        value = loader.get_single_data()
        return DecodedYaml(
            value=value,
            source_sha256=hashlib.sha256(payload).hexdigest(),
            source_bytes=len(payload),
            python_tags_seen=tuple(sorted(loader._python_tags_seen)),
            aliases_seen=loader._alias_count,
            maximum_nesting_depth=loader._maximum_depth,
        )
    except (yaml.YAMLError, UnicodeError, ValueError, TypeError) as error:
        raise MetadataDecodingError(f"{source}: {error}") from error
    finally:
        loader.dispose()


def load_bounded_yaml(
    path: str | Path, *, limits: YamlDecodeLimits = DEFAULT_YAML_LIMITS
) -> DecodedYaml:
    source = Path(path)
    try:
        size = source.stat().st_size
    except OSError as error:
        raise MetadataDecodingError(f"{source}: cannot stat YAML: {error}") from error
    if size > limits.max_yaml_bytes:
        raise MetadataDecodingError(
            f"{source}: YAML byte size {size} exceeds {limits.max_yaml_bytes}"
        )
    try:
        payload = source.read_bytes()
    except OSError as error:
        raise MetadataDecodingError(f"{source}: cannot read YAML: {error}") from error
    return load_bounded_yaml_bytes(payload, source=str(source), limits=limits)
