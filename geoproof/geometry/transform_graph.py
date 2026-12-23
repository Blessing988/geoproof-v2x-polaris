"""Named-frame transform graph with inverse edges and ambiguity detection."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from geoproof.contracts.v1_4_1 import TransformEdge, TransformGraphSnapshot
from geoproof.exceptions import TransformGraphError
from geoproof.geometry.se3 import (
    as_transform,
    compose_transforms,
    identity_transform,
    invert_transform,
    se3_adjoint,
)


@dataclass(frozen=True, slots=True)
class ResolvedTransform:
    matrix: np.ndarray
    covariance: np.ndarray | None
    covariance_known: bool
    edge_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _Arc:
    source: str
    target: str
    matrix: np.ndarray
    covariance: np.ndarray | None
    edge_id: str


class TransformGraph:
    def __init__(self, snapshot: TransformGraphSnapshot) -> None:
        self._frames = frozenset(snapshot.frames)
        self._adjacency: dict[str, list[_Arc]] = {frame: [] for frame in self._frames}
        for edge in snapshot.edges:
            calibration = edge.calibration
            matrix = as_transform(np.asarray(calibration.transform_4x4, dtype=np.float64))
            covariance = (
                np.asarray(calibration.covariance_6x6, dtype=np.float64)
                if calibration.covariance_6x6 is not None
                else None
            )
            self._adjacency[calibration.source_frame].append(
                _Arc(
                    calibration.source_frame,
                    calibration.target_frame,
                    matrix,
                    covariance,
                    edge.edge_id,
                )
            )
            inverse = invert_transform(matrix)
            inverse_covariance = None
            if covariance is not None:
                adjoint = se3_adjoint(inverse)
                inverse_covariance = adjoint @ covariance @ adjoint.T
            self._adjacency[calibration.target_frame].append(
                _Arc(
                    calibration.target_frame,
                    calibration.source_frame,
                    inverse,
                    inverse_covariance,
                    f"{edge.edge_id}:inverse",
                )
            )
        for arcs in self._adjacency.values():
            arcs.sort(key=lambda arc: (arc.target, arc.edge_id))

    @property
    def frames(self) -> frozenset[str]:
        return self._frames

    def resolve(self, source_frame: str, target_frame: str) -> ResolvedTransform:
        if source_frame not in self._frames or target_frame not in self._frames:
            raise TransformGraphError(
                f"Unknown frame in transform query {source_frame!r}->{target_frame!r}"
            )
        if source_frame == target_frame:
            return ResolvedTransform(identity_transform(), np.zeros((6, 6)), True, ())

        queue: deque[tuple[str, np.ndarray, np.ndarray | None, tuple[str, ...]]] = deque()
        queue.append((source_frame, identity_transform(), np.zeros((6, 6)), ()))
        depth_by_frame = {source_frame: 0}
        solutions: list[ResolvedTransform] = []
        solution_depth: int | None = None

        while queue:
            frame, accumulated, covariance, edge_ids = queue.popleft()
            depth = len(edge_ids)
            if solution_depth is not None and depth >= solution_depth:
                continue
            for arc in self._adjacency[frame]:
                next_depth = depth + 1
                known_depth = depth_by_frame.get(arc.target)
                if known_depth is not None and next_depth > known_depth:
                    continue
                depth_by_frame[arc.target] = next_depth
                composed = compose_transforms(accumulated, arc.matrix)
                composed_covariance = None
                if covariance is not None and arc.covariance is not None:
                    adjoint = se3_adjoint(arc.matrix)
                    composed_covariance = (
                        arc.covariance + adjoint @ covariance @ adjoint.T
                    )
                path = edge_ids + (arc.edge_id,)
                if arc.target == target_frame:
                    solution_depth = next_depth
                    solutions.append(
                        ResolvedTransform(
                            composed,
                            composed_covariance,
                            composed_covariance is not None,
                            path,
                        )
                    )
                else:
                    queue.append((arc.target, composed, composed_covariance, path))

        if not solutions:
            raise TransformGraphError(
                f"No transform path from {source_frame!r} to {target_frame!r}"
            )
        reference = solutions[0]
        for candidate in solutions[1:]:
            if not np.allclose(reference.matrix, candidate.matrix, atol=1e-7):
                raise TransformGraphError(
                    f"Ambiguous shortest transform paths for {source_frame!r}->{target_frame!r}"
                )
        return reference

    def pairwise(self, frames: tuple[str, ...]) -> np.ndarray:
        result = np.empty((len(frames), len(frames), 4, 4), dtype=np.float64)
        for source_index, source in enumerate(frames):
            for target_index, target in enumerate(frames):
                result[source_index, target_index] = self.resolve(source, target).matrix
        return result
