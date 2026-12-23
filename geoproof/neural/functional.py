"""Small tensor primitives shared by accelerator-facing model code."""

from __future__ import annotations

import torch


def vector_dot(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """Return a one-dimensional dot product without dispatching ``aten::dot``.

    Aurora's current XPU stack falls back to CPU for ``aten::dot``.  The
    mathematically equivalent elementwise multiply and reduction stay on the
    native device and retain the same autograd graph for the valid vector
    inputs used by GeoProof.
    """

    if left.ndim != 1 or right.ndim != 1:
        raise ValueError("vector_dot requires one-dimensional tensors")
    if left.shape != right.shape:
        raise ValueError("vector_dot requires tensors with identical shapes")
    if left.device != right.device:
        raise ValueError("vector_dot requires tensors on one native device")
    if left.dtype != right.dtype:
        raise ValueError("vector_dot requires tensors with one dtype")
    return (left * right).sum(dim=-1)


__all__ = ["vector_dot"]
