"""Explicit portable mixed-precision policy with FP32 numerical islands."""

from __future__ import annotations

from contextlib import nullcontext

import torch


def general_autocast(device: torch.device, *, enabled: bool):
    if enabled and device.type in {"xpu", "cuda"}:
        return torch.autocast(device_type=device.type, dtype=torch.bfloat16)
    return nullcontext()


def fp32_island(device: torch.device):
    """Disable surrounding autocast for covariance/NLL/reduction operations."""

    return torch.autocast(device_type=device.type, enabled=False)


__all__ = ["fp32_island", "general_autocast"]
