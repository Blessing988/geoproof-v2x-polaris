"""Read-only, fail-safe allocator snapshots for bounded XPU fault probes."""

from __future__ import annotations

from typing import Any

import torch


def xpu_allocator_snapshot(
    device: torch.device,
    *,
    xpu: Any | None = None,
) -> dict[str, int | str]:
    """Capture allocator pressure without inspecting model or dataset inputs.

    Probe telemetry must never turn a recoverable training path into an
    exception.  Each optional runtime query is isolated so older Aurora XPU
    builds can still emit phase evidence if a statistic is unavailable.
    """

    if device.type != "xpu":
        return {}
    api = torch.xpu if xpu is None else xpu
    snapshot: dict[str, int | str] = {}
    for name in (
        "memory_allocated",
        "memory_reserved",
        "max_memory_allocated",
        "max_memory_reserved",
    ):
        try:
            snapshot[f"{name}_bytes"] = int(getattr(api, name)(device))
        except Exception as exc:  # diagnostic telemetry must not abort training
            snapshot[f"{name}_error"] = type(exc).__name__
    try:
        free, total = api.mem_get_info(device)
        snapshot["device_free_bytes"] = int(free)
        snapshot["device_total_bytes"] = int(total)
    except Exception as exc:  # diagnostic telemetry must not abort training
        snapshot["mem_get_info_error"] = type(exc).__name__
    return snapshot


__all__ = ["xpu_allocator_snapshot"]
