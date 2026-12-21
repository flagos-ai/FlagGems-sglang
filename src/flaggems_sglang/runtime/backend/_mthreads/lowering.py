# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Safe introspection for optional MTT S5000 FlagTree lowering kwargs."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import torch


@lru_cache(maxsize=1)
def _supported_musa_options() -> frozenset[str]:
    """Return compiler option names accepted by installed MThreads Triton."""
    try:
        from triton.backends.mthreads.compiler import MUSAOptions
    except Exception:
        return frozenset()
    fields = getattr(MUSAOptions, "__dataclass_fields__", None)
    if fields:
        return frozenset(fields.keys())
    ann = getattr(MUSAOptions, "__annotations__", None)
    if ann:
        return frozenset(ann.keys())
    return frozenset()


def musa_lowering_options(
    device: torch.device, **options: Any
) -> dict[str, Any]:
    """Filter FlagTree MUSA lowering options to those supported at runtime."""
    if device.type != "musa":
        return {}
    supported = _supported_musa_options()
    if not supported:
        return {}
    return {k: v for k, v in options.items() if k in supported}


__all__ = ["musa_lowering_options"]
