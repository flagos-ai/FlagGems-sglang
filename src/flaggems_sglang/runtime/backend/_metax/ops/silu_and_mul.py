# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from functools import lru_cache

import torch
import triton
import triton.language as tl

from flaggems_sglang.ops.silu_and_mul import silu_and_mul as _generic


@lru_cache(maxsize=None)
def _is_c588(index):
    return "C588" in torch.cuda.get_device_name(index)


@triton.jit
def _silu_flat(X, Y, count, HALF: tl.constexpr, BLOCK: tl.constexpr):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    # Consecutive output elements map to two contiguous halves of each row.
    src = offset + (offset // HALF) * HALF
    gate = tl.load(X + src, offset < count, other=0.0).to(tl.float32)
    up = tl.load(X + src + HALF, offset < count, other=0.0).to(tl.float32)
    value = tl.fdiv(gate, 1.0 + tl.exp(-gate)) * up
    tl.store(Y + offset, value, offset < count)


def silu_and_mul(hidden_states: torch.Tensor) -> torch.Tensor:
    shape = hidden_states.shape
    # The generic kernel switches to a row loop above 2048 tiles.
    # Pack four 256-element output rows into each C588 program.
    if (
        len(shape) == 2
        and shape[1] == 512
        and 2048 < shape[0] <= 8192
        and hidden_states.dtype == torch.bfloat16
        and hidden_states.is_cuda
        and hidden_states.is_contiguous()
        and _is_c588(hidden_states.device.index)
    ):
        rows = shape[0]
        out = hidden_states.new_empty((rows, 256))
        _silu_flat[(triton.cdiv(rows, 4),)](
            hidden_states, out, rows * 256, 256, 1024, num_warps=4
        )
        return out
    return _generic(hidden_states)


__all__ = ["silu_and_mul"]
