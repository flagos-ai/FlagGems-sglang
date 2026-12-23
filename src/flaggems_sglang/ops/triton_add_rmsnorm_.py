# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Initial Triton implementation of in-place add and RMSNorm."""

import torch
import triton
import triton.language as tl

__all__ = ["triton_add_rmsnorm_"]


@triton.jit
def _add_rmsnorm_kernel(
    input_ptr,
    residual_ptr,
    weight_ptr,
    HIDDEN_SIZE: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
):
    row_index = tl.program_id(0)
    column_offsets = tl.arange(0, BLOCK_COLS)
    mask = column_offsets < HIDDEN_SIZE
    input_values = tl.load(
        input_ptr + row_index * HIDDEN_SIZE + column_offsets,
        mask=mask,
        other=0,
    ).to(tl.float32)
    residual = tl.load(
        residual_ptr + row_index * HIDDEN_SIZE + column_offsets,
        mask=mask,
        other=0,
    ).to(tl.float32)
    residual_sum = input_values + residual
    mean_square = tl.sum(residual_sum * residual_sum, axis=0) / HIDDEN_SIZE
    normalized = residual_sum * tl.rsqrt(mean_square + EPS)
    weight = tl.load(weight_ptr + column_offsets, mask=mask, other=0).to(
        tl.float32
    )
    output = normalized * weight
    # Casting on store must not round the sum used above for normalization.
    tl.store(
        residual_ptr + row_index * HIDDEN_SIZE + column_offsets,
        residual_sum,
        mask=mask,
    )
    tl.store(
        input_ptr + row_index * HIDDEN_SIZE + column_offsets, output, mask=mask
    )


def _validate_inputs(
    input_tensor: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor
) -> None:
    # Zero-row tensors share the null storage pointer; only non-empty
    # buffers can alias each other.
    buffers = (input_tensor, residual, weight)
    non_empty = [tensor for tensor in buffers if tensor.numel()]
    if not (
        input_tensor.device.type not in ("cpu", "meta")
        and input_tensor.ndim == 2
        and 0 < input_tensor.shape[-1] <= 8192
        and input_tensor.dtype in (torch.float16, torch.bfloat16)
        and input_tensor.is_contiguous()
        and residual.shape == input_tensor.shape
        and residual.dtype == input_tensor.dtype
        and residual.device == input_tensor.device
        and residual.is_contiguous()
        and weight.shape == (input_tensor.shape[-1],)
        and weight.device == input_tensor.device
        and weight.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and weight.is_contiguous()
        and len({tensor.untyped_storage().data_ptr() for tensor in non_empty})
        == len(non_empty)
    ):
        raise ValueError(
            "Unsupported or aliased buffers for Triton add + RMSNorm"
        )


def triton_add_rmsnorm_(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Update x and residual in place, retaining the sum in FP32 registers."""
    _validate_inputs(x, residual, weight)
    if x.shape[0] == 0:
        return x, residual
    block_columns = triton.next_power_of_2(x.shape[-1])
    _add_rmsnorm_kernel[(x.shape[0],)](
        x,
        residual,
        weight,
        x.shape[-1],
        eps,
        BLOCK_COLS=block_columns,
        num_warps=4 if block_columns <= 2048 else 8,
        enable_fp_fusion=False,
    )
    return x, residual
