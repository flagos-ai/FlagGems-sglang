# Copyright 2026, The FlagOS Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License")
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
# implied. See the License for the specific language governing
# permissions and limitations under the License.

"""Hygon v0/v1/v2 implementations of last-token location lookup."""

import os
from importlib import import_module, metadata
from pathlib import Path

import torch
import triton
import triton.language as tl
from packaging.version import InvalidVersion, Version


def _has_hcu_tle_raw():
    """Enable raw.call on FlagTree >= 0.7.1a1 with the HCU runtime."""
    try:
        installed = Version(metadata.version("flagtree"))
    except (metadata.PackageNotFoundError, InvalidVersion):
        return False
    if Version(installed.public) < Version("0.7.1a1"):
        return False
    try:
        backend = import_module("triton._flagtree_backend")
        if backend.FLAGTREE_BACKEND != "hcu":
            return False
        extension = import_module("triton.experimental.tle")
        if "raw.call" not in extension.get_supported_primitives():
            return False
        if not extension.is_tle_supported(("raw.call",)):
            return False
        language = import_module("triton.experimental.tle.language.raw")
        runtime = import_module("triton.experimental.tle.raw.hcu.runtime")
        return hasattr(runtime, "HCUJITFunction") and callable(
            getattr(language, "call", None)
        )
    except (ImportError, AttributeError):
        return False


_USE_TLE_RAW = _has_hcu_tle_raw()

if _USE_TLE_RAW:
    import triton.experimental.tle.language.raw as tle_raw
    from triton.experimental.tle.raw import dialect

    @dialect(
        name="cuda",
        file=Path(__file__).with_suffix(".hip"),
        extern_func_name="LastLoc32x32",
    )
    def _raw_indices32_prefix32(*args): ...

    @dialect(
        name="cuda",
        file=Path(__file__).with_suffix(".hip"),
        extern_func_name="LastLoc32x64",
    )
    def _raw_indices32_prefix64(*args): ...

    @dialect(
        name="cuda",
        file=Path(__file__).with_suffix(".hip"),
        extern_func_name="LastLoc64x32",
    )
    def _raw_indices64_prefix32(*args): ...

    @dialect(
        name="cuda",
        file=Path(__file__).with_suffix(".hip"),
        extern_func_name="LastLoc64x64",
    )
    def _raw_indices64_prefix64(*args): ...


# Request count and table stride vary per batch; only layout choices specialize.
@triton.jit(do_not_specialize=["num_requests", "row_stride"])
def _last_loc_triton_kernel(
    req_to_token_ptr,
    request_indices_ptr,
    prefix_lengths_ptr,
    output_ptr,
    num_requests,
    row_stride,
    BLOCK_SIZE: tl.constexpr,
    OUTPUT_INT64: tl.constexpr,
):
    request_offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    active_requests = request_offsets < num_requests
    request_indices = tl.load(
        request_indices_ptr + request_offsets, active_requests, other=0
    )
    prefix_lengths = tl.load(
        prefix_lengths_ptr + request_offsets, active_requests, other=0
    )
    valid_prefix = active_requests & (prefix_lengths > 0)
    token_offsets = (
        request_indices.to(tl.int64) * row_stride
        + prefix_lengths.to(tl.int64)
        - 1
    )
    token_offsets = tl.where(valid_prefix, token_offsets, 0)
    token_locations = tl.load(
        req_to_token_ptr + token_offsets, valid_prefix, other=-1
    )
    if OUTPUT_INT64:
        # Keep signed int32 values exact without mixed-width Triton stores.
        output_words = output_ptr.to(tl.pointer_type(tl.int32))
        packed_words = tl.reshape(
            tl.join(token_locations, token_locations >> 31), (2 * BLOCK_SIZE,)
        )
        word_offsets = tl.program_id(0) * (2 * BLOCK_SIZE) + tl.arange(
            0, 2 * BLOCK_SIZE
        )
        tl.store(
            output_words + word_offsets,
            packed_words,
            word_offsets < 2 * num_requests,
        )
    else:
        tl.store(
            output_ptr + request_offsets, token_locations, active_requests
        )


@triton.jit(do_not_specialize=["num_requests", "row_stride"])
def _last_loc_raw_kernel(
    req_to_token_ptr,
    request_indices_ptr,
    prefix_lengths_ptr,
    output_ptr,
    num_requests,
    row_stride,
    BLOCK_SIZE: tl.constexpr,
    INDICES_INT64: tl.constexpr,
    PREFIX_INT64: tl.constexpr,
    NARROW_ADDRESS: tl.constexpr,
):
    if INDICES_INT64:
        if PREFIX_INT64:
            tle_raw.call(
                _raw_indices64_prefix64,
                [
                    req_to_token_ptr,
                    request_indices_ptr,
                    prefix_lengths_ptr,
                    output_ptr,
                    num_requests,
                    row_stride,
                    BLOCK_SIZE,
                    NARROW_ADDRESS,
                ],
            )
        else:
            tle_raw.call(
                _raw_indices64_prefix32,
                [
                    req_to_token_ptr,
                    request_indices_ptr,
                    prefix_lengths_ptr,
                    output_ptr,
                    num_requests,
                    row_stride,
                    BLOCK_SIZE,
                    NARROW_ADDRESS,
                ],
            )
    else:
        if PREFIX_INT64:
            tle_raw.call(
                _raw_indices32_prefix64,
                [
                    req_to_token_ptr,
                    request_indices_ptr,
                    prefix_lengths_ptr,
                    output_ptr,
                    num_requests,
                    row_stride,
                    BLOCK_SIZE,
                    NARROW_ADDRESS,
                ],
            )
        else:
            tle_raw.call(
                _raw_indices32_prefix32,
                [
                    req_to_token_ptr,
                    request_indices_ptr,
                    prefix_lengths_ptr,
                    output_ptr,
                    num_requests,
                    row_stride,
                    BLOCK_SIZE,
                    NARROW_ADDRESS,
                ],
            )


def get_last_loc_triton_safe(
    req_to_token: torch.Tensor,
    req_pool_indices_tensor: torch.Tensor,
    prefix_lens_tensor: torch.Tensor,
) -> torch.Tensor:
    """Return the last prefix token location, or -1 for nonpositive prefixes."""
    version = os.environ.get("GET_FLAGGEMS_VERSION", "v0")
    if version not in ("v0", "v1", "v2"):
        raise ValueError("GET_FLAGGEMS_VERSION must be v0, v1 or v2")
    num_requests = prefix_lens_tensor.numel()
    output = torch.empty_like(prefix_lens_tensor)
    if num_requests == 0:
        return output
    row_stride = req_to_token.stride(0)
    block_size = (
        64 if num_requests <= 4096 else 128 if num_requests <= 32768 else 256
    )
    if not _USE_TLE_RAW or version == "v0" or row_stride >= 2**31:
        if version == "v0" and 64 <= num_requests <= 1024:
            block_size = 32
        output_storage = (
            output.view(torch.int32) if output.dtype == torch.int64 else output
        )
        _last_loc_triton_kernel[(triton.cdiv(num_requests, block_size),)](
            req_to_token,
            req_pool_indices_tensor,
            prefix_lens_tensor,
            output_storage,
            num_requests,
            row_stride,
            block_size,
            output.dtype == torch.int64,
            num_warps=max(1, block_size // 64),
        )
    else:
        narrow_address = (
            version == "v2" and req_to_token.shape[0] * row_stride < 2**31
        )
        _last_loc_raw_kernel[(triton.cdiv(num_requests, block_size),)](
            req_to_token,
            req_pool_indices_tensor,
            prefix_lens_tensor,
            output,
            num_requests,
            row_stride,
            block_size,
            req_pool_indices_tensor.dtype == torch.int64,
            prefix_lens_tensor.dtype == torch.int64,
            narrow_address,
            num_warps=block_size // 64,
        )
    return output


__all__ = ["get_last_loc_triton_safe"]
