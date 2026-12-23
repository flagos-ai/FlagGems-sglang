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
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
from importlib import import_module, metadata
from pathlib import Path

import torch
import triton
import triton.language as tl
from packaging.version import InvalidVersion, Version

MIN_HCU_TLE_RAW_VERSION = Version("0.7.1a1")
_RAW_PRIMITIVES = ("raw.call", "raw.call_smem")


def _has_hcu_tle_raw(*primitives: str) -> bool:
    """Require a supported FlagTree version and the actual HCU Raw backend.

    Call once during operator module initialization, before importing any
    Raw-only modules. If false, select the existing Triton/TLE implementation.
    The default requires both raw.call and raw.call_smem; callers may request
    only the primitive they need. Version alone is insufficient because wheels
    for different backends can share the same public version.
    """
    try:
        installed = Version(metadata.version("flagtree"))
    except (metadata.PackageNotFoundError, InvalidVersion):
        return False
    if Version(installed.public) < MIN_HCU_TLE_RAW_VERSION:
        return False

    required = primitives or _RAW_PRIMITIVES
    if not set(required).issubset(_RAW_PRIMITIVES):
        return False
    try:
        backend = import_module("triton._flagtree_backend")
        if backend.FLAGTREE_BACKEND != "hcu":
            return False
        tle = import_module("triton.experimental.tle")
        supported = set(tle.get_supported_primitives())
        if not set(required).issubset(supported):
            return False
        if not tle.is_tle_supported(required):
            return False
        language = import_module("triton.experimental.tle.language.raw")
        runtime = import_module("triton.experimental.tle.raw.hcu.runtime")
        return hasattr(runtime, "HCUJITFunction") and all(
            callable(getattr(language, name.split(".")[1], None))
            for name in required
        )
    except (ImportError, AttributeError):
        return False


_HAS_RAW = _has_hcu_tle_raw("raw.call")
if _HAS_RAW:
    import triton.experimental.tle.language.raw as tle_raw
    from triton.experimental.tle.raw import dialect

    @dialect(
        name="cuda",
        file=Path(__file__).with_suffix(".hip"),
        extern_func_name="EmitRows32",
    )
    def _emit_rows32(*args): ...

    @triton.jit
    def _emit_positions(
        prefix_lens_ptr,
        extend_lens_ptr,
        positions_ptr,
        start_offsets_ptr,
        prefix_stride,
        length_stride,
        HAS_PREFIX: tl.constexpr,
    ):
        tle_raw.call(
            _emit_rows32,
            [
                prefix_lens_ptr,
                extend_lens_ptr,
                positions_ptr,
                start_offsets_ptr,
                prefix_stride,
                length_stride,
                HAS_PREFIX,
            ],
        )


@triton.jit
def _scan_starts(
    extend_lens_ptr,
    start_offsets_ptr,
    num_requests,
    length_stride,
    BLOCK_REQUESTS: tl.constexpr,
):
    request_indices = tl.arange(0, BLOCK_REQUESTS)
    request_lengths = tl.load(
        extend_lens_ptr + request_indices * length_stride,
        request_indices < num_requests,
        other=0,
    )
    start_offsets = tl.cumsum(request_lengths, 0) - request_lengths
    tl.store(
        start_offsets_ptr + request_indices,
        start_offsets,
        request_indices < num_requests,
    )


@triton.jit
def _position_tiled(
    prefix_lens_ptr,
    extend_lens_ptr,
    positions_ptr,
    start_offsets_ptr,
    prefix_stride,
    length_stride,
    IS_SINGLE_REQUEST: tl.constexpr,
    HAS_PREFIX: tl.constexpr,
    BLOCK_REQUESTS: tl.constexpr,
    BLOCK_TOKENS: tl.constexpr,
    TILES_PER_REQUEST: tl.constexpr,
):
    row = tl.program_id(0)
    token_tile = tl.program_id(1)
    if IS_SINGLE_REQUEST:
        request_start = tl.full((), 0, tl.int32)
    else:
        lanes = tl.arange(0, BLOCK_REQUESTS)
        preceding_lengths = tl.load(
            extend_lens_ptr + lanes * length_stride, lanes < row, other=0
        ).to(tl.int32)
        request_start = tl.sum(preceding_lengths, 0)
    request_length = tl.load(extend_lens_ptr + row * length_stride).to(
        tl.int32
    )
    prefix_length = tl.full((), 0, tl.int64)
    if HAS_PREFIX:
        prefix_length = tl.load(prefix_lens_ptr + row * prefix_stride).to(
            tl.int64
        )
    lanes = tl.arange(0, BLOCK_TOKENS)
    for tile_start in range(
        token_tile * BLOCK_TOKENS,
        request_length,
        TILES_PER_REQUEST * BLOCK_TOKENS,
    ):
        token_offsets = tile_start + lanes
        position_values = prefix_length + token_offsets.to(tl.int64)
        tl.store(
            positions_ptr + request_start + token_offsets,
            position_values,
            token_offsets < request_length,
        )
    if token_tile == 0:
        tl.store(start_offsets_ptr + row, request_start)


def _launch(prefix_lengths, extend_lengths, total_tokens, version):
    num_requests = extend_lengths.numel()
    positions = torch.empty(
        total_tokens, dtype=torch.int64, device=extend_lengths.device
    )
    start_offsets = torch.empty(
        num_requests, dtype=torch.int32, device=extend_lengths.device
    )
    if not num_requests:
        return positions, start_offsets

    has_prefix = prefix_lengths.numel() == num_requests
    request_block = max(8, triton.next_power_of_2(num_requests))
    if (
        _HAS_RAW
        and version != "v0"
        and num_requests == 1024
        and total_tokens >= 65536
        and prefix_lengths.dtype == extend_lengths.dtype == torch.int32
    ):
        _scan_starts[(1,)](
            extend_lengths,
            start_offsets,
            num_requests,
            extend_lengths.stride(0),
            request_block,
            num_warps=4,
        )
        _emit_positions[(num_requests,)](
            prefix_lengths,
            extend_lengths,
            positions,
            start_offsets,
            prefix_lengths.stride(0),
            extend_lengths.stride(0),
            has_prefix,
            num_warps=4,
        )
    else:
        token_block = 256
        tiles_per_request = max(
            1, min(triton.cdiv(total_tokens, token_block), 80 // num_requests)
        )
        # Short requests need few lanes for the position stores.
        short_requests = (
            128 <= num_requests <= 256
            and total_tokens <= 8 * num_requests
            and prefix_lengths.dtype == extend_lengths.dtype == torch.int32
        )
        _position_tiled[(num_requests, tiles_per_request)](
            prefix_lengths,
            extend_lengths,
            positions,
            start_offsets,
            prefix_lengths.stride(0),
            extend_lengths.stride(0),
            num_requests == 1,
            has_prefix,
            request_block,
            token_block,
            tiles_per_request,
            num_warps=1 if version == "v2" and short_requests else 4,
        )
    return positions, start_offsets


def compute_position_triton(
    extend_prefix_lens: torch.Tensor,
    extend_seq_lens: torch.Tensor,
    extend_seq_lens_sum: int,
):
    """Return int64 packed positions and int32 exclusive sequence starts.

    v1 adds a shared scan with TLE Raw stores for large int32 batches.
    v2 also tunes Triton wave count for short requests. Inputs contain nonnegative lengths and
    their Python integer sum; the packed output fits int32 indexing.
    """
    if extend_seq_lens_sum == 0 and extend_seq_lens.numel() == 0:
        if os.environb.get(b"GET_FLAGGEMS_VERSION", b"v2") not in (
            b"v0",
            b"v1",
            b"v2",
        ):
            raise ValueError("GET_FLAGGEMS_VERSION must be v0, v1, or v2")
        return (
            torch.empty_like(extend_seq_lens, dtype=torch.int64),
            torch.empty_like(extend_seq_lens, dtype=torch.int32),
        )
    version = os.environ.get("GET_FLAGGEMS_VERSION", "v2")
    if version not in ("v0", "v1", "v2"):
        raise ValueError("GET_FLAGGEMS_VERSION must be v0, v1, or v2")
    return _launch(
        extend_prefix_lens, extend_seq_lens, extend_seq_lens_sum, version
    )


__all__ = ["compute_position_triton"]
