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

import torch
import triton
import triton.language as tl


@triton.jit
def _tile(
    X,
    Offsets,
    L,
    Y,
    A,
    B: tl.constexpr,
    M: tl.constexpr,
    H: tl.constexpr,
    T: tl.constexpr,
    XS: tl.constexpr,
    XH: tl.constexpr,
    OS: tl.constexpr,
    LS: tl.constexpr,
    BM: tl.constexpr,
    BH: tl.constexpr,
    NH: tl.constexpr,
    P: tl.constexpr,
    LC: tl.constexpr,
    SC: tl.constexpr,
):
    b = P // NH
    h = P % NH * BH + tl.arange(0, BH)
    s = tl.arange(0, BM)
    off = tl.load(Offsets + b * OS).to(tl.int64)
    length = tl.load(L + b * LS)
    valid = s < length
    row = tl.minimum(tl.maximum(off + s, 0), T - 1)
    x = tl.load(
        X + row[:, None] * XS + h[None, :] * XH,
        (s[:, None] < M) & valid[:, None] & (h[None, :] < H),
        other=0,
        cache_modifier=LC,
    )
    tl.store(
        Y + (b * M + s[:, None]) * H + h[None, :],
        x,
        (s[:, None] < M) & (h[None, :] < H),
        cache_modifier=SC,
    )
    if P % NH == 0:
        tl.store(A + b * M + s, valid, s < M)


@triton.jit
def _pad(
    X,
    Offsets,
    L,
    Y,
    A,
    B: tl.constexpr,
    M: tl.constexpr,
    H: tl.constexpr,
    T: tl.constexpr,
    XS: tl.constexpr,
    XH: tl.constexpr,
    OS: tl.constexpr,
    LS: tl.constexpr,
    BM: tl.constexpr,
    BH: tl.constexpr,
    NH: tl.constexpr,
    NP: tl.constexpr,
    LC: tl.constexpr,
    SC: tl.constexpr,
):
    if B * NH <= NP:
        _tile(
            X,
            Offsets,
            L,
            Y,
            A,
            B,
            M,
            H,
            T,
            XS,
            XH,
            OS,
            LS,
            BM,
            BH,
            NH,
            tl.program_id(0),
            LC,
            SC,
        )
    else:
        for p in range(tl.program_id(0), B * NH, NP):
            _tile(
                X,
                Offsets,
                L,
                Y,
                A,
                B,
                M,
                H,
                T,
                XS,
                XH,
                OS,
                LS,
                BM,
                BH,
                NH,
                p,
                LC,
                SC,
            )


@triton.jit(do_not_specialize=("Offsets", "L"))
def _compact(
    X, Offsets, L, Y, A, CFG: tl.constexpr, LC: tl.constexpr, SC: tl.constexpr
):
    _pad(
        X,
        Offsets,
        L,
        Y,
        A,
        CFG[0],
        CFG[1],
        CFG[2],
        CFG[3],
        CFG[4],
        CFG[5],
        CFG[6],
        CFG[7],
        CFG[8],
        CFG[9],
        CFG[10],
        CFG[11],
        LC,
        SC,
    )


def pad_sequence_with_mask(input_emb, offsets, lengths, max_len):
    lc = ".cg" if input_emb.numel() >= 16000000 else ""
    sc = ""
    b = offsets.shape[0]
    hidden = input_emb.shape[1]
    output = input_emb.new_empty((b, max_len, hidden))
    attn_mask = input_emb.new_empty((b * max_len,), dtype=torch.bool)
    # GCU Triton backend cannot lower the PTX inline-asm fast path.
    bm = triton.next_power_of_2(max_len)
    bh = min(
        triton.next_power_of_2(hidden),
        32 if b * max_len * hidden >= 33554432 else 64,
    )
    if 16000000 <= b * max_len * hidden < 33554432:
        bh = min(triton.next_power_of_2(hidden), 128)
    nh = triton.cdiv(hidden, bh)
    np = min(b * nh, 65535)
    _compact.run(
        input_emb,
        offsets,
        lengths,
        output,
        attn_mask,
        (
            b,
            max_len,
            hidden,
            input_emb.shape[0],
            input_emb.stride(0),
            input_emb.stride(1),
            offsets.stride(0),
            lengths.stride(0),
            bm,
            bh,
            nh,
            np,
        ),
        lc,
        sc,
        num_warps=(
            32
            if 16000000 <= b * max_len * hidden < 33554432
            else 16 if bh == 32 else 4
        ),
        grid=(np,),
        warmup=False,
    )
    return (b, output, attn_mask)


__all__ = ["pad_sequence_with_mask"]
