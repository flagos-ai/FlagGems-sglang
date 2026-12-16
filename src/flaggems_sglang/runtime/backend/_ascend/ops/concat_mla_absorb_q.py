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

"""Concatenate MLA query components along the last dimension."""

import torch
import triton
import triton.language as tl


@triton.jit
def _c2_dense_two(
    o_ptr,
    a_ptr,
    b_ptr,
    A_LAST: tl.constexpr,
    B_LAST: tl.constexpr,
    D: tl.constexpr,
    ROWS: tl.constexpr,
):
    """两段式: (ROWS, A_LAST) + (ROWS, B_LAST) 各一次连续 load/store."""
    pid = tl.program_id(0)
    rows = pid * ROWS + tl.arange(0, ROWS)
    da = tl.arange(0, A_LAST)
    db = tl.arange(0, B_LAST)
    ob = rows[:, None] * D
    a = tl.load(a_ptr + rows[:, None] * A_LAST + da[None, :])
    b = tl.load(b_ptr + rows[:, None] * B_LAST + db[None, :])
    tl.store(o_ptr + ob + da[None, :], a)
    tl.store(o_ptr + ob + A_LAST + db[None, :], b)


@triton.jit
def _c2_dense_two_i64(
    o_ptr,
    a_ptr,
    b_ptr,
    n_rows,
    A64: tl.constexpr,
    B64: tl.constexpr,
    D64: tl.constexpr,
    ROWS: tl.constexpr,
):
    """两段式 8 字节视图版: 每元素按 int64 搬运, 行数不足 ROWS 时用行掩码."""
    pa = a_ptr.to(tl.pointer_type(tl.int64))
    pb = b_ptr.to(tl.pointer_type(tl.int64))
    po = o_ptr.to(tl.pointer_type(tl.int64))
    pid = tl.program_id(0)
    rows = pid * ROWS + tl.arange(0, ROWS)
    rm = rows < n_rows
    da = tl.arange(0, A64)
    db = tl.arange(0, B64)
    ob = rows[:, None] * D64
    a = tl.load(
        pa + rows[:, None] * A64 + da[None, :], mask=rm[:, None], other=0
    )
    b = tl.load(
        pb + rows[:, None] * B64 + db[None, :], mask=rm[:, None], other=0
    )
    tl.store(po + ob + da[None, :], a, mask=rm[:, None])
    tl.store(po + ob + A64 + db[None, :], b, mask=rm[:, None])


@triton.jit
def _c2_dense_two_i64_exact(
    o_ptr,
    a_ptr,
    b_ptr,
    A64: tl.constexpr,
    B64: tl.constexpr,
    D64: tl.constexpr,
    ROWS: tl.constexpr,
):
    """两段式 8 字节视图版, 无掩码: 要求总行数被 ROWS 整除."""
    pa = a_ptr.to(tl.pointer_type(tl.int64))
    pb = b_ptr.to(tl.pointer_type(tl.int64))
    po = o_ptr.to(tl.pointer_type(tl.int64))
    pid = tl.program_id(0)
    rows = pid * ROWS + tl.arange(0, ROWS)
    da = tl.arange(0, A64)
    db = tl.arange(0, B64)
    ob = rows[:, None] * D64
    a = tl.load(pa + rows[:, None] * A64 + da[None, :])
    b = tl.load(pb + rows[:, None] * B64 + db[None, :])
    tl.store(po + ob + da[None, :], a)
    tl.store(po + ob + A64 + db[None, :], b)


@triton.jit
def _c2_dense_one(
    o_ptr,
    a_ptr,
    b_ptr,
    A_LAST: tl.constexpr,
    B_LAST: tl.constexpr,
    D: tl.constexpr,
    ROWS: tl.constexpr,
):
    """单段式: 一次 (ROWS, D) 稠密无谓词 store 覆盖整个输出行块."""
    pid = tl.program_id(0)
    rows = pid * ROWS + tl.arange(0, ROWS)
    dc = tl.arange(0, D)
    is_a = (dc < A_LAST)[None, :]
    av = tl.load(
        a_ptr + rows[:, None] * A_LAST + dc[None, :], mask=is_a, other=0
    )
    bv = tl.load(
        b_ptr + rows[:, None] * B_LAST + (dc - A_LAST)[None, :],
        mask=~is_a,
        other=0,
    )
    tl.store(o_ptr + rows[:, None] * D + dc[None, :], tl.where(is_a, av, bv))


@triton.jit(do_not_specialize=["n_rows"])
def _c2_rows(
    o_ptr,
    a_ptr,
    b_ptr,
    n_rows,
    A_LAST: tl.constexpr,
    B_LAST: tl.constexpr,
    D: tl.constexpr,
    BA: tl.constexpr,
    BB: tl.constexpr,
    ROWS: tl.constexpr,
):
    """通用兜底: 任意行数 / 任意行宽 (padded arange + mask)."""
    pid = tl.program_id(0)
    rows = pid * ROWS + tl.arange(0, ROWS)
    rmask = rows < n_rows
    da = tl.arange(0, BA)
    db = tl.arange(0, BB)
    am = rmask[:, None] & (da < A_LAST)[None, :]
    bm = rmask[:, None] & (db < B_LAST)[None, :]
    ob = rows[:, None] * D
    a = tl.load(a_ptr + rows[:, None] * A_LAST + da[None, :], mask=am, other=0)
    b = tl.load(b_ptr + rows[:, None] * B_LAST + db[None, :], mask=bm, other=0)
    tl.store(o_ptr + ob + da[None, :], a, mask=am)
    tl.store(o_ptr + ob + A_LAST + db[None, :], b, mask=bm)


# 单程序 tile 预算 (元素数). ROWS*D 的 bf16 字节数不得超过 2*该值, 否则
# bishengir 报 "ub overflow" (实测 1572864 bits 上限 = 24576 bf16 元素).
_PAYLOAD_ELEMS_BF16 = 24576


def cap(dtype):
    return max(1, (_PAYLOAD_ELEMS_BF16 * 2) // dtype.itemsize)


# 稠密路径 per-program 行数档位, 由本机 sweep 标定 (t=1/8/64/512/4096,
# do_bench_npu 事件计时): 小形状要保证 grid >= 8 才吃满多核; 512 tokens
# (65536 行) 的最优档是 ROWS=128/grid=512 (40.1us vs ROWS=32 的 77.9us);
# 4096 tokens (524288 行) 回落 ROWS=64/grid=8192 (1187us vs ROWS=128 的
# 1215us, 8192 程序已覆盖全部 48 个 AI Core 簇). 以元素计的 UB 上限对
# 8 字节视图同样成立: ROWS*144 个 int64 <= 24576 (即 ROWS <= 170).
# t64 及以上是硬限制: 目标行宽 1152 字节不是 32 字节对齐, 分两段写的
# 内核实测 8.2us/32.1us (a 段单独就要 32.8us, 因 1152 字节行距比
# 1024 字节连续写慢 43%), 而 cat 7.5us/27.9us, 单纯线性搬运同字节数
# 也只有 24.4us, 故这些形状保留原生 cat 短路.
_DENSE_TIERS = (
    (512, 8, 4),  # t1: rows=128, grid=16 (grid>=8 才吃满多核)
    (2048, 32, 4),  # t8: rows=1024, grid=32 (R=8/grid=128 反而慢一倍)
    (8192, 64, 8),  # t64: rows=8192, grid=128
    (131072, 128, 8),  # t512: rows=65536, grid=512
    (1 << 62, 64, 8),  # t4096: rows=524288, grid=8192
)

# 单段式 (_c2_dense_one) 是否优于两段式: 由本机 sweep 标定 (t4096 一次
# 事件计时 1342us vs 两段式 1304us, 单段式不优), 保持两段式.
_DENSE_ONE = False

_DENSE_STAGES = 1

# 通用路径 per-program 行数.
_GEN_ROWS = 16


def _tier(rows):
    for lim, r, w in _DENSE_TIERS:
        if rows <= lim:
            return r, w
    return _DENSE_TIERS[-1][1], _DENSE_TIERS[-1][2]


def _row_bytes_ok(a, b):
    """两个输入的每行字节数都必须是 8 的倍数, 才能 8 字节视图搬运."""
    if a.element_size() not in (2, 4):
        return False
    esz = a.element_size()
    return (a.shape[-1] * esz) % 8 == 0 and (b.shape[-1] * esz) % 8 == 0


# 大张量走原生 torch.cat: 本机 sweep 标定, a.numel() >= 1M 后原生 cat
# 带宽高于所有 Triton 搬运核 (t=64: 7.5us vs 8.1us; t=512: 27.9us vs 40.0us),
# 且 3D cat 快于 2D 视图 + out= (后者多了形状处理与显式 empty 开销).
_CAT_MIN_ELEMS = 1 << 20  # 1M


def concat_mla_absorb_q(a, b):
    # 大张量先短路: 原生 cat 的设备端带宽是搬运类操作的上限, 大形状
    # 只付一次 numel 检查的成本, 形状/连续性检查全部留给小形状路径.
    if a.numel() >= _CAT_MIN_ELEMS:
        return torch.cat([a, b], dim=-1)

    a_last = a.shape[-1]
    b_last = b.shape[-1]
    d = a_last + b_last
    rows = (a.numel() // a_last) if a_last else (b.numel() // b_last)
    if rows == 0 or d == 0:
        return torch.empty(a.shape[:-1] + (d,), dtype=a.dtype, device=a.device)

    if not a.is_contiguous():
        a = a.contiguous()
    if not b.is_contiguous():
        b = b.contiguous()

    if (a_last & (a_last - 1)) == 0 and (b_last & (b_last - 1)) == 0:
        out = torch.empty(a.shape[:-1] + (d,), dtype=a.dtype, device=a.device)
        r, w = _tier(rows)
        epl = 8 // a.element_size()
        use_i64 = _row_bytes_ok(a, b)
        if use_i64:
            # 8 字节视图下以 int64 元素计的 UB 预算同样要满足.
            use_i64 = r * (d // epl) <= cap(a.dtype)
        else:
            while r > 1 and (rows % r or r * d > cap(a.dtype)):
                r //= 2
        # grid 超过 65535 会触发 rtKernelLaunch coreDim 校验失败, 加倍 ROWS.
        while r > 1 and (-(-rows // r)) > 65535:
            r *= 2
        if use_i64:
            a64, b64, d64 = a_last // epl, b_last // epl, d // epl
            if rows % r == 0:
                _c2_dense_two_i64_exact[(rows // r,)](
                    out,
                    a,
                    b,
                    A64=a64,
                    B64=b64,
                    D64=d64,
                    ROWS=r,
                    num_warps=w,
                    num_stages=_DENSE_STAGES,
                )
            else:
                _c2_dense_two_i64[(-(-rows // r),)](
                    out,
                    a,
                    b,
                    rows,
                    A64=a64,
                    B64=b64,
                    D64=d64,
                    ROWS=r,
                    num_warps=w,
                    num_stages=_DENSE_STAGES,
                )
        else:
            _c2_dense_two[(rows // r,)](
                out,
                a,
                b,
                A_LAST=a_last,
                B_LAST=b_last,
                D=d,
                ROWS=r,
                num_warps=w,
                num_stages=_DENSE_STAGES,
            )
        return out
    bb = max(triton.next_power_of_2(b_last), 1)
    _c2_rows[(-(-rows // _GEN_ROWS),)](
        out,
        a,
        b,
        rows,
        A_LAST=a_last,
        B_LAST=b_last,
        D=d,
        BA=a_last,
        BB=bb,
        ROWS=_GEN_ROWS,
        num_warps=4,
    )
    return out


__all__ = ["concat_mla_absorb_q"]
