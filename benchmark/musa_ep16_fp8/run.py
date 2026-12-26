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

"""Explicit two-node MP31 FP8 expert-parallel benchmark."""

import argparse
import datetime
import json
import os
import statistics
import time
from pathlib import Path

if __name__ != "__main__":
    raise ImportError("Run this benchmark through torchrun")
if not __debug__:
    raise RuntimeError("Benchmark checks require Python assertions")
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--checkpoint", type=Path, required=True)
parser.add_argument(
    "--layer-prefix", required=True, help="State dict prefix ending at the layer number"
)
parser.add_argument(
    "--rails", required=True, help="Eight ordered HCA:port entries separated by commas"
)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument(
    "--rows",
    type=int,
    nargs="+",
    choices=(64, 320, 640, 960, 1280),
    default=[320, 64, 640],
    help="Per-rank rows to benchmark, in sequence",
)
args = parser.parse_args()
if len(set(args.rows)) != len(args.rows):
    parser.error("Repeated row buckets would overwrite results")
rails = args.rails.split(",")
r = int(os.environ["RANK"])
if (
    len(set(rails)) != 8
    or len(rails) != 8
    or int(os.environ["LOCAL_WORLD_SIZE"]) != 8
    or int(os.environ["WORLD_SIZE"]) != 16
    or r % 8 != int(os.environ["LOCAL_RANK"])
):
    raise ValueError(
        "Requires two contiguous groups of eight ranks and eight distinct rails"
    )
os.environ["FLAGCX_IB_HCA"] = rails[r % 8]
import deep_ep
import deep_gemm as dg
import torch as t
import torch.distributed as dist
import torch_musa  # noqa: F401
import triton
import triton.language as tl
from safetensors import safe_open

from transport import DevicePointer, FusedWire, IntraTeam, gd

u = t.musa
u.set_device(r % 8)
dev = "musa:" + str(r % 8)
bf = t.bfloat16
B = deep_ep.Buffer
dist.init_process_group("gloo", timeout=datetime.timedelta(seconds=150))


def say(*a):
    if not r:
        print(*a, flush=True)


pg = dist.new_group(backend="mccl", timeout=datetime.timedelta(seconds=90))
credit = t.zeros(1, device=dev, dtype=t.int32)


def fence():
    dist.all_reduce(credit, group=pg, async_op=True).wait()


fence()
gd()


@triton.jit
def publish(X, S, I, W, A):
    i = tl.program_id(0)
    b = tl.program_id(1)
    j = b * 256 + tl.arange(0, 256)
    tl.store(A + i * 1600 + j, tl.load(X + i * 1536 + j))
    if b == 0:
        q = tl.arange(0, 64)
        tl.store(A + i * 1600 + 1536 + q, tl.load(S + i * 48 + q, q < 48, 0), q < 48)
        k = tl.arange(0, 8)
        tl.store(A + i * 1600 + 1584 + k, tl.load(I + i * 8 + k))
        tl.store(A + i * 1600 + 1592 + k, tl.load(W + i * 8 + k))


@triton.jit
def stage(A, B, Raw, N: tl.constexpr):
    j = tl.program_id(0) * 256 + tl.arange(0, 256)
    tl.store(Raw + j, tl.load(A + j))
    tl.store(Raw + N + j, tl.load(B + j))


@triton.jit
def select(P, Hit, R, T: tl.constexpr):
    i = tl.program_id(0)
    p = (
        tl.load(P + i // T % 8).to(tl.pointer_type(tl.int32))
        + (i // (8 * T) * T + i % T) * 1600
    )
    k = tl.arange(0, 8)
    ids = tl.load(p + 1584 + k)
    v = tl.max((ids // 16 == R).to(tl.int32), 0)
    tl.store(Hit + i, v)


@triton.jit
def prefix(Hit, Order, Count, N: tl.constexpr, B: tl.constexpr):
    q = tl.arange(0, B)
    h = tl.load(Hit + q, q < N, 0)
    idx = tl.cumsum(h, 0) - 1
    tl.store(Order + idx, q, (h == 1) & (idx >= 0) & (idx < N))
    tl.store(Count, tl.sum(h, 0))


@triton.jit
def packed(P, Order, Count, X, S, I, W, R, T: tl.constexpr):
    n = tl.program_id(0)
    b = tl.program_id(1)
    if n < tl.load(Count):
        i = tl.load(Order + n)
        p = (
            tl.load(P + i // T % 8).to(tl.pointer_type(tl.int32))
            + (i // (8 * T) * T + i % T) * 1600
        )
        j = b * 512 + tl.arange(0, 512)
        tl.store(X + n * 1536 + j, tl.load(p + j))
        if b == 0:
            q = tl.arange(0, 64)
            tl.store(S + n * 48 + q, tl.load(p + 1536 + q, q < 48, 0), q < 48)
            k = tl.arange(0, 8)
            ids = tl.load(p + 1584 + k)
            tl.store(I + n * 8 + k, tl.where(ids // 16 == R, ids % 16, -1))
            tl.store(W + n * 8 + k, tl.where(ids // 16 == R, tl.load(p + 1592 + k), 0))


@triton.jit
def relay(P, Order, Count, Z, R, T: tl.constexpr, OFF: tl.constexpr):
    n = tl.program_id(0)
    b = tl.program_id(1)
    if n < tl.load(Count):
        i = tl.load(Order + n)
        dst = tl.load(P + i // T % 8).to(tl.pointer_type(tl.int32))
        j = b * 512 + tl.arange(0, 512)
        slot = (i // (8 * T) * 8 + R % 8) * T + i % T
        tl.store(dst + OFF + slot * 3072 + j, tl.load(Z + n * 3072 + j))


@triton.jit
def subtotal(Raw, Y, Node, T: tl.constexpr, OFF: tl.constexpr):
    i = tl.program_id(0)
    b = tl.program_id(1)
    k = tl.arange(0, 8)
    ids = tl.load(Raw + i * 1600 + 1584 + k)
    j = b * 512 + tl.arange(0, 512)
    a = tl.full((512,), 0.0, tl.float32)
    for d in tl.static_range(8):
        flag = tl.max((ids // 16 == Node * 8 + d).to(tl.int32), 0)
        if flag == 1:
            slot = (i // T * 8 + d) * T + i % T
            ptr = Raw.to(tl.pointer_type(tl.bfloat16))
            a += tl.load(ptr + OFF * 2 + slot * 6144 + j).to(tl.float32)
    tl.store(Y + i * 6144 + j, a)


node = r // 8
fp = t.float8_e4m3fn
with (args.checkpoint / "model.safetensors.index.json").open() as f:
    index = json.load(f)["weight_map"]


def read(k):
    key = args.layer_prefix + "." + k
    path = (args.checkpoint / index[key]).resolve()
    if not path.is_relative_to(args.checkpoint.resolve()):
        raise ValueError("Shard outside checkpoint")
    with safe_open(str(path), framework="pt", device="cpu") as f:
        v = f.get_tensor(key)
    if k.startswith("mlp.gate."):
        assert v.shape == ((256, 6144) if k.endswith(".weight") else (256,))
    else:
        dims = (6144, 2048) if ".down_proj." in k else (2048, 6144)
        if k.endswith("weight_scale_inv"):
            assert v.dtype == t.float32 and v.shape == tuple(i // 128 for i in dims)
        else:
            assert v.dtype == fp and v.shape == dims
    return v


def joinw(a, b, dim):
    return (
        t.cat([a[0].view(t.uint8), b[0].view(t.uint8)], dim).view(fp),
        t.cat([a[1], b[1]], dim),
    )


silu32 = t.nn.functional.silu(
    t.arange(65536, device=dev, dtype=t.int32).to(t.int16).view(bf).float()
)
silu16 = t.nn.functional.silu(
    t.arange(65536, device=dev, dtype=t.int32).to(t.int16).view(bf)
)


@triton.jit
def _lut16(
    G,
    L,
    C,
    V,
    A,
    M: tl.constexpr,
    DIRECT: tl.constexpr,
    HIGH: tl.constexpr,
    P: tl.constexpr,
):
    pid = tl.program_id(0)
    e = pid // (16 * P)
    start = pid // 16 % P
    count = tl.load(C + e)
    for k in range(start, count, P):
        row = e * M + k
        block = row * 16 + pid % 16
        j = block * 128 + tl.arange(0, 128)
        loc = row * 4096 + block % 16 * 128 + tl.arange(0, 128)
        bits = tl.load(G + loc).to(tl.int32) & 65535
        a = tl.load(L + bits).to(tl.float32)
        b = tl.load(G + loc + 2048).to(tl.bfloat16, bitcast=True).to(tl.float32)
        y = a * b if HIGH else (a * b).to(tl.bfloat16).to(tl.float32)
        sc = tl.maximum(tl.max(tl.abs(y), 0), 1.0e-8) / 448.0
        tl.store(A + block, sc)
        x = tl.maximum(-448.0, tl.minimum(448.0, y / sc))
        if DIRECT:
            q = x.to(tl.int32, bitcast=True)
            mag = q & 2147483647
            normal = ((mag + 524287 + ((mag >> 20) & 1)) >> 20) - 960
            small = (tl.abs(x) + 16384.0).to(tl.int32, bitcast=True) - 1182793728
            raw = tl.where(tl.abs(x) < 0.015625, small, normal) | ((q >> 24) & 128)
            tl.store(V + j, raw.to(tl.uint8))
        else:
            tl.store(V + j, x)


def sparse16(g, c, direct, kind):
    v = t.empty(g.shape, device=dev, dtype=t.uint8 if direct else t.float32)
    scale = t.empty((16, g.shape[1], 16), device=dev)
    p = 4 if g.shape[1] == 32 else 2
    _lut16[(16 * 16 * p,)](
        g.view(t.int16),
        silu32 if kind & 2 else silu16,
        c,
        v,
        scale,
        g.shape[1],
        direct,
        bool(kind & 1),
        p,
        num_warps=1,
    )
    return (v.view(fp) if direct else v.to(fp)), scale


def load_layer():
    def w(k):
        return tuple(
            t.stack(
                [
                    read(f"mlp.experts.{e}.{k}_proj." + key)
                    for e in range(16 * r, 16 * r + 16)
                ]
            ).to(dev)
            for key in ["weight", "weight_scale_inv"]
        )

    return joinw(w("gate"), w("up"), 1), w("down")


def W(name):
    return tuple(
        read("mlp." + name + "_proj." + k).to(dev)
        for k in ("weight", "weight_scale_inv")
    )


router = read("mlp.gate.weight").float().to(dev)
bias = read("mlp.gate.e_score_correction_bias").float().to(dev)
sg = joinw(W("shared_experts.gate"), W("shared_experts.up"), 0)
sd = W("shared_experts.down")
gw, down = load_layer()
overflow = t.zeros((), device=dev, dtype=t.bool)
side = u.Stream()


def quantize(x):
    a = x.float().view(len(x), -1, 128)
    s = a.abs().amax(-1).clamp_min(1e-8) / 448
    return (a / s.unsqueeze(-1)).clamp(-448, 448).reshape_as(x).to(fp), s


def route(x):
    s = (x.float() @ router.T).sigmoid()
    ix = (s + bias).topk(8, 1).indices
    w = s.gather(1, ix)
    return ix, w / w.sum(1, True) * 2.5


def dense(q, weight):
    y = t.empty((len(q[0]), len(weight[0])), device=dev, dtype=bf)
    dg.fp8_gemm_nt(q, weight, y)
    return y


def shared(q):
    a, b = dense(q, sg).chunk(2, -1)
    return dense(quantize(t.nn.functional.silu(a) * b), sd)


@triton.jit
def assign(I, N, C, Inv, Slots, Cap: tl.constexpr):
    i = tl.program_id(0) * 256 + tl.arange(0, 256)
    active = i < tl.load(N) * 8
    e = tl.load(I + i, active, -1).to(tl.int32)
    ok = active & (e >= 0) & (e < 16)
    pos = tl.atomic_add(C + tl.maximum(e, 0), 1, mask=ok, sem="relaxed")
    valid = ok & (pos >= 0) & (pos < Cap)
    idx = e * Cap + pos
    tl.store(Inv + i, tl.where(valid, idx, -1), active)
    tl.store(Slots + idx, i // 8, valid)


@triton.jit
def gather(X, S, C, Slots, A, AS, Cap: tl.constexpr):
    n = tl.program_id(0)
    if n % Cap < tl.load(C + n // Cap):
        src = tl.load(Slots + n)
        b = tl.program_id(1)
        j = b * 512 + tl.arange(0, 512)
        tl.store(A + n * 1536 + j, tl.load(X + src * 1536 + j))
        if b == 0:
            q = tl.arange(0, 64)
            tl.store(AS + n * 48 + q, tl.load(S + src * 48 + q, q < 48, 0.0), q < 48)


@triton.jit
def reduce_local(Z, Inv, W, N, Out):
    i = tl.program_id(0)
    if i < tl.load(N):
        cols = tl.program_id(1) * 512 + tl.arange(0, 512)
        a = tl.full((512,), 0.0, tl.float32)
        for j in tl.static_range(8):
            k = tl.load(Inv + i * 8 + j)
            if k >= 0:
                a += tl.load(Z + k * 6144 + cols).to(tl.float32) * tl.load(
                    W + i * 8 + j
                )
        tl.store(Out + i * 6144 + cols, a)


def expert(q, sc, idx, w, n, cap, expected, check=False):
    rows = idx.size(0)

    def arr(*s, d=t.int32):
        return t.empty(s, device=dev, dtype=d)

    cnt = t.zeros(16, device=dev, dtype=t.int32)
    inv = arr(rows, 8)
    slots = arr(16, cap)
    assign[(triton.cdiv(8 * rows, 256),)](idx, n, cnt, inv, slots, cap, num_warps=4)
    if check:
        assert cnt.max().item() <= cap
        assert cnt.tolist() == expected, (r, cnt.tolist(), expected)
    overflow.logical_or_((cnt > cap).any())
    cnt = cnt.clamp_max(cap)
    a = arr(16, cap, 1536)
    s = arr(16, cap, 48, d=t.float32)
    gather[(16 * cap, 3)](
        q.contiguous().view(t.int32),
        sc.contiguous(),
        cnt,
        slots,
        a,
        s,
        cap,
        num_warps=4,
    )
    gu = arr(16, cap, 4096, d=bf)
    z = arr(16, cap, 6144, d=bf)
    dg.m_grouped_fp8_gemm_nt_masked((a.view(fp), s), gw, gu, cnt, cap // 2)
    v = sparse16(gu.chunk(2, -1)[0], cnt, True, 0)
    dg.m_grouped_fp8_gemm_nt_masked(v, down, z, cnt, cap // 2)
    out = arr(rows, 6144, d=bf)
    reduce_local[(rows, 12)](z, inv, w, n, out, num_warps=4)
    return out


def test(m):
    x = t.randn((m, 6144), generator=t.Generator().manual_seed(817 + r), dtype=bf).to(
        dev
    )
    ids, w = route(x)
    routes = [None] * 16
    dist.all_gather_object(routes, ids.cpu())
    allids = t.stack(routes)

    def counts(ix):
        return t.bincount(ix.flatten(), minlength=256).view(16, 16)

    def contract(ix):
        c = counts(ix)
        cap = ((int(c.max()) + 63) // 64) * 64
        assert cap <= 4096
        return cap, c[r].tolist()

    cap0, exp0 = contract(allids)
    tile = min(320, m)
    contracts = [contract(allids[:, j : j + tile]) for j in range(0, m, tile)]
    say("capacity", m, cap0, [a for a, b in contracts])
    nativeN = t.empty(1, device=dev, dtype=t.int32)

    def empty(*s, d=t.int32):
        return t.empty(s, dtype=d, device=dev)

    G = m * 16
    A = empty(m, 1600)
    hit = empty(G)
    order = empty(G)
    cnt = empty(1)
    X = empty(G, 1536)
    S = empty(G, 48)
    I = empty(G, 8)
    W = empty(G, 8)
    Y = empty(2 * m, 6144, d=t.float32)
    raw = DevicePointer(win.raw, t.int32)
    P = win.ptrs

    def run(impl, ov, check=False):
        ix, ww = route(x)
        q = quantize(x)
        if ov:
            side.wait_stream(u.current_stream())
            with u.stream(side):
                sh = shared(q)
        if impl == "native":
            a, b, c, d, _ = buf.get_dispatch_layout(ix, 256)
            y, idx, rw, counts0, h, _ = buf.dispatch(
                q,
                num_tokens_per_rank=a,
                num_tokens_per_rdma_rank=b,
                num_tokens_per_expert=c,
                is_token_in_rank=d,
                topk_idx=ix,
                topk_weights=ww,
            )
            nativeN.fill_(len(idx))
            if check:
                assert counts0 == exp0
            z = expert(
                y[0],
                y[1],
                idx.contiguous(),
                rw.contiguous(),
                nativeN,
                cap0,
                exp0,
                check,
            )
            out = buf.combine(z, h)[0]
        else:
            T = tile if impl == "chunked" else m
            G = 16 * T
            quant, scale = q
            ids = ix.int()
            w = ww
            result = []
            for j in range(0, m, T):
                sl = slice(j, j + T)
                publish[(T, 6)](
                    quant[sl].view(t.int32),
                    scale[sl].view(t.int32),
                    ids[sl],
                    w[sl].view(t.int32),
                    A,
                    num_warps=2,
                )
                B = wire.exchange(A[:T].view(t.uint8).flatten(), 1).view(t.int32)
                if check:
                    wire.assert_healthy()
                a, b = (A, B) if node == 0 else (B, A)
                stage[(T * 1600 // 256,)](a, b, raw, T * 1600, num_warps=2)
                fence()
                select[(G,)](P, hit, r, T, num_warps=1)
                prefix[(1,)](hit, order, cnt, G, triton.next_power_of_2(G), num_warps=4)
                packed[(G, 3)](P, order, cnt, X, S, I, W, r, T, num_warps=4)
                cap, exp = contracts[j // T] if impl == "chunked" else (cap0, exp0)
                Z = expert(
                    X[:G],
                    S[:G].view(t.float32),
                    I[:G],
                    W[:G].view(t.float32),
                    cnt,
                    cap,
                    exp,
                    check,
                )
                relay[(G, 6)](P, order, cnt, Z.view(t.int32), r, T, OFF, num_warps=4)
                fence()
                subtotal[(2 * T, 12)](raw, Y, node, T, OFF, num_warps=4)
                peer = (
                    wire.exchange(
                        Y[(1 - node) * T : (2 - node) * T].view(t.uint8).flatten(), 2
                    )
                    .view(t.float32)
                    .view(T, 6144)
                )
                result.append((Y[node * T : (node + 1) * T] + peer).to(bf))
                if check:
                    wire.assert_healthy()
            out = result[0] if len(result) == 1 else t.cat(result)
        if ov:
            u.current_stream().wait_stream(side)
            sh.record_stream(u.current_stream())
        else:
            sh = shared(q)
        return out + sh

    refs = {}
    calls = {}
    graphs = {}
    for name in ["native", "custom"]:
        for ov in [False, True]:
            key = name + str(int(ov))
            say("start", m, key)
            y = run(name, ov, True)
            wire.assert_healthy()
            assert t.isfinite(y).all().item()
            refs[key] = y
            if ov:
                assert t.equal(y, refs[name + "0"])
            calls[key] = lambda name=name, ov=ov: run(name, ov)
            for _ in range(2):
                z = calls[key]()
            wire.assert_healthy()
            assert t.equal(z, y)
    say("eager-ok", m)
    for ov in [False, True]:
        key = "graph" + str(int(ov))
        g1 = u.MUSAGraph()
        with u.graph(g1, stream=u.current_stream(), capture_error_mode="relaxed"):
            v = run("custom", ov)
        g1.replay()
        wire.assert_healthy()
        assert t.equal(v, refs["custom0"])
        graphs[key] = (g1, v)
        refs[key] = refs["custom0"]
        calls[key] = g1.replay
    if m > tile:
        chunked = run("chunked", False, True)
        wire.assert_healthy()
        assert t.equal(chunked, refs["custom0"])
        for ov in [False, True]:
            key = "chunked" + str(int(ov))
            old = u.MUSAGraph()
            with u.graph(old, stream=u.current_stream(), capture_error_mode="relaxed"):
                old_out = run("chunked", ov)
            old.replay()
            wire.assert_healthy()
            assert t.equal(old_out, chunked)
            graphs[key] = (old, old_out)
            refs[key] = chunked
            calls[key] = old.replay
    say("graph-ok", m)

    # Native variable receive length: keep dispatch/combine eager, capture dense work.
    def capture(fn):
        graph = u.MUSAGraph()
        with u.graph(graph, stream=u.current_stream(), capture_error_mode="relaxed"):
            out = fn()
        graph.replay()
        gd()
        return graph, out

    front, (q, (ix, ww)) = capture(lambda: (quantize(x), route(x)))

    def dispatch():
        a, b, c, d, _ = buf.get_dispatch_layout(ix, 256)
        return buf.dispatch(
            q,
            num_tokens_per_rank=a,
            num_tokens_per_rdma_rank=b,
            num_tokens_per_expert=c,
            is_token_in_rank=d,
            topk_idx=ix,
            topk_weights=ww,
        )

    y0, i0, w0, counts0, h0, _ = dispatch()
    assert counts0 == exp0
    nativeN.fill_(len(i0))
    qa = y0[0].contiguous().view(t.uint8).clone()
    sa = y0[1].contiguous().clone()
    ia = i0.contiguous().clone()
    wa = w0.contiguous().clone()

    def core():
        return expert(qa, sa, ia, wa, nativeN, cap0, exp0)

    z = core()
    check = buf.combine(z, h0)[0] + shared(q)
    assert t.equal(check, refs["native0"])
    eg, zz = capture(core)
    sg0, ss = capture(lambda: shared(q))
    with u.stream(side):
        sg1, ss1 = capture(lambda: shared(q))

    def split(ov):
        front.replay()
        if ov:
            side.wait_stream(u.current_stream())
            with u.stream(side):
                sg1.replay()
        y, idx, rw, _, handle, _ = dispatch()
        assert len(idx) == len(ia)
        qa.copy_(y[0].view(t.uint8))
        sa.copy_(y[1])
        ia.copy_(idx)
        wa.copy_(rw)
        eg.replay()
        out = buf.combine(zz, handle)[0]
        if ov:
            u.current_stream().wait_stream(side)
            return out + ss1
        sg0.replay()
        return out + ss

    for ov in (False, True):
        z = split(ov)
        gd()
        assert t.equal(z, refs["native0"])
        key = "split" + str(int(ov))
        refs[key] = refs["native0"]
        calls[key] = lambda ov=ov: split(ov)
    say("split-ok", m)
    ts = []
    for rep in range(16):
        for key in list(calls) if rep % 2 == 0 else list(calls)[::-1]:
            gd()
            dist.barrier()
            start = time.perf_counter()
            for i in range(8):
                out = calls[key]()
            gd()
            tm = (time.perf_counter() - start) * 125
            wire.assert_healthy()
            assert not overflow.item(), "Expert capacity exceeded"
            assert t.equal(graphs[key][1] if key in graphs else out, refs[key])
            ts.append((rep, key, tm))
    results = [None] * 16
    dist.all_gather_object(results, ts)
    for k in calls:
        times = [
            max(a[j][2] for a in results)
            for j, (rep, key, dt) in enumerate(ts)
            if key == k and rep >= 4
        ]
        say("ms", m, k, statistics.median(times), max(times))
    if r == 0:
        args.output.mkdir(parents=True, exist_ok=True)
        with (args.output / f"moe{m}.json").open("x") as f:
            json.dump(results, f)
    # Four spaced independent rows per rank.
    selrows = [m // 8, m // 3, m * 2 // 3, m - 1]
    samples = [None] * 16
    dist.all_gather_object(samples, x.cpu()[selrows].double())
    h = t.cat(samples)
    scores = (h @ router.cpu().double().T).sigmoid()
    sel = (scores + bias.cpu().double()).topk(8, 1).indices
    sw = scores.gather(1, sel)
    sw = sw / sw.sum(1, True) * 2.5
    say(
        "router-agreement",
        m,
        int(
            (sel.sort(1).values == allids[:, selrows].reshape(-1, 8).sort(1).values)
            .all(1)
            .sum()
        ),
    )

    def mat(w, e=None):
        a, b = w if e is None else [v[e] for v in w]
        a = a.cpu().double()
        a.view(a.size(0) // 128, 128, a.size(1) // 128, 128).mul_(
            b.cpu().double()[:, None, :, None]
        )
        return a

    def mlp(x, g, d, e=None):
        a, b = (x @ mat(g, e).T).chunk(2, -1)
        return (t.nn.functional.silu(a) * b) @ mat(d, e).T

    total = t.zeros_like(h)
    for e in range(16):
        row, col = t.where(sel == 16 * r + e)
        if len(row):
            total.index_add_(0, row, mlp(h[row], gw, down, e) * sw[row, col, None])
    dist.all_reduce(total)
    gold = total[4 * r : 4 * r + 4] + mlp(h[4 * r : 4 * r + 4], sg, sd)
    for name in ("native0", "custom0"):
        diff = refs[name].cpu()[selrows].double() - gold
        q = t.tensor(
            [diff.square().sum().item(), gold.square().sum().item()], dtype=t.float64
        )
        mx = diff.abs().max()
        dist.all_reduce(q)
        dist.all_reduce(mx, op=dist.ReduceOp.MAX)
        say("gold", m, name, (q[0] / q[1]).sqrt().item(), mx.item())
    gd()
    dist.barrier()


rows = tuple(args.rows)
max_rows = max(320, *rows)
OFF = 2 * max_rows * 1600
cfg = [B.get_dispatch_config(16), B.get_combine_config(16)]
nvl, rdma = [
    max(getattr(c, "get_" + k + "_buffer_size_hint")(12288, 16) for c in cfg)
    for k in ["nvl", "rdma"]
]
buf = B(dist.group.WORLD, nvl, rdma, num_qps_per_rank=max(24, B.num_sms // 2))
stream = u.Stream()
stream.wait_stream(u.current_stream())
with u.stream(stream):
    print("rank rail", r, os.getenv("FLAGCX_IB_HCA"), flush=True)
    wire = FusedWire(r, 8, max_rows * 6144 * 4, dev, bound=4194304)
    win = IntraTeam(8, r % 8, node, dev, OFF * 4 + 16 * max_rows * 6144 * 2)
    wire.prepare(
        [
            (T * s, p)
            for T in sorted(set((320, *rows)))
            for s, p in [(6400, 1), (24576, 2)]
        ]
    )
    say("prepared")
    for m in rows:
        test(m)
    gd()
    win.close()
    wire.close()
dist.destroy_process_group()
buf = None
say("done")
