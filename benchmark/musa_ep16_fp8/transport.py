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

"""Bounded, single-stream registered frames for the EP16 benchmark."""

import ctypes as ct
import os
import threading

import torch
import torch.distributed as d
import triton
import triton.experimental.tle.language as tle
import triton.language as tl

from flaggems_sglang.communication.flagcx import (
    PTR,
    DevCommRequirements,
    DevicePointer,
    FlagCX,
    RegisteredWindow,
    _checked,
)
from flaggems_sglang.communication.flagcx_abi import (
    _scalar_extern,
    flagcx_effect,
    get_net,
    thread_idx_x,
)


def gd():
    torch.musa.synchronize()
    d.barrier()


@tl.core.extern
def _read64(net, slot, _semantic=None):
    return _scalar_extern(
        "flagcxDevNetReadSignalS", (net, slot, 64, 2), tl.uint64, _semantic
    )


@triton.jit
def get_signal(Comm, Out, SLOT: tl.constexpr):
    if thread_idx_x() == 0:
        comm = Comm.to(tl.uint64).to(tl.pointer_type(tl.int8, address_space=0))
        net = get_net(comm, 0)
        tl.store(Out, _read64(net, SLOT).to(tl.int64))


@triton.jit
def after_confirmed_receive_drain(Comm):
    if thread_idx_x() == 0:
        c = Comm.to(tl.uint64).to(tl.pointer_type(tl.int8, address_space=0))
        flagcx_effect("flagcxDevNetFlushS", (get_net(c, 0), 0, 2))


@triton.jit
def frame_write(
    P,
    Src,
    Ok,
    Epoch,
    phase: tl.constexpr,
    rank: tl.constexpr,
    N: tl.constexpr,
    B: tl.constexpr,
):
    pid = tl.program_id(0)
    if tl.load(Ok) > 0:
        q = Src.to(tl.pointer_type(tl.int64))
        if pid == 0:
            tl.store(q, tl.load(Epoch))
            tl.store(q + 1, phase)
            tl.store(q + 2, rank)
            tl.store(q + 3, N * 8)
        ix = pid * B + tl.arange(0, B)
        tl.store(q + 4 + ix, tl.load(P + ix, ix < N, 0), ix < N)


@triton.jit
def safe_take(Src, Out, Ok, N: tl.constexpr, B: tl.constexpr):
    ix = tl.program_id(0) * B + tl.arange(0, B)
    if tl.load(Ok) > 0:
        tl.store(Out + ix, tl.load(Src + 4 + ix, ix < N, 0), ix < N)
    else:
        tl.store(Out + ix, tl.full((B,), 0, tl.int64), ix < N)


@triton.jit(do_not_specialize=["target"])
def _start(C, OK, EPOCH, SEEN, target, limit: tl.constexpr):
    if thread_idx_x() == 0:
        if tl.load(OK) > 0:
            ep = tl.load(EPOCH) + 1
            tl.store(EPOCH, ep)
            comm = C.to(tl.uint64).to(tl.pointer_type(tl.int8, address_space=0))
            net = get_net(comm, 0)
            # The local consumer has completed the preceding take on this same stream.
            flagcx_effect("flagcxDevNetSignalSigIncS", (net, comm, 2, target, 0, 0))
            v = _read64(net, 0).to(tl.int64)
            it = 0
            while (v < ep) & (it < limit):
                v = _read64(net, 0).to(tl.int64)
                it += 1
            tl.store(SEEN, v)
            if v != ep:
                tl.store(OK, -1)


@triton.jit(do_not_specialize=["target"])
def _put_and_acquire(
    C,
    S,
    D,
    SRC,
    RECV,
    OK,
    EPOCH,
    SEEN,
    target,
    expected_rank: tl.constexpr,
    phase: tl.constexpr,
    N: tl.constexpr,
    B: tl.constexpr,
    limit: tl.constexpr,
):
    if thread_idx_x() == 0:
        if tl.load(OK) > 0:
            ep = tl.load(EPOCH)
            ptr = tl.pointer_type(tl.int8, address_space=0)
            comm = C.to(tl.uint64).to(ptr)
            net = get_net(comm, 0)
            if B > 1048576:
                # A full FP32 return can exceed the maximum TLE vector.
                # Use the same registered, signaled PUT with a scalar byte count.
                zero = tl.full((), 0, tl.uint64)
                size = tl.full((), (N + 4) * 8, tl.uint64)
                flagcx_effect(
                    "flagcxDevNetPutS_RSigInc",
                    (
                        net,
                        comm,
                        2,
                        target,
                        D.to(tl.uint64).to(ptr),
                        zero,
                        S.to(tl.uint64).to(ptr),
                        zero,
                        size,
                        0,
                        1,
                    ),
                )
            else:
                dst = tle.remote(
                    (D.to(tl.uint64), C.to(tl.uint64)),
                    space="node",
                    shard_id=target,
                    dtype=tl.int64,
                    coopkind="thread",
                    signal_slot=1,
                    local_mem=S.to(tl.uint64),
                )
                # SRC: only the verified registered source pointer; previous launch finished every CTA.
                a = tl.arange(0, B)
                tl.store(dst + a, tl.load(SRC + a, mask=a < N + 4), mask=a < N + 4)
            v = _read64(net, 1).to(tl.int64)
            it = 0
            while (v < ep) & (it < limit):
                v = _read64(net, 1).to(tl.int64)
                it += 1
            tl.store(SEEN + 1, v)
            if v != ep:
                tl.store(OK, -2)
            else:
                hdr = RECV.to(tl.pointer_type(tl.int64))
                if (
                    (tl.load(hdr, volatile=True) != ep)
                    | (tl.load(hdr + 1, volatile=True) != phase)
                    | (tl.load(hdr + 2, volatile=True) != expected_rank)
                    | (tl.load(hdr + 3, volatile=True) != N * 8)
                ):
                    tl.store(OK, -3)


class PairedWire:
    def __init__(self, rank, L, limit, dev):
        self.rank = rank
        self.L = L
        self.node = rank // L
        self.r = 1 - self.node
        self.peer = (1 - self.node) * L + (rank % L)
        self.dev = dev
        self.api = api = FlagCX(os.environ["FLAGCX_LIB_PATH"], "libmusart.so")
        uid = api.unique_id(self.node)
        t = torch.frombuffer(uid, dtype=torch.uint8)
        if self.node == 0:
            d.send(t, dst=self.peer, tag=829)
        else:
            d.recv(t, src=self.peer, tag=829)
        self.comm = api.open_comm(2, self.node, uid)
        self.capacity = triton.cdiv(limit + 32, 8) * 8
        self.window = RegisteredWindow(
            api, self.comm, torch.musa.current_stream().musa_stream, self.capacity
        )
        self.c, self.s, self.d, self.sp = self.window.device_views(
            torch.int8, torch.int64
        )
        self.ext = {"flagcx": os.environ["FLAGCX_BITCODE_PATH"]}
        self.sig = torch.empty((1,), device=dev, dtype=torch.int64)
        self.epoch = 0
        self.used = False
        self.ok(self.read(0) == 0 and self.read(1) == 0, "initial signal slots")

    def ok(self, w, label):
        z = torch.tensor(int(w), dtype=torch.int32)
        d.all_reduce(z, op=d.ReduceOp.MIN)
        if int(z) != 1:
            raise RuntimeError(f"HT validation {label} at rank {self.rank}")

    def read(self, slot):
        get_signal[(1,)](self.c, self.sig, slot, num_warps=4, extern_libs=self.ext)
        return int(self.sig.item())

    def close(self):
        if self.used:
            raise RuntimeError("cannot release in-flight registered frame")
        torch.musa.synchronize()
        d.barrier()
        self.window.close_views()
        d.barrier()
        self.window.free_buffers()
        self.api.close_comm(self.comm)


class FastWire(PairedWire):
    def __init__(self, rank, L, limit, dev, bound=262144):
        super().__init__(rank, L, limit, dev)
        self.okflag = torch.ones(1, dtype=torch.int32, device=dev)
        self.dev_epoch = torch.zeros(1, dtype=torch.int64, device=dev)
        self.seen = torch.zeros(2, dtype=torch.int64, device=dev)
        self.bound = bound
        self.rp = DevicePointer(self.window.receive, torch.int64)

    def prepare(self, cases):
        # Compile every shape while the device-local Ok gate is 0: do not publish any net operation.
        self.okflag.zero_()
        for n, phase in cases:
            self.exchange(torch.zeros(n, device=self.dev, dtype=torch.uint8), phase)
        torch.musa.synchronize()
        d.barrier()
        self.okflag.fill_(1)
        torch.musa.synchronize()
        d.barrier()

    def assert_healthy(self):
        torch.musa.synchronize()
        status = int(self.okflag.item())
        z = torch.tensor(int(status == 1))
        d.all_reduce(z, op=d.ReduceOp.MIN)
        if z.item() != 1:
            raise RuntimeError(
                f"wire protocol rejected: rank {self.rank} local {status} epoch/slots={self.dev_epoch.item()}/{self.seen.cpu().tolist()}"
            )

    def close(self):
        self.assert_healthy()
        d.barrier()
        after_confirmed_receive_drain[(1,)](self.c, num_warps=4, extern_libs=self.ext)
        super().close()


class FusedWire(FastWire):
    def __init__(self, rank, L, limit, dev, bound=262144):
        super().__init__(rank, L, limit, dev, bound)
        self._bind_stream = None
        self._bind_thread = None

    def exchange(self, payload, phase):
        if (
            payload.device != torch.device(self.dev)
            or payload.dtype != torch.uint8
            or payload.ndim != 1
            or not payload.is_contiguous()
        ):
            raise ValueError("expected local flat contiguous uint8")
        n = payload.numel()
        if n < 8 or n % 8 or n + 32 > self.capacity or phase not in (1, 2):
            raise ValueError("invalid fixed registered packet or phase")
        tid = threading.get_ident()
        sid = int(torch.musa.current_stream(device=self.dev).musa_stream)
        if self._bind_stream is None:
            self._bind_stream, self._bind_thread = sid, tid
        if (sid, tid) != (self._bind_stream, self._bind_thread):
            raise RuntimeError(
                "one bounded lane belongs to one submitting thread and stream"
            )
        q = payload.view(torch.int64)
        N = n // 8
        ret = torch.empty_like(q)
        _start[(1,)](
            self.c,
            self.okflag,
            self.dev_epoch,
            self.seen,
            self.r,
            self.bound,
            num_warps=4,
            extern_libs=self.ext,
        )
        frame_write[(triton.cdiv(N, 128),)](
            q,
            self.sp,
            self.okflag,
            self.dev_epoch,
            phase,
            self.rank,
            N,
            128,
            num_warps=4,
        )
        _put_and_acquire[(1,)](
            self.c,
            self.s,
            self.d,
            self.sp,
            self.rp,
            self.okflag,
            self.dev_epoch,
            self.seen,
            self.r,
            self.peer,
            phase,
            N,
            triton.next_power_of_2(N + 4),
            self.bound,
            num_warps=4,
            extern_libs=self.ext,
        )
        safe_take[(triton.cdiv(N, 128),)](
            self.rp, ret, self.okflag, N, 128, num_warps=4
        )
        return ret.view(torch.uint8)


@triton.jit
def base_table(Mem, Comm, Ptrs):
    peer = tl.program_id(0)
    m = tle.remote(
        (Mem.to(tl.uint64), Comm.to(tl.uint64)),
        shard_id=peer,
        space="device",
        offset=0,
        dtype=tl.int8,
    )
    tl.store(Ptrs + peer, m.to(tl.uint64))


class IntraTeam:
    def __init__(self, L, local, node, dev, size):
        self.L, self.local, self.node, self.dev, self.size = L, local, node, dev, size
        cfg = os.environ["FLAGCX_LIB_PATH"]
        api = self.api = FlagCX(cfg, "libmusart.so")
        uid = None
        for n in range(2):
            u = api.unique_id(0 if node == n and local == 0 else 1)
            d.broadcast(torch.frombuffer(u, dtype=torch.uint8), src=n * L)
            if n == node:
                uid = u
        comm = self.comm = api.open_comm(L, local, uid)
        self.dc = PTR()
        pc = PTR()
        req = DevCommRequirements()
        _checked(
            api.cx.flagcxDevCommCreateSized,
            comm,
            ct.byref(req),
            ct.sizeof(req),
            ct.byref(self.dc),
        )
        _checked(api.cx.flagcxDevCommGetDevicePtr, self.dc, ct.byref(pc))
        self.raw, self.win, self.dm, pm = PTR(), PTR(), PTR(), PTR()
        _checked(api.cx.flagcxMemAlloc, ct.byref(self.raw), size, 0)
        _checked(
            api.cx.flagcxCommWindowRegister,
            comm,
            self.raw,
            size,
            ct.byref(self.win),
            0,
            0,
        )
        _checked(
            api.cx.flagcxDevMemCreate, comm, self.raw, size, self.win, ct.byref(self.dm)
        )
        _checked(api.cx.flagcxDevMemGetDevicePtr, self.dm, ct.byref(pm))
        self.ptrs = torch.empty(L, dtype=torch.int64, device=dev)
        base_table[(L,)](
            DevicePointer(pm, torch.int8),
            DevicePointer(pc, torch.int8),
            self.ptrs,
            extern_libs={"flagcx": os.environ["FLAGCX_BITCODE_PATH"]},
            num_warps=4,
        )
        ok = torch.tensor(int(self.ptrs.ne(0).all().item()))
        d.all_reduce(ok, op=d.ReduceOp.MIN)
        if ok.item() != 1:
            raise RuntimeError("intra mapped view missing")

    def close(self):
        gd()
        c = self.api
        _checked(c.cx.flagcxDevMemFreeDevicePtr, self.dm)
        _checked(c.cx.flagcxDevCommFreeDevicePtr, self.dc)
        _checked(c.cx.flagcxDevMemDestroy, self.comm, self.dm)
        _checked(c.cx.flagcxCommWindowDeregister, self.comm, self.win, 0)
        d.barrier()
        _checked(c.cx.flagcxMemFree, self.raw, 0)
        _checked(c.cx.flagcxDevCommDestroy, self.comm, self.dc)
        c.close_comm(self.comm)
