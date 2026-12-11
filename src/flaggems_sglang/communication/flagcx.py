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

"""Registered peer exchange using the existing FlagCX device API."""

import ctypes as ct
import os

import torch
import torch.distributed as dist
import triton
import triton.experimental.tle.language as tle
import triton.language as tl

from .flagcx_abi import flagcx_effect, get_net, thread_idx_x

__all__ = ["PairedExchange"]

FLAGCX_MEM_CCL = 0
FLAGCX_WINDOW_ASYMMETRIC = 0
_DEVICE_TO_DEVICE = 3
_HEADER_BYTES = 16
FLAGCX_UNIQUE_ID_BYTES = 256

PTR = ct.c_void_p
PTR_OUT = ct.POINTER(PTR)
INT = ct.c_int
SIZE = ct.c_size_t


class DevCommRequirements(ct.Structure):
    # Frozen prefix in flagcx_device_api.h. Pass its size to the C API.
    _fields_ = [
        ("intra_multicast", ct.c_bool),
        ("barrier_count", INT),
        ("intra_barrier_count", INT),
        ("inter_barrier_count", INT),
        ("intra_ll_a2a_block_count", INT),
        ("intra_ll_a2a_slot_count", INT),
        ("inter_force_enable", ct.c_bool),
        ("inter_context_count", INT),
        ("inter_signal_count", INT),
        ("inter_counter_count", INT),
        ("intra_scratch_bytes", SIZE),
    ]


def _load_library(path, functions):
    library = ct.CDLL(path)
    for name, argtypes in functions.items():
        function = getattr(library, name)
        function.restype = INT
        function.argtypes = argtypes
    return library


def _checked(function, *args):
    status = function(*args)
    if status:
        raise RuntimeError(f"{function.__name__} failed with status {status}")


class DevicePointer:
    def __init__(self, pointer, dtype):
        if not pointer.value:
            raise RuntimeError("FlagCX returned an empty device view")
        self._address = pointer.value
        self.dtype = dtype

    def data_ptr(self):
        return self._address


class FlagCX:
    def __init__(self, flagcx_library, musa_library):
        self.cx = _load_library(
            flagcx_library,
            {
                "flagcxGetUniqueId": [PTR],
                "flagcxCommInitRank": [PTR_OUT, INT, PTR, INT],
                "flagcxCommDestroy": [PTR],
                "flagcxDevCommCreateSized": [
                    PTR,
                    ct.POINTER(DevCommRequirements),
                    SIZE,
                    PTR_OUT,
                ],
                "flagcxDevCommDestroy": [PTR, PTR],
                "flagcxDevCommGetDevicePtr": [PTR, PTR_OUT],
                "flagcxDevCommFreeDevicePtr": [PTR],
                "flagcxMemAlloc": [PTR_OUT, SIZE, INT],
                "flagcxMemFree": [PTR, INT],
                "flagcxCommWindowRegister": [
                    PTR,
                    PTR,
                    SIZE,
                    PTR_OUT,
                    INT,
                    INT,
                ],
                "flagcxCommWindowDeregister": [PTR, PTR, INT],
                "flagcxDevMemCreate": [PTR, PTR, SIZE, PTR, PTR_OUT],
                "flagcxDevMemDestroy": [PTR, PTR],
                "flagcxDevMemGetDevicePtr": [PTR, PTR_OUT],
                "flagcxDevMemFreeDevicePtr": [PTR],
            },
        )
        self.musa = _load_library(
            musa_library,
            {
                "musaMemsetAsync": [PTR, INT, SIZE, PTR],
                "musaMemcpyAsync": [PTR, PTR, SIZE, INT, PTR],
                "musaStreamSynchronize": [PTR],
            },
        )

    def unique_id(self, rank):
        uid = (ct.c_ubyte * FLAGCX_UNIQUE_ID_BYTES)()
        if rank == 0:
            _checked(self.cx.flagcxGetUniqueId, uid)
        return uid

    def open_comm(self, world, rank, uid):
        comm = PTR()
        _checked(self.cx.flagcxCommInitRank, ct.byref(comm), world, uid, rank)
        return comm

    def close_comm(self, comm):
        _checked(self.cx.flagcxCommDestroy, comm)


class RegisteredWindow:
    def __init__(self, flagcx, comm, stream, capacity):
        self.cx = flagcx.cx
        self.musa = flagcx.musa
        self.comm = comm
        self.capacity = capacity
        self.stream = PTR(stream)
        self.dev_comm = PTR()
        requirements = DevCommRequirements(
            inter_force_enable=True,
            inter_context_count=1,
            inter_signal_count=2,
        )
        _checked(
            self.cx.flagcxDevCommCreateSized,
            comm,
            ct.byref(requirements),
            ct.sizeof(requirements),
            ct.byref(self.dev_comm),
        )
        self.send, self.receive = PTR(), PTR()
        self.send_window, self.receive_window = PTR(), PTR()
        self.send_mem, self.receive_mem = PTR(), PTR()
        buffers = (
            (self.send, self.send_window, self.send_mem),
            (self.receive, self.receive_window, self.receive_mem),
        )
        for buffer, _, _ in buffers:
            _checked(
                self.cx.flagcxMemAlloc,
                ct.byref(buffer),
                self.capacity,
                FLAGCX_MEM_CCL,
            )
        # Both window registrations are collective and use the same order.
        for buffer, window, _ in buffers:
            _checked(
                self.cx.flagcxCommWindowRegister,
                comm,
                buffer,
                self.capacity,
                ct.byref(window),
                FLAGCX_WINDOW_ASYMMETRIC,
                FLAGCX_MEM_CCL,
            )
        for buffer, window, dev_mem in buffers:
            _checked(
                self.cx.flagcxDevMemCreate,
                comm,
                buffer,
                self.capacity,
                window,
                ct.byref(dev_mem),
            )

    def device_views(self, handle_dtype, payload_dtype):
        comm, send, recv = PTR(), PTR(), PTR()
        _checked(
            self.cx.flagcxDevCommGetDevicePtr, self.dev_comm, ct.byref(comm)
        )
        _checked(
            self.cx.flagcxDevMemGetDevicePtr, self.send_mem, ct.byref(send)
        )
        _checked(
            self.cx.flagcxDevMemGetDevicePtr, self.receive_mem, ct.byref(recv)
        )
        return (
            DevicePointer(comm, handle_dtype),
            DevicePointer(send, handle_dtype),
            DevicePointer(recv, handle_dtype),
            DevicePointer(self.send, payload_dtype),
        )

    def close_views(self):
        _checked(self.musa.musaStreamSynchronize, self.stream)
        for dev_mem in (self.send_mem, self.receive_mem):
            _checked(self.cx.flagcxDevMemFreeDevicePtr, dev_mem)
        _checked(self.cx.flagcxDevCommFreeDevicePtr, self.dev_comm)
        for dev_mem in (self.send_mem, self.receive_mem):
            _checked(self.cx.flagcxDevMemDestroy, self.comm, dev_mem)
        for window in (self.send_window, self.receive_window):
            _checked(
                self.cx.flagcxCommWindowDeregister,
                self.comm,
                window,
                FLAGCX_MEM_CCL,
            )

    def free_buffers(self):
        # Call only after all ranks have closed their views and registrations.
        for buffer in (self.send, self.receive):
            _checked(self.cx.flagcxMemFree, buffer, FLAGCX_MEM_CCL)
        _checked(self.cx.flagcxDevCommDestroy, self.comm, self.dev_comm)


@triton.jit
def _registered_exchange(
    comm, send, recv, peer, size, SendBuf=None, BLOCK: tl.constexpr = 0
):
    # The same stream owns these registered windows and their sequence numbers.
    # Its previous receive consumer has completed before it grants this credit.
    context: tl.constexpr = 0
    credit: tl.constexpr = 0
    ready: tl.constexpr = 1
    world: tl.constexpr = 2
    thread: tl.constexpr = 0
    acquire: tl.constexpr = 2
    signal_bits: tl.constexpr = 64

    net = get_net(comm, context)
    one = tl.full((), 1, tl.uint64)
    offset = tl.full((), 0, tl.uint64)
    flagcx_effect("flagcxDevNetIncreaseSignalShadow", (net, credit, one))
    flagcx_effect(
        "flagcxDevNetSignalSigIncS", (net, comm, world, peer, thread, credit)
    )
    flagcx_effect("flagcxDevNetIncreaseSignalShadow", (net, ready, one))
    flagcx_effect(
        "flagcxDevNetWaitSignalMeetShadowS",
        (net, thread, credit, signal_bits, acquire),
    )
    # Even a header-only frame sends data and advances readiness exactly once.
    if BLOCK:
        destination = tle.remote(
            (recv.to(tl.uint64), comm.to(tl.uint64)),
            space="node",
            shard_id=peer,
            dtype=tl.int64,
            coopkind="thread",
            signal_slot=ready,
            local_mem=send.to(tl.uint64),
        )
        # The host passes a positive word count bounded by the registered capacity.
        tl.assume(size > 0)
        tl.assume(size <= BLOCK)
        cols = tl.arange(0, BLOCK)
        active = cols < size
        tl.store(destination + cols, tl.load(SendBuf + cols, active), active)
    else:
        flagcx_effect(
            "flagcxDevNetPutS_RSigInc",
            (
                net,
                comm,
                world,
                peer,
                recv,
                offset,
                send,
                offset,
                size.to(tl.uint64),
                thread,
                ready,
            ),
        )
    flagcx_effect(
        "flagcxDevNetWaitSignalMeetShadowS",
        (net, thread, ready, signal_bits, acquire),
    )
    # The send window can be reused only after its outstanding put drains.
    flagcx_effect("flagcxDevNetFlushS", (net, thread, acquire))


@triton.jit(do_not_specialize=["peer", "byte_count"])
def _exchange(Comm, SendMem, ReceiveMem, peer, byte_count):
    if thread_idx_x() == 0:
        generic = tl.pointer_type(tl.int8, address_space=0)
        _registered_exchange(
            Comm.to(tl.uint64).to(generic),
            SendMem.to(tl.uint64).to(generic),
            ReceiveMem.to(tl.uint64).to(generic),
            peer,
            byte_count,
        )


@triton.jit(do_not_specialize=["peer", "word_count"])
def _exchange_remote(
    Comm, SendMem, ReceiveMem, SendBuf, peer, word_count, BLOCK: tl.constexpr
):
    if thread_idx_x() == 0:
        generic = tl.pointer_type(tl.int8, address_space=0)
        _registered_exchange(
            Comm.to(tl.uint64).to(generic),
            SendMem.to(tl.uint64).to(generic),
            ReceiveMem.to(tl.uint64).to(generic),
            peer,
            word_count,
            SendBuf,
            BLOCK,
        )


class PairedExchange:
    """One reciprocal peer on a dedicated communicator and one MUSA stream.

    All ranks construct and close the exchange collectively. Every call sends
    a header, including for an empty payload. The caller supplies the expected
    peer byte count and must enter the same sequence on both peers.
    """

    def __init__(
        self,
        cpu_group,
        peer,
        payload_capacity,
        device,
        bitcode,
        flagcx_library="libflagcx.so",
        musa_library="libmusart.so",
    ):
        if payload_capacity < 0:
            raise ValueError("negative FlagCX payload capacity")
        self.capacity = payload_capacity
        self.device = device
        self.cpu_group = cpu_group
        self.stream = torch.musa.current_stream(device)
        self.extern_libs = {"flagcx": str(bitcode)}
        self.api = FlagCX(flagcx_library, musa_library)
        rank = dist.get_rank(cpu_group)
        if peer == rank or not 0 <= peer < dist.get_world_size(cpu_group):
            raise ValueError(
                "FlagCX exchange requires a distinct reciprocal peer"
            )
        pair_rank = int(rank > peer)
        self.peer = 1 - pair_rank
        uid = self.api.unique_id(pair_rank)
        uid_tensor = torch.frombuffer(uid, dtype=torch.uint8)
        global_peer = dist.get_global_rank(cpu_group, peer)
        # Each reciprocal pair shares one unique ID and owns its own signal slots.
        if pair_rank == 0:
            dist.send(uid_tensor, dst=global_peer, group=cpu_group, tag=1031)
        else:
            dist.recv(uid_tensor, src=global_peer, group=cpu_group, tag=1031)
        self.comm = self.api.open_comm(2, pair_rank, uid)
        self.window = RegisteredWindow(
            self.api,
            self.comm,
            self.stream.musa_stream,
            _HEADER_BYTES + payload_capacity,
        )
        views = self.window.device_views(torch.int8, torch.int64)
        self.views = views[:3]
        self.send_buffer = views[3]
        self.use_tle_remote = (
            os.environ.get("SGLANG_FL_MUSA_FLAGCX_TLE_REMOTE") == "1"
        )
        self.words = min(
            triton.next_power_of_2(self.window.capacity // 8), 1 << 20
        )
        _checked(
            self.api.musa.musaMemsetAsync,
            self.window.send,
            0,
            _HEADER_BYTES,
            self.window.stream,
        )

    def exchange(self, send, receive):
        if (
            send.device != self.device
            or receive.device != self.device
            or not send.is_contiguous()
            or not receive.is_contiguous()
            or torch.musa.current_stream(self.device).musa_stream
            != self.stream.musa_stream
        ):
            raise ValueError(
                "FlagCX exchange requires contiguous tensors on its owning stream"
            )
        tx = send.numel() * send.element_size()
        rx = receive.numel() * receive.element_size()
        if max(tx, rx) > self.capacity:
            raise ValueError("FlagCX packet exceeds registered capacity")
        if tx:
            _checked(
                self.api.musa.musaMemcpyAsync,
                self.window.send.value + _HEADER_BYTES,
                send.data_ptr(),
                tx,
                _DEVICE_TO_DEVICE,
                self.window.stream,
            )
        count = _HEADER_BYTES + tx
        if self.use_tle_remote and count % 8 == 0 and count <= self.words * 8:
            _exchange_remote[(1,)](
                *self.views,
                self.send_buffer,
                self.peer,
                count // 8,
                self.words,
                num_warps=4,
                extern_libs=self.extern_libs,
            )
        else:
            _exchange[(1,)](
                *self.views,
                self.peer,
                count,
                num_warps=4,
                extern_libs=self.extern_libs,
            )
        if rx:
            _checked(
                self.api.musa.musaMemcpyAsync,
                receive.data_ptr(),
                self.window.receive.value + _HEADER_BYTES,
                rx,
                _DEVICE_TO_DEVICE,
                self.window.stream,
            )

    def close(self):
        self.stream.synchronize()
        dist.barrier(group=self.cpu_group)
        self.window.close_views()
        dist.barrier(group=self.cpu_group)
        self.window.free_buffers()
        dist.barrier(group=self.cpu_group)
        self.api.close_comm(self.comm)
