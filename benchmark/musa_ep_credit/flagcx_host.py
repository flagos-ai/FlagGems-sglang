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

"""Host-only bindings for the FlagCX C API used by the packet benchmark."""

import ctypes as ct

PACKET_BYTES = 4096
HEADER_BYTES = 16
SHORT_PACKET_BYTES = 144
RECEIVE_SENTINEL = 0xDF
FLAGCX_MEM_CCL = 0
FLAGCX_WINDOW_ASYMMETRIC = 0
MUSA_DEVICE_TO_HOST = 2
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


class RegisteredPair:
    def __init__(self, flagcx, comm, stream):
        self.cx = flagcx.cx
        self.musa = flagcx.musa
        self.comm = comm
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
                PACKET_BYTES,
                FLAGCX_MEM_CCL,
            )
        # Both window registrations are collective and use the same order.
        for buffer, window, _ in buffers:
            _checked(
                self.cx.flagcxCommWindowRegister,
                comm,
                buffer,
                PACKET_BYTES,
                ct.byref(window),
                FLAGCX_WINDOW_ASYMMETRIC,
                FLAGCX_MEM_CCL,
            )
        for buffer, window, dev_mem in buffers:
            _checked(
                self.cx.flagcxDevMemCreate,
                comm,
                buffer,
                PACKET_BYTES,
                window,
                ct.byref(dev_mem),
            )
        self.host_receive = ct.create_string_buffer(PACKET_BYTES)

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

    def prime_receive(self):
        _checked(
            self.musa.musaMemsetAsync,
            self.receive,
            RECEIVE_SENTINEL,
            PACKET_BYTES,
            self.stream,
        )

    def read_receive(self):
        _checked(
            self.musa.musaMemcpyAsync,
            self.host_receive,
            self.receive,
            PACKET_BYTES,
            MUSA_DEVICE_TO_HOST,
            self.stream,
        )
        _checked(self.musa.musaStreamSynchronize, self.stream)
        return self.host_receive.raw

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
