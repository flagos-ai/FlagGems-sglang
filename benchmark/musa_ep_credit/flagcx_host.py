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

"""Host-only validation utilities for the credit packet benchmark."""

import ctypes as ct

from flaggems_sglang.communication.flagcx import (
    DevicePointer,
    FlagCX,
    RegisteredWindow,
    _checked,
)

PACKET_BYTES = 4096
HEADER_BYTES = 16
SHORT_PACKET_BYTES = 144
RECEIVE_SENTINEL = 0xDF
MUSA_DEVICE_TO_HOST = 2

__all__ = [
    "FlagCX",
    "DevicePointer",
    "RegisteredPair",
    "HEADER_BYTES",
    "PACKET_BYTES",
    "SHORT_PACKET_BYTES",
    "RECEIVE_SENTINEL",
]


class RegisteredPair(RegisteredWindow):
    def __init__(self, flagcx, comm, stream):
        super().__init__(flagcx, comm, stream, PACKET_BYTES)
        self.host_receive = ct.create_string_buffer(PACKET_BYTES)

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
