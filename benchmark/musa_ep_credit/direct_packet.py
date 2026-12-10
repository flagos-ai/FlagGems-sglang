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

"""One FlagTree CTA, with the complete credit protocol in Triton."""

import triton
from triton import language as tl

from flaggems_sglang.communication.flagcx import _registered_exchange
from flaggems_sglang.communication.flagcx_abi import thread_idx_x


@triton.jit
def direct_packet(
    Comm,
    SendMem,
    ReceiveMem,
    Send,
    Frame,
    Status,
    Peer,
    Rank: tl.constexpr,
    Capacity: tl.constexpr,
    Threads: tl.constexpr,
):
    frame = tl.load(Frame)
    variant = (frame + Rank) % 3
    size = tl.where(variant == 0, Capacity, tl.where(variant == 1, 16, 144))
    lanes = tl.arange(0, Threads)
    for start in range(tl.cdiv(size, Threads)):
        byte = start * Threads + lanes
        payload = (frame * 17 + Rank * 13 + byte) % 211
        tl.store(Send + byte, payload.to(tl.uint8), byte < size)

    tl.debug_barrier()
    if thread_idx_x() == 0:
        generic = tl.pointer_type(tl.int8, address_space=0)
        comm = Comm.to(tl.uint64).to(generic)
        send = SendMem.to(tl.uint64).to(generic)
        recv = ReceiveMem.to(tl.uint64).to(generic)
        _registered_exchange(comm, send, recv, Peer, size)
        tl.store(Status, 1)
