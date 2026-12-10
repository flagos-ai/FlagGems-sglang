"""One FlagTree CTA, with the complete credit protocol in Triton."""

import triton
from triton import language as tl

from flagcx_abi import flagcx_effect, get_net, thread_idx_x


@triton.jit
def _registered_exchange(comm, send, recv, peer, size):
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
