"""Two-node device Graph replay for the Triton packet exchange."""

import argparse
import ctypes as ct
import json
import math
import os
import socket
from datetime import timedelta
from pathlib import Path
from statistics import median

import torch
import torch.distributed as dist
import torch_musa  # noqa: F401

from direct_packet import direct_packet


ROOT = Path(__file__).resolve().parent
PTR = ct.c_void_p
REF = ct.POINTER(PTR)
INT = ct.c_int
EXPORTS = [
    ("uniqueIdSize", ct.c_size_t, []),
    ("makeUniqueId", INT, [PTR]),
    ("openComm", INT, [INT, INT, PTR, REF]),
    ("closeComm", INT, [PTR]),
    ("openPair", INT, [PTR, PTR, INT, INT, REF]),
    ("getDeviceViews", INT, [PTR, REF, REF, REF, REF]),
    ("primeReceive", INT, [PTR]),
    ("checkReceive", INT, [PTR, INT]),
    ("freeDeviceViews", INT, [PTR]),
    ("closePair", INT, [PTR]),
    ("freePair", INT, [PTR]),
]


class DevicePointer:
    def __init__(self, address, dtype):
        if not address.value:
            raise RuntimeError("FlagCX returned an empty device view")
        self.address = address.value
        self.dtype = dtype

    def data_ptr(self):
        return self.address


def load_host_library(path):
    host = ct.CDLL(str(path.resolve()))
    for name, result, args in EXPORTS:
        function = getattr(host, name)
        function.restype = result
        function.argtypes = args
    return host


def checked(status, name, rank):
    if status:
        raise RuntimeError(f"{name} failed on rank {rank}: status {status}")


def make_graphs(host, pair, stream, exchange, frame, status, rank):
    graphs = {}
    with torch.musa.stream(stream):
        for label, action in exchange.items():
            frame.zero_()
            status.zero_()
            checked(host.primeReceive(pair), "primeReceive", rank)
            stream.synchronize()
            dist.barrier()
            action()
            check_frame(host, pair, status, label, 0, rank)

        for label, action in exchange.items():
            graph = torch.musa.MUSAGraph()
            with torch.musa.graph(graph, stream=stream):
                action()
            graphs[label] = graph
    return graphs


def check_frame(host, pair, status, label, frame, rank):
    checked(host.checkReceive(pair, frame), f"{label}/frame {frame}", rank)
    if status.item() != 1:
        raise RuntimeError(f"{label}: no device issuer on rank {rank}")


def replay(host, pair, stream, graphs, frame, status, rank):
    events = {label: [] for label in graphs}
    labels = list(graphs)
    with torch.musa.stream(stream):
        for value in range(1, 97):
            start = (value - 1) % len(labels)
            order = labels[start:] + labels[:start]
            if (value - 1) // len(labels) % 2:
                order.reverse()
            for label in order:
                frame.fill_(value)
                status.zero_()
                checked(host.primeReceive(pair), "primeReceive", rank)
                stream.synchronize()
                dist.barrier()
                begin = torch.musa.Event(enable_timing=True)
                end = torch.musa.Event(enable_timing=True)
                begin.record(stream)
                graphs[label].replay()
                end.record(stream)
                check_frame(host, pair, status, label, value, rank)
                if value > 12:
                    events[label].append(begin.elapsed_time(end) * 1000)
    return events


def write_results(events, rank, world, output):
    by_rank = [None] * world
    dist.all_gather_object(by_rank, events)
    if rank == 0:
        results = {}
        for label in events:
            samples = [
                max(row) for row in zip(*(entry[label] for entry in by_rank))
            ]
            results[label] = {
                "p50_us": median(samples),
                "p95_us": sorted(samples)[math.ceil(len(samples) * 0.95) - 1],
                "us": samples,
            }
        output.write_text(json.dumps(results, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--host-library", type=Path, default=ROOT / "libpair_host.so"
    )
    parser.add_argument(
        "--bitcode", type=Path, default=ROOT / "flagcx-direct-abi.bc"
    )
    parser.add_argument("--matched-bitcode", type=Path)
    parser.add_argument(
        "--output", type=Path, default=Path("credit-replay.json")
    )
    args = parser.parse_args()

    torch.musa.set_device(int(os.environ["LOCAL_RANK"]))
    torch.set_num_threads(1)
    dist.init_process_group("gloo", timeout=timedelta(seconds=60))
    rank, world = dist.get_rank(), dist.get_world_size()
    if world != 16:
        raise RuntimeError("This replay expects two eight-rank nodes")
    peer = rank ^ 8
    hosts = [None] * world
    dist.all_gather_object(hosts, socket.gethostname())
    if len(set(hosts)) != 2 or any(
        hosts[i] == hosts[i ^ 8] for i in range(world)
    ):
        raise RuntimeError("Each rank must be paired with the other node")

    host = load_host_library(args.host_library)
    unique_id = torch.empty(host.uniqueIdSize(), dtype=torch.uint8)
    id_buffer = PTR(unique_id.data_ptr())
    if rank == 0:
        checked(host.makeUniqueId(id_buffer), "makeUniqueId", rank)
    dist.broadcast(unique_id, 0)
    comm = PTR()
    checked(
        host.openComm(world, rank, id_buffer, ct.byref(comm)), "openComm", rank
    )

    stream = torch.musa.Stream()
    pair = PTR()
    checked(
        host.openPair(comm, PTR(stream.musa_stream), rank, peer, ct.byref(pair)),
        "openPair",
        rank,
    )
    views = [PTR() for _ in range(4)]
    checked(
        host.getDeviceViews(pair, *(ct.byref(view) for view in views)),
        "getDeviceViews",
        rank,
    )
    device_comm, send, recv = (
        DevicePointer(view, torch.int8) for view in views[:3]
    )
    payload = DevicePointer(views[3], torch.uint8)
    with torch.musa.stream(stream):
        frame = torch.zeros((), dtype=torch.int32, device="musa")
        status = torch.zeros_like(frame)

    def launch(bitcode):
        direct_packet[(1,)](
            device_comm,
            send,
            recv,
            payload,
            frame,
            status,
            peer,
            rank,
            4096,
            256,
            num_warps=4,
            extern_libs={"flagcx": str(bitcode.resolve())},
        )

    exchange = {"triton_credit": lambda: launch(args.bitcode)}
    if args.matched_bitcode is not None:
        exchange["triton_credit_sync_off"] = lambda: launch(
            args.matched_bitcode
        )
    graphs = make_graphs(host, pair, stream, exchange, frame, status, rank)
    events = replay(host, pair, stream, graphs, frame, status, rank)
    write_results(events, rank, world, args.output)

    graphs.clear()
    checked(host.freeDeviceViews(pair), "freeDeviceViews", rank)
    checked(host.closePair(pair), "closePair", rank)
    dist.barrier()
    checked(host.freePair(pair), "freePair", rank)
    dist.barrier()
    checked(host.closeComm(comm), "closeComm", rank)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
