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

"""Two-node device Graph replay for the Triton packet exchange."""

import argparse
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
from flagcx_host import (
    HEADER_BYTES,
    PACKET_BYTES,
    RECEIVE_SENTINEL,
    SHORT_PACKET_BYTES,
    FlagCX,
    RegisteredPair,
)

ROOT = Path(__file__).resolve().parent
PACKET_LENGTHS = (PACKET_BYTES, HEADER_BYTES, SHORT_PACKET_BYTES)


def make_graphs(pair, stream, exchange, frame, status, rank, peer):
    graphs = {}
    with torch.musa.stream(stream):
        for label, action in exchange.items():
            frame.zero_()
            status.zero_()
            pair.prime_receive()
            stream.synchronize()
            dist.barrier()
            action()
            check_frame(pair, status, label, 0, rank, peer)

        for label, action in exchange.items():
            graph = torch.musa.MUSAGraph()
            with torch.musa.graph(graph, stream=stream):
                action()
            graphs[label] = graph
    return graphs


def check_frame(pair, status, label, frame, rank, peer):
    size = PACKET_LENGTHS[(frame + peer) % len(PACKET_LENGTHS)]
    base = frame * 17 + peer * 13
    expected = bytes((base + byte) % 211 for byte in range(size))
    expected += bytes([RECEIVE_SENTINEL]) * (PACKET_BYTES - size)
    actual = pair.read_receive()
    if actual != expected:
        offset = next(
            i for i, (a, b) in enumerate(zip(actual, expected)) if a != b
        )
        raise RuntimeError(
            f"{label}: rank {rank}, frame {frame}, byte {offset}, "
            f"expected {expected[offset]}, got {actual[offset]}"
        )
    if status.item() != 1:
        raise RuntimeError(f"{label}: no device issuer on rank {rank}")


def replay(pair, stream, graphs, frame, status, rank, peer):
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
                pair.prime_receive()
                stream.synchronize()
                dist.barrier()
                begin = torch.musa.Event(enable_timing=True)
                end = torch.musa.Event(enable_timing=True)
                begin.record(stream)
                graphs[label].replay()
                end.record(stream)
                check_frame(pair, status, label, value, rank, peer)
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
    parser.add_argument("--flagcx-library", default="libflagcx.so")
    parser.add_argument("--musa-library", default="libmusart.so")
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

    host = FlagCX(args.flagcx_library, args.musa_library)
    uid = host.unique_id(rank)
    dist.broadcast(torch.frombuffer(uid, dtype=torch.uint8), 0)
    comm = host.open_comm(world, rank, uid)

    stream = torch.musa.Stream()
    pair = RegisteredPair(host, comm, stream.musa_stream)
    device_comm, send, recv, payload = pair.device_views(
        torch.int8, torch.uint8
    )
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
            PACKET_BYTES,
            256,
            num_warps=4,
            extern_libs={"flagcx": str(bitcode.resolve())},
        )

    exchange = {"triton_credit": lambda: launch(args.bitcode)}
    if args.matched_bitcode is not None:
        exchange["triton_credit_sync_off"] = lambda: launch(
            args.matched_bitcode
        )
    graphs = make_graphs(pair, stream, exchange, frame, status, rank, peer)
    events = replay(pair, stream, graphs, frame, status, rank, peer)
    write_results(events, rank, world, args.output)

    graphs.clear()
    pair.close_views()
    dist.barrier()
    pair.free_buffers()
    dist.barrier()
    host.close_comm(comm)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
