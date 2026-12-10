# MUSA device-side packet credits

This S5000 MP31 benchmark uses one FlagTree Triton CTA to pack a packet,
grant credit, wait for the peer, put data into its registered window, signal
readiness, and drain before reusing the transmit window. The consuming stream
must finish the previous receive before granting the next credit. A packet
with just a header advances both generations. The caller reserves one FlagCX
context and two signal slots for each reciprocal pair.

FlagCX supplies its existing device API for registered-window put, signal,
wait, and drain. The protocol lives in [the Triton kernel](direct_packet.py).
The frozen FlagTree extern op requires a result. The
[adapter builder](build_device_abi.py) checks the ABI and emits five LLVM
functions, each forwarding one original void call and returning an unused
placeholder. FlagTree inlines the calls. The candidate uses Python/Triton and
a CPU-only C++ window-registration bridge.

## Two-node result

Two S5000 nodes, 16 ranks, one reciprocal cross-node peer per rank, shared
communicator and registered windows. The four variants ran in interleaved
order. All ranks passed eager and 96 changing-input Graph replays per path.
Checks covered 16 B header-only packets, 144 B packets, 4 KiB packets, and
untouched receive-buffer tails. Timings surround one Graph replay on the
device. Each frame takes the longest rank time, with 12 warm-up frames removed.

| Path | Proxy completion sync | P50 (µs) | P95 (µs) |
| --- | --- | ---: | ---: |
| FlagCX paired helper, three launches | Off | 289.28 | 353.88 |
| Device-code reference, one launch | Off | 293.66 | 335.80 |
| Triton credit, one launch | Default (on) | 313.24 | 346.68 |
| Triton credit, one launch | Off | 294.02 | 322.52 |

With matched settings, the two single-launch paths differed by 0.36 µs in
marginal P50. The within-frame median was −7.02 µs for Triton minus the
reference and Triton finished earlier in 46 of 84 frames. This packet
benchmark supports keeping the protocol in the Triton kernel. Expert-layer and
serving latency remain unmeasured for this candidate. The four recorded paths
are in [paired-results.json](paired-results.json). The paired helper reference
is [FlagCX #782](https://github.com/flagos-ai/FlagCX/pull/782).

## Compile and replay the Triton candidate

Use FlagTree Triton 3.6.0 with its MP31 backend, the matching MUSA SDK,
torch-musa, and compatible FlagCX MP31 headers, runtime and device bitcode. These are the
SHA-256 digests from the two-node run.

| Artifact | SHA-256 |
| --- | --- |
| FlagCX runtime | `67b7a36e999b959554d864b45d0c7e8b3453d3a798439c333a971673f3b3849e` |
| FlagCX device bitcode, default | `59e44fc78b672290b4c7343e0bbe0652a687b2ac922ea3ca54a54a5ab70e3543` |
| FlagCX device bitcode, matched | `fe75f109e6cb83113bccead010cd4a751fdd0b48ac9e066923f984cca4a37398` |

From this directory, point `FLAGCX_ROOT` at the matching SDK with its
`include/` and `lib/` directories. The builder uses the MUSA LLVM tools in
`/usr/local/musa/bin`, configurable with `MUSA_LLVM_BIN`. The matched
bitcode was built from the same FlagCX source using its
`bindings/ir/musa` make target on `mp_31` with
`ADAPTOR_FLAG='-DUSE_MUSA_ADAPTOR -DFLAGCX_COMM_TRAITS_DEFAULT -DFLAGCX_MUSA_PROXY_COMPLETION_SYNC=0'`.

```bash
python build_device_abi.py "$FLAGCX_DEVICE_BC" \
  --sha256 59e44fc78b672290b4c7343e0bbe0652a687b2ac922ea3ca54a54a5ab70e3543
python compile_direct.py
musa_home=${MUSA_HOME:-/usr/local/musa}
c++ -std=c++17 -O2 -shared -fPIC pair_host.cc -o libpair_host.so \
  -I"$FLAGCX_ROOT/include" -I"$musa_home/include" \
  -L"$FLAGCX_ROOT/lib" -L"$musa_home/lib" -lflagcx -lmusart
export LD_LIBRARY_PATH="$FLAGCX_ROOT/lib:$musa_home/lib:${LD_LIBRARY_PATH:-}"
export FLAGCX_USE_HETERO_COMM=1
```

On two isolated eight-GPU nodes with working FlagCX RDMA, set the interface
variables `FLAGCX_SOCKET_IFNAME`, `GLOO_SOCKET_IFNAME`, and
`MCCL_SOCKET_IFNAME` for your network. Set `MASTER_ADDR` to the first node,
`MASTER_PORT` to a free port and `NODE_RANK` to 0 or 1. Run the command on
both nodes with the same bitcode and prerequisites.

```bash
python -m torch.distributed.run --nnodes=2 --nproc-per-node=8 \
  --max-restarts=0 --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" \
  --node-rank="$NODE_RANK" replay.py
```

To time both Triton variants in the same replay, build the matched adapters
in a separate directory using the matched digest. Add
`--matched-bitcode /path/to/matched/flagcx-direct-abi.bc` after `replay.py`.
The replay checks every frame and writes rank-max samples on rank zero. The
archived four-way run used an equivalent window and Graph lifecycle with its
original communicator setup and separate native controls.
