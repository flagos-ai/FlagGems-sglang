# FP8 EP16 benchmark on MP31

This standalone inference experiment compares native DeepEP HT with a graph-capable
FlagCX/TLE path. It leaves the dispatcher and the default runtime unchanged.

## Requirements

Use two isolated nodes with eight MP31 devices per node, eight matched RDMA
rails and a working Gloo/MCCL setup. Bind each local rank to its nearest rail.
The two lists must agree on peer connectivity. Set the site-specific socket
interfaces and GID indices before launch. The tested software stack used
MUSA 5.3 beta, PyTorch 2.9.1 with torch_musa, MUSA DeepEP 2.1 (legacy Buffer),
MATE via deep_gemm, safetensors, FlagTree with device and signaled node
`tle.remote`, and matching FlagCX host and device libraries. Make the
communication modules from this branch importable. Set `FLAGCX_LIB_PATH`
and `FLAGCX_BITCODE_PATH` to the shared library and matching direct ABI
bitcode. Use a new output directory for every run.

Supply an indexed, local safetensors checkpoint. The layer prefix precedes
`.mlp`. The router has 256 outputs and a correction bias. Each of 256 routed
experts and one shared expert has gate/up/down projections with E4M3 weights
and FP32 `weight_scale_inv` blocks of 128 by 128. Hidden width is 6144,
intermediate width is 2048. Routing takes the top eight corrected sigmoid
scores and normalizes the uncorrected selected scores to a sum of 2.5.
Inputs are synthetic BF16 rows seeded by rank. No weights or requests are included.

Run the same command on both hosts with NODE_RANK set to 0 and 1 respectively.
RAILS lists eight comma-separated HCA:port names in local device order.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export FLAGCX_USE_HETERO_COMM=1 FLAGCX_VMM_ENABLE=0 FLAGCX_MEM_ENABLE=1
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
torchrun --nnodes=2 --nproc-per-node=8 --node-rank="$NODE_RANK" \
  --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" \
  benchmark/musa_ep16_fp8/run.py --checkpoint "$CHECKPOINT" \
  --layer-prefix "$LAYER_PREFIX" --rails "$RAILS" --output "$OUTPUT"
```

## Measurement and validation

Each rank quantizes input once and reuses it for the shared expert. The
custom path sends one fixed frame of FP8 rows, scales, IDs and routing
weights to its paired peer. Local ranks compact their matches in source
order, run masked grouped GEMMs, and return BF16 contributions through
registered windows. Each node sums in rank order using FP32 before the
last cross-node exchange. Receivers check epoch, phase, neighbor and length.
A failed health check invalidates the run. Use an isolated process group
and terminate the job on error. The single-flight buffers and captured
addresses are specific to this test.

Modes ending in 0 run the shared expert serially. Modes ending in 1
launch it on a side stream and join before adding the outputs. Native
and custom use eager execution. Split captures local work around native
dynamic dispatch/combine and includes copies to the captured buffers.
Graph captures the whole custom MoE. Use the same router, expert layout
and input rows for all modes. For more than 320 rows per rank, chunked0 and chunked1
also capture the earlier 320-row loop for a paired comparison. Each
chunk uses its own expert counts and input extent. The wide path runs
one dispatch, one grouped expert pass and one combine per MoE layer.

Use `--rows 640 960 1280` to run all wide cases. The default is
`--rows 320 64 640`. Frames including the 32-byte header that fit in
2^20 64-bit words use a TLE vector store. Larger returns use the
FlagCX device ABI's signaled PUT with a scalar byte count. This needs
the `triton_void_flagcxDevNetPutS_RSigInc` adapter in the device bitcode.
Both paths use the same credit, identity and completion checks.

At 1,280 rows per rank the FP32 return payload is 30 MiB. Each endpoint
reserves two registered buffers of this size plus headers, and a 255.625 MiB
local exchange window. These figures exclude graph and expert workspaces.
Capacity is derived from the measured routes.
Do not replay against different requests without a new capacity check.

Rank zero writes per-rank timing arrays in `moe{rows}.json`. Each sample
averages eight executions of the same layer, including synchronization
at group end. Order alternates over 16 groups. Discard the first four,
take the maximum across ranks per group, then report median and maximum
in milliseconds. Setup, capture, out-of-band protocol health voting and
reference checks are outside timing. These are layer measurements.

Each group checks the last result against its own eager serial path.
The independent CPU reference dequantizes checkpoint blocks in FP64
and recomputes routes and both expert branches on four rows per rank.
Check the printed router agreement (64 samples per shape), relative L2,
maximum absolute error, and final `done` before using timing results.

## Full FP8 MoE from rank-local input on two S5000 nodes

The [EP16 benchmark](https://github.com/flagos-ai/FlagGems-sglang/tree/codex/musa-tle-flagcx-credit/benchmark/musa_ep16_fp8) now handles 640, 960 and 1,280 rows per rank in one expert pass. Each paired rail sends one dispatch frame and one FP32 return frame per layer. Large returns use the FlagCX signaled PUT adapter with a scalar byte count. This removes repeated expert packing, grouped GEMM launches and communication rounds while preserving FP32 subtotals.

Medians in ms per full layer on MUSA 5.3 beta with eight rails per node. The 320-row loop and the wide Graph both overlap the shared expert. The last column compares these two Graph variants. The fastest native DeepEP HT configuration here was serial eager.

| Rows/rank | Global rows | Native HT | Wide eager serial | Graph in 320-row chunks | Wide Graph serial | Wide Graph overlap | Reduction vs chunks |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 640 | 10,240 | 8.946 | 7.687 | 8.260 | 7.286 | 7.232 | 12.44% |
| 960 | 15,360 | 11.813 | 10.956 | 12.232 | 10.266 | 10.195 | 16.65% |
| 1,280 | 20,480 | 14.350 | 13.277 | 16.046 | 13.016 | 12.912 | 19.53% |

Use `--rows 640 960 1280`. The timing covers routing, input quantization, dispatch, real FP8 grouped expert computation, combine and the shared expert with synthetic BF16 inputs. Each group averages eight executions. We alternate arm order, discard four warm-up groups and report the median of the 12 slowest-rank group times. With overlap enabled, the wide Graph won all 12 paired groups at each size. Relative to native, the Graph comparison also includes capture and scheduling effects.

Wide and chunked outputs matched bitwise across ranks. All 192 sampled Top8 sets matched independent FP64 routing. Native / wide relative L2 errors were 0.041178 / 0.041148, 0.041283 / 0.041253 and 0.041062 / 0.041028 respectively. Maximum absolute errors were equal or lower for the wide path. At 1,280 rows, the two cross-host buffers total 60 MiB plus headers per rank and the local exchange window uses 255.625 MiB. This is a fixed-input, opt-in benchmark. Serving defaults are unchanged.
