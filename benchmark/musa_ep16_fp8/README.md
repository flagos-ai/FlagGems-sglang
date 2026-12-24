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
and input rows for all modes. At 640 rows the custom path processes
two 320-row chunks. Capacity is derived from the measured routes.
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

## Example validation

One two-node run with the configuration above gave these medians in ms
per MoE layer. The native baseline uses the fastest native variant here
(serial eager). The custom Graph columns include both transport and graph
effects. Side-stream overlap did not consistently improve the median.

| Rows per rank | Native | Custom eager serial | Custom Graph serial | Custom Graph overlap |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 4.384 | 4.837 | 2.771 | 2.655 |
| 320 | 6.376 | 5.516 | 4.670 | 4.702 |
| 640 | 9.071 | 9.134 | 8.247 | 8.370 |

The FP64 reference matched all 192 sampled expert sets. At 320 rows
per rank, native and custom relative L2 errors were 0.041262 and
0.041246. The maximum absolute error was 0.199434 for both.
The serial and side-stream variants reproduced their respective eager
outputs on each checked group. This fixed-input experiment does not
qualify arbitrary request shapes, capacity changes or serving behavior.
