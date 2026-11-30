<!--
 Copyright 2026 FlagOS Contributors

 Licensed under the Apache License, Version 2.0 (the "License");
 you may not use this file except in compliance with the License.
 You may obtain a copy of the License at

     http://www.apache.org/licenses/LICENSE-2.0

 Unless required by applicable law or agreed to in writing, software
 distributed under the License is distributed on an "AS IS" BASIS,
 WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 See the License for the specific language governing permissions and
 limitations under the License.
-->

# GLM-5.3 Flash FP8 MoE on MTT S5000

| FlagGems-sglang entry point | Execution contract |
| --- | --- |
| `make_fp8_eager_prefill_moe_workspace`, `fp8_eager_prefill_moe` | Rank-local expert layer for eager prefill. Accepts any positive forward row count within the caller's workspace and the signed 32-bit element-offset bound, including odd and partial chunks. |
| `fp8_prefill_moe_plan`, `run_fp8_prefill_moe_plan` | Capture-safe Gate/Up and Down projection plans for the existing graph buckets at 256, 512, 768, 1,024, 1,536, 2,048, 3,072 and 4,096 rows. Create the plan and workspace before capture. Keep them alive and give concurrent execution slots separate scratch. |
| `moe_topk_from_sigmoid_scores` | Takes contiguous FP32 sigmoid scores and one FP32 correction bias for 288 experts. Selects eight using the biased scores, with lower expert ID first on ties. Normalizes the original sigmoid weights and returns FP32 weights and int32 IDs. |
| `masked_swiglu_fp8` | Fuses SwiGLU and group-128 FP8 quantization over the live rows in each expert. Returns E4M3FN values and MN-major FP32 scales. Only live rows have defined output. |

The projections use 36 experts per rank, top-8 routing, hidden size 4,096,
expert intermediate size 2,048 and FP32 scales over 128-element groups.
Expert IDs are local indices in `[0, 36)`, with negative IDs for remote
routes. The eager API takes prequantized activations, row- or column-major
activation scales, expert weights, routing weights and a caller-owned BF16
output. The eager call reads the padded route count once to size its grids.
Use the projection plans for captured execution. The framework owns dispatch,
graph lifecycle, shared experts and communication.

## Implementation

- Count and pack rank-local routes in expert order. The eager layer packs
  activations and scales on the device and carries an inverse route map for
  the final gather. The largest temporary buffers are sized once for the row
  budget and shared by successive layers on the same stream.
- Keep two TME staging buffers for FP8 activation and weight tiles. The
  persistent Gate/Up and Down projections use K=128 SQMMA partials with
  FP32 group scales, and output widths of 128 and 64 per tile respectively.
- Combine the clamped SwiGLU and the second FP8 quantization in one pass over
  the expert-major rows. Down applies the FP32 route weight before the per-route
  BF16 cast. Combine visits the eight routes in their original order,
  accumulating in FP32 and applying the routed scale before the final BF16 cast.
- The captured projections refresh device routing metadata on every replay.
  Down plans at 1,024 rows and above can quantize and pack the BF16
  activation together before SQMMA. Decode's masked SwiGLU quantizer directly
  writes the scale layout its caller consumes.

## Microbenchmarks

Archived qualification used one MTT S5000 with MUSA 4.3.8 and FlagTree
r3473/v153. The Gate/Up comparison uses the same input, quantization scales,
weights and local routes on both arms. The SGLang Triton baseline uses
M64/N128/K128 with two pipeline stages. The timed interval is the projection
with routing metadata prepared and, on the TLE arm, activations already packed.

| Input rows | Padded local rows | SGLang Triton P50 | TLE K128 P50 | Speedup | Bitwise-matching BF16 elements |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4,160 | 4,864 | 16.313 ms | 1.205 ms | 13.53× | 17,018,880 |
| 24,576 | 25,088 | 70.426 ms | 5.077 ms | 13.87× | 92,188,672 |

The same Gate/Up fixtures gave 0.487 ms and 1.724 ms on the binary
grouped-GEMM implementation, with 3,172 and 17,228 BF16 values differing
from SGLang Triton respectively. The K128 schedule was selected for
bitwise agreement with the Triton reference. Separate full-layer parity
runs covered 17,039,360 and 100,663,296 BF16 elements with zero mismatches.

| Measurement | 4,160 input rows | 24,576 input rows |
| --- | ---: | ---: |
| Complete rank-local eager layer, P50 / P95 | 2.437 / 2.511 ms | 9.417 / 9.846 ms |

These are 24 device-event samples per shape from a separate packed-layer
fixture at 5,248 and 27,264 padded rows. The interval includes route
metadata and packing, Gate/Up, SwiGLU/quantization, Down and combine.
The fixed 4,096-row Graph fixture had 4,077 valid local routes. Its
projection replay P50 was 1.226 ms for Gate/Up and 0.864 ms for Down
including quantization and packing, based on 27 device-event samples.

The extracted patch was also measured on a single S5000 per benchmark,
with MUSA 4.3.5 and FlagTree r3473/v153. Each comparison uses the same
synthetic inputs on both arms and reports 24 Graph replays per arm.
The PyTorch baselines compose the equivalent operations, including
bias/select/renormalize for routing and scale layout conversion for SwiGLU.

| Workload | PyTorch P50 / P95 | Fused P50 / P95 | P50 speedup |
| --- | ---: | ---: | ---: |
| Router, 1 row | 0.168 / 0.174 ms | 0.134 / 0.142 ms | 1.26× |
| Router, 40 rows | 0.174 / 0.188 ms | 0.132 / 0.137 ms | 1.32× |
| Router, 4,096 rows | 0.551 / 0.561 ms | 0.306 / 0.319 ms | 1.80× |
| Masked SwiGLU FP8, 36 × 64 × 2,048 | 0.424 / 0.439 ms | 0.151 / 0.164 ms | 2.80× |
| Masked SwiGLU FP8, 36 × 320 × 2,048 | 2.018 / 2.038 ms | 0.248 / 0.256 ms | 8.15× |

All expert slots are active in the SwiGLU timings. The operator tests
exercise mixed live counts. In the separate 4,096-row Graph projection
benchmark with roughly half the routes local, Gate/Up replay was
2.526 / 2.635 ms and Down with quantization and packing was
1.555 / 1.615 ms (P50 / P95).

## Reproduce

Use a MUSA environment with TorchMUSA and an MP31 FlagTree build exposing
`tme_issue_warp` and `fp8_downcast_burst4`. Run from the repository root
with one visible S5000 on its local NUMA node.

```sh
pytest -q tests/test_fp8_eager_prefill_moe.py tests/test_fp8_prefill_moe_plan.py \
  tests/test_moe_topk_from_sigmoid_scores.py tests/test_masked_swiglu_fp8.py --quick
pytest -q -s benchmark/test_fp8_prefill_moe_plan.py \
  benchmark/test_moe_topk_from_sigmoid_scores.py benchmark/test_masked_swiglu_fp8.py
pytest -q -s benchmark/test_fp8_eager_prefill_moe.py
```

The eager benchmark uses the SGLang v0.5.23 Triton runner from the
qualification environment as the reference and times the full rank-local
call using seeded synthetic inputs. The Graph benchmarks use seeded
fixtures with separately captured arms, four warmups and 24 alternating
device-event samples. The operator tests cover odd rows, empty local
routes, noncontiguous activation scales, expert 0, changed routing during
Graph replay, and the BF16 and FP32 SwiGLU quantization contracts.
