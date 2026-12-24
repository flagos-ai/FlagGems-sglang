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

"""Native SGLang collection workload for topk (biased sigmoid top-k routing)."""

import torch

OP_NAME = "topk"
DTYPES = [torch.float32]
IS_INPLACE = False

SHAPES = [
    (20, 256, 8, "bias"),
    (1, 256, 8, "none"),
    (64, 256, 8, "bias"),
    (512, 256, 8, "bias"),
]
MORE_SHAPES = [(2048, 256, 8, "bias")]


def native():
    try:
        from sglang.srt.layers.moe.topk import biased_topk_impl as op
    except (ImportError, AttributeError, OSError, RuntimeError):
        return None

    def run(hidden_states, gating_output, correction_bias, topk, renormalize):
        tw, tid = op(
            hidden_states, gating_output, correction_bias, topk, renormalize
        )
        return tw, tid, None

    return run


def build_case(shape, cur_dtype, device):
    num_tokens, num_experts, k, bias_pattern = shape
    g = torch.Generator(device=device).manual_seed(9)
    hidden_states = torch.randn(
        num_tokens, 2048, device=device, generator=g
    ).to(torch.bfloat16)
    gating_output = torch.randn(
        num_tokens, num_experts, device=device, generator=g
    )
    if bias_pattern == "bias":
        correction_bias = (
            torch.randn(num_experts, device=device, generator=g) * 0.1
        )
    else:
        correction_bias = None
    renormalize = False
    return hidden_states, gating_output, correction_bias, k, renormalize


def build_inputs(binding, dtype, device):
    shape = (
        binding["num_tokens"],
        binding["num_experts"],
        binding["k"],
        binding["bias_pattern"],
    )
    return build_case(shape, dtype, device), {}


def key_shape(binding):
    return [binding["num_tokens"], binding["num_experts"], binding["k"]]


def config(binding, dtype):
    return {
        "inputs": {
            "hidden_states": {
                "shape": [binding["num_tokens"], 2048],
                "dtype": "torch.bfloat16",
            },
            "gating_output": {
                "shape": [binding["num_tokens"], binding["num_experts"]],
                "dtype": str(dtype),
            },
            "correction_bias": {
                "shape": [binding["num_experts"]],
                "dtype": str(dtype),
            },
            "topk": {"scalar": binding["k"]},
            "renormalize": {"scalar": False},
        },
        "outputs": {
            "topk_weights": {
                "shape": [binding["num_tokens"], binding["k"]],
                "dtype": "torch.float32",
            },
            "topk_ids": {
                "shape": [binding["num_tokens"], binding["k"]],
                "dtype": "torch.int32",
            },
            "scores": {
                "shape": [binding["num_tokens"], binding["num_experts"]],
                "dtype": "torch.float32",
            },
        },
        "dims": dict(binding),
    }
