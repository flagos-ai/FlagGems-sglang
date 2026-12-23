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

"""Native SGLang collection workload for fused_moe_kernel_sequence."""

import torch

OP_NAME = "fused_moe_kernel_sequence"
DTYPES = [torch.bfloat16]
IS_INPLACE = False

# (num_tokens, hidden, inter, num_experts, topk)
SHAPES = [
    (1, 2048, 128, 256, 8),
    (8, 2048, 128, 256, 8),
    (20, 2048, 128, 256, 8),
    (64, 2048, 128, 256, 8),
]
MORE_SHAPES = [(512, 2048, 128, 256, 8)]


def native():
    try:
        from sglang.srt.layers.moe.fused_moe_triton.fused_moe import (
            _fused_moe_kernel_sequence as op,
        )
    except (ImportError, AttributeError, OSError, RuntimeError):
        return None

    def run(
        hidden_states,
        w1,
        w2,
        topk_weights,
        topk_ids,
        inplace=True,
    ):
        return op(
            hidden_states,
            w1,
            w2,
            topk_weights,
            topk_ids,
            inplace=inplace,
        )

    return run


def build_case(shape, cur_dtype, device):
    num_tokens, hidden, inter, num_experts, topk = shape
    g = torch.Generator(device=device).manual_seed(9)
    # Linear-default init scale keeps BF16 outputs O(1); raw randn weights
    # push outputs to ~3e4, where a single ULP is ~128 and element-level
    # tolerance loses meaning.
    x = torch.randn(num_tokens, hidden, device=device, generator=g).to(
        cur_dtype
    )
    w1 = (
        torch.randn(num_experts, 2 * inter, hidden, device=device, generator=g)
        * hidden**-0.5
    ).to(cur_dtype)
    w2 = (
        torch.randn(num_experts, hidden, inter, device=device, generator=g)
        * inter**-0.5
    ).to(cur_dtype)
    tw = torch.rand(num_tokens, topk, device=device, generator=g)
    # Float scores exercise the [0,1) -> expert-id folding path.
    ti = torch.rand(num_tokens, topk, device=device, generator=g)
    return x, w1, w2, tw, ti, {"inplace": False}


def build_inputs(binding, dtype, device):
    shape = (
        binding["num_tokens"],
        binding["hidden"],
        binding["inter"],
        binding["num_experts"],
        binding["topk"],
    )
    *args, kwargs = build_case(shape, dtype, device)
    return tuple(args), kwargs


def key_shape(binding):
    return [
        binding["num_tokens"],
        binding["hidden"],
        binding["inter"],
        binding["num_experts"],
        binding["topk"],
    ]


def config(binding, dtype):
    num_tokens, hidden, inter, num_experts, topk = (
        binding["num_tokens"],
        binding["hidden"],
        binding["inter"],
        binding["num_experts"],
        binding["topk"],
    )

    def tensor(shape, tensor_dtype=str(dtype)):
        return {"shape": shape, "dtype": tensor_dtype}

    return {
        "inputs": {
            "hidden_states": tensor([num_tokens, hidden]),
            "w1": tensor([num_experts, 2 * inter, hidden]),
            "w2": tensor([num_experts, hidden, inter]),
            "topk_weights": tensor([num_tokens, topk], "torch.float32"),
            "topk_ids": tensor([num_tokens, topk], "torch.float32"),
            "inplace": {"scalar": False},
        },
        "outputs": {"out": tensor([num_tokens, hidden])},
        "dims": dict(binding),
    }
