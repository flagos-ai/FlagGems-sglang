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

"""Native SGLang collection workload for seqlens_expand."""

from typing import NamedTuple

import torch

OP_NAME = "seqlens_expand"
DTYPES = [torch.int32]
IS_INPLACE = False

MAX_Q = 8


class Case(NamedTuple):
    n: int
    max_q: int = MAX_Q


SHAPES = [Case(n) for n in (1, 8, 64, 512, 4096)]
MORE_SHAPES = [
    Case(8, max_q=8192),
    Case(64, max_q=1024),
    Case(64, max_q=128),
    Case(512, max_q=64),
    Case(8192),
    Case(3072),
    Case(769),
]


def native():
    """解析 sglang.kernels.ops.attention.pad.seqlens_expand_triton。"""
    try:
        from sglang.kernels.ops.attention import pad
    except (ImportError, AttributeError, OSError, RuntimeError):
        return None
    op = getattr(pad, "seqlens_expand_triton", None)
    return op if callable(op) else None


def grid():
    return [case._asdict() for case in (*SHAPES, *MORE_SHAPES)]


def build_case(shape, cur_dtype, device):
    n, max_q = Case(*shape)
    g = torch.Generator(device=device).manual_seed(0)
    extend_seq_lens = torch.randint(
        1, max_q + 1, (n,), dtype=torch.int32, device=device, generator=g
    )
    seq_lens = torch.randint(
        1, 8192, (n,), dtype=torch.int32, device=device, generator=g
    )
    return (
        extend_seq_lens,
        seq_lens,
        int(extend_seq_lens.sum()),
        int(extend_seq_lens.max()),
    )


def build_inputs(binding, dtype, device):
    return build_case(Case(**binding), dtype, device), {}


def key_shape(binding):
    n, max_q = Case(**binding)
    return [n] if max_q == MAX_Q else [n, max_q]


def config(binding, dtype):
    n, max_q = Case(**binding)
    return {
        "inputs": {
            "extend_seq_lens": {"shape": [n], "dtype": "torch.int32"},
            "seq_lens": {"shape": [n], "dtype": "torch.int32"},
            "total_len": {"note": "标量 int = sum(extend_seq_lens)，数据相关"},
            "max_q_len": {"note": "标量 int = max(extend_seq_lens)，数据相关"},
        },
        "outputs": {
            "out": {
                "shape": ["total_len"],
                "dtype": "torch.int32",
                "note": "按 qo 展开，长度 total_len 数据相关",
            },
        },
        "dims": {
            "n": n,
            "max_q": max_q,
            "note": "total_len/max_q_len 数据相关（seed=0）",
        },
    }
