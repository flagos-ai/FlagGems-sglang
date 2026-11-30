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

import pytest
import torch

from tests._glm53_fp8_moe import (
    EXPERTS,
    FP8,
    GROUP,
    HIDDEN,
    INNER,
    TOP_K,
    musa_ops,
)

from ._glm53_fp8_moe import measure

ROWS = (1024, 4096, 16384, 32768, 65536)


def stock_reference():
    module = pytest.importorskip(
        "sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe"
    )
    runtime = pytest.importorskip("sglang.srt.runtime_context")
    assert hasattr(module, "_fused_moe_kernel_sequence")
    return module, runtime


@pytest.mark.fp8_eager_prefill_moe
@pytest.mark.parametrize("rows", ROWS)
@pytest.mark.parametrize(
    "compare_stock", [False, True], ids=["packed_only", "paired_stock"]
)
def test_perf_fp8_eager_prefill_moe(rows, compare_stock):
    make_workspace, op = musa_ops(
        "make_fp8_eager_prefill_moe_workspace", "fp8_eager_prefill_moe"
    )
    if compare_stock:
        native, runtime = stock_reference()
    device = torch.device("musa")
    workspace = make_workspace(device, rows)
    if workspace is None:
        pytest.skip("Requires FlagTree MP31 TME and FP8 downcast support")
    torch.manual_seed(136)
    up = torch.randn(
        (EXPERTS, HIDDEN, HIDDEN), dtype=torch.bfloat16, device=device
    ).to(FP8)
    down = torch.randn(
        (EXPERTS, HIDDEN, INNER), dtype=torch.bfloat16, device=device
    ).to(FP8)
    up_scale = (
        torch.rand((EXPERTS, HIDDEN // GROUP, HIDDEN // GROUP), device=device)
        .mul_(0.071)
        .add_(0.005)
    )
    down_scale = (
        torch.rand((EXPERTS, HIDDEN // GROUP, INNER // GROUP), device=device)
        .mul_(0.071)
        .add_(0.005)
    )
    hidden = torch.randn((rows, HIDDEN), dtype=torch.bfloat16, device=device)
    activation = hidden.to(FP8)
    hidden.mul_(0.0625)
    scale = torch.full((rows, HIDDEN // GROUP), 0.0625, device=device)
    offset = torch.randint(288, (rows, 1), dtype=torch.int32, device=device)
    slot = torch.arange(TOP_K, dtype=torch.int32, device=device)
    route = (offset + slot * 37) % 288
    ids = torch.where(route < EXPERTS, route, -1).contiguous()
    weights = torch.rand((rows, TOP_K), device=device).softmax(dim=-1)
    out = torch.empty_like(hidden)
    settings = dict(
        use_fp8_w8a8=True,
        use_int8_w8a8=False,
        use_int8_w8a16=False,
        use_int4_w4a16=False,
        per_channel_quant=False,
        block_shape=[GROUP, GROUP],
    )

    def stock():
        config, down_config, down_tma, up_tma, sorted_ids, experts, active = (
            native._prepare_fused_moe_run(hidden, up, down, ids, **settings)
        )
        return native._fused_moe_kernel_sequence(
            hidden,
            up,
            down,
            weights,
            ids,
            sorted_ids,
            experts,
            active,
            config,
            down_config,
            down_tma,
            up_tma,
            **settings,
            w1_scale=up_scale,
            w2_scale=down_scale,
            a1_q=activation,
            a1_scale=scale,
            a2_scale=None,
            b1=None,
            b2=None,
            w1_zp=None,
            w2_zp=None,
            activation="silu",
            is_gated=True,
            no_combine=False,
            inplace=False,
            apply_router_weight_on_input=False,
            routed_scaling_factor=2.5,
            gemm1_alpha=None,
            gemm1_limit=None,
            filter_expert=True,
            swiglu_limit=10.0,
        )

    def packed():
        return op(
            activation,
            up,
            down,
            scale,
            up_scale,
            down_scale,
            ids,
            weights,
            out,
            routed_scaling_factor=2.5,
            workspace=workspace,
        )

    packed()
    metadata = {
        "local_routes": int((ids >= 0).sum().item()),
        "padded_local_rows": int(workspace.post.item()),
        "workspace_bytes": workspace.allocated_bytes,
    }
    if not compare_stock:
        measure(rows, {"packed_tle": packed}, metadata=metadata)
        return

    execution = runtime._ConfigBag("exec")
    deterministic = runtime._ConfigBag("exec.deterministic")
    deterministic._set("enable_deterministic_inference", False)
    execution._set("deterministic", deterministic)
    context = runtime.get_context()
    before = context._config_bags
    context._config_bags = {"exec": execution}
    try:
        measure(
            rows,
            {"sglang_triton": stock, "packed_tle": packed},
            metadata=metadata,
        )
    finally:
        context._config_bags = before
