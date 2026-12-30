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

"""PyTorch reference for in-place KPool decode write plans."""

from typing import Optional

import torch


def _trunc_div(values, divisor):
    # Ascend torch.div(..., rounding_mode="trunc") can round large integers.
    # Widen before abs so INT32_MIN has a representable magnitude.
    wide = values.to(torch.int64)
    return wide.sign() * (wide.abs() // divisor)


def reference(
    write_start: torch.Tensor,
    req_pool_indices: torch.Tensor,
    real_page_table: torch.Tensor,
    req_out0: torch.Tensor,
    write_start_out0: torch.Tensor,
    tail_logical_start_out0: torch.Tensor,
    write_loc_out0: torch.Tensor,
    req_out1: torch.Tensor,
    write_start_out1: torch.Tensor,
    tail_logical_start_out1: torch.Tensor,
    write_loc_out1: torch.Tensor,
    req_out2: torch.Tensor,
    write_start_out2: torch.Tensor,
    tail_logical_start_out2: torch.Tensor,
    write_loc_out2: torch.Tensor,
    req_out3: Optional[torch.Tensor] = None,
    write_start_out3: Optional[torch.Tensor] = None,
    tail_logical_start_out3: Optional[torch.Tensor] = None,
    write_loc_out3: Optional[torch.Tensor] = None,
    *,
    pool_size: int,
    slots_per_page: int,
) -> None:
    bs = write_start.shape[0]
    if bs == 0:
        return
    has_fourth = req_out3 is not None
    assert has_fourth == (
        write_start_out3 is not None
        and tail_logical_start_out3 is not None
        and write_loc_out3 is not None
    ), "fourth decode plan outputs must be all set or all None"

    # Device kernels load both inputs before writing an aliased output.
    # The CPU path preserves the original sequential copy order.
    on_cpu = write_start.device.type == "cpu"
    ws = write_start.to(dtype=torch.int32, copy=not on_cpu)
    if not on_cpu:
        req_pool_indices = req_pool_indices.clone()
    base_pool = _trunc_div(ws, pool_size)
    tail_logical_start = (base_pool * pool_size).to(torch.int32)
    pool_page_group = _trunc_div(base_pool, slots_per_page)
    rows = torch.arange(bs, dtype=torch.int64, device=write_start.device)
    packed_page = real_page_table[rows, pool_page_group].to(torch.int64)
    # Match the signed remainder of the device kernel for negative starts.
    if on_cpu:
        slot = base_pool % slots_per_page
    else:
        slot = base_pool - pool_page_group * slots_per_page
    write_loc = packed_page * slots_per_page + slot

    plans = [
        (req_out0, write_start_out0, tail_logical_start_out0, write_loc_out0),
        (req_out1, write_start_out1, tail_logical_start_out1, write_loc_out1),
        (req_out2, write_start_out2, tail_logical_start_out2, write_loc_out2),
    ]
    if has_fourth:
        plans.append(
            (
                req_out3,
                write_start_out3,
                tail_logical_start_out3,
                write_loc_out3,
            )
        )
    for req_o, ws_o, tail_o, loc_o in plans:
        req_o.copy_(req_pool_indices)
        ws_o.copy_(ws)
        tail_o.copy_(tail_logical_start)
        loc_o.copy_(write_loc)
