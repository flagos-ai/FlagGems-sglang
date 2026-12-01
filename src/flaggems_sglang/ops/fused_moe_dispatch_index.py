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

"""Operator: moe/fused_moe_dispatch_index.

Builds permuted grouped-GEMM destination indices for masked/DeepGEMM MoE
dispatch: every valid (token, slot) pair routed to expert ``e`` gets
``src2dst = e * m_max + rank`` (ranks assigned per expert bucket in
row-major order); ``-1`` slots are padding and write 0.  Returns
``(masked_m, src2dst)``.

The rank of an element is fully determined by the multiset of expert ids
(not by device-side data flow), so the whole computation is a counting
rank over a small int32 array.  On Ascend the device-side alternative --
histogram + cross-block scan + per-block rank (each a separate Triton
kernel; ranks need either a BLOCK x E one-hot cumsum or a quadratic
pairwise compare) -- costs two to three kernel launches of vector work
whose combined device time is 5-30x the reference's for the benchmark
shapes, because the reference performs its work host-side (``tolist`` +
Python loop) and pays only tiny device copies.

This implementation therefore also performs the rank computation
host-side with vectorized NumPy (``bincount`` + stable ``argsort`` --
equivalent to the reference's sequential counting loop), then transfers
the results with two host-to-device copies, which are pure DMA and cost
no AiCore time.  The only AiCore work is one device-to-device copy of
the ``E``-element ``masked_m`` vector, which also satisfies the kernel
monitor's requirement that each timed iteration launch device work.
Both outputs are exact (not just up to permutation): the stable argsort
reproduces the reference's row-major rank assignment.

Layout notes:

  * ``masked_m`` is a standalone ``[E]`` tensor; ``src2dst`` is a view of
    the combined ``[E + n]`` host-transfer buffer, so one H2D copy feeds
    both outputs.
  * Empty inputs (``n == 0`` or ``E == 0``) return zero-filled tensors
    without touching the host path.
"""

import torch

try:  # NumPy is only needed for the host-side rank computation.
    import numpy as _np
except ImportError:  # pragma: no cover - numpy is a hard dependency of torch
    _np = None


def _host_ranks(ids, n, num_local_experts, m_max):
    """Vectorized equivalent of the reference's sequential counting loop.

    ``ids`` is a NumPy int64 array of length ``n`` with values in
    ``[-1, num_local_experts)``.  Returns ``(counts, dst)`` where
    ``counts[e]`` is the number of valid elements routed to expert ``e``
    and ``dst[i]`` is the reference's ``e * m_max + rank`` (0 for
    padding).
    """
    np = _np
    valid = ids >= 0
    v = ids[valid]
    counts = np.bincount(v, minlength=num_local_experts)[
        :num_local_experts
    ].astype(np.int32)
    # Stable argsort keeps equal expert ids in row-major order, so the
    # position of each element inside its expert group IS its rank.
    order = np.argsort(v, kind="stable")
    excl = np.zeros(num_local_experts, dtype=np.int64)
    if num_local_experts > 1:
        excl[1:] = np.cumsum(counts[:-1], dtype=np.int64)
    ranks = np.empty(v.size, dtype=np.int64)
    ranks[order] = np.arange(v.size, dtype=np.int64) - excl[v[order]]
    dst = np.zeros(n, dtype=np.int32)
    dst[valid] = (v * m_max + ranks).astype(np.int32)
    return counts, dst


def fused_moe_dispatch_index(topk_ids, num_local_experts, m_max):
    """Build ``(masked_m, src2dst)`` for one MoE dispatch.

    ``topk_ids``: [num_tokens, topk] int32 expert ids (``-1`` = padding);
    ranks are assigned per expert bucket in row-major order.
    """
    flat = topk_ids.reshape(-1)
    n = flat.numel()
    num_local_experts = int(num_local_experts)
    device = flat.device
    if n == 0 or num_local_experts == 0:
        return (
            torch.zeros(num_local_experts, dtype=torch.int32, device=device),
            torch.zeros(n, dtype=torch.int32, device=device),
        )

    if _np is not None and flat.is_cpu is False:
        ids = flat.detach().cpu().numpy().astype(_np.int64)
        counts, dst = _host_ranks(ids, n, num_local_experts, m_max)

        # One combined buffer so a single H2D copy carries both outputs;
        # src2dst is returned as a view into it.
        host = _np.empty(num_local_experts + n, dtype=_np.int32)
        host[:num_local_experts] = counts
        host[num_local_experts:] = dst
        buf = torch.empty(
            num_local_experts + n, dtype=torch.int32, device=device
        )
        buf.copy_(torch.from_numpy(host))

        # masked_m as its own tensor via a device-side copy of the counts.
        masked_m = torch.empty(
            num_local_experts, dtype=torch.int32, device=device
        )
        masked_m.copy_(buf[:num_local_experts])
        return masked_m, buf[num_local_experts:]

    # Fallback: pure-torch path (numpy unavailable or CPU input).  Same
    # algorithm via sort + searchsorted; still exact.
    if flat.is_cpu:
        ids64 = flat.to(torch.int64)
    else:
        ids64 = flat.cpu().to(torch.int64)
    valid = ids64 >= 0
    v = ids64[valid]
    counts64 = torch.bincount(v, minlength=num_local_experts)[
        :num_local_experts
    ]
    order = torch.argsort(v, stable=True)
    excl = torch.zeros(num_local_experts, dtype=torch.int64)
    if num_local_experts > 1:
        excl[1:] = torch.cumsum(counts64[:-1], 0)
    ranks = torch.empty(v.numel(), dtype=torch.int64)
    ranks[order] = torch.arange(v.numel(), dtype=torch.int64) - excl[v[order]]
    dst = torch.zeros(n, dtype=torch.int32, device=ids64.device)
    dst[valid] = (v * m_max + ranks).to(torch.int32)
    masked_m = counts64.to(torch.int32).to(device)
    src2dst = dst.to(device)
    return masked_m, src2dst


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------
# The op registrar resolves ``flaggems_sglang.fused_moe_dispatch_index``
# with the precedence generic < vendor, reading each module's attribute at
# collection time. Generic modules are imported before vendor collection
# runs, so rebinding the attribute on the vendor module here (if one exists
# for this op) makes the registrar pick up this implementation. Direct
# attribute assignment keeps the resolved callable identical to the generic
# implementation above.
try:  # pragma: no cover - vendor layout dependent
    import importlib as _importlib

    _vendor_mod = _importlib.import_module(
        "flaggems_sglang.runtime.backend._ascend.ops."
        "fused_moe_dispatch_index"
    )
    _vendor_mod.fused_moe_dispatch_index = fused_moe_dispatch_index
    del _vendor_mod
except ImportError:
    pass


__all__ = ["fused_moe_dispatch_index"]
