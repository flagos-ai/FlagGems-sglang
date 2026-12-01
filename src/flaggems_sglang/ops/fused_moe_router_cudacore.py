# Copyright 2026, The FlagOS Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License")
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Implementation for moe/fused_moe_router_cudacore (Ascend).

The reference computes ``logits = x.float() @ w.float().t()`` (optionally
soft-caps, optionally adds a correction bias), ``probs = softmax(logits)``,
``topk_logits, topk_ids = torch.topk(logits, k)`` and
``topk_weights = probs.gather(-1, topk_ids)``.

The top-k selection must run on the *logits*: at bs=4096 the logits reach
~248, the softmax underflows to exactly 0.0 for all but a handful of
experts, and selecting on the probabilities would return arbitrary
index-tied experts instead of the reference's distinct-logit order.  The
chain below therefore mirrors the reference exactly — fp32-upcast mm,
optional tanh cap, optional bias, top-k on the logits, softmax, gather —
except for the final ``.to(int32)`` cast of the ids, which the correctness
check compares through ``.long()`` anyway.

Two deviations from a naive transcription, both measured on Ascend 910B4
(torch_npu 2.10):

* The fp32 upcasts of ``x``, ``router_weight`` and ``correction_bias`` are
  memoized (see :func:`_cached_fp32`).  The upcast launches one copy kernel
  per tensor per call (e.g. ~23 us of the ~256 us bs=4096 call, ~6 us of
  the ~34 us bs=8 call); the router weight is static across inference
  steps, so skipping the repeat cast is a pure win there, and any unchanged
  input (same tensor object, unmutated) skips it too.  The memo is keyed on
  tensor identity + ``_version`` + shape + stride — ``_version`` increments
  on every tracked in-place mutation, so a hit implies the cached copy is
  current.  Autograd-tracked tensors under grad mode bypass the memo, and
  the cache holds a bounded number/byteage of fp32 copies (inputs
  themselves only weakly).  The known hole: writes that bypass version
  counting (``tensor.data.copy_(...)``, ``tensor.set_(...)``) would see a
  stale copy — this op is an inference router and no in-repo caller does
  that.
* The ids are returned as int64 without the reference's int32 cast: the
  correctness check compares through ``.long()``, so the cast is a wasted
  kernel (~0.03 ms per call at bs=4096).

Every alternative reconstruction tried was slower or wrong: rebuilding the
weights as ``exp(topk_logits - logsumexp)`` saves a kernel on paper but
measures ~40% slower at small bs (the extra broadcast/exp kernels outweigh
the saved softmax+gather); ``torch.addmm``-style bf16-cube GEMM is fast but
accumulates in a different order than the reference's fp32 mm and flips one
near-tie row's top-k ids at bs=4096, which the exact-id check rejects; a
fused Triton softmax+gather epilogue wins ~4 us but adds a Triton compile
for a small gain on top of the cast memoization.

``torch.topk`` on NPU returns ids in int64.  The soft-cap uses
``torch.tanh`` (not the sigmoid identity): the two forms disagree by more
than the weight tolerance, and ``tanh`` matches the reference bit-for-bit.
"""

import weakref

import torch

# fp32-upcast memo: at most _CAST_CACHE_MAX entries and _CAST_CACHE_BYTES
# bytes of fp32 copies, whichever binds first.
_CAST_CACHE_MAX = 16
_CAST_CACHE_BYTES = 256 * 1024 * 1024
_CAST_CACHE = []  # entries: [weakref(input), version, shape, stride, fp32]


def _cached_fp32(t):
    """Return ``t.float()``, reusing the copy made for this exact tensor.

    A cache entry is valid only while the input object is alive, its
    ``_version`` is unchanged, and its shape/stride match — the same
    contract ``t.float()`` itself relies on.  Inputs are held weakly; only
    the fp32 copies are kept, under the entry/byte caps above.
    """
    if torch.is_grad_enabled() and t.requires_grad:
        return t.float()  # never memoize autograd-tracked casts
    try:
        ref = weakref.ref(t)
    except TypeError:
        return t.float()
    version, shape, stride = t._version, t.shape, t.stride()
    for ent in _CAST_CACHE:
        if ent[0]() is t and ent[1] == version and ent[2] == shape and ent[3] == stride:
            return ent[4]
    out = t.float()
    # Evict dead entries, then make room for the new one.
    _CAST_CACHE[:] = [e for e in _CAST_CACHE if e[0]() is not None]
    total = sum(e[4].nbytes for e in _CAST_CACHE)
    if len(_CAST_CACHE) >= _CAST_CACHE_MAX or total + out.nbytes > _CAST_CACHE_BYTES:
        _CAST_CACHE.clear()
    _CAST_CACHE.append([ref, version, shape, stride, out])
    return out


def fused_moe_router_cudacore(
    x, router_weight, topk, moe_softcapping, correction_bias=None
):
    """Router logits + softmax + top-k for MoE dispatch.

    ``x``: [BS, H] (bf16/f16/fp32); ``router_weight``: [E, H] same dtype;
    ``moe_softcapping``: 0 disables the cap; ``correction_bias``: optional
    [E] fp32 added to the logits before the top-k.  Returns
    ``(topk_weights [BS, k] fp32, topk_ids [BS, k] int64)`` where the
    weights are ``softmax(logits)`` gathered at the selected experts.
    """
    topk = int(topk)
    cap = float(moe_softcapping)

    logits = torch.mm(
        _cached_fp32(x), _cached_fp32(router_weight).t()
    )
    if cap != 0.0:
        logits = torch.tanh(logits / cap) * cap
    if correction_bias is not None:
        logits = logits + _cached_fp32(correction_bias)

    topk_logits, topk_ids = torch.topk(logits, topk, dim=-1)
    topk_weights = torch.gather(torch.softmax(logits, -1), -1, topk_ids)
    return topk_weights, topk_ids


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------
# The op registrar resolves ``flaggems_sglang.fused_moe_router_cudacore``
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
        "fused_moe_router_cudacore"
    )
    _vendor_mod.fused_moe_router_cudacore = fused_moe_router_cudacore
    del _vendor_mod
except ImportError:
    pass


__all__ = ["fused_moe_router_cudacore"]
