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

"""PyTorch correctness reference for gated LayerNorm and RMSNorm."""

import torch


def reference(
    x: torch.Tensor,
    g: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    activation: str = "swish",
    eps: float = 1e-5,
    residual: torch.Tensor = None,
    out_dtype: torch.dtype = None,
    residual_dtype: torch.dtype = None,
    is_rms_norm: bool = False,
):
    """Return ``(y, mean, rstd, residual_out)`` with upstream alias semantics.

    Normalization, the affine transform, and gating use FP32 intermediates.
    A residual's dtype takes precedence over ``residual_dtype``. Without an
    explicit ``out_dtype``, ``y`` overwrites ``x``; when no residual buffer is
    needed, the fourth result aliases that same (possibly overwritten) ``x``.
    """
    rows, width = x.shape
    if residual is not None:
        assert residual.shape == (rows, width)
        residual_dtype = residual.dtype
    if weight is not None:
        assert weight.shape == (width,)
    if bias is not None:
        assert bias.shape == (width,)
    if width > 65536 // x.element_size():
        raise RuntimeError(
            "This layer norm doesn't support feature dim >= 64KB."
        )

    xf = x.float()
    if residual is not None:
        xf = xf + residual.float()
    if residual is not None or (
        residual_dtype is not None and residual_dtype != x.dtype
    ):
        residual_out = torch.empty_like(x, dtype=residual_dtype)
        residual_out.copy_(xf)
    else:
        residual_out = x

    mean = None if is_rms_norm else xf.mean(dim=-1)
    centered = xf if mean is None else xf - mean[:, None]
    variance = centered.square().mean(dim=-1)
    rstd = torch.rsqrt(variance + eps)
    yf = centered * rstd[:, None]
    if weight is not None:
        yf = yf * weight.float()
    if bias is not None:
        yf = yf + bias.float()

    gf = g.float()
    if activation in ("swish", "silu"):
        yf = yf * gf * torch.sigmoid(gf)
    elif activation == "sigmoid":
        yf = yf * torch.sigmoid(gf)

    y = x if out_dtype is None else torch.empty_like(x, dtype=out_dtype)
    y.copy_(yf)
    return y, mean, rstd, residual_out


__all__ = ["reference"]
