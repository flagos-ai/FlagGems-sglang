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

"""Backend-agnostic tensor casts used by tests, benchmarks and baselines.

The fp8/fp4 workloads used to build their inputs with
``.cpu().to(dtype).npu()``.  That exists for one reason: on Ascend,
``aclnnInplaceCopy`` has no ``float8_e4m3fn`` kernel, so a narrowing cast to
fp8 cannot run on device and the tensor must be cast on the host and moved
back as raw bytes.  Hard-coding it into every workload made the code
NPU-only -- ``Tensor.npu()`` does not exist on CUDA or CPU hosts.

These helpers keep the Ascend workaround (its results are unchanged) and use
the plain on-device cast everywhere else.  They key off the tensor's device
type, so they are importable on hosts without torch_npu.
"""

import torch

_NPU = "npu"


def is_npu(device) -> bool:
    """True when ``device`` is an Ascend NPU (by type, never by vendor)."""
    return torch.device(device).type == _NPU


def narrow_cast(t, dtype):
    """Cast ``t`` to ``dtype``, working around missing device-side casts.

    Ascend has no ``float32 -> float8_*`` (or ``bf16 -> float8_*``)
    ``aclnnInplaceCopy`` kernel, so narrow float casts there run on the host
    and the raw bytes move back through a ``uint8`` view.  Every other
    device takes the direct cast.  A CPU tensor is simply cast.
    """
    if is_npu(t.device):
        out = t.cpu().to(dtype)
        if dtype.is_floating_point and out.element_size() == 1:
            return out.view(torch.uint8).to(t.device).view(dtype)
        return out.to(t.device)
    return t.to(dtype)


def widen_fp8(t):
    """Widen ``t`` (fp8, or a byte view of it) to float32.

    Ascend has no ``fp8 -> float32`` upcast, so that path runs on the host;
    everywhere else the cast stays on device.
    """
    if is_npu(t.device):
        return t.cpu().to(torch.float32).to(t.device)
    return t.to(torch.float32)


__all__ = ["is_npu", "narrow_cast", "widen_fp8"]
