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

from ..backend_utils import VendorDescriptor  # noqa: F402


def get_triton_extra_name():
    try:
        import triton
        from packaging import version

        if version.parse(triton.__version__) < version.parse("3.2.0"):
            return "ascend"
        else:
            return "cann"
    except Exception:
        return "ascend"


def is_ascend_910_triton_35(device=0) -> bool:
    """Return whether running on Ascend 910 (A2/A3) with Triton 3.5.x."""
    try:
        import torch
        import triton

        if not triton.__version__.startswith("3.5."):
            return False
        name = torch.npu.get_device_name(device)
        return name.startswith(("Ascend910B", "Ascend910_93"))
    except Exception:
        return False


try:
    import triton.language as _tl

    IS_ASCEND_910_TRITON_35 = _tl.constexpr(is_ascend_910_triton_35())
except Exception:
    IS_ASCEND_910_TRITON_35 = False


vendor_info = VendorDescriptor(
    vendor_name="ascend",
    device_name="npu",
    device_query_cmd="npu-smi info",
    dispatch_key="PrivateUse1",
    triton_extra_name=get_triton_extra_name(),
    fp64_enabled=False,
)

CUSTOMIZED_UNUSED_OPS = (
    "to_copy",
    "contiguous",
    "copy_",
    "_to_copy",
    "sort",
    "sort_stable",
    "topk",
)


__all__ = ["*"]
