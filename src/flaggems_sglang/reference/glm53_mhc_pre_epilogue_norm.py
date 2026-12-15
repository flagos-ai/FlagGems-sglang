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

"""Independent mHC pre epilogue with an explicit BF16 boundary."""


def reference(
    x,
    projection,
    scale,
    base,
    norm,
    *,
    rms_eps,
    hc_eps,
    sinkhorn_iters,
    norm_eps,
):
    value = x.float()
    p = (
        projection
        * (value.square().mean(dim=1, keepdim=True) + rms_eps).rsqrt()
    )
    pre = (p[:, :4] * scale[0] + base[:4]).sigmoid() + hc_eps
    post = 2.0 * (p[:, 4:8] * scale[1] + base[4:8]).sigmoid()
    matrix = (p[:, 8:] * scale[2] + base[8:]).reshape(-1, 4, 4)
    matrix = matrix.softmax(dim=2) + hc_eps
    matrix = matrix / (matrix.sum(dim=1, keepdim=True) + hc_eps)
    for _ in range(sinkhorn_iters - 1):
        matrix = matrix / (matrix.sum(dim=2, keepdim=True) + hc_eps)
        matrix = matrix / (matrix.sum(dim=1, keepdim=True) + hc_eps)
    a, b, c, d = (value.reshape(-1, 4, 4096) * pre[:, :, None]).unbind(1)
    mixed = ((a + c) + (b + d)).bfloat16().float()
    normalized = (
        mixed * (mixed.square().mean(dim=1, keepdim=True) + norm_eps).rsqrt()
    )
    return (normalized * norm.float()).bfloat16(), post, matrix
