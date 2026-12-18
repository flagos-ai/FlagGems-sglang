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

"""PyTorch decomposition of the BF16 post and IEEE FP32 pre projection."""


def reference(x, residual, post, comb, weight):
    rows = x.shape[0]
    gate = post.reshape(rows, 4)
    mixed = sum(
        residual[:, j : j + 1].float() * comb[:, j, :, None] for j in range(4)
    )
    state = (mixed + x[:, None, :].float() * gate[:, :, None]).bfloat16()
    wide = state.reshape(rows, 16384).float()
    return state, wide @ weight.T, wide.square().sum(dim=1)
