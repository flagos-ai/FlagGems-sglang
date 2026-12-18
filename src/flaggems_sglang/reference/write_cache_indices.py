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


"""Request-token cache index assignment."""


def reference(
    out_cache_loc,
    req_pool_indices_tensor,
    req_pool_indices_cpu,
    prefix_lens_tensor,
    prefix_lens_cpu,
    seq_lens_tensor,
    seq_lens_cpu,
    extend_lens_tensor,
    extend_lens_cpu,
    prefix_tensors,
    req_to_token_pool,
):
    output_start = 0
    for row, prefix_length, sequence_length, extend_length, prefix in zip(
        req_pool_indices_cpu.tolist(),
        prefix_lens_cpu.tolist(),
        seq_lens_cpu.tolist(),
        extend_lens_cpu.tolist(),
        prefix_tensors,
    ):
        req_to_token_pool.req_to_token[row, :prefix_length].copy_(prefix)
        req_to_token_pool.req_to_token[
            row, prefix_length:sequence_length
        ].copy_(out_cache_loc[output_start : output_start + extend_length])
        output_start += extend_length
