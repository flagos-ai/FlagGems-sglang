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

"""Reference for reducing preweighted local routes only."""

import torch


def reference(routes, local_ids, output, *, scale=2.5):
    value = torch.where(local_ids[:, :, None] >= 0, routes, 0).float()
    output.copy_((value.sum(dim=1) * scale).to(output.dtype))
    return output
