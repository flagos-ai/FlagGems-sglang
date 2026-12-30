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

import torch


def reference(
    *,
    checkpoint_state,
    rawv_cache,
    rawk_cache,
    g_cache,
    beta_cache,
    ssm_state_indices,
    accept_lens,
    mamba_track_indices=None,
    mamba_steps_to_track=None,
    use_qk_l2norm_in_kernel=True,
    null_block_id=-1,
):
    """Replay the accepted prefix on a copy of the checkpoint."""
    state = checkpoint_state.clone()
    num_slots = state.shape[1]
    window = rawv_cache.shape[3]
    min_slot = max(0, int(null_block_id) + 1)
    heads_per_key = rawv_cache.shape[2] // rawk_cache.shape[2]
    has_track = (
        mamba_track_indices is not None and mamba_steps_to_track is not None
    )
    for request in range(accept_lens.shape[0]):
        slot = int(ssm_state_indices[request])
        steps = min(int(accept_lens[request]), window)
        if slot < min_slot or slot >= num_slots or steps <= 0:
            continue

        keys = rawk_cache[:, slot, :, :steps].float()
        if use_qk_l2norm_in_kernel:
            keys = keys * torch.rsqrt(
                keys.square().sum(-1, keepdim=True) + 1e-6
            )
        keys = keys.repeat_interleave(heads_per_key, dim=1).permute(2, 0, 1, 3)
        gate = g_cache[:, slot, :, :steps].float().exp().permute(2, 0, 1, 3)
        values = rawv_cache[:, slot, :, :steps].float().permute(2, 0, 1, 3)
        beta = beta_cache[:, slot, :, :steps].float().permute(2, 0, 1)

        track_slot = int(mamba_track_indices[request]) if has_track else -1
        track_step = int(mamba_steps_to_track[request]) if has_track else -1
        can_track = min_slot <= track_slot < num_slots and track_slot != slot

        replay = state[:, slot]
        for step in range(steps):
            key = keys[step][:, :, None, :]
            replay = replay * gate[step][:, :, None, :]
            residual = values[step] - (replay * key).sum(-1)
            replay = (
                replay + (residual * beta[step][..., None])[..., None] * key
            )
            if can_track and step == track_step:
                state[:, track_slot] = replay
        state[:, slot] = replay
    return state
