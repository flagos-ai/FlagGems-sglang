# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import torch


def reference(x, residual, post, comb):
    post = post.reshape(-1, 4, 1)
    residual = residual.float()
    mixed = residual[:, 0, None] * comb[:, 0, :, None]
    for source in range(1, 4):
        mixed = mixed + residual[:, source, None] * comb[:, source, :, None]
    return (mixed + x.float()[:, None] * post).to(torch.bfloat16)
