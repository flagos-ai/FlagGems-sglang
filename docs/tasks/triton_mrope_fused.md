# triton_mrope_fused (rope/triton_mrope_fused)

## 任务描述

Fused multimodal-RoPE aligned with SGLang v0.5.18
(`sglang.kernels.ops.attention.rotary_triton.triton_mrope_fused`): applies
rotary embeddings to Q and K **in place**, using a per-token 3-way
(temporal/height/width) position to select which row of a shared cos/sin cache
rotates each pair of channels. Supports contiguous and interleaved axis
selection, GLM per-pair axis maps, and both NeoX (rotate-half) and adjacent
even/odd channel pairing. Returns `None`.

## 接口签名

```python
def reference(
    q, k, cos_sin_cache, positions, mrope_section, head_size, rotary_dim,
    mrope_interleaved, mrope_interleaved_glm, is_neox_style, axis_map=None,
):
```

> 选手实现的函数签名需与上述 `reference(...)` 完全一致；调用方按 SGLang
> `MRotaryEmbedding.forward_triton` 的方式传入 11 个实参。

### 旧接口迁移说明

旧版 `triton_mrope_fused` 只接收 7 个参数并返回 `(q_out, k_out)`。新接口与
SGLang 对齐：必须额外传入 `mrope_interleaved`、`mrope_interleaved_glm`、
`is_neox_style`、`axis_map`，原地更新 `q`/`k` 并返回 `None`。只传 7 个参数会
在参数绑定时抛出 `TypeError`，不会静默丢弃结果。旧调用方需要改为上述 11 参
形式，并直接从原张量读取旋转结果（非 GLM 模式可将 `axis_map` 传 `None`）。

## 计算定义

- `cos_sin_cache[p, :rd//2]` is cos, `cos_sin_cache[p, rd//2:rd]` is sin, for
  position id `p`; `rd = rotary_dim`.
- Per token `i`, `positions[:, i]` supplies `(T, H, W)` positions (actual
  strides are respected, so `positions[:, :N]` views work).
- Per pair index `j` in `[0, rd//2)`, choose the position axis:
  - `mrope_interleaved_glm=True`: `axis_map[j]` (0=T, 1=H, 2=W); other values
    yield zero cos/sin.
  - `mrope_interleaved=True`: H if `j % 3 == 1 and j <= 3 * section_h`,
    W if `j % 3 == 2 and j <= 3 * section_w`, else T.
  - otherwise (contiguous): T for `j < section_t`, H for
    `section_t <= j < section_t + section_h`, W for the rest.
- Pairing per head (independently for Q and K):
  - `is_neox_style=True`: pair `(x1, x2) = (x[j], x[j + rd//2])`.
  - `is_neox_style=False`: pair `(x1, x2) = (x[2j], x[2j+1])`.
  - Rotate as `out1 = x1*cos - x2*sin`, `out2 = x2*cos + x1*sin`.
- Only the first `rotary_dim` channels of each head are read and written in
  place; channels beyond `rotary_dim`, row padding (using actual `stride(0)`
  of Q/K/cache/positions), and non-rotary rows are preserved.
- 返回值为 `None`；Q/K 的存储地址不变，结果通过原张量及其视图可见。

## 正确性判别标准

Per-dtype tolerance:
- float32: `atol=1e-4, rtol=1e-4`
- bfloat16: `atol=1.5e-2, rtol=1.5e-2`
- float16: `atol=1e-2, rtol=1e-2`

覆盖场景包括：连续分段、普通交错、GLM 自定义映射、NeoX 与相邻奇偶配对、
`head_size=256, rotary_dim=64, mrope_section=[11, 11, 10]` 的三轴互异输入、
Q/K 头数不同、三轴相同对照、末维连续且行间有填充的 Q/K 与
`positions[:, :N]` 视图，以及剩余通道与填充区保持不变。

## 参考实现

```python
"""Pure-torch reference implementation of triton_mrope_fused.

Mirrors the SGLang v0.5.18 ``triton_mrope_fused`` contract: axis selection
supports contiguous sections, interleaved sections, and GLM axis maps;
rotation supports both NeoX (rotate-half) and adjacent even/odd pairing; Q and
K are updated in place and ``None`` is returned. Only the first ``rotary_dim``
channels of each head are written, so partial-rotary tails and row padding are
preserved.
"""

import torch


def _row(cos_sin_cache, positions_axis):
    return cos_sin_cache[positions_axis.long()]


def _apply_rope_inplace(x, cos, sin, head_size, rotary_dim, is_neox_style):
    num_tokens = x.shape[0]
    num_heads = x.shape[1] // head_size
    half_rd = rotary_dim // 2
    # view() keeps row-padded 2D views backed by the original storage.
    x_view = x.view(num_tokens, num_heads, head_size)
    rot = x_view[..., :rotary_dim].float().clone()
    cos_e = cos[:, None, :]
    sin_e = sin[:, None, :]
    if is_neox_style:
        x1 = rot[..., :half_rd]
        x2 = rot[..., half_rd:rotary_dim]
        new1 = x1 * cos_e - x2 * sin_e
        new2 = x2 * cos_e + x1 * sin_e
        out = torch.cat([new1, new2], dim=-1)
    else:
        pairs = rot.reshape(num_tokens, num_heads, half_rd, 2)
        x1 = pairs[..., 0]
        x2 = pairs[..., 1]
        new1 = x1 * cos_e - x2 * sin_e
        new2 = x2 * cos_e + x1 * sin_e
        out = torch.stack([new1, new2], dim=-1)
        out = out.reshape(num_tokens, num_heads, rotary_dim)
    x_view[..., :rotary_dim] = out.to(x.dtype)


def reference(
    q, k, cos_sin_cache, positions, mrope_section, head_size, rotary_dim,
    mrope_interleaved, mrope_interleaved_glm, is_neox_style, axis_map=None,
):
    num_tokens = q.shape[0]
    if num_tokens == 0:
        return None
    half_rd = rotary_dim // 2
    device = q.device
    idx = torch.arange(half_rd, device=device)

    if mrope_interleaved:
        if mrope_interleaved_glm:
            if axis_map is None:
                raise ValueError(
                    "axis_map is required when mrope_interleaved_glm is set"
                )
            axes = axis_map.reshape(-1)[:half_rd].long()
            t_mask = axes == 0
            h_mask = axes == 1
            w_mask = axes == 2
        else:
            sec_t, sec_h, sec_w = (int(v) for v in mrope_section)
            h_mask = ((idx % 3) == 1) & (idx <= 3 * sec_h)
            w_mask = ((idx % 3) == 2) & (idx <= 3 * sec_w)
            t_mask = ~(h_mask | w_mask)
    else:
        sec_t, sec_h, _ = (int(v) for v in mrope_section)
        t_mask = idx < sec_t
        h_mask = (idx >= sec_t) & (idx < sec_t + sec_h)
        w_mask = idx >= sec_t + sec_h

    t_row = _row(cos_sin_cache, positions[0])
    h_row = _row(cos_sin_cache, positions[1])
    w_row = _row(cos_sin_cache, positions[2])
    t_cos = t_row[:, :half_rd].float()
    h_cos = h_row[:, :half_rd].float()
    w_cos = w_row[:, :half_rd].float()
    t_sin = t_row[:, half_rd:rotary_dim].float()
    h_sin = h_row[:, half_rd:rotary_dim].float()
    w_sin = w_row[:, half_rd:rotary_dim].float()
    zeros = torch.zeros(
        (num_tokens, half_rd), dtype=torch.float32, device=device
    )
    cos = (
        torch.where(t_mask, t_cos, zeros)
        + torch.where(h_mask, h_cos, zeros)
        + torch.where(w_mask, w_cos, zeros)
    )
    sin = (
        torch.where(t_mask, t_sin, zeros)
        + torch.where(h_mask, h_sin, zeros)
        + torch.where(w_mask, w_sin, zeros)
    )

    _apply_rope_inplace(q, cos, sin, head_size, rotary_dim, is_neox_style)
    _apply_rope_inplace(k, cos, sin, head_size, rotary_dim, is_neox_style)
    return None
```
