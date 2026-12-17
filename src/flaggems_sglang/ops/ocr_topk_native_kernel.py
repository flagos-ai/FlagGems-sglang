"""OCR TopK with the frozen native MUSA probability calculation."""

import triton
import triton.language as tl


@triton.jit
def tanh(x):
    return 2 * tl.sigmoid(2 * x) - 1


@triton.jit
def ocr_op066_native_weights_kernel(
    gating_output_ptr,
    selected_expert_ptr,
    moe_weights_ptr,
    renormalize_flag,
    num_experts,
    num_tokens,  # for autotune key
    moe_softcapping,
    correction_bias_ptr,
    has_correction_bias: tl.constexpr,
    K: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_WIDTH_SIZE_UP: tl.constexpr,
):
    curr_row_idx = tl.program_id(0)

    FLOAT_MINIMUM = -10000.0
    LOG2E = 1.4426950408889634

    weights_local_final = tl.zeros((BLOCK_K,), dtype=tl.float32)
    selected_local_final = tl.zeros((BLOCK_K,), dtype=tl.int32)

    offset = tl.arange(0, BLOCK_WIDTH_SIZE_UP)
    k_offset = tl.arange(0, BLOCK_K)
    mask_expert = offset < num_experts
    mask_topk = k_offset < K

    row_offset = curr_row_idx * num_experts

    logits = tl.load(
        gating_output_ptr + row_offset + offset, mask=mask_expert, other=FLOAT_MINIMUM
    )
    logits = tl.cast(logits, tl.float32)

    if has_correction_bias:
        bias = tl.load(correction_bias_ptr + offset, mask=mask_expert, other=0.0)
        logits = logits + bias

    if moe_softcapping > 0.0:
        logits = moe_softcapping * tanh(logits / moe_softcapping)

    row_max = tl.max(logits, axis=0)
    probs = tl.exp2((logits - row_max) * LOG2E)
    row_sum = tl.sum(probs, axis=0)
    inv_row_sum = 1.0 / row_sum
    probs = probs * inv_row_sum
    probs = tl.where(mask_expert, probs, FLOAT_MINIMUM)

    weights_selected_sum = 0.0
    for k_idx in range(K):
        top_k_index = tl.argmax(probs, axis=0)
        mask = offset == top_k_index
        top_k_value = tl.sum(tl.where(mask, probs, 0.0))

        weights_local_final = tl.where(
            k_offset == k_idx, top_k_value, weights_local_final
        )
        selected_local_final = tl.where(
            k_offset == k_idx, top_k_index, selected_local_final
        )
        weights_selected_sum += top_k_value

        probs = tl.where(offset == top_k_index, FLOAT_MINIMUM, probs)

    if renormalize_flag:
        weights_local_final = weights_local_final / weights_selected_sum

    tl.store(
        moe_weights_ptr + curr_row_idx * K + k_offset,
        weights_local_final,
        mask=mask_topk,
    )
    tl.store(
        selected_expert_ptr + curr_row_idx * K + k_offset,
        selected_local_final,
        mask=mask_topk,
    )
