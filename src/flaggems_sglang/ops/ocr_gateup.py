"""Run a BF16 OCR GateUp with the caller's aligned routes and output buffer."""

from flag_gems.fused.fused_moe import dispatch_fused_moe_kernel


def gate_up(activations, weight, out, topk_weights, sorted_token_ids, expert_ids,
            num_tokens_post_padded, top_k, config, compute_type):
    output = out.view(activations.shape[0], top_k, weight.shape[1])
    dispatch_fused_moe_kernel(
        activations, weight, output, None, None, None, topk_weights,
        sorted_token_ids, expert_ids, num_tokens_post_padded, False, top_k,
        config, compute_type=compute_type,
        use_fp8_w8a8=False, use_int8_w8a8=False, use_int8_w8a16=False,
        use_int4_w4a16=False, per_channel_quant=False,
    )
