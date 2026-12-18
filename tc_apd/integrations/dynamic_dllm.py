"""Dynamic-DLLM adaptive thresholding and its TC-APD integration.

``generate_pd`` reproduces the Prediction-Dynamics (PD) adaptive parallel
decoding branch of Dynamic-DLLM (Wu et al., 2026) that is used as a baseline in
Table 1 of the paper (KV-cache disabled, as for every method in the paper).

``generate_pd_tc_apd`` implements Appendix B.3 / Table A5: the TC-APD
token-specific threshold is used as the base threshold of every position and
Dynamic-DLLM's online correction is accumulated on top of it,

    tau_i^t   = tau_TC(x_i^t) + Delta_i^t
    Delta_i^t = Delta_i^{t-1} - alpha * (1 - p_{i,2nd}^t)
                              + beta  * (1 - cos(p_i^t, p_i^{t-1}))

with alpha = 0.001 and beta = 0.0008 by default.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F

from ..thresholds import TokenThresholdTable


def add_gumbel_noise(logits, temperature):
    if temperature == 0:
        return logits.exp()
    noise = torch.rand_like(logits)
    gumbel_noise = (-torch.log(noise)) ** temperature
    return logits.exp() / gumbel_noise


# ===========================================================================
# Prediction Dynamics (PD) - adaptive threshold generation (Dynamic-DLLM)
# ===========================================================================

def update_pd_threshold(logits, prev_probs, current_threshold, mask_index,
                        pd_mode, alpha, beta, global_step_counter):
    """
    Update PD (Prediction Dynamics) threshold based on model confidence.

    Args:
        logits: Current logits for the relevant region (B, L, V).
        prev_probs: Softmax probs from previous step (B, L, V), or None for first step.
        current_threshold: scalar (mode 1) or tensor [B,L] (mode 2).
        mask_index: Bool tensor (B, L), True for masked positions.
        pd_mode: 1 = global scalar, 2 = per-token tensor.
        alpha: Weight for peak-confidence term.
        beta: Weight for distribution-shift term.
        global_step_counter: 1-based step count.

    Returns:
        (updated_threshold, current_probs)
    """
    if pd_mode == 0:
        return current_threshold, None

    probabilities = F.softmax(logits.to(torch.float64), dim=-1)

    if global_step_counter > 1 and prev_probs is not None:
        sorted_values, _ = torch.sort(probabilities, dim=-1)
        peak_confidence = 1 - sorted_values[:, :, -2]

        distribution_similarity = 1 - F.cosine_similarity(
            probabilities, prev_probs, dim=-1
        )

        if pd_mode == 1:
            pc_mean = torch.mean(peak_confidence[mask_index]) if mask_index.any() else torch.tensor(0.0, device=logits.device)
            ds_mean = torch.mean(distribution_similarity[mask_index]) if mask_index.any() else torch.tensor(0.0, device=logits.device)
            updated_threshold = current_threshold - alpha * pc_mean + beta * ds_mean
        else:  # pd_mode == 2
            updated_threshold = current_threshold - alpha * peak_confidence + beta * distribution_similarity

        return updated_threshold, probabilities
    else:
        if pd_mode == 2:
            current_threshold = torch.full(
                size=logits.shape[:2], fill_value=float(current_threshold),
                device=logits.device, dtype=torch.float64
            )
        return current_threshold, probabilities


def get_transfer_index_pd(
    logits: torch.Tensor,
    temperature: float,
    remasking: str,
    mask_index: torch.Tensor,
    x: torch.Tensor,
    threshold,
    pd_mode: int,
):
    """
    PD-aware token selection. Selects tokens whose confidence >= the adaptive
    PD threshold. At least one token (max confidence) is always transferred per
    batch row.

    Returns:
        x0: (B, L) long - proposed tokens
        transfer_index: (B, L) bool - which positions to update this step
        confidence: (B, L) float64 - top-1 confidence (-inf outside the mask)
    """
    logits_with_noise = add_gumbel_noise(logits, temperature=temperature)
    x0 = torch.argmax(logits_with_noise, dim=-1)

    if remasking == "low_confidence":
        p = F.softmax(logits.to(torch.float64), dim=-1)
        x0_p = torch.gather(p, dim=-1, index=x0.unsqueeze(-1)).squeeze(-1)
    elif remasking == "random":
        x0_p = torch.rand(x0.shape, device=x0.device, dtype=torch.float64)
    else:
        raise NotImplementedError(remasking)

    x0 = torch.where(mask_index, x0, x)
    neg_inf = torch.tensor(torch.finfo(x0_p.dtype).min, device=x0_p.device, dtype=x0_p.dtype)
    confidence = torch.where(mask_index, x0_p, neg_inf)

    transfer_index = mask_index & (confidence >= threshold)

    max_conf_indices = torch.argmax(confidence, dim=1, keepdim=True)
    force_mask = torch.zeros_like(transfer_index).scatter_(1, max_conf_indices, True)
    transfer_index = transfer_index | force_mask
    transfer_index = transfer_index & mask_index

    return x0, transfer_index, confidence


def _print_stats(decoded_tokens, forward_count, decoding_steps_used, extra=None):
    tpf = decoded_tokens / forward_count if forward_count > 0 else 0.0
    avg_tokens_per_decoding_step = (
        decoded_tokens / decoding_steps_used if decoding_steps_used > 0 else 0.0
    )
    print("====== Decoding Statistics ======")
    print(f"Decoded tokens: {decoded_tokens}")
    print(f"Model forward calls: {forward_count}")
    print(f"Actual decoding steps with unmask: {decoding_steps_used}")
    print(f"TPF (tokens per forward): {tpf:.4f}")
    print(f"Avg tokens per decoding step: {avg_tokens_per_decoding_step:.4f}")
    for key, value in (extra or {}).items():
        print(f"{key}: {value}")


@torch.no_grad()
def generate_pd(model, prompt, steps=128, gen_length=128, block_length=128, temperature=0.,
                remasking='low_confidence', mask_id=126336, threshold=None,
                pd_mode=1, pd_threshold=1.0, alpha=0.01, beta=0.15,
                cfg_scale=0.0, attention_mask=None):
    """Block-wise generation with Dynamic-DLLM's PD adaptive threshold (no cache)."""
    x = torch.full((prompt.shape[0], prompt.shape[1] + gen_length), mask_id, dtype=torch.long).to(model.device)
    x[:, :prompt.shape[1]] = prompt.clone()

    assert gen_length % block_length == 0
    num_blocks = gen_length // block_length

    assert steps % num_blocks == 0

    prompt_len = prompt.shape[1]

    # --- PD state ---
    prev_probs = None
    current_pd_threshold = pd_threshold
    global_step_counter = 0

    forward_count = 0
    decoded_tokens = 0
    decoding_steps_used = 0

    for num_block in range(num_blocks):
        block_start = prompt_len + num_block * block_length
        block_end = prompt_len + (num_block + 1) * block_length

        while True:
            global_step_counter += 1

            mask_index = (x == mask_id)

            logits = model(x, attention_mask=attention_mask).logits
            forward_count += 1

            mask_index[:, block_end:] = 0

            # --- Compute PD on full generation-region logits ---
            gen_logits = logits[:, prompt_len:, :]
            gen_mask = mask_index[:, prompt_len:]

            # --- Update PD threshold ---
            updated_threshold, cur_probs_full = update_pd_threshold(
                gen_logits, prev_probs, current_pd_threshold,
                gen_mask, pd_mode=pd_mode, alpha=alpha, beta=beta,
                global_step_counter=global_step_counter,
            )
            current_pd_threshold = updated_threshold
            if cur_probs_full is not None:
                prev_probs = cur_probs_full

            # --- Build threshold for get_transfer_index_pd ---
            if pd_mode == 1:
                use_threshold = float(current_pd_threshold) if not isinstance(current_pd_threshold, (float, int)) else current_pd_threshold
            elif pd_mode == 2:
                full_threshold = torch.full(
                    (prompt.shape[0], prompt_len + gen_length),
                    float('inf'), device=current_pd_threshold.device, dtype=current_pd_threshold.dtype
                )
                full_threshold[:, prompt_len:] = current_pd_threshold
                use_threshold = full_threshold
            else:
                use_threshold = current_pd_threshold

            x0, transfer_index, _ = get_transfer_index_pd(
                logits, temperature, remasking, mask_index, x,
                threshold=use_threshold, pd_mode=pd_mode,
            )

            num_selected = int(transfer_index.sum().item())
            if num_selected > 0:
                decoded_tokens += num_selected
                decoding_steps_used += 1

            x[transfer_index] = x0[transfer_index]

            if (x[:, block_start:block_end] == mask_id).sum() == 0:
                break

    _print_stats(decoded_tokens, forward_count, decoding_steps_used)
    return x


def build_token_threshold_lookup(
    table: TokenThresholdTable,
    vocab_size: int,
    *,
    default_threshold: float,
    min_threshold: float,
    max_threshold: float,
    device: torch.device,
) -> torch.Tensor:
    """Dense ``token_id -> applied threshold`` tensor (fallback + clipping)."""
    lookup = torch.full((vocab_size,), float(default_threshold), dtype=torch.float64)
    for token_id, value in table.thresholds.items():
        if 0 <= int(token_id) < vocab_size:
            lookup[int(token_id)] = float(value)
    return lookup.clamp_(min=float(min_threshold), max=float(max_threshold)).to(device)


@torch.no_grad()
def generate_pd_tc_apd(model, prompt, threshold_table: TokenThresholdTable,
                       steps=128, gen_length=128, block_length=128, temperature=0.,
                       remasking='low_confidence', mask_id=126336,
                       alpha=0.001, beta=0.0008,
                       default_threshold: Optional[float] = None,
                       min_threshold=0.01, max_threshold=0.9,
                       attention_mask=None):
    """Dynamic-DLLM + TC-APD (Appendix B.3, Table A5).

    Every masked position starts from the calibrated threshold of its current
    top-1 token, ``tau_TC(x_i^t)`` (clipped to ``[min_threshold,
    max_threshold]``; unsupported tokens fall back to ``default_threshold``).
    A per-position online correction ``Delta_i^t`` is accumulated from the
    second-highest probability and the step-to-step cosine similarity of the
    predictive distribution, exactly as in Dynamic-DLLM's per-token PD mode,
    and added to the base threshold. If no position qualifies, the
    highest-confidence position is committed so that decoding always advances.
    """
    if default_threshold is None:
        default_threshold = threshold_table.default_threshold

    x = torch.full((prompt.shape[0], prompt.shape[1] + gen_length), mask_id, dtype=torch.long).to(model.device)
    x[:, :prompt.shape[1]] = prompt.clone()

    assert gen_length % block_length == 0
    num_blocks = gen_length // block_length
    prompt_len = prompt.shape[1]

    token_lookup = None
    calibrated = None
    delta = None          # (B, gen_length) online correction, float64
    prev_probs = None     # (B, gen_length, V) previous predictive distribution

    forward_count = 0
    decoded_tokens = 0
    decoding_steps_used = 0
    fallback_committed = 0
    fallback_parallel = 0

    for num_block in range(num_blocks):
        block_start = prompt_len + num_block * block_length
        block_end = prompt_len + (num_block + 1) * block_length

        while True:
            mask_index = (x == mask_id)
            logits = model(x, attention_mask=attention_mask).logits
            forward_count += 1
            mask_index[:, block_end:] = 0

            if token_lookup is None:
                token_lookup = build_token_threshold_lookup(
                    threshold_table, logits.shape[-1],
                    default_threshold=default_threshold,
                    min_threshold=min_threshold, max_threshold=max_threshold,
                    device=logits.device,
                )
                delta = torch.zeros(prompt.shape[0], gen_length, dtype=torch.float64, device=logits.device)
                calibrated = torch.zeros(logits.shape[-1], dtype=torch.bool, device=logits.device)
                ids = [int(k) for k in threshold_table.thresholds if 0 <= int(k) < logits.shape[-1]]
                calibrated[torch.as_tensor(ids, dtype=torch.long, device=logits.device)] = True

            # --- Online correction Delta (Dynamic-DLLM, per position) ---
            gen_probs = F.softmax(logits[:, prompt_len:, :].to(torch.float64), dim=-1)
            if prev_probs is not None:
                second_prob = torch.topk(gen_probs, k=2, dim=-1).values[..., 1]
                distribution_shift = 1 - F.cosine_similarity(gen_probs, prev_probs, dim=-1)
                delta = delta - alpha * (1 - second_prob) + beta * distribution_shift
            prev_probs = gen_probs

            # --- Token-specific base threshold of the current top-1 token ---
            x0 = torch.argmax(add_gumbel_noise(logits, temperature=temperature), dim=-1)
            base = token_lookup[x0]                                   # (B, L)
            full_threshold = torch.full_like(base, float('inf'))
            full_threshold[:, prompt_len:] = base[:, prompt_len:] + delta

            x0, transfer_index, _ = get_transfer_index_pd(
                logits, temperature, remasking, mask_index, x,
                threshold=full_threshold, pd_mode=2,
            )

            num_selected = int(transfer_index.sum().item())
            if num_selected > 0:
                decoded_tokens += num_selected
                decoding_steps_used += 1
                n_fallback = int((transfer_index & ~calibrated[x0]).sum().item())
                fallback_committed += n_fallback
                if num_selected > 1:
                    fallback_parallel += n_fallback

            x[transfer_index] = x0[transfer_index]

            if (x[:, block_start:block_end] == mask_id).sum() == 0:
                break

    _print_stats(
        decoded_tokens, forward_count, decoding_steps_used,
        extra={
            "Committed tokens using default threshold": fallback_committed,
            "  ...of which committed in parallel steps": fallback_parallel,
        },
    )
    return x
