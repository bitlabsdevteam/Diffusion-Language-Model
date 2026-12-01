"""d1-inspired diffu-GRPO surrogate (RL_training.md Section 5 + 8): advantages, scoring views, same-position log-probs, the clipped loss.

What each piece is (and is not):
  * advantages   reward minus the GROUP mean (d1's centred reward, no std division; DeepSeekMath GRPO divides, d1 does not).
  * scoring view the prompt (optionally lexically corrupted) + EVERY response-canvas position replaced by [MASK]; targets are the
                 generated tokens at their own positions. The actor, the old actor and the frozen reference are scored on the SAME view.
  * log-probs    one denoiser pass, softmax over the vocabulary at the masked position's OWN index (no next-token shift, no visible
                 target, no 1/t or ELBO weight, UNtempered). They are one-step proxies for the multistep sampler, not exact
                 rollout log-probabilities, and the KL term below is a sampled proxy, not an exact decoder KL.
  * loss         per token: -min(rho*A, clip(rho, 1-eps, 1+eps)*A) + beta*(exp(d) - d - 1), d = ref_logp - new_logp, rho = exp(new - old).
                 The ratio is per token; nothing is exponentiated after a sum or mean over the response.
"""
from __future__ import annotations

import _rlpath  # noqa: F401

import torch
import torch.nn.functional as F


def group_advantages(rewards) -> list[float]:
    """Reward minus the mean of the group (one prompt's G responses). All-equal rewards, and G=1, give all zeros."""
    rewards = [float(r) for r in rewards]
    if not rewards:
        return []
    m = sum(rewards) / len(rewards)
    return [r - m for r in rewards]


def make_scoring_view(full_ids, response_canvas, prompt_drop, attention_mask, mask_id: int):
    """Full prompt+canvas row with the response canvas (and the chosen prompt positions) set to [MASK]. All inputs [B, L]."""
    assert full_ids.shape == response_canvas.shape == prompt_drop.shape
    assert full_ids.shape == attention_mask.shape
    assert not (response_canvas & prompt_drop).any(), "prompt corruption must not touch the response canvas"
    assert not ((response_canvas | prompt_drop) & ~attention_mask).any(), "padding must never be masked"
    view = full_ids.clone()
    view[response_canvas | prompt_drop] = mask_id
    return view


def prompt_drop_mask(full_ids, prefix_len: int, probability: float, protected_ids, generator: torch.Generator | None = None):
    """[B, L] bool: prompt positions to corrupt, each independently with `probability`, never [BOS]/chat markers (any id in
    `protected_ids`), never the response canvas. probability 0 gives an all-False mask without touching the generator."""
    drop = torch.zeros_like(full_ids, dtype=torch.bool)
    if probability <= 0:
        return drop
    noise = torch.rand(full_ids.shape[0], prefix_len, generator=generator)
    allowed = torch.ones(full_ids.shape[0], prefix_len, dtype=torch.bool)
    for t in protected_ids:
        allowed &= full_ids[:, :prefix_len].cpu() != t
    drop[:, :prefix_len] = ((noise < probability) & allowed).to(full_ids.device)
    return drop


def check_scoring_contract(scoring_ids, target_ids, response_loss_mask, mask_id: int, pad_id: int) -> None:
    """Every selected target is hidden in the input and is a real generated token."""
    sel_in = scoring_ids[response_loss_mask]
    sel_t = target_ids[response_loss_mask]
    if not bool((sel_in == mask_id).all()):
        raise ValueError("a scored response target is visible in the scoring input")
    if bool(((sel_t == mask_id) | (sel_t == pad_id)).any()):
        raise ValueError("a scored target is [MASK] or [PAD]")


def selected_token_logps(model, scoring_ids, attention_mask, target_ids, response_loss_mask):
    """float32 [B, L]: log f(target_j | scoring_ids) at every selected position j (zeros elsewhere). Gradients flow when the
    model's parameters require them and autograd is on."""
    assert response_loss_mask.any(), "No response targets in this batch"
    assert not (response_loss_mask & ~attention_mask).any()
    logits = model(scoring_ids, attention_mask=attention_mask)
    # Every selected target is at a masked input position at the SAME index: no shift.
    selected = -F.cross_entropy(logits[response_loss_mask].float(), target_ids[response_loss_mask], reduction="none")
    result = logits.new_zeros(target_ids.shape, dtype=torch.float32)
    return result.masked_scatter(response_loss_mask, selected)


def diffu_grpo_terms(new_logps, old_logps, ref_logps, response_loss_mask, advantages, clip_epsilon: float = 0.2, beta: float = 0.04) -> dict:
    """Per-token tensors over the selected positions (1-D, same order): loss, policy, kl_proxy, ratio, clipped (bool)."""
    assert response_loss_mask.any(), "No response targets in this batch"
    new = new_logps[response_loss_mask]
    old = old_logps.detach()[response_loss_mask]
    ref = ref_logps.detach()[response_loss_mask]
    adv = advantages.detach()[:, None].expand_as(new_logps)[response_loss_mask]

    ratio = (new - old).exp()
    clipped_ratio = ratio.clamp(1.0 - clip_epsilon, 1.0 + clip_epsilon)
    policy = torch.minimum(ratio * adv, clipped_ratio * adv)

    delta = ref - new
    kl_proxy = torch.expm1(delta) - delta
    per_token_loss = -policy + beta * kl_proxy
    if not torch.isfinite(per_token_loss).all():
        raise FloatingPointError("Nonfinite RL loss: inspect scores and ratio drift")
    return {"loss": per_token_loss, "policy": policy, "kl_proxy": kl_proxy, "ratio": ratio, "clipped": (ratio * adv) > (clipped_ratio * adv)}


def diffu_grpo_loss(new_logps, old_logps, ref_logps, response_loss_mask, advantages, clip_epsilon: float = 0.2, beta: float = 0.04):
    """LOCAL token mean of the per-token loss (the training loop applies the effective-batch token weighting)."""
    return diffu_grpo_terms(new_logps, old_logps, ref_logps, response_loss_mask, advantages, clip_epsilon, beta)["loss"].mean()


def token_weighted_loss(terms: dict, total_tokens: int):
    """One microbatch's contribution to the EFFECTIVE-batch token mean (`reduction=global_token_mean`): the sum of its per-token
    losses divided by the retained-token count of the whole update. Summing these over every microbatch of an update equals the
    token mean over the full batch, however the microbatches are cut and however different the response lengths are."""
    return terms["loss"].sum() / total_tokens
