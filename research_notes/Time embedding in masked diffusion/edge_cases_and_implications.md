# Edge cases where time / noise-level information could matter for a masked diffusion LM, and what that means for our 35.8M semi-AR model

Scope: when absorbing-state (mask-only) diffusion is time-independent in theory, which edge cases might still make an explicit t (or an equivalent signal) useful? Compiled 2026-12-04. Primary sources (arXiv text, the authors' code, local PDFs) are used wherever possible. Items marked **[snippet-only]** were seen only in search-result summaries. Items marked **[unverified]** were not checked against a primary source.

Two conventions used throughout:
- **Code checks** were run on shallow clones taken 2026-12-04 of kuleshov-group/mdlm (config only), kuleshov-group/bd3lms, s-sahoo/duo, kuleshov-group/discrete-diffusion-guidance (UDLM), kuleshov-group/remdm and dvruette/gidd. They also cover raw files from ggml-org/llama.cpp, sgl-project/sglang and huggingface.co/inclusionAI/LLaDA2.1-mini.
- **"Time-free" in the Kuleshov-group repos** means `time_conditioning: False`. `_process_sigma` then returns `torch.zeros_like(sigma)`, but the DiT adaLN path stays in the network: it receives a constant zero time embedding instead of being removed. RADD criticises exactly this ablation style (see Q0).

---

## Q0 (baseline). Why is absorbing / mask-only diffusion time-independent, and how strong is the empirical evidence?

### Takeaway
For mask-only noise, the clean-data posterior depends on x_t only, never on t. The authors' own results agree: removing t costs nothing at about 110M–350M scale, and it saves compute because outputs can be cached. This is the yardstick for every edge case below. An edge case matters only where this argument breaks.

### Cited Findings
- LLaDA, Appendix A.1: "the time t need not be provided as input to the parametric model". The paper calls the parameterization "an equivalent yet *time-free* parameterization" whose conditionals are "time-invariant". — [LLaDA, Nie et al. 2025](https://arxiv.org/abs/2502.09992)
- MD4: "we can select a time-invariant parametrization", and "[36] showed that p(x0|xt) given xt=x is identical for any t." — [Shi et al. 2024, MD4](https://arxiv.org/abs/2406.04329)
- RADD, Theorem 1: for absorbing diffusion, the concrete score equals "a time-independent conditional distribution at time zero multiplied by an analytic time-dependent term". That scalar is e^(−σ̄(t))/(1−e^(−σ̄(t))), multiplied by p0(x̂ | unmasked tokens). — [Ou et al. 2024, RADD](https://arxiv.org/abs/2406.03736)
- Zheng et al.: "both training and sampling of MDMs are theoretically free from the time variable". They also report a numerical issue "even with the commonly used 32-bit floating-point precision" that lowers token diversity. — [Zheng et al. 2024](https://arxiv.org/abs/2409.02908)
- MDLM, Table 12 (OWT): with time conditioning 23.21 PPL, without 23.05 PPL. "We observe that time-conditioning has minimal impact on perplexity." MDLM §3.2.2 adds: "We can also omit explicit dependence of xθ on time t, which simplifies sampling, yielding a 2x inference speed-up." Suppl. D.7: "We exclude timestep embeddings for all Diffusion DNA experiments." — [Sahoo et al. 2024, MDLM](https://arxiv.org/abs/2406.07524)
- The MDLM code defaults to `time_conditioning: False`. — [kuleshov-group/mdlm configs/config.yaml](https://github.com/kuleshov-group/mdlm/blob/master/configs/config.yaml)
- RADD, Tables 1–2: the time-free RADD-DSE beats the time-conditioned SEDD-Scale on every zero-shot set. Small model, LAMBADA / WikiText2 / PTB / WikiText103 / 1BW: 49.57 / 38.83 / 111.74 / 37.46 / 72.35 versus 50.92 / 41.84 / 114.24 / 40.62 / 79.29. The medium model shows the same pattern. The paper reads this as "indicating that time-conditioning is unnecessary for absorbing discrete diffusion models".
  - RADD notes that MDLM's ablation was done by "setting the time input to zero uniformly" while keeping the adaLN structure. — [RADD](https://arxiv.org/abs/2406.03736)
- SEDD conditions on noise level with adaLN-zero ("adaLN-zero time information network ... with 128 hidden dimension"). It also scales the absorbing output by e^σ̄ − 1, which "helps for absorbing diffusion". In other words, SEDD wired the analytic t-dependence in by hand. — [Lou et al. 2024, SEDD, App. C.2](https://arxiv.org/abs/2310.16834)
- Caching benefit. RADD: "RADD can reduce the number of function evaluations (NFEs) by caching the output of the time-independent network ... when the noisy sample remains unchanged". Its expected-NFE formula is E-NFEs(n) = n(1 − (1 − 1/n)^l). — [RADD](https://arxiv.org/abs/2406.03736). MDLM: a time-conditioned model "models time-dependent rates, which requires conditioning on time", which is why SEDD cannot use the cache. Wall-clock is 70.3 vs 40.1 min at T=5k and 127.9 vs 60.4 min at T=10k without vs with caching (Table 10). — [MDLM](https://arxiv.org/abs/2406.07524)

### Inferences
- **Derivation (my inference, consistent with the sources above).** Let n be the number of maskable positions and m the number of masked ones. With mask-only noise, q(x_t | x0, t) = p(t)^m (1−p(t))^(n−m) · 1[unmasked positions of x_t agree with x0]. Then p(x0 | x_t, t) ∝ p(x0) · p(t)^m (1−p(t))^(n−m) · 1[agree].
  - m is observable from x_t, so the t-dependent factor is the same for every x0 consistent with x_t, and it cancels. So t carries zero information about x0 once x_t is seen.
  - This still holds with our protected [BOS]+10-token header and [PAD]. Those positions are never masked, so they simply drop out of n, and the factor depends on x_t only through m.
  - The argument fails as soon as a corrupted position is not marked (uniform noise, token-to-token edits). m then becomes unobservable and depends on x0. Every non-trivial edge case below comes down to "is the corruption still observable?"
- The MDLM 23.21 vs 23.05 comparison is the zeroed-adaLN kind of ablation. RADD's comparison removes the time pathway entirely, which is closer to our setup (no adaLN at all).

### Gaps
- No published ablation was found at our scale (≈36M parameters, TinyStories). The smallest clean comparisons are MDLM and RADD "small" (GPT-2-small-class, about 110M+) and 2609.30977 (131–139M, uniform noise only).

---

## Q1. Uniform / non-absorbing and mixed noise (UDLM, Duo, SEDD-uniform, GIDD): does the model need t?

### Takeaway
In theory, yes: with uniform noise a corrupted token looks like a clean one, so the optimal predictor depends on t. Every paper in this family conditions on t through DiT adaLN, and their code turns it on for uniform/mixed models and off for MDLM. A 2026 study, however, finds that time-agnostic uniform models are as good as or better than time-conditioned ones in practice. The remaining benefit sits near t → 1, the high-noise end.

### Cited Findings
- **UDLM:**
  - The denoiser is written x_θ(z_t, t) in §4.1–4.2.
  - Perplexity, MDLM vs UDLM: LM1B 27.04 vs 31.28 (SEDD-Uniform 40.25); text8 BPC 1.38 vs 1.44; QM9 2.12 vs 2.02. The authors say "for smaller vocabulary regimes, the gap between MDLM and UDLM is negligible". — [Schiff et al. 2024, UDLM](https://arxiv.org/abs/2412.10193)
  - The official training script sets `DIFFUSION="uniform"` with `TIME_COND=True` for `udlm`, and `DIFFUSION="absorbing_state"` with `TIME_COND=False` for `mdlm`. The eval script (`eval_lm1b_gen_ppl.sh`) makes the same split. — [discrete-diffusion-guidance scripts/train_lm1b.sh](https://github.com/kuleshov-group/discrete-diffusion-guidance/blob/main/scripts/train_lm1b.sh)
- **Duo:**
  - "our model is a 170M-parameter modified diffusion transformer (DiT)... with rotary positional encoding... and adaptive layer norm for conditioning on diffusion time" (§5). — [Sahoo et al. 2025, Duo](https://arxiv.org/abs/2506.10892)
  - Code: `configs/algo/duo.yaml`, `duo_base.yaml`, `distillation.yaml`, `sedd.yaml` and `d3pm.yaml` all set `time_conditioning: True`; `mdlm.yaml` and `ar.yaml` set `False`.
  - `trainer_base.py` asserts `time_conditioning` for `score`/`mean` parameterizations, and asserts its absence when the cached ancestral sampler is used ("if self.time_conditioning: assert ... predictor != 'ancestral_cache'"). — [s-sahoo/duo](https://github.com/s-sahoo/duo)
- **GIDD:**
  - The denoiser is "𝐱θ(Zt,t)" (§3.2) on a DiT backbone. The code feeds t through `self.sigma_map = TimestepEmbedder(...)` into adaLN (`c = F.silu(self.sigma_map(sigma))`), and the sampler calls `self.model(z_t, t)`. — [dvruette/gidd gidd/models/dit.py, sampling.py](https://github.com/dvruette/gidd)
  - Self-correction: "the ability to self-correct is only acquired if some amount of uniform noise is present during training". At p_u = 0.2, generative PPL drops from about 214 to 93.3 with self-correction, and self-accuracy rises from 62.0% to 73.5%.
  - Mask-only GIDD+ reaches PPL 22.29 on OWT vs 23.36 for a compute-matched MDM. At p_u = 0.2 the best GIDD+ is 24.38.
  - The paper contains no ablation of time conditioning. — [von Rütte et al. 2025, GIDD](https://arxiv.org/abs/2503.04482)
- **SEDD:** parameterizes "the network with the total noise level instead of the time t" through an "adaLN-zero time information network". The paper text fetched does not separate this by transition type. In the Duo and BD3-LM codebases, `configs/algo/sedd.yaml` sets `time_conditioning: True`, and `bd3lms/diffusion.py` asserts it for `sedd`. — [SEDD App. C.2](https://arxiv.org/abs/2310.16834); [s-sahoo/duo](https://github.com/s-sahoo/duo); [kuleshov-group/bd3lms](https://github.com/kuleshov-group/bd3lms)
- **"Does Uniform Discrete Diffusion Need Time?"** (Hong, Lai, Hayakawa, Takida, Ye, Mitsufuji; arXiv 2609.30977, 25 Sep 2026). — [arXiv](https://arxiv.org/abs/2609.30977)
  - Theory: "the population-optimal UDM predictor is generally time-dependent", because "the model cannot directly tell whether an observed token was preserved from the clean sequence or produced by noise".
  - Under finite data, though, the empirical oracle is "nearly insensitive to time over most of the diffusion trajectory".
  - LM1B validation PPL, ordered time-variant 139M / hybrid 139M / agnostic 131M / agnostic 139M:
    - Duality: 29.99 / 29.92 / 30.32 / 29.76
    - LOO+CE: 30.15 / 29.67 / 29.18 / 28.93
    - LM1B-packed, Duality: 33.48 / 33.17 / 33.69 / 33.35
    - LM1B-packed, LOO+CE: 33.94 / 33.37 / 33.24 / 32.75
  - The OWT table came back garbled in extraction; the text calls the two "comparable". **Flag: verify the OWT numbers from the PDF.**
  - Learned Fisher sensitivity to t "rises sharply near the high-noise endpoint". A hybrid model that uses t only for t > 0.8 matches the fully time-conditioned one.
  - The paper contrasts this with masked diffusion, whose corrupted positions are explicitly marked, so the population optimum there is time-agnostic.
- Continuous-diffusion analogues:
  - Sun, Jiang, Zhao and He find that "most models exhibit graceful degradation, and in some cases, they even perform better without noise conditioning". A noise-unconditional model reaches FID 2.23 on CIFAR-10. — [arXiv 2502.13129](https://arxiv.org/abs/2502.13129)
  - Li et al. 2026 argue that t is redundant when "noisy samples from different timesteps occupy sufficiently separated regions of space". DDIM without a time input collapses on CIFAR-10 (FID 71.25 vs 4.58). — [arXiv 2604.25289](https://arxiv.org/abs/2604.25289)

### Inferences
- With uniform noise, m (how many tokens are wrong) is not observable, so t does not cancel from the posterior (see the Q0 derivation). A network can still estimate the noise level from how implausible the text looks. That estimate is good for long sequences far from t = 1. It is ambiguous near t = 1, where almost everything is noise, which matches the high-noise Fisher spike reported in 2609.30977.
- Mixed noise (GIDD p_u > 0, LLaDA2.1 T2T) inherits this: the mask count is observable, but the number of silently corrupted tokens is not.
- For us: we use mask-only noise and never edit committed tokens, so we are not in this regime. If we ever add T2T editing or uniform noise (for example, in fine-tuning), this becomes the one setting where a t (or corruption-rate) signal has theoretical backing. Even then, 2609.30977 suggests at most a high-noise-only signal.

### Gaps
- No paper isolates the effect of t specifically for mixed mask+uniform noise (GIDD). GIDD does not ablate it.
- 2609.30977 covers 131–139M models with GPT-2/BERT-scale vocabularies. Its bounds weaken for small vocabularies (K) and assume K ≫ L. Our K = 8192 and L = 512 may sit nearer the boundary. Untested.

---

## Q2. Token-to-token editing and remasking (LLaDA2.1, ReMDM, self-correction): do these use a time input?

### Takeaway
No. LLaDA2.1 (mini and flash, both `LLaDA2MoeModelLM`) trains a mixed mask+random-token ("T2T") objective on a network with no time input. ReMDM is a sampler on top of time-free MDLM and LLaDA checkpoints. Editing is driven by confidence thresholds, not by t.

### Cited Findings
- **LLaDA2.1, decoding.** Two sets are updated per step:
  - Γt = {i | x_t^i = [MASK] and pθ(v_t^i | x_t) > τmask}, the mask-to-token set.
  - ∆t = {i | x_t^i ≠ v_t^i and pθ(v_t^i | x_t) > τedit}, the token-to-token edit set.
  - Here t indexes the decoding step. It is never a network input: pθ(·|x_t) has no t. — [LLaDA2.1, arXiv 2602.08676, §2 eqs. 1–3](https://arxiv.org/abs/2602.08676) (local copy: PDF/LlaDA2_1.pdf)
- **LLaDA2.1, training.** A "unified Mixture of M2T and T2T objective" is used in both continual pre-training and SFT. In the "Editing Stream (Token-to-Token)", "The model learns to recover original tokens from random noise perturbations". A "Multi-turn Forward (MTF) data augmentation" step widens the range of editing scenarios. — [LLaDA2.1 §3.1](https://arxiv.org/abs/2602.08676)
- The LLaDA2.1-flash HF config declares the same `"architectures": ["LLaDA2MoeModelLM"]`. The modeling file was checked only for mini; flash is assumed to share it. — [huggingface.co/inclusionAI/LLaDA2.1-flash](https://huggingface.co/inclusionAI/LLaDA2.1-flash)
- The LLaDA2.1-mini HF config declares `"architectures": ["LLaDA2MoeModelLM"]`, `"model_type": "llada2_moe"`. The `modeling_llada2_moe.py` forward takes `input_ids, attention_mask, position_ids, ...` and has no timestep or sigma argument; grep for "timestep|time_emb|sigma" finds nothing. `generate()` takes `block_length=32`, `threshold=0.95` and `editing_threshold=0.9`. — [huggingface.co/inclusionAI/LLaDA2.1-mini](https://huggingface.co/inclusionAI/LLaDA2.1-mini)
- The SGLang LLaDA2 forward is `forward(self, input_ids, positions, forward_batch, input_embeds=None, ...)`, again with no time input. — [sglang python/sglang/srt/models/llada2.py](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/models/llada2.py)
- **ReMDM:**
  - It "does not require re-training xθ" and reuses MDLM OWT checkpoints and LLaDA 8B Instruct. Remasking schedules are max-capped (σt = min{η_cap, (1−α_s)/α_t}), rescaled (σt = η_rescale·σt^max) and confidence-based (ψ = the probability at which a token was last unmasked; "tokens of which the denoising model is less confident should be assigned a larger probability of remasking").
  - OWT MAUVE at T = 1024/2048/4096: ReMDM 0.403/0.610/0.656 vs MDLM 0.042/0.037/0.035. LLaDA Countdown pass@1: 46.1 vs 45.2. — [Wang et al. 2025, ReMDM](https://arxiv.org/abs/2503.00307)
  - Code: `configs/config.yaml: time_conditioning: False`. `diffusion.py` skips recomputation "if torch.allclose(xs, x) and not self.time_conditioning", which is the caching trick. — [kuleshov-group/remdm](https://github.com/kuleshov-group/remdm)
- **GIDD:** self-correction needs uniform noise in training. A mask-only model "deteriorates" under the same procedure (Table 4). GIDD does use t (see Q1). — [GIDD](https://arxiv.org/abs/2503.04482)
- **Other remasking work [snippet-only]:**
  - MDPO's "Running Confidence Remasking" is training-free. — [arXiv 2508.13148](https://arxiv.org/abs/2508.13148)
  - CoRe scores tokens by robustness to context perturbation, arguing that confidence is "short-sighted". — [arXiv 2602.04096](https://arxiv.org/abs/2602.04096)
  - "Re-evaluating Confidence Remasking" (ICML 2026) finds little or no benefit at short block lengths, and worse diversity collapse under non-greedy decoding. — [arXiv 2606.12232](https://arxiv.org/abs/2606.12232)
  - None of these mentions a time input.

### Inferences
- LLaDA2.1 is the strongest data point that a time-free network can be trained on mixed corruption with random-token noise and still learn to detect and fix wrong tokens. It is not an ablation, though: we cannot say whether t would have helped it.
- Our sampler never changes committed tokens, so the editing case does not arise in pre-training. If we add ReMDM-style remasking at inference, it needs no t: remasked positions become [MASK] again, and the mask-only argument still holds. If we add LLaDA2.1-style T2T training, see Q1.

### Gaps
- No ablation of T2T training with vs without t exists in the LLaDA2.1 report.

---

## Q3. Block diffusion (BD3-LM): per-block time conditioning, clipped schedules and variance; relevance to semi-AR decoding

### Takeaway
BD3-LM samples an independent t per block for masking and loss weighting, but the network receives no t (`time_conditioning: False`). Its main time-related lever is the training distribution of t: "clipped" mask-rate ranges chosen to minimise ELBO variance, which gives modest PPL gains.

### Cited Findings
- Algorithm 1: "Sample t1,…,tB∼𝒰[0,1]" and "∀b: x_tb^b ∼ q_tb(·|x^b)". So each block gets its own noise level. The denoiser signature `x_logits^b, K_b, V_b ← xθ^b(x_t^b, K_{1:b−1}, V_{1:b−1})` has no t argument. — [Arriola et al. 2025, BD3-LM, §3.1, Alg. 1](https://arxiv.org/abs/2503.09573)
- Code: `configs/algo/bd3lm.yaml: time_conditioning: False`, as are `mdlm.yaml` and `ar.yaml`; `sedd.yaml` is True. `diffusion.py::_process_sigma` reduces the per-block sigma with `sigma.mean(-1)`, then zeroes it when `not self.time_conditioning`. `_validate_configuration` asserts `time_conditioning` only for SEDD. — [kuleshov-group/bd3lms](https://github.com/kuleshov-group/bd3lms)
- Clipped schedules: "sample mask rates 1−αt∼𝒰[β,ω]". Very low mask rates give little learning signal, and fully masked inputs reduce to learning marginals; both raise gradient variance. β and ω are tuned by "a grid search during every validation epoch (after ∼5K gradient updates)" to minimise the variance of the NELBO estimator (§5.1–5.3, §6). — [BD3-LM](https://arxiv.org/abs/2503.09573)
- Table 2 (LM1B, PPL / Var NELBO):
  - L′ = 4: U[.5,1] 29.16/8.28 vs U[0,1] 29.23/23.65.
  - L′ = 16: U[.3,.8] 31.19/3.62 vs U[0,1] 31.33/7.39.
  - L′ = 128: U[0,.5] 31.72/1.03 vs U[0,1] 31.78/3.80.
  - Table 8, evaluated under a linear schedule: L′ = 4 with U[.45,.95] gives 29.21 (var 6.24) vs linear 30.18 (var 23.45); L′ = 16 with U[.3,.8] gives 31.12 (var 3.58) vs 31.72 (var 7.62). — [BD3-LM](https://arxiv.org/abs/2503.09573)
- Related training-distribution result: "bell-shaped time sampling" (a truncated Gaussian on t, μ = 0.5, σ = 0.1) reaches the base MDM's 1M-step NLL about 3.86× faster on LM1B-packed, about 2.32× on LM1B unpacked, and about 1.78× on OWT, at roughly 100M scale. — [Hong et al. 2026, arXiv 2605.13026](https://arxiv.org/abs/2605.13026)
- LLaDA2.0 reportedly uses a "mask ratio bandwidth" that clips sampled mask rates during SFT. **[snippet-only]** — [LLaDA2.0, arXiv 2512.15745](https://arxiv.org/abs/2512.15745)

### Inferences
- BD3-LM answers "per-block time conditioning?" directly: per-block t is used for corruption and ELBO weights only, never as a network input. Even block diffusion, where every block has a different noise level in the same forward pass, was built time-free. Each block's mask count is visible, so the Q0 argument applies block by block.
- What carries over to our 32-token semi-AR decoding is the t-sampling distribution, not t-conditioning. Our training uses one t per 512-token sequence with stratified U(0,1]. BD3-LM and 2605.13026 suggest that de-emphasising extreme t lowers variance and speeds learning. Two caveats:
  - The ELBO weight then needs an importance correction, or the objective is no longer the ELBO.
  - BD3-LM's gains are measured with block-causal training. Our model is fully bidirectional over 512 tokens, so the size of the effect may differ.

### Gaps
- BD3-LM does not compare time-conditioned vs time-free block models.

---

## Q4. Mismatch between sampled t and the realised mask fraction, and between the training t distribution and semi-AR decoding patterns

### Takeaway
A time-free model sees the true realised masking. A time-conditioned model is given a label that is (a) binomially noisy, worst at small t where the ELBO weight 1/p is largest, (b) undefined with protected or [PAD] tokens unless you choose a convention, and (c) uninformative about the spatial pattern of semi-AR decoding. That pattern (clean prefix, partly masked current block, fully masked suffix) is the real train/test mismatch. Published fixes (Dream CART, Blockwise SFT, D2F, MDPO) work on the loss or the masking pattern, not on a time input.

### Cited Findings
- **Dream CART:**
  - "since learning occurs at the token level, the actual noise experienced by each token may deviate from the global timestep t". The first of three masks "should inherently be associated with a lower noise level than subsequent tokens, as it benefits from richer contextual conditioning".
  - Fix: a per-token loss weight w(t, x_t, n) = ½ Σ_i 1[x_t^i ≠ MASK] Geo(p, |n−i|−1). This is a loss weight, not an input.
  - Dream-7B "adopts the same model configuration as Qwen2.5-7B", so it has no time input. — [Dream 7B, arXiv 2508.15487, §4.2–4.3](https://arxiv.org/abs/2508.15487) (local copy: PDF/Dream7BDiffusionModel.pdf)
- **MDPO:** "during inference, MDLMs progressively reveal the structure of the generated sequence ... by producing fewer and fewer masked tokens", whereas "this structure is ignored in training as tokens are masked at random". The fix is RL trained under the inference schedule, plus Running Confidence Remasking. It matches the previous state of the art "with 60x fewer gradient updates", with +9.6% on MATH500 and +54.2% on Countdown. — [He et al. 2025, MDPO](https://arxiv.org/abs/2508.13148)
- **Blockwise SFT [snippet-only for details]:** standard SFT creates "noisy prefixes" (training on corrupted contexts never seen at generation) and "dependency leakage" relative to block-wise decoding. The fix is one active block per step, a clean prefix, a hidden suffix, and loss only on the active block; it improves GSM8K/MATH Pass@1 under matched FLOPs. — [Sun et al. 2025, arXiv 2508.19529](https://arxiv.org/abs/2508.19529)
- **D2F [snippet-only]:** trains with block-wise monotonically increasing mask ratios and block-causal attention to match AR-like block decoding. — [arXiv 2508.09192](https://arxiv.org/abs/2508.09192)
- **LLaDA:** semi-AR block sampling beats pure low-confidence diffusion for the Instruct model (GSM8K 78.6 vs 69.4; Math 42.2 vs 31.9). The paper attributes this to "extensive EOS token padding in the SFT data", which causes "early termination in low-confidence remasking". — [LLaDA §3.2](https://arxiv.org/abs/2502.09992)
- Our own code (`dlm/diffusion.py`, `dlm/sample.py`):
  - Training draws one stratified t per 512-token Block. Each maskable token (not protected, not [PAD]) is masked i.i.d. with p(t) = (1−1e−3)t + 1e−3.
  - Sampling uses a window of [BOS] + header + prompt + up to 480 [MASK] tokens, decoded in 32-token blocks left to right. Later blocks stay fully masked in the input.

### Inferences
- **Binomial noise in t (computed).** With n ≈ 501 maskable tokens (512 − 11 header, no [PAD]):
  - SD of the realised fraction = √(p(1−p)/n) ≈ 0.022 at p = 0.5.
  - At p = 0.01 the expected number of masked tokens is about 5.0 with SD about 2.2, a relative SD of about 45%.
  - At p ≈ 1e−3 the expected count is about 0.5, so many sequences have zero masked tokens.
  - For a 32-token block, the SD at p = 0.5 is about 0.088.
  - So an explicit t is a noisy label of the noise level exactly where w(t) = p′/p is largest, and a time-free model reads the exact count instead.
- **[PAD] layout mismatch (independent of t):** training Blocks are about 22% [PAD] (fill 78.1%, per CLAUDE.md). The [PAD] tail is visible as an attention-masked region that marks where content ends. The sampling window has no [PAD] and up to 480 [MASK]. So the model never sees at training time a "long masked tail with no [PAD]" whose true content may end early. A t input cannot express this either.
- **Protected and [PAD] tokens:** a time-free model never needs to know how many positions were eligible. A t-conditioned model's t means "fraction of maskable tokens", which differs from the [MASK] density across the window. In SFT with a protected prompt, the window-level density can sit far below t.
- **Semi-AR pattern mismatch:** while block b is decoded, the global masked fraction runs from about 0.96 (first block) down to about 0.06. That range is inside the training distribution, but the pattern is not. Under i.i.d. masking, a fully clean prefix of k tokens followed by a fully masked suffix of m tokens has probability (1−p)^k p^m, which is essentially never sampled.
  - A scalar t cannot describe this pattern.
  - The earlier prototype's mapping of step s of N to round(s·T/N) told the model "uniformly scattered masks at density ≈ s/N", while the actual input was a dense masked block next to a clean prefix.
  - So a time-conditioned model gets a label that is both noisy and structurally wrong. A time-free model at least conditions on the true pattern. Whether it generalises to that pattern is an empirical question that is separate from t.
- The theoretical MDM optimum is still correct for any mask pattern, since it learns p(x_i | visible set). The risk is statistical: prefix-shaped patterns get very little training mass. The fixes in the literature (Blockwise SFT, D2F, MDPO, CART) all change the training pattern or weights.

### Gaps
- No paper directly compares time-conditioned vs time-free models under semi-AR decoding. The claim that "a time-free model handles the mismatch better" is an inference from the posterior argument, not a measured result.
- The magnitude of the prefix-pattern mismatch for our model has not been measured; see the ablation's "pattern-gap" probe.

---

## Q5. Calibration / confidence for low-confidence remasking: does time conditioning affect it?

### Takeaway
No primary source isolates the effect of time conditioning on confidence calibration. Calibration work on dLLMs is all on time-free models (LLaDA-class) and works on the sampler side.

### Cited Findings
- SGLang `LowConfidence` commits masked positions with softmax confidence above `threshold` (default 0.95), falling back to the single most confident position. LLaDA2.1 uses τmask/τedit thresholds. Both use absolute confidence. — [sglang dllm/algorithm/low_confidence.py](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/dllm/algorithm/low_confidence.py); [LLaDA2.1](https://arxiv.org/abs/2602.08676)
- ReMDM-conf uses the probability at the time of unmasking as the remasking score. — [ReMDM](https://arxiv.org/abs/2503.00307)
- **[snippet-only]:**
  - DecoCal (ACL 2026) aggregates historical predictions to keep confidence calibrated. — [ACL 2026.acl-long.545](https://aclanthology.org/2026.acl-long.545.pdf)
  - A 2026 survey recommends timestep-wise calibration curves (overconfident early, underconfident near convergence). — [arXiv 2607.13431](https://arxiv.org/abs/2607.13431)
  - CoRe argues that "inconsistent tokens frequently appear confident". — [arXiv 2602.04096](https://arxiv.org/abs/2602.04096)
  - 2606.12232 finds the value of confidence remasking depends on the setting. — [arXiv 2606.12232](https://arxiv.org/abs/2606.12232)
- Zheng et al.: 32-bit categorical sampling lowers token diversity, a confidence/sampling artefact unrelated to t. — [arXiv 2409.02908](https://arxiv.org/abs/2409.02908)

### Inferences
- Our commit rule is top-k by untempered confidence among the masked positions of the current block, all from the same forward pass. A single global t input shifts every position's logits through the same conditioning vector, so it can change the ranking only indirectly. With a top-k rule, calibration matters less than with absolute thresholds (SGLang 0.95, LLaDA2.1 τ).
- A t-conditioned model given a mismatched t (Q4) could plausibly be systematically under- or overconfident. Time-free confidence is conditioned on exactly what is visible. This is reasoning, not evidence.

### Gaps
- No paper found that measures expected calibration error (ECE) for time-conditioned vs time-free masked diffusion models. Worth including as a metric in our ablation.

---

## Q6. Small models / small data: could an explicit t ease optimisation (for example the "token-frequency / unigram plateau")?

### Takeaway
No evidence either way at small scale. The closest primary evidence suggests the marginal (unigram) solution for heavily masked inputs is learned fast, not stuck on. The proven levers for slow MDM training are the t-sampling distribution and locality, not a t input.

### Cited Findings
- Hong et al. 2026: "MDMs are known to learn substantially more slowly than ARMs". The main factor is "the locality bias of language" (predictive information is concentrated in nearby positions).
  - The base MDM reaches the optimal fully masked prediction by 10K steps: "the NLL of the vocabulary distribution exactly matches the NLL of the 10K-step MDM on fully masked sentences" (about 7.02 nats).
  - Their remedy is bell-shaped t sampling (1.78–3.86× fewer steps). Their theory assumes "the standard time-agnostic parameterization". — [arXiv 2605.13026](https://arxiv.org/abs/2605.13026)
- The time-free vs time-conditioned evidence so far:
  - MDLM, about 110M (23.05 vs 23.21) — [MDLM](https://arxiv.org/abs/2406.07524)
  - RADD small and medium (time-free better) — [RADD](https://arxiv.org/abs/2406.03736)
  - 2609.30977, 131–139M uniform models (agnostic ≈ or better) — [arXiv 2609.30977](https://arxiv.org/abs/2609.30977)
- A BabyLM-track paper uses frequency-informed masking for Zipfian imbalance in low-data MDLMs. It does not analyse a plateau. **[snippet-only]** — [arXiv 2509.05056](https://arxiv.org/abs/2509.05056)
- **Our own earlier proxy trials** (prototype notebook, MPS, 256×4 model, vocab 8k, real TinyStories, single seed, 1,000 steps), from the project file `../hyper.md`, which is local and outside the repo:
  - "time embedding on | 5.633 | no effect" vs the baseline at 5.618. `USE_TIME_EMB`: "`True` gave the same plateau (5.633 vs 5.618): not the cause".
  - The knobs that moved the plateau were "crops off (`RANDOM_LEN_PROB=0`)" at 5.327 and still falling, and "embedding init std 0.2" at 5.446 (also an untied head).
  - The unigram (token-frequency) loss in that setup was 5.70. The current pipeline's baseline is 5.92 per CLAUDE.md.
  - Single-seed, short-horizon numbers: treat them as leads, as hyper.md itself says. — local file `/Users/davidbong/Documents/DiffusionLanguageModel/hyper.md`
- Parameter cost (computed from SEDD/MDLM-style adaLN-zero with cond_dim = 128): about 10 × (128·6·512 + 6·512) ≈ 3.96M for the block modulations, about 0.13M for the final-layer modulation, and about 0.05M for the timestep MLP. Total ≈ 4.1M, about +11.6% on 35.8M. — computed; cond_dim 128 from [SEDD App. C.2](https://arxiv.org/abs/2310.16834)

### Inferences
- I found no published source for a "token-frequency plateau" in masked diffusion. The phenomenon is documented in our own logs (hyper.md, ~5.6–5.7 against a 5.70 unigram loss). There, switching the time embedding on did not move it (5.633 vs 5.618), while removing random-length crops and enlarging the embedding init did. The closest published result (2605.13026) reports that the unigram solution for fully masked inputs is reached early, at about 10K steps.
- A model can recover the mask fraction trivially: one attention head attending uniformly, with the mask-token embedding as value, outputs it. So a t input is unlikely to unlock anything the network cannot compute in its first layer.
- If a plateau appears in our runs, the stronger hypotheses are:
  - gradient variance from extreme t (fix with clipped or bell-shaped t sampling, Q3);
  - the 1/p weight at small t dominating the loss scale;
  - learning-rate or warm-up settings.
  - Not a missing time input.

### Gaps
- No published ablation was found below about 100M parameters or on TinyStories-scale data. Our own single-seed, 1,000-step proxy (hyper.md) is the only small-scale data point. It was run on the old prototype (nn.TransformerEncoder, learned positions), not the current 35.8M LLaDA-style model.
- No published paper describes the "unigram plateau". It is known only from our own logs.

---

## Q7. Self-conditioning (Analog Bits; CDCD, Plaid, SCMDM): relation to time conditioning

### Takeaway
Self-conditioning feeds the model its previous x̂0 estimate. It is an extra input like t, but it carries content information that is lost when a position stays masked, not noise-level information. It gives large, measured gains in continuous diffusion LMs and a large generation-quality gain in a 2026 MDLM adaptation. That makes it a better-motivated extra input than t, though it costs serving compatibility in the same way.

### Cited Findings
- Analog Bits introduces "Self-Conditioning and Asymmetric Time Intervals", which "lead to a significant improvement in sample quality". — [Chen, Zhang, Hinton 2022](https://arxiv.org/abs/2208.04202)
- CDCD:
  - §4.2: "We provide the timestep as an additional input, which is incorporated into the model using conditional normalisation".
  - §4.3: self-conditioning avoids predictions being "discarded, which is wasteful", and costs "10-15%" extra training time.
  - Table 1 ablation (AR-NLL / unigram entropy):
    - Self-conditioning: neither 4.781/7.224; training only 4.892/7.241; both 4.392/7.237.
    - Time warping: neither 5.091/7.308; both 4.392/7.237. — [Dieleman et al. 2022, CDCD](https://arxiv.org/abs/2211.15089)
- Plaid conditions on time by "adding a sinusoidal encoding of t to the Transformer's residual stream before the first layer". Ablations of the validation NLL bound (base 3.89):
  - no self-conditioning: 3.98
  - no learned noise schedule: 4.17
  - no learned embeddings: 4.54
  - There is no ablation of time conditioning. — [Gulrajani & Hashimoto 2023, Plaid](https://arxiv.org/abs/2305.18619)
- SCMDM (Cardei, Ta, Fioretto 2026) applies self-conditioning to MDLM as post-training:
  - OWT generative PPL (GPT2-Large judge, 1000 steps) improves from 42.89 to 23.72; test PPL from ≤23.73 to ≤23.10.
  - Parameters grow from 169.6M to 209.4M (+23%) with concatenation fusion. An additive variant also exists.
  - The paper makes no statement relating self-conditioning to time. — [arXiv 2604.26985](https://arxiv.org/abs/2604.26985)

### Inferences
- In masked diffusion, t is redundant given x_t (Q0), but the previous step's distribution over a still-masked position is not: the mask token erases it. So self-conditioning targets real information loss and time conditioning does not.
- For our sampler, which commits tokens and never revisits them, the "lost" information is the soft predictions on uncommitted positions of the current and later blocks. Self-conditioning could help there, at the cost of a second input that llama.cpp, SGLang and dInfer do not support (Q9).

### Gaps
- No small-scale (<50M) self-conditioned MDLM result was found.

---

## Q8. Continuous / embedding diffusion LMs (Diffusion-LM, CDCD, Plaid): why is time conditioning standard there?

### Takeaway
In Gaussian embedding diffusion every position is corrupted by continuous noise of unknown magnitude. Nothing marks which positions are noisy or by how much, so the noise level is not observable in the way the mask count is. Every such LM conditions on t. Recent image-domain work shows that t can often be inferred from high-dimensional inputs, but deterministic samplers can fail without it.

### Cited Findings
- CDCD gives "the timestep as an additional input" via conditional normalisation (§4.2), and uses time warping (learned CDF of loss over t) to focus training on informative noise levels. Without time warping, AR-NLL degrades from 4.392 to 5.091. — [CDCD](https://arxiv.org/abs/2211.15089)
- Plaid adds a sinusoidal t encoding to the residual stream and scales inputs by √(1+σ²(t)). It learns σ²(t), noting the VLB "is invariant to the value of σ²(t) except at t=0 and t=1". — [Plaid](https://arxiv.org/abs/2305.18619)
- Continuous-domain evidence that t can be inferred: 2502.13129 shows "graceful degradation" and FID 2.23 without noise conditioning. 2604.25289 shows DDIM without t collapsing (CIFAR-10 FID 71.25 vs 4.58) unless the noise schedule makes the noise level geometrically identifiable. — [arXiv 2502.13129](https://arxiv.org/abs/2502.13129); [arXiv 2604.25289](https://arxiv.org/abs/2604.25289)
- Diffusion-LM uses a time-conditioned Transformer denoiser. **[unverified in this pass]** — [Li et al. 2022](https://arxiv.org/abs/2205.14217)

### Inferences
- The difference is observability. A [MASK] token is a perfect per-position noise indicator. Gaussian-perturbed embeddings carry only a statistical hint (norm or shell radius) that is ambiguous for single tokens and at high noise. Uniform discrete noise (Q1) sits in between, and its empirical behaviour (t mostly unnecessary except near t = 1) matches that middle position.

### Gaps
- Diffusion-LM's exact conditioning mechanism was not re-checked.

---

## Q9. Serving: would a time input break SGLang dLLM mode, dInfer, or llama.cpp `llama-diffusion-cli`?

### Takeaway
Yes. In all three engines the model forward takes token IDs and positions only, and t exists only inside the sampler to decide how many tokens to commit. A time-input network would need custom engine changes. Separately, our current time-free dense model is not plug-and-play in SGLang either, because SGLang's dLLM mode uses a hard-coded architecture whitelist.

### Cited Findings
- **llama.cpp:**
  - `examples/diffusion/diffusion.cpp` computes `t = 1 − step/total_steps·(1−eps)`, `s = …`, `p_transfer = 1 − s/t` only to choose the number of tokens to transfer (`DIFFUSION_TRANSFER_SCHEDULE_TIMESTEP_BASED`). The model call is `llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)` on a token batch with `llama_set_causal_attn(ctx, false)`.
  - The code asserts `params.steps % num_blocks == 0` for block scheduling.
  - `diffusion-cli.cpp` asserts that a mask token exists (`GGML_ASSERT(mask_token_id != LLAMA_TOKEN_NULL)`), requires either `eps` or `block_length` but not both, and reads `diffusion.shift_logits` from GGUF metadata, **defaulting to true when it is absent**. — [llama.cpp examples/diffusion](https://github.com/ggml-org/llama.cpp/tree/master/examples/diffusion)
  - The README documents Dream (`--diffusion-eps`, `--diffusion-algorithm 3`), LLaDA (`--diffusion-block-length 32`) and RND1. The default algorithm (4) is "Confidence-based selection". No time input is documented. — [README](https://github.com/ggml-org/llama.cpp/blob/master/examples/diffusion/README.md)
- **SGLang:**
  - `dllm/config.py` defines `DLLM_PARAMS = {"LLaDA2MoeModelLM": {"block_size": 32, "mask_id": 156895}, "SDARForCausalLM": {...4...}, "SDARMoeForCausalLM": {...}, "DiffusionGemmaForBlockDiffusion": {...}}` plus a NemotronLabsDiffusionModel special case. Any other architecture raises `RuntimeError(f"Unknown diffusion LLM: {arch}")`.
  - Algorithms are in `dllm/algorithm/` (low_confidence, joint_threshold, joint_threshold_indel, gemma4_renoise, nemotron_fast_diffuser).
  - The model forward is `(input_ids, positions, forward_batch, ...)`. — [sglang srt/dllm/config.py](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/dllm/config.py); [models/llada2.py](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/models/llada2.py)
  - The launch blog says dLLM support reuses chunked prefill and streams per block. **[snippet-only]** — [LMSYS blog 2025-12-19](https://lmsys.org/blog/2025-12-19-diffusion-llm)
- **dInfer:** the README lists LLaDA (8B Base/Instruct, 1.5), LLaDA-MoE and LLaDA2.0. It offers a threshold parallel decoder, `--block_length` 32/64, and `--cache prefix|dual`; `--use_bd` (block diffusion) is LLaDA2-only. No timestep input is mentioned. — [inclusionAI/dInfer README](https://github.com/inclusionAI/dInfer)
- **Caching:** time-free models can skip recomputation when x_t has not changed (RADD; MDLM ×2; ReMDM code). Our sampler's "Steps that commit nothing skip the model call" relies on the same property. — [RADD](https://arxiv.org/abs/2406.03736); [MDLM](https://arxiv.org/abs/2406.07524)

### Inferences
- A time input has no slot in llama.cpp's `llama_batch` or SGLang's `ForwardBatch` model interface. Adding one means forking the model code and the sampler loop, and tracking which t to pass per block.
- Concrete hazard even without t: when exporting our LLaDA-style (non-shifted) model to GGUF, `diffusion.shift_logits` must be written as false. Otherwise llama.cpp's default of true applies Dream-style shifted logits and silently degrades output. (The mapping of our architecture onto llama.cpp's LLaDA loader is **[unverified]**.)
- dInfer's dense-LLaDA path is the closest fit for our architecture **[unverified beyond README]**. SGLang would need a new `DLLM_PARAMS` entry and model class even for the time-free model.

### Gaps
- I did not verify whether llama.cpp's GGUF converter accepts a custom LLaDA-like checkpoint with tied embeddings and our vocabulary/header conventions.

---

## Q10. Implications for our model, and an ablation design

### Takeaway
Keep the model time-free. For our setup (mask-only noise, protected header and [PAD] never masked, commit-only semi-AR sampler) the posterior argument, the MDLM/RADD/BD3-LM/LLaDA practice, the serving engines and the caching speed-up all point the same way. An explicit t would be a noisy, structurally misleading label (Q4) costing about +11.6% parameters. A time-input ablation is low priority. The levers with evidence behind them are the t-sampling distribution, block-structured masking, and possibly self-conditioning. If the team still wants a t ablation, run it as designed below.

### Cited Findings
- No time input is needed for mask-only noise: [LLaDA A.1](https://arxiv.org/abs/2502.09992), [RADD](https://arxiv.org/abs/2406.03736), [MDLM Table 12](https://arxiv.org/abs/2406.07524), [BD3-LM code](https://github.com/kuleshov-group/bd3lms).
- t matters (in theory, and only near t → 1 in practice) only once unmarked corruption is added: [arXiv 2609.30977](https://arxiv.org/abs/2609.30977), [UDLM scripts](https://github.com/kuleshov-group/discrete-diffusion-guidance), [Duo configs](https://github.com/s-sahoo/duo).
- Levers with measured gains:
  - clipped t ranges: [BD3-LM Tables 2/8](https://arxiv.org/abs/2503.09573)
  - bell-shaped t: [arXiv 2605.13026](https://arxiv.org/abs/2605.13026)
  - block-aligned training: [Blockwise SFT](https://arxiv.org/abs/2508.19529) [snippet-only], [MDPO](https://arxiv.org/abs/2508.13148)
  - per-token loss reweighting: [Dream CART](https://arxiv.org/abs/2508.15487)
  - self-conditioning: [SCMDM](https://arxiv.org/abs/2604.26985)
- Our own prototype proxy: time embedding on 5.633 vs off 5.618 (single seed, 1,000 steps, on the plateau). — local `../hyper.md`
- Serving engines expect token-only forwards: [llama.cpp](https://github.com/ggml-org/llama.cpp/tree/master/examples/diffusion), [SGLang](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/dllm/config.py), [dInfer](https://github.com/inclusionAI/dInfer).

### Inferences
- **What changed from the earlier prototype.** The learned timestep table (diffusion_steps+1 entries), together with the mapping of sampling step s/N to round(s·T/N), gave the model a quantised global t. During 32-token semi-AR decoding that t describes neither the local masking density nor the clean-prefix/masked-suffix layout. Dropping it removes a source of train/test mismatch rather than information.
- **Risks that do remain**, none of which t fixes:
  1. The prefix-pattern mismatch (Q4).
  2. High-variance gradients from extreme t, made worse by w = p′/p ≈ 1/t at small t, where only 0–5 tokens are masked.
  3. Fast-path assumptions in export, such as `shift_logits`.
- **When to revisit:** if we add T2T editing or uniform noise (LLaDA2.1/GIDD-style), a high-noise-only t or corruption-rate signal becomes theoretically justified (2609.30977's hybrid with t > 0.8). Even then LLaDA2.1 shows it can be done without one.

**Ablation design (only if warranted; recommended as a short, cheap study):**

- **Arms** (same 35.8M backbone, same data order, same LR schedule and token budget; 3 seeds each; about 25–33% of the full token budget is enough to see effects at this scale):
  - **A — Baseline:** time-free, stratified U(0,1] t, linear p(t), ELBO weight p′/p.
  - **B — adaLN-zero on sampled t:** sinusoidal(t) → MLP (cond_dim 128) → zero-initialised shift/scale/gate per block plus a final layer, giving about +4.1M parameters. Also report a parameter-matched A+ (width or depth increased by about 4M) so capacity is not confounded.
  - **C — adaLN-zero on the realised fraction m/n**, computed over maskable positions per sequence. At sampling time, define n as every non-protected, non-prompt position in the window, i.e. the whole generated region of up to 480 tokens. Note that this gives a different m/n trajectory from training, because training n excludes about 22% [PAD]. This separates "does an explicit noise signal ease optimisation?" (C vs A) from "does a noisy t label hurt?" (B vs C).
  - **D — Time-free with a better t distribution:** clipped U[0.05, 0.95] or bell-shaped (μ 0.5, σ 0.1–0.2), with importance-corrected weights so the ELBO is kept. This is the evidence-backed alternative.
  - **E (optional) — Time-free with a structured-masking mixture:** for example, 25% of sequences use clean prefix + i.i.d.-masked 32-token block + fully masked suffix. This targets the actual semi-AR mismatch.
- **Sampling-time t for B (a variable in itself):** (i) global realised mask fraction of the window; (ii) the old step mapping s/N; (iii) block-local fraction. C always receives the realised global fraction. Report B under all three.
- **Metrics:**
  1. Validation NELBO and per-t NLL on a fixed grid of 20 t values (2609.30977 found differences concentrate near t → 1).
  2. "Pattern-gap" NLL: NLL of the current block's tokens under semi-AR-shaped masks minus NLL under i.i.d. masks with the same mask count. This measures the Q4 mismatch directly.
  3. Generative PPL of 500 semi-AR samples (32-token blocks, default temperature 0.8 and greedy) under a fixed reference LM, plus unigram entropy and the repetition/collapse warning rate.
  4. ECE / reliability diagram of committed-token confidence under real semi-AR decoding.
  5. A t-shuffle probe for B/C: evaluate with t replaced by a random value. If NLL barely moves, the model ignores t.
  6. Wall-clock per sample, with A/D/E keeping the skip-unchanged caching.
- **Decision rule:** adopt a time input only if B or C beats A+ by more than 2× the seed-to-seed SD on both validation NELBO and semi-AR generative PPL, without hurting ECE or entropy. Otherwise keep time-free and adopt D/E if they win.
- **Cheaper first step:** train a linear probe on frozen layer-1 hidden states of the first finished 35.8M pre-training run to predict m/n. Use `checkpoints/pretrain_base/final` or `pretrain_cosine/final` once it exists; the 600-step tiny model is not informative. A high R² shows the model already infers the noise level internally, which makes B/C unlikely to help.

### Gaps
- All numbers above come from 100M–100B-scale models on OWT, LM1B or proprietary data. No result at 36M on TinyStories exists. The ablation is the only way to get scale-specific evidence.
- The size of the prefix-pattern mismatch for our model is unknown until metric 2 is measured.
