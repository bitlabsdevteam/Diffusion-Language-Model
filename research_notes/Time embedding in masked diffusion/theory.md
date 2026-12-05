# Time conditioning in masked (absorbing-state) discrete diffusion LMs: theory and primary-source evidence

Context for the reader: our model is a 35.8M-parameter LLaDA-style bidirectional Transformer with no time input. It is trained on TinyStories with continuous t in (0,1], mask rate p(t) = (1-1e-3)t + 1e-3 (cosine ablation sin(pi t/2)), stratified t, and ELBO weight p'/p. Notation: alpha_t = 1 - p(t) is the probability that a token is *unmasked*, so p'/p = -alpha'_t/(1-alpha_t). That is exactly the weight in MDLM Eq. 12 and MD4 Eq. 4, and it is RADD's 1/lambda after its change of variable (see Q7).

Verification method: arXiv HTML pages were fetched on 2026-12-04, and the key sentences were confirmed by grepping the raw HTML text. Text marked **[verified verbatim]** was matched character-for-character after HTML stripping. Paraphrases are labelled. The LLaDA quotes come from the local PDF (`/Users/davidbong/Documents/DiffusionLanguageModel/PDF/LLDM_DiffusionModel.pdf`, pp. 19-20) and are also verbatim.

---

## Q1. The formal argument: why the optimal denoiser of absorbing-state diffusion is time-independent

### Takeaway
In masked diffusion each token is masked independently of its value, and an unmasked token always equals its clean value. So the posterior over a masked token given x_t is p_data(x0^i | unmasked tokens of x_t), for every t. The time t (and even the number of masks) carries no extra information about x0 once x_t is observed. Every t-dependence in the reverse process sits in analytic scalars (schedule ratios such as (t-s)/t, or e^{-sigma}/(1-e^{-sigma})) that are known in closed form and need not be learned.

### Cited Findings
- **Sketch of the argument (Zheng et al., App. C.2, Eq. 20-21).** They show the NELBO-optimal network is the posterior mean: "the optimal θ∗ satisfies μθ∗(l)(xt,t) = E_{q0|t(x0|xt)}[e_{x0(l)}]" (Eq. 20). They then add, [verified verbatim]: "This expression is similar to continuous diffusion, where the optimal data predictor is μθ∗(xt,t)=E_{q0|t(x0|xt)}[x0]. The key difference is that, the posterior q0|t(x0|xt) in MDMs only depends on xt and is irrelevant to the time t." Eq. 21 writes q_{0|t}(x0|xt) as q0(x0) E_{pt(nt)}[q̃_{nt|0}(xt|x0)] / Σ_{x0} q0(x0) E_{pt(nt)}[q̃_{nt|0}(xt|x0)]. For a given xt, n_t is fixed and equals the number of masks in xt, so every t-dependent factor cancels between numerator and denominator. — [Zheng et al. 2024, arXiv 2409.02908](https://arxiv.org/html/2409.02908)
- **Proposition 3.2 (Optimal Masked Diffusion Model).** The minimiser satisfies "μθ∗(l)(x,t) = E_{q̃0|N(x)(x0|x)}[e_{x0(l)}] (9) where N(x) is a deterministic function that counts the number of masked tokens in x … From the above expression, the optimal MDM is irrelevant to the time variable, justifying the feasibility of removing the time input." [verified verbatim] — [Zheng et al. 2024, Sec. 3.2](https://arxiv.org/html/2409.02908)
- **RADD Theorem 1 (Sec. 3.1, proof App. B).** For absorbing diffusion with total noise σ̄(t), the concrete score at a masked position, for x̂ ≠ [M], is
  p_t(x_t with x_t^i → x̂) / p_t(x_t) = [e^{−σ̄(t)} / (1 − e^{−σ̄(t)})] · p_0(x̂ | x_t^UM).
  This is "a time-independent conditional distribution at time zero multiplied by an analytic time-dependent term" (WebFetch-quoted; formula confirmed in the Eq. 3.5 text). In the proof, App. B Prop. 1 factorises the joint distribution p_t(x_t) into an analytic time-only term and "a … joint distribution of clean data p0(x_t^UM) independent of time" (paraphrase plus short quote via WebFetch). — [Ou et al. 2024 (RADD), arXiv 2406.03736](https://arxiv.org/html/2406.03736)
- **RADD reparameterisation, Eq. 3.3.** "c_θ(x_t)[i, x̂_t^i] = q_θ(x̂_t^i | x_t^UM) ≈ p_0(x̂_t^i | x_t^UM)". RADD "employs a time-independent network c_θ(x_t)". [verified verbatim for Eq. 3.3] — [RADD Sec. 3.1](https://arxiv.org/html/2406.03736)
- **LLaDA App. A.1, Eq. 10-11 (local PDF p. 20).** The reverse kernel is q_{s|t}(x_s^i|x_t) = (t−s)/t · q_{0|t}(x_s^i|x_t) when x_t^i = M, x_s^i ≠ M; it is s/t for staying masked and 1 for already-unmasked tokens (Eq. 10). Then: "As proven in [20], an equivalent yet time-free parameterization can be derived as: q0|t(x_s^i|x_t) = p_data(x_0^i|x_t^UM), ∀i such that x_t^i = M, (11) where x_t^UM denotes the collection of unmasked tokens in x_t, which is identical to the corresponding tokens in the original data x0 since unmasked tokens are solely determined by x0 and are independent of time t. Intuitively, this implies that estimating the data prediction function is equivalent to estimating the conditional distributions on clean data, which is time-invariant. Consequently, the time t need not be provided as input to the parametric model." Reference [20] in LLaDA's bibliography is Ou et al., arXiv 2406.03736 (RADD). [verified verbatim from local PDF] — [Nie et al. 2025 (LLaDA), arXiv 2502.09992](https://arxiv.org/abs/2502.09992)
- **MD4 credits RADD.** "In fact, we can select a time-invariant parametrization μθ(xt,t)=μθ(xt) as [36] showed that p(x0|xt) given xt=x is identical for any t." [verified verbatim]. MD4's [36] is Ou et al., arXiv 2406.03736. — [Shi et al. 2024 (MD4), Sec. 3, arXiv 2406.04329](https://arxiv.org/html/2406.04329)

### Inferences
- The argument needs only two properties: (i) the mask/keep decision is independent of the token's value, and (ii) unmasked tokens equal x0. Neither depends on the schedule's functional form, so time-independence holds for linear, cosine, or any monotone alpha_t, including our p(t) = (1−1e-3)t + 1e-3. The 1e-3 floor changes nothing either: for a given x_t, the factor p(t)^{#masked}(1−p(t))^{#unmasked} is common to every candidate x0 consistent with x_t and cancels.
- Consequence for us: a time embedding gives the Bayes-optimal predictor **no information** it lacks. Any benefit must come from optimisation or capacity effects, such as helping a finite network calibrate its confidence by noise level. It cannot come from information about x0.

### Gaps
- The full text of RADD Appendix B was not read verbatim; the proof steps above come from a WebFetch summary.

---

## Q2. RADD (Ou et al. 2024): what is proved, what they say about removing time, and speed/quality numbers

### Takeaway
RADD proves the factorisation (score = analytic scalar × clean-data conditional). It removes all time-conditioning modules from the SEDD architecture and finds the time-free model matches or beats time-conditioned SEDD on zero-shot perplexity. It also gains about 2.5-3× sampling speed at large step counts by caching. The comparison with SEDD is not a perfectly clean single-variable ablation.

### Cited Findings
- **Architecture change.** "In practice, we make a minimal modification of the score network in SEDD (Lou et al., 2024) for simplicity and fairness as shown in Fig. 1. Specifically, we remove the time-conditioning input, reducing the architecture to a form similar to the standard GPT model, with softmax as the final activation." [verified verbatim]. App. J.1: the model "excludes all parts related to time conditioning (i.e., TimeEmbedding, adaLN-zero block (Peebles and Xie, 2023a))" (WebFetch-quoted). — [RADD Sec. 3.1, App. J.1](https://arxiv.org/html/2406.03736)
- **Ablation statement (Sec. 4.3).** "For the absorbing diffusion, the perplexity of the scaled version of SEDD outperforms its unscaled version, which matches our theoretical discovery in Theorem 1. Secondly, under the same DSE loss and similar parameter counts, we observed that the RADD-DSE model without time-conditioning outperforms the SEDD-Scale model with time-conditioning. This ablation validates our analysis in Section 3.1, indicating that time-conditioning is unnecessary for absorbing discrete diffusion models." [verified verbatim] — [RADD Sec. 4.3](https://arxiv.org/html/2406.03736)
- **Zero-shot perplexity, Table 1 (small, GPT-2 scale, trained on OWT).** Columns are LAMBADA / WikiText2 / PTB / WikiText103 / 1BW. SEDD-Scale (time-conditioned): 50.92 / 41.84 / 114.24 / 40.62 / 79.29. RADD-DSE (no time): 49.57 / 38.83 / 111.74 / 37.46 / 72.35. RADD-λ-DCE: 51.70 / 39.98 / 107.85 / 37.98 / 72.99. — [RADD Table 1](https://arxiv.org/html/2406.03736) (numbers via WebFetch)
- **Table 2 (medium).** SEDD-Scale: 42.77 / 31.04 / 87.12 / 29.98 / 61.19. RADD-DSE: 42.30 / 29.17 / 75.16 / 28.03 / 57.45. — [RADD Table 2](https://arxiv.org/html/2406.03736) (via WebFetch)
- **Caveat on the ablation.** RADD's "SEDD-Scale" rows are identical to SEDD's published "SEDD Absorb" upper bounds: small 50.92 / 41.84 / 114.24 / 40.62 / 79.29 and medium 42.77 / 31.04 / 87.12 / 29.98 / 61.19. — [SEDD Table 1](https://arxiv.org/html/2310.16834). This suggests RADD reused SEDD's numbers rather than retraining under identical seeds and settings. Removing adaLN-zero also changes the parameter count; RADD says "similar parameter counts".
- **Caching argument (Sec. 3.2).** With a time-independent c_θ, the network output can be reused whenever x_t is unchanged between steps. "However, since SEDD is conditioned on time, it does not support this caching strategy for reducing NFEs." Expected NFEs with n uniform steps and length l: E-NFEs(n) = n(1 − (1 − 1/n)^l) (Eq. 3.4). — [RADD Sec. 3.2](https://arxiv.org/html/2406.03736) (via WebFetch)
- **Measured speed-up (App. J.4, current arXiv version v4, 23 Mar 2026).** "RADD achieved a speed-up of up to 2.5 to 3 times with large sampling steps, as shown in Table 3. … Even with 1024 sampling steps (equal to sequence length), the cache strategy still enables about 1.5 times acceleration." [verified verbatim]. Table 3 (fp64, batch 16, seconds per sample at 32 / 64 / 128 / 256 / 512 / 1024 / 2048 / 4096 steps):
  - SEDD-medium time: 0.52 / 0.99 / 1.91 / 3.78 / 7.49 / 14.93 / 29.82 / 59.56
  - RADD-medium time: 0.45 / 0.80 / 1.54 / 2.96 / 5.32 / 8.39 / 12.28 / 18.20
  - SEDD-medium gen PPL: 159 / 113 / 94 / 87 / 84 / 86 / 82 / 81
  - RADD-medium gen PPL: 158 / 113 / 96 / 89 / 84 / 83 / 81 / 81

  Quality matches at every step count. — [RADD App. J.4 Table 3](https://arxiv.org/html/2406.03736) (table via WebFetch). Arithmetic on Table 3 gives 14.93/8.39 ≈ 1.8× at 1024 steps, 2.4× at 2048, and 3.3× at 4096. The text's "about 1.5 times" at 1024 is therefore conservative relative to its own table.
- **fp32 vs fp64 (Table 4, fp32).** SEDD gen PPL at the same step counts is 125 / 85 / 62 / 51 / 41 / 34 / 27 / 22; RADD is 126 / 84 / 63 / 51 / 41 / 33 / 27 / 22. Quote: "For large sampling steps, perplexity converges under fp64 precision but continues to decrease under fp32 precision. This discrepancy is due to precision errors in fp32, which effectively function as a form of annealing, resulting in deceptively lower perplexity values (Zheng et al., 2024)." [second sentence verified verbatim] — [RADD App. J.4](https://arxiv.org/html/2406.03736)
- **Loss equivalences (Sec. 3.3, Eq. 3.5-3.8).** The DSE (score-entropy) loss is shown equivalent to t-DCE (Eq. 3.5):
  L_{t-DCE}^T(x0) = ∫_0^T E_{x_t}[ Σ_{x_t^i=[M]} −σ(t) · e^{−σ̄(t)}/(1−e^{−σ̄(t)}) · log( e^{−σ̄(t)}/(1−e^{−σ̄(t)}) · q_θ(x0^i | x_t^UM) ) ] dt
  [verified verbatim from HTML]. The change of variable λ(t) = 1 − e^{−σ̄(t)} ("the probability of a token being masked", verified) turns this into the λ-DCE loss with weight 1/λ. Theorem 2 states that the absorbing objective "is equivalent to any-order autoregressive objective … when the final total noise level σ̄(T)→+∞" (via WebFetch). — [RADD Sec. 3.3](https://arxiv.org/html/2406.03736)
- **Versions.** v1 6 Jun 2024, v2 6 Jul 2024, v3 11 Feb 2025, v4 23 Mar 2026. No venue is shown on the arXiv abstract page. — [arXiv abs 2406.03736](https://arxiv.org/abs/2406.03736)

### Inferences
- The scalar e^{−σ̄}/(1−e^{−σ̄}) is the whole of the score's t-dependence. In t-DCE the log of that scalar is a constant with respect to θ, so the only θ-dependent part is a weighted cross-entropy on q_θ(x0^i | x_t^UM). That is exactly the "MLM loss with a time weight" we train.
- RADD's evidence that removing time costs nothing is real: it holds across five benchmarks and two sizes. It is confounded, though, by reused baseline numbers and a changed parameter count. MDLM's Table 12 (Q4) is the cleaner single-variable test.

### Gaps
- An earlier RADD version reportedly said "up to 3.5 times faster" in its abstract. I did not verify this against v1-v3 and do not rely on it. The current v4 text says 2.5-3×.
- The full verbatim text of RADD Theorem 1 was not extracted. The formula above was cross-checked against Eq. 3.5, which uses the same scalar.

---

## Q3. Zheng et al. 2024: time-agnostic MDMs, the first-hitting sampler, and the float32 Gumbel issue

### Takeaway
Zheng et al. prove the optimal MDM is time-independent, and they rewrite the NELBO as a sum over the *number of masked tokens*. They find time-conditioned and time-free networks perform about the same; adding time gives a "slight", "negligible" improvement. Their first-hitting sampler is exact and up to 20× faster. Their most consequential finding is that float32 Gumbel-max categorical sampling truncates the Gumbel tail, which lowers the effective temperature. This made earlier MDM generative-perplexity numbers look much better than they were. Generative perplexity must be reported with entropy and computed with fp64 sampling.

### Cited Findings
- **Abstract claim.** "both training and sampling of MDMs are theoretically free from the time variable" (via WebFetch). — [Zheng et al., arXiv 2409.02908](https://arxiv.org/html/2409.02908)
- **Masked ratio vs t (Sec. 3.1).** "under the best-performing linear schedule α_t = 1 − t in MDMs (Lou et al., 2023; Shi et al., 2024; Sahoo et al., 2024), the mode of t is (n−1)/(L−1), close to the masked ratio n/L. Therefore, the time variable t can be seen as a continuous relaxation and smoothing of the masked ratio, and we can directly condition the network on the discretely distributed masked ratio instead of the continuous time while yielding similar performance (Appendix J.1)." [verified verbatim]. — [Zheng Sec. 3.1](https://arxiv.org/html/2409.02908)
- **Prop. 3.1 (discrete NELBO).** The sequence NELBO is rewritten as a sum over n ∈ {1..L} masked tokens with a time-agnostic network μ̄_θ(x). "Eqn. (7) can serve as a NELBO of masked models in a straightforward way: uniformly choose the number of masked tokens n from {1,…,L}, uniformly mask n random t[okens]…" [verified verbatim up to the truncation]. The proposition assumes α_0 = 1 and α_1 = 0 (via WebFetch). — [Zheng Sec. 3.1](https://arxiv.org/html/2409.02908)
- **Weights do not change the optimum (Sec. 3.2).** "Besides, it can be extended to a general weighted cross-entropy loss L_w(L) = −Σ_{n=1}^L w_n E[Σ_{l: x_n(l)=m} e_{x0(l)}ᵀ log μθ(l)(x_n)] of masked models. L_w(L) with arbitrary positive weights w > 0 yields the same optimal solution as Eqn. (9)…" [verified verbatim]. — [Zheng Sec. 3.2](https://arxiv.org/html/2409.02908)
- **Ablation: time vs no time (App. J.1.1, Fig. 11).** "Providing the network with extra conditions as auxiliary information may potentially facilitate the training process. As shown in Figure 11, all variants exhibit similar performance in both training and validation. Adding the time condition provides a slight improvement over the time-independent network, and the discrete ELBO performs marginally worse than the continuous-time ELBO. However, these differences are negligible. The low-discrepancy sampler notably reduces the variance in training loss, though the validation perplexity curve remains relatively stable, likely due to the smoothing effect of the EMA." [verified verbatim] — [Zheng App. J.1](https://arxiv.org/html/2409.02908)
- **Sampling (App. H.4).** "Although the pretrained MDLM model is claimed to be time-independent, we find that adding the time condition slightly improves performance in our sampler." [verified verbatim] — [Zheng App. H.4](https://arxiv.org/html/2409.02908)
- **Caching does not strictly need time-independence (footnote 4).** "In our practice, the time-dependent network also exhibits no performance degradation with the caching strategy, so this assumption is unnecessary." [verified verbatim]. The same passage says: "As the sequence changes at most L times during sampling, the number of function evaluations (NFE) can be reduced to no more than L." — [Zheng Sec. 4](https://arxiv.org/html/2409.02908)
- **First-hitting sampler (Sec. 4.2, Prop. 4.1, Eq. 11, Alg. 1).** Tokens are unmasked one at a time. The next unmasking time is sampled analytically as τ_{n−1} = α^{−1}(1 − u_n^{1/n}(1 − α_{τ_n})) with u_n ~ U(0,1). A masked position is then picked uniformly and its token sampled. The sampler "is theoretically equivalent as simulating the continuous-time reverse Markov" process. The abstract claims a "20× speedup", and Sec. 6.1 says "up to 20× faster". Footnote 9 cautions the gain "may not be as large as 20x in other settings". — [Zheng Sec. 4.2, 6.1](https://arxiv.org/html/2409.02908) (via WebFetch)
- **Float32 Gumbel truncation (Sec. 5.2-5.3).** With Gumbel-max sampling, g = −log(−log u), and u is drawn in float32, so "the sample g instead follows a truncated Gumbel distribution." Table 1 gives the maximum Gumbel value as about 16.6355 in float32 versus 36.7368 in float64. Prop. 5.2 shows the truncated sampler reweights class probabilities, which "creates an effect similar to lowering the temperature". Abstract: "We show that it lowers the effective temperature both theoretically and empirically". — [Zheng Sec. 5](https://arxiv.org/html/2409.02908) (via WebFetch)
- **Table 2 (8 samples, 2048 steps).**

  | Precision | Gen PPL | Entropy |
  |---|---|---|
  | 32-bit | 31.24 | 5.17 |
  | 64-bit | 126.11 | 5.66 |
  | 64-bit + truncation | 28.64 | 5.12 |

  With the buggy fp32 sampler, "the entropy is always lower and keeps decreasing" as the step count grows. After the fix, "the entropy returns to a normal level (5.60∼5.70) for all models". "The true generative perplexity of MDMs is revealed to be around 100, significantly lagging behind that of counterpart ARMs (<40)." Sec. 7: "Our findings challenge earlier claims that MDMs can surpass ARMs in text generation." — [Zheng Sec. 5-7](https://arxiv.org/html/2409.02908) (via WebFetch)
- **Independent confirmation.** RADD's later version adopts fp64 Gumbel sampling and attributes the fp32 "annealing" to Zheng et al. (see Q2). MD4 independently notes that "the JAX implementation of categorical sampling implicitly truncates small probabilities, creating a similar effect to top-p sampling. See App. G for details." [verified verbatim] — [MD4 Sec. 4](https://arxiv.org/html/2406.04329)

### Inferences
- On the "mode of t" sentence: this is my reading, not a quote. With α_t = 1−t, the ELBO's 1/t weight and uniform t, the distribution of t given n masked tokens is Beta(n, L−n+1), whose mode is (n−1)/(L−1). Without the weight it would be Beta(n+1, L−n+1), with mode n/L. Zheng's appendix proof was not read, so this is unverified.
- For our evaluation: generative perplexity from an MDM sampler using float32 (or bf16/fp16) Gumbel noise or `torch.multinomial` is biased low, and the bias grows with the number of steps. Any with-vs-without time-embedding comparison on generative perplexity must (a) use fp64 Gumbel or an equivalent exact sampler, (b) report unigram entropy alongside, and (c) prefer validation ELBO/perplexity as the primary metric. Otherwise a time embedding could appear to "help" only because it shifts the model's confidence, and with it the effective temperature.
- Zheng is the only source that reports a positive (if "negligible") effect of adding time, in both training (J.1) and sampling (H.4). This is the best evidence in favour of a time embedding, and it is small.

### Gaps
- The numbers behind Fig. 11 (with/without time, masked-ratio conditioning) are given only as a plot. No numeric values could be extracted, so the size of the "slight improvement" is unquantified.
- The per-model corrected gen-PPL values (Sec. 6.1, Fig. 9) are only in figures.

---

## Q4. MDLM (Sahoo et al. 2024): do they condition on time, and their time-conditioning ablation

### Takeaway
MDLM's main formulation writes x_θ(z_t, t), but the released code defaults to `time_conditioning: False`. The paper reports a clean OWT ablation: **23.21 PPL with time conditioning vs 23.05 without** (Table 12), with the comment that time conditioning "has minimal impact". MDLM also proves and empirically confirms that the continuous-time NELBO is invariant to the schedule's functional form, while the variance depends on it.

### Cited Findings
- **Omitting t.** "We can also omit explicit dependence of x_θ on time t, which simplifies sampling, yielding a 2x inference speed-up" (Sec. 3.2.2, via WebFetch). Sec. 5.1: "On OWT, we train with and without time step conditioning." "models trained with and without time conditioning attain similar perplexities on OWT" (verified). — [Sahoo et al. 2024 (MDLM), arXiv 2406.07524](https://arxiv.org/html/2406.07524)
- **Table 12 (Suppl. E.5), verbatim.** "We observe that time-conditioning has minimal impact on perplexity. Training is performed over 1M steps on OWT (which corresponds to 524B tokens). Table 12: Ablation on time-conditioning in MDLM on OWT. Method PPL MDLM w/ time-conditioning 23.21 MDLM w/o time-conditioning 23.05" [verified verbatim]. These are OWT test-perplexity bounds, and the **time-free model is slightly better**. — [MDLM Suppl. E.5](https://arxiv.org/html/2406.07524)
- **Continuous-time NELBO (Eq. 12, Sec. 3.4).** L^∞_NELBO = E_q ∫_0^1 [α'_t/(1−α_t)] log⟨x_θ(z_t,t), x⟩ dt, described as "a weighted average of masked language modeling (MLM) losses". "This new formulation demonstrates that the diffusion loss is invariant to the functional form of α_t" (Eq. 96, App. E.1, verified). — [MDLM Sec. 3.4, App. E.1](https://arxiv.org/html/2406.07524)
- **Table 9 (OWT, BPD mean / per-datapoint variance), verbatim.** Log Linear (σ(t) = −log(1−t), i.e. α_t = 1−t) 3.30 / 1.81; Cosine 3.30 / 3.30; Cosine Squared 3.30 / 3.30; Linear (σ(t) = σ_max t, i.e. α_t = e^{−σ_max t}) 3.30 / 7.57. "Notably, the log-linear schedule exhibits the lowest variance among all the noise schedules considered." [verified verbatim]. The two cosine variances printed as 3.30 equal the BPD column. The source HTML really prints them this way, so this may be a typo in the paper. — [MDLM Table 9](https://arxiv.org/html/2406.07524)
- **Schedule naming warning.** MDLM's "Log Linear" schedule, α_t = 1 − t (mask probability = t), is what we call our *linear* schedule. MDLM's "Linear" is linear in σ, which is exponential in α. MDLM's OWT/LM1B models use the log-linear schedule, so "p_m = t" (App., Eq. 91). — [MDLM App.](https://arxiv.org/html/2406.07524)
- **SUBS parameterisation (Sec. 3.2.3).** Zero masking: "⟨x_θ(z_t,t), m⟩ = 0, i.e., we substitute the logit index corresponding to the [mask] token with −∞". Carry-over unmasking: "x_θ(z_t,t) = z_t, i.e., unmasked latents are 'carried over'". (via WebFetch) — [MDLM Sec. 3.2.3](https://arxiv.org/html/2406.07524)
- **Caching (Sec. 4.1).** "if the denoising model, x_θ(z_t^{1:L}) is not conditioned on time, then we can simply draw a new sample … using the previously computed and cached value"; "SEDD does not support this caching because the denoising network models time-dependent rates, which requires conditioning on time." App. E.2 Table 10 gives minutes for 64 samples on an A5000 at T = 5k / 10k steps: SEDD 85.3 / 155.2, MDLM 70.3 / 127.9, MDLM + caching 40.1 / 60.4. (via WebFetch) — [MDLM Sec. 4.1, App. E.2](https://arxiv.org/html/2406.07524)
- **Discrete vs continuous time (Table 8, LM1B).** MDLM 27.04; "w/o continuous time" 27.19; w/o carry-over 28.56; w/o zero masking 28.51. (via WebFetch) — [MDLM Table 8](https://arxiv.org/html/2406.07524)
- **Repo default.** `configs/config.yaml` in kuleshov-group/mdlm sets `time_conditioning: False`, `T: 0  # 0 (continuous time) / 1000`, `parameterization: subs`, and sampling `predictor: ddpm_cache`. — [kuleshov-group/mdlm config.yaml](https://raw.githubusercontent.com/kuleshov-group/mdlm/master/configs/config.yaml)

### Inferences
- MDLM Table 12 is the cleanest published single-variable ablation: same model family, same 524B tokens, only the time input toggled. The difference (0.16 PPL, in favour of *no* time) is plausibly within seed noise. No seed variance is reported.
- Our linear p(t) is MDLM's "log-linear" schedule, which had the lowest per-datapoint ELBO variance in Table 9. Our cosine ablation changes variance, not the optimum.

### Gaps
- MDLM does not report seed-to-seed variance for Table 12, so significance cannot be assessed.
- The time-conditioning mechanism used in the w/ time row (presumably DiT adaLN, inherited from SEDD's codebase) is not described in the fetched text.

---

## Q5. MD4 (Shi et al. 2024): time conditioning and schedule invariance of the ELBO

### Takeaway
MD4 writes μ_θ(x_t, t) but explicitly notes that a time-invariant parameterisation is allowed, citing RADD. Its key theoretical contribution here is that the continuous-time ELBO is a weighted integral of cross-entropies whose dependence on α_t enters only through the endpoint SNRs. The schedule affects the Monte Carlo variance, not the optimum. MD4 reports no time-conditioning ablation.

### Cited Findings
- "In fact, we can select a time-invariant parametrization μθ(xt,t)=μθ(xt) as [36] showed that p(x0|xt) given xt=x is identical for any t." [verified verbatim]. [36] is Ou et al., arXiv 2406.03736. — [MD4 Sec. 3](https://arxiv.org/html/2406.04329)
- **Eq. 4.** L_∞ = ∫_{t(1)}^1 [α'_t/(1−α_t)] E_{q(x_t|x_0)}[δ_{x_t,m} · x_0ᵀ log μ_θ(x_t,t)] dt. Eq. 5 is the N-token version summing over masked positions. (via WebFetch) — [MD4 Sec. 3](https://arxiv.org/html/2406.04329)
- **SNR invariance.** "This shows that the only effect α_t has on the loss is through the values of the SNR at the endpoints." Caveat: "because we draw uniform samples of t to estimate the integral, the choice of masking schedule affects the variance." (via WebFetch) — [MD4 Sec. 3](https://arxiv.org/html/2406.04329)
- **Schedules.** "We initially trained our model using the linear schedule, which achieves the best final ELBO overall." The cosine schedule "has the property of slowing down the unmasking process at the beginning of the reverse generation." (via WebFetch) — [MD4 Sec. 2, 4](https://arxiv.org/html/2406.04329)
- **GenMD4.** It uses state-dependent schedules α_{t,i} = 1 − t^{w_i} with learned w_i. Text8 BPC: MD4 ≤1.37, GenMD4 ≤1.34, SEDD Absorb ≤1.39. "the learned w's can overfit to dataset statistics, making it less effective on zero-shot transfer tasks." (via WebFetch) — [MD4 Sec. 6-7](https://arxiv.org/html/2406.04329)
- **OWT zero-shot PPL.** MD4 small: LAMBADA ≤48.43, WikiText2 ≤34.94, PTB ≤102.26, WikiText103 ≤35.90, 1BW ≤68.10. MD4 medium: ≤44.12 / 25.84 / 66.07 / 25.84 / 51.45. (via WebFetch; the WikiText2 and WikiText103 medium values are both 25.84 as extracted, which should be checked against the PDF) — [MD4 Table 1](https://arxiv.org/html/2406.04329)

### Inferences
- With **state-dependent** schedules (GenMD4), the per-token masking probability depends on token identity and t. The "unmasked tokens carry no t-information" argument then no longer holds cleanly: the mask pattern and t together become informative about x0. Time-independence is a property of *state-independent* absorbing schedules like ours.

### Gaps
- No MD4 ablation of time conditioning was found. The precise contents of MD4 App. G (categorical sampling truncation) were not read.
- Whether the released google-deepmind/md4 code conditions on t by default was not checked (tool budget).

---

## Q6. SEDD (Lou et al. 2023/2024): why it uses time conditioning, and whether absorbing needs it

### Takeaway
SEDD conditions its DiT backbone on the total noise level σ̄ via adaLN-zero. This is a design inherited from continuous diffusion and shared between its uniform and absorbing variants. SEDD offers no claim that absorbing needs it. Their empirical "scaling by e^σ̄ − 1 helps for absorbing diffusion" trick is, in hindsight, a hand-coded version of RADD's analytic prefactor. RADD's Theorem 1 explains why it helps and why time conditioning then becomes redundant.

### Cited Findings
- **App. C.2.** "We also use the adaLN-zero time information network of (Peebles & Xie, 2023) with 128 hidden dimension. Following previous work, we parameterize the network with the total noise level instead of the time t. We also found it easier to postprocess the output of our network to form s_θ, rather than outputting it directly. Concretely, we exponentiate (which maintains positivity) to be beneficial to avoid numerical errors and also found that scaling by e^σ̄ − 1 helps for absorbing diffusion." [verified verbatim] — [Lou et al. (SEDD), arXiv 2310.16834](https://arxiv.org/html/2310.16834)
- **Parameter counts.** "SEDD small and SEDD medium have around 90M parameters and 320M non embedding parameters respectively (compared to GPT-2 small 86M and GPT-2 medium 304M non-e[mbedding])." [verified verbatim]. Part of the overhead is the separate input and output embeddings plus the time network. — [SEDD App. C.2](https://arxiv.org/html/2310.16834)
- **Zero-shot PPL (Table 1).** Small SEDD Absorb ≤50.92 / 41.84 / 114.24 / 40.62 / 79.29 vs GPT-2 45.04 / 42.43 / 138.43 / 41.60 / 75.20. SEDD Uniform ≤65.40 / 50.27 / 140.12 / 49.60 / 101.37. — [SEDD Table 1](https://arxiv.org/html/2310.16834) (via WebFetch)
- **RADD on the scaling trick.** "the perplexity of the scaled version of SEDD outperforms its unscaled version, which matches our theoretical discovery in Theorem 1." [verified verbatim] — [RADD Sec. 4.3](https://arxiv.org/html/2406.03736)
- No statement in SEDD says the absorbing variant does not need time conditioning (searched via WebFetch summary). — [SEDD](https://arxiv.org/html/2310.16834)

### Inferences
- RADD's prefactor is e^{−σ̄}/(1−e^{−σ̄}) = 1/(e^{σ̄} − 1). SEDD's "scaling by e^σ̄ − 1" most plausibly means dividing the network output by (e^σ̄ − 1). That hard-codes the entire t-dependence of the absorbing score, leaving the network to learn only the time-free p_0(·|x^UM). SEDD does not state the direction (multiply or divide) explicitly, so this is inference.
- Time-independence is specific to absorbing (masked) diffusion. In uniform-noise diffusion, corrupted tokens look like real tokens, so the posterior over x0 genuinely depends on the noise level. That is a plausible reason SEDD kept a shared, time-conditioned DiT for both variants. Neither SEDD nor RADD was found stating this explicitly.

### Gaps
- No SEDD ablation of the absorbing model without time conditioning exists in the SEDD paper. RADD supplies that comparison, with the confounds noted in Q2.

---

## Q7. Where the t-dependent scalar goes, and the "masked fraction correlates with t" subtlety

### Takeaway
The t-dependence does not vanish; it moves out of the network into (a) the loss weight α'/(1−α) (equivalently p'/p, or 1/λ in RADD) and (b) the analytic reverse-kernel coefficients (t−s)/t and s/t. The network sees the masked fraction, which is a noisy estimate of t, but that does not matter. Given x_t, the optimal prediction already conditions on everything relevant, including the exact number of masks, and t adds nothing.

### Cited Findings
- **RADD.** The weight σ(t)e^{−σ̄}/(1−e^{−σ̄}) multiplies log q_θ(x0^i | x_t^UM) in t-DCE (Eq. 3.5). The change of variable λ = 1 − e^{−σ̄(t)} ("the probability of a token being masked") yields λ-DCE with weight 1/λ. [Eq. 3.5 verified verbatim] — [RADD Sec. 3.3](https://arxiv.org/html/2406.03736)
- **Zheng.** Any positive weights w_n over the number of masked tokens give the same optimum (Sec. 3.2, verified, quoted in Q3). So the weighting affects only the ELBO's tightness/estimator and the optimisation path, not the target function. — [Zheng Sec. 3.2](https://arxiv.org/html/2409.02908)
- **Zheng on the correlation.** Under α_t = 1 − t, the posterior mode of t given n masked tokens is (n−1)/(L−1), "close to the masked ratio n/L. Therefore, the time variable t can be seen as a continuous relaxation and smoothing of the masked ratio". [verified verbatim] — [Zheng Sec. 3.1](https://arxiv.org/html/2409.02908)
- **Zheng Eq. 21.** It conditions explicitly on n_t, the number of masks in x_t, and shows the posterior depends only on x_t. [verified verbatim] — [Zheng App. C.2](https://arxiv.org/html/2409.02908)
- **LLaDA Eq. 10.** The reverse kernel's t-dependence is the analytic factors s/t and (t−s)/t; only q_{0|t} is learned. [verified verbatim from local PDF] — [LLaDA](https://arxiv.org/abs/2502.09992)

### Inferences
- **Mapping to our code.** Our ELBO weight p'/p with p(t) = (1−ε)t + ε is (1−ε)/((1−ε)t + ε), approximately 1/t. This is MDLM's −α'/(1−α) and RADD's 1/λ, where λ = p(t) is the mask probability. Our training objective already *is* the time-free RADD/MDLM objective. The time dependence is fully accounted for in the loss.
- A time embedding is redundant for the Bayes predictor, not merely weaker. t is conditionally independent of x0 given x_t, and the mask count is already a deterministic function of x_t (the network can count [MASK] tokens). Its only possible value is as an optimisation aid: a global "noise-level" signal via adaLN that a small network would otherwise have to compute by pooling attention over mask tokens. Zheng J.1 found this aid "slight" and "negligible"; MDLM Table 12 found none (slightly worse).
- Under LLaDA's low-confidence remasking (Alg. 5), the number of unmasked tokens is set to ⌊L(1−s)⌋ at every step, so the global mask count tracks the schedule. Semi-autoregressive block decoding breaks that link, and our sampler uses it (decoding blocks of 32, every later block fully masked). The masked positions then form a structured, contiguous suffix rather than an iid pattern, so no single t matches the state. A time-conditioned network would see (x_t, t) pairs unlike anything in training. That is a mild argument *against* a time input for block-decoding samplers. A time-free network needs no such choice. This is inference; no source tests it.
- Practical cost of adding time: it breaks exact output caching in principle. Zheng footnote 4 reports no degradation when caching a time-conditioned network anyway. It also adds adaLN parameters, which are non-trivial at 35.8M (SEDD's DiT used a 128-d time network with per-block modulation).

### Gaps
- No paper found directly studies whether conditioning on t *versus* on the exact mask ratio matters at small scale (~35M) or on simple data like TinyStories. All ablations are at GPT-2-small scale or larger on OWT.

---

## Q8. Continuous vs discrete-time ELBO: does time-independence hold exactly for finite T?

### Takeaway
Yes, by the same argument. For any finite T and any state-independent schedule, the optimal x0-predictor given x_t is p_data(x0^i | x_t^UM), independent of the step index. Only the ELBO's weights and its tightness change with T. No paper states a dedicated finite-T theorem in the text read. Zheng's discrete (number-of-masks) NELBO and RADD's discrete-step sampler analysis treat it as following directly.

### Cited Findings
- **LLaDA.** Unmasked tokens "are solely determined by x0 and are independent of time t" (Eq. 11 context). The argument uses no continuous-time limit. [verified verbatim from local PDF] — [LLaDA App. A.1](https://arxiv.org/abs/2502.09992)
- **Zheng.** Prop. 3.1 needs only α_0 = 1 and α_1 = 0 and expresses the NELBO over a discrete count n with a time-agnostic network (via WebFetch). Prop. 3.2's optimal network depends only on x through N(x) and the unmasked tokens (verified). — [Zheng Sec. 3](https://arxiv.org/html/2409.02908)
- **RADD App. F.** "For models trained over discrete timesteps" the sampler pre-samples change times. "For absorbing diffusion models, as each token changes only once", NFEs are bounded by min(d, T) (via WebFetch). — [RADD App. F](https://arxiv.org/html/2406.03736)
- **MDLM Table 8 (LM1B).** The discrete-time ELBO ("w/o continuous time") gives 27.19 vs 27.04 for continuous time. The gap is the continuous-time bound being tighter, not anything about time conditioning. MDLM also offers `T: 1000` as a discrete-time option in config. (via WebFetch) — [MDLM](https://arxiv.org/html/2406.07524); [config.yaml](https://raw.githubusercontent.com/kuleshov-group/mdlm/master/configs/config.yaml)

### Inferences
- In discrete time with T steps, q(x_{t_k}|x0) still masks each token independently with probability 1 − α_{t_k}. The posterior derivation in Zheng Eq. 21 goes through with t replaced by t_k, so the optimal denoiser is identical for all k. What the finite-T objective changes is the per-step weight: (α_{s} − α_{t})/(1 − α_{t}) in place of α'/(1−α) dt. That makes the discrete NELBO slightly looser (MDLM Table 8), but the target function is unchanged. Our continuous-t training is therefore not a requirement for time-independence.

### Gaps
- I found no paper that states a stand-alone theorem "time-independence holds for discrete T" in the text examined. The conclusion above is derived from the cited arguments rather than quoted from a single theorem.
