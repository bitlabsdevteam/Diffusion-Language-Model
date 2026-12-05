# Time (noise-level) conditioning in masked/discrete diffusion LMs: what real models do, and with/without ablations

Context: our model is a 35.8M-parameter LLaDA-style bidirectional Transformer (RMSNorm, RoPE, SwiGLU, tied embeddings, no time input), trained from scratch on TinyStories. It uses masked diffusion with continuous t and semi-autoregressive 32-token block decoding. Earlier prototypes had a learned timestep embedding.

Verification note: every code claim below was checked against a shallow clone or raw download made on 2026-12-04. GitHub links use `blob/HEAD/` so they resolve to the default branch, and the line numbers are from those copies. Paper numbers come from the arXiv HTML versions.

---

## Q1. Which diffusion LMs feed t (or a noise level) to the network, and how?

### Takeaway
Every open-weight, production-scale masked diffusion LM has no time input: LLaDA and its successors, Dream and DiffuLLaMA/DiffuGPT. The research codebases SMDM, RADD, and the default MDLM and BD3-LM configs also have none. Some of these still carry unused adaLN machinery, and the input is zeroed. The absorbing-noise exception is MD4 (2024), which keeps t.

The models that do condition on time are:
- the score-based SEDD;
- MD4;
- the uniform-state or hybrid-noise models (UDLM, Duo, GIDD);
- continuous-embedding models (Plaid).

They do it with sinusoidal features followed by an MLP and either adaLN(-zero) modulation or an additive embedding.

The newest Google model, DiffusionGemma (June 2026), refines a random-token canvas yet takes no time input. It uses self-conditioning instead.

### Cited Findings

**Model table**

| Model | Takes t / noise level? | Mechanism | Evidence |
|---|---|---|---|
| **LLaDA 8B (Base/Instruct)** (GSAI-ML / Renmin) | **No** | Plain Transformer "mask predictor" p_θ(·\|x_t). The HF `LLaDAModelLM.forward` takes `input_ids, inputs_embeds, attention_mask, attention_bias, past_key_values, labels, use_cache, ...`, with no t argument. | Paper: "the time t need not be provided as input to the parametric model" — [LLaDA, arXiv 2502.09992](https://arxiv.org/abs/2502.09992). README: "RADD was the first to theoretically prove that masked diffusion models do not require time t as an input to Transformer… theoretical justification for LLaDA's unmodified use of the Transformer architecture" — [LLaDA README L176](https://github.com/ML-GSAI/LLaDA/blob/HEAD/README.md#L176). Forward signature: [modeling_llada.py L1408](https://huggingface.co/GSAI-ML/LLaDA-8B-Base/blob/main/modeling_llada.py#L1408). Training snippet `logits = model(input_ids=noisy_batch).logits`: [GUIDELINES.md L48](https://github.com/ML-GSAI/LLaDA/blob/HEAD/GUIDELINES.md#L48) |
| **LLaDA 1.5** | **No** | Same `LLaDAModelLM` architecture (VRPO post-training of LLaDA). | `"architectures": ["LLaDAModelLM"]` — [GSAI-ML/LLaDA-1.5 config.json](https://huggingface.co/GSAI-ML/LLaDA-1.5/blob/main/config.json) |
| **LLaDA-MoE-7B-A1B** (inclusionAI) | **No** | `LLaDAMoEModelLM.forward(input_ids, attention_mask, position_ids, past_key_values, inputs_embeds, labels, ...)` | [modeling_lladamoe.py L1094](https://huggingface.co/inclusionAI/LLaDA-MoE-7B-A1B-Base/blob/main/modeling_lladamoe.py#L1094) |
| **LLaDA2.0 (mini/flash)** | **No** | `LLaDA2MoeModelLM.forward(input_ids, attention_mask, position_ids, past_key_values, inputs_embeds, labels, ...)`. The model is converted from an AR model ("systematic conversion from auto-regressive (AR) models… 3-phase block-level WSD"). Which AR base it uses was not verified. | [modeling_llada2_moe.py L991](https://huggingface.co/inclusionAI/LLaDA2.0-mini/blob/main/modeling_llada2_moe.py#L991); [LLaDA2.0, arXiv 2512.15745](https://arxiv.org/abs/2512.15745) |
| **LLaDA2.1 (mini)** | **No** | Same `LLaDA2MoeModelLM` architecture in config.json. It adds token editing, still with no time input. | [LLaDA2.1-mini config.json](https://huggingface.co/inclusionAI/LLaDA2.1-mini/blob/main/config.json); paper [arXiv 2602.08676](https://arxiv.org/abs/2602.08676) (not read in full) |
| **Dream 7B** (HKU) | **No** | AR-initialized with the "shift operation" (the base, reportedly Qwen2.5, is unverified here). `DreamModel.forward(input_ids, attention_mask, position_ids, past_key_values, inputs_embeds, labels, ...)` | [modeling_dream.py L771](https://huggingface.co/Dream-org/Dream-v0-Base-7B/blob/main/modeling_dream.py#L771); [Dream 7B, arXiv 2508.15487](https://arxiv.org/abs/2508.15487) §4.1 |
| **DiffuLLaMA / DiffuGPT** (HKU) | **No** (explicit design choice) | "Time-Embedding-Free Architecture… Since AR models are not equipped with time embedding layers, we also choose not to use the time embedding, resulting in no additional parameters". The forward is `forward(self, input_ids, attention_mask, ...)`, and the released checkpoint is a plain `LlamaForCausalLM` config. | [DiffuLLaMA, arXiv 2410.17891](https://arxiv.org/abs/2410.17891) §3.3; [model.py L68](https://github.com/HKUNLP/DiffuLLaMA/blob/HEAD/model.py#L68); [diffusionfamily/diffullama config.json](https://huggingface.co/diffusionfamily/diffullama/blob/main/config.json) |
| **SMDM** ("Scaling up Masked Diffusion Models on Text", Nie et al.) | **No** | "Transformer encoder for MDMs (note that it is unnecessary to input timestep t according to Eq. (3))". The code's `forward(self, idx)` is called as `model(noisy_input)`. | [arXiv 2410.18514](https://arxiv.org/abs/2410.18514) ("Model" paragraph, scaling section); [lit_gpt/diffmodel.py L55](https://github.com/ML-GSAI/SMDM/blob/HEAD/lit_gpt/diffmodel.py#L55); [pretrain/train_mdm.py L273](https://github.com/ML-GSAI/SMDM/blob/HEAD/pretrain/train_mdm.py#L273) |
| **RADD** (Ou et al., ICLR 2025) | **No** (the paper's core proposal) | SEDD's DiT with the adaLN/time path removed (`DDiTBlockWot`, "Wot" = without time). `RADD.forward(self, indices)`. | Abstract: "a dedicated diffusion model without time-condition that characterizes the time-independent conditional probabilities" — [arXiv 2406.03736](https://arxiv.org/abs/2406.03736); [model/transformer.py L115, L149](https://github.com/ML-GSAI/RADD/blob/HEAD/model/transformer.py#L149) |
| **MDLM** (kuleshov-group) | **Configurable, default off** | The DiT backbone always has `TimestepEmbedder` (sinusoidal + MLP) → adaLN (6-way shift/scale/gate, zero-init). With `time_conditioning: False`, `_process_sigma` replaces sigma with `torch.zeros_like(sigma)`. The adaLN layers stay but receive a constant input, so they act as a learned constant modulation. The SEDD/D3PM/AR scripts set `time_conditioning=True`. | Default: [configs/config.yaml L14](https://github.com/kuleshov-group/mdlm/blob/HEAD/configs/config.yaml#L14); zeroing: [diffusion.py L307](https://github.com/kuleshov-group/mdlm/blob/HEAD/diffusion.py#L307); TimestepEmbedder/adaLN: [models/dit.py L150, L232, L335, L361](https://github.com/kuleshov-group/mdlm/blob/HEAD/models/dit.py#L335); released checkpoint `"time_conditioning": false`: [kuleshov-group/mdlm-owt config.json](https://huggingface.co/kuleshov-group/mdlm-owt/blob/main/config.json); SEDD script: [scripts/train_owt_sedd.sh L29](https://github.com/kuleshov-group/mdlm/blob/HEAD/scripts/train_owt_sedd.sh#L29) |
| **BD3-LM** (block diffusion, kuleshov-group) | **Configurable, default off** | `algo/bd3lm.yaml` and `algo/mdlm.yaml` set `time_conditioning: False`; `algo/sedd.yaml` sets True. Caveat: `model/*.yaml` has `adaln: False`, but `dit.py` sets `self.adaLN = not self.causal or adaln`, so non-causal BD3-LM keeps the adaLN path (with zeroed sigma). When time conditioning is on, per-block sigmas are averaged into one scalar (`sigma = sigma.mean(-1).squeeze()`). The HF port also zeroes sigma: `if not self.config.time_conditioning and self.adaln: sigma = torch.zeros_like(sigma)`. | [configs/algo/bd3lm.yaml L4](https://github.com/kuleshov-group/bd3lms/blob/HEAD/configs/algo/bd3lm.yaml#L4); [models/dit.py L650](https://github.com/kuleshov-group/bd3lms/blob/HEAD/models/dit.py#L650); [diffusion.py L313–L316](https://github.com/kuleshov-group/bd3lms/blob/HEAD/diffusion.py#L313); [models/hf/modeling_bd3lm.py L540](https://github.com/kuleshov-group/bd3lms/blob/HEAD/models/hf/modeling_bd3lm.py#L540) |
| **SEDD** (Lou et al.) | **Yes** (required) | DiT: `self.sigma_map = TimestepEmbedder(cond_dim)`, `c = F.silu(self.sigma_map(sigma))` → adaLN modulation in every block. `scale_by_sigma` is also applied. BD3-LM asserts `if self.parameterization in {'sedd'}: assert self.time_conditioning`. | [model/transformer.py L241, L263](https://github.com/louaaron/Score-Entropy-Discrete-Diffusion/blob/HEAD/model/transformer.py#L263); [bd3lms diffusion.py L143-144](https://github.com/kuleshov-group/bd3lms/blob/HEAD/diffusion.py#L143) |
| **MD4** (google-deepmind) | **Yes** (default) | `time_features='t'` (option `'none'` exists). `CondEmbedding(feature_dim)(t * 1000)` (sinusoidal + MLP) → `cond_type="adaln_zero"` in the text configs. Paper: "the NN classifier receives as input the full state x_t of all tokens, while additional time features to encode t are also included." | [configs/md4/openwebtext.py L43, L57](https://github.com/google-deepmind/md4/blob/HEAD/md4/configs/md4/openwebtext.py#L43); [models/diffusion/md4.py L100, L151](https://github.com/google-deepmind/md4/blob/HEAD/md4/models/diffusion/md4.py#L151); [models/backward.py L131](https://github.com/google-deepmind/md4/blob/HEAD/md4/models/backward.py#L131); [MD4, arXiv 2406.04329](https://arxiv.org/abs/2406.04329) |
| **Plaid** (Gulrajani & Hashimoto; continuous embedding diffusion) | **Yes** | Sinusoidal features of log-SNR γ (`gamma_embed … sin/cos`) → zero-init `gamma_linear` → **added to the input embeddings** (not adaLN). Self-conditioning is also used. | [lib/models.py L139, L179–L183](https://github.com/igul222/plaid/blob/HEAD/lib/models.py#L179) |
| **UDLM** (uniform-state, Schiff et al.) | **Yes** (MDLM baseline in the same repo: No) | Eval script: `mdlm → time_conditioning=False`; `udlm → time_conditioning=True`. | [scripts/eval_lm1b_gen_ppl.sh L52–L66](https://github.com/kuleshov-group/discrete-diffusion-guidance/blob/HEAD/scripts/eval_lm1b_gen_ppl.sh#L52) |
| **Duo** (Diffusion Duality, uniform-state) | **Yes** | `configs/algo/duo.yaml: time_conditioning: True` (`mdlm.yaml: False`). Paper: "a timestep embedding of 128 for the uniform diffusion models (SEDD Uniform, UDLM, Duo)". | [configs/algo/duo.yaml L4](https://github.com/s-sahoo/duo/blob/HEAD/configs/algo/duo.yaml#L4); [Duo, arXiv 2506.10892](https://arxiv.org/abs/2506.10892) App. C |
| **GIDD** (hybrid mask + uniform noise) | **Yes** | DiT with `self.sigma_map = TimestepEmbedder(cond_dim)`; `forward(self, indices, sigma)` → adaLN. | [gidd/models/dit.py L364, L394](https://github.com/dvruette/gidd/blob/HEAD/gidd/models/dit.py#L394) |
| **DiffusionGemma 26B-A4B** (Google, June 2026) | **No** (no time argument; uses self-conditioning) | `DiffusionGemmaDecoderModel.forward(decoder_input_ids, cache, self_conditioning_logits, self_conditioning_mask, decoder_attention_mask, decoder_position_ids)`. It feeds the previous step's softmax back through a gated MLP. The config has `canvas_length: 256` and no time keys. `t_min: 0.4, t_max: 0.8` appear only in `generation_config.json` and are not referenced in the modeling file, so they are sampler-only. | [transformers modeling_diffusion_gemma.py L1223](https://github.com/huggingface/transformers/blob/main/src/transformers/models/diffusion_gemma/modeling_diffusion_gemma.py#L1223); [config.json](https://huggingface.co/google/diffusiongemma-26B-A4B-it/blob/main/config.json); [generation_config.json](https://huggingface.co/google/diffusiongemma-26B-A4B-it/blob/main/generation_config.json); [vLLM blog](https://vllm.ai/blog/2026-06-10-diffusion-gemma) |
| **DiffusionBERT** (2022) | **No** (best variant) | Tested layer-wise time embedding (LTE), prefix time token (PTE), and time-agnostic decoding (TAD). TAD was best. | [arXiv 2211.15029](https://arxiv.org/abs/2211.15029) Table 2 |
| **Mercury** (Inception Labs) | **Unknown** | The report says only "Mercury models are based on a Transformer architecture… Diffusion… does not pose constraints on the architecture". It does not say whether the model gets a noise-level input. | [Mercury, arXiv 2506.17298](https://arxiv.org/abs/2506.17298) §2 |
| **Gemini Diffusion** | **Unknown** | No public architecture details found. | — |

- **DiffusionGemma's noise type is ambiguous.**
  - Google's developer guide says generation "starts with a canvas of random placeholder tokens" and that "the sampler replaces digits with random ones", which suggests uniform-style renoising — [Google Developers Blog](https://developers.googleblog.com/en/diffusiongemma-the-developer-guide).
  - The vLLM post says low-confidence positions are "replaced with new random tokens" — [vLLM blog](https://vllm.ai/blog/2026-06-10-diffusion-gemma).
  - However, the HF repo's tokenizer config also defines `mask_token: '<mask>'`, and the diffusers scheduler is `BlockRefinementScheduler` (`block_length: 32`, `threshold: 0.95`) — [HF API / model_index](https://huggingface.co/google/diffusiongemma-26B-A4B-it/blob/main/scheduler/scheduler_config.json).
  - So I could not confirm whether training used pure uniform noise.

### Inferences
- Time conditioning splits by noise type and parameterization, not by scale or era:
  - Absorbing noise with x0/mean prediction (the LLaDA family, Dream, DiffuLLaMA, SMDM, RADD, default MDLM/BD3-LM) drops t.
  - Score/ratio parameterizations (SEDD), uniform or hybrid noise (UDLM, Duo, GIDD), and continuous-embedding diffusion (Plaid) keep it.
  - MD4 is the exception: it keeps t with absorbing noise, probably by DiT-style default, since its paper offers no ablation.
- Our current architecture (no t input) matches every production masked-diffusion LM with open weights (LLaDA 1/1.5/MoE/2.0/2.1, Dream, DiffuLLaMA).
- The "w/o time" MDLM and BD3-LM variants are not architecture-identical to LLaDA. They keep `TimestepEmbedder` and adaLN modules fed a constant zero, which is effectively a learned per-layer constant scale/shift/gate.

### Gaps
- Mercury and Gemini Diffusion: no public statement about a time input.
- DiffusionGemma: training noise process (uniform vs mask vs hybrid) not confirmed from a primary training description.
- LLaDA2.1 paper not read in full; the no-time claim rests on its config/architecture class.

---

## Q2. Empirical ablations: with vs without time conditioning

### Takeaway
Every clean from-scratch ablation on absorbing/masked diffusion finds the difference negligible:
- MDLM on OWT: 23.21 vs 23.05 PPL bound, with the no-time model slightly better.
- RADD near-ablation: the no-time model is better on 5/5 zero-shot sets at small scale.
- Zheng et al.: time-conditioned "slight improvement… negligible".

The one strong "time helps" result is DiffusionBERT's from-scratch D3PM baseline (PPL 82.34 with a layer-wise time embedding vs 125.15 without). That is an older D3PM setup with discrete T=2048 and an unspecified loss/parameterization. No published ablation exists at our scale (35.8M, TinyStories). Small-model mechanistic work shows time-free DLMs recover the mask fraction internally within one attention layer.

### Cited Findings

**MDLM (Sahoo et al., NeurIPS 2024), Appendix E.5, Table 12 (OpenWebText, DiT backbone from SEDD, L=1024; the model size was not confirmed in the passages read)**
- "Ablation on time-conditioning in MDLM on OWT. MDLM w/ time-conditioning **23.21**; MDLM w/o time-conditioning **23.05**". The paper says "time-conditioning has minimal impact on perplexity" — [arXiv 2406.07524 App. E.5](https://arxiv.org/html/2406.07524v2).
- Main text: "On OWT, we train with and without time step conditioning… models trained with and without time conditioning attain similar perplexities" — [arXiv 2406.07524 §5.1](https://arxiv.org/html/2406.07524v2).
- Caveats from the same paper:
  - (a) The headline Table 2 MDLM OWT number "≤23.21" is the time-conditioned run.
  - (b) Token counts are inconsistent. §5.1 says "1M steps on OWT (which corresponds to 262B tokens)", while E.5 says "1M steps on OWT (which corresponds to 524B tokens)".
  - (c) Each setting is a single run with no error bars, and the gap is 0.16 PPL.
  - (d) The "w/o" model still has the adaLN modules fed a zero sigma (see Q1) — [arXiv 2406.07524](https://arxiv.org/html/2406.07524v2); [diffusion.py L307](https://github.com/kuleshov-group/mdlm/blob/HEAD/diffusion.py#L307).
- Table 11 is the step-count ablation for the w/o-time model. Training is continuous-time and the PPL bound is evaluated at discrete T: T=10: 42.18; 20: 30.70; 50: 25.77; 100: 24.35; 200: 23.66; 500: 23.26; 1000: 23.15; ∞: 23.05. So a time-free network is evaluated consistently at any T — [arXiv 2406.07524 App. E.3](https://arxiv.org/html/2406.07524v2).
- Speed: "We can also omit explicit dependence of x_θ on time t, which simplifies sampling, yielding a 2x inference speed-up". The speed-up comes from caching when no token changes between steps, and "SEDD… does not support this caching because the denoising network models time-dependent rates" — [arXiv 2406.07524 §3.2.2, §4.1, App. E.2](https://arxiv.org/html/2406.07524v2).

**RADD (Ou et al., ICLR 2025): near-ablation vs SEDD (same DSE loss, "similar parameter counts", 400k iterations, GPT-2-small/medium scale)**
- Small models, zero-shot PPL (LAMBADA / WikiText2 / PTB / WikiText103 / 1BW):
  - SEDD-Scale (with time): 50.92 / 41.84 / 114.24 / 40.62 / 79.29.
  - RADD-DSE (no time): 49.57 / 38.83 / 111.74 / 37.46 / 72.35.
  - Source: [arXiv 2406.03736 Table 1](https://arxiv.org/html/2406.03736).
- Medium models:
  - SEDD-Scale: 42.77 / 31.04 / 87.12 / 29.98 / 61.19.
  - RADD-DSE: 42.30 / 29.17 / 75.16 / 28.03 / 57.45.
  - Source: [arXiv 2406.03736 Table 2](https://arxiv.org/html/2406.03736).
- The authors' reading: "under the same DSE loss and similar parameter counts, we observed that the RADD-DSE model without time-conditioning outperforms the SEDD-Scale model with time-conditioning… indicating that time-conditioning is unnecessary for absorbing discrete diffusion models" — [arXiv 2406.03736 §4.3](https://arxiv.org/html/2406.03736).
- Caveat: this is not a pure t on/off switch. RADD also removes adaLN and reparameterizes the output as clean-data conditionals (the "scaling trick" made exact).
- Speed (fp64 sampling, medium, batch 1, avg seconds/sample) — [arXiv 2406.03736 Table 3 / §4.2](https://arxiv.org/html/2406.03736):

  | Steps | SEDD | RADD (cached) |
  |---|---|---|
  | 1024 | 27.16 | 14.00 |
  | 2048 | 54.76 | 20.45 |
  | 4096 | 109.90 | 30.70 |

  The paper's own summary is "a speed-up of up to 2.5 to 3 times with large sampling steps… Even with 1024 sampling steps (equal to sequence length), the cache strategy still enables about 1.5 times acceleration". The README says "up to 3.5 times" — [RADD README](https://github.com/ML-GSAI/RADD/blob/HEAD/README.md).

**Zheng et al., "Masked Diffusion Models are Secretly Time-Agnostic Masked Models…" (NVIDIA/Tsinghua, ICLR 2025)**
- App. J.1.1 (Fig. 11) compares continuous vs discrete ELBO and time-conditioned vs time-independent networks. "By default, we condition the network on time for continuous-time ELBO and on the masked ratio for discrete ELBO… all variants exhibit similar performance in both training and validation. **Adding the time condition provides a slight improvement over the time-independent network**… However, these differences are negligible" — [arXiv 2409.02908 App. J.1.1](https://arxiv.org/html/2409.02908).
- §3.1 theory: a time-conditioned network "implicitly parameterizes a time-independent network" as a mixture of experts over t at fixed number of masked tokens n. For large sequence length the distribution of t given n concentrates around the masked ratio — [arXiv 2409.02908 §3.1](https://arxiv.org/html/2409.02908).
- The paper also shows that much of the reported MDM gen-PPL advantage came from fp32 Gumbel sampling lowering the effective temperature. This affects gen-PPL comparisons generally, not t specifically — [arXiv 2409.02908 §5](https://arxiv.org/html/2409.02908).

**DiffusionBERT (He et al., ACL 2023): LM1B, seq len 128, T=2048, decoding 16 tokens/iteration**
- Table 2 (PPL / BLEU / Self-BLEU):
  - D3PM from scratch, LTE (layer-wise time embedding): **82.34** / 0.3897 / 0.2347.
  - D3PM from scratch, TAD (time-agnostic): **125.15** / 0.3390 / 0.2720.
  - DiffusionBERT (BERT-init), LTE: 92.53.
  - DiffusionBERT, PTE (prefix time token): 79.95.
  - DiffusionBERT, TAD: **78.76** (63.78 with the spindle schedule).
  - Source: [arXiv 2211.15029 Table 2](https://ar5iv.labs.arxiv.org/html/2211.15029).
- The paper's interpretation: "simplifying time step design has positive effect on DiffusionBERT but is quite harmful for D3PM… a Transformer encoder trained from scratch needs a specific time-aware module to model the reverse process" — [arXiv 2211.15029 §4.3](https://ar5iv.labs.arxiv.org/html/2211.15029).
- The D3PM baseline is "an instance of D3PM with the absorbing state and a layer-wise time embedding". Its loss weighting and parameterization (hybrid loss? x0-prediction?) and its training budget are not stated in the passages read — [arXiv 2211.15029 §4.1](https://ar5iv.labs.arxiv.org/html/2211.15029).

**Small-model evidence (no ablation, but mechanism)**
- "Induction in Both Directions" (2026) studies six small time-free DLMs: d_model=512, 16 heads, sequence length 512, several depths (L2 and L3 reported by name), FineWeb-Edu, 250k steps, discrete T=100, "no explicit timestep embedding".
  - A linear probe predicts the global mask fraction with R²≈0 at the input embeddings but **R² 0.82–0.91 after layer-0 attention** in all six DLMs.
  - Adding distant masks with local context fixed raises prediction entropy by **0.29–0.45 nats**. Patching the mask-rate direction causally changes entropy.
  - DLM val PPL (ELBO bound) 117.5 vs AR 64.5 at L2.
  - Source: [arXiv 2607.15893 §3.4, §4.4](https://arxiv.org/html/2607.15893v2).
- "Subliminal Clocks" (2026) probes LLaDA-1.5 and Dream-7B and finds a decodable, low-dimensional "denoising progress" signal. Steering it shifts confidence and entropy.
  - Mean-steering leaves LLaDA-1.5 "within a few points" on GSM8K/HumanEval/StrategyQA.
  - Dream drops on GSM8K (68.8 → as low as 23.1 at the extreme steering value) via premature EOS.
  - This is evidence that models infer t internally. It is not a with/without-embedding ablation — [arXiv 2607.01774](https://arxiv.org/html/2607.01774).
- Soft-Masked DLMs (ICLR 2026) report that soft-masking helps both with time conditioning (§4.1 language modeling) and without it (§4.2, Dream-7B fine-tunes). In the no-time setting, "the learned scale is much lower… likely due to the absence of time conditioning. Since the model has no other cues telling it at what stage it is at… it relies on the existence of the mask tokens" — [arXiv 2510.17206 App. C / footnote 2](https://arxiv.org/abs/2510.17206).

**Adjacent (image) evidence, low weight for text**
- Sun, Jiang, Zhao, He (2025): "most models exhibit graceful degradation, and in some cases, they even perform better without noise conditioning". Their noise-unconditional model reaches FID 2.23 on CIFAR-10 — [arXiv 2502.13129](https://arxiv.org/abs/2502.13129).
- Chávez (2026, independent researcher, images only: CelebA/CIFAR-10): time-agnostic U-Net/DiT were "competitive with, or better than" the baselines. Sampling time dropped only for DiT on CelebA (1.558 s → 1.324 s, about 15%); the other differences of 0.6–2.3% were within one std — [arXiv 2606.20416 §6.3, §7](https://arxiv.org/html/2606.20416).

### Inferences
- **Reconciling DiffusionBERT's D3PM row with MDLM/RADD/Zheng (inference).** Time-independence of the optimal denoiser is exact only for the absorbing process with a clean-data (x0 / SUBS / "mean") parameterization trained on the continuous-time ELBO: p(x0 | x_t) depends on x_t only, and the mask count already encodes the noise level.
  - The 2022 D3PM baseline used discrete T=2048 and likely a D3PM-style hybrid/transition parameterization.
  - That makes it a weaker test, and it predates the SUBS/RADD simplifications.
  - All three later from-scratch absorbing studies (MDLM on OWT, RADD small/medium, Zheng et al. on OWT) show roughly zero difference. The model sizes in the MDLM and Zheng ablations were not confirmed from the text read.
  - So the D3PM row should not be read as "from-scratch masked models need t".
- **The plausible size of the effect for us is ±1% of PPL.** MDLM's ±0.7% PPL and Zheng's "slight… negligible" bracket it. The sign is uncertain: MDLM favours no-time, Zheng favours time.
- **Our sequences are short, which matters for the mixture-of-experts argument but not for optimality.** With short sequences (TinyStories) and 32-token blocks, the masked ratio n/L is a noisier estimate of t than at L=1024. Zheng's argument says the time-conditioned net is an ensemble over t at fixed n. With short sequences that ensemble is broader, which could be a small regularizer or a small extra burden.
- Either way, the true optimum p(x0 | x_t) does not depend on t, so a time input cannot add information about the target. It can only change optimization and capacity allocation.
- **Capacity.** At 35.8M params a sinusoid+MLP+per-layer adaLN head is a noticeable fraction:
  - DiT-style adaLN adds about 6·d·cond_dim per layer.
  - Example for our model (d=512, cond_dim=128, 10 layers): 6·512·128 ≈ 393k per layer, ≈ 3.9M over 10 layers.
  - Adding the final-layer adaLN (2·d·cond ≈ 131k) and the TimestepEmbedder MLP (≈ 50k) gives ≈ 4.1M params, about 11–12% of 35.8M. This is my own estimate, not from a source.
  - A single additive learned embedding is negligible.

### Gaps
- No published with/without-t ablation for models under ~100M params, on TinyStories, or with semi-AR block decoding.
- No ablation reports downstream task accuracy (only PPL-type metrics), and none reports training-stability differences explicitly.
- Zheng et al. App. J.1.1 gives only a figure. No numeric table was found in the HTML.
- DiffusionBERT's D3PM training details (loss, parameterization, steps) are not in the passages read.
- Not checked: Sun et al.'s list of which model families fail without noise conditioning (full paper not read).

---

## Q3. Why do AR-initialized models (Dream, DiffuLLaMA, LLaDA2.x) drop time conditioning? Is it required for checkpoint compatibility?

### Takeaway
The stated reason is architectural compatibility plus theory saying t is unneeded. DiffuLLaMA explicitly cites "AR models are not equipped with time embedding layers" and "no additional parameters". It is not strictly required, since a zero-init adaLN or additive embedding could be bolted on. But no AR-adapted model does this, and none reports trying.

### Cited Findings
- DiffuLLaMA/DiffuGPT: "Many diffusion models for text generation… incorporate time embedding layers… some discrete text diffusion models (He et al., 2023) assert that timesteps t can be easily learned implicitly based on the number of mask tokens. Since AR models are not equipped with time embedding layers, we also choose not to use the time embedding, resulting in no additional parameters compared to previous diffusion models." It is listed as one of three adaptation techniques ("attention mask annealing, shift operations, and a time-embedding free architecture to narrow the differences between AR and DLMs") — [arXiv 2410.17891 §3.3](https://arxiv.org/abs/2410.17891).
- Dream 7B adopts DiffuLLaMA's shift operation "to maintain the inherent shift operation characteristic of AR models… ensures that the diffusion learning process remains aligned with the pretrained representations".
  - Dream conditions the loss weighting on a per-token "context-adaptive token-level noise rescheduling", but this is in the loss, not a network input.
  - Its forward signature has no t.
  - Sources: [arXiv 2508.15487 §4.1–4.2](https://arxiv.org/abs/2508.15487); [modeling_dream.py L771](https://huggingface.co/Dream-org/Dream-v0-Base-7B/blob/main/modeling_dream.py#L771).
- AR initialization "proves particularly effective during the early stages of training" (Dream-1B adapted from LLaMA3.2-1B vs from scratch) — [arXiv 2508.15487 §5.4](https://arxiv.org/abs/2508.15487).
- LLaDA2.0 converts AR checkpoints (base model not verified) to block diffusion via a WSD schedule over block sizes, keeping a standard MoE LM architecture with no time input — [arXiv 2512.15745](https://arxiv.org/abs/2512.15745); [modeling_llada2_moe.py L991](https://huggingface.co/inclusionAI/LLaDA2.0-mini/blob/main/modeling_llada2_moe.py#L991).
- DiffusionBERT is the earliest pretrained-init case. With BERT init, time-agnostic decoding beat both layer-wise and prefix time embeddings (78.76 vs 92.53 / 79.95 PPL). The authors attribute this to "the resemblance between BERT pre-training objective and absorbing diffusion models" — [arXiv 2211.15029](https://ar5iv.labs.arxiv.org/html/2211.15029).
- From-scratch LLaDA also has no time input, justified by theory (RADD) rather than compatibility — [LLaDA README L176](https://github.com/ML-GSAI/LLaDA/blob/HEAD/README.md#L176).

### Inferences
- For AR-init models, adding adaLN would put new layers into every block of a pretrained network. Even zero-initialized, that creates a train/inference mismatch with AR-optimized serving kernels. Since theory and ablations say t carries no extra information for absorbing diffusion, the cost-benefit is clearly against it. Our model is trained from scratch, so the compatibility reason does not apply to us directly. The engine-compatibility reason (Q5) does.
- DiffusionBERT's LTE (per-layer time embedding) underperforming even TAD suggests that injecting t into a pretrained network can hurt. That is the closest evidence of a time embedding "hurting".

### Gaps
- No AR-adapted paper reports an experiment *with* a time embedding added (DiffuLLaMA's decision is stated, not ablated).

---

## Q4. Reports of a time embedding hurting vs helping

### Takeaway
**Hurting:**
- It blocks the "skip the network when nothing changed" caching. That is MDLM's 2× and RADD's 1.5–3.5×, but the speedup shrinks with batch size and is essentially zero for confidence-based decoders that commit at least one token per step.
- It complicates KV and prefix caching in block decoding, because adaLN modulates clean-context tokens too.
- It makes the network's behaviour depend on the sampler's t schedule rather than the actual mask state.
- In BERT-initialized models it measurably hurt (DiffusionBERT).

**Helping or necessary:**
- Uniform-state and hybrid discrete diffusion (SEDD-Uniform, UDLM, Duo, GIDD) and continuous-embedding diffusion (Plaid) all condition on t.
- From-scratch D3PM (2022) degraded without it.
- DiffusionGemma is a notable 2026 counterexample: random-token renoising with no t, using self-conditioning instead.

### Cited Findings
- **Caching requires time-independence.**
  - MDLM: "if the denoising model… is not conditioned on time, then we can simply draw a new sample", and SEDD "does not support this caching because the denoising network models time-dependent rates, which requires conditioning on time" — [arXiv 2406.07524 §4.1](https://arxiv.org/html/2406.07524v2).
  - RADD: "the removal of time condition allows for caching strategies to reduce the number of function evaluations" — [RADD README](https://github.com/ML-GSAI/RADD/blob/HEAD/README.md).
- **The cache gain degrades with batching.** "When using the caching strategy in batched sampling, the network output can only be reused directly when all the sequences in the batch remain unchanged". The expected NFE "is no longer upper bounded by the sequence length but scales with the batch size" — [arXiv 2409.02908 §4.1](https://arxiv.org/html/2409.02908).
- **Uniform/hybrid noise keeps t.**
  - Duo/UDLM/SEDD-Uniform use "a timestep embedding of 128 for the uniform diffusion models" — [arXiv 2506.10892 App. C](https://arxiv.org/abs/2506.10892).
  - UDLM script sets `time_conditioning=True` while its MDLM baseline is False — [eval_lm1b_gen_ppl.sh L52–L66](https://github.com/kuleshov-group/discrete-diffusion-guidance/blob/HEAD/scripts/eval_lm1b_gen_ppl.sh#L52).
  - GIDD always passes sigma — [gidd dit.py L394](https://github.com/dvruette/gidd/blob/HEAD/gidd/models/dit.py#L394).
- **Continuous diffusion keeps t.** Plaid adds a sinusoidal log-SNR embedding to the input — [plaid lib/models.py L179–L183](https://github.com/igul222/plaid/blob/HEAD/lib/models.py#L179).
- **RADD theory.** The concrete score in absorbing diffusion "can be expressed as conditional probabilities of clean data, multiplied by a time-dependent scalar in an analytic form". This is why t can be removed for absorbing diffusion but not in general — [arXiv 2406.03736 Abstract](https://arxiv.org/abs/2406.03736).
- **D3PM from scratch without t was much worse** (125.15 vs 82.34 PPL on LM1B) — [arXiv 2211.15029 Table 2](https://ar5iv.labs.arxiv.org/html/2211.15029).
- **Pretrained init plus a time embedding hurt** (LTE 92.53 vs TAD 78.76) — [arXiv 2211.15029 Table 2](https://ar5iv.labs.arxiv.org/html/2211.15029).
- **DiffusionGemma renoises with random tokens and has no time input.** It feeds "the full softmax distribution from the previous step" through a gated MLP (self-conditioning) — [vLLM blog](https://vllm.ai/blog/2026-06-10-diffusion-gemma); [modeling_diffusion_gemma.py L1223](https://github.com/huggingface/transformers/blob/main/src/transformers/models/diffusion_gemma/modeling_diffusion_gemma.py#L1223).
- **BD3-LM collapses per-block noise levels to a scalar.** In time-conditioned mode, `sigma = sigma.mean(-1).squeeze()` averages per-block sigmas before the adaLN. So even its time-conditioned option gives one global t for a sequence whose blocks are at different noise levels — [bd3lms diffusion.py L313](https://github.com/kuleshov-group/bd3lms/blob/HEAD/diffusion.py#L313).

### Inferences
- **Caching speedups do not apply to our sampler (inference from the mechanisms above).** MDLM and RADD gain by reusing the output when a step unmasks nothing, which happens often with many steps of small Δt under ancestral sampling. In LLaDA-style low-confidence / top-k semi-AR decoding, every step commits at least one token (SGLang's `LowConfidence` falls back to top-1), so the "unchanged" cache never hits. Removing t does not make our sampler faster. The costs of reintroducing t are elsewhere:
  1. **What t to feed during block decoding.** With a clean prefix, a partly masked current block, and fully masked future blocks, the "true" t is per-block or per-token. A single scalar (MDLM-style adaLN) would mis-describe the canvas.
     - The precedents are:
       - Zheng et al. conditioned on the measured masked ratio for the discrete ELBO, which is self-consistent at inference.
       - BD3-LM averages per-block sigma.
     - If we reintroduce t, conditioning on the actual fraction of masks in the current block (or per-token mask indicators) avoids train/sample mismatch. Feeding the sampler's nominal t_k does not.
  2. **Prefix KV caching (applies only with block-causal attention).**
     - Our model is fully bidirectional over the whole window (semi-AR is only the unmasking order). The prefix attends to the canvas, so its K/V change every step anyway. Exact prefix KV reuse is unavailable to us with or without t.
     - The adaLN cost appears only if we switch to block-causal attention (BD3-LM / LLaDA2.0 / SDAR style). There, global adaLN would modulate the clean prefix tokens by t, so their K/V would change every step. Exact prefix KV reuse (dInfer/SGLang-style) would then break unless t is applied only to the active block or the cache is computed at t=0.
  3. **Engine compatibility** (Q5).
  4. **Parameter overhead** at 35.8M (Q2 inferences).
- **Where t would most plausibly help us:** if we move toward uniform or hybrid noise, or token editing/remasking of already-committed tokens (as in LLaDA2.1 and DiffusionGemma). In that case x_t no longer reveals the noise level exactly. DiffusionGemma shows self-conditioning can replace explicit t there, so t is not the only option.

### Gaps
- No paper directly measures KV-cache or prefix-cache breakage from adaLN time conditioning in block diffusion. Point 2 is reasoning, not a reported measurement.
- No report of training instability caused by (or fixed by) a time embedding in text diffusion was found.
- How DiffusionGemma was trained (noise process, whether t was ever used) is unconfirmed.

---

## Q5. Do inference engines assume a model with no time input?

### Takeaway
Yes. Every engine examined builds its forward call from token IDs, positions, attention masks and KV cache only. None passes a timestep or noise level:
- llama.cpp `llama-diffusion-cli`;
- SGLang dLLM mode (LLaDA2.0, SDAR);
- dInfer;
- vLLM's DiffusionGemma integration, which adds only self-conditioning logits.

A time-conditioned model would need custom model code in each engine, and the CUDA-graph and chunked-prefill paths in SGLang and vLLM would need a new per-request scalar.

### Cited Findings
- **llama.cpp.**
  - The diffusion loop fills the canvas with mask tokens, sets `llama_set_causal_attn(ctx, false)`, and builds each step's batch as `batch.add(output_tokens[i], i, 0, true)`, i.e. token, position, seq id, logits flag. It then calls decode; there is no time input — [examples/diffusion/diffusion.cpp L120–L124, L208](https://github.com/ggml-org/llama.cpp/blob/master/examples/diffusion/diffusion.cpp#L208).
  - Supported examples are Dream, LLaDA (`--diffusion-block-length 32`) and RND1 — [examples/diffusion/README.md](https://github.com/ggml-org/llama.cpp/blob/master/examples/diffusion/README.md).
  - The "timestep-based" schedule (`--diffusion-eps`) is a sampler setting for how many tokens to unmask, not a model input — [diffusion-cli.cpp L189–L197](https://github.com/ggml-org/llama.cpp/blob/master/examples/diffusion/diffusion-cli.cpp#L189).
  - Per-model GGUF metadata such as `diffusion.shift_logits` is read, but there is no time key — [diffusion-cli.cpp L182–L186](https://github.com/ggml-org/llama.cpp/blob/master/examples/diffusion/diffusion-cli.cpp#L182).
- **SGLang dLLM.**
  - The `LowConfidence` algorithm's `step()` reads logits, finds `input_ids == self.mask_id`, and writes `forward_batch.input_ids.copy_(new_input_ids…)` "in-place to preserve the input_ids tensor identity (CUDA graph safe)". Only input IDs change between iterations — [python/sglang/srt/dllm/algorithm/low_confidence.py](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/dllm/algorithm/low_confidence.py).
  - The design reuses chunked prefill: "Block Diffusion utilizes a block-wise causal mask… We can view Block Diffusion as a functional extension to the existing Chunk Prefill mechanism", and the diffusion algorithm "drive[s] the Model Runner… until the entire Block (e.g., all 32 tokens) is decoded" — [LMSYS blog 2025-12-19](https://lmsys.org/blog/2025-12-19-diffusion-llm).
  - Supported: LLaDA2.0 mini/flash and SDAR-8B/30B-A3B. `--dllm-algorithm LowConfidence|JointThreshold`; LowConfidence `block_size` defaults to 32 for `LLaDA2MoeModelLM` — [SGLang docs](https://sgl-project.github.io/_sources/supported_models/text_generation/diffusion_language_models.md).
- **dInfer (inclusionAI).** Calls are `model(x.data).logits[:, block_loc.start:block_loc.end]` and `model(x[:, block_loc.start:], past_key_values=past_key_values, use_cache=True, …)`. Bundled models are LLaDA, LLaDA2-MoE and fused OLMoE variants — [python/dinfer/decoding/generate_uniform.py L337–L357](https://github.com/inclusionAI/dInfer/blob/HEAD/python/dinfer/decoding/generate_uniform.py#L347).
- **vLLM DiffusionGemma.**
  - The integration reuses the speculative-decoding path. The ModelState "prepares the canvas embeddings, sets per-request causal or bidirectional attention". The forward inputs are canvas tokens, a self-conditioning signal and attention metadata, and "prefix caching works without modification because committed KV is written the same way as in an autoregressive model" — [vLLM blog](https://vllm.ai/blog/2026-06-10-diffusion-gemma).
  - The HF reference decoder signature has no time argument — [modeling_diffusion_gemma.py L1223](https://github.com/huggingface/transformers/blob/main/src/transformers/models/diffusion_gemma/modeling_diffusion_gemma.py#L1223).
- **LLaDA's own reference sampler** calls `model(x, attention_mask=attention_mask).logits` — [generate.py L154–L158](https://github.com/ML-GSAI/LLaDA/blob/HEAD/generate.py#L154).

### Inferences
- **Our no-t architecture matches LLaDA 1.0's interface** (tokens, positions, mask-token canvas, block length 32 for unmasking). Which engines that opens differs:
  - **llama.cpp** (`llama-diffusion-cli`) and **dInfer** cover LLaDA 1.0-style full-bidirectional models.
  - **SGLang's** dLLM docs list only block-diffusion models (LLaDA2.0, SDAR). A full-bidirectional LLaDA-1.0-style model is not on that path without block-diffusion (block-causal) training.
  - **Unverified:** that GGUF conversion would need only Llama-style tensors plus a mask id. Conversion goes through the LLaDA architecture path in `convert_hf_to_gguf.py`, which was not read.
- **Reintroducing an adaLN time embedding would remove that drop-in path.** Every engine would need custom model code and a per-request scalar threaded through batching and CUDA graphs. Of the options considered, only an additive embedding computed from the visible mask count would keep the forward signature unchanged, because the model could compute it internally from `input_ids == mask_id`.
- **Self-conditioning appears to be the 2026 mechanism that engines accommodate.** vLLM accommodated DiffusionGemma's self-conditioning by passing extra logits, so if we want an extra conditioning signal, self-conditioning has a serving precedent that time conditioning lacks.

### Gaps
- No engine documentation explicitly states "time-conditioned models are unsupported". The conclusion is from reading the forward/batch construction code.
- Not checked: any MLX, TensorRT-LLM or ONNX diffusion runtimes, and the SGLang `JointThreshold` algorithm internals beyond the file size.
- Mercury and Gemini Diffusion serving stacks are proprietary, with no public information.
