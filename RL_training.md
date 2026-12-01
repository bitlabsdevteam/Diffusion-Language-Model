# Reinforcement learning fine-tuning for our diffusion language model

**From an existing pre-trained + SFT checkpoint to a reward-optimized masked DLM**

Prepared: **1 December 2026**. Project source inspected at commit `ab7867e1cc459fbba5e4c3d84c372b9d75b1daaf`.

This is an implementation and training guide. The RL modules and CLI described as **proposed** below still need to be built. The mathematical examples are explanatory; the suggested local hyperparameters are starting points, not measured results on our checkpoint.

The starting assumption is your report that pre-training and SFT are complete. Some older project documents still describe those runs as pending; they are not evidence about the checkpoint you now have. Use the actual SFT artifact and its configuration as the source of truth.

## Contents

1. [Purpose and recommended route](#1-purpose-and-recommended-route)
2. [What we already have](#2-what-we-already-have)
3. [RL concepts in plain language](#3-rl-concepts-in-plain-language)
4. [Why ordinary language-model RL needs changes](#4-why-ordinary-language-model-rl-needs-changes)
5. [Algorithm A: d1-style diffu-GRPO](#5-algorithm-a-d1-style-diffu-grpo)
6. [Algorithm B: stored-trajectory REINFORCE](#6-algorithm-b-stored-trajectory-reinforce)
7. [Step-by-step training procedure](#7-step-by-step-training-procedure)
8. [Reference scoring and loss code](#8-reference-scoring-and-loss-code)
9. [Starting configuration and compute planning](#9-starting-configuration-and-compute-planning)
10. [Implementation map for this repository](#10-implementation-map-for-this-repository)
11. [Correctness checks before a real run](#11-correctness-checks-before-a-real-run)
12. [Evaluation and checkpoint selection](#12-evaluation-and-checkpoint-selection)
13. [Troubleshooting](#13-troubleshooting)
14. [Experiment sequence](#14-experiment-sequence)
15. [Checkpointing, resuming, and deployment](#15-checkpointing-resuming-and-deployment)
16. [Frequently asked questions](#16-frequently-asked-questions)
17. [Primary sources and evidence boundaries](#17-primary-sources-and-evidence-boundaries)

## 1. Purpose and recommended route

**Yes: our masked diffusion language model can be fine-tuned with reinforcement learning.** RL changes the training objective and training pipeline; it does not require replacing the bidirectional Transformer with an autoregressive model.

The practical objective for this project is initially:

> Generate coherent short Stories that satisfy the user's requested words and sentences more reliably than the SFT model.

That matches our TinyStories pre-training and TinyStoriesInstruct SFT. Mathematics, code execution, or general chat rewards are possible in other settings, but should follow evidence that the starting model can already attempt those tasks.

### Recommended first experiment

1. Initialize the trainable model from the **SFT checkpoint**.
2. Keep a frozen copy of that checkpoint as a **reference model**.
3. Give the trainable model several prompts and generate multiple Stories for each prompt.
4. Score required-word and required-sentence adherence with deterministic functions.
5. Compare each Story's reward with the other Stories for the same prompt.
6. Optimize a **d1-inspired diffu-GRPO surrogate**, using fully masked response scoring and same-position token targets.
7. Evaluate against the unchanged SFT model on separate prompts, including Story quality and forgetting.

This route can reuse our existing confidence-based sampler. It is computationally simpler to add than replaying every denoising state, but its probability estimates are **approximations**. The published d1 work establishes that such an approach can improve a masked DLM; it does not establish that our model will achieve the same improvements. [S1, S2]

For a mathematically transparent policy-gradient baseline, Section 6 defines a different route: stochastic generation with a **model-independent reveal schedule**, followed by stored-trajectory REINFORCE. That route requires a sampler change and more replay work. It is useful for understanding and testing the distinction between an exact trajectory score and a denoising surrogate.

### Deliverable of an RL run

The result is another checkpoint of the same model architecture:

```text
Pre-training checkpoint
        |
        v
SFT checkpoint --------------------> frozen SFT reference
        |
        v
RL actor: generate -> score -> update -> repeat
        |
        v
Selected RL checkpoint + tokenizer + generation settings + evaluation
```

The reference model and reward function are training components. Ordinary inference with the resulting checkpoint does not require them.

## 2. What we already have

Paths in this guide are relative to **`DLM/`**, the actual repository root.

| Component | Existing implementation | Relevance to RL |
|---|---|---|
| Denoiser | [`dlm/model.py`](dlm/model.py), `DiffusionTransformerLM` | `forward(input_ids, attention_mask=None)` returns `[batch, length, vocabulary]` logits. Predictions are at the masked token's own position. |
| Architecture | `DLMConfig`, `Attention`, `SwiGLU` | Bidirectional attention, RoPE, RMSNorm, tied embedding/head, no timestep embedding. Base defaults are approximately 35.8M parameters, vocabulary 8,192, maximum length 512. Read the loaded config for actual values. |
| Supervised diffusion objective | [`dlm/diffusion.py`](dlm/diffusion.py) | Corruption and schedule-weighted masked-token cross-entropy. Useful for optional SFT replay and forgetting evaluation. |
| SFT data and chat formatting | [`fine-tuning/ft_data.py`](fine-tuning/ft_data.py) | `encode_prompt`, `build_instruction`, `SftCache`, and the TinyStoriesInstruct fields. |
| SFT trainer | [`fine-tuning/ft_train.py`](fine-tuning/ft_train.py) | Loading, optimization, evaluation, resume, and merged checkpoint export patterns. |
| Instruction generation | [`fine-tuning/ft_sample.py`](fine-tuning/ft_sample.py) | `generate_story` wraps `dlm.sample.diffusion_generate` with an instruction prompt. |
| Diffusion decoder | [`dlm/sample.py`](dlm/sample.py) | Samples candidate tokens, commits the most confident positions inside a decoding block, and stops after a block containing an end token. |
| Control metrics | [`fine-tuning/ft_eval.py`](fine-tuning/ft_eval.py) | Required words, requested sentence, dialogue/summary proxies, repetition, length, and forgetting. |
| Optional LoRA | [`fine-tuning/ft_lora.py`](fine-tuning/ft_lora.py) | Adapters on `attn.qkv`, `attn.out`, `mlp.w1`, `mlp.w3`, `mlp.w2`; merged exports preserve the plain checkpoint interface. |

The active SFT implementation is in `fine-tuning/`. The older `dlm.train` SFT entry remains a stub; it is not the trainer to extend by assuming it already performs SFT.

### Checkpoint and token contracts

Our SFT formatting is:

```text
[BOS]<|user|>
{instruction}
<|assistant|>
{story}
<|end|>
[EOS]
```

Important details verified in the implementation:

- `ft_data.encode_prompt()` returns the chat header **without `[BOS]`**. `diffusion_generate()` prepends `[BOS]`. Add it exactly once.
- The configured special IDs are normally `[PAD]=0`, `[BOS]=2`, `[EOS]=3`, `[MASK]=4`, and `<|end|>=8`. Resolve them from the saved tokenizer and check them against the model configuration.
- SFT packs whole examples with `[PAD]` in unused positions. It does **not** use LLaDA's original EOS-padding recipe. `[PAD]` is excluded from denoising loss and attention keys.
- `[MASK]` is a real, visible input symbol. It must remain an attention-visible position, unlike `[PAD]`.
- `load_checkpoint()` in `dlm.sample` loads the model and its saved tokenizer from either a local checkpoint layout or the supported Hub layout.
- `best/` and `final/` SFT exports are merged plain models even if SFT used LoRA. A training `resume.pt` may have a different structure and should not be treated as a ready inference folder.
- The current model is a custom `torch.nn.Module`, not a Hugging Face `PreTrainedModel`. Stock autoregressive trainers are not drop-in replacements.

## 3. RL concepts in plain language

### 3.1 The learning loop

SFT says: **"Here is a good response; learn to reproduce responses like it."**

RL says: **"Try responding; use the score to improve your future attempts."**

For example:

```text
Prompt: Write a short story. Words: cat, ball, moon.

Story A: coherent story using all three words       -> high reward
Story B: coherent story missing two required words -> lower reward
Story C: repeated list of the three words          -> high word coverage,
                                                      poor Story quality
```

The third case explains why **choosing the reward is part of designing the algorithm**. A word checker measures word coverage, not coherence. We need separate quality checks even if the training reward is easy to compute.

### 3.2 Vocabulary

| Term | Meaning here |
|---|---|
| Agent / actor | The DLM being trained. |
| Policy | The rules/probabilities used to generate an answer: model weights together with the chosen sampler. |
| State | The prompt plus the partially masked response at a denoising step. |
| Action | A stochastic generation decision, such as the token values revealed at selected positions. |
| Rollout | One complete attempt: generation from the initial masks to the returned Story. |
| Reward | A numerical assessment of that attempt. |
| Reward function | Code or a scoring model that produces the reward. |
| Advantage | How much better or worse this attempt was than a comparison baseline. |
| Old / behavior policy | The actor as it was when the current rollout batch was collected. |
| Reference policy | A usually fixed SFT model used to discourage excessive drift. It is distinct from the old policy. |
| Policy gradient | A gradient that increases the probability of rewarded behavior. |
| KL penalty | A penalty for differing from a reference probability distribution. Specify which distributions and whether the quantity is approximate. |
| PPO | Proximal Policy Optimization: updates using old/current probability ratios with a clipped surrogate objective. |
| GRPO | Group Relative Policy Optimization: uses other attempts on the same prompt as a reward baseline, avoiding a separately trained value model. |
| RLVR | RL with verifiable rewards: feedback from checkable outcomes or constraints. |
| RLHF | RL from human feedback, often through a reward model learned from human preferences. |
| LoRA | A parameter-efficient way to change weights. It can be used with SFT or RL; it is not itself an RL algorithm. |

The first proposed run is RL with verifiable **constraints**, not proof that the whole Story is good. A separate learned reward model, human grading of every rollout, and a critic network are unnecessary for that experiment.

### 3.3 What changes in the objective?

For our supervised loss, write:

$$
\mathcal L_{\mathrm{SFT}} =
\mathbb E_{q,y,t,z}\left[
\frac{w(t)}{N_y}\sum_{j\in M(z)}
-\log f_\theta(y_j\mid q,z)
\right].
$$

Here `y` is the desired response, `z` is its corrupted version, `M(z)` contains corrupted response positions, `N_y` is the number of eligible response targets, and `w(t)=p'(t)/p(t)` in our implementation. Prompt tokens stay visible. The concrete implementation averages over packed Blocks; this equation shows one example for clarity. [S5; `dlm/diffusion.py`]

The conceptual RL objective is instead:

$$
J(\theta)=\mathbb E_{q,\,y\sim\pi_\theta(\cdot\mid q)}[R(q,y)].
$$

The response now comes from the actor, and the reward evaluates that response. The reward can be a non-differentiable string checker: policy-gradient methods differentiate model probabilities, not the string-matching code. [S6]

## 4. Why ordinary language-model RL needs changes

### 4.1 Autoregressive log-probabilities are not denoiser log-probabilities

A causal language model normally computes:

$$
\log\pi_\theta(y\mid q)=\sum_j\log p_\theta(y_j\mid q,y_{<j}).
$$

Its shifted logits and causal attention mask make a single teacher-forced forward pass sufficient to score those factors.

Our DLM sees both left and right context and predicts the missing token **at the same position**. Two shortcuts would be wrong:

1. Feed `prompt + visible_response` and use `logits[:, :-1]` against `tokens[:, 1:]`.
2. Remove the shift but still expose every target in the input.

The first misaligns the trained prediction convention. Both expose response information that was unavailable when a masked token was generated. Merely obtaining a differentiable number does not make it the probability of the generated answer. [S1, S2, S5]

Every joint distribution still obeys the chain rule. The problem is that our ordinary denoiser forward pass does not provide those autoregressive conditional factors for the iterative decoder's output distribution.

### 4.2 There are three different probability objects

| Object | What it describes | How we use it |
|---|---|---|
| Denoiser conditional | Probability of a token at one position under a particular masked input | Read directly from same-position softmax logits. |
| Trajectory probability | Probability of a complete sequence of stochastic denoising actions | Can be scored for a suitably defined sampler using its stored states/actions. |
| Final-answer probability | Probability of the final answer after summing over all ways to generate it | Generally expensive/intractable for our multistep decoder. |

An SFT denoising loss estimates a likelihood-bound objective. Exponentiating its negative does not automatically give the exact probability of the temperature-adjusted, confidence-based decoder used for rollouts.

### 4.3 Required changes at a glance

| Area | SFT / common AR implementation | Diffusion RL requirement |
|---|---|---|
| Training examples | Prompt plus teacher response | Prompt plus actor-generated response and reward metadata |
| Generation | Left-to-right `generate()` in an AR trainer | Our iterative masked decoder |
| Alignment | Often shifted next-token logits | Same-position masked targets |
| Probability scoring | Causal teacher forcing | Explicit denoising surrogate **or** stored pre-action trajectory states |
| Feedback | Correct target token | Outcome reward and advantage |
| Prompt masking | Prompt protected in our SFT | Protected in rollouts; optional controlled prompt corruption in d1-style scoring |
| Loss weighting | Diffusion `p'/p` weighting | Not inherited automatically by the RL objective |
| Padding/stopping | AR EOS-based token span | Separate response canvas, actually generated positions, stop boundary, and padding |
| Model versions | One trainable model | Actor, old scores/behavior version, frozen SFT reference |
| Validation | Denoising loss | Task success, quality, diversity, drift, compute, and denoising loss |

## 5. Algorithm A: d1-style diffu-GRPO

This section explains the published method and then specifies the deliberate adaptations for our repository. The core sources are d1 v2 and its pinned released implementation. [S1–S4]

### 5.1 Generate a group of responses

For each original prompt `q`, generate `G` independent responses using the old actor and an explicitly recorded stochastic diffusion sampler:

$$
y_1,\ldots,y_G\sim\pi_{\mathrm{old}}(\cdot\mid q).
$$

Each generation starts from its own masked response canvas. Keep the original prompt visible during generation. Use distinct random streams; resetting the seed to the same number for every candidate would defeat the group comparison.

### 5.2 Score the responses and compute group-relative advantages

Let `r_i = R(q,y_i)`. d1 uses **mean-centered rewards**:

$$
\bar r=\frac1G\sum_{i=1}^{G}r_i,
\qquad A_i=r_i-\bar r.
$$

Example:

```text
Rewards:     [1.000, 0.500, 0.000, 1.000]
Group mean:   0.625
Advantages:  [0.375, -0.125, -0.625, 0.375]
```

The advantage is attached to each retained response token in the surrogate objective.

**Important distinction:** original DeepSeekMath GRPO divides by the group's reward standard deviation. d1's equation and released trainer do not. Adding that division is an algorithm variant, not an exact d1 port. [S1, S2, S7]

If every response has the same reward, all these advantages are zero. The reward-driven policy term then supplies no gradient for that group. `G=1` has the same problem. A KL or SFT term can still supply a gradient.

### 5.3 Construct the diffusion-specific scoring input

For each generated response, form:

```text
Scoring input:  perturbed_prompt + [MASK] [MASK] ... [MASK]
Targets:       generated response tokens at their original positions
```

In d1:

- **All response canvas positions are masked** for scoring.
- Prompt tokens are independently masked with a small probability.
- A single denoiser pass scores the generated target at each response position.
- The old, current, and reference models are evaluated on **the same scoring view**.

The experiment setting is prompt-mask probability **0.15**; the configuration-class default differs. Randomly masking part of the response and applying `1/t` is not this d1 estimator. [S1–S4]

For a perturbed prompt `q'` and response capacity `N`:

$$
\ell_{\theta,i,j}=\log f_\theta(y_{i,j}\mid q'\oplus[M]^N).
$$

These are normalized categorical token scores under the **one-step masked input**. The generated responses came from multistep decoding, so these scores are proxies for the rollout policy, not exact rollout log-probabilities.

Our first port should use `prompt_mask_probability=0`. Then test small prompt corruption while protecting `[BOS]`, chat markers, and padding. This protects the formatting our small model learned, but differs from d1's code, which masks prompt positions without that special-token protection. Record the change as a local adaptation.

### 5.4 Compute tokenwise old/current ratios

$$
\rho_{i,j}=\exp(\ell_{\theta,i,j}-\ell_{\mathrm{old},i,j}).
$$

This ratio is **per token**. The d1 objective does not exponentiate a mean or a sum across the entire response before clipping.

- `exp(sum(logp_new - logp_old))` is a different, sequence-level construction.
- `exp(mean(logp_new - logp_old))` is a geometric-mean ratio, not a sequence probability ratio.
- Multiplying by the pre-training cosine/linear ELBO weight is another change, not part of this RL scorer.

The old score must remain fixed throughout all updates that reuse a rollout batch. Detaching the **current** score on every reused update would keep the numerical ratio at one and remove the intended old-policy comparison.

### 5.5 Clip the policy term

For clipping width `epsilon`:

$$
u_{i,j}=\min\left(
\rho_{i,j}A_i,
\operatorname{clip}(\rho_{i,j},1-\epsilon,1+\epsilon)A_i
\right).
$$

Intuition: increase the score of above-average responses and decrease that of below-average responses, while limiting the incentive for very large ratio changes on reused samples.

This is an optimization surrogate. Clipping does not guarantee a particular bound on the actual diffusion decoder's KL divergence.

### 5.6 Add a reference penalty

The released trainer uses:

$$
d_{i,j}=\ell_{\mathrm{ref},i,j}-\ell_{\theta,i,j},
\qquad k_{i,j}=\exp(d_{i,j})-d_{i,j}-1.
$$

The reference is the frozen SFT initialization. `k` is nonnegative in exact arithmetic and zero for identical selected-token probabilities.

For normalized current and reference distributions `p` and `r`, both positive on the same permitted support, and an action sampled from `p`, the expectation of `r(a)/p(a) - log(r(a)/p(a)) - 1` equals `KL(p || r)`. This identity does not generally hold for uncorrected old-policy samples or when the reference has mass outside the current sampling support. An unbiased KL **value estimator** also does not, by itself, establish an unbiased KL gradient when the samples are detached.

Here the selected targets came from the old multistep decoder, not the current fully masked surrogate distribution. Therefore describe this term as a **sampled KL proxy / reference regularizer**, not an exact decoder KL measurement. [S2, S7, S8]

An alternative is full-vocabulary categorical KL on each scoring position:

$$
K_j=\sum_v p_{\theta,j}(v)\log\frac{p_{\theta,j}(v)}{p_{\mathrm{ref},j}(v)}.
$$

That is exact for those one-step categorical distributions. It still is not the final-answer KL of the iterative decoder, and it changes cost, scale, and the objective relative to d1's released trainer.

### 5.7 Reduce to a scalar loss with an explicit convention

Let `m_ij` select the generated response through its first stop token, inclusive, excluding padding and ungenerated slots.

The released code's token-weighted convention is:

$$
\mathcal L_{\mathrm{RL}}=
\frac{\sum_{i,j}m_{i,j}\left[-u_{i,j}+\beta k_{i,j}\right]}
{\sum_{i,j}m_{i,j}}.
$$

**Minimize** this expression. The negative sign on the policy term and positive sign on the penalty matter.

The paper's **policy term** averages tokens within each response, then averages responses. Its Equation (4) separately subtracts a KL between mean-field sequence distributions. The released trainer instead uses sampled tokenwise `exp(delta) - delta - 1` penalties and averages both policy and penalty terms over retained tokens in each local minibatch. Longer responses have more influence under this token weighting. These KL constructions and reductions also differ in scale, so their numerical `beta` values are not automatically equivalent. [S1, S2]

For our first implementation, use the token-weighted expression above with a denominator over the **whole effective update batch**. Weight microbatch contributions by their retained-token counts. This explicitly extends the released local-minibatch convention to avoid accidental weighting changes when microbatch sizes differ. Log the choice as `reduction=global_token_mean`.

### 5.8 Reuse and mask-view bookkeeping

Use `mu` to mean optimizer updates per fresh rollout batch, independently of gradient accumulation.

For `mu > 1`:

1. Generate responses before any of these updates.
2. Create the scoring views to be used by the updates.
3. Cache old and reference scores for **every view**, before changing actor weights.
4. On each update, compute current scores on the matching view.
5. Keep rewards, advantages, old scores, and the frozen reference unchanged during this reuse cycle.

A full old-model copy is optional if all needed old scores have been cached. A fixed reference and old scores serve different purposes and cannot replace each other.

Start with `mu=1`. The initial old/current ratios will be one, but the numerator still has a gradient; clipping simply has no numerical effect at that initial point. Batch reuse can be added after the basic path works.

### 5.9 Paper, released settings, and our port

| Choice | d1 paper / released main-task setup | Proposed local port |
|---|---|---|
| Model | LLaDA-8B-Instruct, sometimes additional reasoning SFT | Our actual approximately 36M SFT checkpoint |
| Reward domain | Math, planning, coding | Story word/sentence constraints first |
| Group size | Released configuration: 6 | Start with 4 |
| Response capacity / denoising steps | 256 / 128 | Pilot with 256 / 64, measure quality and real calls |
| Prompt corruption | Experiment: 0.15 | Start at 0; later lexical prompt corruption as an ablation |
| Response scoring | All response positions masked | Same, preserving the original response canvas |
| Advantage | Reward minus group mean | Same |
| Ratios | Per-token surrogate ratios | Same |
| Reduction | Paper per-response; code local token mean | Explicit effective-batch token mean |
| Reuse | 12 updates for GSM8K/MATH, 8 for Countdown/Sudoku task scripts | Start with 1 |
| Ratio clip / beta | Released YAML: 0.5 / 0.04 | Illustrative: 0.2 / 0.04 |
| Parameter updates | LoRA in the reported setup | Full fine-tuning first; optional local LoRA |

This is a **d1-inspired adaptation**, not a reproduction of d1's reported experiment. The pinned release also contains assumptions specific to its PEFT/reference path and mask caching. Port the algorithm deliberately rather than copying its trainer constructor unchanged. [S2–S4]

## 6. Algorithm B: stored-trajectory REINFORCE

This section derives a standard policy-gradient baseline for a **new, explicitly defined masked sampler**. It is not the d1 algorithm. The justification is the score-function policy-gradient identity. [S6]

### 6.1 Make the sampler's stochastic decisions tractable

Use the same denoiser but define generation as follows:

1. Start with the prompt and a fixed-capacity masked response.
2. Before sampling token values, choose the order/sets of positions to reveal using a fixed schedule or a random permutation independent of model parameters and token proposals.
3. At step `t`, evaluate the stored pre-action state `s_t`.
4. Sample token values independently at the selected positions `S_t` from the actual temperature-adjusted categorical distributions.
5. Commit those values. Each response position is revealed once in the simple version.
6. Finish the canvas and apply a fixed stop-token truncation function to obtain the scored text.

A random order within each decoding block retains parallel masked generation without making position selection depend on token confidence. The existing linear or cosine `commit_plan` can still determine **how many** positions are revealed at each step.

For a first derivation, use positive temperature, a fixed permitted vocabulary, and no top-k/top-p or classifier-free guidance. Ban `[MASK]` and `[PAD]` from output, then normalize over the remaining vocabulary.

### 6.2 Score the actual trajectory

Let `g_theta,j(a | s_t)` be the actual categorical used for sampling, including temperature and fixed token bans. If several positions are sampled in parallel, their conditional joint probability is the product at that shared pre-action state:

$$
\log\pi_\theta(a_t\mid s_t)=
\sum_{j\in S_t}\log g_{\theta,j}(a_{t,j}\mid s_t).
$$

For the complete trajectory `tau`, with a model-independent schedule:

$$
\nabla_\theta\log P_\theta(\tau\mid q)=
\sum_t\sum_{j\in S_t}
\nabla_\theta\log g_{\theta,j}(a_{t,j}\mid s_t).
$$

The schedule's probability can appear in the trajectory probability, but its derivative is zero because it is independent of the actor parameters.

An on-policy REINFORCE loss is:

$$
\mathcal L_{\mathrm{RF}}=-\frac1B\sum_i
\operatorname{stopgrad}(R_i-b_i)
\sum_{t,j\in S_{i,t}}\log g_{\theta,j}(a_{i,t,j}\mid s_{i,t}).
$$

**Sum sampled-action log-probabilities; average trajectories.** Dividing each trajectory by its variable number of actions changes the weighting. A common fixed denominator only rescales the whole objective.

### 6.3 Use an action-independent baseline

For `G > 1` independently sampled responses to one prompt, a leave-one-out baseline is:

$$
b_i=\frac{1}{G-1}\sum_{j\ne i}R_j.
$$

It excludes the current response's own reward. This preserves the usual action-independent-baseline argument. Inclusive group centering scales the expected exact on-policy gradient by `(G-1)/G`; multiplying the centered advantage by `G/(G-1)` gives the leave-one-out form. This statement does not prove that d1's approximate gradient is unbiased.

### 6.4 What must be stored and replayed?

Store the initial prompt/canvas, reveal sets, sampled token IDs, sampling configuration, and enough information to reconstruct every pre-action state. Store old action log-probabilities too if later experimenting with reuse.

Generate under `torch.no_grad()`, then replay with gradients enabled **before changing actor parameters**. Accumulate all trajectory/microbatch contributions, take one optimizer step, and collect fresh rollouts. Replaying the same trajectories again after updating the actor is no longer that fresh on-policy estimator.

Disable dropout or explicitly replay its randomness. `model.eval()` disables dropout but does not itself disable autograd.

### 6.5 Why our existing confidence decoder needs a change for this route

`dlm.sample.diffusion_generate` samples proposals across a decoding block, scores their confidence, and commits the highest-confidence proposals. The chosen positions depend on both model probabilities and proposed token values.

Consequently, multiplying only the committed tokens' raw softmax probabilities does not include the probability of the selection event. Saving the chosen positions does not turn them into an independent schedule. Discarded proposals can affect which tokens get selected.

A faithful exact-policy treatment would require a tractable induced transition distribution or an explicitly modeled selection policy. The simple baseline avoids that difficulty by selecting positions independently **before** sampling token values.

The existing trace can help reconstruct committed states, but it is not an exact probability record for the confidence-selected policy.

### 6.6 Temperature, remasking, and end-token details

- If sampling uses `softmax(logits / temperature)`, score that distribution, not untempered `softmax(logits)`.
- If using vocabulary restrictions, score the renormalized restricted categorical.
- Greedy `temperature=0` is not sampling from a finite-temperature softmax and cannot be combined with its log-probabilities as an exact on-policy score-function estimator.
- If already committed tokens can be remasked/resampled, include the corresponding stochastic decisions. Final tokens alone omit earlier actions that affected context.
- With bidirectional arbitrary-order generation, a token **after** the final first EOS may have influenced a token before it. For the fixed-canvas trajectory baseline, retain all sampled actions in the trajectory score even though reward text is truncated at the first stop token.
- Later blocks that were never generated have no sampled actions. If adding early stopping, define and replay that temporal process explicitly.

Algorithm B's exactness argument assumes the fixed permitted vocabulary specified in Section 6.1. Adding model-dependent top-k/top-p introduces support boundaries and nondifferentiabilities. Matching the renormalized sampling probabilities is necessary, but does not make that extension automatically inherit the fixed-support argument or guarantee valid old/current importance ratios.

### 6.7 Optional exact trajectory-reference objective

With matching schedule laws and compatible action support, define:

$$
C_\theta(\tau)=\log\frac{P_\theta(\tau\mid q)}{P_{\mathrm{ref}}(\tau\mid q)}
=\sum_{t,j}\left[\log g_{\theta,j}-\log g_{\mathrm{ref},j}\right].
$$

Then `E[C_theta]` under fresh current-policy trajectories is a **trajectory KL**. For the objective `E[R - beta*C_theta]`, a valid score-function gradient uses detached `R - beta*C_theta - b` multiplying the complete trajectory score. The extra explicit derivative has expectation zero by the normalized-policy score identity. [S6]

This is a separate regularized objective, with a sequence/action-count-dependent scale. It is not d1's tokenwise sampled KL proxy. Start with an unregularized tiny synthetic check if the purpose is verifying the basic gradient; add reference regularization as a separately validated change.

## 7. Step-by-step training procedure

The main procedure below implements **Algorithm A**, the recommended practical first route.

### Step 1: Select and verify the SFT artifact

Record:

- Actual SFT checkpoint directory/revision and weight hash.
- Exact tokenizer files and their hashes.
- Architecture config, sequence-length limit, special IDs, and chat formatting.
- SFT generation schedule and stopping behavior.
- Whether weights are merged or require adapters.

Load the actor with the checkpoint's tokenizer. Do not retrain the tokenizer, resize embeddings, or reinitialize the Transformer for RL.

If using the CLI examples below, substitute real directories. `TOKENIZER_DIR` must be the folder containing the matching `tokenizer.json`, which can be inside the checkpoint or at the top level of a Hub snapshot.

```bash
export SFT_DIR="/path/to/actual/sft/final"
export PRETRAIN_DIR="/path/to/actual/pretrained/checkpoint"
export TOKENIZER_DIR="/path/to/matching/tokenizer"
```

Generate a small baseline using the existing CLI, from `DLM/`:

```bash
.venv/bin/python fine-tuning/run_ft.py generate \
  --ckpt "$SFT_DIR" \
  --tokenizer-dir "$TOKENIZER_DIR" \
  --words cat,ball,moon \
  --n 4 \
  --temperature 0.8 \
  --max-new-tokens 256 \
  --schedule auto
```

This command exists today. Inspect completion quality, constraint success, diversity, and termination. These observations determine the first task's difficulty and response budget.

### Step 2: Define a narrow success criterion

For example:

> Improve all-required-words success on held-out instruction prompts at a fixed generation budget, while preserving Story coherence, sensible length, and unconditional language quality relative to SFT.

Choose the tolerated quality/forgetting changes before selecting the best RL checkpoint. A raw training-reward increase is not the complete success criterion.

Start with one control type, such as required words. Add verbatim sentences after the first loop is understood. Dialogue, moral value, twists, and summary adherence need better semantic evaluation than quote counts or word overlap.

### Step 3: Build prompt-only RL data

Reuse the instruction fields parsed by `ft_data.SftCache`, but create a separate deterministic RL prompt manifest. An example record is:

```json
{
  "prompt_id": "train-record-00123-words",
  "source_record_id": "train-record-00123",
  "instruction": "Write a short story.\nWords: cat, ball, moon",
  "requirements": {
    "w": ["cat", "ball", "moon"],
    "f": [],
    "s": null,
    "r": null
  },
  "condition": "words",
  "split": "rl_train"
}
```

The reference Story is not part of the generation input. Keep it separately only if needed for SFT replay or evaluation.

Split rules:

1. Partition by **source record**, before generating multiple instruction variants.
2. Keep RL training, model-selection, and final-test prompts disjoint.
3. Deduplicate prompt/requirement combinations and document unavoidable vocabulary overlap.
4. Sample train prompts from the training split, not from `ft_eval.select_prompts()` on `valid`.
5. If SFT selection already used an entire validation set, do not call another subset of it an untouched end-to-end test. Use additional held-out records or new compositional prompts where possible, and state the exposure history.
6. TinyStoriesInstruct overlaps the base Story domain; a held-out RL prompt is not automatically unseen pre-training text.

Keep only constraints actually placed in that prompt. A record might contain words, a summary, and a sentence, but a words-only prompt must not be rewarded or penalized for its unrequested fields.

Initially use one prompt-response example per model row. Packing independent RL examples into one bidirectional row without a segment attention mask lets them attend to each other and changes the intended conditional task.

### Step 4: Implement and inspect the reward function

For a words prompt:

$$
C_{\mathrm{words}}=
\frac{\#\text{requested distinct words present}}{\#\text{requested distinct words}}.
$$

Use a documented lexical normalization policy. For the current English tasks, case folding, whitespace normalization, and whole-word matching are reasonable. A substring search must not credit `cat` inside `concatenate`. Deduplicate requirements before computing coverage.

For a requested sentence, define whether "verbatim" means byte-identical or normalized for case/whitespace. The existing `ft_eval.score` uses normalized matching; label that correctly. If combining word and sentence rewards, average only applicable components; missing constraints must not earn automatic points.

One **illustrative**, inspectable initial reward is:

$$
R(q,y)=
\begin{cases}
-1,&\text{if the returned Story is empty},\\
C(q,y)-0.2\,\mathrm{repeat4}(y)-0.1\,\mathbf1[\text{unfinished}],&\text{otherwise}.
\end{cases}
$$

Here `C` is word coverage for the first experiment. `repeat4` is `1 - unique_4grams / total_4grams`, with zero when no 4-grams exist. The penalty coefficients are local design choices, not values from d1. Decide whether 4-grams are over lexical words or tokenizer IDs and keep that choice fixed.

Before training, manually inspect reward outputs for:

- A coherent Story satisfying every requested word.
- A Story satisfying only some requirements.
- A word list containing all requirements.
- A repeated sentence, an empty response, and an early-stop response.
- Constraint text occurring only in the prompt, or only after the first stop token.
- A required word repeated many times, which must not earn extra coverage.

This reward still does not fully measure coherence. Record each component separately and inspect generated text. A frozen SFT reference helps limit drift but is not a substitute for quality evaluation.

For later tasks, the same interface can accept a mathematical answer verifier, code-test result, or frozen preference model. The reward implementation must be versioned independently of actor weights.

### Step 5: Measure the untouched SFT baseline

Run the exact prompts, response capacity, sampler schedule, number of attempts, and stopping rules planned for evaluation.

The existing control evaluator can establish the pre-training-to-SFT comparison:

```bash
.venv/bin/python fine-tuning/run_ft.py eval \
  --base "$PRETRAIN_DIR" \
  --sft "$SFT_DIR" \
  --tokenizer-dir "$TOKENIZER_DIR" \
  --cache fine-tuning/data/cache \
  --pretrain-cache data/tokens \
  --n 50 \
  --steps 64 \
  --max-new-tokens 256 \
  --out fine-tuning/reports/before_rl
```

The cache directories must exist. This is an initial diagnostic, not a statistically sufficient evaluation by itself. Save per-prompt outputs and seeds. Use a separate RL evaluator for the reward components, group statistics, independent final-test split, and confidence intervals.

### Step 6: Create the actor and frozen SFT reference

For full fine-tuning:

```python
import copy

from dlm.sample import load_checkpoint

actor, tokenizer = load_checkpoint(sft_dir, device="cpu")
reference = copy.deepcopy(actor)
reference.requires_grad_(False)
reference.eval()
actor.requires_grad_(True)
actor.to(device)
reference.to(device)
```

This is an initialization fragment: `sft_dir` and `device` are run configuration values.

For LoRA, start from the merged SFT model and attach a **fresh RL adapter** using `ft_lora.apply_lora`. Apply the existing adapter helper on CPU before moving the model, because it creates new parameters there. Preserve the SFT reference before adding the RL adapter.

Disabling all adapters on an unmerged SFT model could return to the pre-trained model instead of the SFT model. Our simpler reference-copy design avoids that ambiguity.

The actor may stay in evaluation mode during RL scoring to disable stochastic layers while retaining gradients. Frozen reference scoring and rollout generation use `torch.no_grad()`; current-actor scoring does not.

### Step 7: Collect groups using the real diffusion sampler

For each prompt:

1. Encode its original chat prompt.
2. Reserve a fixed response canvas that fits `prefix_length + response_capacity <= model.config.seq_len`.
3. Generate `G` candidates under the unchanged actor snapshot with different seeds.
4. Save full token IDs, `prefix_len`, `gen_len`, `covered`, `end_index`, `forward_calls`, and the sampler configuration.
5. Score the returned, stop-truncated Story text.
6. Compute the group advantages.

The existing `generate_story()` supports forwarding `steps`, `block_length`, `temperature`, and `schedule` to the sampler. A trainer can call that Python API even though the fine-tuning generation CLI exposes fewer sampler flags.

Our sampler can stop after an early decoding block. Its returned `ids` can therefore contain `[MASK]` in later **unvisited** blocks. That is not necessarily a failed rollout. Check for residual masks inside the **covered/generated region**, and never train targets on unvisited slots.

For the d1-style loss, define three separate masks:

| Mask | Meaning |
|---|---|
| `response_canvas` | All response positions allocated at generation start, including any later unvisited slots. |
| `generated_positions` | Positions actually filled before the sampler stopped. |
| `response_loss_mask` | Generated positions up to and including the first `<\|end\|>` or `[EOS]`; all generated positions if no stop occurred. |

`ft_sample.story_token_ids()` intentionally excludes the stop token for display/metrics. Do not use it alone to create RL targets: the policy loss should include the first sampled stop token.

### Step 8: Build reproducible scoring views and old/reference caches

For each update view:

1. Start with the same prompt length and response canvas length used for generation.
2. Replace **all** response canvas positions by `[MASK]`.
3. Optionally corrupt the permitted prompt positions using a stored Boolean mask.
4. Keep padding separate, with attention disabled only for true padding.
5. Use generated tokens as targets only where `response_loss_mask` is true.
6. Cache old and reference selected-token log-probabilities on exactly this view.

Preserve the full canvas even when the loss stops early. Shrinking the scoring input to the returned text length changes the context seen by the bidirectional model.

Storing the actual view/mask is less error-prone than storing only a random seed, because seeds reproduce a mask only when tensor shapes, RNG implementation, and draw order match.

Start by processing each prompt's group without padding. When adding heterogeneous batches, right-pad after each row's complete prompt+canvas, pass `attention_mask` explicitly, and preserve its response-position offsets. Do not replace padding with `[MASK]` during corruption.

### Step 9: Compute loss and update parameters

Use the token scores and objective from Section 5; Section 8 gives the core tensor code.

An optional retention term is:

$$
\mathcal L_{\mathrm{total}}=
\mathcal L_{\mathrm{RL}}+\lambda_{\mathrm{SFT}}\mathcal L_{\mathrm{SFT\ replay}}.
$$

The replay batch comes from trusted training examples and uses the original protected-prompt diffusion objective. Start with `lambda_SFT=0` to isolate the RL path, then add replay if measured forgetting justifies it. Record the loss scales; identical numeric coefficients need not produce similar gradient magnitudes.

Structural pseudocode follows. The helper names describe components to implement; this is not an existing executable trainer:

```text
load SFT actor and frozen SFT reference
initialize optimizer, explicit RNG streams, prompt manifest, run manifest

for each outer rollout batch:
    actor.eval()                         # gradients still possible in eval mode
    under no_grad:
        sample G responses per prompt using the current actor
        score rewards on returned Story text
        compute centered advantages separately for each prompt
        build mu stored scoring views
        cache actor-as-old scores and reference scores for every view

    for update_index in range(mu):
        view = stored_views[update_index]
        optimizer.zero_grad()
        total_tokens = valid response-token count for the effective batch

        for microbatch in view:
            current_scores = score actor with gradients on this exact view
            local_loss = diffu-GRPO token-mean loss with cached old/ref scores
            weighted_loss = local_loss * microbatch_tokens / total_tokens
            backward(weighted_loss)

        if using supervised replay:
            backward(lambda_sft * independently normalized SFT replay loss)

        check finite gradients
        clip gradient norm
        optimizer.step()
        scheduler.step()                 # once per optimizer update

    log rewards, controls, diversity, ratios, KL proxy, gradient norm, cost
    evaluate/checkpoint at the configured completed-batch boundaries
```

If using distributed data parallelism, account for gradient averaging across workers when implementing the effective-batch denominator. Merely dividing each rank by its own token count is not equivalent when those counts differ.

### Step 10: Run a short pilot, inspect, then extend

First use a small prompt pool and approximately 20–50 updates to expose implementation problems. This is a debugging budget, not a convergence estimate.

Inspect:

- Actual generated Stories and per-component rewards.
- Fraction of groups with nonzero reward variation.
- Whether old/current ratios start at one on the same view.
- Gradient direction on controlled examples.
- KL-proxy drift, entropy/diversity, end-token frequency, and response lengths.
- Peak memory and actual denoiser forward calls per rollout.

Only extend the run after these measurements make sense. Section 14 gives the progression from a tiny correctness experiment to a held-out comparison.

### Step 11: Select, export, and verify the resulting checkpoint

Evaluate regularly against the fixed SFT model. Select on a predeclared combination of held-out constraint success and quality/forgetting tolerances, not minimum RL loss.

Save both a resumable training checkpoint and a plain merged inference export. Verify reload, tied weights, tokenizer identity, generation settings, and a small fixed-seed inference comparison. Section 15 lists the complete state to retain.

## 8. Reference scoring and loss code

These small functions illustrate the **d1-inspired surrogate**, not Algorithm B. They use our model's tensor-returning `forward`, not a Hugging Face `.logits` object. All tensors must already have compatible shapes/devices; batch assembly and rewards are separate responsibilities.

### 8.1 Include the first stop token, exclude the remainder

`completion_ids` is the response portion only. `generated_positions` describes the contiguous covered region from our current blockwise sampler; unvisited positions are false.

```python
import torch
import torch.nn.functional as F


def completion_loss_mask(completion_ids, generated_positions, stop_ids):
    stop = torch.zeros_like(generated_positions, dtype=torch.bool)
    for token_id in stop_ids:
        stop |= completion_ids.eq(token_id)
    stop &= generated_positions
    earlier_stops = stop.long().cumsum(dim=-1) - stop.long()
    return generated_positions & earlier_stops.eq(0)
```

For `[word, <|end|>, word, [MASK]]` with only the first three positions generated, this returns `[True, True, False, False]`. The reward decoder receives only `word`, while the loss also learns the stopping action.

This spatial stop mask is a **surrogate convention**. Do not transfer it to Algorithm B and discard context-affecting trajectory actions after the final spatial EOS.

### 8.2 Build one shared scoring view

The inputs here span the full prompt+response row. `prompt_drop` is precomputed from the permitted prompt positions; it must never select padding or response positions.

```python
def make_scoring_view(full_ids, response_canvas, prompt_drop,
                      attention_mask, mask_id):
    assert full_ids.shape == response_canvas.shape == prompt_drop.shape
    assert full_ids.shape == attention_mask.shape
    assert not (response_canvas & prompt_drop).any()
    assert not ((response_canvas | prompt_drop) & ~attention_mask).any()
    view = full_ids.clone()
    view[response_canvas | prompt_drop] = mask_id
    return view
```

Caller invariants: `response_canvas` is exactly the allocated response region; `prompt_drop` is a subset of allowed lexical prompt positions; full-row target/loss masks retain the original response offsets. Keep `attention_mask` fixed across actor/old/reference scoring.

### 8.3 Gather same-position target log-probabilities

```python
def selected_token_logps(model, scoring_ids, attention_mask,
                         target_ids, response_loss_mask):
    assert response_loss_mask.any(), "No response targets in this batch"
    assert not (response_loss_mask & ~attention_mask).any()
    logits = model(scoring_ids, attention_mask=attention_mask)
    # Every selected target is at a masked input position at the SAME index.
    selected = -F.cross_entropy(
        logits[response_loss_mask].float(),
        target_ids[response_loss_mask],
        reduction="none",
    )
    result = logits.new_zeros(target_ids.shape, dtype=torch.float32)
    return result.masked_scatter(response_loss_mask, selected)
```

There is no next-token shift, no target visible in a scored response position, and no `1/t` factor. These scores use untempered logits, as in d1's surrogate. Temperature still controls rollout diversity; this scorer is not claiming to be the exact temperature-adjusted behavior probability.

Assert in the caller that every `scoring_ids[response_loss_mask]` equals the checkpoint's mask ID and that every selected target was actually generated and is not `[MASK]` or `[PAD]`.

### 8.4 Compute the tokenwise clipped surrogate loss

```python
def diffu_grpo_loss(new_logps, old_logps, ref_logps,
                    response_loss_mask, advantages,
                    clip_epsilon=0.2, beta=0.04):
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
    return per_token_loss.mean()
```

The function returns a **local** token mean. The training loop must apply the token-count weighting in Step 9 to obtain the declared effective-batch mean.

Compute softmax/log-probability arithmetic in float32 even if model forwards use autocast. Do not silently clamp enormous log-ratios to hide divergence: that changes the objective and obscures the training failure. Reduce update size/reuse after diagnosing the cause.

### 8.5 Create and freeze the correct caches

```python
# Fragment for one already-assembled view, before any actor update.
actor.eval()
reference.eval()
with torch.no_grad():
    old_logps = selected_token_logps(
        actor, scoring_ids, attention_mask, target_ids, response_loss_mask
    ).detach().clone()
    ref_logps = selected_token_logps(
        reference, scoring_ids, attention_mask, target_ids, response_loss_mask
    ).detach().clone()

# Later, with autograd enabled and the SAME view/targets/mask:
new_logps = selected_token_logps(
    actor, scoring_ids, attention_mask, target_ids, response_loss_mask
)
loss = diffu_grpo_loss(
    new_logps, old_logps, ref_logps, response_loss_mask, advantages
)
```

If `mu > 1`, make all old caches before the first optimizer step, or retain a genuinely frozen old model to score later views. Never pair an old score from one prompt mask with a current score from another mask.

## 9. Starting configuration and compute planning

### 9.1 Illustrative configuration for our small model

This is a proposed configuration schema, not a file currently consumed by `run_ft.py`.

```yaml
algorithm: diffu_grpo_surrogate
init_from: /path/to/sft/final
reference_from: /path/to/sft/final
parameter_update: full

unique_prompts_per_rollout_batch: 2
responses_per_prompt: 4
microbatch_responses: 1
updates_per_rollout_batch: 1

response_capacity: 256
rollout_steps: 64
decoding_block_length: 32
sampling_schedule: auto_from_sft
temperature: 0.8

response_scoring: fully_masked_canvas
prompt_mask_probability: 0.0
protect_prompt_special_tokens: true
advantage: group_mean_centered
reduction: global_token_mean
clip_epsilon: 0.2
beta: 0.04
lambda_sft_replay: 0.0

learning_rate: 0.000003
adam_betas: [0.9, 0.99]
weight_decay: 0.0
max_grad_norm: 1.0
dropout: 0.0
precision: bf16_if_native_cuda_else_fp32

pilot_optimizer_updates: 50
evaluation_every_updates: 25
save_at_completed_rollout_boundaries: true
seed: 42
```

Interpretation:

- Two unique prompts times four responses gives eight rollouts per fresh batch, not eight independent prompts.
- A response microbatch of one controls gradient memory. All four rewards per prompt must still be available before forming advantages.
- If a 256-token response does not fit after a long prompt, explicitly filter/shorten the configured capacity or record the resulting per-row capacity. Do not silently assume every sample has the same budget.
- Choose 128 tokens only for a small smoke test or suitably short tasks; ordinary Stories can truncate at that limit.
- Try learning rates such as `1e-6`, `3e-6`, and `1e-5` in short controlled pilots. None is established as optimal for our checkpoint.
- The proposed weight decay, clipping, and reuse settings differ from d1's released recipe. Keep that distinction in the run manifest.

### 9.2 Full fine-tuning versus LoRA

For an approximately 36M model, full fine-tuning is the simplest correctness baseline. LoRA is useful as a memory/retention ablation, but does not remove the need to compute denoiser activations and vocabulary logits.

If testing LoRA, use the existing target modules and start with an illustrative rank such as 8 or 16. Our helper defaults to `alpha=2*r`. Use zero adapter dropout for deterministic old/current scoring. Keep the embedding/head tie intact and compare full versus LoRA runs at matched rollout/reward budgets.

Do not copy LLaDA-8B module names such as separate `q_proj` into this model: our attention uses a fused `attn.qkv` projection.

### 9.3 Where time and memory go

For `B` prompts, group size `G`, and approximately `K` denoiser calls per response, unbatched rollout cost is approximately:

$$
B\times G\times K\quad\text{denoiser forward calls}.
$$

With `B=2`, `G=4`, and 64 actual calls per response, that is 512 unbatched forwards before scoring/replay. Early stopping and zero-reveal schedule steps can reduce this. The existing sampler is single-response; batching it is a performance extension, not something to assume it already does.

Requested `steps` is distributed across decoding blocks and can be rounded. Log `forward_calls` and wall time, not only the requested number.

For a 36M full-fine-tuned model in float32, a rough parameter-state calculation is 144 MB weights + 144 MB gradients + 288 MB Adam moments + 144 MB frozen reference, about 720 MB **before activations, logits, temporary buffers, and framework overhead**. Autocast alone does not imply the persistent weights/optimizer states are stored in bf16.

A float32 logits tensor `[8, 320, 8192]` alone is 80 MiB. Actual fit and throughput must be profiled; a parameter count is not a GPU-memory estimate for the complete trainer.

Optimize in this order: correct microbatching, avoid rollout autograd graphs, cache selected old/reference scores, profile generation, then add batched rollouts or adapter/activation-memory optimizations. Trajectory REINFORCE additionally needs gradient-bearing replay of stored denoising states.

## 10. Implementation map for this repository

Follow the existing fine-tuning folder's separation and reuse the trained architecture, tokenizer, corruption helpers, and checkpoint layout.

| Proposed component | Responsibility | Existing code to reuse |
|---|---|---|
| `fine-tuning/rl_data.py` | Prompt manifest, source-record split, deterministic order, requirement metadata | `ft_data`, `ft_parse` |
| `fine-tuning/rl_rewards.py` | Versioned reward components and canonical reward text | `ft_eval.score` as a starting point, with explicit matching semantics |
| `fine-tuning/rl_rollout.py` | Group generation and canvas/generated/loss masks | `ft_sample.generate_story`, `dlm.sample` |
| `fine-tuning/rl_objective.py` | Scoring views, same-position log-probs, advantages, surrogate loss | Section 8 and the existing model forward |
| `fine-tuning/rl_train.py` | Actor/reference initialization, caches, updates, logging, resume/export | `ft_train`, `dlm.train` helpers, `ft_lora` |
| `fine-tuning/rl_eval.py` | SFT-versus-RL reports, fixed splits/seeds, uncertainty, quality | `ft_eval`, `dlm.evaluate` |
| `fine-tuning/tests/test_rl_*.py` | Behavioral tests listed below | Existing tiny-model and tokenizer fixtures |
| `fine-tuning/run_ft.py` extension | Dispatch proposed `rl`, `rl-eval`, and relevant tests | Existing command-dispatch style |

A possible future command would be:

```text
# PROPOSED INTERFACE ONLY — this command does not exist yet.
python fine-tuning/run_ft.py rl \
  --init-from <SFT checkpoint> \
  --prompts <RL training manifest> \
  --algorithm diffu-grpo \
  --group-size 4 \
  --updates-per-rollout 1 \
  --out fine-tuning/checkpoints/rl_words_v1
```

Implementation order: reward/data contract -> rollout bookkeeping -> scoring/loss -> tiny gradient verification -> actor/reference training loop -> held-out evaluator -> resume/export -> optional speedups.

Adding Algorithm B later would introduce an exogenous-schedule rollout mode and trajectory replay scorer. Keep its masks, reductions, and policy identities distinct from Algorithm A's surrogate scorer.

## 11. Correctness checks before a real run

These tests catch failures that a decreasing scalar loss will not reveal.

| Check | Required observation |
|---|---|
| Checkpoint identity | Actor/reference predictions agree at initialization; tokenizer/config IDs agree; embedding/head remain tied. |
| Prompt formatting | Exactly one `[BOS]`; correct role markers; no end marker accidentally appended to the generation prompt. |
| Rollout integrity | Prompt unchanged; no PAD/MASK in covered generated positions; unvisited slots clearly marked. |
| Stop boundary | Reward excludes the first stop token and tail; surrogate loss includes the first stop token and excludes tail. |
| Masked scoring | All selected response targets hidden in scoring input; no AR shift; padding attention disabled. |
| Shared views | Identical actor/old weights on the same stored view give ratios approximately one. |
| Frozen caches | Old/reference scores detached; reference parameters unchanged after an actor step. |
| Advantage grouping | Mean computed per prompt, independent of row shuffling or device partition. |
| Gradient direction | In a toy categorical model, a positive advantage increases the selected token's probability; a negative one decreases it for a sufficiently small update. |
| Zero-advantage case | With all advantages zero and `beta=0`, policy gradient is zero. |
| Token reduction | Microbatch accumulation matches the full-batch gradient with variable response lengths and the declared denominator. |
| Reward edge cases | Whole-word matching, deduplication, requested fields only, empty/repeated text, and after-stop text behave as specified. |
| Resume | An interrupted tiny run matches an uninterrupted run under the stated RNG/device tolerance. |
| Export | Reloaded merged model reproduces saved-checkpoint inference and preserves tied weights. |

For Algorithm B, add stronger tests:

1. Enumerate a two-position, tiny-vocabulary masked generation problem.
2. Compute expected reward and its gradient by summing all trajectories.
3. Compare the enumerated policy-gradient estimator to that gradient; use Monte Carlo only as an additional variance check.
4. Verify temperature/token-ban scoring exactly matches the sampler.
5. Verify changing the order of independent microbatch replay does not change the accumulated gradient.
6. Construct a bidirectional example showing why a post-EOS-position action can affect a pre-EOS token.

Passing these checks validates the mechanism. It does not establish better real Story quality; that requires the evaluation below.

## 12. Evaluation and checkpoint selection

### 12.1 Evaluate four separate dimensions

| Dimension | Measurements |
|---|---|
| Constraint success | Word coverage; all-required-words rate; normalized or strict requested-sentence rate, clearly labeled |
| Story quality | Coherence/completeness from blinded sample reading or a validated frozen judge; repetition; length; premature ending |
| Retention | Plain-prompt quality, SFT validation denoising loss, existing pre-training validation bound, unrelated control conditions |
| Efficiency | Actual forward calls, total generated tokens, wall time, GPU memory, samples/sec, and total training compute |

Also log training diagnostics: reward components, fraction of all-equal groups, advantage spread, ratio statistics, clipping fraction, KL proxy, gradient norms, and diversity. The KL proxy is a training diagnostic, not an exact measure of decoder drift.

### 12.2 Compare SFT and RL under the same budget

Use the same prompts, sampler settings, response capacity, seeds, and number of attempts. Report ordinary **single-sample** success separately from "at least one of G succeeded" or best-of-G selection. Giving RL more attempts at evaluation would confound model improvement with additional sampling.

Use paired per-prompt differences and confidence intervals, for example a prompt-level paired bootstrap. If there are multiple seeds per prompt, resample at the prompt level rather than treating every completion as an independent prompt.

Reserve a final test set outside reward tuning and checkpoint selection. Read randomized, model-label-hidden Story pairs for coherence and instruction adherence. The current quote-count dialogue metric and summary-word recall are proxies, not semantic judgments.

### 12.3 Reuse the current evaluator carefully

After exporting RL weights, the existing two-model evaluator can compare them to SFT:

```bash
export RL_DIR="/path/to/rl/best"
.venv/bin/python fine-tuning/run_ft.py eval \
  --base "$SFT_DIR" \
  --sft "$RL_DIR" \
  --tokenizer-dir "$TOKENIZER_DIR" \
  --cache fine-tuning/data/cache \
  --pretrain-cache data/tokens \
  --n 100 \
  --steps 64 \
  --max-new-tokens 256 \
  --out fine-tuning/reports/rl_vs_sft
```

Its legacy report labels remain `base` and `SFT`; in this invocation they mean **SFT baseline** and **RL candidate**. The proposed `rl_eval.py` should label them directly and support the new final-test manifest. Explicitly record/fix the resolved sampling schedule when comparing runs.

### 12.4 What counts as a successful run?

Select an RL checkpoint only when held-out constraint success improves by a meaningful amount and quality/retention stay within the chosen tolerances. If reward rises only because outputs become keyword lists or unnaturally short, the experiment has exposed a reward-design problem rather than achieved the goal.

RL loss can be negative and need not decrease monotonically. Rewards, advantage centering, rollout distributions, and old-policy snapshots change during training; the loss is not comparable to the SFT cross-entropy curve.

## 13. Troubleshooting

| Symptom | Likely causes | First checks / changes |
|---|---|---|
| Every group has zero advantage | Same seed for all candidates; deterministic rollouts; constraints too easy/hard; reward too coarse | Inspect candidate diversity and per-component scores; use positive temperature; adjust task difficulty. |
| Ratios differ from one before the first update | Different prompt masks, dropout, target offsets, model versions, or precision paths | Replay one identical stored view with both scorers; compare selected log-probs directly. |
| Reward improves but Stories deteriorate | Reward favors lists/copying/repetition; KL proxy alone does not ensure quality | Inspect examples; revise reward; reduce update size; evaluate stronger quality signals or SFT replay. |
| Outputs stop immediately | Stop reward dominates; wrong target mask; accidental EOS padding in RL targets | Inspect first-stop inclusion, empty rewards, padding masks, and length distribution. |
| Outputs never stop | Stop token excluded from loss; response budget too short; reward ignores completion | Preserve sampled stop targets and inspect capacity/termination under the SFT baseline. |
| Inf/NaN ratios or penalty | Large LR/reuse, tiny old probabilities, low-precision exponentiation | Use float32 scoring, inspect score deltas, reduce LR/reuse, verify masks, clip gradients. |
| RL actor forgets plain Story generation | Excessive distribution shift or weak reference/replay | Compare retention to the SFT checkpoint; reduce update size, tune beta, or add measured SFT replay. |
| Memory grows during generation | Accidental rollout autograd graph; retained logits/graphs in buffers | Use no-grad generation, store IDs/scalars and detached scores, inspect buffer lifetime. |
| Training is very slow | Many unbatched diffusion calls; large canvas; reference recomputation; excess reused mask views | Measure actual calls and stage timings; optimize the measured bottleneck. |
| Evaluation disagrees across scripts | Different tokenizers, schedule resolution, stop truncation, seeds, or target matching | Compare saved manifests and canonical decoded reward text. |
| SFT likelihood gets worse while task score improves | RL and SFT optimize different objectives | Compare to the predefined forgetting tolerance and independent sample quality. |
| Trajectory-based RL behaves incorrectly despite plausible scores | Confidence selection treated as exogenous; raw logits used after temperature/filtering; discarded actions | Return to the fixed/random independent schedule and exact action-distribution tests. |

## 14. Experiment sequence

Use separate run names and change one important factor at a time.

| Experiment | Question | Minimum evidence before proceeding |
|---|---|---|
| A. Tiny synthetic gradient check | Do reward signs and masks produce the intended update? | Controlled categorical/short masked-task gradients and invariant checks pass. |
| B. SFT rollout/reward audit | Does the starting model produce varied attempts with meaningful score differences? | Saved groups, reward components, and readable Stories. |
| C. Short diffu-GRPO pilot | Does the full collect-score-update path run correctly? | Finite scores/gradients, stable old/reference bookkeeping, sensible outputs. |
| D. Held-out words experiment | Does RL improve required-word control? | Matched-budget SFT comparison with uncertainty and retention/quality checks. |
| E. Sentence-control extension | Does the mechanism transfer to another verifiable constraint? | Independent sentence metric plus Story-quality inspection. |
| F. Prompt-mask ablation | Does prompt corruption help our small DLM? | Compare 0 versus small lexical mask rates, such as 0.05/0.15, with identical evaluation. |
| G. Update/regularization ablation | Are reuse, beta, or SFT replay beneficial? | Compare completed runs using the same reward and compute accounting. |
| H. Efficiency ablation | Can we reduce denoising calls or memory without losing quality? | Measured wall time and matched-quality evaluation. |

The numerical mask rates and pilot sizes here are experiments to try, not paper-established optima for this model. Repeat promising comparisons over multiple training seeds when feasible.

If the starting SFT model almost never satisfies a task and group rewards are uniformly zero, use an easier curriculum or additional suitable SFT examples. RL needs informative feedback on the model's attempts; more optimizer steps alone do not fix an uninformative task/reward combination.

## 15. Checkpointing, resuming, and deployment

### 15.1 Save the training state

At a completed rollout/reuse boundary, save:

- Actor state, including adapters if training with LoRA.
- Optimizer, scheduler, gradient-scaler state when relevant.
- Completed optimizer-update and rollout-batch counters.
- RNG states for prompt ordering, token sampling, prompt corruption, replay sampling, and evaluation.
- Dataset/requirement manifest identity and prompt cursor/order.
- Frozen SFT reference identity and tokenizer/config hashes.
- Reward version, coefficients, text normalization, and stopping conventions.
- Sampler settings, scoring method, advantage definition, reduction, precision, and hyperparameters.
- Evaluation history and selected-best-checkpoint metadata.
- Code revision, dependency versions, hardware, elapsed time, and accumulated generation/forward-call counts.

Prefer checkpointing at boundaries for the first trainer. To resume **inside** a reuse cycle, additionally save rollout tokens, rewards/advantages, scoring views, old/reference caches, reuse index, and any pending accumulated gradients. Loading only actor weights does not reconstruct that training state.

Reject an accidental resume with changed tokenizer, reward implementation, or scoring convention. An intentional recipe change should be a new experiment initialized from a clearly identified checkpoint.

### 15.2 Export an inference checkpoint

Keep the existing model layout:

```text
rl_run/
  resume.pt
  run_info.json
  history.json
  best/
    model.pt              # or the supported safetensors export
    config.json
    tokenizer/
      tokenizer.json
      ...
    run_info.json
  final/
    ...
  eval/
    report.json
    report.md
    samples.jsonl
```

Merge RL LoRA weights for plain inference exports using the existing local merge pattern. Retain adapter/training state separately for resume.

Record the sampling schedule in the location/schema expected by `ft_sample.infer_schedule`, including `run_info.json`'s `recipe.schedule`, or update that resolver when implementing a new schema. Otherwise `auto` can silently fall back to linear even for a differently configured run.

### 15.3 What changes at deployment?

For Algorithm A, the architecture and ordinary sampler can remain compatible with existing inference. Deploy the selected weights, tokenizer, and evaluated generation settings, and verify the exported artifact through the same loading path used in serving.

For Algorithm B, the training policy uses the new independent reveal schedule. Evaluate with that schedule and with any intended production decoder separately. Switching back to confidence-based generation changes the policy; improvement under one decoder does not prove improvement under the other.

The frozen reference, rewards, optimizer, and old-policy caches are not required for ordinary inference. RL does not make every later user interaction a training update; continual online learning would be a separate design.

## 16. Frequently asked questions

**Do we have to pre-train again?**

No. Initialize RL from the suitable SFT checkpoint using the same architecture and tokenizer.

**Do we need a human preference dataset?**

Not for verifiable word/sentence constraints. Broader preferences may require human ratings or a validated scoring model.

**Do we still need data if there are no target answers?**

Yes: prompts, requirement/answer metadata for the checker, held-out evaluation, and optionally trusted SFT replay data. RL changes the training signal, not the need to define tasks.

**Can we multiply the existing diffusion loss by reward and call it GRPO?**

That would define a reward-weighted denoising objective, not automatically d1's clipped surrogate or an exact trajectory policy gradient. Its corruption distribution, baseline, weighting, and interpretation would need to be specified and evaluated as a separate method.

**Can we use PPO or GRPO from TRL unchanged?**

Not with this custom model and sampler. The forward API, generation path, same-position masked scoring, probability interpretation, boundaries, and caches need diffusion-specific implementations. Framework support should be checked against a pinned version and the exact model adapter.

**Does the model need a value/critic network?**

Not for the group-relative method described here. Group rewards provide the baseline. A critic is an optional different design, not a prerequisite.

**Are linear/cosine diffusion schedules replaced by RL?**

No. They can still control denoising/reveal counts and any SFT replay corruption. They do not automatically multiply the RL surrogate by `p'/p`. Record training corruption, rollout schedule, and scoring-mask settings separately.

**Can RL turn this model into a strong math or coding assistant?**

That is not established by its TinyStories training. First measure whether it can attempt those tasks and whether the reward distinguishes its attempts. The initial proposal improves controls in its existing domain.

**Will we definitely get a better model?**

The method is feasible, and published diffusion-RL work supplies a concrete precedent. Improvement depends on the starting capabilities, reward, scoring approximation, optimization, and evaluation. A matched held-out comparison determines whether this particular run succeeded.

## 17. Primary sources and evidence boundaries

### Published algorithms and official implementation

- **S1 — d1 paper, version 2:** Zhao et al., *d1: Scaling Reasoning in Diffusion Large Language Models via Reinforcement Learning*. [Paper](https://arxiv.org/html/2504.12216v2), especially Sections 2.2, 3.1–3.2 and Appendix D. Establishes the fully masked response/prompt perturbation estimator, diffu-GRPO objective, experimental setup, and empirical results. [Official project](https://dllm-reasoning.github.io/).
- **S2 — Official d1 trainer, pinned code:** [`diffu_grpo_trainer.py`](https://github.com/dllm-reasoning/d1/blob/faf85d6dcea40477c722c467023c73b08a46cb82/diffu-grpo/diffu_grpo_trainer.py). Relevant routines: `compute_loss`, `generate`, `forward_process`, `_get_per_token_logps`, `_prepare_inputs`. This supports the claims about unshifted scoring, tokenwise ratios, reward centering, KL proxy, masking views, and local token reduction.
- **S3 — Official d1 experiment configuration:** [`slurm_scripts/train.yaml`](https://github.com/dllm-reasoning/d1/blob/faf85d6dcea40477c722c467023c73b08a46cb82/diffu-grpo/slurm_scripts/train.yaml) and [task scripts](https://github.com/dllm-reasoning/d1/tree/faf85d6dcea40477c722c467023c73b08a46cb82/diffu-grpo/slurm_scripts). Supports the released group size, clipping, beta, LoRA, and task-specific reuse settings.
- **S4 — d1 configuration/API defaults:** [`diffu_grpo_config.py`](https://github.com/dllm-reasoning/d1/blob/faf85d6dcea40477c722c467023c73b08a46cb82/diffu-grpo/diffu_grpo_config.py). Class defaults differ from the task-run configuration; they should not be conflated.
- **S5 — Original LLaDA:** Nie et al., *Large Language Diffusion Models*. [Version 1](https://arxiv.org/html/2502.09992v1), Sections 2.2–2.4. Supports the masked-denoising objective, SFT, bidirectional prediction, and diffusion-generation background. [Official generation implementation](https://github.com/ML-GSAI/LLaDA/blob/f51cb1731f5a40ba35c15e51b6b66b147e689f24/generate.py).
- **S6 — Policy-gradient foundation:** OpenAI Spinning Up, [Deriving the Simplest Policy Gradient](https://spinningup.openai.com/en/latest/spinningup/rl_intro3.html). Supports the trajectory score-function identity and action-independent baselines. Section 6 of this guide specializes that identity under its explicitly stated sampler assumptions.
- **S7 — Original GRPO:** Shao et al., *DeepSeekMath*. [Version 3, Section 4](https://arxiv.org/html/2402.03300v3#S4). Supports the original group-normalized advantage and clipped policy/KL constructions; d1's unnormalized centered advantage is a distinct choice.
- **S8 — KL estimator assumptions:** John Schulman, [Approximating KL Divergence](https://joschu.net/blog/kl-approx.html). Explains why the sampling distribution matters for `(q/p) - log(q/p) - 1`.
- **S9 — PPO background:** [Original PPO paper](https://arxiv.org/abs/1707.06347v2) and [OpenAI PPO documentation](https://spinningup.openai.com/en/latest/algorithms/ppo.html). Background for clipped old-policy surrogates; clipping is not a proof of exact diffusion-policy importance correction.

### What is verified versus proposed

- **Verified from local source:** the model interface, token/padding conventions, SFT formatting, confidence sampler, stopping/bookkeeping fields, LoRA targets, existing CLI commands, and current evaluation behavior described above.
- **Verified from primary research/code:** the specific d1 estimator and released-objective details, including differences between its paper and code.
- **Derived under stated assumptions:** the stored-trajectory REINFORCE alternative and its exact-policy distinctions.
- **Proposed for this project:** reward coefficients, small-model hyperparameters, protected lexical prompt corruption, global token reduction, module layout, and experiment sequence.
- **Not established by this guide:** training convergence, improvement magnitude, GPU throughput/fit, or successful RL fine-tuning of the user's actual checkpoint. Those are outputs of the experiments, not prerequisites to claim in advance.

**Bottom line:** keep the trained DLM and tokenizer; add a prompt/rollout/reward pipeline, a diffusion-correct scoring convention, an explicitly defined policy objective, and a matched SFT-versus-RL evaluation. The crucial algorithm change is how rewards are connected to masked generation probabilities—not simply replacing the SFT loss name with "GRPO".
