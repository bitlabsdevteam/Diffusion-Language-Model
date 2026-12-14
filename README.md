# Diffusion Language Model from Scratch: An Open Course

**An open course on building a diffusion language model (DLM) from scratch.** It covers pre-training with **linear and
cosine masking schedules**, unmasking at inference, fine-tuning (SFT and RL), and a DLM **inference stack**. Everything
is written in plain PyTorch with its own tokenizer and its own weights; nothing starts from a pretrained checkpoint.

Most language models write text left to right, one token at a time. A masked diffusion language model works another way.
It starts from a response that is entirely `[MASK]` and fills it in over several denoising steps, committing its most
confident predictions first, in any order. This repository builds such a model step by step, in the style of
[LLaDA](https://arxiv.org/abs/2502.09992), small enough to train on a single rented GPU (35.8M parameters, trained on
[TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories)). Every stage is a module you can read, run and
test.

> **Why this exists.** The long-term goal is research and development in diffusion language models: to understand them
> end to end, to share what we learn openly, and work toward a groundbreaking DLM. This course is the foundation. If
> you are interested in DLMs, star the repo or open an issue.

```
(illustration: one token committed per step, and a committed token never changes)
step 0   [MASK] [MASK] [MASK] [MASK] [MASK] [MASK] [MASK] [MASK]
step 3   Once   [MASK] [MASK] time   [MASK] [MASK] [MASK] girl
step 6   Once   upon   [MASK] time   there  [MASK] a      girl
step 8   Once   upon   a      time   there  was    a      girl
```

Watch it on a trained model with `python run.py generate --ckpt <run>/final --trace --gif unmask.gif`.

## Getting started

```bash
git clone https://github.com/bitlabsdevteam/Diffusion-Language-Model.git
cd Diffusion-Language-Model
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt      # includes torch; on Colab use the preinstalled torch instead
python run.py test                   # offline test suite, no GPU or download needed
```

Then follow the syllabus below in order: `phase0` (download), `phase1` (tokenizer), `phase2` (blocks), then
`pretrain`. Real training needs a GPU (a Colab L4 or A100); a laptop is enough for the tests and the `--size tiny`
smoke runs.

---

## Autoregressive LLM vs masked diffusion LM

| | Autoregressive LLM (GPT-style) | Masked diffusion LM (LLaDA-style, this repo) |
|---|---|---|
| Attention | causal (left to right) | bidirectional (no causal mask) |
| Training | predict the next token | mask tokens at a random rate `t`, predict the masked ones |
| Noise | none | the `[MASK]` token, with a mask rate set by the **noise schedule** |
| Generation | one token per forward pass, in order | start fully masked, unmask over several steps, in any order |
| Loss | cross-entropy on the next token | cross-entropy on masked positions, ELBO-weighted (a bound on likelihood) |

For diagrams, see the architecture comparison in [`architecuture_compare.md`](architecuture_compare.md) and the
figures in [`docs/figures/`](docs/figures/).

---

## Syllabus

Each module has its own code and offline tests. Run everything from the repo root with `python run.py <command>`, and add
`--help` to any command to see its options.

| # | Module | What you learn | Code | Command |
|---|---|---|---|---|
| 0 | Data | download and inspect TinyStories (2.1M stories) | [`dlm/download.py`](dlm/download.py) | `python run.py phase0` |
| 1 | Tokenizer | byte-level BPE (vocab 8,192), mojibake repair, special and chat tokens | [`dlm/tokenizer.py`](dlm/tokenizer.py), [`dlm/cleaning.py`](dlm/cleaning.py) | `python run.py phase1` |
| 2 | Blocks and packing | 512-token training blocks, stream vs story packing, and the "length leak" that a layout can cause | [`dlm/data.py`](dlm/data.py) | `python run.py phase2` |
| 3 | Model | bidirectional Transformer: RMSNorm, RoPE, SwiGLU, tied embeddings, no time embedding | [`dlm/model.py`](dlm/model.py), [ADR 0001](docs/adr/0001-llada-style-architecture.md) | |
| 4 | Diffusion objective | forward masking process, **linear vs cosine** schedule, ELBO weight, stratified `t` | [`dlm/diffusion.py`](dlm/diffusion.py) | |
| 5 | Pre-training | AdamW, warmup and cosine LR, bf16, resume, best/final checkpoints, curves | [`dlm/train.py`](dlm/train.py) | `python run.py pretrain --schedule cosine` |
| 6 | Sampling (unmasking) | confidence-ordered unmasking, semi-autoregressive blocks, temperature, trace and GIF | [`dlm/sample.py`](dlm/sample.py) | `python run.py generate --ckpt <run>/final --trace` |
| 7 | Evaluation | ELBO bound vs unigram baseline, sample metrics, decoding-speed sweep, length check | [`dlm/evaluate.py`](dlm/evaluate.py) | `python run.py eval --ckpt <run>/final --sweep` |
| 8 | Fine-tuning (SFT) | instruction tuning where the prompt is never masked, plus LoRA and a forgetting guard | [`fine-tuning/`](fine-tuning/README.md) | `python fine-tuning/run_ft.py train ...` |
| 9 | RL fine-tuning | diffu-GRPO (d1-style) with rule-based rewards on the SFT model | [`rl-training/`](rl-training/README.md) | `python rl-training/run_rl.py train ...` |
| 10 | Inference stack | own sampler behind FastAPI, Docker, an AWS GPU server, streaming "diffusing" output | [`infra/`](infra/README.md) | `infra/gpu.sh up` |
| 11 | Publishing | Hugging Face bundle, model card, checksum-verified round trip | [`dlm/hub.py`](dlm/hub.py) | `python run.py hub --run <run> --repo-id <user>/<name> --dry-run` |

Run all offline tests with `python run.py test`. Colab runners are included for the GPU stages:
[`run_colab.ipynb`](run_colab.ipynb) for pre-training, [`fine-tuning/sft_colab.ipynb`](fine-tuning/sft_colab.ipynb) and
[`rl-training/rl_colab.ipynb`](rl-training/rl_colab.ipynb).

---

## Masking and unmasking: linear vs cosine schedules

**Training (masking).** Each training block draws a time `t` in (0, 1] and masks every maskable token with probability

```
p(t) = (1 - 1e-3) * s(t) + 1e-3          linear:  s(t) = t
                                          cosine:  s(t) = sin(pi * t / 2)
```

The loss is cross-entropy on the masked tokens, weighted by `p'(t) / p(t)`, which makes it an ELBO bound on the
likelihood. Time is stratified across the batch to keep the variance down. `[PAD]` is never masked. With the default
`--packing stream` layout (LLaDA-style), all other tokens can be masked. The older `--packing story` layout and SFT
also protect the prompt and header. Pick the schedule with `python run.py pretrain --schedule linear|cosine`.

**Inference (unmasking).** The answer window starts as all `[MASK]`. It is decoded in semi-autoregressive blocks of 32
tokens, left to right. Inside a block, every step commits the most confident still-masked predictions, and a token
never changes once it is committed. The number committed per step follows the unmasking schedule set by `--schedule`
(default `linear`; pass the schedule the model was trained with), and `--steps` trades quality for speed. `--trace`
prints the denoising process, and `--gif` animates it.

**A gotcha worth knowing.** The two "cosine schedules" in the literature are mirror images of each other. MaskGIT and MD4
use `sin(pi*u/2)`, with a mean mask rate of 0.64, and this repo uses that one. The MDLM code uses `1 - cos(pi*u/2)`, with
a mean mask rate of 0.36. Results from one do not transfer to the other. Do not expect the cosine schedule to lower the
validation bound either: the bound is schedule-invariant in theory. The expected gain is sample quality per sampling
step, which `python run.py eval --sweep` measures (tokens per step × block or global decoding × linear or cosine schedule).

---

## Fine-tuning and RL

- **SFT** ([`fine-tuning/`](fine-tuning/README.md)): this follows LLaDA's recipe. The prompt is never masked and the
  loss is computed on the response only. The model learns TinyStories-Instruct-style controls: words it must use,
  features (Dialogue, Twist, BadEnding, ...), a summary, or a sentence that must appear. A 36M-parameter model with a TinyStories
  vocabulary cannot become a general chat assistant, so we do not pretend it is one.
- **RL** ([`rl-training/`](rl-training/README.md)): a diffu-GRPO surrogate (as in d1) on top of the SFT model, with a
  word-coverage reward. The design and its caveats are in [`RL_training.md`](RL_training.md).

## Inference stack

[`infra/`](infra/README.md) serves the model with **this project's own sampler behind FastAPI**, in a Docker
container on an EC2 GPU (T4). The model is stored in S3 under an immutable version folder and checked by SHA-256 at
every start; access goes through an SSM tunnel with no inbound ports. The API offers `/generate`, an OpenAI-style `/v1/chat/completions` (blocking,
streamed, or "diffusing" so you can watch the text denoise), and a browser demo. **Why not vLLM or SGLang?** Those
engines serve diffusion models with block-causal attention and a KV cache. This model is fully bidirectional and
re-runs the whole window at every step, so they would compute something different from what it was trained on. The
step-by-step AWS guide is in [`deploy.md`](deploy.md).

---

## Status and results so far

The numbers below are honest snapshots from a small model and are not benchmarks.

| Stage | Status | Result |
|---|---|---|
| Pre-training, linear schedule | trained, stopped at step 21,000 of 40,000 (intermediate checkpoint) | full evaluation not yet reported |
| Pre-training, cosine schedule | trained, 25,000 steps (~0.71 epochs) | validation ELBO bound **1.978 nats/token** (0.702 bits/char) vs **5.92** unigram baseline |
| SFT | trained | instruction-conditioned bound **1.784** vs 2.061 for the base model |
| RL (diffu-GRPO) | trained | reward is word coverage, which is a proxy and does not measure coherence |
| Length-leak fix (stream packing, row-layout SFT) | code and tests done | **not retrained yet**: earlier models end stories at the window edge |
| AWS inference stack | built and tested locally with synthetic checkpoints | not yet run end to end on AWS |

The trained weights are not public yet.

## Roadmap: where this is going

1. Retrain the base model, SFT and RL, in that order, with the length-leak fix, and finish a full-length pre-training run.
2. Run the schedule ablation properly: training schedule × sampling schedule, with block decoding on and off.
3. Faster decoding: threshold commit, token editing (LLaDA2.1-style), batching and CUDA graphs in the server.
4. Scale beyond TinyStories: larger data, larger models, and a general instruction-tuned DLM.
5. Open research: make DLMs competitive with autoregressive models, and find out where diffusion wins.

Contributions, questions and paper suggestions are welcome through
[GitHub Issues](https://github.com/bitlabsdevteam/Diffusion-Language-Model/issues).

## Further reading in this repo

- [`PRD.md`](PRD.md): the phased plan, with every design decision and its reasoning
- [`GLOSSARY.md`](GLOSSARY.md): the terms used throughout (Block, Protected token, Decoding block, ...)
- [`reports/Time embedding in masked diffusion.md`](reports/Time%20embedding%20in%20masked%20diffusion.md): why the model has no time embedding

## References

- Nie et al., *Large Language Diffusion Models* (LLaDA), [arXiv:2502.09992](https://arxiv.org/abs/2502.09992)
- *LLaDA2.1: Speeding Up Text Diffusion via Token Editing*, [arXiv:2602.08676](https://arxiv.org/abs/2602.08676)
- Ye et al., *Dream 7B*, [arXiv:2508.15487](https://arxiv.org/abs/2508.15487)
- Eldan and Li, *TinyStories*, [arXiv:2305.07759](https://arxiv.org/abs/2305.07759)

## License

To be decided. Until a LICENSE file is added, all rights are reserved by default.
