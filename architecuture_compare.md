# ARM vs our DLM: classic Transformer-pattern comparison

**[Open the revised four-page PDF](architecuture_compare.pdf)**

The comparison follows **Screenshot 2026-12-02 at 16.35.03**: bottom-to-top flow,
pastel functional boxes, a **10 ×** repeated block, residual bypass loops, and
Linear/Softmax output boxes. The expanded block shows projections, branches,
tensor shapes, and exact parameter counts. Page 3 lists blocks 01–10 explicitly.

ARM means **autoregressive language model**. The ARM column is an illustrative
size-matched counterpart to our implemented DLM. It specifies an architecture to
train and evaluate; it is not a measured ARM checkpoint or a speed comparison.

## Page 1 — the classic bottom-to-top model diagram

![Full model comparison](docs/figures/architecture_compare/preview-01.png)

Both pipelines contain:

1. Token IDs `[B, L]`.
2. Token embedding `E`: `[8192, 512]`, **4,194,304 parameters**.
3. A **10 ×** enclosure for ten distinct Transformer blocks. Each has **3,163,136 parameters**.
4. Final RMSNorm: **512 learned gains**.
5. Vocabulary projection using the **same E**, with **zero additional parameters**.
6. Full-sequence forward logits `[B, L, 8192]`.
7. A parameter-free **Softmax** step for sampling/probability interpretation.
   The implemented `model.forward` returns logits; it does not include Softmax.

`B` is batch size; `L` is the current input length, at most 512 positions including
the prompt and response. Blocks share a structure, not their weights. The DLM
reuses the complete stack over successive denoising steps. Each column is a
single-stack model; the screenshot supplies its drawing style.

### Reading the colors and residuals

- **Pink:** input embedding.
- **Orange:** multi-head attention.
- **Blue:** feed-forward/SwiGLU.
- **Pale yellow:** normalization and residual addition.
- **Gray:** learned linear projection.
- **Green:** parameter-free output softmax.

RMSNorm appears **before** attention and before SwiGLU; Add follows each sublayer.
The reference image's combined post-sublayer “Add & Norm” would describe a
different architecture, so those operations are separate here. RoPE acts on Q/K
inside attention rather than being added to the token embedding. The dashed
connection from embedding E to the Linear head indicates shared weights.

## Page 2 — one block fully expanded

![Expanded block comparison](docs/figures/architecture_compare/preview-02.png)

Follow the arrows **from bottom to top**, in operation order 1–8:

| Operation | Tensor / operation | Learned parameters |
|---|---|---:|
| RMSNorm 1 | One gain per hidden channel, shape `[512]` | 512 |
| Fused QKV projection | `512 → 1536`; stored weight `[1536, 512]` | 786,432 |
| Split into heads | Q, K, V each `[B, 8, L, 64]` | 0 |
| RoPE | Position-dependent rotation of Q and K; V bypasses it | 0 |
| Attention mixing | `softmax(Q K^T / sqrt(64) + mask) V` | 0 |
| Attention output projection | Concatenate heads, then `512 → 512`; weight `[512, 512]` | 262,144 |
| Residual addition 1 | Add the pre-normalization input `h` | 0 |
| RMSNorm 2 | Another independent gain vector `[512]` | 512 |
| SwiGLU W1 gate branch | `512 → 1376`; weight `[1376, 512]` | 704,512 |
| SwiGLU W3 value branch | `512 → 1376`; weight `[1376, 512]` | 704,512 |
| SiLU and elementwise product | `SiLU(W1(h)) * W3(h)` | 0 |
| SwiGLU W2 down projection | `1376 → 512`; weight `[512, 1376]` | 704,512 |
| Residual addition 2 | Add the input to the second normalized branch | 0 |
| **One block total** | Two norms + five stored linear projection matrices | **3,163,136** |

RMSNorm stabilizes activation magnitudes without changing their shape. Attention
mixes information across positions. SwiGLU transforms features at each position.
The `+` circles are residual additions; the `×` circle is featurewise gating.

**The highlighted attention operation is the internal connectivity difference:**
ARM restricts a query to current/earlier keys; our DLM permits all non-padding keys.
This mask has no learned parameters. The attention module still has **1,048,576
projection weights** per block; “zero” refers to mixing/masking, not to its QKV
and output projections.

## Page 3 — exact parameter comparison

![Parameter ledger](docs/figures/architecture_compare/preview-03.png)

| Component | Matched ARM | Our DLM |
|---|---:|---:|
| Embedding / shared output matrix | 4,194,304 | 4,194,304 |
| All ten Transformer blocks | 31,631,360 | 31,631,360 |
| Final RMSNorm | 512 | 512 |
| Extra output-head weights | 0 | 0 |
| Output Softmax weights | 0 | 0 |
| **Unique total** | **35,826,176** | **35,826,176** |

```text
4,194,304 + 10 × 3,163,136 + 512 = 35,826,176
```

The two architectures are deliberately dimension-matched. Equal parameter counts
do not imply identical learned values, outputs, or compute. Changing causal versus
bidirectional connectivity does not require new weight matrices. Repeated DLM
denoising calls reuse existing weights rather than creating a model per step.

All linear projections are bias-free. RoPE uses non-learned buffers, with base
10,000. There is no learned positional table or timestep embedding. The model's
hidden width is 512, its eight heads have width 64 each, and its SwiGLU intermediate
width is 1,376.

## Page 4 — what actually differs

![Visibility, training, and generation](docs/figures/architecture_compare/preview-04.png)

| Aspect | ARM | Our DLM |
|---|---|---|
| Attention | Causal: keys at or before the query | Bidirectional: all current non-PAD positions |
| Prediction alignment | Position `j` predicts token `j+1` | Position `j` predicts its masked original token |
| Training objective | Next-token cross-entropy | Masked-token CE, weighted by `p'(t)/p(t)` |
| Generation initialization | Visible prefix | Visible prompt + masked response canvas |
| Ordinary generation update | Append one token | Commit selected masked positions |
| Inference caching | A standard AR path can reuse prefix KV states | Current sampler recomputes the full input |
| Learned parameter count | 35,826,176 in this matched design | 35,826,176 |

The DLM sees `[MASK]` embeddings, not hidden correct tokens. Its current sampler
commits within left-to-right 32-token decoding blocks, while attention remains
bidirectional over the full input. Previously committed tokens stay fixed.

Both architectures can train many positions in parallel. DLM multi-position
reveals do not automatically imply faster generation: repeated denoising and
full-input recomputation also cost compute. Word-sized token sequences in the
figure are illustrative states, not measured generation traces or step counts.

## Source and verification

- [Actual model](dlm/model.py): configurations, RMSNorm, fused QKV, RoPE, SwiGLU,
  residuals, and tied vocabulary head.
- [Diffusion objective](dlm/diffusion.py) and [current sampler](dlm/sample.py).
- [Parameter evidence](docs/figures/architecture_compare/parameter-evidence.json):
  direct meta-device instantiation of the base class; no checkpoint loaded.
- [PDF validation](docs/figures/architecture_compare/pdf-validation.json).
- [Classic screenshot-pattern design](docs/figures/architecture_compare/classic-design.md).
- [HTML preview of all four pages](docs/figures/architecture_compare/architecuture_compare.html).
- Vector pages: [1](docs/figures/architecture_compare/architecture-page-01.svg),
  [2](docs/figures/architecture_compare/architecture-page-02.svg),
  [3](docs/figures/architecture_compare/architecture-page-03.svg),
  [4](docs/figures/architecture_compare/architecture-page-04.svg).

The PDF and Markdown filenames preserve the requested spelling `architecuture_compare`.

### Rebuild from `DLM/`

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python docs/figures/architecture_compare/parameter_probe.py
node docs/figures/architecture_compare/build.mjs
node /Users/davidbong/.claude/skills/browser-automation/browser.mjs \
  "file://$PWD/docs/figures/architecture_compare/architecuture_compare.html" \
  --script "$PWD/docs/figures/architecture_compare/render.mjs"
# Use a Python environment with PyMuPDF installed for the final artifact check.
python docs/figures/architecture_compare/validate_pdf.py
```

The SVG and HTML files are self-contained. Building their geometry requires Node,
without the earlier cabinet renderer's skill-kit dependency.
