# Revision 2: reference-style, layer-by-layer comparison

**Historical revision 2.** The current screenshot-pattern redraw is specified
in [classic-design.md](classic-design.md). The review and PDF hash below apply
to the superseded top-to-bottom edition.

## User-directed visual change

Follow the open, numbered layer rack and expanded residual-block diagram on
page 3 of the supplied research PDF. The main diagram exposes every layer and
its parameter count. Rust identifies causal attention; teal identifies the
DLM's bidirectional attention. Shared operations use the same neutral styling.

## Four-page Figure set

1. **Full model:** two side-by-side pipelines; token input, embedding, numbered
   blocks 01–10, final RMSNorm, tied output head; a compact block expansion next
   to each rack, following the reference composition.
2. **Inside one block:** RMSNorm, fused QKV projection, head split, RoPE on Q/K,
   attention mask/mixing, head concatenation and output projection, first
   residual addition, second RMSNorm, separate W1/W3 branches, SiLU, product,
   W2 projection, and second residual addition. Display shapes and weights.
3. **Parameter ledger:** exact stored tensor shapes and counts for both models;
   subtotals distinguished from additive rows; tied head counted once.
4. **What differs:** attention connectivity, target alignment, training loss,
   masked reconstruction versus next-token prediction, decoding and caching.

The ARM is an illustrative matched counterpart, not a measured trained baseline.
Identical tensor dimensions do not imply identical learned weights or compute.

## Numerical verification before drawing

A meta-device instantiation of the actual base class verified:

| Tensor / subtotal | Shape | Parameters |
|---|---|---:|
| Embedding E | [8192, 512] | 4,194,304 |
| Each block norm1 | [512] | 512 |
| Each block norm2 | [512] | 512 |
| Each block attn.qkv | [1536, 512] | 786,432 |
| Each block attn.out | [512, 512] | 262,144 |
| Each block mlp.w1 | [1376, 512] | 704,512 |
| Each block mlp.w3 | [1376, 512] | 704,512 |
| Each block mlp.w2 | [512, 1376] | 704,512 |
| One block | — | 3,163,136 |
| Ten independently parameterized blocks | — | 31,631,360 |
| Final norm | [512] | 512 |
| Tied vocabulary head | Same tensor as E | 0 additional |
| Unique total | — | 35,826,176 |

RoPE buffers, mask construction, attention mixing, residual addition, head
reshaping, and SiLU/gating have no learned parameters. Attention still has
1,048,576 learned projection weights per block; the zero refers only to its
mixing/masking operations.

## Diagram rules

- Flow top to bottom; residual branches start before their normalization and
  end at the correct addition circle.
- V bypasses RoPE. Q and K use RoPE, with 8 heads of dimension 64.
- W1 passes through SiLU; W3 does not. The product feeds W2.
- Shape labels use B=batch and L=current input length, at most 512.
- Weight shapes use PyTorch's [out, in] convention for linear projections.
- All ten blocks have the same structure but distinct weights; the whole DLM
  is reused across denoising iterations.
- Export the same SVG pages to a searchable, vector A4-landscape PDF. Check
  every page, count, shape, connector, and label after rendering.

## Completed verification

- Final deliverable: `DLM/architecuture_compare.pdf`, four A4-landscape pages.
- Final SHA-256:
  `091b4bce88a98d38be22762298734c038a9948562306cebf712db5c5ccb0dfa0`.
- Inspected all four rendered pages and enlarged views of both expanded blocks.
  Rechecked pages 2 and 3 after the final arrowhead and configuration annotations.
- Twenty numbered block cards are present: 01–10 once for each architecture,
  with 3,163,136 parameters on every card.
- All tensor shapes, component counts, totals, head width, RoPE base, and RMSNorm
  epsilon match the independent meta-model probe recorded in parameter-evidence.json.
- Residual branches bypass the correct pre-normalization states; V bypasses
  RoPE; only the W1 branch passes through SiLU before the elementwise product.
- Browser checks report zero text/node overflows, no console errors, and no
  failed requests. Attention examples contain 21 causal and 36 full connections.
- PDF checks confirm embedded fonts, searchable text, 495 vector operations,
  no raster images, correct page bounds, and valid Markdown companion links.
- No checkpoint was loaded, no benchmark was run, and no trained ARM result is
  claimed. The comparison isolates a size-matched architectural design.
