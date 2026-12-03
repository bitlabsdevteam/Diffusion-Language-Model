# Revision 3 — match the supplied classic Transformer pattern

Reference: **Screenshot 2026-12-02 at 16.35.03.png**.

## Visual pattern

- Read the model **bottom to top**, as in the screenshot.
- Pink input embedding, orange attention, blue feed-forward, pale-yellow
  normalization/residual additions, gray Linear head, green Softmax.
- Black outlined boxes, clean arrows, rounded repeated-layer enclosure,
  **10 ×** label, and residual bypass loops on the right.
- ARM and DLM are aligned side by side, with the same layer scale and dimensions.
- The first page is the compact classic diagram. Page 2 opens one block using
  the same upward direction. Page 3 retains exact parameter counts plus block
  identifiers 01–10. Page 4 explains targets, visibility, and generation.

## Preserve architectural truth while adopting the visual pattern

The screenshot depicts an encoder-decoder, post-normalized Transformer. Our
comparison uses two single stacks, without encoder-decoder cross-attention.
Our actual model is pre-RMSNorm: normalization occurs before attention and
before SwiGLU, and the residual addition follows each sublayer. These cannot be
collapsed into the reference's post-sublayer “Add & Norm” without changing the
architecture. The diagram therefore shows **RMSNorm** and **Add** separately.

RoPE operates on Q and K inside attention, with no additive positional-encoding
sum after token embedding. A small positional-rotation symbol is attached to
the attention module, and the detailed page shows V bypassing RoPE.

The final Linear uses the same embedding matrix E and adds no extra unique
weights. The pictured Softmax is parameter-free and belongs to sampling or
probability interpretation; the implemented model.forward returns logits.

All prior parameter facts remain fixed: **3,163,136 per block**, ten independently
parameterized blocks, and **35,826,176 unique weights** per size-matched model.
The ARM is an illustrative counterpart, not a measured trained baseline.

## Final verification

- Four A4-landscape pages, all visually inspected; both expanded-block close-ups
  were also checked for arrow direction, text placement, and residual routing.
- The two primary stacks run bottom to top and have the requested pink/orange/
  blue/yellow/gray/green functional colors, black outlines, and 10 × enclosures.
- Parameter counts, stored tensor shapes, tied embedding identity, RoPE base,
  and RMSNorm epsilon still match the actual model's meta-device probe.
- Both 10 × enclosures and all twenty ARM/DLM per-block inventory entries pass
  automated checks. The illustrative attention matrices retain 21 causal and
  36 full allowed connections.
- Browser console/network checks are clean. No text or node overflow was found.
  The PDF has embedded fonts, searchable text, 381 vector operations, and no
  raster images. Markdown companion links pass validation.
- Softmax is explicitly labeled as a sampling operation; the model's actual
  forward output remains logits. RMSNorm and residual Add are kept separate.
- Final PDF SHA-256:
  `c5bbc0791f1a72af8e67ce6137aa880813097a6cf9c6ab2a95f00caacacefd35`.
