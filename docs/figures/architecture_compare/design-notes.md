# Architecture comparison: figure specification

**Historical revision 1.** The current user-requested layer-by-layer revision is
specified in [detailed-design.md](detailed-design.md). The cabinet-only artwork
and one-page verification below describe the superseded first edition.

## Concept, before geometry

**Size: Figure.** Two matched, cutaway electronics cabinets make the shared
Transformer backbone tangible. Each has ten plug-in compute drawers. A six-key
input rail and an adjacent query/key matrix explain which token states attention
can read. Selecting a query moves a gently eased inspection outline across the
matrix; the visible-key count comes from the same Boolean attention model.

The cabinets are an explanatory physical metaphor, not literal model hardware.
The autoregressive model is an illustrative size-matched counterpart. Only the
DLM is the implemented model described by the local source.

## Truth model

- 10 distinct learned blocks; hidden width 512; eight heads of width 64.
- SwiGLU intermediate width 1,376; RoPE; pre-RMSNorm; no linear biases.
- Vocabulary 8,192; prompt plus response window at most 512 positions.
- Shared embedding/output matrix; 35,826,176 unique parameters.
- Same parameter count for an otherwise identical causal counterpart.
- ARM: causal attention and next-position targets; ordinary decoding appends.
- DLM: full bidirectional attention, same-position masked targets; the current
  sampler commits masked positions within 32-token decoding blocks while
  attending to the full input. Committed tokens remain fixed.
- Token examples and attention matrices are schematic, not sampled outputs,
  diffusion-step benchmarks, or a demonstration of faster DLM inference.

## Parts list: 64 solids total, 32 per cabinet

1. Four support feet: rear-left, rear-right, front-left, front-right.
2. One beveled base plate.
3. One rear support panel.
4. Two side cheeks: far and near.
5. Two card-guide rails: far and near.
6. One upper cover.
7. Ten individual compute drawers: block 1 through block 10.
8. One input tray.
9. One connector tray.
10. Six seated token-key modules: positions 1 through 6.
11. One embedding cassette.
12. One final-normalization cassette.
13. One tied-output-head cassette.

Each cabinet: 4 + 1 + 1 + 2 + 2 + 1 + 10 + 1 + 1 + 6 + 1 + 1 + 1 = 32.
Additional closed vents, screw dots, front sockets, inset outlines, and grooves
belong to these solids and do not inflate the part count. No pipes, cylinders,
or unsupported wires are used.

## Composition and finish

- One A4 landscape sheet, with two equally scaled columns.
- White/paper light theme, four-tone shaded solids, monochrome labels and a
  restrained dark active-drawer accent. Dark preview uses the same geometry.
- Shared specifications appear once above both cabinets.
- Each column shows the same block structure, its distinct attention mask,
  prediction alignment, and an illustrative generation state.
- Print from the finished vector SVG in the browser; keep text searchable.
- Check the SVG at 1x and the mechanism at 4x; inspect the rendered PDF and test
  query-position controls, bounds, parameter arithmetic, and attention counts.

## Final verification

- One A4 landscape PDF, with searchable text, embedded fonts, and 896 vector
  drawing operations. The blurred grounding shadows are an appearance effect.
- Dimensions were checked against `DLMConfig` in the actual `dlm/model.py`;
  parameter arithmetic totals 35,826,176 unique parameters.
- The two six-position attention examples contain 21 causal and 36 full
  allowed connections. Keyboard inspection at queries 1, 4, and 6 passed.
- Browser console and network checks were clean. Text remains within the SVG
  and PDF bounds. The narrow preview scrolls inside its viewport without
  expanding the document width.
- Inspected the light and dark artwork, final PDF preview, and enlarged cabinet
  details. Side-panel vents, seams, screws, drawers, and token keys are legible;
  there are no overlapping captions or clipped PDF labels.
- The Anatomy line-end check reports zero floating ends in both themes.
- Final PDF SHA-256:
  `ef35f604ef77d622ab5da8b371771e58108a4d7137a8e1c8e2705848226a987f`.
- Machine-readable evidence: `figure-model.json`, `browser-validation.json`,
  and `pdf-validation.json` beside this file.
