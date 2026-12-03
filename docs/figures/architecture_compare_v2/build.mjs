import { writeFileSync, readFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createHash } from 'node:crypto';
import { cfg, parameterCounts, attentionMatrix } from './model.mjs';

// Revision 4 (architecture_compare_v2.pdf): fixes from the review of architecuture_compare.pdf.
// Page 1 drops the leftover "follow your screenshot" note; page 3 separates measured (DLM) from
// by-construction (ARM) counts and flags the [MASK]-row caveat; new page 5 lists the differences
// beyond the attention mask (objective, likelihood, length, decoding cost, parallel commits, RL, serving).
const PAGES = 5;

const HERE = dirname(fileURLToPath(import.meta.url));
const ROOT = resolve(HERE, '../../..');
const W = 1440, H = W * 210 / 297;
const P = parameterCounts();
const C = { ink: '#222222', teal: '#087f79', tealTint: '#e5f2f0', rust: '#ad4f3c', rustTint: '#fbefeb',
  muted: '#60656a', line: '#c5c5c5', panel: '#f7f7f7', gray: '#222222', white: '#ffffff' };
const FILL = { embedding: '#f7dddd', attention: '#fde7c4', ff: '#d9eef5', norm: '#f0f0cf',
  linear: '#d9dbe3', softmax: '#d9ecd6', position: '#f5f5f2', neutral: '#ffffff' };
const esc = value => String(value).replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;').replaceAll('"', '&quot;');
const fmt = n => n.toLocaleString('en-US');
const accent = mode => mode === 'arm' ? C.rust : C.teal;
const tint = mode => mode === 'arm' ? C.rustTint : C.tealTint;
const text = (x, y, value, size = 16, color = C.ink, weight = 400, anchor = 'start', extra = '') =>
  `<text x="${x}" y="${y}" font-size="${size}" fill="${color}" font-weight="${weight}" text-anchor="${anchor}" ${extra}>${esc(value)}</text>`;
const rect = (x, y, w, h, fill = C.white, stroke = C.line, r = 6, extra = '') =>
  `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${r}" fill="${fill}" stroke="${stroke}" stroke-width="1.2" ${extra}/>`;
const path = (points, color = C.gray, width = 1.7, dash = '') =>
  `<path d="M${points.map(p => p.join(' ')).join('L')}" fill="none" stroke="${color}" stroke-width="${width}" stroke-linejoin="round" ${dash ? `stroke-dasharray="${dash}"` : ''}/>`;
function arrow(points, color = C.gray, width = 1.7) {
  const a = points.at(-2), b = points.at(-1), angle = Math.atan2(b[1] - a[1], b[0] - a[0]);
  const len = Math.min(7, Math.hypot(b[0] - a[0], b[1] - a[1]) * .72), half = len * .46;
  const left = [b[0] - len * Math.cos(angle) + half * Math.sin(angle), b[1] - len * Math.sin(angle) - half * Math.cos(angle)];
  const right = [b[0] - len * Math.cos(angle) - half * Math.sin(angle), b[1] - len * Math.sin(angle) + half * Math.cos(angle)];
  return path(points, color, width) + `<polygon points="${[b, left, right].map(p => p.join(',')).join(' ')}" fill="${color}"/>`;
}
const dot = (x, y, color = C.gray) => `<circle cx="${x}" cy="${y}" r="2.4" fill="${color}"/>`;
function paragraph(x, y, width, value, { size = 16, leading = 22, color = C.ink, weight = 400 } = {}) {
  const max = Math.floor(width / (size * .53));
  const words = value.split(/\s+/), lines = [];
  let line = '';
  for (const word of words) {
    if (line && `${line} ${word}`.length > max) { lines.push(line); line = word; }
    else line += (line ? ' ' : '') + word;
  }
  if (line) lines.push(line);
  return lines.map((line, i) => text(x, y + i * leading, line, size, color, weight)).join('');
}
function node(x, y, w, h, title, detail = '', kind = 'neutral', extra = '') {
  return `<g class="node" data-kind="${kind}" ${extra}>${rect(x, y, w, h, FILL[kind] || C.white, C.ink, 3)}` +
    text(x + w / 2, y + h / 2 + (detail ? -3 : 5), title, 15.5, C.ink, 700, 'middle') +
    (detail ? text(x + w / 2, y + h / 2 + 13, detail, 13.8, C.muted, 400, 'middle') : '') + '</g>';
}
function sum(x, y, mode, symbol = '+') {
  return `<circle cx="${x}" cy="${y}" r="11" fill="${FILL.norm}" stroke="${C.ink}" stroke-width="1.6"/>` +
    text(x, y + 6, symbol, 21, C.ink, 700, 'middle');
}
function header(number, title, subtitle) {
  return rect(0, 0, W, H, C.white, 'none', 0) +
    text(48, 40, 'ARM / DLM · LAYER-BY-LAYER COMPARISON', 13, C.muted, 700, 'start', 'letter-spacing="1.2"') +
    text(1392, 40, `CLASSIC TRANSFORMER PATTERN · ${number} / ${PAGES}`, 13, C.muted, 400, 'end') +
    text(48, 91, title, 35, C.ink, 700) + text(48, 122, subtitle, 17, C.muted);
}
function footer(number, note = 'Source: dlm/model.py · dlm/diffusion.py · dlm/sample.py. ARM is an illustrative size-matched design.') {
  return path([[48, 974], [1392, 974]], C.line, 1) + text(48, 996, note, 13, C.muted) + text(1392, 996, `${number} / ${PAGES}`, 13, C.muted, 400, 'end');
}
function modeHeader(mode, x, y, width = 658) {
  return text(x + 22, y + 29, mode === 'arm' ? 'ARM · AUTOREGRESSIVE TRANSFORMER' : 'OUR DLM · MASKED DIFFUSION TRANSFORMER', 17, C.ink, 700) +
    text(x + 22, y + 53, mode === 'arm' ? 'Illustrative matched counterpart · causal attention' : 'Implemented 35.83M model · bidirectional attention', 14, C.muted) +
    path([[x + 16, y + 67], [x + width - 16, y + 67]], C.line, 1);
}

function classicPipeline(mode, x) {
  const cx = x + 330, left = cx - 150;
  const stage = name => `data-model="${mode}" data-stage="${name}"`;
  const out = [text(cx, 153, mode === 'arm' ? 'Autoregressive model' : 'Our masked DLM', 23, C.ink, 700, 'middle'),
    text(cx, 175, mode === 'arm' ? 'Illustrative size-matched counterpart' : 'Implemented model · 35,826,176 parameters', 14, C.muted, 400, 'middle')];
  out.push(text(cx, 204, mode === 'arm' ? 'Next-token probabilities' : 'Masked-position probabilities', 15, C.ink, 400, 'middle'));
  out.push(node(cx - 117, 226, 234, 32, 'Softmax (sampling)', '', 'softmax', stage('softmax')));
  out.push(arrow([[cx, 226], [cx, 211]]));
  out.push(node(left, 279, 300, 40, 'Linear · tied vocabulary head', 'h E^T · 0 additional weights', 'linear', stage('linear')));
  out.push(arrow([[cx, 279], [cx, 258]]));
  out.push(text(cx + 171, 296, 'logits', 13, C.muted), text(cx + 171, 313, '[B, L, 8192]', 13, C.muted));
  out.push(node(left, 340, 300, 38, 'Final RMSNorm', '512 parameters', 'norm', stage('final-norm')));
  out.push(arrow([[cx, 340], [cx, 319]]));

  out.push(`<g class="repeat-stack" data-model="${mode}" data-repeat="10" data-block-parameters="${P.perBlock}">`);
  out.push(rect(cx - 200, 397, 400, 447, '#fafafa', C.ink, 14));
  out.push(node(left, 418, 300, 34, 'Add (residual)', '', 'norm'));
  out.push(arrow([[cx, 418], [cx, 378]]));
  out.push(node(left, 475, 300, 58, 'Feed Forward · SwiGLU', `512 → 1,376 → 512 · ${fmt(P.feedForward)}`, 'ff'));
  out.push(arrow([[cx, 475], [cx, 452]]));
  out.push(node(left, 556, 300, 38, 'RMSNorm 2', '512 gain parameters', 'norm'));
  out.push(arrow([[cx, 556], [cx, 533]]));
  out.push(node(left, 617, 300, 34, 'Add (residual)', '', 'norm'));
  out.push(arrow([[cx, 617], [cx, 594]]), dot(cx, 605));
  out.push(arrow([[cx, 605], [cx + 179, 605], [cx + 179, 435], [cx + 150, 435]]));
  out.push(node(left, 674, 300, 59, mode === 'arm' ? 'Masked Multi-Head Attention' : 'Multi-Head Attention',
    `${mode === 'arm' ? 'Causal' : 'Bidirectional'} · 8 × 64 · ${fmt(P.attentionProjections)}`, 'attention', stage('attention')));
  out.push(arrow([[cx, 674], [cx, 651]]));
  out.push(node(left, 760, 300, 38, 'RMSNorm 1', '512 gain parameters', 'norm'));
  out.push(arrow([[cx, 760], [cx, 733]]));
  out.push(dot(cx, 823), arrow([[cx, 823], [cx + 179, 823], [cx + 179, 634], [cx + 150, 634]]));
  // RoPE is shown at attention, not as an additive embedding operation.
  const rx = cx - 175, ry = 704;
  out.push(`<circle cx="${rx}" cy="${ry}" r="15" fill="white" stroke="${C.ink}" stroke-width="1.4"/>`);
  out.push(`<path d="M${rx-11} ${ry} C${rx-7} ${ry-11} ${rx-3} ${ry-11} ${rx+1} ${ry} S${rx+8} ${ry+11} ${rx+11} ${ry}" fill="none" stroke="${C.ink}" stroke-width="1.1"/>`);
  out.push(arrow([[rx + 15, ry], [left, ry]]));
  out.push(text(rx, 739, 'RoPE', 12, C.muted, 400, 'middle'));
  out.push('</g>');
  out.push(text(cx - 257, 597, '10 ×', 28, C.ink, 400, 'middle'));
  out.push(text(cx - 257, 627, fmt(P.perBlock), 13.5, C.muted, 700, 'middle'));
  out.push(text(cx - 257, 646, 'per block', 13, C.muted, 400, 'middle'));
  out.push(node(left, 872, 300, 46, 'Input Embedding E', `8,192 × 512 · ${fmt(P.embedding)}`, 'embedding', stage('embedding')));
  out.push(arrow([[cx, 872], [cx, 798]]));
  out.push(path([[left, 895], [cx - 214, 895], [cx - 214, 299], [left, 299]], '#777777', 1.1, '4 4'));
  out.push(text(cx - 224, 330, 'same E', 12, C.muted, 400, 'end'));
  out.push(arrow([[cx, 934], [cx, 918]]));
  out.push(text(cx, 954, mode === 'arm' ? 'Inputs / visible prefix' : 'Prompt + masked response', 17, C.ink, 400, 'middle'));
  return out.join('');
}

function page1() {
  return header(1, 'ARM vs our DLM: the classic Transformer pattern', 'Read both models bottom to top. Only the DLM is implemented; the ARM column is a hypothetical size-matched design.') +
    classicPipeline('arm', 48) + classicPipeline('dlm', 734) +
    footer(1, 'RMSNorm is before each sublayer; Add is separate. RoPE acts on Q/K. Linear emits logits; Softmax is the parameter-free sampling step.');
}

function detailedBlock(mode, x) {
  const cx = x + 330;
  // Reflect the flow geometry, not the text. Every node stays upright and keeps
  // its title above its detail; activation arrows now run bottom to top.
  const Y = y => 1142 - y;
  const A = (points, color = C.ink) => arrow(points.map(([px, py]) => [px, Y(py)]), color);
  const N = (px, py, width, height, title, detail = '', kind = 'neutral') => node(px, Y(py + height), width, height, title, detail, kind);
  const T = (px, py, label, size = 13.5, color = C.muted, weight = 400, anchor = 'start') => text(px, Y(py) + size * .7, label, size, color, weight, anchor);
  const S = (px, py, symbol = '+') => sum(px, Y(py), mode, symbol);
  const out = [`<g class="expanded-upward-block" data-model="${mode}" data-flow="bottom-to-top">`, rect(x, 154, 658, 803, '#fafafa', C.ink, 12)];
  out.push(text(x + 22, 178, mode === 'arm' ? 'ARM · ONE REPEATED BLOCK' : 'DLM · ONE REPEATED BLOCK', 16, C.ink, 700));
  out.push(T(cx, 201, 'Input h: [B, L, 512]', 13.8, C.ink, 400, 'middle'));
  out.push(dot(cx, Y(210)), A([[cx, 210], [cx, 220]]));
  out.push(N(x + 128, 220, 404, 38, '1 · RMSNorm', `[512] gain · ${fmt(P.norm)} parameters`, 'norm'));
  out.push(A([[cx, 258], [cx, 273]]));
  out.push(N(x + 128, 273, 404, 44, '2 · Fused QKV projection: 512 → 1,536', `Wqkv [1536, 512] · ${fmt(P.qkv)} weights`, 'linear'));
  const centers = [x + 144, x + 313, x + 482];
  centers.forEach((keyX, i) => {
    out.push(A([[cx, 317], [cx, 331], [keyX, 331], [keyX, 344]]));
    out.push(N(keyX - 74, 344, 148, 37, ['Q', 'K', 'V'][i], '[B, 8, L, 64]', 'attention'));
  });
  out.push(N(x + 70, 398, 317, 38, '3 · RoPE on Q and K', `Position rotation; base ${fmt(cfg.ropeTheta)} · 0 weights`, 'position'));
  out.push(A([[centers[0], 381], [centers[0], 398]]), A([[centers[1], 381], [centers[1], 398]]));
  out.push(A([[centers[0], 436], [centers[0], 451]]), A([[centers[1], 436], [centers[1], 451]]));
  out.push(A([[centers[2], 381], [centers[2], 451]]));
  out.push(T(x + 522, 433, 'V bypasses', 12.8), T(x + 522, 418, 'RoPE', 12.8));
  out.push(N(x + 70, 451, 522, 54, mode === 'arm' ? '4 · MASKED MULTI-HEAD ATTENTION' : '4 · BIDIRECTIONAL MULTI-HEAD ATTENTION',
    mode === 'arm' ? 'Keys ≤ query; exclude PAD · mixing adds 0 weights' : 'All non-PAD keys · mixing adds 0 weights', 'attention'));
  out.push(T(cx + 22, 523, 'concat → [B, L, 512]'));
  out.push(A([[cx, 505], [cx, 538]]));
  out.push(N(x + 128, 538, 404, 42, '5 · Attention output projection: 512 → 512', `Wo [512, 512] · ${fmt(P.attentionOutput)} weights`, 'linear'));
  out.push(A([[cx, 580], [cx, 592]]), S(cx, 603));
  out.push(A([[cx, 210], [x + 28, 210], [x + 28, 603], [cx - 11, 603]]));
  out.push(T(x + 39, 589, 'residual h'));
  out.push(A([[cx, 614], [cx, 637]]), dot(cx, Y(625)));
  out.push(N(x + 128, 637, 404, 38, '6 · RMSNorm', `[512] gain · ${fmt(P.norm)} parameters`, 'norm'));
  const gateX = x + 189, valueX = x + 483;
  out.push(A([[cx, 675], [cx, 686], [gateX, 686], [gateX, 699]]));
  out.push(A([[cx, 675], [cx, 686], [valueX, 686], [valueX, 699]]));
  out.push(N(x + 80, 699, 218, 43, '7a · W1 gate: 512 → 1,376', `${fmt(P.gate)} weights`, 'ff'));
  out.push(N(x + 374, 699, 218, 43, '7b · W3 value: 512 → 1,376', `${fmt(P.value)} weights`, 'ff'));
  out.push(A([[gateX, 742], [gateX, 757]]));
  out.push(N(x + 99, 757, 180, 29, 'SiLU · 0 parameters', '', 'ff'));
  out.push(A([[gateX, 786], [gateX, 804], [cx - 11, 804]]));
  out.push(A([[valueX, 742], [valueX, 804], [cx + 11, 804]]));
  out.push(S(cx, 804, '×'));
  out.push(T(cx + 22, 831, '[B, L, 1376]'));
  out.push(A([[cx, 815], [cx, 845]]));
  out.push(N(x + 128, 845, 404, 41, '8 · W2 down projection: 1,376 → 512', `W2 [512, 1376] · ${fmt(P.down)} weights`, 'ff'));
  out.push(A([[cx, 886], [cx, 897]]), S(cx, 908));
  out.push(A([[cx, 625], [x + 630, 625], [x + 630, 908], [cx + 11, 908]]));
  out.push(T(x + 538, 893, 'residual h′'));
  out.push(A([[cx, 919], [cx, 926]]));
  out.push(T(cx, 941, `Output [B, L, 512] · ${fmt(P.perBlock)} weights / block`, 15, C.ink, 700, 'middle'));
  out.push('</g>');
  return out.join('');
}

function page2() {
  return header(2, 'One repeated block, opened from bottom to top', 'Start at Input h below and follow operations 1–8 upward. The two attention masks are the internal connectivity difference.') +
    detailedBlock('arm', 48) + detailedBlock('dlm', 734) +
    footer(2, '+ adds the bypassed hidden state; × multiplies the gate and value branches. RoPE rotates Q/K, not V. Every linear layer is bias-free.');
}

function page3() {
  const out = [header(3, 'Where the 35,826,176 parameters live', 'DLM counts are measured from dlm/model.py; ARM counts follow by construction (a causal mask adds no weights). Shapes are [output, input].')];
  const xs = [48, 374, 504, 756, 984, 1212, 1392];
  const rows = [
    ['Token embedding E', 'once', '[8192, 512]', fmt(P.embedding), fmt(P.embedding), '0 *', 'normal'],
    ['RMSNorm 1', 'per block', '[512]', fmt(P.norm), fmt(P.norm), '0', 'normal'],
    ['Fused QKV projection', 'per block', '[1536, 512]', fmt(P.qkv), fmt(P.qkv), '0', 'normal'],
    ['Attention output projection', 'per block', '[512, 512]', fmt(P.attentionOutput), fmt(P.attentionOutput), '0', 'normal'],
    ['RMSNorm 2', 'per block', '[512]', fmt(P.norm), fmt(P.norm), '0', 'normal'],
    ['SwiGLU gate W1', 'per block', '[1376, 512]', fmt(P.gate), fmt(P.gate), '0', 'normal'],
    ['SwiGLU value W3', 'per block', '[1376, 512]', fmt(P.value), fmt(P.value), '0', 'normal'],
    ['SwiGLU down W2', 'per block', '[512, 1376]', fmt(P.down), fmt(P.down), '0', 'normal'],
    ['RoPE / masks / mixing / adds / SiLU', 'operations', 'no learned tensors', '0', '0', '0', 'normal'],
    ['ONE BLOCK — subtotal', '1 block', 'two norms + five projections', fmt(P.perBlock), fmt(P.perBlock), '0', 'subtotal'],
    ['TEN BLOCKS — subtotal', '10 blocks', 'independent weights', fmt(P.blocks), fmt(P.blocks), '0', 'subtotal'],
    ['Final RMSNorm', 'once', '[512]', fmt(P.finalNorm), fmt(P.finalNorm), '0', 'normal'],
    ['Tied vocabulary head', 'reuse E', '[8192, 512] shared', '0 additional', '0 additional', '0', 'normal'],
    ['Output softmax', 'sampling', 'no learned weights', '0', '0', '0', 'normal'],
    ['TOTAL UNIQUE PARAMETERS', 'one model', 'count E once', fmt(P.total), fmt(P.total), '0 *', 'total'],
  ];
  const y0 = 166, headerHeight = 36, rowHeight = 33;
  out.push(rect(48, y0, 1344, headerHeight, C.ink, C.ink, 0));
  ['Layer / operation', 'Scope', 'Stored weight shape', 'ARM (by construction)', 'DLM (measured)', 'Difference'].forEach((v, i) => out.push(text(xs[i] + 12, y0 + 24, v, 15, C.white, 700)));
  rows.forEach((row, i) => {
    const y = y0 + headerHeight + i * rowHeight;
    const kind = row[6], total = kind === 'total';
    const fill = total ? C.ink : kind === 'subtotal' ? '#e7eef3' : i % 2 ? '#f5f7f9' : C.white;
    out.push(rect(48, y, 1344, rowHeight, fill, C.line, 0));
    row.slice(0, 6).forEach((v, j) => out.push(text(xs[j] + 12, y + 23, v, j === 0 ? 14.7 : 15.2,
      total ? C.white : C.ink, total || kind === 'subtotal' || j === 0 ? 700 : 400)));
  });
  out.push(text(48, 723, '* Assumes the same 8,192-token vocabulary. A real ARM never uses [MASK], so it could drop that row of E: 512 fewer weights (35,825,664).', 15, C.muted));
  out.push(rect(48, 745, 1344, 62, FILL.norm, C.ink, 4));
  out.push(text(720, 786, '4,194,304 + (10 × 3,163,136) + 512 = 35,826,176', 29, C.ink, 700, 'middle'));
  out.push(text(48, 829, 'The 10 × enclosure means these ten independently parameterized blocks. Repeated denoising calls reuse the same stack.', 14.5, C.muted));
  for (let i = 0; i < 10; i++) {
    const x = 48 + (i % 5) * 271, y = 844 + Math.floor(i / 5) * 58;
    out.push(rect(x, y, 259, 49, '#f7f7f7', C.line, 3));
    out.push(text(x + 12, y + 18, `Block ${String(i + 1).padStart(2, '0')}`, 14, C.ink, 700));
    for (const [mode, offset] of [['arm', 12], ['dlm', 136]]) {
      out.push(`<g data-architecture="${mode}" data-block-index="${i + 1}" data-parameters="${P.perBlock}">`);
      out.push(text(x + offset, y + 38, mode.toUpperCase(), 12, C.muted));
      out.push(text(x + offset + 31, y + 38, fmt(P.perBlock), 13.8, C.ink, 700));
      out.push('</g>');
    }
  }
  out.push(footer(3, `DLM probe: real base model on a meta device, no checkpoint loaded; the ARM was not built. RoPE base ${fmt(cfg.ropeTheta)}; RMSNorm epsilon=${cfg.normEps.toExponential(0)}; no biases or timestep embedding.`));
  return out.join('');
}

function matrix(mode, x, y) {
  const out = [], pitch = 22, cell = 19;
  out.push(text(x + 62, y - 15, 'key position →', 13, C.muted, 400, 'middle'));
  attentionMatrix(mode).forEach((row, q) => {
    out.push(text(x - 10, y + q * pitch + 14, q + 1, 12, C.muted, 400, 'end'));
    row.forEach((allowed, key) => out.push(rect(x + key * pitch, y + q * pitch, cell, cell,
      allowed ? accent(mode) : '#e6ebef', 'white', 2,
      `class="attention-cell" data-mode="${mode}" data-allowed="${allowed}"`)));
  });
  out.push(text(x, y + 150, 'Rows = queries; color = allowed.', 12.8, C.muted));
  return out.join('');
}
function tokenRow(x, y, values, maskMode = false, width = 90) {
  return values.map((v, i) => rect(x + i * (width + 7), y, width, 31, v === '[M]' ? '#edf1f5' : maskMode ? C.tealTint : C.white, C.line, 4) +
    text(x + i * (width + 7) + width / 2, y + 21, v, 15, C.ink, 400, 'middle')).join('');
}
function explanation(mode, x) {
  const arm = mode === 'arm';
  const out = [rect(x, 158, 658, 764, C.white), modeHeader(mode, x, 158)];
  out.push(matrix(mode, x + 40, 260));
  out.push(text(x + 220, 264, arm ? 'Causal visibility' : 'Bidirectional visibility', 20, accent(mode), 700));
  out.push(paragraph(x + 220, 291, 409, arm ?
    'At query j, only current and earlier keys are visible. The causal restriction still applies when all training positions are computed in parallel.' :
    'Every non-PAD position in the current input is visible, including [MASK] embeddings. Hidden correct tokens are never revealed to the predictor.', { size: 17, leading: 24 }));
  out.push(path([[x + 22, 430], [x + 636, 430]], C.line, 1));
  out.push(text(x + 22, 458, 'TRAINING: WHICH TOKEN IS THE TARGET?', 15, C.ink, 700));
  out.push(text(x + 22, 484, arm ? 'Input positions:' : 'Corrupted input:', 14, C.muted));
  out.push(tokenRow(x + 166, 466, arm ? ['The', 'cat', 'is'] : ['The', '[M]', 'is', '[M]'], !arm, arm ? 114 : 100));
  out.push(text(x + 22, 523, arm ? 'Next targets:' : 'Masked targets:', 14, C.muted));
  out.push(tokenRow(x + 166, 505, arm ? ['cat', 'is', 'sleeping'] : ['—', 'cat', '—', 'sleeping'], !arm, arm ? 114 : 100));
  out.push(text(x + 22, 565, arm ? 'logits[j] predicts token[j + 1]' : 'logits[j] predicts the hidden token[j]', 17, accent(mode), 700));
  out.push(paragraph(x + 22, 592, 611, arm ?
    'Optimize next-token cross-entropy. In ordinary causal teacher forcing, a position cannot read the future token it is being trained to predict.' :
    'Optimize CE at masked eligible positions with p′(t)/p(t) weighting. SFT protects the prompt. The schedule is external; no timestep vector enters the network.', { size: 16, leading: 21 }));
  out.push(path([[x + 22, 656], [x + 636, 656]], C.line, 1));
  out.push(text(x + 22, 684, 'GENERATION: HOW DOES TEXT APPEAR?', 15, C.ink, 700));
  const rows = arm ? [['The'], ['The', 'cat'], ['The', 'cat', 'is'], ['The', 'cat', 'is', 'sleeping']] :
    [['[M]', '[M]', '[M]', '[M]'], ['The', '[M]', 'is', '[M]'], ['The', 'cat', 'is', 'sleeping']];
  rows.forEach((row, i) => {
    out.push(text(x + 26, 717 + i * 36, arm ? `append ${i + 1}` : i ? `reveal ${i}` : 'start', 13, C.muted));
    out.push(tokenRow(x + 121, 695 + i * 36, row, !arm, 109));
  });
  out.push(paragraph(x + 22, 865, 612, arm ?
    'Ordinary decoding appends one token per step and can reuse prefix KV states. The ARM here is a comparison design, not an implemented benchmark.' :
    'Our decoder commits within 32-token blocks but attends to the full window and recomputes it. Committed tokens stay fixed. Toy states are not measured step counts.', { size: 15.2, leading: 20 }));
  return out.join('');
}
function page4() {
  return header(4, 'The differences: visibility, targets and generation', 'Both are single Transformer stacks. The colored masks and prediction targets explain why their behavior differs.') +
    explanation('arm', 48) + explanation('dlm', 734) +
    text(48, 951, 'Equal parameter count does not imply equal latency. DLM multi-token reveals still require repeated network calls.', 16, C.ink, 700) +
    footer(4, '[M] means [MASK]. Word-sized tokens are schematic. Changing a mask alone does not establish a trained or evaluated ARM counterpart.');
}

function page5() {
  const out = [header(5, 'Beyond the attention mask: what else differs', 'Same weights, different objective and sampler. These differences explain behavior the parameter table cannot.')];
  const cols = [{ x: 48, w: 200 }, { x: 248, w: 370 }, { x: 618, w: 410 }, { x: 1028, w: 364 }];
  const rows = [
    ['Training signal', 'Next-token cross-entropy at every position: each token is a target once per pass.',
      'Cross-entropy only at masked positions. A mask rate t is drawn per sequence (about half the tokens on average) and weighted by p′(t)/p(t).',
      'dlm/diffusion.py. The protected header and [PAD] are never masked.'],
    ['Likelihood', 'Exact: the sum of next-token log-probabilities.',
      'An upper bound (ELBO) on the negative log-likelihood, estimated over random masks.',
      'Reports say "validation bound" (nats/token); the unigram baseline is 5.92.'],
    ['Output length', 'Open-ended: generation stops when the model emits an end token, up to the context limit.',
      'The response canvas is sized before decoding. An end token can stop it early, but it can never grow past the canvas.',
      'SFT and RL stories fill 253 of 256 slots, so the finished-rate guard cannot fire.'],
    ['Decoding cost', 'One forward pass per new token; the prefix KV cache is reused.',
      'Every step re-runs the whole window; bidirectional attention rules out prefix KV reuse.',
      'Eval and RL: 64 passes per 256-slot response. See infra/README.md (why not vLLM).'],
    ['Parallel commits', 'One token at a time, each conditioned on everything before it.',
      'Several tokens can be committed in one step from the same context, without seeing each other’s choice.',
      '4 tokens per step in eval and RL; a known source of repeated phrases.'],
    ['Order', 'Strictly left to right.',
      'Most confident first inside 32-token blocks; blocks go left to right; committed tokens never change.',
      'dlm/sample.py'],
    ['RL policy ratio', 'Exact per-token log-probabilities of the sampled text.',
      'One-pass proxy: the generated tokens are scored with the whole response masked. Not the exact multi-step rollout probability.',
      'rl-training/rl_objective.py (d1-style diffu-GRPO).'],
    ['Serving', 'Standard engines (vLLM, SGLang, llama.cpp) with KV cache and batching.',
      'Needs the project’s own sampler; block-causal KV-cache engines would compute attention differently from training.',
      'infra/serve.py (FastAPI).'],
  ];
  const y0 = 152, headerHeight = 36, rowHeight = 88;
  out.push(rect(48, y0, 1344, headerHeight, C.ink, C.ink, 0));
  ['Aspect', 'ARM (illustrative)', 'Our DLM (implemented)', 'Where it shows in this project'].forEach((v, i) =>
    out.push(text(cols[i].x + 12, y0 + 24, v, 15, C.white, 700)));
  rows.forEach((row, i) => {
    const y = y0 + headerHeight + i * rowHeight;
    out.push(rect(48, y, 1344, rowHeight, i % 2 ? '#f5f7f9' : C.white, C.line, 0));
    out.push(`<g class="diff-row" data-row="${i + 1}">`);
    out.push(paragraph(cols[0].x + 12, y + 27, cols[0].w - 24, row[0], { size: 15.5, leading: 20, weight: 700 }));
    out.push(paragraph(cols[1].x + 12, y + 27, cols[1].w - 24, row[1], { size: 14.2, leading: 19, color: C.rust }));
    out.push(paragraph(cols[2].x + 12, y + 27, cols[2].w - 24, row[2], { size: 14.2, leading: 19, color: C.teal }));
    out.push(paragraph(cols[3].x + 12, y + 27, cols[3].w - 24, row[3], { size: 14, leading: 19, color: C.muted }));
    out.push('</g>');
  });
  for (const c of cols.slice(1)) out.push(path([[c.x, y0], [c.x, y0 + headerHeight + rows.length * rowHeight]], C.line, 1));
  out.push(text(48, 925, 'The weight shapes are identical (page 3). Every difference on this page comes from the training objective or the sampler.', 16, C.ink, 700));
  out.push(text(48, 950, 'Numbers for this project come from the code and the dlm-tinystories-36m-rl model card (256 slots, 64 denoising steps).', 14.5, C.muted));
  out.push(footer(5, 'Sources: dlm/diffusion.py · dlm/sample.py · rl-training/rl_objective.py · infra/README.md. The ARM is an illustrative design, not a trained model.'));
  return out.join('');
}

const titles = ['ARM vs our DLM: the classic Transformer pattern', 'One repeated block, opened from bottom to top',
  'Where the 35,826,176 parameters live', 'The differences: visibility, targets and generation',
  'Beyond the attention mask: what else differs'];
const bodies = [page1(), page2(), page3(), page4(), page5()];
const svgs = bodies.map((body, i) => `<svg xmlns="http://www.w3.org/2000/svg" class="architecture-page" viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(titles[i])}" data-page="${i + 1}">
<style>text{font-family:Arial,Helvetica,sans-serif}path,rect,circle,polygon{stroke-linecap:round;stroke-linejoin:round}</style>${body}</svg>`);
svgs.forEach((svg, i) => writeFileSync(join(HERE, `architecture-page-${String(i + 1).padStart(2, '0')}.svg`), svg));
const html = `<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ARM vs DLM — classic Transformer architecture comparison</title><style>
*{box-sizing:border-box}body{margin:0;background:#e6ebef;font-family:Arial,Helvetica,sans-serif;color:#182735}
nav{max-width:1440px;margin:20px auto;display:flex;gap:18px;align-items:center;padding:0 20px;flex-wrap:wrap}nav a{color:#087f79}
.viewport{max-width:1480px;margin:auto;overflow-x:auto;padding:0 20px}.page{width:1440px;background:#fff;margin:0 auto 24px;box-shadow:0 1px 7px #17243018}
.page svg{display:block;width:100%;height:auto}
@media(min-width:940px) and (max-width:1479px){.page{width:calc(100vw - 40px)}}@media(max-width:939px){.page{width:1200px}}
@page{size:A4 landscape;margin:0}@media print{html,body{margin:0;padding:0;background:white}nav{display:none}.viewport{padding:0;margin:0;max-width:none;overflow:visible}.page{width:297mm;height:210mm;margin:0;box-shadow:none;break-after:page;page-break-after:always}.page:last-child{break-after:auto;page-break-after:auto}.page svg{width:100%;height:100%}}
</style></head><body><nav><strong>ARM vs DLM · classic Transformer pattern</strong><a href="../../../architecture_compare_v2.pdf">Open PDF</a>${titles.map((_,i)=>`<a href="#page-${i+1}">Page ${i+1}</a>`).join('')}<span>Bottom-to-top diagrams · exact parameter counts</span></nav><main class="viewport">${svgs.map((svg,i)=>`<article class="page" id="page-${i+1}" aria-label="Page ${i+1}: ${esc(titles[i])}">${svg}</article>`).join('')}</main></body></html>`;
writeFileSync(join(HERE, 'architecture_compare_v2.html'), html);
const source = readFileSync(join(ROOT, 'dlm/model.py'));
writeFileSync(join(HERE, 'figure-model.json'), JSON.stringify({ revision: 4, pages: PAGES, titles, cfg, parameters: P,
  modelSourceSha256: createHash('sha256').update(source).digest('hex'),
  numberedBlocksPerArchitecture: cfg.blocks, attention: { arm: attentionMatrix('arm'), dlm: attentionMatrix('dlm') },
  armStatus: 'illustrative size-matched counterpart; not a trained benchmark',
  revisedFrom: 'architecuture_compare.pdf (revision 3)', flowDirection: 'bottom-to-top', repetition: 10,
  armEmbeddingCaveat: 'a real ARM could drop the [MASK] row: 512 fewer weights',
  normalization: 'pre-RMSNorm; residual Add is separate', modelForwardReturns: 'logits',
  outputSoftmax: 'parameter-free sampling/interpretation step, outside model.forward',
}, null, 2) + '\n');
console.log(`Built the classic bottom-to-top Transformer pattern; ${fmt(P.perBlock)} weights/block, ${fmt(P.total)} unique/model.`);
