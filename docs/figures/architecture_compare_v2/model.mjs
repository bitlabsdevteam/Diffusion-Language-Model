export const cfg = Object.freeze({
  blocks: 10, hidden: 512, heads: 8, headDim: 64, intermediate: 1376,
  vocabulary: 8192, context: 512, ropeTheta: 10000, normEps: 1e-6,
});

export function parameterCounts(c = cfg) {
  const embedding = c.vocabulary * c.hidden;
  const norm = c.hidden;
  const qkv = 3 * c.hidden ** 2;
  const attentionOutput = c.hidden ** 2;
  const gate = c.hidden * c.intermediate;
  const value = c.hidden * c.intermediate;
  const down = c.intermediate * c.hidden;
  const perBlock = 2 * norm + qkv + attentionOutput + gate + value + down;
  return { embedding, norm, qkv, attentionOutput, gate, value, down,
    attentionProjections: qkv + attentionOutput, feedForward: gate + value + down,
    perBlock, blocks: c.blocks * perBlock, finalNorm: c.hidden, additionalHead: 0,
    total: embedding + c.blocks * perBlock + c.hidden };
}

export function canAttend(mode, query, key) {
  if (mode !== 'arm' && mode !== 'dlm') throw new Error('Unknown architecture');
  return mode === 'dlm' || key <= query;
}

export function attentionMatrix(mode, length = 6) {
  return Array.from({ length }, (_, q) => Array.from({ length }, (_, key) => canAttend(mode, q, key)));
}

export function visibleKeys(mode, query, length = 6) {
  return attentionMatrix(mode, length)[query].filter(Boolean).length;
}

if (cfg.heads * cfg.headDim !== cfg.hidden || parameterCounts().total !== 35826176) {
  throw new Error('Architecture arithmetic disagrees with the inspected base model');
}
