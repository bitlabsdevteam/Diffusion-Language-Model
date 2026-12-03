import { writeFileSync, readFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import sheet from './sheet.mjs';

const HERE = dirname(fileURLToPath(import.meta.url));
const model = JSON.parse(readFileSync(join(HERE, 'figure-model.json')));

export default async function run(page, ui) {
  await page.setViewportSize({ width: 1480, height: 1120 });
  await page.emulateMedia({ reducedMotion: 'reduce' });
  await page.locator('.architecture-page').last().waitFor({ state: 'visible' });
  await page.evaluate(() => document.fonts.ready);
  const facts = await page.evaluate(() => {
    const roots = [...document.querySelectorAll('.architecture-page')];
    const textOverflow = [], nodeOverflow = [];
    for (const svg of roots) {
      const frame = svg.getBoundingClientRect();
      for (const el of svg.querySelectorAll('text')) {
        const b = el.getBoundingClientRect();
        if (b.left < frame.left - 1 || b.right > frame.right + 1 || b.top < frame.top - 1 || b.bottom > frame.bottom + 1)
          textOverflow.push({ page: svg.dataset.page, text: el.textContent });
      }
      for (const node of svg.querySelectorAll('.node')) {
        const frame = node.querySelector('rect').getBoundingClientRect();
        for (const el of node.querySelectorAll('text')) {
          const b = el.getBoundingClientRect();
          if (b.left < frame.left + 2 || b.right > frame.right - 2 || b.top < frame.top - .5 || b.bottom > frame.bottom + .5)
            nodeOverflow.push({ page: svg.dataset.page, text: el.textContent });
        }
      }
    }
    return {
      pages: roots.length,
      armBlocks: [...document.querySelectorAll('[data-architecture="arm"][data-block-index]')].map(el => [Number(el.dataset.blockIndex), Number(el.dataset.parameters)]),
      dlmBlocks: [...document.querySelectorAll('[data-architecture="dlm"][data-block-index]')].map(el => [Number(el.dataset.blockIndex), Number(el.dataset.parameters)]),
      repeatStacks: [...document.querySelectorAll('.repeat-stack')].map(el => ({model: el.dataset.model, count: Number(el.dataset.repeat), parameters: Number(el.dataset.blockParameters)})),
      upwardStages: ['arm', 'dlm'].map(mode => ({model: mode, positions: ['embedding', 'attention', 'final-norm', 'linear', 'softmax'].map(stage => {
        const el = document.querySelector(`[data-model="${mode}"][data-stage="${stage}"]`);
        const b = el.getBBox();
        return {stage, y: b.y + b.height / 2, color: getComputedStyle(el.querySelector('rect')).fill};
      })})),
      upwardExpandedBlocks: document.querySelectorAll('.expanded-upward-block[data-flow="bottom-to-top"]').length,
      attentionCells: document.querySelectorAll('.attention-cell').length,
      allowedARM: document.querySelectorAll('.attention-cell[data-mode="arm"][data-allowed="true"]').length,
      allowedDLM: document.querySelectorAll('.attention-cell[data-mode="dlm"][data-allowed="true"]').length,
      textOverflow, nodeOverflow,
    };
  });
  for (const key of ['armBlocks', 'dlmBlocks']) {
    if (facts[key].length !== 10 || facts[key].some(([index, params], i) => index !== i + 1 || params !== model.parameters.perBlock))
      throw new Error('Layer inventory mismatch: ' + JSON.stringify(facts));
  }
  if (facts.repeatStacks.length !== 2 || facts.repeatStacks.some(x => x.count !== 10 || x.parameters !== model.parameters.perBlock) || facts.upwardExpandedBlocks !== 2)
    throw new Error('Repeated-block contract failed');
  for (const item of facts.upwardStages) {
    if (item.positions.some((point, i) => i && item.positions[i-1].y <= point.y)) throw new Error('Expected bottom-to-top architecture flow');
  }
  for (let i = 0; i < facts.pages; i++) {
    await page.locator('.page').nth(i).screenshot({ path: join(HERE, `browser-page-${String(i + 1).padStart(2, '0')}.png`) });
  }
  if (facts.pages !== 4 || facts.attentionCells !== 72 || facts.allowedARM !== 21 || facts.allowedDLM !== 36 || facts.textOverflow.length || facts.nodeOverflow.length)
    throw new Error('Diagram layout/content contract failed: ' + JSON.stringify(facts));

  await page.emulateMedia({ media: 'print', reducedMotion: 'reduce' });
  await page.pdf({ path: resolve(HERE, sheet.out), format: 'A4', landscape: true,
    printBackground: true, preferCSSPageSize: true, margin: { top: 0, right: 0, bottom: 0, left: 0 } });
  const report = { ...facts, status: 'passed', pdf: resolve(HERE, sheet.out), revision: 3,
    description: 'Classic bottom-to-top Transformer pattern; pastel blocks, 10x repetition, residual loops and exact parameter ledger.' };
  writeFileSync(join(HERE, 'browser-validation.json'), JSON.stringify(report, null, 2) + '\n');
  return report;
}
