import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createHash } from 'node:crypto';

const here = dirname(fileURLToPath(import.meta.url));
const source = '/Users/davidbong/Desktop/Screenshot 2026-12-02 at 16.35.03.png';
const archived = join(here, 'style-reference-2026-12-02.png');
if (!existsSync(archived) && existsSync(source)) writeFileSync(archived, readFileSync(source));
export const reference = {
  name: 'Screenshot 2026-12-02 at 16.35.03.png',
  archived: existsSync(archived) ? 'style-reference-2026-12-02.png' : null,
  sha256: existsSync(archived) ? createHash('sha256').update(readFileSync(archived)).digest('hex') : null,
  pattern: 'Classic bottom-to-top Transformer diagram: pastel functional boxes, repeated-block outline, residual bypasses, Linear/Softmax output.',
};
console.log(reference.archived ? 'Archived the supplied Transformer-style reference.' : 'Using the reference already inspected in the conversation.');
