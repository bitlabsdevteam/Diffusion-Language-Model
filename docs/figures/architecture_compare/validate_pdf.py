"""Validate the four-page layer comparison and render every page for inspection.

Requires PyMuPDF. Counts are checked against an independent meta-model probe.
"""
import hashlib
import json
from pathlib import Path
import re

import pymupdf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PDF = ROOT / 'architecuture_compare.pdf'
model = json.loads((HERE / 'figure-model.json').read_text())
evidence = json.loads((HERE / 'parameter-evidence.json').read_text())
digest = hashlib.sha256((ROOT / 'dlm/model.py').read_bytes()).hexdigest()
assert model['modelSourceSha256'] == evidence['source_sha256'] == digest
assert model['revision'] == 3 and model['pages'] == 4
assert model['flowDirection'] == 'bottom-to-top' and model['repetition'] == 10
assert model['modelForwardReturns'] == 'logits'
config_mapping = {'blocks': 'n_layers', 'hidden': 'd_model', 'heads': 'n_heads', 'intermediate': 'd_ff',
                  'vocabulary': 'vocab_size', 'context': 'seq_len', 'ropeTheta': 'rope_theta', 'normEps': 'norm_eps'}
for graphic_name, actual_name in config_mapping.items():
    assert model['cfg'][graphic_name] == evidence['config'][actual_name], graphic_name
assert model['cfg']['headDim'] == evidence['config']['d_model'] // evidence['config']['n_heads']
p = model['parameters']
assert evidence['total_unique'] == p['total'] == 35_826_176
assert evidence['embedding'] == p['embedding'] == 4_194_304
assert evidence['per_block'] == [p['perBlock']] * 10 == [3_163_136] * 10
assert evidence['final_norm'] == p['finalNorm'] == 512
assert evidence['tied_head'] and p['additionalHead'] == 0
mapping = {'norm1.weight': 'norm', 'norm2.weight': 'norm', 'attn.qkv.weight': 'qkv',
           'attn.out.weight': 'attentionOutput', 'mlp.w1.weight': 'gate', 'mlp.w3.weight': 'value', 'mlp.w2.weight': 'down'}
shapes = {'norm1.weight': [512], 'norm2.weight': [512], 'attn.qkv.weight': [1536, 512],
          'attn.out.weight': [512, 512], 'mlp.w1.weight': [1376, 512],
          'mlp.w3.weight': [1376, 512], 'mlp.w2.weight': [512, 1376]}
for source_name, figure_name in mapping.items():
    assert evidence['block_0'][source_name]['parameters'] == p[figure_name]
    assert evidence['block_0'][source_name]['shape'] == shapes[source_name]
assert p['norm'] * 2 + p['qkv'] + p['attentionOutput'] + p['gate'] + p['value'] + p['down'] == p['perBlock']
assert p['embedding'] + 10 * p['perBlock'] + p['finalNorm'] == p['total']

doc = pymupdf.open(PDF)
assert len(doc) == 4, f'Expected 4 pages, got {len(doc)}'
required = [
    ['classic Transformer pattern', 'Input Embedding E', 'Final RMSNorm', 'Linear', 'tied vocabulary head', 'Softmax (sampling)', '10 ×', 'Masked Multi-Head Attention'],
    ['Fused QKV projection', '786,432', '262,144', '704,512', 'V bypasses', 'SiLU', 'RoPE on Q and K'],
    ['35,826,176', '31,631,360', '4,194,304', '3,163,136', '0 additional', 'Output softmax', 'TOTAL UNIQUE PARAMETERS', '10,000', 'epsilon=1e-6'],
    ['Causal visibility', 'Bidirectional visibility', 'Next targets:', 'Masked targets:', 'SFT protects the prompt', '32-token blocks'],
]
issues, font_names, pages = [], set(), []
for i, page in enumerate(doc):
    assert abs(page.rect.width - 841.89) < 2 and abs(page.rect.height - 595.28) < 2
    text = page.get_text()
    normal = ' '.join(text.split())
    for value in required[i]:
        assert value in normal, (i + 1, value)
    if i == 2:
        for block in range(1, 11):
            assert normal.count(f'Block {block:02d}') == 1, block
    assert '\ufffd' not in text and '\u25a0' not in text
    for block in page.get_text('dict')['blocks']:
        if 'lines' not in block:
            continue
        for line in block['lines']:
            for span in line['spans']:
                x0, y0, x1, y1 = span['bbox']
                if x0 < 12 or x1 > page.rect.width - 12 or y0 < 12 or y1 > page.rect.height - 9:
                    issues.append({'page': i + 1, 'text': span['text'], 'bbox': span['bbox']})
    for font in page.get_fonts():
        name, extension, kind, content = doc.extract_font(font[0])
        assert content, name
        font_names.add(name)
    page.get_pixmap(matrix=pymupdf.Matrix(2, 2), alpha=False).save(HERE / f'preview-{i+1:02d}.png')
    pages.append({'page': i + 1, 'vector_operations': len(page.get_drawings()), 'images': len(page.get_images())})
assert not issues, issues
assert sum(row['vector_operations'] for row in pages) > 250
doc[0].get_pixmap(matrix=pymupdf.Matrix(2, 2), alpha=False).save(HERE / 'preview.png')
for name, region in {
    'arm-expanded-block': pymupdf.Rect(25, 88, 415, 565),
    'dlm-expanded-block': pymupdf.Rect(425, 88, 820, 565),
}.items():
    doc[1].get_pixmap(matrix=pymupdf.Matrix(3, 3), clip=region, alpha=False).save(HERE / f'{name}.png')
markdown = (ROOT / 'architecuture_compare.md').read_text()
for link in re.findall(r'\[[^\]]*\]\(([^)]+)\)', markdown):
    if not link.startswith(('http:', 'https:', '#')):
        assert (ROOT / link.split('#')[0]).exists(), link
report = {'revision': 3, 'page_count': len(doc), 'pdf_bytes': PDF.stat().st_size,
          'pdf_sha256': hashlib.sha256(PDF.read_bytes()).hexdigest(), 'pages': pages,
          'parameter_probe': 'actual base model instantiated on meta device; no checkpoint loaded',
          'all_tensor_shapes_and_counts_match': True, 'tied_embedding_counted_once': True,
          'pattern': 'classic Transformer; bottom-to-top; pastel functional blocks',
          'softmax_scope': 'parameter-free sampling step; model.forward returns logits',
          'text_bounds': 'passed', 'fonts_embedded': True, 'embedded_font_count': len(font_names),
          'companion_links': 'passed', 'issues': issues,
          'visual_review': 'Inspect every preview and both expanded-block crops.'}
(HERE / 'pdf-validation.json').write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps(report, indent=2))
