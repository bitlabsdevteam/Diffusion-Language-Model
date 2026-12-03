"""Record exact base-model tensor shapes/counts on PyTorch's meta device.

No checkpoint weights are loaded and no forward pass or training is performed.
Run with the project's PyTorch environment from DLM/.
"""
import hashlib
import json
from pathlib import Path
import sys

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from dlm.model import DLMConfig, DiffusionTransformerLM

with torch.device('meta'):
    model = DiffusionTransformerLM(DLMConfig.from_preset('base'))

result = {
    'method': 'meta-device model instantiation; tensor shapes and unique parameter counts only',
    'checkpoint_loaded': False,
    'forward_or_training_run': False,
    'config': model.config.to_dict(),
    'total_unique': model.num_parameters(),
    'embedding': model.tok_emb.weight.numel(),
    'block_0': {name: {'shape': list(parameter.shape), 'parameters': parameter.numel()}
                for name, parameter in model.blocks[0].named_parameters()},
    'per_block': [sum(p.numel() for p in block.parameters()) for block in model.blocks],
    'final_norm': model.norm.weight.numel(),
    'tied_head': model.lm_head.weight is model.tok_emb.weight,
    'source_sha256': hashlib.sha256((ROOT / 'dlm/model.py').read_bytes()).hexdigest(),
}
assert result['total_unique'] == 35_826_176
assert result['per_block'] == [3_163_136] * 10
assert result['tied_head']
(HERE / 'parameter-evidence.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result, indent=2))
