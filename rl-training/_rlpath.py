"""Put the DLM repo root and fine-tuning/ on sys.path so `import dlm` and `import ft_data` work from rl-training/.

Import this module first in every RL script: `import _rlpath  # noqa: F401`.

Deliberately NOT called `_path`: every fine-tuning module runs `import _path` and reads `_path.FT_DIR` / `_path.DLM_ROOT`.
A second module of that name in this folder could shadow fine-tuning/_path.py and silently repoint its defaults.
`fine-tuning/` is added AFTER `rl-training/` is already first, so `import _path` still finds fine-tuning/_path.py.
Read-only reuse: nothing here (or in any rl_*.py) writes into dlm/ or fine-tuning/.
"""
import sys
from pathlib import Path

RL_DIR = Path(__file__).resolve().parent
DLM_ROOT = RL_DIR.parent
FT_DIR = DLM_ROOT / "fine-tuning"
for p in (str(FT_DIR), str(DLM_ROOT), str(RL_DIR)):  # last insert wins the front: RL_DIR, then DLM_ROOT, then FT_DIR
    if p in sys.path:
        sys.path.remove(p)
    sys.path.insert(0, p)
