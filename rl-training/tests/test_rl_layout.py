"""Guards the separation: rl-training/ reuses fine-tuning/ and dlm/ read-only and never shadows or edits them.
python rl-training/tests/test_rl_layout.py"""
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _rlpath  # noqa: E402,F401
from _check import check, exit_with  # noqa: E402

RL = _rlpath.RL_DIR
ROOT = _rlpath.DLM_ROOT
FT = _rlpath.FT_DIR

expected = ["README.md", ".gitignore", "_rlpath.py", "rl_rewards.py", "rl_data.py", "rl_rollout.py", "rl_objective.py", "rl_common.py",
            "rl_train.py", "rl_eval.py", "rl_audit.py", "rl_publish.py", "run_rl.py", "tests/_check.py", "tests/test_rl_layout.py", "tests/test_rl_rewards.py",
            "tests/test_rl_data.py", "tests/test_rl_rollout.py", "tests/test_rl_objective.py", "tests/test_rl_train.py", "tests/test_rl_eval.py", "tests/test_rl_publish.py", "tests/test_rl_colab.py", "rl_colab.ipynb"]
for f in expected:
    check((RL / f).is_file(), f"missing {f}")

# (1) the RL path helper must not be called `_path` (every ft_* module does `import _path`)
check(not (RL / "_path.py").exists(), "rl-training/ has no _path.py that could shadow fine-tuning/_path.py")

# (2) importing the fine-tuning modules from here still resolves fine-tuning's own helper and defaults
import _path  # noqa: E402  (must be fine-tuning/_path.py)
check(Path(_path.__file__).resolve() == (FT / "_path.py").resolve(), f"`import _path` resolves to fine-tuning/_path.py ({_path.__file__})")
import ft_train  # noqa: E402
import ft_data  # noqa: E402, F401
check(Path(ft_train.FT_DIR).resolve() == FT.resolve() and Path(ft_train.DLM_ROOT).resolve() == ROOT.resolve(), "ft_train.FT_DIR / DLM_ROOT still point at fine-tuning/ and DLM/")
check(Path(ft_train.default_out()).resolve().parent == (FT / "checkpoints").resolve(), "ft_train.default_out() still writes under fine-tuning/checkpoints")
import rl_train  # noqa: E402
check(Path(rl_train.default_out()).resolve().parent == (RL / "checkpoints").resolve(), "rl_train.default_out() writes under rl-training/checkpoints")
check(Path(rl_train.RL_DIR).resolve() == RL.resolve(), "rl_train.RL_DIR is rl-training/")

# (3) no RL source writes into dlm.* / ft_* modules (read-only reuse) and nothing monkeypatches them
for f in list(RL.glob("*.py")):
    src = f.read_text()
    for m in re.finditer(r"^\s*((?:dlm|ft_\w+|[A-Z]{1,3})(?:\.\w+)*)\.\w+\s*=[^=]", src, re.M):
        head = m.group(1).split(".")[0]
        if head == "dlm" or head.startswith("ft_"):
            check(False, f"{f.name} assigns into a reused module: {m.group(0).strip()}")
    check("importlib.reload" not in src and "monkeypatch" not in src, f"{f.name}: no reload/monkeypatch of reused modules")
    check(not re.search(r"^\s*(import run_ft|from run_ft)", src, re.M), f"{f.name}: does not import run_ft (it may mention the command in text)")

# (4) RL outputs never default into fine-tuning/ or dlm/
for f in RL.glob("*.py"):
    src = f.read_text()
    check(not re.search(r"FT_DIR\s*/\s*[\"'](checkpoints|data|reports)", src), f"{f.name}: no default output path under fine-tuning/")

# (5) git: nothing tracked outside rl-training/ was modified by RL work (reported, not failed: it may be the user's own edits)
try:
    out = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain"], capture_output=True, text=True, timeout=30)
    if out.returncode == 0:
        modified = [l for l in out.stdout.splitlines() if l.strip() and not l[3:].startswith(("rl-training", "RL_training.md"))]
        mod_tracked = [l for l in modified if not l.startswith("??")]
        pre = [l for l in mod_tracked if re.search(r"\b(dlm/|fine-tuning/|run\.py|tests/)", l)]
        if pre:
            print(f"  NOTE: tracked files outside rl-training/ show changes (not caused by the RL code unless you just ran something): {pre}")
    else:
        print("  (not a git repo: git check skipped)")
except (OSError, subprocess.TimeoutExpired):
    print("  (git unavailable: git check skipped)")
exit_with("test_rl_layout")
