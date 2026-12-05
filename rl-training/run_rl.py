#!/usr/bin/env python3
"""Entry point for RL fine-tuning of the SFT model (separate from ../fine-tuning and ../dlm; see README.md and ../RL_training.md).

    python rl-training/run_rl.py prep   [--n-train 2000 --n-val 200 --n-test 500 --conditions words]   build the prompt manifest
    python rl-training/run_rl.py audit  --ckpt <SFT dir> [--prompts 8 --group-size 4]                    Experiment B: audit SFT rollouts + rewards
    python rl-training/run_rl.py train  --init-from <SFT dir> [--updates 50 --group-size 4 --lr 3e-6 ...]   diffu-GRPO
    python rl-training/run_rl.py eval   --sft <SFT dir> --rl <RL best/ or final/> [--split rl_test --n 100]  matched-budget SFT vs RL report
    python rl-training/run_rl.py publish --run <run dir> [--repo-id bitlabsdb/dlm-tinystories-36m-rl --dry-run]   push best/ (else final/) to the Hub (private)
    python rl-training/run_rl.py test                                                                    offline tests (rl-training/tests)

Run from DLM/ with the venv, e.g. `.venv/bin/python rl-training/run_rl.py test`. Everything after the command is passed on:
`run_rl.py train --help`. This file does NOT extend fine-tuning/run_ft.py (the RL work stays in its own folder).
"""
from __future__ import annotations

import _rlpath  # noqa: F401

import argparse
import json
import subprocess
import sys
from pathlib import Path

RL_DIR = _rlpath.RL_DIR
DLM_ROOT = _rlpath.DLM_ROOT
HF_ROOT = Path.home() / ".cache" / "huggingface" / "hub" / "datasets--roneneldan--TinyStoriesInstruct" / "snapshots"
TESTS = ("test_rl_layout.py", "test_rl_rewards.py", "test_rl_data.py", "test_rl_rollout.py", "test_rl_objective.py",
         "test_rl_train.py", "test_rl_eval.py", "test_rl_publish.py", "test_rl_colab.py")


def find_raw(split: str) -> Path:
    name = {"train": "TinyStories-Instruct-train.txt", "valid": "TinyStories-Instruct-valid.txt"}[split]
    hits = sorted(HF_ROOT.glob(f"*/{name}")) if HF_ROOT.is_dir() else []
    if hits:
        return hits[-1]
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(repo_id="roneneldan/TinyStoriesInstruct", filename=name, repo_type="dataset"))


def build_prep_parser() -> argparse.ArgumentParser:
    import rl_data as RD

    p = argparse.ArgumentParser(description="Build the RL prompt manifest (prompts + requirements, no reference stories).")
    p.add_argument("--out", type=Path, default=RL_DIR / "data")
    p.add_argument("--tokenizer-dir", type=Path, default=DLM_ROOT / "tokenizer")
    p.add_argument("--raw-train", type=Path, default=None, help="TinyStories-Instruct-train.txt (default: the Hugging Face cache)")
    p.add_argument("--raw-valid", type=Path, default=None)
    p.add_argument("--n-train", type=int, default=2000)
    p.add_argument("--n-val", type=int, default=200)
    p.add_argument("--n-test", type=int, default=500)
    p.add_argument("--conditions", default="words", help="comma list of: " + ",".join(RD.CONDITIONS))
    p.add_argument("--scan-train", type=int, default=100_000, help="usable train records scanned (streaming) before sampling")
    p.add_argument("--capacity", type=int, default=448, help="response slots the prompts must leave room for (= rl_rollout.DEFAULT_CAPACITY)")
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--force", action="store_true")
    return p


def prep_main(argv) -> int:
    import rl_data as RD

    a = build_prep_parser().parse_args(argv)
    if (a.out / RD.MANIFEST).is_file() and not a.force:
        m = RD.load_manifest(a.out)
        print(f"manifest already built ({m['counts']}); use --force to rebuild")
        return 0
    m = RD.build_manifest(a.out, a.tokenizer_dir / "tokenizer.json", a.raw_train or find_raw("train"), a.raw_valid or find_raw("valid"),
                          a.n_train, a.n_val, a.n_test, tuple(c.strip() for c in a.conditions.split(",") if c.strip()), a.seed,
                          a.scan_train, a.capacity, a.seq_len)
    print(json.dumps({k: m[k] for k in ("manifest_id", "counts", "by_condition", "duplicates_dropped", "conditions")}, indent=1))
    return 0


def run_tests() -> int:
    code = 0
    for t in TESTS:
        f = RL_DIR / "tests" / t
        if not f.is_file():
            continue
        print(f"== {t}", flush=True)
        code |= subprocess.call([sys.executable, str(f)])
    return code


def main(argv: list[str]) -> int:
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    cmd, rest = argv[0], argv[1:]
    if cmd == "prep":
        return prep_main(rest)
    if cmd == "audit":
        from rl_audit import main as run
        return run(rest)
    if cmd == "train":
        from rl_train import main as run
        return run(rest)
    if cmd == "eval":
        from rl_eval import main as run
        return run(rest)
    if cmd == "publish":
        from rl_publish import main as run
        return run(rest)
    if cmd == "test":
        return run_tests()
    print(f"Unknown command {cmd!r}.\n{__doc__}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
