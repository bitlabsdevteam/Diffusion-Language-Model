"""Experiment B (RL_training.md Section 14): audit the starting SFT model's rollouts BEFORE any RL training.

Question: does the SFT model produce varied attempts with meaningful reward differences? Every later decision depends on it:
if nearly all groups have the same reward (everything satisfied, or nothing), the group-relative advantage is zero and RL has no
signal. Prints (and saves, with --out) the per-component rewards, the share of groups whose rewards are all equal, the unfinished
rate at the chosen response capacity, the actual denoiser forward calls and wall time, and a few readable Stories.

    python rl-training/run_rl.py audit --ckpt <SFT dir> --data rl-training/data --split rl_train --prompts 8 --group-size 4
"""
from __future__ import annotations

import _rlpath  # noqa: F401

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import rl_common as C
import rl_data as RD
from dlm.train import pick_device
from rl_objective import group_advantages
from rl_rewards import RewardConfig
from rl_rollout import DEFAULT_CAPACITY, GenConfig, generate_group, rollout_seed, steps_for


def audit(model, tok, prompts, group_size: int, gen: GenConfig, reward_cfg: RewardConfig, seed: int, log=print) -> dict:
    groups, t0 = [], time.time()
    for slot, p in enumerate(prompts):
        seeds = [rollout_seed(seed, 0, slot, g) for g in range(group_size)]
        t1 = time.time()
        g = generate_group(model, tok, p, seeds, gen, reward_cfg)
        g["seconds"] = time.time() - t1
        groups.append(g)
        r = g["rewards"]
        log(f"  prompt {slot + 1}/{len(prompts)}: rewards {[round(x, 2) for x in r]} | calls {g['forward_calls']} | {g['seconds']:.1f}s")
    rows = [r for g in groups for r in g["rows"]]
    equal = [len({round(x, 9) for x in g["rewards"]}) == 1 for g in groups]
    advs = [a for g in groups for a in group_advantages(g["rewards"])]
    return {"prompts": len(prompts), "group_size": group_size, "gen": gen.to_dict(), "reward": reward_cfg.to_dict(),
            "mean_reward": statistics.fmean(r["reward"] for r in rows), "mean_coverage": statistics.fmean(r["coverage"] for r in rows),
            "all_constraints_rate": statistics.fmean(float(r["all_constraints"]) for r in rows),
            "finished_rate": statistics.fmean(float(r["finished"]) for r in rows),
            "unfinished_rate": statistics.fmean(float(not r["finished"]) for r in rows),
            "empty_rate": statistics.fmean(float(r["empty"]) for r in rows), "repeat4_mean": statistics.fmean(r["repeat4"] for r in rows),
            "story_tokens_mean": statistics.fmean(r["story_tokens"] for r in rows),
            "all_equal_group_share": statistics.fmean(float(e) for e in equal),
            "advantage_abs_mean": statistics.fmean(abs(x) for x in advs) if advs else 0.0,
            "forward_calls_per_response": statistics.fmean(r["forward_calls"] for r in rows),
            "seconds_total": time.time() - t0, "seconds_per_response": (time.time() - t0) / max(len(rows), 1),
            "warnings": sum(1 for r in rows if r["warnings"]), "groups": groups}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Audit the SFT model's rollouts and rewards before RL.")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--data", type=Path, default=_rlpath.RL_DIR / "data")
    p.add_argument("--split", choices=RD.SPLITS, default="rl_train")
    p.add_argument("--prompts", type=int, default=8)
    p.add_argument("--group-size", type=int, default=4)
    p.add_argument("--capacity", type=int, default=DEFAULT_CAPACITY)
    p.add_argument("--steps", type=int, default=0, help="total denoising steps per rollout, spread over decoding blocks (0 = 8 per decoding block: 112 at 448 slots)")
    p.add_argument("--block-length", type=int, default=32)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--schedule", choices=("auto", "linear", "cosine"), default="auto")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--show", type=int, default=3, help="Stories to print")
    p.add_argument("--tokenizer-dir", type=Path, default=None)
    p.add_argument("--out", type=Path, default=None, help="write audit.json (rewards, no tensors) here")
    p.add_argument("--device", default="auto")
    return p


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    try:
        device = pick_device(a.device)
        model, tok, ident = C.load_policy(a.ckpt, device, a.tokenizer_dir)
        schedule = ident["schedule"] if a.schedule == "auto" else a.schedule
        gen = GenConfig(a.capacity, a.steps or steps_for(a.capacity, a.block_length), a.block_length, a.temperature, schedule)
        prompts = RD.batch_prompts(RD.load_prompts(a.data, a.split), a.seed, 0, a.prompts)
        print(f"{ident['parameters'] / 1e6:.2f}M params | device {device} | schedule {schedule} | weights {ident['weights_sha256'][:12]}", flush=True)
        res = audit(model, tok, prompts, a.group_size, gen, RewardConfig(), a.seed, log=lambda m: print(m, flush=True))
    except (RD.DataError, C.IdentityError, FileNotFoundError) as e:
        print(f"AUDIT FAILED: {e}", file=sys.stderr)
        return 1
    keys = ("mean_reward", "mean_coverage", "all_constraints_rate", "finished_rate", "unfinished_rate", "empty_rate", "repeat4_mean",
            "story_tokens_mean", "all_equal_group_share", "advantage_abs_mean", "forward_calls_per_response", "seconds_per_response")
    print("\n" + "\n".join(f"{k:>28}: {res[k]:.3f}" for k in keys))
    shown = 0
    for g in res["groups"]:
        for r in g["rows"]:
            if shown < a.show:
                print(f"\n--- {g['prompt']['instruction'].splitlines()[-1]} | reward {r['reward']:.2f} coverage {r['coverage']:.2f} "
                      f"{'finished' if r['finished'] else 'UNFINISHED'} ---\n{r['text'][:900]}")
                shown += 1
    if a.out:
        a.out.mkdir(parents=True, exist_ok=True)
        slim = {k: v for k, v in res.items() if k != "groups"}
        slim["rows"] = [{"prompt_id": g["prompt"]["prompt_id"], **r} for g in res["groups"] for r in g["rows"]]
        (a.out / "audit.json").write_text(json.dumps(slim, indent=1, ensure_ascii=False) + "\n")
        print(f"\nwrote {a.out / 'audit.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
