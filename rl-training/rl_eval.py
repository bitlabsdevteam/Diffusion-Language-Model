"""SFT-versus-RL evaluation on held-out prompts (RL_training.md Section 12). Also used for the periodic evaluation inside training.

Same prompts, same sampler settings, same response capacity, same per-prompt seeds, ONE attempt per sample for both models:
"single-sample success" is reported, never best-of-G. Differences are paired per prompt and get a prompt-level percentile
bootstrap interval (with several samples per prompt the per-prompt MEAN is resampled, never every completion as if independent).

Dimensions (RL_training.md 12.1): constraint success (coverage, all-words / all-constraints rate), quality proxies (finished rate,
length, 4-gram repetition, distinct-2, empty rate), retention (plain-prompt generation statistics; the pre-training validation
bound when --pretrain-cache is given) and efficiency (denoiser forward calls, seconds per sample).
These automatic metrics are PROXIES: coverage does not measure coherence. `samples.jsonl` stores every text so Story pairs can be
read blind; no LLM judge is called (it would send stories to an external service).

CLI:  python rl-training/run_rl.py eval --sft <SFT dir> --rl <RL best/ or final/> --data rl-training/data --split rl_test --n 100
"""
from __future__ import annotations

import _rlpath  # noqa: F401

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

import ft_data as D
import rl_common as C
import rl_data as RD
from dlm.evaluate import LENGTH_WINDOWS, distinct_n, length_check, length_stats, render_length_check, repetition_rate
from dlm.train import pick_device
from rl_rewards import RewardConfig
from rl_rollout import DEFAULT_CAPACITY, GenConfig, generate_group, steps_for

PAIRED_METRICS = ("reward", "coverage", "all_constraints", "finished", "repeat4", "story_tokens", "empty")


def sample_seed(eval_seed: int, prompt_index: int, k: int) -> int:
    """The same (prompt, sample index) gets the same seed for every model being compared."""
    return (eval_seed * 1_000_003 + prompt_index * 1009 + k) & 0x7FFFFFFFFFFFFFFF


@torch.no_grad()
def evaluate_policy(model, tok, prompts: list[dict], gen: GenConfig, reward_cfg: RewardConfig = RewardConfig(), eval_seed: int = 0,
                    samples_per_prompt: int = 1, log=None) -> list[dict]:
    """One dict per (prompt, sample): prompt_id, condition, k, seed, text, tokens (story ids), finished, reward components, cost."""
    out = []
    for i, p in enumerate(prompts):
        seeds = [sample_seed(eval_seed, i, k) for k in range(samples_per_prompt)]
        t0 = time.time()
        g = generate_group(model, tok, p, seeds, gen, reward_cfg)
        dt_ = (time.time() - t0) / max(len(seeds), 1)
        for k, row in enumerate(g["rows"]):
            P = g["prefix_len"]
            ids = g["ids"][k].tolist()
            n_story = row["story_tokens"]
            out.append({"prompt_id": p["prompt_id"], "prompt_index": i, "condition": p["condition"], "k": k, "seed": row["seed"],
                        "text": row["text"], "tokens": ids[P:P + n_story], "finished": row["finished"],
                        "forward_calls": row["forward_calls"], "seconds": dt_,
                        **{m: row[m] for m in ("reward", "coverage", "words", "sentence", "all_words", "all_constraints", "repeat4",
                                               "empty", "unfinished", "story_tokens")}})
        if log and (i + 1) % 10 == 0:
            log(f"  eval {i + 1}/{len(prompts)} prompts")
    return out


def _mean(xs):
    xs = [float(x) for x in xs]
    return round(sum(xs) / len(xs), 4) if xs else None


def summarize(samples: list[dict]) -> dict:
    """Aggregate single-sample metrics over a list from evaluate_policy."""
    toks = [s["tokens"] for s in samples]
    return {"n": len(samples), "prompts": len({s["prompt_id"] for s in samples}),
            "reward": _mean(s["reward"] for s in samples), "coverage": _mean(s["coverage"] for s in samples),
            "all_constraints_rate": _mean(s["all_constraints"] for s in samples),
            "all_words_rate": _mean(s["all_words"] for s in samples if s["all_words"] is not None),
            "finished_rate": _mean(s["finished"] for s in samples), "empty_rate": _mean(s["empty"] for s in samples),
            "repeat4": _mean(s["repeat4"] for s in samples),
            "story_tokens": length_stats([len(t) for t in toks]),
            "token_repetition_rate": round(repetition_rate(toks, 4), 4), "distinct_2": round(distinct_n(toks, 2), 4),
            "forward_calls_mean": _mean(s["forward_calls"] for s in samples), "seconds_per_sample": _mean(s["seconds"] for s in samples)}


def per_prompt(samples: list[dict], metric: str) -> dict:
    """{prompt_id: mean of `metric` over that prompt's samples}."""
    acc: dict[str, list[float]] = {}
    for s in samples:
        v = s[metric]
        if v is None:
            continue
        acc.setdefault(s["prompt_id"], []).append(float(v))
    return {k: sum(v) / len(v) for k, v in acc.items()}


def paired_bootstrap(a: dict, b: dict, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05) -> dict:
    """b - a per prompt over the prompts both have; percentile CI of the mean difference with prompts resampled."""
    keys = sorted(set(a) & set(b))
    if not keys:
        return {"n": 0, "mean_diff": None, "ci": None}
    d = np.array([b[k] - a[k] for k in keys], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    means = d[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return {"n": len(keys), "mean_diff": float(d.mean()), "ci": [float(lo), float(hi)],
            "ci_excludes_zero": bool(lo > 0 or hi < 0)}


def compare(base: list[dict], cand: list[dict], n_boot: int = 2000, seed: int = 0) -> dict:
    """Paired candidate-minus-baseline differences for PAIRED_METRICS."""
    return {m: paired_bootstrap(per_prompt(base, m), per_prompt(cand, m), n_boot, seed) for m in PAIRED_METRICS}


@torch.no_grad()
def plain_prompt_stats(model, tok, gen: GenConfig, n: int, eval_seed: int = 0) -> dict:
    """Retention probe: plain "Write a short story." generations (finished rate, length, repetition, distinct-2)."""
    import ft_sample as S

    seqs, fin = [], []
    for k in range(n):
        res = S.generate_story(model, tok, D.PLAIN_INSTRUCTION, seed=sample_seed(eval_seed, 10_000 + k, 0), max_new_tokens=gen.capacity, **gen.kwargs())
        seqs.append(S.story_token_ids(res))
        fin.append(res["end_index"] is not None)
    return {"n": n, "finished_rate": _mean(fin), "story_tokens": length_stats([len(s) for s in seqs]),
            "token_repetition_rate": round(repetition_rate(seqs, 4), 4), "distinct_2": round(distinct_n(seqs, 2), 4)}


def length_vs_window(model, tok, windows=LENGTH_WINDOWS, n: int = 30, schedule: str = "linear", temperature: float = 0.8,
                     block_length: int = 32, seed0: int = 7000) -> dict:
    """dlm.evaluate.length_check on plain-instruction stories: same seeds at every capacity, one token per step (steps=None),
    so the capacity is the only thing that changes. FAIL = the story length follows the capacity (the length leak)."""
    import ft_sample as S

    def gen(w, i):
        r = S.generate_story(model, tok, D.PLAIN_INSTRUCTION, seed=seed0 + i, max_new_tokens=w, steps=None,
                             block_length=block_length, temperature=temperature, schedule=schedule)
        return r["end_index"], r["gen_len"]
    return length_check(gen, windows, n)


def uncond_bound(model, cfg, pretrain_cache, device: str, amp, schedule: str = "linear", blocks: int = 512,
                 packing: str = "story") -> float | None:
    """Pre-training validation bound on plain stories (the forgetting guard of ft_train), None without the token cache.
    `packing` = the base model's pre-training block layout (ft_sample.base_packing), so the bound is on the data it saw."""
    pre = Path(pretrain_cache).expanduser() if pretrain_cache else None
    if pre is None or not (pre / "tokens_manifest.json").is_file():
        return None
    from dlm.data import make_blocks
    from dlm.train import evaluate, evenly

    sb = make_blocks(packing, pre, "validation", cfg.seq_len)
    return evaluate(model, sb, evenly(len(sb), blocks), cfg, device, amp)


def select_best(history_entry: dict, base_entry: dict, tol: dict) -> bool:
    """Checkpoint-selection gate (decided BEFORE training, RL_training.md 12.4): an evaluation may become best/ only when quality and
    retention stay within tolerance of the step-0 SFT evaluation. `tol`: max_repeat4_increase, max_finished_drop, max_uncond_increase."""
    h, b = history_entry, base_entry
    if h["repeat4"] - b["repeat4"] > tol["max_repeat4_increase"]:
        return False
    if b["finished_rate"] - h["finished_rate"] > tol["max_finished_drop"]:
        return False
    if h.get("uncond") is not None and b.get("uncond") is not None and h["uncond"] - b["uncond"] > tol["max_uncond_increase"]:
        return False
    return True


def fmt(x):
    return "n/a" if x is None else (f"{x:.3f}" if isinstance(x, float) else str(x))


def write_report(out: Path, report: dict, samples: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    with open(out / "samples.jsonl", "w", encoding="utf-8") as f:
        for label, rows in samples.items():
            for r in rows:
                f.write(json.dumps({"model": label, **{k: v for k, v in r.items() if k != "tokens"}}, ensure_ascii=False) + "\n")
    L = [f"# SFT vs RL: {report['split']} ({report['n_prompts']} prompts, {report['samples_per_prompt']} sample(s) each, single-sample)", "",
         f"Reward version `{report['reward']['version']}`; sampler {report['gen']}; eval seed {report['eval_seed']}; manifest `{report.get('manifest_id')}`.", "",
         "| metric | SFT | RL | RL - SFT (95% CI, paired by prompt) |", "|---|---|---|---|"]
    for key, label in (("reward", "mean reward"), ("coverage", "mean coverage"), ("all_constraints_rate", "all-constraints rate"),
                       ("all_words_rate", "all-words rate"), ("finished_rate", "finished rate"), ("empty_rate", "empty rate"),
                       ("repeat4", "4-gram repeat (words)"), ("token_repetition_rate", "token repetition rate"), ("distinct_2", "distinct-2")):
        a, b = report["summary"]["sft"].get(key), report["summary"]["rl"].get(key)
        pm = {"all_constraints_rate": "all_constraints"}.get(key, key)
        d = report["paired"].get(pm)
        cell = "" if not d or d["mean_diff"] is None else f"{d['mean_diff']:+.3f} [{d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}]" + (" *" if d["ci_excludes_zero"] else "")
        L.append(f"| {label} | {fmt(a)} | {fmt(b)} | {cell} |")
    L += ["", "`*` = the interval excludes zero. Story length (median/p90 tokens): SFT "
          f"{report['summary']['sft']['story_tokens']['median']}/{report['summary']['sft']['story_tokens']['p90']}, RL "
          f"{report['summary']['rl']['story_tokens']['median']}/{report['summary']['rl']['story_tokens']['p90']}.",
          f"Cost per sample: SFT {fmt(report['summary']['sft']['forward_calls_mean'])} forward calls / {fmt(report['summary']['sft']['seconds_per_sample'])} s; "
          f"RL {fmt(report['summary']['rl']['forward_calls_mean'])} / {fmt(report['summary']['rl']['seconds_per_sample'])} s."]
    if report.get("retention"):
        L += ["", "## Retention", "", "```json", json.dumps(report["retention"], indent=1), "```"]
    for label, lc in (report.get("length_check") or {}).items():
        part = render_length_check(lc)
        part[1] = part[1].replace("unconditional Stories", f"plain-instruction stories, {label} model, one token per step")
        L += part
    L += ["", "These metrics are proxies (coverage is not coherence): read `samples.jsonl` pairs by eye before concluding anything."]
    (out / "report.md").write_text("\n".join(L) + "\n")


def run_eval(a) -> dict:
    device = pick_device(a.device)
    gen_sft_dir, rl_dir = Path(a.sft).expanduser(), Path(a.rl).expanduser()
    sft_model, tok, sft_id = C.load_policy(gen_sft_dir, device, a.tokenizer_dir)
    rl_model, tok_rl, rl_id = C.load_policy(rl_dir, device, a.tokenizer_dir)
    if sft_id["tokenizer_sha256"] != rl_id["tokenizer_sha256"] and not a.tokenizer_dir:
        raise C.IdentityError("the SFT and RL checkpoints carry different tokenizers")
    schedule = sft_id["schedule"] if a.schedule == "auto" else a.schedule
    gen = GenConfig(capacity=a.capacity, steps=a.steps or steps_for(a.capacity, a.block_length), block_length=a.block_length,
                    temperature=a.temperature, schedule=schedule)
    reward_cfg = RewardConfig()
    manifest = RD.load_manifest(a.data)
    prompts = RD.load_prompts(a.data, a.split)[: a.n]
    print(f"{len(prompts)} prompts from {a.split} | device {device} | {gen.to_dict()}", flush=True)
    res = {}
    for label, model in (("sft", sft_model), ("rl", rl_model)):
        print(f"generating with {label} ...", flush=True)
        res[label] = evaluate_policy(model, tok, prompts, gen, reward_cfg, a.seed, a.samples_per_prompt, log=lambda m: print(m, flush=True))
    report = {"split": a.split, "n_prompts": len(prompts), "samples_per_prompt": a.samples_per_prompt, "eval_seed": a.seed,
              "gen": gen.to_dict(), "reward": reward_cfg.to_dict(), "manifest_id": manifest["manifest_id"],
              "sft": {"checkpoint": sft_id["checkpoint"], "weights_sha256": sft_id["weights_sha256"]},
              "rl": {"checkpoint": rl_id["checkpoint"], "weights_sha256": rl_id["weights_sha256"]},
              "summary": {k: summarize(v) for k, v in res.items()}, "paired": compare(res["sft"], res["rl"], a.bootstrap, a.seed)}
    if a.retention_n > 0:
        ret = {}
        for label, model in (("sft", sft_model), ("rl", rl_model)):
            ret[label] = {"plain_prompt": plain_prompt_stats(model, tok, gen, a.retention_n, a.seed)}
            from dlm.train import make_amp
            amp, _ = make_amp(device, "auto")
            ub = uncond_bound(model, model.config, a.pretrain_cache, device, amp)
            if ub is not None:
                ret[label]["uncond_validation_bound"] = round(ub, 4)
        report["retention"] = ret
    if a.length_n > 0:  # does story length follow the response capacity? steps=None so only the window changes
        windows = [int(x) for x in str(a.length_windows).split(",") if x.strip()]
        report["length_check"] = {}
        for label, model in (("sft", sft_model), ("rl", rl_model)):
            print(f"length vs window {windows} with {label} ...", flush=True)
            report["length_check"][label] = length_vs_window(model, tok, windows, a.length_n, schedule, a.temperature,
                                                             a.block_length)
    write_report(Path(a.out), report, res)
    print(f"wrote {a.out}/report.md", flush=True)
    return report


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Compare an RL checkpoint with its SFT baseline on held-out prompts.")
    p.add_argument("--sft", required=True)
    p.add_argument("--rl", required=True)
    p.add_argument("--data", type=Path, default=_rlpath.RL_DIR / "data")
    p.add_argument("--split", choices=("rl_val", "rl_test"), default="rl_test")
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--samples-per-prompt", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--capacity", type=int, default=DEFAULT_CAPACITY)
    p.add_argument("--steps", type=int, default=0, help="total denoising steps per rollout, spread over decoding blocks (0 = 8 per decoding block: 112 at 448 slots)")
    p.add_argument("--block-length", type=int, default=32)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--schedule", choices=("auto", "linear", "cosine"), default="auto")
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--retention-n", type=int, default=0, help="plain-prompt stories per model for the retention probe (0 = skip)")
    p.add_argument("--length-windows", default=",".join(map(str, LENGTH_WINDOWS)), help="comma list of capacities for the length check")
    p.add_argument("--length-n", type=int, default=0, help="plain-prompt stories per capacity and model for the length check (0 = skip)")
    p.add_argument("--pretrain-cache", type=Path, default=_rlpath.DLM_ROOT / "data" / "tokens")
    p.add_argument("--tokenizer-dir", type=Path, default=None)
    p.add_argument("--out", type=Path, default=_rlpath.RL_DIR / "reports" / "rl_vs_sft")
    p.add_argument("--device", default="auto")
    return p


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    try:
        run_eval(a)
    except (RD.DataError, C.IdentityError, FileNotFoundError) as e:
        print(f"EVAL FAILED: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
