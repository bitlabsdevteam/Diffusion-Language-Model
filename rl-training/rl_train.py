"""diffu-GRPO fine-tuning of the SFT checkpoint (RL_training.md Algorithm A, Sections 5, 7, 9, 15).

    actor (trainable, starts = SFT) + frozen reference (SFT copy) -> for each rollout batch:
      1. sample `prompts_per_batch` prompts; generate G responses each with the UNCHANGED confidence sampler (no grad);
      2. reward each Story (rl_rewards), advantage = reward - group mean (rl_objective);
      3. build `updates_per_rollout` (mu) scoring views (all response slots [MASK]; optional lexical prompt corruption) and cache the
         old-actor and reference selected-token log-probs on every view BEFORE any parameter changes;
      4. mu optimizer updates: current scores on the matching view, tokenwise clipped surrogate + beta * sampled-KL proxy, reduced as a
         global token mean over the whole effective batch (microbatches weighted by retained-token count);
      5. every `eval_every` updates: single-sample evaluation on the held-out rl_val prompts; best/ is replaced only when the
         held-out metric improves AND the quality/retention gate (rl_eval.select_best) passes.
    Everything stochastic is a pure function of (seed, rollout batch, ...): prompts, rollout seeds, prompt-corruption masks, replay
    batches. resume.pt is written at completed rollout-batch boundaries and holds actor, optimizer, counters, history and the recipe;
    a changed recipe (reward version, scoring convention, hyperparameters, SFT weights, manifest) refuses to resume.

Outputs under --out: resume.pt, run_info.json, history.json, training_curves.png, best/ (when selected), final/ (plain merged
inference export: model.pt, config.json, tokenizer/, run_info.json with recipe.schedule so ft_sample.infer_schedule sees it).
The frozen reference, reward and optimizer are training components only: ordinary inference needs none of them.
"""
from __future__ import annotations

import _rlpath  # noqa: F401

import argparse
import copy
import datetime as dt
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

import ft_lora as L
import rl_common as C
import rl_data as RD
import rl_eval as EV
import rl_objective as O
import ft_sample as S
import rl_rollout as RO
from dlm import diffusion as df
from dlm.evaluate import distinct_n
from dlm.train import atomic_save, make_amp, pick_device, save_best
from rl_rewards import RewardConfig

RL_DIR = _rlpath.RL_DIR
DLM_ROOT = _rlpath.DLM_ROOT
ALGORITHM = "diffu-grpo-surrogate"
REDUCTION = "global_token_mean"
SCORING = "fully_masked_canvas_same_position"


class RLError(RuntimeError):
    pass


def hash_seed(*parts) -> int:
    return int.from_bytes(hashlib.sha256(":".join(str(p) for p in parts).encode()).digest()[:8], "big") >> 1


def code_revision() -> str | None:
    try:
        out = subprocess.run(["git", "-C", str(DLM_ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or None if out.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def build_recipe(a, init_id: dict, ref_id: dict, manifest: dict, cfg) -> dict:
    r = {"init_sha": init_id["weights_sha256"], "reference_sha": ref_id["weights_sha256"], "tokenizer_sha": init_id["tokenizer_sha256"],
         "algorithm": ALGORITHM, "reduction": REDUCTION, "scoring": SCORING, "group_size": a.group_size, "prompts_per_batch": a.prompts_per_batch,
         "microbatch": a.microbatch, "updates_per_rollout": a.updates_per_rollout, "capacity": a.capacity, "steps": a.steps,
         "block_length": a.block_length, "temperature": a.temperature, "schedule": a.schedule, "prompt_mask_probability": a.prompt_mask_probability,
         "clip_epsilon": a.clip_epsilon, "beta": a.beta, "lambda_sft": a.lambda_sft, "replay_batch": a.replay_batch, "lr": a.lr, "beta1": a.beta1,
         "beta2": a.beta2, "weight_decay": a.weight_decay, "clip": a.clip, "warmup_updates": a.warmup_updates, "seed": a.seed,
         "reward": RewardConfig(a.repeat_coef, a.unfinished_coef).to_dict(), "manifest_id": manifest["manifest_id"], "lora_r": a.lora_r,
         "lora_alpha": a.lora_alpha, "select_metric": a.select_metric,
         "tolerances": {"max_repeat4_increase": a.max_repeat4_increase, "max_finished_drop": a.max_finished_drop, "max_uncond_increase": a.max_uncond_increase},
         "eval_prompts": a.eval_prompts, "eval_seed": a.eval_seed, "updates": a.updates, "model": cfg.to_dict()}
    return json.loads(json.dumps(r))  # normalise tuples/floats exactly as a saved recipe is read back


def trainable_groups(model, weight_decay: float):
    params = [p for p in model.parameters() if p.requires_grad]
    return [{"params": [p for p in params if p.ndim >= 2], "weight_decay": weight_decay},
            {"params": [p for p in params if p.ndim < 2], "weight_decay": 0.0}]


def export_model(model):
    return L.merge_lora(model) if L.has_lora(model) else model


def stage_tokenizer(tokenizer_json: Path, out: Path) -> Path:
    """A folder with just the tokenizer files (a Hub snapshot keeps them next to 144 MB of weights)."""
    dest = Path(out) / "_tokenizer"
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("tokenizer.json", "tokenizer_config.json", "tokenizer_manifest.json"):
        src = Path(tokenizer_json).parent / name
        if src.is_file():
            shutil.copyfile(src, dest / name)
    return dest


def write_run_info(folder: Path, info: dict) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    tmp = folder / "run_info.json.tmp"
    tmp.write_text(json.dumps(info, indent=2) + "\n")
    os.replace(tmp, folder / "run_info.json")


def save_export(model, folder: Path, tok_stage: Path, info: dict, history: list | None = None) -> Path:
    plain = export_model(model)
    plain.save_pretrained(folder)
    shutil.copytree(tok_stage, folder / "tokenizer", dirs_exist_ok=True)
    write_run_info(folder, info)
    if history is not None:
        (folder / "history.json").write_text(json.dumps(history, indent=1) + "\n")
    return folder


# ------------------------------------------------------------------ one rollout batch
def collect_batch(actor, reference, tok, prompts, a, batch_index: int, gen: RO.GenConfig, reward_cfg, device, amp) -> list[dict]:
    """Generate + score every group (no grad), then cache old/reference scores on each of the mu scoring views."""
    sp = {n: tok.token_to_id(n) for n in ("[BOS]", "<|user|>", "<|assistant|>", "<|system|>", "<|end|>", "[EOS]", "[PAD]", "[MASK]")}
    protected = [sp[n] for n in ("[BOS]", "<|user|>", "<|assistant|>", "<|system|>")]
    actor.eval()
    reference.eval()
    groups = []
    for slot, p in enumerate(prompts):
        seeds = [RO.rollout_seed(a.seed, batch_index, slot, g) for g in range(a.group_size)]
        g = RO.generate_group(actor, tok, p, seeds, gen, reward_cfg)
        g["advantages"] = torch.tensor(O.group_advantages(g["rewards"]), dtype=torch.float32)
        groups.append(g)
    for slot, g in enumerate(groups):
        cpu_ids, cpu_canvas = g["ids"], g["canvas"]
        g["attn"] = torch.ones_like(cpu_ids, dtype=torch.bool).to(device)
        g["views"] = []
        tgt, loss_mask = cpu_ids.to(device), g["loss_mask"].to(device)
        for u in range(a.updates_per_rollout):
            gen_view = torch.Generator().manual_seed(hash_seed("rl-view", a.seed, batch_index, u, slot))
            drop = O.prompt_drop_mask(cpu_ids, g["prefix_len"], a.prompt_mask_probability, protected, gen_view)
            view = O.make_scoring_view(cpu_ids, cpu_canvas, drop, torch.ones_like(cpu_ids, dtype=torch.bool), sp["[MASK]"]).to(device)
            O.check_scoring_contract(view, tgt, loss_mask, sp["[MASK]"], sp["[PAD]"])
            with torch.no_grad(), amp():  # BEFORE any parameter changes: these caches are the old / reference policies for every reuse
                old = O.selected_token_logps(actor, view, g["attn"], tgt, loss_mask).detach().clone()
                ref = O.selected_token_logps(reference, view, g["attn"], tgt, loss_mask).detach().clone()
            g["views"].append({"view": view, "old": old, "ref": ref})
        g["tgt"], g["loss_mask_d"], g["adv_d"] = tgt, loss_mask, g["advantages"].to(device)
    return groups


def optimizer_update(actor, opt, groups, view_index: int, a, amp, lr: float, replay=None) -> dict:
    """One optimizer step on the effective batch: microbatch gradients accumulate to the global token mean."""
    for pg in opt.param_groups:
        pg["lr"] = lr
    total_tokens = sum(int(g["loss_mask_d"].sum()) for g in groups)
    opt.zero_grad(set_to_none=True)
    acc = {"tokens": 0, "dev": 0.0, "clipped": 0, "kl": 0.0, "policy": 0.0, "loss": 0.0, "ratio_max": 0.0, "ratio_min": float("inf")}
    actor.eval()  # no stochastic layers; gradients are still on
    for g in groups:
        v = g["views"][view_index]
        for s in range(0, g["ids"].shape[0], a.microbatch):
            sl = slice(s, s + a.microbatch)
            with amp():
                new = O.selected_token_logps(actor, v["view"][sl], g["attn"][sl], g["tgt"][sl], g["loss_mask_d"][sl])
            terms = O.diffu_grpo_terms(new, v["old"][sl], v["ref"][sl], g["loss_mask_d"][sl], g["adv_d"][sl], a.clip_epsilon, a.beta)
            weighted = O.token_weighted_loss(terms, total_tokens)
            weighted.backward()
            r = terms["ratio"].detach()
            acc["tokens"] += r.numel()
            acc["dev"] += float((r - 1).abs().sum())
            acc["clipped"] += int(terms["clipped"].sum())
            acc["kl"] += float(terms["kl_proxy"].detach().sum())
            acc["policy"] += float(terms["policy"].detach().sum())
            acc["loss"] += float(weighted.detach())
            acc["ratio_max"] = max(acc["ratio_max"], float(r.max()))
            acc["ratio_min"] = min(acc["ratio_min"], float(r.min()))
    replay_loss = None
    if replay is not None and a.lambda_sft > 0:
        loss_sft = replay()
        (a.lambda_sft * loss_sft).backward()
        replay_loss = float(loss_sft.detach())
    gn = float(torch.nn.utils.clip_grad_norm_([p for p in actor.parameters() if p.requires_grad], a.clip))
    if not math.isfinite(gn):
        raise FloatingPointError(f"non-finite gradient norm ({gn}): stopping before the optimizer step")
    opt.step()
    n = max(acc["tokens"], 1)
    return {"loss": acc["loss"], "grad_norm": gn, "ratio_dev_mean": acc["dev"] / n, "ratio_max": acc["ratio_max"], "ratio_min": acc["ratio_min"],
            "clip_fraction": acc["clipped"] / n, "kl_proxy_mean": acc["kl"] / n, "policy_mean": acc["policy"] / n, "tokens": total_tokens,
            "lr": lr, "sft_replay_loss": replay_loss}


def batch_metrics(groups: list[dict]) -> dict:
    rows = [r for g in groups for r in g["rows"]]
    equal = [len({round(x, 9) for x in g["rewards"]}) == 1 for g in groups]
    advs = [abs(x) for g in groups for x in g["advantages"].tolist()]
    div = [distinct_n([[int(t) for t in g["ids"][k, g["prefix_len"]:g["prefix_len"] + r["story_tokens"]]] for k, r in enumerate(g["rows"])], 2) for g in groups]
    mean = lambda xs: float(sum(xs) / len(xs)) if xs else 0.0  # noqa: E731
    return {"reward_mean": mean([r["reward"] for r in rows]), "coverage_mean": mean([r["coverage"] for r in rows]),
            "all_constraints_rate": mean([float(r["all_constraints"]) for r in rows]), "finished_rate": mean([float(r["finished"]) for r in rows]),
            "empty_rate": mean([float(r["empty"]) for r in rows]), "repeat4_mean": mean([r["repeat4"] for r in rows]),
            "story_tokens_mean": mean([r["story_tokens"] for r in rows]), "equal_group_share": mean([float(e) for e in equal]),
            "adv_abs_mean": mean(advs), "distinct2_in_group": mean(div), "forward_calls": sum(g["forward_calls"] for g in groups),
            "responses": len(rows)}


# ------------------------------------------------------------------ evaluation + selection
def run_eval(actor, tok, val_prompts, gen, reward_cfg, a, device, amp, pretrain_cache, packing: str = "story") -> dict:
    samples = EV.evaluate_policy(actor, tok, val_prompts, gen, reward_cfg, a.eval_seed)
    s = EV.summarize(samples)
    entry = {"reward": s["reward"], "coverage": s["coverage"], "all_constraints_rate": s["all_constraints_rate"], "all_words_rate": s["all_words_rate"],
             "finished_rate": s["finished_rate"], "empty_rate": s["empty_rate"], "repeat4": s["repeat4"], "story_tokens_median": s["story_tokens"]["median"],
             "distinct_2": s["distinct_2"], "token_repetition_rate": s["token_repetition_rate"], "n": s["n"]}
    ub = EV.uncond_bound(export_model(actor), actor.config, pretrain_cache, device, amp, packing=packing)
    if ub is not None:
        entry["uncond"] = ub
    return entry


def plot_curves(history: list, path: Path) -> bool:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    tr = [h for h in history if h.get("kind") == "train"]
    ev = [h for h in history if h.get("kind") == "eval"]
    fig, ax = plt.subplots(2, 3, figsize=(14, 7))
    ax = ax.ravel()
    if tr:
        x = [h["update"] for h in tr]
        ax[0].plot(x, [h["reward_mean"] for h in tr], alpha=0.5, label="train rollouts")
    if ev:
        ax[0].plot([h["update"] for h in ev], [h["reward"] for h in ev], "o-", label="held-out (rl_val)")
        ax[1].plot([h["update"] for h in ev], [h["coverage"] for h in ev], "o-", label="coverage")
        ax[1].plot([h["update"] for h in ev], [h["all_constraints_rate"] for h in ev], "s--", label="all-constraints rate")
        ax[2].plot([h["update"] for h in ev], [h["repeat4"] for h in ev], "o-", label="4-gram repeat")
        ax[2].plot([h["update"] for h in ev], [h["finished_rate"] for h in ev], "s--", label="finished rate")
    if tr:
        ax[3].plot(x, [h["kl_proxy_mean"] for h in tr], label="KL proxy")
        ax[3].plot(x, [h["clip_fraction"] for h in tr], label="clip fraction")
        ax[4].plot(x, [h["grad_norm"] for h in tr], label="grad norm")
        ax[5].plot(x, [h["equal_group_share"] for h in tr], label="all-equal groups")
        ax[5].plot(x, [h["ratio_dev_mean"] for h in tr], label="mean |ratio-1|")
    for axis, title in zip(ax, ("reward", "constraint success", "quality guards", "drift diagnostics", "gradient norm", "signal")):
        axis.set_title(title)
        axis.set_xlabel("optimizer update")
        axis.grid(alpha=0.3)
        axis.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)
    return True


def write_live(out: Path, history: list) -> None:
    tmp = out / "history.json.tmp"
    tmp.write_text(json.dumps(history, indent=1) + "\n")
    os.replace(tmp, out / "history.json")
    plot_curves(history, out / "training_curves.png")


# ------------------------------------------------------------------ the run
def run_rl(a, out: Path) -> dict:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    device = pick_device(a.device)
    amp, precision = make_amp(device, a.precision)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    init = Path(a.init_from).expanduser().resolve()
    ref_dir = Path(a.reference_from).expanduser().resolve() if a.reference_from else init

    # actor + frozen reference: both loaded on CPU; LoRA adapters (if any) attach to the actor only AFTER the reference is fixed
    actor, tok, init_id = C.load_policy(init, "cpu", a.tokenizer_dir)
    reference, tok_ref, ref_id = C.load_policy(ref_dir, "cpu", a.tokenizer_dir)
    if init_id["tokenizer_sha256"] != ref_id["tokenizer_sha256"] or init_id["config"] != ref_id["config"]:
        raise RLError("the reference and the actor differ in tokenizer or architecture")
    cfg = actor.config
    if a.schedule == "auto":
        a.schedule = init_id["schedule"]
    if a.capacity + 1 >= cfg.seq_len:
        raise RLError(f"--capacity {a.capacity} leaves no room for a prompt in the model window {cfg.seq_len}")
    if not a.steps:
        a.steps = RO.steps_for(a.capacity, a.block_length)
    sft_layout, base_packing = S.sft_layout(init), S.base_packing(init)
    if sft_layout != "row":
        print(f"WARNING: the SFT checkpoint was trained on the {sft_layout or 'unknown'!r} SFT layout, not 'row': it learned to end its "
              "story at the edge of the visible data, so RL inherits that habit (re-train SFT with --layout row first)", flush=True)
    if base_packing != "stream":
        print(f"note: the base model behind it was pre-trained on {base_packing!r} blocks (the length leak); 'stream' fixes it", flush=True)
    reference.requires_grad_(False)
    reference.eval()
    n_trainable = None
    if a.lora_r:
        n_trainable = L.apply_lora(actor, a.lora_r, a.lora_alpha, 0.0)  # zero adapter dropout: deterministic old/current scoring
    if not a.lora_r:
        actor.requires_grad_(True)
    actor.to(device)
    reference.to(device)
    actor.eval()

    manifest = RD.load_manifest(a.data)
    if manifest["tokenizer_sha256"] != init_id["tokenizer_sha256"]:
        raise RLError("the prompt manifest was built with a different tokenizer than the checkpoint's")
    if manifest["capacity"] != a.capacity or manifest["seq_len"] > cfg.seq_len:
        print(f"note: manifest built for capacity {manifest['capacity']} / window {manifest['seq_len']}; this run uses capacity {a.capacity}, window {cfg.seq_len}", flush=True)
    train_prompts = RD.load_prompts(a.data, "rl_train")
    val_prompts = RD.load_prompts(a.data, "rl_val")[: a.eval_prompts]
    too_long = [p["prompt_id"] for p in train_prompts + val_prompts if p["prefix_len"] + a.capacity > cfg.seq_len]
    if too_long:
        raise RLError(f"{len(too_long)} prompts do not fit capacity {a.capacity} in the window (e.g. {too_long[0]}): rebuild the manifest with `prep --capacity`")

    reward_cfg = RewardConfig(a.repeat_coef, a.unfinished_coef)
    gen = RO.GenConfig(a.capacity, a.steps, a.block_length, a.temperature, a.schedule)
    recipe = build_recipe(a, init_id, ref_id, manifest, cfg)
    opt = torch.optim.AdamW(trainable_groups(actor, a.weight_decay), lr=a.lr, betas=(a.beta1, a.beta2))

    replay_stream = None
    if a.lambda_sft > 0:
        if not a.sft_cache:
            raise RLError("--lambda-sft > 0 needs --sft-cache (the SFT cache built by fine-tuning/run_ft.py prep)")
        import ft_data as D
        # replay on the SFT layout the checkpoint was trained on, with its tail weight (row) or plain loss (packed)
        replay_layout = "row" if sft_layout == "row" else "packed"
        replay_stream = D.SftStream(D.SftCache(a.sft_cache, "train"), tok, min(512, cfg.seq_len), a.seed, D.DEFAULT_PLAIN_PROB,
                                    layout=replay_layout)
        replay_stream.eos_id = tok.token_to_id("[EOS]")
        replay_stream.tail_weight = (((S._run_info(init) or {}).get("recipe") or {}).get("eos_tail_weight", 0.1)
                                     if replay_layout == "row" else 1.0)

    history: list[dict] = []
    best = None
    updates_done = rollout_batches = 0
    resume_path = out / "resume.pt"
    if a.resume and resume_path.exists():
        ck = torch.load(resume_path, map_location="cpu", weights_only=False)
        diff = sorted(k for k in recipe if ck["recipe"].get(k) != recipe[k] and k != "updates")
        if diff:
            old = {k: ck["recipe"].get(k) for k in ("capacity", "steps") if k in diff}
            hint = (f" (this run was started with {old}: pass " + " ".join(f"--{k} {v}" for k, v in old.items())
                    + "; the defaults changed to 448 slots / 112 steps on 2026-12-05)") if old else ""
            raise RLError(f"Refusing to resume: recipe differs from the checkpoint in {diff}{hint}")
        actor.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        history, best = ck["history"], ck["best"]
        updates_done, rollout_batches = ck["updates_done"], ck["rollout_batches"]
        print(f"resumed at update {updates_done} (rollout batch {rollout_batches})", flush=True)
    elif a.resume:
        print("no resume.pt found: starting from scratch", flush=True)

    tok_stage = stage_tokenizer(C.find_tokenizer_json(init) if a.tokenizer_dir is None else Path(a.tokenizer_dir) / "tokenizer.json", out)
    info = {"task": "rl", "algorithm": ALGORITHM, "recipe": recipe, "init_from": str(init), "reference_from": str(ref_dir),
            "sft_layout": sft_layout, "base_packing": base_packing,
            "reward_version": reward_cfg.version, "manifest_id": manifest["manifest_id"], "device": device, "precision": precision,
            "parameters": actor.num_parameters(), "trainable_parameters": n_trainable or actor.num_parameters(), "torch": torch.__version__,
            "code_revision": code_revision(), "started_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
    write_run_info(out, info)
    print(f"actor: {actor.num_parameters() / 1e6:.2f}M params ({'LoRA r=%d: %d trainable' % (a.lora_r, n_trainable) if a.lora_r else 'full fine-tune'}) | "
          f"device {device} | precision {precision} | schedule {a.schedule} | reward {reward_cfg.version} | manifest {manifest['manifest_id']}", flush=True)

    tol = recipe["tolerances"]
    base_entry = next((h for h in history if h.get("kind") == "eval" and h["update"] == 0), None)
    if base_entry is None:
        t0 = time.time()
        base_entry = {"kind": "eval", "update": 0, "rollout_batch": 0, "base": True, **run_eval(actor, tok, val_prompts, gen, reward_cfg, a, device, amp, a.pretrain_cache, base_packing)}
        history.append(base_entry)
        best = {"update": 0, **{k: v for k, v in base_entry.items() if k in ("reward", "coverage", "all_constraints_rate")}, "is_base": True}
        print(f"update 0 (SFT baseline, {time.time() - t0:.0f}s) | " + " | ".join(f"{k} {v:.3f}" for k, v in base_entry.items()
                                                                              if isinstance(v, float)), flush=True)
    end_target = min(a.updates, a.stop_at) if a.stop_at else a.updates
    mu = a.updates_per_rollout
    totals = {"forward_calls": 0, "generated_tokens": 0}
    t_start = time.time()
    while updates_done < end_target:
        b = rollout_batches
        batch = RD.batch_prompts(train_prompts, a.seed, b, a.prompts_per_batch)
        t1 = time.time()
        groups = collect_batch(actor, reference, tok, batch, a, b, gen, reward_cfg, device, amp)
        t_roll = time.time() - t1
        bm = batch_metrics(groups)
        totals["forward_calls"] += bm["forward_calls"]
        totals["generated_tokens"] += sum(int(g["loss_mask"].sum()) for g in groups)
        before = updates_done
        t2 = time.time()
        for u in range(min(mu, a.updates - updates_done)):
            lr = a.lr * min(1.0, (updates_done + 1) / a.warmup_updates) if a.warmup_updates else a.lr
            replay = None
            if replay_stream is not None:
                replay = (lambda upd=updates_done: _replay_loss(actor, replay_stream, upd, a, cfg, device, amp))
            st = optimizer_update(actor, opt, groups, u, a, amp, lr, replay)
            updates_done += 1
            history.append({"kind": "train", "update": updates_done, "rollout_batch": b, "u_in_batch": u, **bm, **st,
                            "rollout_seconds": t_roll if u == 0 else None, "update_seconds": None})
        rollout_batches += 1
        t_upd = time.time() - t2
        history[-1]["update_seconds"] = t_upd
        last = history[-1]
        print(f"update {updates_done:>4}/{a.updates} | batch {b} | reward {bm['reward_mean']:.3f} cov {bm['coverage_mean']:.3f} all {bm['all_constraints_rate']:.2f} "
              f"fin {bm['finished_rate']:.2f} rep4 {bm['repeat4_mean']:.3f} | eq-groups {bm['equal_group_share']:.2f} |A| {bm['adv_abs_mean']:.3f} | "
              f"ratio dev {last['ratio_dev_mean']:.4f} clip {last['clip_fraction']:.3f} KL~ {last['kl_proxy_mean']:.5f} grad {last['grad_norm']:.2f} | "
              f"{t_roll:.1f}s rollout + {t_upd:.1f}s update", flush=True)
        del groups
        if updates_done // a.eval_every > before // a.eval_every or updates_done == a.updates:
            t3 = time.time()
            ev = {"kind": "eval", "update": updates_done, "rollout_batch": rollout_batches, **run_eval(actor, tok, val_prompts, gen, reward_cfg, a, device, amp, a.pretrain_cache, base_packing)}
            ok = EV.select_best(ev, base_entry, tol)
            improved = ev[a.select_metric] > best[a.select_metric]
            ev["gate_passed"] = bool(ok)
            history.append(ev)
            if ok and improved:
                best = {"update": updates_done, **{k: ev[k] for k in ("reward", "coverage", "all_constraints_rate")}, "is_base": False}
                bi = {**info, "kind": "best", "update": updates_done, "eval": ev}
                save_best(export_model(actor), out, tok_stage, bi)
                write_run_info(out / "best", {**info, "best": best})
                tag = "NEW BEST, saved to best/"
            else:
                tag = f"gate {'passed' if ok else 'FAILED'}, best so far {best[a.select_metric]:.3f} @ update {best['update']}"
            print(f"EVAL update {updates_done} ({time.time() - t3:.0f}s) | " + " | ".join(f"{k} {v:.3f}" for k, v in ev.items() if isinstance(v, float)) + f" | {tag}", flush=True)
            write_live(out, history)
        if (updates_done // a.ckpt_every > before // a.ckpt_every) or updates_done >= end_target:
            atomic_save({"model": actor.state_dict(), "optimizer": opt.state_dict(), "updates_done": updates_done, "rollout_batches": rollout_batches,
                         "history": history, "best": best, "recipe": recipe}, resume_path)
    elapsed = time.time() - t_start
    write_live(out, history)
    if updates_done < a.updates:
        print(f"stopped at update {updates_done} (--stop-at); resume with --resume", flush=True)
        return {"updates": updates_done, "final": False, "history": history}
    final_info = {**info, "finished_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "seconds": round(elapsed, 1), "updates": updates_done,
                  "rollout_batches": rollout_batches, "totals_this_process": totals, "best": best, "baseline_eval": base_entry,
                  "final_eval": next(h for h in reversed(history) if h.get("kind") == "eval")}
    write_run_info(out, final_info)
    final = save_export(actor, out / "final", tok_stage, final_info, history)
    plot_curves(history, final / "training_curves.png")
    shutil.rmtree(tok_stage, ignore_errors=True)
    print(f"Done. Wrote {final}" + ("" if (out / "best").exists() else " (no checkpoint passed the selection gate with a better held-out metric: best/ not written)"), flush=True)
    return {"updates": updates_done, "final": True, "history": history, "info": final_info, "final_dir": final}


def _replay_loss(actor, stream, update: int, a, cfg, device, amp):
    """Supervised diffusion loss on trusted SFT examples (prompt protected), its own normalisation, deterministic per update."""
    from dlm.train import make_batch

    ids, protect = make_batch(stream, list(range(update * a.replay_batch, (update + 1) * a.replay_batch)), device)
    g = torch.Generator().manual_seed(hash_seed("rl-replay", a.seed, update))
    eos_id, tail = getattr(stream, "eos_id", None), getattr(stream, "tail_weight", 1.0)
    with amp():
        if eos_id is None or tail == 1.0:  # packed layout: the plain diffusion loss (== ft_train.sft_loss at weight 1)
            return df.diffusion_loss(actor, ids, protect, cfg.mask_id, cfg.pad_id, a.schedule, g)
        from ft_train import sft_loss
        return sft_loss(actor, ids, protect, cfg, a.schedule, g, eos_id, tail, row_weighted=True)


def default_out(name: str = "rl_words_v1") -> Path:
    return RL_DIR / "checkpoints" / name


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="diffu-GRPO fine-tuning of the SFT DLM (python rl-training/run_rl.py train ...).")
    p.add_argument("--init-from", required=True, help="SFT checkpoint folder (final/, best/ or a Hub snapshot) = actor start")
    p.add_argument("--reference-from", default=None, help="frozen reference (default: the same SFT checkpoint)")
    p.add_argument("--data", type=Path, default=RL_DIR / "data", help="prompt manifest folder from `prep`")
    p.add_argument("--out", type=Path, default=None, help="run folder (default: rl-training/checkpoints/rl_words_v1)")
    p.add_argument("--tokenizer-dir", type=Path, default=None, help="default: the checkpoint's own tokenizer")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--updates", type=int, default=50, help="total optimizer updates")
    p.add_argument("--stop-at", type=int, default=None, help="stop (resumably) after this many updates")
    p.add_argument("--prompts-per-batch", type=int, default=2, help="unique prompts per fresh rollout batch")
    p.add_argument("--group-size", type=int, default=4, help="responses per prompt (G)")
    p.add_argument("--microbatch", type=int, default=1, help="responses per scoring/backward microbatch")
    p.add_argument("--updates-per-rollout", type=int, default=1, help="mu: optimizer updates per fresh rollout batch")
    p.add_argument("--capacity", type=int, default=RO.DEFAULT_CAPACITY, help="response slots (default 448: well above real story length)")
    p.add_argument("--steps", type=int, default=0, help="total denoising steps per rollout, spread over decoding blocks (0 = 8 per decoding block: 112 at 448 slots)")
    p.add_argument("--block-length", type=int, default=32)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--schedule", choices=("auto", "linear", "cosine"), default="auto", help="auto = the SFT checkpoint's noise schedule")
    p.add_argument("--prompt-mask-probability", type=float, default=0.0)
    p.add_argument("--clip-epsilon", type=float, default=0.2)
    p.add_argument("--beta", type=float, default=0.04)
    p.add_argument("--lambda-sft", type=float, default=0.0, help="weight of the optional SFT replay loss (needs --sft-cache)")
    p.add_argument("--sft-cache", type=Path, default=None)
    p.add_argument("--replay-batch", type=int, default=8, help="SFT blocks per update for the replay loss")
    p.add_argument("--lr", type=float, default=3e-6)
    p.add_argument("--beta1", type=float, default=0.9)
    p.add_argument("--beta2", type=float, default=0.99)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--warmup-updates", type=int, default=0)
    p.add_argument("--lora-r", type=int, default=0, help="0 = full fine-tuning; R > 0 = a fresh RL LoRA adapter on the merged SFT model")
    p.add_argument("--lora-alpha", type=float, default=None)
    p.add_argument("--repeat-coef", type=float, default=RewardConfig.repeat_coef)
    p.add_argument("--unfinished-coef", type=float, default=RewardConfig.unfinished_coef)
    p.add_argument("--eval-every", type=int, default=25, help="evaluate every this many optimizer updates")
    p.add_argument("--eval-prompts", type=int, default=24, help="held-out rl_val prompts per evaluation (single sample each)")
    p.add_argument("--eval-seed", type=int, default=0)
    p.add_argument("--select-metric", choices=("coverage", "all_constraints_rate", "reward"), default="coverage")
    p.add_argument("--max-repeat4-increase", type=float, default=0.05, help="selection gate vs the SFT baseline")
    p.add_argument("--max-finished-drop", type=float, default=0.10)
    p.add_argument("--max-uncond-increase", type=float, default=0.15, help="nats/token; needs --pretrain-cache")
    p.add_argument("--pretrain-cache", type=Path, default=DLM_ROOT / "data" / "tokens", help="pre-training token cache (retention guard); skipped when absent")
    p.add_argument("--ckpt-every", type=int, default=25, help="write resume.pt at the first rollout boundary after this many updates")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto")
    p.add_argument("--precision", choices=("auto", "bf16", "fp32"), default="auto")
    return p


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    if a.updates_per_rollout < 1 or a.group_size < 1 or a.prompts_per_batch < 1 or a.microbatch < 1:
        print("RL FAILED: group size, prompts per batch, microbatch and updates per rollout must be >= 1", file=sys.stderr)
        return 1
    try:
        res = run_rl(a, (a.out or default_out()).expanduser().resolve())
    except (RLError, RD.DataError, C.IdentityError, FileNotFoundError, FloatingPointError) as e:
        print(f"RL FAILED: {e}", file=sys.stderr)
        return 1
    return 0 if res else 1


if __name__ == "__main__":
    raise SystemExit(main())
