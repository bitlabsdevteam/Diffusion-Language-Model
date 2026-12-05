"""Publish an RL fine-tuned run to the Hugging Face Hub with an RL-specific model card.

`dlm.hub` builds the upload folder (safetensors, configs, tokenizer) from <run>/final, but its card describes a PRE-trained model, which
would be wrong here. Same approach as fine-tuning/ft_publish.py: reuse `dlm.hub.prepare_folder` read-only, replace the card with one that says
what the RL run really is, attach the SFT-vs-RL comparison report, and upload. Private by default. The token comes from HF_TOKEN / a Colab
secret / the cached login and is never printed.

WHICH checkpoint is uploaded: `ckpt="auto"` = best/ (selected on held-out rl_val behind the quality/retention gate) when it exists, else final/.
Nothing is uploaded without a token, and --dry-run builds and checks the folder with no token and no network.

    python rl-training/run_rl.py publish --run <run dir> --repo-id bitlabsdb/dlm-tinystories-36m-rl --base bitlabsdb/dlm-tinystories-36m-instruct [--dry-run]
"""
from __future__ import annotations

import _rlpath  # noqa: F401

import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path

from dlm import hub as H

DEFAULT_REPO_ID = "bitlabsdb/dlm-tinystories-36m-rl"
DEFAULT_BASE = "bitlabsdb/dlm-tinystories-36m-instruct"
SFT_DATASET = "roneneldan/TinyStoriesInstruct"
TAGS = ["diffusion", "masked-diffusion", "text-diffusion", "language-model", "tinystories", "reinforcement-learning", "grpo", "rl",
        "controllable-generation", "pytorch"]
EVAL_DIRNAME = "eval_rl_test"


def _read(path: Path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def resolve_ckpt(run_dir, ckpt: str = "auto") -> tuple[Path, str]:
    """(folder, label) of the checkpoint to publish: best/ if it exists (auto), else final/; or an explicit best/final/path."""
    run_dir = Path(run_dir)
    if ckpt in ("auto", "best", "final"):
        best, final = run_dir / "best", run_dir / "final"
        if ckpt == "best" or (ckpt == "auto" and (best / "model.pt").is_file()):
            if not (best / "model.pt").is_file():
                raise H.HubError(f"{best} does not exist: no checkpoint passed the selection gate with a better held-out metric (use ckpt='final')")
            return best, "best"
        if not (final / "model.pt").is_file():
            raise H.HubError(f"{final} does not exist: the run is not finished (no final/ folder)")
        return final, "final"
    p = Path(ckpt)
    if not (p / "model.pt").is_file():
        raise H.HubError(f"{p} has no model.pt")
    return p, "path"


def _compat_run_info(real: dict | None) -> dict:
    """dlm.hub.prepare_folder renders a PRE-training card first (that card is replaced afterwards) and reads pre-training recipe keys from
    run_info.json. This stand-in supplies them (placeholders, never published) and keeps recipe.schedule, which generation_config.json uses."""
    r = dict((real or {}).get("recipe") or {})
    for k, v in (("steps", r.get("updates", 0)), ("batch_size", 0), ("seq_len", (r.get("model") or {}).get("seq_len", 512)), ("lr", 0.0),
                 ("beta1", 0.9), ("beta2", 0.99), ("weight_decay", 0.0), ("clip", 1.0), ("warmup", 0), ("min_lr_ratio", 1.0), ("seed", 0)):
        r.setdefault(k, v)
    r["schedule"] = r.get("schedule") if r.get("schedule") in ("linear", "cosine") else "linear"
    return {"recipe": r}


def _stage(run_dir: Path, folder: Path, stage: Path) -> dict | None:
    """A run-shaped folder (<stage>/final/...) around the chosen checkpoint, so dlm.hub.prepare_folder can read it unchanged.
    Returns the REAL run_info.json (the staged copy is a pre-training-shaped stand-in; see _compat_run_info)."""
    fin = stage / "final"
    fin.mkdir(parents=True)
    for f in folder.iterdir():
        if f.name in ("best.json",) or f.name.startswith("."):
            continue
        dst = fin / f.name
        if f.is_dir():
            shutil.copytree(f, dst)
        elif f.name == "model.pt":
            try:
                os.symlink(f.resolve(), dst)  # no 144 MB copy
            except OSError:
                shutil.copy2(f, dst)
        else:
            shutil.copy2(f, dst)
    if not (fin / "run_info.json").is_file() and (run_dir / "run_info.json").is_file():
        shutil.copy2(run_dir / "run_info.json", fin / "run_info.json")
    real = _read(fin / "run_info.json")
    (fin / "run_info.json").write_text(json.dumps(_compat_run_info(real)))
    for name in ("training_curves.png", "history.json"):
        for src in (folder / name, run_dir / "final" / name, run_dir / name):
            if src.is_file():
                shutil.copy2(src, (fin if name == "history.json" else stage) / name)
                break
    return real


def report_match(ev_dir: Path, model_pt: Path) -> tuple[str, dict | None]:
    """Does the comparison report in `ev_dir` describe the weights about to be uploaded? Returns (status, report.json):
    absent (no report), unverifiable (no usable report.json with the RL weights hash), stale (it was made for other weights), matched.
    Only a matched report is embedded: a stale one (for example after UPDATES was raised and best/ replaced) would put wrong numbers on the card."""
    rep = _read(ev_dir / "report.json")
    if not (ev_dir / "report.md").is_file():
        return "absent", None
    sha = ((rep or {}).get("rl") or {}).get("weights_sha256")
    if not sha:
        return "unverifiable", None
    from rl_common import sha256_file

    return ("matched", rep) if sha == sha256_file(Path(model_pt)) else ("stale", rep)


def render_rl_card(repo_id: str, license: str, base_model: str | None, run_info: dict | None, params: int, label: str,
                   eval_md: str | None, report: dict | None = None) -> str:
    from huggingface_hub import ModelCardData

    name = repo_id.split("/")[1]
    hub_base = base_model if base_model and "/" in base_model and not base_model.startswith("/") else None
    data = ModelCardData(language="en", license=license, library_name="dlm", pipeline_tag="text-generation", tags=TAGS,
                         datasets=[H.DATASET, SFT_DATASET], base_model=hub_base)
    ri = run_info or {}
    r = ri.get("recipe") or {}
    rw = r.get("reward") or {}
    best = ri.get("best") or {}
    base_ev, final_ev = ri.get("baseline_eval") or {}, ri.get("final_eval") or {}
    if label == "best" and best.get("update") is not None:
        which = f"`best/` of the run: the evaluation at optimizer update {best['update']} of {r.get('updates', 'unknown')} that had the highest held-out {r.get('select_metric', 'coverage')} among those passing the quality/retention gate"
    elif label == "final":
        which = f"`final/` of the run (after all {r.get('updates', 'unknown')} optimizer updates); no earlier evaluation passed the selection gate with a better held-out metric"
    else:
        which = "a checkpoint chosen by the publisher"
    held = ""
    if base_ev.get("coverage") is not None and (best.get("coverage") is not None or final_ev.get("coverage") is not None):
        got = best.get("coverage") if label == "best" and best.get("coverage") is not None else final_ev.get("coverage")
        held = (f"During training (held-out `rl_val` prompts, a few dozen, one sample each: noisy) mean required-word coverage went from "
                f"{base_ev['coverage']:.3f} (the SFT model) to {got:.3f}. These numbers chose the checkpoint, so they are optimistic; "
                "the comparison below uses separate test prompts.\n\n")
    ev = eval_md.strip() if eval_md else ("No matched SFT-vs-RL comparison report was available when this card was written, so no improvement is claimed.")
    med = (((report or {}).get("summary") or {}).get("rl") or {}).get("story_tokens", {}).get("median")
    length_line = (f"- In the matched evaluation the median story was {med} tokens at a {r.get('capacity', 'unknown')}-slot capacity; this RL run does not control story length or termination, "
                   "so check that before reading anything into length or finished rate.\n" if med is not None else
                   "- This RL run does not control story length or termination (the sampler fills a fixed response window).\n")
    if (run_info or {}).get("sft_layout") == "row" and (run_info or {}).get("base_packing") == "stream":
        length_line += "- Base pre-trained on stream blocks and SFT on the row layout (the length-leak fix of 2026-12-05).\n"
    else:
        length_line += ("- **Known flaw:** the SFT model (or its base) was trained on a layout where every story ended at the edge of the visible "
                        "data, so stories tend to end at the edge of the response window rather than where the story would end.\n")
    caveat = ("\nIf the paired interval in the table includes zero, the improvement is **not established**; do not read the mean difference as a result.\n"
              if eval_md else "")
    recipe = ("| | |\n|---|---|\n"
              f"| Algorithm | {ri.get('algorithm', 'diffu-grpo-surrogate')} (d1-style clipped surrogate, reward minus the group mean, no critic) |\n"
              f"| Optimizer updates | {r.get('updates', 'unknown')} (learning rate {r.get('lr', 'unknown')}, {'full fine-tune' if not r.get('lora_r') else 'LoRA rank %s' % r['lora_r']}) |\n"
              f"| Rollouts | {r.get('prompts_per_batch', 'unknown')} prompts x {r.get('group_size', 'unknown')} responses per update, "
              f"{r.get('capacity', 'unknown')} response slots, {r.get('steps', 'unknown')} denoising steps, temperature {r.get('temperature', 'unknown')} |\n"
              f"| Clip / KL weight | {r.get('clip_epsilon', 'unknown')} / {r.get('beta', 'unknown')} (sampled-KL proxy to the frozen SFT model) |\n"
              f"| Reward | `{rw.get('version', 'unknown')}`: required-word coverage minus {rw.get('repeat_coef', 'unknown')} x 4-gram repetition minus {rw.get('unfinished_coef', 'unknown')} if unfinished. A plain Python function; no reward model |\n"
              f"| Start | {base_model or 'unknown'} (also the frozen reference) |\n"
              f"| Seed | {r.get('seed', 'unknown')} |\n")
    body = f"""# {name}

A small **masked diffusion language model** ({params / 1e6:.1f}M parameters) that was **fine-tuned with reinforcement learning** to follow
required-word instructions more reliably. It starts from [{base_model or 'the SFT model'}](https://huggingface.co/{base_model or ''}) (itself SFT of a
TinyStories pre-trained model) and is trained with a d1-style *diffu-GRPO surrogate*: it writes several stories per prompt, a Python checker
scores how many requested words each story contains, and the model is updated toward the better-than-average stories. It writes by starting
from a fully masked response and filling in tokens over several denoising steps (the approach of [LLaDA](https://arxiv.org/abs/2502.09992)).
A research and learning model, built with [this code](https://github.com/bitlabsdevteam/Diffusion-Language-Model) (folder `rl-training/`).

## What this checkpoint is

{which[0].upper() + which[1:]}.

## Intended uses and limitations

- **Good for:** experiments with RL on a text-diffusion model, and short children's-story style text conditioned on a `Words:` list.
- **Not suitable for:** general chat or question answering (TinyStories-only vocabulary and knowledge), factual tasks, other languages, or anything safety-critical.
- **The reward measures word coverage, not coherence.** The automatic metrics below are proxies; generated stories can still be repetitive or fragmentary. Read the samples.
{length_line}- Only required-word prompts were used for RL. Sentence, summary and feature instructions were not optimised, and their behaviour was not re-measured.

## Training data

RL used **prompts only** (no reference stories): `Words:` lists parsed from [{SFT_DATASET}](https://huggingface.co/datasets/{SFT_DATASET}); training prompts from its
train file, held-out selection/test prompts from its valid file, split by source record. The base model was pre-trained on TinyStories (GPT-3.5/4 generated,
CDLA-Sharing-1.0) and SFT used TinyStoriesInstruct. Check the dataset licences before reuse.

## Training procedure

{recipe}
Prompt format: `<|user|>\\nWrite a short story.\\nWords: a, b, c\\n<|assistant|>\\n` followed by the story and `<|end|>`.

## Evaluation

{held}{ev}
{caveat}
## How to use

This is **not** a `transformers` model (`AutoModel` cannot load it). With a clone of the code repository:

```bash
git clone https://github.com/bitlabsdevteam/Diffusion-Language-Model.git && cd Diffusion-Language-Model
python -c "from huggingface_hub import snapshot_download; print(snapshot_download('{repo_id}'))"   # prints the local folder
python fine-tuning/run_ft.py generate --ckpt <that folder> --words cat,ball,happy --n 3 --max-new-tokens {r.get('capacity', 256)}
```

The reported numbers were measured with {r.get('capacity', 256)} response slots and {r.get('steps', 64)} denoising steps; `run_ft.py generate` decodes one token per step and has no `--steps`
flag, so its samples are not decoded exactly as evaluated (use `generation_config.json` as the reference settings).

(A private repo needs a Hugging Face token with read access.)
"""
    return f"---\n{data.to_yaml()}\n---\n\n{body}"


def prepare_rl_folder(run_dir, out_dir, repo_id: str, base_model: str | None, license: str = "apache-2.0", ckpt: str = "auto",
                      eval_dir=None) -> dict:
    run_dir = Path(run_dir)
    folder, label = resolve_ckpt(run_dir, ckpt)
    with tempfile.TemporaryDirectory(prefix="rl_stage_") as stage:
        stage = Path(stage) / "run"
        run_info = _stage(run_dir, folder, stage)
        info = H.prepare_folder(stage, out_dir, repo_id, license)  # weights, configs, tokenizer, curves (read-only reuse)
        out = Path(info["out"])
    if run_info is not None:
        (out / "run_info.json").write_text(json.dumps(run_info, indent=2) + "\n")  # publish the REAL recipe, not the stand-in
        rr = run_info.get("recipe") or {}
        if rr.get("capacity") and rr.get("steps"):  # sample under the settings RL trained and was evaluated with (not the pre-training defaults)
            gc = json.loads((out / "generation_config.json").read_text())
            gc.update({"max_new_tokens": rr["capacity"], "tokens_per_step": max(1, -(-rr["capacity"] // rr["steps"]))})
            (out / "generation_config.json").write_text(json.dumps(gc, indent=2) + "\n")
    ev_dir = Path(eval_dir) if eval_dir else run_dir / EVAL_DIRNAME
    report_status, report = report_match(ev_dir, folder / "model.pt")
    md = None
    if report_status == "matched":
        for f in ("report.md", "samples.jsonl"):
            if (ev_dir / f).is_file():
                (out / "eval").mkdir(exist_ok=True)
                shutil.copy2(ev_dir / f, out / "eval" / f)
        md = (ev_dir / "report.md").read_text() if (ev_dir / "report.md").is_file() else None
    params = (run_info or {}).get("parameters") or 0
    (out / "README.md").write_text(render_rl_card(repo_id, license, base_model, run_info, params, label, md, report if md else None))
    from huggingface_hub import ModelCard

    parsed = ModelCard.load(out / "README.md")
    if parsed.data.license != license or parsed.data.pipeline_tag != "text-generation":
        raise H.HubError("model card metadata did not round-trip")
    files = sorted((str(p.relative_to(out)), p.stat().st_size) for p in out.rglob("*") if p.is_file() and p.name != H.MARKER)
    return {"out": str(out), "files": files, "checkpoint": label, "source": str(folder), "has_eval_report": md is not None,
            "report_status": report_status}


def publish_rl(run_dir, repo_id: str = DEFAULT_REPO_ID, base_model: str | None = DEFAULT_BASE, private: bool = True,
               license: str = "apache-2.0", token: str | None = None, ckpt: str = "auto", eval_dir=None, out_dir=None,
               dry_run: bool = False, api_factory=None, log=print) -> dict:
    if not H.REPO_ID_RE.match(repo_id or ""):
        raise H.HubError(f"repo id {repo_id!r} must look like 'username/model-name'")
    if not license:
        raise H.HubError("a license is required for the model card (for example 'apache-2.0' or 'mit')")
    out_dir = out_dir or tempfile.mkdtemp(prefix="hf_rl_upload_")
    info = prepare_rl_folder(run_dir, out_dir, repo_id, base_model, license, ckpt, eval_dir)
    log(f"Prepared {info['out']} from the {info['checkpoint']} checkpoint ({info['source']}): {len(info['files'])} files, "
        f"{sum(s for _, s in info['files']) / 1e6:.1f} MB" + ("" if info["has_eval_report"] else f" | NO usable comparison report ({info['report_status']}): the card claims no improvement"))
    if info["report_status"] in ("stale", "unverifiable"):
        log(f"WARNING: eval report is {info['report_status']} for these weights (re-run the comparison for this checkpoint); it was NOT embedded.")
    for rel, size in info["files"]:
        log(f"  {rel:<28} {size / 1e6:8.2f} MB")
    log(f"Target repo: {repo_id} ({'private' if private else 'PUBLIC'})")
    if dry_run:
        log("Dry run: nothing was uploaded.")
        return {**info, "uploaded": False, "url": None, "private": private}
    token = token or H.get_token()
    if not token:
        raise H.HubError("no Hugging Face token found. In Colab add a secret named HF_TOKEN with WRITE access and turn on "
                         "'Notebook access'; elsewhere set the HF_TOKEN environment variable.")
    api = (api_factory or H._default_api)(token)
    try:
        api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
        api.upload_folder(folder_path=info["out"], repo_id=repo_id, repo_type="model", ignore_patterns=[H.MARKER],
                          commit_message="Upload RL fine-tuned masked diffusion language model (diffu-GRPO)")
    except Exception as e:
        msg = str(e).replace(token, "***")[:200]
        raise H.HubError(f"upload to {repo_id} failed ({type(e).__name__}: {msg})") from e
    url = f"https://huggingface.co/{repo_id}"
    log(f"Uploaded: {url} ({'private' if private else 'PUBLIC'})")
    return {**info, "uploaded": True, "url": url, "private": private}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Publish an RL fine-tuned run to the Hugging Face Hub (private by default).")
    p.add_argument("--run", type=Path, required=True, help="RL run folder (best/ and/or final/, optionally eval_rl_test/)")
    p.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    p.add_argument("--base", default=DEFAULT_BASE, help="Hub id of the SFT model the run started from (for the card)")
    p.add_argument("--ckpt", default="auto", help="auto (best/ if it exists, else final/) | best | final | a folder with model.pt")
    p.add_argument("--eval-dir", type=Path, default=None, help="folder with report.md/samples.jsonl (default: <run>/eval_rl_test)")
    p.add_argument("--public", action="store_true")
    p.add_argument("--license", default="apache-2.0")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--dry-run", action="store_true", help="build and check the folder only: no token, no network")
    return p


def main(argv: list[str]) -> int:
    a = build_parser().parse_args(argv)
    try:
        publish_rl(a.run, a.repo_id, a.base, private=not a.public, license=a.license, ckpt=a.ckpt, eval_dir=a.eval_dir, out_dir=a.out, dry_run=a.dry_run)
    except H.HubError as e:
        print(f"error: {e}")
        return 2
    return 0
