"""Publish a fine-tuned (SFT) run to the Hugging Face Hub with an SFT-specific model card.

`dlm.hub` builds the upload folder (safetensors, configs, tokenizer) but its model card describes a PRE-trained model
("trained from scratch on TinyStories ... fine-tuning has not been done"), which would be wrong for an SFT model. This module
reuses `dlm.hub.prepare_folder` read-only, replaces the card with one that says what the SFT run really is, adds the control
evaluation report, and uploads. Private by default. The token comes from HF_TOKEN / a Colab secret (never printed).

    python fine-tuning/run_ft.py publish --run <run dir with final/ and control_eval/> --base bitlabsdb/dlm-tinystories-36m [--dry-run]
"""
from __future__ import annotations

import _path  # noqa: F401

import argparse
import json
import shutil
import tempfile
from pathlib import Path

from dlm import hub as H

DEFAULT_REPO_ID = "bitlabsdb/dlm-tinystories-36m-instruct"
DEFAULT_BASE = "bitlabsdb/dlm-tinystories-36m"
SFT_DATASET = "roneneldan/TinyStoriesInstruct"
TAGS = ["diffusion", "masked-diffusion", "text-diffusion", "language-model", "tinystories", "instruction-tuned", "sft",
        "controllable-generation", "pytorch"]


def _read(path: Path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def render_sft_card(repo_id: str, license: str, base_model: str | None, run_info: dict | None, params: int,
                    control_md: str | None) -> str:
    from huggingface_hub import ModelCardData

    name = repo_id.split("/")[1]
    data = ModelCardData(language="en", license=license, library_name="dlm", pipeline_tag="text-generation", tags=TAGS,
                         datasets=[H.DATASET, SFT_DATASET], base_model=base_model if base_model and "/" in base_model and not base_model.startswith("/") else None)
    r = (run_info or {}).get("recipe", {}) or {}
    steps, bs, lr = r.get("steps"), r.get("batch_size"), r.get("lr")
    method = "full fine-tune" if not r.get("lora_r") else f"LoRA (rank {r['lora_r']})"
    layout = r.get("layout", "packed") if run_info else None
    layout_text = {"row": "one example per row, extra `[EOS]` up to a random visible length (weight "
                          f"{r.get('eos_tail_weight', 'unknown')}), then `[PAD]`",
                   "packed": "whole examples packed into blocks, the rest `[PAD]`"}.get(layout, "unknown")
    flaw = ("- **Known flaw (packed SFT layout):** every training story ended where the visible data ended, so the model tends to end "
            "its story at the edge of whatever window it is given (`max_new_tokens`), not where the story would naturally end.\n"
            if layout == "packed" else "")
    recipe = ("| | |\n|---|---|\n"
              f"| Method | {method}, masked-diffusion loss on the response only, prompt never masked |\n"
              f"| Steps / batch size | {steps if steps is not None else 'unknown'} / {bs if bs is not None else 'unknown'} blocks of {r.get('seq_len', 512)} tokens |\n"
              f"| Peak learning rate | {lr if lr is not None else 'unknown'} (warmup {r.get('warmup', 'unknown')}, cosine decay) |\n"
              f"| Data layout | {layout_text} |\n"
              f"| Training examples | {r.get('train_examples', 'unknown')} |\n"
              f"| Base model | {base_model or 'unknown'} |\n")
    final = (run_info or {}).get("final_val_bound")
    base_eval = (run_info or {}).get("base_eval") or {}
    like = ""
    if final is not None:
        like = (f"Instruction-conditioned validation bound (nats/token, lower is better): SFT {final:.3f}"
                + (f", base model {base_eval['val']:.3f}" if "val" in base_eval else "") + ".\n\n")
    ev = (control_md.strip() if control_md else "No control evaluation report was available when this card was written.")
    body = f"""# {name}

A small **masked diffusion language model** ({params / 1e6:.1f}M parameters), **instruction-tuned** for *controllable story
generation*: it writes a short story that should use required words, features (for example dialogue), a summary or a given
sentence. It is the SFT version of [{base_model or 'the base model'}](https://huggingface.co/{base_model or ''}), which was pre-trained
from scratch on [TinyStories]({'https://huggingface.co/datasets/' + H.DATASET}). It writes by starting from a fully masked response and
filling in tokens over several denoising steps (the approach of [LLaDA](https://arxiv.org/abs/2502.09992)). A research and
learning model, built with [this code](https://github.com/bitlabsdevteam/Diffusion-Language-Model).

## Intended uses and limitations

- **Good for:** experiments with controllable text diffusion, and short children's-story style text conditioned on
  `Words`, `Features`, `Summary` and `Random sentence` fields.
- **Not suitable for:** general chat or question answering (the vocabulary and knowledge are TinyStories-only), factual tasks, other
  languages, or anything safety-critical. Instructions outside the four field types are not expected to work.
- Adherence to BadEnding / MoralValue / Twist features was **not measured** (it needs a judge model).
{flaw}

## Training data

SFT used [{SFT_DATASET}](https://huggingface.co/datasets/{SFT_DATASET}) (each story is preceded by an instruction made from a random
subset of Words / Features / Summary / Random sentence; trailing extra fields after the story were stripped). The base model
was pre-trained on TinyStories (GPT-3.5/4 generated, CDLA-Sharing-1.0). Check the dataset licences before reuse.

## Training procedure

{recipe}
Prompt format: `<|user|>\\nWrite a short story.\\nWords: a, b\\nFeatures: Dialogue\\n<|assistant|>\\n` followed by the story and `<|end|>`.

## Evaluation

{like}{ev}

## How to use

This is **not** a `transformers` model (`AutoModel` cannot load it). With a clone of the code repository:

```bash
git clone https://github.com/bitlabsdevteam/Diffusion-Language-Model.git && cd Diffusion-Language-Model
python -c "from huggingface_hub import snapshot_download; print(snapshot_download('{repo_id}'))"   # prints the local folder
python fine-tuning/run_ft.py generate --ckpt <that folder> --words cat,ball,happy --features Dialogue --n 3
python fine-tuning/run_ft.py generate --ckpt <that folder> --sentence "The dog was very brave." --n 2
```

(A private repo needs a Hugging Face token with read access.)
"""
    return f"---\n{data.to_yaml()}\n---\n\n{body}"


def prepare_sft_folder(run_dir, out_dir, repo_id: str, base_model: str | None, license: str = "apache-2.0") -> dict:
    run_dir = Path(run_dir)
    info = H.prepare_folder(run_dir, out_dir, repo_id, license)  # weights, configs, tokenizer, curves (read-only reuse)
    out = Path(info["out"])
    ctl = run_dir / "control_eval"
    for f in ("control_report.md", "control_samples.md"):
        if (ctl / f).is_file():
            (out / "eval").mkdir(exist_ok=True)
            shutil.copy2(ctl / f, out / "eval" / f)
    run_info = _read(run_dir / "final" / "run_info.json")
    cfg = _read(run_dir / "final" / "config.json") or {}
    params = (run_info or {}).get("parameters") or 0
    md = (ctl / "control_report.md").read_text() if (ctl / "control_report.md").is_file() else None
    (out / "README.md").write_text(render_sft_card(repo_id, license, base_model, run_info, params, md))
    from huggingface_hub import ModelCard

    parsed = ModelCard.load(out / "README.md")
    if parsed.data.license != license or parsed.data.pipeline_tag != "text-generation":
        raise H.HubError("model card metadata did not round-trip")
    files = sorted((str(p.relative_to(out)), p.stat().st_size) for p in out.rglob("*") if p.is_file() and p.name != H.MARKER)
    return {"out": str(out), "files": files}


def publish_sft(run_dir, repo_id: str = DEFAULT_REPO_ID, base_model: str | None = DEFAULT_BASE, private: bool = True,
                license: str = "apache-2.0", token: str | None = None, out_dir=None, dry_run: bool = False,
                api_factory=None, log=print) -> dict:
    if not H.REPO_ID_RE.match(repo_id or ""):
        raise H.HubError(f"repo id {repo_id!r} must look like 'username/model-name'")
    out_dir = out_dir or tempfile.mkdtemp(prefix="hf_sft_upload_")
    info = prepare_sft_folder(run_dir, out_dir, repo_id, base_model, license)
    log(f"Prepared {info['out']}: {len(info['files'])} files, {sum(s for _, s in info['files']) / 1e6:.1f} MB")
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
                          commit_message="Upload instruction-tuned masked diffusion language model (SFT)")
    except Exception as e:
        raise H.HubError(f"upload to {repo_id} failed ({type(e).__name__}: {str(e)[:200]})") from e
    url = f"https://huggingface.co/{repo_id}"
    log(f"Uploaded: {url} ({'private' if private else 'PUBLIC'})")
    return {**info, "uploaded": True, "url": url, "private": private}


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(description="Publish a fine-tuned run to the Hugging Face Hub (private by default).")
    p.add_argument("--run", type=Path, required=True, help="run folder containing final/ (and control_eval/)")
    p.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    p.add_argument("--base", default=DEFAULT_BASE, help="Hub id of the pre-trained model this was fine-tuned from (for the card)")
    p.add_argument("--public", action="store_true")
    p.add_argument("--license", default="apache-2.0")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--dry-run", action="store_true", help="build and check the folder only: no token, no network")
    a = p.parse_args(argv)
    try:
        publish_sft(a.run, a.repo_id, a.base, private=not a.public, license=a.license, out_dir=a.out, dry_run=a.dry_run)
    except H.HubError as e:
        print(f"error: {e}")
        return 2
    return 0
