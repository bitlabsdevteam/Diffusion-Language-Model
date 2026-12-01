"""Shared loading + identity checks for the RL scripts (RL_training.md Step 1).

`load_policy(ckpt)` loads the model and ITS OWN saved tokenizer (never a retrained one), asserts the special-token ids agree with
the model config, and records the identity (file hashes, config, schedule) that goes into every run manifest.
"""
from __future__ import annotations

import _rlpath  # noqa: F401

import hashlib
import json
from pathlib import Path

import ft_sample as S
from dlm.model import load_model
from dlm.sample import specials


class IdentityError(RuntimeError):
    pass


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                return h.hexdigest()
            h.update(b)


def find_tokenizer_json(ckpt: Path) -> Path | None:
    for f in (ckpt / "tokenizer" / "tokenizer.json", ckpt / "tokenizer.json"):
        if f.is_file():
            return f
    return None


def find_weights(ckpt: Path) -> Path:
    for name in ("model.pt", "model.safetensors"):
        if (ckpt / name).is_file():
            return ckpt / name
    raise FileNotFoundError(f"{ckpt} has neither model.pt nor model.safetensors")


def load_tokenizer(ckpt: Path, tokenizer_dir: Path | None = None):
    from tokenizers import Tokenizer

    tj = (Path(tokenizer_dir) / "tokenizer.json") if tokenizer_dir else find_tokenizer_json(Path(ckpt))
    if tj is None or not tj.is_file():
        raise FileNotFoundError(f"no tokenizer.json in {ckpt} (pass --tokenizer-dir)")
    return Tokenizer.from_file(str(tj)), tj


def check_token_contract(tok, cfg) -> dict:
    """The tokenizer's special ids must match the model config; returns them."""
    sp = specials(tok)
    if sp["[MASK]"] != cfg.mask_id or sp["[PAD]"] != cfg.pad_id:
        raise IdentityError(f"tokenizer [MASK]/[PAD] = {sp['[MASK]']}/{sp['[PAD]']} but the model config says {cfg.mask_id}/{cfg.pad_id}")
    if tok.get_vocab_size() != cfg.vocab_size:
        raise IdentityError(f"tokenizer vocab {tok.get_vocab_size()} != model vocab {cfg.vocab_size}")
    return sp


def load_policy(ckpt, device: str = "cpu", tokenizer_dir: Path | None = None):
    """(model, tokenizer, identity dict). `ckpt` = a final/best folder or a Hub snapshot folder."""
    ckpt = Path(ckpt).expanduser().resolve()
    model = load_model(ckpt, device)
    tok, tj = load_tokenizer(ckpt, tokenizer_dir)
    check_token_contract(tok, model.config)
    if model.lm_head.weight is not model.tok_emb.weight:
        raise IdentityError("embedding and head are not tied")
    identity = {"checkpoint": str(ckpt), "weights_sha256": sha256_file(find_weights(ckpt)), "tokenizer_sha256": sha256_file(tj),
                "config": model.config.to_dict(), "schedule": S.infer_schedule(ckpt), "parameters": model.num_parameters()}
    return model, tok, identity


def read_json(path: Path):
    return json.loads(Path(path).read_text())
