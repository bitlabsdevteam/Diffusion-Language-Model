"""Prompt-only RL data (RL_training.md Step 3): a deterministic manifest of instructions + the requirements the reward checks.

A prompt record (one JSON line):

    {"prompt_id": "valid-00000123-words", "source_record_id": "valid-00000123", "instruction": "Write a short story.\\nWords: cat, ball",
     "requirements": {"w": ["cat", "ball"], "f": [], "s": null, "r": null}, "condition": "words", "split": "rl_val",
     "prefix_len": 21}

The reference Story is NOT stored (RL needs prompts + a checker, not answers). Only the requested constraints are in
`requirements`: a words-only prompt is never rewarded or penalised for the record's unrequested summary/sentence.

Splits (decided here, recorded in manifest.json):
  * rl_train  from the TinyStoriesInstruct TRAIN file (first `scan_train` usable records, then a seeded sample);
  * rl_val / rl_test  from the VALID file, partitioned BY SOURCE RECORD with a seeded hash (so no record is in both), used
    for checkpoint selection and the final comparison. Exposure history: the SFT run selected its best/ checkpoint on these
    valid records (SFT validation bound), and the pre-training stories overlap the TinyStories domain, so "held-out" means
    held out of RL prompts and RL selection, not untouched by every earlier stage. Say so when reporting results.
  * Prompt/requirement combinations are deduplicated across the splits (train wins), so no val/test prompt is identical to a train prompt.
  * A prompt is dropped when its prefix leaves no room for the response capacity in the model window.

Order is a pure function of (seed, batch index): resume needs no data-loader state.
"""
from __future__ import annotations

import _rlpath  # noqa: F401

import datetime as dt
import hashlib
import json
import random
from pathlib import Path

import ft_data as D
import ft_parse as P
import ft_sample as S
from rl_rewards import lexical_words, normalize

CONDITIONS = ("words", "sentence", "words+sentence")
SPLITS = ("rl_train", "rl_val", "rl_test")
MANIFEST = "manifest.json"
MANIFEST_VERSION = 1
MAX_SENTENCE_WORDS = 40


class DataError(RuntimeError):
    pass


def requirements_for(fields: dict, condition: str) -> dict | None:
    """The requested constraints of `condition` from a cleaned record's fields, or None when the record cannot support it."""
    if condition not in CONDITIONS:
        raise ValueError(f"unknown condition {condition!r} ({CONDITIONS})")
    words, seen = [], set()
    for w in fields.get("w") or []:
        key = tuple(lexical_words(w))
        if key and key not in seen:  # drop unusable and duplicate requested words
            seen.add(key)
            words.append(w.strip())
    sent = (fields.get("r") or "").strip() or None
    if sent and (not normalize(sent) or len(sent.split()) > MAX_SENTENCE_WORDS):
        sent = None
    want_w, want_r = "words" in condition, "sentence" in condition
    if (want_w and not words) or (want_r and not sent):
        return None
    return {"w": words if want_w else [], "f": [], "s": None, "r": sent if want_r else None}


def dedupe_key(condition: str, req: dict) -> tuple:
    return (condition, tuple(sorted(" ".join(lexical_words(w)) for w in req["w"])), normalize(req["r"] or ""))


def make_prompt(source_record_id: str, condition: str, req: dict, split: str, tok) -> dict:
    instruction = S.make_instruction(words=req["w"], sentence=req["r"])
    prefix_len = 1 + len(D.encode_prompt(tok, instruction))  # [BOS] + chat header (the sampler adds the [BOS])
    return {"prompt_id": f"{source_record_id}-{condition}", "source_record_id": source_record_id, "instruction": instruction,
            "requirements": req, "condition": condition, "split": split, "prefix_len": prefix_len}


def _candidates(path, source: str, limit: int | None, conditions, tok, capacity: int, seq_len: int):
    """Yield (source_record_id, condition, requirements, prompt record without split) for usable records of a raw file."""
    n = 0
    for rec in P.iter_records(path):
        rid = f"{source}-{n:08d}"
        n += 1
        fields = D.record_fields(rec)
        for cond in conditions:
            req = requirements_for(fields, cond)
            if req is None:
                continue
            p = make_prompt(rid, cond, req, "", tok)
            if p["prefix_len"] + capacity > seq_len:
                continue
            yield rid, cond, req, p
        if limit and n >= limit:
            break


def _file_sha(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                return h.hexdigest()
            h.update(b)


def split_of_valid_record(source_record_id: str, seed: int) -> str:
    """rl_val or rl_test: a seeded hash of the SOURCE record, so all prompts of one record share a split."""
    h = int(hashlib.sha1(f"{seed}:{source_record_id}".encode()).hexdigest()[:8], 16)
    return "rl_val" if h % 2 == 0 else "rl_test"


def build_manifest(out_dir, tokenizer_json, raw_train, raw_valid, n_train: int = 2000, n_val: int = 200, n_test: int = 500,
                   conditions=("words",), seed: int = 0, scan_train: int = 100_000, capacity: int = 256, seq_len: int = 512) -> dict:
    """Write rl_train/rl_val/rl_test .jsonl + manifest.json into `out_dir`. Returns the manifest dict."""
    from tokenizers import Tokenizer

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(tokenizer_json))
    conditions = tuple(conditions)
    rng = random.Random(f"rl-manifest-{seed}")
    taken: set = set()
    stats = {"duplicates_dropped": 0}

    train_pool = [(rid, c, req, p) for rid, c, req, p in _candidates(raw_train, "train", scan_train, conditions, tok, capacity, seq_len)]
    rng.shuffle(train_pool)
    train_rows: list[dict] = []
    for rid, c, req, p in train_pool:
        key = dedupe_key(c, req)
        if key in taken:
            stats["duplicates_dropped"] += 1
            continue
        taken.add(key)
        train_rows.append({**p, "split": "rl_train"})
        if len(train_rows) >= n_train:
            break

    pools: dict[str, list] = {"rl_val": [], "rl_test": []}
    for rid, c, req, p in _candidates(raw_valid, "valid", None, conditions, tok, capacity, seq_len):
        pools[split_of_valid_record(rid, seed)].append((rid, c, req, p))
    rows: dict[str, list[dict]] = {"rl_train": train_rows}
    for split, want in (("rl_val", n_val), ("rl_test", n_test)):
        pool = pools[split]
        rng.shuffle(pool)
        sel: list[dict] = []
        for rid, c, req, p in pool:
            key = dedupe_key(c, req)
            if key in taken:
                stats["duplicates_dropped"] += 1
                continue
            taken.add(key)
            sel.append({**p, "split": split})
            if len(sel) >= want:
                break
        rows[split] = sel
    for split in SPLITS:
        (out_dir / f"{split}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows[split]), encoding="utf-8")
    src = {}
    for name, path in (("train", raw_train), ("valid", raw_valid)):
        path = Path(path)
        src[name] = {"path": str(path), "size_bytes": path.stat().st_size}
    src["train"]["records_scanned_limit"] = scan_train
    manifest = {
        "version": MANIFEST_VERSION, "created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "seed": seed, "conditions": list(conditions), "capacity": capacity, "seq_len": seq_len,
        "tokenizer_sha256": _file_sha(Path(tokenizer_json)), "sources": src,
        "counts": {s: len(rows[s]) for s in SPLITS}, "requested": {"rl_train": n_train, "rl_val": n_val, "rl_test": n_test},
        "by_condition": {s: {c: sum(1 for r in rows[s] if r["condition"] == c) for c in conditions} for s in SPLITS},
        "source_records_disjoint": True, "dedupe": "combination (condition, sorted words, normalized sentence); train wins",
        **stats,
        "split_rule": "rl_train: TinyStoriesInstruct train file; rl_val/rl_test: valid file partitioned by a seeded hash of the source record",
        "exposure_note": ("SFT selected its best checkpoint on the valid-file records, and the TinyStories pre-training text overlaps this "
                          "domain: rl_val/rl_test are held out of RL prompts and RL selection only."),
        "files": {s: _file_sha(out_dir / f"{s}.jsonl") for s in SPLITS},
    }
    manifest["manifest_id"] = hashlib.sha256(json.dumps(manifest["files"], sort_keys=True).encode()).hexdigest()[:16]
    (out_dir / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n")  # last: its presence means the folder is complete
    return manifest


def load_manifest(data_dir) -> dict:
    f = Path(data_dir) / MANIFEST
    if not f.is_file():
        raise DataError(f"no RL prompt manifest in {data_dir}: run  python rl-training/run_rl.py prep")
    m = json.loads(f.read_text())
    for split, sha in m["files"].items():
        if _file_sha(Path(data_dir) / f"{split}.jsonl") != sha:
            raise DataError(f"{split}.jsonl changed after the manifest was written: rebuild with `prep --force`")
    return m


def load_prompts(data_dir, split: str) -> list[dict]:
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    load_manifest(data_dir)
    rows = [json.loads(l) for l in (Path(data_dir) / f"{split}.jsonl").read_text(encoding="utf-8").splitlines() if l]
    if not rows:
        raise DataError(f"{split} has no prompts")
    return rows


def epoch_order(n: int, seed: int, epoch: int) -> list[int]:
    order = list(range(n))
    random.Random(f"rl-order-{seed}-{epoch}").shuffle(order)
    return order


def batch_prompts(prompts: list[dict], seed: int, batch_index: int, k: int) -> list[dict]:
    """The k unique prompts of rollout batch `batch_index`: a pure function of (seed, batch_index), epochs reshuffled, so an
    interrupted run resumes on exactly the prompts an uninterrupted run would have used. A batch never repeats a prompt
    unless k > len(prompts)."""
    n = len(prompts)
    out, orders = [], {}
    for j in range(k):
        g = batch_index * k + j
        epoch, pos = divmod(g, n)
        if epoch not in orders:
            orders[epoch] = epoch_order(n, seed, epoch)
        out.append(prompts[orders[epoch][pos]])
    return out
