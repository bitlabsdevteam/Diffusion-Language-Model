"""Offline tests for rl-training/rl_data.py (synthetic TinyStoriesInstruct files, seconds): python rl-training/tests/test_rl_data.py"""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _rlpath  # noqa: E402,F401
from _check import check, exit_with  # noqa: E402

from tokenizers import Tokenizer  # noqa: E402

import ft_data as D  # noqa: E402
import ft_sample as S  # noqa: E402
import rl_data as RD  # noqa: E402

TOK_JSON = _rlpath.DLM_ROOT / "tokenizer" / "tokenizer.json"
tok = Tokenizer.from_file(str(TOK_JSON))
FIRST = ["cat", "dog", "ball", "moon", "tree", "sun", "fish", "bird", "star", "cake"]


def record(i, with_sentence=True, long_sentence=False, words=None):
    w = words or [FIRST[i % 10], FIRST[(i // 10) % 10] + str(i % 7), "happy"]
    lines = [f"Words: {', '.join(w)}", "Summary: A tiny summary that is never rewarded."]
    if with_sentence:
        lines.append("Random sentence: " + ("It was a very long sentence " * 12 if long_sentence else f"The {w[0]} smiled."))
    return "\n".join(lines) + "\nStory: \nThe story body goes here. " + f"Number {i}.\n"


def write_raw(path, recs):
    Path(path).write_text("<|endoftext|>\n".join(recs), encoding="utf-8")


with tempfile.TemporaryDirectory() as d:
    d = Path(d)
    train = [record(i) for i in range(300)]
    valid = [record(1000 + i) for i in range(120)]
    write_raw(d / "train.txt", train)
    write_raw(d / "valid.txt", valid)
    m = RD.build_manifest(d / "data", TOK_JSON, d / "train.txt", d / "valid.txt", n_train=100, n_val=20, n_test=30, seed=3)
    check(m["counts"] == {"rl_train": 100, "rl_val": 20, "rl_test": 30}, f"counts {m['counts']}")
    check((d / "data" / "manifest.json").is_file() and len(m["manifest_id"]) == 16, "manifest written last with an id")
    sets = {s: RD.load_prompts(d / "data", s) for s in RD.SPLITS}

    # source-record disjointness and unique prompt ids, across splits
    srcs = {s: {r["source_record_id"] for r in rows} for s, rows in sets.items()}
    check(not (srcs["rl_train"] & srcs["rl_val"]) and not (srcs["rl_train"] & srcs["rl_test"]) and not (srcs["rl_val"] & srcs["rl_test"]),
          "train/val/test come from disjoint source records")
    allids = [r["prompt_id"] for rows in sets.values() for r in rows]
    check(len(allids) == len(set(allids)), "prompt ids are unique")
    check(all(r["split"] == s for s, rows in sets.items() for r in rows), "each record carries its split name")
    check(all(r["source_record_id"].startswith("train-") for r in sets["rl_train"]) and
          all(r["source_record_id"].startswith("valid-") for r in sets["rl_val"] + sets["rl_test"]), "train from the train file, val/test from valid")

    # only the requested constraints, no reference story, instruction == the SFT instruction format
    for r in sets["rl_train"][:20]:
        req = r["requirements"]
        check(req["r"] is None and req["s"] is None and req["f"] == [] and req["w"], "words condition: sentence/summary not requested")
        check(r["instruction"] == S.make_instruction(words=req["w"]), "instruction matches ft_sample.make_instruction")
        check("Summary" not in r["instruction"] and "Random sentence" not in r["instruction"], "unrequested fields stay out of the prompt")
        check(r["prefix_len"] == 1 + len(D.encode_prompt(tok, r["instruction"])), "prefix_len = [BOS] + chat header tokens")
        check("story" not in r and "response" not in r, "no reference story stored")

    # dedupe: train combos never reappear in val/test
    write_raw(d / "train2.txt", [record(i, words=["cat", "dog", "ball"]) for i in range(20)] + [record(i) for i in range(50, 120)])
    write_raw(d / "valid2.txt", [record(i, words=["cat", "dog", "ball"]) for i in range(10)] + [record(2000 + i) for i in range(60)])
    m2 = RD.build_manifest(d / "data2", TOK_JSON, d / "train2.txt", d / "valid2.txt", n_train=200, n_val=100, n_test=100, seed=0)
    keys = {s: [RD.dedupe_key(r["condition"], r["requirements"]) for r in RD.load_prompts(d / "data2", s)] for s in RD.SPLITS}
    check(len(keys["rl_train"]) == len(set(keys["rl_train"])), "no duplicate combination inside train")
    check(not (set(keys["rl_train"]) & set(keys["rl_val"])) and not (set(keys["rl_train"]) & set(keys["rl_test"])) and
          not (set(keys["rl_val"]) & set(keys["rl_test"])), "no combination shared between splits")
    check(m2["duplicates_dropped"] >= 29, f"duplicates were dropped and counted ({m2['duplicates_dropped']})")

    # the same split rule for the same record, every time (hash of the source record, not of the order)
    check(RD.split_of_valid_record("valid-00000007", 3) == RD.split_of_valid_record("valid-00000007", 3), "split rule is stable")
    check({RD.split_of_valid_record(f"valid-{i:08d}", 0) for i in range(200)} == {"rl_val", "rl_test"}, "both splits get records")

    # rebuild is deterministic
    m3 = RD.build_manifest(d / "data_b", TOK_JSON, d / "train.txt", d / "valid.txt", n_train=100, n_val=20, n_test=30, seed=3)
    check(m3["files"] == m["files"] and m3["manifest_id"] == m["manifest_id"], "same inputs and seed give byte-identical prompt files")
    m4 = RD.build_manifest(d / "data_c", TOK_JSON, d / "train.txt", d / "valid.txt", n_train=100, n_val=20, n_test=30, seed=4)
    check(m4["files"]["rl_train"] != m["files"]["rl_train"], "another seed samples other prompts")

    # tamper detection
    f = d / "data" / "rl_val.jsonl"
    f.write_text(f.read_text() + "\n")
    try:
        RD.load_prompts(d / "data", "rl_val")
        check(False, "tampered file must be rejected")
    except RD.DataError:
        check(True)
    try:
        RD.load_manifest(d / "nothing")
        check(False, "missing manifest must raise")
    except RD.DataError:
        check(True)

    # capacity filter: a prompt whose prefix leaves no room is dropped
    write_raw(d / "trainL.txt", [record(i, long_sentence=True) for i in range(40)])
    write_raw(d / "validL.txt", [record(i, long_sentence=True) for i in range(40)])
    mL = RD.build_manifest(d / "dataL", TOK_JSON, d / "trainL.txt", d / "validL.txt", n_train=10, n_val=5, n_test=5, conditions=("sentence",), seed=0, seq_len=60, capacity=40)
    check(mL["counts"]["rl_train"] == 0, "sentence too long for the window is not usable (>40 words dropped / no room)")

# requirements_for
fields = {"w": ["Cat", "cat", " dog ", "", "!!!"], "r": "The cat ran.", "s": "x", "f": ["Dialogue"]}
r = RD.requirements_for(fields, "words")
check(r == {"w": ["Cat", "dog"], "f": [], "s": None, "r": None}, f"duplicates/unusable words removed, nothing else requested ({r})")
check(RD.requirements_for(fields, "words+sentence")["r"] == "The cat ran.", "words+sentence keeps the sentence")
check(RD.requirements_for({"w": [], "r": "A sentence."}, "words") is None, "no words -> not a words prompt")
check(RD.requirements_for({"w": ["cat"], "r": None}, "sentence") is None, "no sentence -> not a sentence prompt")
try:
    RD.requirements_for(fields, "nonsense")
    check(False, "unknown condition must raise")
except ValueError:
    check(True)

# batch_prompts: pure function of (seed, batch index), no repeat inside a batch, epochs reshuffle
prompts = [{"prompt_id": f"p{i}"} for i in range(10)]
a = [p["prompt_id"] for p in RD.batch_prompts(prompts, 7, 3, 4)]
b = [p["prompt_id"] for p in RD.batch_prompts(prompts, 7, 3, 4)]
check(a == b, "same (seed, batch) -> same prompts")
check(len(set(a)) == 4, "no repeated prompt inside a batch")
seen = [p["prompt_id"] for k in range(5) for p in RD.batch_prompts(prompts, 7, k, 2)]
check(sorted(seen) == sorted(p["prompt_id"] for p in prompts), "5 batches of 2 cover every prompt exactly once in an epoch")
nxt = [p["prompt_id"] for k in range(5, 10) for p in RD.batch_prompts(prompts, 7, k, 2)]
check(sorted(nxt) == sorted(seen) and nxt != seen, "the next epoch reshuffles")
check([p["prompt_id"] for p in RD.batch_prompts(prompts, 8, 3, 4)] != a, "another seed -> another order")
exit_with("test_rl_data")
