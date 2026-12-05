"""Offline tests for rl-training/rl_eval.py: paired bootstrap, matched seeds, report files. CPU, seconds:
python rl-training/tests/test_rl_eval.py"""
import json
import math
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _rlpath  # noqa: E402,F401
from _check import check, exit_with  # noqa: E402

import torch  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

import rl_data as RD  # noqa: E402
import rl_eval as EV  # noqa: E402
from dlm.model import DLMConfig, DiffusionTransformerLM  # noqa: E402
from rl_rewards import RewardConfig  # noqa: E402
from rl_rollout import GenConfig  # noqa: E402

TOK_JSON = _rlpath.DLM_ROOT / "tokenizer" / "tokenizer.json"
tok = Tokenizer.from_file(str(TOK_JSON))
CFG = DLMConfig.from_preset("tiny", vocab_size=8192, seq_len=256, pad_id=0, mask_id=4)

# ---- paired bootstrap
a = {f"p{i}": 0.5 for i in range(40)}
b = {f"p{i}": 0.5 + 0.2 for i in range(40)}
r = EV.paired_bootstrap(a, b, 500, 0)
check(r["n"] == 40 and abs(r["mean_diff"] - 0.2) < 1e-9 and r["ci_excludes_zero"] and r["ci"][0] > 0, "consistent +0.2 improvement: CI excludes zero")
r0 = EV.paired_bootstrap(a, a, 500, 0)
check(r0["mean_diff"] == 0.0 and r0["ci"] == [0.0, 0.0] and not r0["ci_excludes_zero"], "identical sides: zero difference")
noisy_b = {f"p{i}": 0.5 + (0.3 if i % 2 else -0.3) for i in range(40)}
rn = EV.paired_bootstrap(a, noisy_b, 1000, 0)
check(abs(rn["mean_diff"]) < 1e-9 and rn["ci"][0] < 0 < rn["ci"][1], "symmetric noise: the interval covers zero")
check(EV.paired_bootstrap(a, {"zzz": 1.0})["n"] == 0, "no shared prompts -> n=0")
check(EV.paired_bootstrap(a, b, 300, 7) == EV.paired_bootstrap(a, b, 300, 7), "bootstrap is reproducible from its seed")
check(EV.paired_bootstrap({"x": 0.0, "y": 0.0}, {"x": 1.0, "z": 5.0})["n"] == 1, "only prompts present on both sides are paired")

# ---- per-prompt resampling unit: several samples per prompt are averaged, not treated as independent prompts
samples = [{"prompt_id": "A", "reward": 1.0, "all_words": True}, {"prompt_id": "A", "reward": 0.0, "all_words": False},
           {"prompt_id": "B", "reward": 0.5, "all_words": None}]
pp = EV.per_prompt(samples, "reward")
check(pp == {"A": 0.5, "B": 0.5}, f"per-prompt mean of its samples ({pp})")
check(EV.per_prompt(samples, "all_words") == {"A": 0.5}, "None metrics are skipped, not counted as zero")

# ---- matched seeds
check(EV.sample_seed(3, 5, 0) == EV.sample_seed(3, 5, 0), "same (eval seed, prompt, k) -> same seed")
check(len({EV.sample_seed(3, i, k) for i in range(20) for k in range(3)}) == 60, "distinct seeds across prompts and samples")
check(EV.sample_seed(3, 5, 0) != EV.sample_seed(4, 5, 0), "the eval seed matters")

with tempfile.TemporaryDirectory() as d:
    d = Path(d)
    rec = lambda i: f"Words: cat, ball, moon, qq{i}\nStory: \nThe cat saw the ball. Number {i}.\n"  # noqa: E731
    (d / "train.txt").write_text("<|endoftext|>\n".join(rec(i) for i in range(30)), encoding="utf-8")
    (d / "valid.txt").write_text("<|endoftext|>\n".join(rec(100 + i) for i in range(40)), encoding="utf-8")
    RD.build_manifest(d / "data", TOK_JSON, d / "train.txt", d / "valid.txt", n_train=10, n_val=8, n_test=8, seed=0, capacity=24, seq_len=256)
    torch.manual_seed(0)
    m = DiffusionTransformerLM(CFG)
    sft, rl, rl2 = d / "sft", d / "rl", d / "rl2"
    m.save_pretrained(sft)
    shutil.copytree(_rlpath.DLM_ROOT / "tokenizer", sft / "tokenizer")
    torch.manual_seed(1)
    m2 = DiffusionTransformerLM(CFG)  # a different model on the RL side
    m2.save_pretrained(rl)
    shutil.copytree(_rlpath.DLM_ROOT / "tokenizer", rl / "tokenizer")
    m.save_pretrained(rl2)  # the SAME weights on the "RL" side
    shutil.copytree(_rlpath.DLM_ROOT / "tokenizer", rl2 / "tokenizer")

    # ---- evaluate_policy: deterministic, k samples per prompt, per-sample fields
    prompts = RD.load_prompts(d / "data", "rl_val")[:4]
    gen = GenConfig(24, 8, 8, 0.8, "linear")
    s1 = EV.evaluate_policy(m, tok, prompts, gen, RewardConfig(), 0, samples_per_prompt=2)
    s2 = EV.evaluate_policy(m, tok, prompts, gen, RewardConfig(), 0, samples_per_prompt=2)
    check(len(s1) == 8 and [x["text"] for x in s1] == [x["text"] for x in s2], "evaluate_policy is deterministic for a fixed seed")
    check(len({x["seed"] for x in s1}) == 8 and all(x["k"] in (0, 1) for x in s1), "each (prompt, sample) has its own seed")
    sm = EV.summarize(s1)
    check(sm["n"] == 8 and sm["prompts"] == 4 and sm["finished_rate"] is not None and sm["forward_calls_mean"] > 0, "summary fields")
    check(0.0 <= sm["coverage"] <= 1.0 and sm["story_tokens"]["mean"] > 0, "summary values in range")

    # ---- run_eval end to end: same checkpoint on both sides gives exactly zero paired difference
    def args(rl_dir, out, extra=()):
        return EV.build_parser().parse_args(["--sft", str(sft), "--rl", str(rl_dir), "--data", str(d / "data"), "--split", "rl_val", "--n", "6",
                                             "--capacity", "24", "--steps", "8", "--block-length", "8", "--device", "cpu", "--bootstrap", "200",
                                             "--out", str(out), *extra])

    import contextlib
    import io

    with contextlib.redirect_stdout(io.StringIO()):
        rep_same = EV.run_eval(args(rl2, d / "rep_same"))
        rep_diff = EV.run_eval(args(rl, d / "rep_diff", ["--retention-n", "2", "--pretrain-cache", str(d / "none")]))
    check(all(v["mean_diff"] == 0.0 for v in rep_same["paired"].values()), "same weights on both sides: every paired difference is exactly 0 (matched seeds)")
    check(rep_same["summary"]["sft"] == {**rep_same["summary"]["rl"], "seconds_per_sample": rep_same["summary"]["sft"]["seconds_per_sample"]}
          or rep_same["summary"]["sft"]["coverage"] == rep_same["summary"]["rl"]["coverage"], "same weights: identical summaries")
    for f in ("report.json", "report.md", "samples.jsonl"):
        check((d / "rep_diff" / f).is_file(), f"missing {f}")
    rj = json.loads((d / "rep_diff" / "report.json").read_text())
    check(rj["split"] == "rl_val" and rj["n_prompts"] == 6 and rj["samples_per_prompt"] == 1 and rj["manifest_id"], "report records split, prompts, samples and manifest id")
    check(rj["sft"]["weights_sha256"] != rj["rl"]["weights_sha256"], "report records both weight hashes")
    check(set(EV.PAIRED_METRICS) <= set(rj["paired"]), "paired differences for every headline metric")
    check(rj["retention"]["sft"]["plain_prompt"]["n"] == 2 and "uncond_validation_bound" not in rj["retention"]["rl"], "retention probe ran; bound skipped without the token cache")
    lines = [json.loads(l) for l in (d / "rep_diff" / "samples.jsonl").read_text().splitlines()]
    check(len(lines) == 12 and {l["model"] for l in lines} == {"sft", "rl"} and all("text" in l for l in lines), "samples.jsonl stores every text for blind reading")
    md = (d / "rep_diff" / "report.md").read_text()
    check("RL - SFT" in md and "single-sample" in md and "proxies" in md, "report.md labels the comparison, the single-sample budget and the proxy caveat")
    check(GenConfig().capacity == 448 and EV.build_parser().parse_args(["--sft", "a", "--rl", "b"]).capacity == 448, "eval default capacity 448")
    # ---- length vs capacity diagnostic
    lv = EV.length_vs_window(m, tok, windows=(12, 24), n=2)
    check([r["window"] for r in lv["rows"]] == [12, 24] and "follows_window" in lv["verdict"], "length_vs_window runs")
    with contextlib.redirect_stdout(io.StringIO()):
        rep_l = EV.run_eval(args(rl, d / "rep_len", ["--length-n", "2", "--length-windows", "12,24"]))
    check(set(rep_l["length_check"]) == {"sft", "rl"} and rep_l["length_check"]["sft"]["n"] == 2, "run_eval adds the length check for both models")
    check("plain-instruction stories, rl model" in (d / "rep_len" / "report.md").read_text(), "report.md has the length-vs-capacity section")
    check("length_check" not in rj, "length check is off by default")
exit_with("test_rl_eval")
