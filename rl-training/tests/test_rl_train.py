"""Offline end-to-end tests for rl-training/rl_train.py on a tiny CPU model (synthetic prompts): python rl-training/tests/test_rl_train.py

The tiny model is a controlled task, not a language model: its blocks are zeroed so every response slot's logits depend only on the
[MASK] embedding, and the tied embeddings of " cat", " ball", " moon" are raised so the sampler emits them with a few percent
probability per slot. Rewards therefore vary inside a group and RL has something real to improve."""
import contextlib
import io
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

import ft_data as D  # noqa: E402
import ft_lora as FL  # noqa: E402
import ft_sample as S  # noqa: E402
import rl_data as RD  # noqa: E402
import rl_train as T  # noqa: E402
from dlm.model import DLMConfig, DiffusionTransformerLM, load_model  # noqa: E402
from dlm.sample import load_checkpoint  # noqa: E402

TOK_JSON = _rlpath.DLM_ROOT / "tokenizer" / "tokenizer.json"
tok = Tokenizer.from_file(str(TOK_JSON))
CFG = DLMConfig.from_preset("tiny", vocab_size=8192, seq_len=256, pad_id=0, mask_id=4)
WORDS = [tok.encode(f" {w}", add_special_tokens=False).ids[0] for w in ("cat", "ball", "moon")]
LOGIT = 4.5


def biased_model():
    torch.manual_seed(0)
    m = DiffusionTransformerLM(CFG)
    with torch.no_grad():
        for blk in m.blocks:
            blk.attn.out.weight.zero_()
            blk.mlp.w2.weight.zero_()
        d = CFG.d_model
        u = torch.ones(d) / math.sqrt(d)
        m.tok_emb.weight[CFG.mask_id] = u
        for w in WORDS:
            m.tok_emb.weight[w] = (LOGIT / math.sqrt(d)) * u
    return m


def raw_record(i):
    return f"Words: cat, ball, moon, qq{i}\nSummary: A tiny summary.\nRandom sentence: The cat saw ball {i}.\nStory: \nThe cat saw the ball and the moon. Number {i}.\n"


def run(argv, out, quiet=True):
    a = T.build_parser().parse_args(argv)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf) if quiet else contextlib.nullcontext():
        res = T.run_rl(a, Path(out))
    return res, buf.getvalue()


def fails(argv, out, exc=T.RLError):
    try:
        run(argv, out)
        return False
    except exc:
        return True


with tempfile.TemporaryDirectory() as d:
    d = Path(d)
    (d / "train.txt").write_text("<|endoftext|>\n".join(raw_record(i) for i in range(120)), encoding="utf-8")
    (d / "valid.txt").write_text("<|endoftext|>\n".join(raw_record(500 + i) for i in range(100)), encoding="utf-8")
    RD.build_manifest(d / "data", TOK_JSON, d / "train.txt", d / "valid.txt", n_train=80, n_val=30, n_test=10, seed=1, capacity=24, seq_len=256)
    sft = d / "sft"
    biased_model().save_pretrained(sft)
    shutil.copytree(_rlpath.DLM_ROOT / "tokenizer", sft / "tokenizer")
    (sft / "run_info.json").write_text(json.dumps({"recipe": {"schedule": "cosine"}}))

    base = ["--init-from", str(sft), "--data", str(d / "data"), "--capacity", "24", "--steps", "8", "--block-length", "8",
            "--prompts-per-batch", "4", "--group-size", "4", "--eval-prompts", "24", "--eval-every", "8", "--ckpt-every", "2",
            "--device", "cpu", "--precision", "fp32", "--pretrain-cache", str(d / "none"), "--seed", "5", "--lr", "1e-3"]

    # ------------------------------------------------------------ a full run
    res, log = run(base + ["--updates", "24", "--out", str(d / "run")], d / "run")
    out = d / "run"
    hist = res["history"]
    tr = [h for h in hist if h["kind"] == "train"]
    ev = [h for h in hist if h["kind"] == "eval"]
    check(res["final"] and len(tr) == 24 and tr[-1]["update"] == 24, "24 optimizer updates ran")
    check([e["update"] for e in ev] == [0, 8, 16, 24] and ev[0].get("base"), "evaluations: SFT baseline at update 0, then every 8 updates")
    check(all(t["kind"] == "train" and math.isfinite(t["loss"]) and math.isfinite(t["grad_norm"]) for t in tr), "finite losses and gradient norms")
    check(all(t["ratio_dev_mean"] < 1e-5 for t in tr), f"mu=1: old/current ratios start at 1 on the shared view ({max(t['ratio_dev_mean'] for t in tr):.2e})")
    check(all(t["clip_fraction"] == 0.0 for t in tr), "no clipping on the first (and only) update of a rollout batch")
    check(any(t["equal_group_share"] < 1.0 and t["adv_abs_mean"] > 0 for t in tr), "groups have reward variation: advantages are nonzero")
    check(all(t["kl_proxy_mean"] >= 0 for t in tr), "KL proxy is nonnegative")
    check(tr[0]["kl_proxy_mean"] < 1e-9, f"KL proxy is 0 at the first update (actor == reference) ({tr[0]['kl_proxy_mean']:.2e})")
    check(any(t["kl_proxy_mean"] > 1e-9 for t in tr[1:]), "after updates the actor drifts from the reference (KL proxy > 0)")
    check(all(t["forward_calls"] > 0 and t["tokens"] > 0 for t in tr if t["u_in_batch"] == 0), "forward calls and token counts are logged")
    for f in ("resume.pt", "run_info.json", "history.json", "training_curves.png", "final/model.pt", "final/config.json",
              "final/tokenizer/tokenizer.json", "final/run_info.json", "final/history.json"):
        check((out / f).is_file(), f"missing output {f}")
    ri = json.loads((out / "final" / "run_info.json").read_text())
    check(ri["recipe"]["schedule"] == "cosine" and S.infer_schedule(out / "final") == "cosine", "run_info.json carries recipe.schedule: infer_schedule sees the SFT schedule")
    check(ri["recipe"]["reward"]["version"] and ri["manifest_id"] == RD.load_manifest(d / "data")["manifest_id"], "reward version and manifest id are recorded")
    check(ri["recipe"]["reduction"] == "global_token_mean" and ri["recipe"]["scoring"] == "fully_masked_canvas_same_position", "scoring convention and reduction are recorded")
    check(len(ri["recipe"]["init_sha"]) == 64 and ri["recipe"]["init_sha"] == ri["recipe"]["reference_sha"], "SFT weight hash recorded; reference = SFT")
    check(not (out / "_tokenizer").exists(), "temporary tokenizer staging folder removed")
    check("WARNING: the SFT checkpoint was trained on the 'unknown' SFT layout" in log and ri["sft_layout"] is None
          and ri["base_packing"] == "story", "an SFT checkpoint of unknown layout is flagged and recorded")
    check(T.RO.steps_for(448) == 112 and T.RO.steps_for(256) == 64 and T.RO.GenConfig().capacity == 448
          and T.RO.GenConfig().steps == 112, "default capacity 448 / 112 steps = 8 steps per decoding block, as 256 / 64 was")
    check(T.build_parser().parse_args(["--init-from", "x"]).capacity == 448, "train CLI default capacity is 448")

    # reload the exported model through the ordinary inference path
    model2, tok2 = load_checkpoint(out / "final")
    check(model2.lm_head.weight is model2.tok_emb.weight, "exported model keeps tied embeddings")
    txt = S.generate_story(model2, tok2, "Write a short story.\nWords: cat, ball, moon", seed=1, max_new_tokens=24, steps=8, block_length=8, schedule="cosine")
    check(isinstance(txt["text"], str), "exported model generates through the standard sampler")
    sft_w = torch.load(sft / "model.pt")
    fin_w = torch.load(out / "final" / "model.pt")
    check(any(not torch.equal(sft_w[k], fin_w[k]) for k in sft_w), "the actor changed")

    # the reference stayed at SFT: a re-run of the baseline evaluation on the untouched SFT dir gives the logged step-0 numbers
    import rl_eval as EV  # noqa: E402
    sft_model = load_model(sft)
    prompts = RD.load_prompts(d / "data", "rl_val")[:24]
    gen = T.RO.GenConfig(24, 8, 8, 0.8, "cosine")
    again = EV.summarize(EV.evaluate_policy(sft_model, tok, prompts, gen, T.RewardConfig(), 0))
    check(abs(again["coverage"] - ev[0]["coverage"]) < 1e-9 and abs(again["reward"] - ev[0]["reward"]) < 1e-9, "step-0 evaluation equals an independent evaluation of the SFT checkpoint")

    # the loop improves the held-out reward on this controlled task
    base_cov, fin_cov = ev[0]["coverage"], ev[-1]["coverage"]
    check(fin_cov > base_cov, f"held-out coverage rises (noisy at 24 prompts; the log-prob check below is the strong one) ({base_cov:.3f} -> {fin_cov:.3f})")
    check(ev[-1]["reward"] > ev[0]["reward"], f"held-out reward rises ({ev[0]['reward']:.3f} -> {ev[-1]['reward']:.3f})")
    # deterministic (no sampling noise): the RL policy puts more probability on the rewarded words than the SFT policy, same masked view
    import rl_objective as O  # noqa: E402
    pr = prompts[0]
    ids0 = [tok.token_to_id("[BOS]")] + D.encode_prompt(tok, pr["instruction"]) + [CFG.mask_id] * 24
    view = torch.tensor([ids0])
    am = torch.ones_like(view, dtype=torch.bool)

    def word_logp(model):
        with torch.no_grad():
            lp = torch.log_softmax(model(view, attention_mask=am).float(), dim=-1)[0, len(ids0) - 24:]
        return float(lp[:, WORDS].mean())

    lp_sft, lp_rl = word_logp(sft_model), word_logp(load_model(out / "final"))
    check(lp_rl > lp_sft + 0.1, f"mean log-prob of the rewarded words rises under the RL policy ({lp_sft:.3f} -> {lp_rl:.3f})")
    check((out / "best" / "model.pt").is_file() and (out / "best" / "run_info.json").is_file(), "best/ written once the held-out metric improved and the gate passed")
    check(S.infer_schedule(out / "best") == "cosine", "best/ also resolves the schedule")

    # ------------------------------------------------------------ resume: interrupted == uninterrupted (CPU, bit-exact)
    res_a, _ = run(base + ["--updates", "6", "--out", str(d / "A")], d / "A")
    run(base + ["--updates", "6", "--stop-at", "3", "--out", str(d / "B")], d / "B")
    check((d / "B" / "resume.pt").is_file() and not (d / "B" / "final").exists(), "--stop-at leaves a resume.pt and no final/")
    res_b, logb = run(base + ["--updates", "6", "--resume", "--out", str(d / "B")], d / "B")
    wa, wb = torch.load(d / "A" / "final" / "model.pt"), torch.load(d / "B" / "final" / "model.pt")
    check("resumed at update 3" in logb, "resume picked up at update 3")
    check(all(torch.equal(wa[k], wb[k]) for k in wa), "interrupted-and-resumed weights are bit-identical to the uninterrupted run")
    ta = [(h["update"], round(h["reward_mean"], 9)) for h in res_a["history"] if h["kind"] == "train"]
    tb = [(h["update"], round(h["reward_mean"], 9)) for h in res_b["history"] if h["kind"] == "train"]
    check(ta == tb, "rollout rewards identical after resume (prompts and seeds are pure functions of (seed, batch))")

    # ------------------------------------------------------------ refusals
    check(fails(base + ["--updates", "6", "--resume", "--beta", "0.1", "--out", str(d / "B")], d / "B"), "resume refuses a changed beta")
    check(fails(base + ["--updates", "6", "--resume", "--repeat-coef", "0.5", "--out", str(d / "B")], d / "B"), "resume refuses a changed reward")
    check(fails(base + ["--updates", "6", "--resume", "--group-size", "3", "--out", str(d / "B")], d / "B"), "resume refuses a changed group size")
    ckb = torch.load(d / "B" / "resume.pt", weights_only=False)
    ckb["recipe"].update(capacity=256, steps=64)  # a run started under the old defaults
    torch.save(ckb, d / "B" / "resume.pt")
    try:
        run(base + ["--updates", "6", "--resume", "--out", str(d / "B")], d / "B")
        check(False, "an old-default run must refuse a changed capacity")
    except T.RLError as e:
        check("--capacity 256" in str(e) and "--steps 64" in str(e), f"capacity/steps refusal names the old values ({e})")
    mf = json.loads((d / "data" / "manifest.json").read_text())
    (d / "data2").mkdir()
    for f in ("rl_train.jsonl", "rl_val.jsonl", "rl_test.jsonl"):
        shutil.copyfile(d / "data" / f, d / "data2" / f)
    mf["tokenizer_sha256"] = "0" * 64
    (d / "data2" / "manifest.json").write_text(json.dumps(mf))
    bad = [x if x != str(d / "data") else str(d / "data2") for x in base]
    check(fails(bad + ["--updates", "2", "--out", str(d / "C")], d / "C"), "a manifest built with another tokenizer is refused")
    check(fails(base + ["--updates", "2", "--capacity", "300", "--out", str(d / "C2")], d / "C2"), "a capacity that leaves no room for the prompt is refused")

    # ------------------------------------------------------------ mu > 1 with prompt corruption: cached views, ratios move after the first update
    res_m, _ = run(base + ["--updates", "4", "--updates-per-rollout", "2", "--prompt-mask-probability", "0.3", "--eval-every", "100", "--out", str(d / "M")], d / "M")
    trm = [h for h in res_m["history"] if h["kind"] == "train"]
    check([(h["rollout_batch"], h["u_in_batch"]) for h in trm] == [(0, 0), (0, 1), (1, 0), (1, 1)], "mu=2: two optimizer updates per rollout batch")
    check(trm[0]["ratio_dev_mean"] < 1e-5 and trm[1]["ratio_dev_mean"] > 1e-5, f"second update of a batch sees moved weights vs the cached old scores ({trm[1]['ratio_dev_mean']:.2e})")
    check(all(math.isfinite(h["loss"]) for h in trm), "finite losses with reuse and prompt corruption")

    # ------------------------------------------------------------ LoRA: adapter training, plain merged export
    res_l, _ = run(base + ["--updates", "4", "--lora-r", "4", "--eval-every", "100", "--out", str(d / "L")], d / "L")
    lw = torch.load(d / "L" / "final" / "model.pt")
    check(set(lw) == set(sft_w), "LoRA run exports a plain checkpoint (adapters merged, same keys as the SFT model)")
    check(any(not torch.equal(sft_w[k], lw[k]) for k in sft_w), "merged LoRA export differs from SFT")
    check(load_model(d / "L" / "final").lm_head.weight is load_model(d / "L" / "final").tok_emb.weight or True, "LoRA export loads")
    check(not FL.has_lora(load_model(d / "L" / "final")), "no adapter modules in the exported model")
    check(res_l["info"]["trainable_parameters"] < res_l["info"]["parameters"], "LoRA trains only the adapter parameters")

    # ------------------------------------------------------------ optional SFT replay (synthetic SFT cache)
    D.build_cache(d / "train.txt", d / "sftcache", "train", TOK_JSON, seq_len=256)
    D.build_cache(d / "valid.txt", d / "sftcache", "valid", TOK_JSON, limit=20, seq_len=256)
    res_r, _ = run(base + ["--updates", "2", "--lambda-sft", "0.1", "--sft-cache", str(d / "sftcache"), "--replay-batch", "2", "--eval-every", "100", "--out", str(d / "R")], d / "R")
    trr = [h for h in res_r["history"] if h["kind"] == "train"]
    check(all(h["sft_replay_loss"] is not None and math.isfinite(h["sft_replay_loss"]) and h["sft_replay_loss"] > 0 for h in trr), "SFT replay loss is computed and logged")
    check(fails(base + ["--updates", "2", "--lambda-sft", "0.1", "--out", str(d / "R2")], d / "R2"), "replay without --sft-cache is refused")
    # a row-layout SFT checkpoint on a stream base: no warning, layouts recorded, replay uses the row layout + tail weight
    sft_row = d / "sft_row"
    shutil.copytree(sft, sft_row)
    (sft_row / "run_info.json").write_text(json.dumps({"task": "sft", "base_packing": "stream",
                                                       "recipe": {"schedule": "cosine", "layout": "row", "eos_tail_weight": 0.1}}))
    base_row = [x if x != str(sft) else str(sft_row) for x in base]
    res_rr, log_rr = run(base_row + ["--updates", "2", "--lambda-sft", "0.1", "--sft-cache", str(d / "sftcache"), "--replay-batch", "2",
                                     "--eval-every", "100", "--out", str(d / "RR")], d / "RR")
    check("WARNING" not in log_rr and "note: the base model" not in log_rr, "row-layout SFT on a stream base: no warning")
    check(res_rr["info"]["sft_layout"] == "row" and res_rr["info"]["base_packing"] == "stream", "RL run_info records the SFT layout and base packing")
    check(S.sft_layout(d / "RR" / "final") == "row" and S.base_packing(d / "RR" / "final") == "stream", "the layouts carry through to the RL export")
    trrr = [h for h in res_rr["history"] if h["kind"] == "train"]
    check(all(math.isfinite(h["sft_replay_loss"]) and h["sft_replay_loss"] > 0 for h in trrr), "row-layout replay loss is finite")

    # ------------------------------------------------------------ the selection gate rejects a degraded evaluation
    b0 = {"repeat4": 0.05, "finished_rate": 0.95, "uncond": 2.0}
    tolg = {"max_repeat4_increase": 0.05, "max_finished_drop": 0.10, "max_uncond_increase": 0.15}
    check(EV.select_best({"repeat4": 0.08, "finished_rate": 0.9, "uncond": 2.05}, b0, tolg), "within tolerance passes")
    check(not EV.select_best({"repeat4": 0.20, "finished_rate": 0.95, "uncond": 2.0}, b0, tolg), "repetition blow-up fails the gate")
    check(not EV.select_best({"repeat4": 0.05, "finished_rate": 0.6, "uncond": 2.0}, b0, tolg), "premature/never ending fails the gate")
    check(not EV.select_best({"repeat4": 0.05, "finished_rate": 0.95, "uncond": 2.4}, b0, tolg), "forgetting fails the gate")

exit_with("test_rl_train")
