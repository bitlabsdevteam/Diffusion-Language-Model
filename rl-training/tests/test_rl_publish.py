"""Offline tests for rl-training/rl_publish.py with a FAKE Hub API (nothing is ever uploaded): python rl-training/tests/test_rl_publish.py"""
import json
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _rlpath  # noqa: E402,F401
from _check import check, exit_with  # noqa: E402

import torch  # noqa: E402
from huggingface_hub import ModelCard  # noqa: E402

import rl_publish as RP  # noqa: E402
from dlm import hub as H  # noqa: E402
from dlm.model import DLMConfig, DiffusionTransformerLM, load_model  # noqa: E402

CFG = DLMConfig.from_preset("tiny", vocab_size=8192, seq_len=256, pad_id=0, mask_id=4)
SECRET = "hf_SECRETTOKEN123"


class FakeApi:
    def __init__(self, token, fail=False):
        self.token, self.fail, self.created, self.uploaded = token, fail, [], []

    def create_repo(self, **kw):
        self.created.append(kw)

    def upload_folder(self, folder_path, **kw):
        if self.fail:
            raise RuntimeError(f"401 unauthorized for token {self.token}")
        p = Path(folder_path)
        self.uploaded.append({"kw": kw, "files": sorted(str(f.relative_to(p)) for f in p.rglob("*") if f.is_file()),
                              "readme": (p / "README.md").read_text(), "dir": p, "gen": json.loads((p / "generation_config.json").read_text())})
        shutil.copytree(p, Path(tempfile.mkdtemp()) / "snap")


def make_ckpt(folder: Path, seed: int, run_info: dict):
    torch.manual_seed(seed)
    m = DiffusionTransformerLM(CFG)
    m.save_pretrained(folder)
    shutil.copytree(_rlpath.DLM_ROOT / "tokenizer", folder / "tokenizer")
    (folder / "run_info.json").write_text(json.dumps(run_info))
    return m


RECIPE = {"updates": 50, "lr": 1e-5, "group_size": 4, "prompts_per_batch": 2, "capacity": 256, "steps": 64, "temperature": 0.8, "clip_epsilon": 0.2,
          "beta": 0.04, "seed": 42, "lora_r": 0, "schedule": "cosine", "select_metric": "coverage",
          "reward": {"version": "words-sentence-v1", "repeat_coef": 0.2, "unfinished_coef": 0.1}}
REPORT = "# SFT vs RL: rl_test\n\n| metric | SFT | RL | RL - SFT |\n|---|---|---|---|\n| mean coverage | 0.563 | 0.610 | +0.047 [-0.010, +0.100] |\n"

with tempfile.TemporaryDirectory() as d:
    d = Path(d)
    run = d / "run"
    info_final = {"algorithm": "diffu-grpo-surrogate", "recipe": RECIPE, "parameters": 123456, "baseline_eval": {"coverage": 0.542},
                  "final_eval": {"coverage": 0.611}, "best": {"update": 25, "coverage": 0.667}}
    final_model = make_ckpt(run / "final", 1, info_final)
    (run / "final" / "history.json").write_text("[]")
    best_model = make_ckpt(run / "best", 2, {**info_final, "best": {"update": 25, "coverage": 0.667, "is_base": False}})
    (run / "best" / "best.json").write_text("{}")
    (run / "training_curves.png").write_bytes(b"\x89PNG fake")
    (run / "eval_rl_test").mkdir()
    (run / "eval_rl_test" / "report.md").write_text(REPORT)
    (run / "eval_rl_test" / "samples.jsonl").write_text('{"model": "rl", "text": "x"}\n')
    from rl_common import sha256_file  # noqa: E402

    BEST_SHA, FINAL_SHA = sha256_file(run / "best" / "model.pt"), sha256_file(run / "final" / "model.pt")
    (run / "eval_rl_test" / "report.json").write_text(json.dumps({"rl": {"weights_sha256": BEST_SHA}, "summary": {"rl": {"story_tokens": {"median": 253}}}}))

    logs: list[str] = []
    log = logs.append

    # ---- resolve_ckpt
    check(RP.resolve_ckpt(run, "auto")[1] == "best" and RP.resolve_ckpt(run, "final")[1] == "final", "auto picks best/ when it exists; final on request")
    shutil.copytree(run, d / "run_nobest", ignore=shutil.ignore_patterns("best"))
    check(RP.resolve_ckpt(d / "run_nobest", "auto")[1] == "final", "auto falls back to final/ when best/ does not exist")
    for bad_args, why in (((d / "run_nobest", "best"), "best requested but missing"), ((d / "none", "final"), "no final/"), ((run, str(d / "nowhere")), "path without model.pt")):
        try:
            RP.resolve_ckpt(*bad_args)
            check(False, f"must refuse: {why}")
        except H.HubError:
            check(True)

    # ---- dry run: builds and checks, needs no token and no network, uploads nothing
    r0 = RP.publish_rl(run, "me/dlm-rl", "me/dlm-sft", dry_run=True, out_dir=d / "out0", log=log)
    check(r0["uploaded"] is False and r0["url"] is None and r0["private"] is True and r0["checkpoint"] == "best", "dry run: nothing uploaded, private, best/ chosen")
    out0 = Path(r0["out"])
    names = {f for f, _ in r0["files"]}
    for need in ("model.safetensors", "config.json", "generation_config.json", "tokenizer.json", "README.md", "run_info.json", "eval/report.md", "eval/samples.jsonl", "training_curves.png"):
        check(need in names, f"upload folder contains {need}")
    check("model.pt" not in names and not any(n.startswith("best") or n == ".dlm_hf_upload" for n in names), "no pickled model.pt / best.json / marker file in the upload")
    check(json.loads((out0 / "config.json").read_text())["model_type"] == "dlm", "config.json carries model_type dlm")
    check(json.loads((out0 / "generation_config.json").read_text())["schedule"] == "cosine", "generation_config.json uses the schedule the RL run recorded (run_info recipe.schedule)")

    published_ri = json.loads((out0 / "run_info.json").read_text())
    check(published_ri["algorithm"] == "diffu-grpo-surrogate" and published_ri["recipe"]["updates"] == 50 and "batch_size" not in published_ri["recipe"],
          "published run_info.json is the real RL recipe, not the pre-training-shaped stand-in")

    gc = json.loads((out0 / "generation_config.json").read_text())
    check(gc["max_new_tokens"] == 256 and gc["tokens_per_step"] == 4 and gc["schedule"] == "cosine", "generation_config uses the RL capacity (256) and steps (64 -> 4 tokens/step)")

    # ---- the uploaded weights ARE the selected checkpoint
    loaded = load_model(out0)
    check(loaded.lm_head.weight is loaded.tok_emb.weight, "uploaded model keeps tied embeddings")
    check(all(torch.equal(loaded.state_dict()[k], best_model.state_dict()[k]) for k in best_model.state_dict()), "uploaded weights = best/")
    check(not all(torch.equal(loaded.state_dict()[k], final_model.state_dict()[k]) for k in final_model.state_dict()), "...and differ from final/")
    r1 = RP.publish_rl(run, "me/dlm-rl", "me/dlm-sft", ckpt="final", dry_run=True, out_dir=d / "out1", log=log)
    l1 = load_model(r1["out"])
    check(all(torch.equal(l1.state_dict()[k], final_model.state_dict()[k]) for k in final_model.state_dict()), "ckpt='final' uploads final/")

    # ---- the card
    card_text = (out0 / "README.md").read_text()
    check("**Known flaw:**" in card_text, "an RL run without recorded layouts states the length-leak flaw on its card")
    import rl_publish as RP
    fixed = RP.render_rl_card("u/r", "apache-2.0", None, {"recipe": {}, "sft_layout": "row", "base_packing": "stream"}, 1_000_000, "final", None, None)
    check("Known flaw" not in fixed and "row layout" in fixed, "a stream-base, row-SFT RL run is described as fixed")
    card = ModelCard.load(out0 / "README.md")
    check(card.data.license == "apache-2.0" and card.data.pipeline_tag == "text-generation" and card.data.library_name == "dlm", "card metadata: license, pipeline, library")
    check(card.data.base_model == "me/dlm-sft" and "reinforcement-learning" in card.data.tags and "grpo" in card.data.tags, "card names the SFT base model and RL tags")
    check("diffu-GRPO" in card_text or "diffu-grpo" in card_text, "card describes the RL algorithm")
    check("words-sentence-v1" in card_text and "no reward model" in card_text, "card states the reward and that no reward model is used")
    check("optimizer update 25 of 50" in card_text, "card says which update the best/ checkpoint is")
    check("+0.047 [-0.010, +0.100]" in card_text and "not established" in card_text, "card embeds the comparison and the interval caveat")
    check("0.542" in card_text and "0.667" in card_text and "optimistic" in card_text, "card reports the selection-set numbers as optimistic")
    check("coherence" in card_text and "`transformers` model" in card_text, "card states the proxy limitation and how to load it")
    check("has not been done" not in card_text and "trained from scratch" not in card_text.split("## Training data")[0].replace("pre-trained", ""), "card is not the pre-training card")
    check("`final/` of the run" in (out1 := Path(r1["out"]) / "README.md").read_text(), "final/ card says it is final/")
    check(r1["report_status"] == "stale" and r1["has_eval_report"] is False and "eval/report.md" not in {f for f, _ in r1["files"]} and "+0.047" not in out1.read_text(),
          "a report made for best/ is NOT embedded on the final/ card (stale: it describes other weights)")
    check(any("WARNING: eval report is stale" in l for l in logs), "the stale report is warned about")
    check(r0["report_status"] == "matched" and "median story was 253 tokens at a 256-slot capacity" in card_text, "a matching report is embedded, and the story-length line comes from it")
    check("fills a fixed response window" not in card_text, "no hardcoded length claim when the report supplies one")
    check("--max-new-tokens 256" in card_text and "64 denoising steps" in card_text and "no `--steps`" in card_text, "how-to command matches the evaluated capacity and says the CLI cannot set steps")

    # ---- no comparison report: the card must claim no improvement
    shutil.rmtree(run / "eval_rl_test")
    r2 = RP.publish_rl(run, "me/dlm-rl", "me/dlm-sft", dry_run=True, out_dir=d / "out2", log=log)
    c2 = (Path(r2["out"]) / "README.md").read_text()
    check("not established" not in c2, "no table -> no 'interval' caveat line")
    check(r2["has_eval_report"] is False and "no improvement is claimed" in c2 and "eval/report.md" not in {f for f, _ in r2["files"]}, "no report -> the card claims no improvement")
    check(any("NO usable comparison report" in l for l in logs), "the log warns when the report is missing")
    shutil.copytree(d / "run_nobest" / "eval_rl_test", run / "eval_rl_test")

    # ---- a report whose weights hash does not match (best/ replaced after more training) is not embedded; no report.json -> unverifiable
    good_json = (run / "eval_rl_test" / "report.json").read_text()
    (run / "eval_rl_test" / "report.json").write_text(json.dumps({"rl": {"weights_sha256": "0" * 64}}))
    r_stale = RP.publish_rl(run, "me/dlm-rl", "me/dlm-sft", dry_run=True, out_dir=d / "out2b", log=log)
    check(r_stale["report_status"] == "stale" and "no improvement is claimed" in (Path(r_stale["out"]) / "README.md").read_text() and
          "+0.047" not in (Path(r_stale["out"]) / "README.md").read_text(), "stale report (other weights): not embedded, the card claims no improvement")
    (run / "eval_rl_test" / "report.json").unlink()
    r_unv = RP.publish_rl(run, "me/dlm-rl", "me/dlm-sft", dry_run=True, out_dir=d / "out2c", log=log)
    check(r_unv["report_status"] == "unverifiable" and not r_unv["has_eval_report"], "report.md without report.json cannot be verified: not embedded")
    (run / "eval_rl_test" / "report.json").write_text(good_json)

    # ---- real upload path with the fake API
    apis = []
    factory = lambda tok: apis.append(FakeApi(tok)) or apis[-1]  # noqa: E731
    r3 = RP.publish_rl(run, "me/dlm-rl", "me/dlm-sft", token=SECRET, api_factory=factory, out_dir=d / "out3", log=log)
    api = apis[0]
    check(r3["uploaded"] and r3["url"] == "https://huggingface.co/me/dlm-rl" and r3["private"] is True, "upload reports the URL; private by default")
    check(api.token == SECRET and api.created[0]["private"] is True and api.created[0]["repo_type"] == "model" and api.created[0]["exist_ok"] is True, "repo created private, exist_ok")
    up = api.uploaded[0]
    check("RL fine-tuned" in up["kw"]["commit_message"] and "model.safetensors" in up["files"] and ".dlm_hf_upload" in up["kw"]["ignore_patterns"], "commit message names RL; marker ignored")
    check(up["gen"]["schedule"] == "cosine", "uploaded generation_config has the run's schedule")
    check(SECRET not in "\n".join(logs) and SECRET not in up["readme"], "the token never appears in logs or the card")
    apis.clear()
    RP.publish_rl(run, "me/dlm-rl", "me/dlm-sft", private=False, token=SECRET, api_factory=factory, out_dir=d / "out3b", log=log)
    check(apis[0].created[0]["private"] is False and any("PUBLIC" in l for l in logs), "private=False is explicit and logged as PUBLIC")

    # ---- refusals
    import os
    saved = {k: os.environ.pop(k, None) for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")}
    orig_get_token = H.get_token
    H.get_token = lambda: None
    try:
        RP.publish_rl(run, "me/dlm-rl", "me/dlm-sft", api_factory=factory, out_dir=d / "out4", log=log)
        check(False, "no token must raise")
    except H.HubError as e:
        check("HF_TOKEN" in str(e), "missing token: a clear message naming HF_TOKEN")
    finally:
        H.get_token = orig_get_token
        for k, v in saved.items():
            if v is not None:
                os.environ[k] = v
    for bad in ("not a repo id", "onlyname", "a/b/c"):
        try:
            RP.publish_rl(run, bad, dry_run=True, out_dir=d / "out5", log=log)
            check(False, f"repo id {bad!r} must be refused")
        except H.HubError:
            check(True)
    try:
        RP.publish_rl(run, "me/dlm-rl", "me/dlm-sft", license="", dry_run=True, out_dir=d / "out5", log=log)
        check(False, "empty license must be refused")
    except H.HubError:
        check(True)
    failing = lambda tok: FakeApi(tok, fail=True)  # noqa: E731
    try:
        RP.publish_rl(run, "me/dlm-rl", "me/dlm-sft", token=SECRET, api_factory=failing, out_dir=d / "out6", log=log)
        check(False, "a failed upload must raise")
    except H.HubError as e:
        check("upload to me/dlm-rl failed" in str(e) and SECRET not in str(e), "upload failure: wrapped in HubError, token scrubbed from the message")

    # ---- the CLI
    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = RP.main(["--run", str(run), "--repo-id", "me/dlm-rl", "--base", "me/dlm-sft", "--dry-run", "--out", str(d / "out7")])
    check(code == 0 and "Dry run" in buf.getvalue(), "CLI --dry-run works")
    with contextlib.redirect_stdout(io.StringIO()):
        check(RP.main(["--run", str(d / "missing"), "--dry-run"]) == 2, "CLI returns 2 on an unusable run folder")
exit_with("test_rl_publish")
