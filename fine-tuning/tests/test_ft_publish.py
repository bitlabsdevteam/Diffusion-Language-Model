"""Offline test of ft_publish (SFT model card + upload folder) with a fake Hub API. python fine-tuning/tests/test_ft_publish.py"""
import json
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _path  # noqa: E402,F401
from _check import check, exit_with  # noqa: E402

import torch  # noqa: E402
import ft_publish as P  # noqa: E402
from dlm import hub as H  # noqa: E402
from dlm.model import DLMConfig, DiffusionTransformerLM  # noqa: E402

REPO = "bitlabsdb/dlm-tinystories-36m-instruct"
check(P.DEFAULT_REPO_ID == REPO, "default repo id is the agreed name")


class FakeApi:
    def __init__(self, calls):
        self.calls = calls

    def create_repo(self, **kw):
        self.calls.append(("create_repo", kw))

    def upload_folder(self, **kw):
        kw["files"] = sorted(str(p.relative_to(kw["folder_path"])) for p in Path(kw["folder_path"]).rglob("*") if p.is_file())
        self.calls.append(("upload_folder", kw))


with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    run = root / "run"
    final = run / "final"
    torch.manual_seed(0)
    model = DiffusionTransformerLM(DLMConfig.from_preset("tiny", vocab_size=8192, seq_len=96)).eval()
    model.save_pretrained(final)
    shutil.copytree(_path.DLM_ROOT / "tokenizer", final / "tokenizer")
    (final / "run_info.json").write_text(json.dumps({
        "task": "sft", "recipe": {"init_from": "x", "steps": 3000, "batch_size": 32, "lr": 3e-5, "warmup": 200, "min_lr_ratio": 0.1,
                   "weight_decay": 0.1, "beta1": 0.9, "beta2": 0.999, "clip": 1.0, "seq_len": 512, "seed": 42, "schedule": "linear",
                   "plain_prob": 0.15, "lora_r": 0, "lora_alpha": None, "lora_dropout": 0.0, "train_examples": 420000},
        "parameters": model.num_parameters(), "final_val_bound": 1.234, "base_eval": {"val": 2.5}}))
    (final / "history.json").write_text("[]")
    (run / "control_eval").mkdir()
    (run / "control_eval" / "control_report.md").write_text("# control report\nwords: SFT 0.9 vs base 0.3\n")
    (run / "control_eval" / "control_samples.md").write_text("# samples\n")

    out = root / "hf"
    calls = []
    r = P.publish_sft(run, out_dir=out, dry_run=True, log=lambda *a: None)
    check(not r["uploaded"] and r["private"], "dry run uploads nothing and is private")
    names = {f for f, _ in r["files"]}
    for need in ("README.md", "model.safetensors", "config.json", "tokenizer.json", "eval/control_report.md", "eval/control_samples.md"):
        check(need in names, f"upload folder has {need}")
    card = (out / "README.md").read_text()
    check(REPO in card and "instruction-tuned" in card.lower(), "card names the repo and says instruction-tuned")
    check("roneneldan/TinyStoriesInstruct" in card, "card names the SFT dataset")
    check("bitlabsdb/dlm-tinystories-36m" in card and "base_model" in card, "card names the base model")
    check("has not been done" not in card and "trained from scratch on the" not in card.split("## Intended")[0].split("pre-trained")[0], "card does not claim 'no fine-tuning'")
    check("words: SFT 0.9 vs base 0.3" in card, "card embeds the control report")
    check("3000" in card and "3e-05" in card, "card shows the real recipe")
    check("Known flaw (packed SFT layout)" in card and "whole examples packed" in card,
          "a recipe without a layout (made before --layout) is a packed run: the card states the known flaw")
    import ft_publish as FP
    row_card = FP.render_sft_card(REPO, "apache-2.0", "bitlabsdb/dlm-tinystories-36m",
                                  {"recipe": {"layout": "row", "eos_tail_weight": 0.1}}, 1_000_000, None)
    check("one example per row" in row_card and "Known flaw" not in row_card, "a row-layout run's card describes the row layout, no flaw")
    check("run_ft.py generate --ckpt" in card and "--hf" not in card, "usage points at run_ft.py generate, not run.py --hf")
    # the folder is loadable by the SFT generate path's loader
    import ft_sample  # noqa: F401
    from dlm.sample import load_checkpoint
    m2, _tok = load_checkpoint(str(out), device="cpu")
    check(m2.config.vocab_size == 8192, "published folder loads with load_checkpoint")

    # real publish path with a fake API: private repo + upload to the agreed name
    r = P.publish_sft(run, out_dir=root / "hf2", token="x", api_factory=lambda t: FakeApi(calls), log=lambda *a: None)
    check(r["uploaded"] and r["url"] == f"https://huggingface.co/{REPO}", "url uses the agreed repo name")
    kinds = [c[0] for c in calls]
    check(kinds == ["create_repo", "upload_folder"], "create then upload")
    check(calls[0][1]["private"] is True and calls[0][1]["repo_id"] == REPO, "repo created private with the agreed name")
    check(H.MARKER in calls[1][1]["ignore_patterns"], "marker file is excluded from the upload")
    # no token -> clear error, no call
    import os
    old = {k: os.environ.pop(k, None) for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")}
    try:
        orig = H.get_token
        H.get_token = lambda: None
        try:
            P.publish_sft(run, out_dir=root / "hf3", api_factory=lambda t: FakeApi([]), log=lambda *a: None)
            check(False, "missing token must raise")
        except H.HubError as e:
            check("HF_TOKEN" in str(e), "missing token message names HF_TOKEN")
        finally:
            H.get_token = orig
    finally:
        for k, v in old.items():
            if v is not None:
                os.environ[k] = v
    try:
        P.publish_sft(run, repo_id="bad name", dry_run=True, log=lambda *a: None)
        check(False, "bad repo id must raise")
    except H.HubError:
        check(True)
exit_with("test_ft_publish")
