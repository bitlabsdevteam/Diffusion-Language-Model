"""Offline checks of rl-training/rl_colab.ipynb: valid notebook, every code cell compiles, and every shell command in it parses with the
REAL argument parsers (so a renamed flag breaks this test, not a Colab session). The notebook is never run here.
python rl-training/tests/test_rl_colab.py"""
import json
import re
import shlex
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _rlpath  # noqa: E402,F401
from _check import check, exit_with  # noqa: E402

import rl_audit  # noqa: E402
import rl_eval  # noqa: E402
import rl_train  # noqa: E402
import run_rl  # noqa: E402

NB = _rlpath.RL_DIR / "rl_colab.ipynb"
nb = json.loads(NB.read_text())
cells = nb["cells"]
code = [c for c in cells if c["cell_type"] == "code"]
src = lambda c: "".join(c["source"])  # noqa: E731

check(nb["nbformat"] == 4 and len(cells) == 16 and len(code) == 15, f"16 cells (1 markdown + 15 code), got {len(cells)}/{len(code)}")
check(all(c["outputs"] == [] and c["execution_count"] is None for c in code), "outputs are cleared")
check(len({c["id"] for c in cells}) == len(cells), "cell ids are unique")
check(nb["metadata"].get("accelerator") == "GPU", "notebook asks for a GPU")
check(all(re.match(rf"# {i}\. ", src(c)) for i, c in enumerate(code, 1)), "code cells are numbered 1..15 in order (the text refers to them by number)")

# every code cell compiles once Colab magics are neutralised
for i, c in enumerate(code, 1):
    lines = [(l[:len(l) - len(l.lstrip())] + "pass" if l.lstrip().startswith(("!", "%")) else l) for l in src(c).split("\n")]
    try:
        compile("\n".join(lines), f"cell{i}", "exec")
        check(True)
    except SyntaxError as e:
        check(False, f"cell {i} does not compile: {e}")

# run cell 1 (settings) with a fake google.colab so the variables exist
fake = types.ModuleType("google.colab")
fake.drive = types.SimpleNamespace(mount=lambda *_a, **_k: None)
sys.modules["google"], sys.modules["google.colab"] = types.ModuleType("google"), fake
g: dict = {}
exec(compile(src(code[0]), "cell1", "exec"), g)
for k in ("INIT_FROM", "RUN_NAME", "UPDATES", "LR", "PROMPTS_PER_BATCH", "GROUP_SIZE", "CAPACITY", "DENOISE_STEPS", "EVAL_EVERY", "EVAL_PROMPTS",
          "SELECT_METRIC", "PUSH_TO_HUB", "HF_REPO_ID", "HF_PRIVATE", "LICENSE", "N_TRAIN", "N_VAL", "N_TEST", "N_TEST_PROMPTS", "QUIT_WHEN_DONE", "OUT", "RUN", "RL_DATA", "PRE_CACHE"):
    check(k in g, f"cell 1 defines {k}")
check(g["QUIT_WHEN_DONE"] is False and g["OUT"].startswith("/content/drive/MyDrive/"), "the session is kept by default; outputs go to Drive")
check(g["PUSH_TO_HUB"] is True and g["HF_PRIVATE"] is True and re.match(r"^[\w.-]+/[\w.-]+$", g["HF_REPO_ID"]), "upload is on by request, but the repo is private by default and the id is well formed")
check(g["HF_REPO_ID"] != g["INIT_FROM"], "the RL model goes to its own repo, never over the SFT repo")
check(g["PROMPTS_PER_BATCH"] >= 1 and g["GROUP_SIZE"] >= 2, "group size >= 2 (G=1 has no advantage signal)")

# values the shell lines reference
g.update({"BASE": "/content/base", "CKPT": g["RUN"] + "/best", "PRE_ARG": f"--pretrain-cache {g['PRE_CACHE']}"})
parsers = {"prep": run_rl.build_prep_parser(), "audit": rl_audit.build_parser(), "train": rl_train.build_parser(), "eval": rl_eval.build_parser()}
seen = set()
for i, c in enumerate(code, 1):
    for line in src(c).split("\n"):
        line = line.strip()
        if not line.startswith("!python"):
            continue
        line = line.split("#")[0].strip().lstrip("!")
        line = re.sub(r"\$(\w+)", lambda m: str(g[m.group(1)]), line)
        argv = shlex.split(line)
        script, cmd, rest = argv[1], argv[2], argv[3:]
        if script == "rl-training/run_rl.py" and cmd in parsers:
            try:
                parsers[cmd].parse_args(rest)
                check(True)
                seen.add(cmd)
            except SystemExit:
                check(False, f"cell {i}: `{cmd}` arguments are rejected by the real parser: {' '.join(rest)}")
        elif script == "rl-training/run_rl.py" and cmd == "test":
            check(True)
            seen.add("test")
        elif script == "fine-tuning/run_ft.py" and cmd == "generate":
            ft = (_rlpath.FT_DIR / "run_ft.py").read_text()
            flags = [a for a in rest if a.startswith("--")]
            check(all(f'"{f}"' in ft for f in flags), f"cell {i}: generate flags exist in fine-tuning/run_ft.py ({flags})")
            seen.add("generate")
        else:
            check(False, f"cell {i}: unexpected shell command {line}")
check(seen == {"prep", "audit", "train", "eval", "test", "generate"}, f"notebook runs every stage ({sorted(seen)})")

# the train cell resumes, and the recipe flags it passes are the ones the notebook documents as recipe values
train_line = next(l for c in code for l in src(c).split("\n") if l.startswith("!python rl-training/run_rl.py train"))
check("--resume" in train_line and "--updates $UPDATES" in train_line, "train cell is resumable and takes UPDATES")
check("$PRE_ARG" in train_line, "retention guard is optional (PRE_ARG empty when the token cache is absent)")

# safety: no secrets, no Hub upload, session end is guarded, repo/fallback present
full = "\n".join(src(c) for c in cells)
check("AWS_credential" not in full.replace("Never put `AWS_credential.md`", "") and "hf_" not in full.replace("hf_hub", ""), "no credentials in the notebook")
pub = src(code[13])
check(pub.startswith("# 14. Publish"), "cell 14 is the publish cell")
check("if PUSH_TO_HUB:" in pub and "except Exception as e:" in pub and "print(\"publish failed:\"" in pub, "publish cell is guarded by PUSH_TO_HUB and cannot stop the session-end cell")
check("publish_rl(RUN, HF_REPO_ID" in pub and "private=HF_PRIVATE" in pub and "license=LICENSE" in pub and "token=HF_TOKEN" in pub and "ckpt=os.path.basename(CKPT)" in pub,
      "publish cell passes the run, repo, privacy, licence, token and the selected checkpoint")
check(not re.search(r"print\([^)]*HF_TOKEN", full) and "upload_folder" not in full and "HfApi" not in full, "the token is never printed and the notebook does not call the Hub API directly")
check(pub.index("try:") < pub.index('print("target repo:"'), "the status print sits inside the try (a skipped cell 12 cannot stop 'Run all')")
check(sum(1 for c in code for l in src(c).split("\n") if "userdata.get(" in l and not l.lstrip().startswith("#")) == 1 and "from rl_publish import publish_rl" in pub, "the secret is read in exactly one place")
check(src(code[12]).startswith("# 13. Matched") and src(code[11]).startswith("# 12. Pick"), "the comparison (13) runs before the publish cell so the card can embed it")
last = src(code[-1])
check(last.startswith("# 15. End the session"), "cell 15 ends the session")
check("QUIT_WHEN_DONE and ok" in last and "final/model.pt" in last and "report.json" in last, "last cell ends the session only when the model and report are saved")
check("github.com/bitlabsdevteam/Diffusion-Language-Model" in src(code[1]) and "MyDrive" in src(code[2]) or "rl-training" in src(code[2]), "clone cell + Drive fallback for an unpushed rl-training/")
check("Never run" not in full and "not established" in full, "the notebook states the pilot result honestly")
exit_with("test_rl_colab")
