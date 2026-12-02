"""Run the inference API + /demo on this machine with the base model and, optionally, the fine-tuned (SFT) model.

    .venv/bin/python infra/run_local.py --base checkpoints/hub_linear_step21000 --sft <run>/final [--rl <rl run>/best] [--device cpu|mps|cuda] [--port 8000]

--base / --sft / --rl take a checkpoint folder (final/, best/, a Hub export) or a Hugging Face repo id (downloaded with the HF_TOKEN /
cached login, as dlm.hub does). Then open http://127.0.0.1:8000/demo and pick the model in the drop-down; the API takes the same
choice in the `model` field ("base" | "sft" | "rl") of POST /v1/chat/completions, and GET /v1/models lists what is loaded.
Binds to 127.0.0.1 only. The AWS path is unchanged (it sets DLM_MODEL_DIR / DLM_CODE_REF itself; see infra/README.md).
"""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "infra")]


def resolve(spec: str) -> Path:
    """A folder as given, else a Hugging Face repo id ('user/name') downloaded to the local cache."""
    p = Path(spec).expanduser()
    if p.is_dir():
        return p.resolve()
    if "/" in spec and not spec.startswith((".", "/", "~")):
        from dlm.hub import download_snapshot

        print(f"downloading {spec} from the Hugging Face Hub ...", flush=True)
        return Path(download_snapshot(spec))
    raise SystemExit(f"error: {spec!r} is neither an existing folder nor a Hub repo id (user/name)")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, help="the pre-trained model: folder or Hub repo id")
    ap.add_argument("--sft", default=None, help="the fine-tuned model: folder or Hub repo id (omit to serve the base model only)")
    ap.add_argument("--rl", default=None, help="the RL fine-tuned model (RL_model in the drop-down): folder or Hub repo id")
    ap.add_argument("--device", default="cpu", choices=("cpu", "mps", "cuda"))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args(argv)
    os.environ.update(DLM_LOCAL="1", DLM_DEVICE=a.device, DLM_MODEL_DIR=str(resolve(a.base)), DLM_CODE_REF="local")
    if a.sft:
        os.environ["DLM_SFT_MODEL_DIR"] = str(resolve(a.sft))
    else:
        os.environ.pop("DLM_SFT_MODEL_DIR", None)
    if a.rl:
        os.environ["DLM_RL_MODEL_DIR"] = str(resolve(a.rl))
    else:
        os.environ.pop("DLM_RL_MODEL_DIR", None)
    for env, spec in (("DLM_BASE_VERSION", a.base), ("DLM_SFT_VERSION", a.sft), ("DLM_RL_VERSION", a.rl)):  # a Hub snapshot folder is named by its commit hash: label it by repo
        if spec and not Path(spec).expanduser().is_dir():
            os.environ[env] = spec.split("/")[-1]
    import uvicorn

    import serve  # noqa: F401  (imported after the environment is set; uvicorn runs its lifespan, which loads the models)

    print(f"demo: http://{a.host}:{a.port}/demo   models: http://{a.host}:{a.port}/v1/models", flush=True)
    uvicorn.run(serve.app, host=a.host, port=a.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
