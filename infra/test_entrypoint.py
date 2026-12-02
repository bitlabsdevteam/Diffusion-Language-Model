"""Tests for infra/entrypoint.py: base release + optional SFT / RL releases from a fake S3 (no AWS, no boto3 needed). Run from DLM/:

    .venv/bin/python infra/test_entrypoint.py
"""
import hashlib
import json
import os
import shutil
import sys
import tempfile
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "infra")]
import entrypoint as E  # noqa: E402

PASS = FAIL = 0


def ok(cond, msg):
    global PASS, FAIL
    if cond:
        PASS += 1
    else:
        FAIL += 1
        print("  FAIL:", msg)


def release_files(version, schedule="linear", with_marker=True, tamper=False):
    files = {"config.json": b"{}", "model.safetensors": b"weights-" + version.encode(), "tokenizer/tokenizer.json": b"{}"}
    marker = {"model_version": version, "code_ref": "abc", "schedule": schedule,
              "sha256": {k: hashlib.sha256(v).hexdigest() for k, v in files.items()}}
    if tamper:
        files["model.safetensors"] = b"corrupted"
    if with_marker:
        files["deployment.json"] = json.dumps(marker).encode()
    return files


class FakeS3:
    def __init__(self, tree):  # {"models/tinystories/<version>/": {relative path: bytes}}
        self.keys = {prefix + name: data for prefix, files in tree.items() for name, data in files.items()}

    def get_paginator(self, _name):
        outer = self

        class P:
            def paginate(self, Bucket, Prefix):
                yield {"Contents": [{"Key": k} for k in sorted(outer.keys) if k.startswith(Prefix)]}

        return P()

    def download_file(self, bucket, key, target):
        Path(target).write_bytes(self.keys[key])


def uri(version):
    return f"s3://bkt/models/tinystories/{version}"


def tree(**versions):
    return {f"models/tinystories/{v}/": files for v, files in versions.items()}


tmp = Path(tempfile.mkdtemp(prefix="entry_test_"))
try:
    # ---- fetch_extra
    os.environ.pop("DLM_RL_MODEL_DIR", None)
    c = FakeS3(tree(**{"rl-v1": release_files("rl-v1")}))
    got = E.fetch_extra(c, "rl", uri("rl-v1"), tmp / "rl")
    ok(got is True and os.environ["DLM_RL_MODEL_DIR"] == str(tmp / "rl"), "a published release is downloaded and DLM_RL_MODEL_DIR is set")
    ok((tmp / "rl" / "tokenizer" / "tokenizer.json").is_file() and (tmp / "rl" / "deployment.json").is_file(), "files land under the release folder")

    os.environ.pop("DLM_RL_MODEL_DIR", None)
    got = E.fetch_extra(FakeS3({}), "rl", uri("rl-v9"), tmp / "rl-missing")
    ok(got is False and "DLM_RL_MODEL_DIR" not in os.environ, "nothing published yet: skipped, the variable stays unset")

    for label, files, exc in (("partial upload (no deployment.json)", release_files("rl-p", with_marker=False), FileNotFoundError),
                              ("tampered weights", release_files("rl-t", tamper=True), ValueError)):
        try:
            E.fetch_extra(FakeS3(tree(**{label.split()[0]: files})), "rl", uri(label.split()[0]), tmp / ("x-" + label.split()[0]))
            ok(False, f"{label} must stop the container")
        except exc:
            ok(True, "")
        ok("DLM_RL_MODEL_DIR" not in os.environ, f"{label}: the variable is not set")

    # ---- main(): base + sft + rl, then exec uvicorn
    fake_boto = types.ModuleType("boto3")
    s3 = FakeS3(tree(**{"base-v1": release_files("base-v1"), "sft-v1": release_files("sft-v1"), "rl-v1": release_files("rl-v1", "cosine")}))
    fake_boto.client = lambda *_a, **_k: s3
    sys.modules["boto3"] = fake_boto
    execs = []
    E.os.execvp = lambda prog, argv: execs.append((prog, argv))

    def run(env):
        for k in ("DLM_SFT_MODEL_DIR", "DLM_RL_MODEL_DIR", "DLM_SFT_MODEL_URI", "DLM_RL_MODEL_URI"):
            os.environ.pop(k, None)
        os.environ.update(env)
        execs.clear()
        E.main()

    root = {"DLM_MODEL_DIR": str(tmp / "m1"), "DLM_MODEL_URI": uri("base-v1"), "MODEL_VERSION": "base-v1",
            "DLM_SFT_DOWNLOAD_DIR": str(tmp / "m1-sft"), "DLM_RL_DOWNLOAD_DIR": str(tmp / "m1-rl")}
    run({**root, "DLM_SFT_MODEL_URI": uri("sft-v1"), "DLM_RL_MODEL_URI": uri("rl-v1")})
    ok(os.environ.get("DLM_SFT_MODEL_DIR") == str(tmp / "m1-sft") and os.environ.get("DLM_RL_MODEL_DIR") == str(tmp / "m1-rl"),
       "all three releases fetched and both directories exported")
    ok(len(execs) == 1 and "serve:app" in execs[0][1], "the API is started after the downloads")
    ok(json.loads((tmp / "m1-rl" / "deployment.json").read_text())["schedule"] == "cosine", "each release keeps its own deployment.json")

    run({**root, "DLM_MODEL_DIR": str(tmp / "m2"), "DLM_SFT_MODEL_URI": uri("sft-v1"), "DLM_RL_MODEL_URI": uri("rl-not-yet"),
         "DLM_SFT_DOWNLOAD_DIR": str(tmp / "m2-sft"), "DLM_RL_DOWNLOAD_DIR": str(tmp / "m2-rl")})
    ok(os.environ.get("DLM_SFT_MODEL_DIR") and "DLM_RL_MODEL_DIR" not in os.environ and len(execs) == 1,
       "RL not published yet: the server still starts, with base and SFT")

    os.environ["DLM_RL_MODEL_DIR"] = "/stale"
    run({**root, "DLM_MODEL_DIR": str(tmp / "m3")})
    ok("DLM_SFT_MODEL_DIR" not in os.environ and "DLM_RL_MODEL_DIR" not in os.environ, "no extra URIs: no extra directories (a stale path is dropped)")

    s3.keys.update({"models/tinystories/rl-bad/" + k: v for k, v in release_files("rl-bad", tamper=True).items()})
    try:
        run({**root, "DLM_MODEL_DIR": str(tmp / "m4"), "DLM_RL_MODEL_URI": uri("rl-bad"), "DLM_RL_DOWNLOAD_DIR": str(tmp / "m4-rl")})
        ok(False, "a corrupt RL release must stop the container")
    except ValueError as exc:
        ok("Checksum" in str(exc) and not execs, "a corrupt RL release stops the container before the API starts")
finally:
    shutil.rmtree(tmp, ignore_errors=True)

print(f"\n{PASS} passed, {FAIL} failed")
sys.exit(1 if FAIL else 0)
