"""Tests for the streaming endpoint in infra/serve.py (POST /v1/chat/completions). Run from DLM/:

    .venv/bin/python infra/test_serve.py

A real uvicorn server runs in a thread and is called with http.client / raw sockets (no httpx needed); the model is a
random-weight "tiny" one (text is noise: only the protocol, the parity with dlm.sample and the lock handling are tested).
Stub models with scripted logits cover what random weights cannot: an end token committed in the middle of a block, a
character split across tokens, and grad mode across threads.
"""
import http.client
import json
import os
import shutil
import socket
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "infra")]

import torch  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

from dlm.cleaning import clean_story  # noqa: E402
from dlm.data import HEADER  # noqa: E402
from dlm.model import DLMConfig, DiffusionTransformerLM  # noqa: E402
from dlm.sample import diffusion_generate, generate_text, load_checkpoint  # noqa: E402

PASS = FAIL = 0


def ok(cond, msg):
    global PASS, FAIL
    if cond:
        PASS += 1
    else:
        FAIL += 1
        print("  FAIL:", msg)


# ---------------------------------------------------------------- the server
tmp = Path(tempfile.mkdtemp(prefix="serve_test_"))
torch.manual_seed(0)
DiffusionTransformerLM(DLMConfig.from_preset("tiny")).save_pretrained(tmp / "model")
shutil.copytree(ROOT / "tokenizer", tmp / "model" / "tokenizer")
(tmp / "model" / "deployment.json").write_text(json.dumps({"model_version": "test-v1", "schedule": "cosine", "code_ref": "abc"}))
# the fine-tuned model: different random weights (so a test can tell which model answered) and a LINEAR schedule (the base is cosine);
# like a real fine-tuning run it has no deployment.json, only run_info.json with the recipe
torch.manual_seed(1)
(tmp / "sft_run").mkdir()
DiffusionTransformerLM(DLMConfig.from_preset("tiny")).save_pretrained(tmp / "sft_run" / "final")
shutil.copytree(ROOT / "tokenizer", tmp / "sft_run" / "final" / "tokenizer")
(tmp / "sft_run" / "final" / "run_info.json").write_text(json.dumps({"task": "sft", "recipe": {"schedule": "linear"}}))
# the RL model: third set of random weights, and an S3-style release (deployment.json) whose code_ref differs from the container's
# ("abc"): only the base model's code revision is compared, so it must load
torch.manual_seed(2)
(tmp / "rl_model").mkdir()
DiffusionTransformerLM(DLMConfig.from_preset("tiny")).save_pretrained(tmp / "rl_model")
shutil.copytree(ROOT / "tokenizer", tmp / "rl_model" / "tokenizer")
(tmp / "rl_model" / "deployment.json").write_text(json.dumps({"model_version": "rl-test-v1", "schedule": "linear", "code_ref": "other-commit"}))
os.environ.update(DLM_MODEL_DIR=str(tmp / "model"), DLM_DEVICE="cpu", DLM_CODE_REF="abc", DLM_SFT_MODEL_DIR=str(tmp / "sft_run" / "final"),
                  DLM_RL_MODEL_DIR=str(tmp / "rl_model"))
os.environ.pop("DLM_SFT_VERSION", None)
os.environ.pop("DLM_RL_VERSION", None)
sys.path.insert(0, str(ROOT / "fine-tuning"))
import serve  # noqa: E402
import uvicorn  # noqa: E402

with socket.socket() as s:
    s.bind(("127.0.0.1", 0))
    PORT = s.getsockname()[1]
server = uvicorn.Server(uvicorn.Config(serve.app, host="127.0.0.1", port=PORT, log_level="error"))
threading.Thread(target=server.run, daemon=True).start()
for _ in range(100):
    if server.started:
        break
    time.sleep(0.1)
assert server.started, "server did not start"
MODEL, TOK = load_checkpoint(tmp / "model", "cpu")
MODEL.eval()
CHAT = "/v1/chat/completions"


def call(path, body, timeout=60):
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=timeout)
    c.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
    r = c.getresponse()
    return r.status, dict(r.getheaders()), r.read()


def chat(body, **kw):
    st, h, raw = call(CHAT, body, **kw)
    return st, h, json.loads(raw) if raw else None


def stream(body):
    """(status, list of parsed events, headers); the last event is the string "[DONE]" when the stream ended properly."""
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=60)
    c.request("POST", CHAT, json.dumps({**body, "stream": True}), {"Content-Type": "application/json"})
    r = c.getresponse()
    if r.status != 200:
        return r.status, [json.loads(r.read())], dict(r.getheaders())
    events = []
    while True:
        line = r.readline()
        if not line:
            break
        line = line.decode().strip()
        if line.startswith("data: "):
            events.append("[DONE]" if line[6:] == "[DONE]" else json.loads(line[6:]))
            if events[-1] == "[DONE]":
                break
    return r.status, events, dict(r.getheaders())


def user(text):
    return [{"role": "user", "content": text}]


def deltas(events):
    return [e["choices"][0]["delta"].get("content") for e in events[:-1] if e["choices"] and "content" in e["choices"][0]["delta"]][1:]


def base_text(prompt):
    return TOK.decode(TOK.encode(clean_story(prompt), add_special_tokens=False).ids, skip_special_tokens=True)


# ---------------------------------------------------------------- 1. /generate is untouched, chat matches the sampler
print("1. parity with dlm.sample")
st, _, raw = call("/generate", {"prompt": "", "max_new_tokens": 64, "seed": 3})
old = json.loads(raw)
ok(st == 200 and old["text"] == generate_text(MODEL, TOK, "", None, seed=3, max_new_tokens=64, schedule="cosine")["text"],
   "/generate still returns what generate_text returns")
cases = [dict(prompt="", seed=0), dict(prompt="", seed=1, block_length=0), dict(prompt="Once upon a time", seed=2),
         dict(prompt="Tom had a ball", seed=3, steps=12), dict(prompt="", seed=4, temperature=0.0),
         dict(prompt="Mia saw a cat", seed=5, temperature=1.3, block_length=16)]
for c in cases:
    ref = generate_text(MODEL, TOK, c["prompt"], None, seed=c["seed"], max_new_tokens=96, schedule="cosine",
                        steps=c.get("steps"), block_length=c.get("block_length", 32), temperature=c.get("temperature", 0.8))
    body = {"messages": user(c["prompt"]), "max_tokens": 96, "seed": c["seed"], "steps": c.get("steps"),
            "block_length": c.get("block_length", 32), "temperature": c.get("temperature", 0.8)}
    st, _, r = chat(body)
    ok(st == 200 and base_text(c["prompt"]) + r["choices"][0]["message"]["content"] == ref["text"], f"non-stream parity {c}")
    ok(r["usage"]["completion_tokens"] > 0 and r["model"] == "test-v1" and r["object"] == "chat.completion", f"shape {c}")
    for chunk in ("block", "prefix"):
        st, ev, h = stream({**body, "chunk": chunk})
        ok(st == 200 and ev[-1] == "[DONE]", f"{chunk}: stream ends with [DONE] {c}")
        ok(base_text(c["prompt"]) + "".join(d for d in deltas(ev) if d) == ref["text"], f"{chunk}: deltas concatenate to the sampler text {c}")
        ok(ev[0]["choices"][0]["delta"].get("role") == "assistant" and ev[0]["object"] == "chat.completion.chunk", "first chunk carries the role")
        last = ev[-2]
        ok(last["choices"][0]["finish_reason"] in ("stop", "length") and last["usage"]["completion_tokens"] == r["usage"]["completion_tokens"]
           and "forward_calls" in last["dlm"], "last chunk: finish_reason, usage, extras")
        ok(h["content-type"].startswith("text/event-stream") and h.get("cache-control") == "no-cache", "SSE headers")
    ok(len({e["id"] for e in ev[:-1]}) == 1, "one id for the whole stream")

# prefix streaming sends at least as many pieces as block streaming, and block streaming never sends partial blocks
_, evb, _ = stream({"messages": user(""), "max_tokens": 96, "seed": 0, "chunk": "block"})
_, evp, _ = stream({"messages": user(""), "max_tokens": 96, "seed": 0, "chunk": "prefix"})
ok(len(deltas(evp)) >= len(deltas(evb)) >= 1, "prefix chunks >= block chunks >= 1")

# ---------------------------------------------------------------- 2. diffusing
print("2. diffusing")
body = {"messages": user(""), "max_tokens": 64, "seed": 7}
r = chat(body)[2]
final = r["choices"][0]["message"]["content"]
st, ev, _ = stream({**body, "diffusing": True})
frames = deltas(ev)
ok(st == 200 and frames and frames[-1] == final, "the last diffusing frame is exactly the final text")
ok(all(f != "" for f in frames) and serve.MASK_GLYPH not in frames[-1], "the final frame has no mask glyph")
ok(serve.MASK_GLYPH in frames[0], "the first frame still has masked positions")
ok(len(frames) > len(deltas(stream({**body})[1])), "more frames than block chunks (one per denoising step)")
ok(len({tuple(f) for f in frames}) == len(frames), "no repeated frame")
st, h, r = chat({**body, "diffusing": True})
ok(st == 422 and "stream" in json.dumps(r), "diffusing without stream -> 422")

# ---------------------------------------------------------------- 3. request handling (OpenAI compatibility)
print("3. OpenAI-style requests")
st, _, r = chat({"model": "mercury-3", "messages": [{"role": "system", "content": "be nice"}, {"role": "user", "content": "Once upon a time"}],
                 "max_completion_tokens": 40, "max_tokens": 200, "top_p": 0.9, "stop": ["x"], "user": "u1", "stream_options": {"include_usage": True},
                 "frequency_penalty": 0.1})
ok(st == 200 and r["model"] == "test-v1", "unknown OpenAI fields are ignored; the served model version is echoed")
ok(r["usage"]["completion_tokens"] <= 40, "max_completion_tokens wins over max_tokens")
st, _, r = chat({"messages": [{"role": "user", "content": [{"type": "text", "text": "Once upon"}, {"type": "text", "text": " a time"}]}], "max_tokens": 8})
st2, _, r2 = chat({"messages": user("Once upon a time"), "max_tokens": 8})
ok(st == 200 and r["choices"] == r2["choices"], "content parts are joined")
for bad, why in [({"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "x"}]}, "last message not from the user"),
                 ({"messages": []}, "no messages"), ({"messages": user("hi"), "n": 2}, "n=2"),
                 ({"messages": user("hi"), "mode": "story"}, "story mode with opening words"),
                 ({"messages": user(""), "mode": "continue"}, "continue mode without opening words"),
                 ({"messages": user("x " * 3000)}, "prompt too long for the window"),
                 ({"messages": user("hi"), "max_tokens": 0}, "max_tokens 0"), ({"messages": user("hi"), "temperature": 3}, "temperature 3")]:
    st, _, _ = chat(bad)
    ok(st == 422, f"422 for: {why} (got {st})")
    st, evs, _ = stream(bad)
    ok(st == 422, f"422 before any byte is streamed for: {why}")
st, _, r = chat({"messages": user("hi"), "max_tokens": 4})
ok(st == 200, "no lock leaked after the 422s")

# ---------------------------------------------------------------- 4. scripted models: end token mid-block, UTF-8 split, threads
print("4. scripted model")
WORDS = TOK.encode(" the cat sat on a warm mat today", add_special_tokens=False).ids
END = TOK.token_to_id("<|end|>")


class Stub(torch.nn.Module):
    """Each response position p wants token token_at[p] (else a filler word) with a fixed confidence: later positions of a block
    first (order='rtl') or earlier ones first ('ltr'), whatever the context is."""

    def __init__(self, token_at, order="rtl", P=0):
        super().__init__()
        self.config = SimpleNamespace(seq_len=512, vocab_size=8192, mask_id=4, pad_id=0)
        self.w, self.token_at, self.order, self.P, self.grad_modes = torch.nn.Parameter(torch.zeros(1)), token_at, order, P, []

    def forward(self, ids):
        self.grad_modes.append(torch.is_grad_enabled())
        logits = torch.zeros(1, ids.shape[1], 8192)
        for p in range(self.P, ids.shape[1]):
            rel = p - self.P
            tok = self.token_at.get(rel, WORDS[rel % len(WORDS)])
            logits[0, p, tok] = 10 + (0.02 if self.order == "rtl" else -0.02) * (rel % 32)
        return logits


def decode_for(stub_tokens, order, prompt=""):
    prompt_ids = TOK.encode(clean_story(prompt), add_special_tokens=False).ids if prompt else []
    header = TOK.encode(HEADER, add_special_tokens=False).ids
    P = 1 + len(header) + len(prompt_ids)
    stub = Stub(stub_tokens, order, P)
    dec = serve.Decode(stub, TOK, prompt, None, max_new_tokens=96, steps=None, block_length=32, temperature=0.0, schedule="linear", seed=0)
    return stub, dec, header, prompt_ids


def drain(dec, chunk="prefix", diffusing=False):
    out = list(serve.content_stream(dec, chunk, diffusing))
    return [p for k, p in out if k == "content"], out[-1][1]


# 4a. an end token commits at position 5 while positions 0-4 are still masked (later positions first)
token_at = {5: END, 6: WORDS[0], 7: WORDS[1]}
for i in range(5):
    token_at[i] = WORDS[(i + 3) % len(WORDS)]
for chunk in ("block", "prefix"):
    stub, dec, header, prompt_ids = decode_for(token_at, "rtl")
    pieces, info = drain(dec, chunk)
    expect = TOK.decode([token_at[i] for i in range(5)], skip_special_tokens=True)
    ok("".join(pieces) == expect, f"{chunk}: nothing after the first end token is streamed (got {''.join(pieces)!r})")
    ok(info["truncated"] is False and len(info["story"]) == 5, f"{chunk}: story cut at the end token")
    ref = diffusion_generate(Stub(token_at, "rtl", len(dec.prefix)), TOK, header, prompt_ids, max_new_tokens=96, temperature=0.0, schedule="linear")
    ok(ref["text"] == expect, f"{chunk}: same text as dlm.sample.diffusion_generate")
    ok(info["forward_calls"] == ref["forward_calls"], f"{chunk}: same number of model calls")
# that run had the end token committed before the prefix was complete: a frame must not show anything after it
stub, dec, *_ = decode_for(token_at, "rtl")
frames, _ = drain(dec, "block", diffusing=True)
drop = next((i for i in range(1, len(frames)) if len(frames[i]) < len(frames[i - 1])), None)  # the step where the end token commits
ok(frames[-1] == expect, "diffusing: final frame is exactly the text before the end token")
ok(drop is not None and all(len(f) <= len(expect) + 5 * len(serve.MASK_GLYPH) for f in frames[drop:]),
   "diffusing: from the step the end token commits, nothing past it is shown")
ok(any(serve.MASK_GLYPH in f for f in frames[:-1]) and frames[-1].count(serve.MASK_GLYPH) == 0, "diffusing: placeholders disappear")

# 4b. a character split over several tokens is never sent half (left to right, so the prefix grows one token at a time)
emoji = TOK.encode(" ok \U0001F600 fine", add_special_tokens=False).ids
ok(len(emoji) > 2, "the emoji is split over several byte tokens")
at = {i: t for i, t in enumerate(emoji)}
at[len(emoji)] = END
stub, dec, *_ = decode_for(at, "ltr")
pieces, info = drain(dec, "prefix")
ok(pieces and all("�" not in p for p in pieces), f"no half character in any piece: {pieces!r}")
ok("".join(pieces) == " ok \U0001F600 fine" and len(pieces) >= 3, "pieces concatenate to the exact text")

# 4c. grad mode: Starlette resumes a sync generator on whatever pool thread is free, and grad mode is per thread
stub, dec, *_ = decode_for(at, "ltr")
gen = dec.events()
with ThreadPoolExecutor(max_workers=4) as ex:
    while True:
        ev = ex.submit(next, gen).result()
        if ev["kind"] == "done":
            break
gen.close()
ok(len(stub.grad_modes) >= 5 and not any(stub.grad_modes), f"forward ran without grad on every resume ({len(stub.grad_modes)} calls)")

# ---------------------------------------------------------------- 5. the lock: disconnects must never leave the server busy
print("5. lock handling")


class Slow(torch.nn.Module):
    def __init__(self, inner, delay):
        super().__init__()
        self.inner, self.config, self.delay, self.calls = inner, inner.config, delay, 0

    def forward(self, ids):
        self.calls += 1
        time.sleep(self.delay)
        return self.inner(ids)


real = serve.app.state.model
slow = Slow(real, 0.05)
serve.app.state.model = slow


def raw_request(body):
    s = socket.create_connection(("127.0.0.1", PORT), timeout=10)
    payload = json.dumps(body).encode()
    s.sendall(b"POST " + CHAT.encode() + b" HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: " + str(len(payload)).encode() + b"\r\n\r\n" + payload)
    return s


def recovers(seconds):
    t0 = time.time()
    while time.time() - t0 < seconds:
        st, _, _ = chat({"messages": user(""), "max_tokens": 2})
        if st == 200:
            return time.time() - t0
        time.sleep(0.1)
    return None


long_body = {"messages": user(""), "max_tokens": 128, "stream": True, "seed": 1}
# 5a. client leaves right after sending the request (the stream may not have produced a byte)
slow.calls = 0
raw_request(long_body).close()
t = recovers(8)
ok(t is not None and t < 3, f"disconnect before the first byte: the next request succeeds after {t}")
time.sleep(0.5)
n_before = slow.calls
time.sleep(0.5)
ok(slow.calls == n_before and slow.calls < 100, f"generation stopped after the disconnect ({slow.calls} of 128 model calls)")
# 5b. client leaves in the middle of the stream
s = raw_request(long_body)
buf = b""
while b'"content":"' not in buf[buf.find(b"\r\n\r\n"):] and len(buf) < 100000:
    chunk = s.recv(4096)
    if not chunk:
        break
    buf += chunk
s.close()
slow.calls = 0
t = recovers(8)
ok(t is not None and t < 3, f"disconnect mid-stream: the next request succeeds after {t}")
time.sleep(0.5)
n_before = slow.calls
time.sleep(0.5)
ok(slow.calls == n_before, "no further model calls after the disconnect")
# 5c. a second request while one is streaming gets 503 with Retry-After; the first still finishes
res = {}


def run_long():
    res["long"] = stream({"messages": user(""), "max_tokens": 40, "seed": 2})


th = threading.Thread(target=run_long)
th.start()
time.sleep(0.5)
st, h, _ = chat({"messages": user(""), "max_tokens": 2})
ok(st == 503 and h.get("retry-after") == "1", f"busy -> 503 + Retry-After (got {st})")
st, h, _ = call("/generate", {"max_new_tokens": 2})
ok(st == 503, "/generate shares the same lock")
th.join()
ok(res["long"][0] == 200 and res["long"][1][-1] == "[DONE]", "the running stream was not disturbed")
ok(recovers(3) is not None, "lock free after the stream ended")
serve.app.state.model = real

# ---------------------------------------------------------------- 5b. the demo page
print("5b. /demo")
c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=10)
c.request("GET", "/demo")
r = c.getresponse()
page = r.read().decode()
ok(r.status == 200 and r.getheader("content-type").startswith("text/html"), "GET /demo serves HTML")
csp = r.getheader("content-security-policy") or ""
ok("default-src 'none'" in csp and "connect-src 'self'" in csp and "frame-ancestors 'none'" in csp, "restrictive CSP header")
ok("/v1/chat/completions" in page and "diffusing" in page and 'id="go"' in page, "the page calls the streaming endpoint")
ok('id="model"' in page and 'id="words"' in page and 'id="feats"' in page and 'id="summary"' in page and 'id="sentence"' in page,
   "the page has the model drop-down and the instruction fields")
ok("body.model" in page or "model: $(\"model\").value" in page, "the request carries the chosen model")
ok("innerHTML" not in page and "eval(" not in page, "model text is never inserted as HTML")
ok("http://" not in page.replace("http://127", "") and "https://" not in page, "no external resources")
import re  # noqa: E402
import subprocess  # noqa: E402

script = re.search(r"<script>\n(.*?)</script>", page, re.S).group(1)
(tmp / "demo.js").write_text(script)
if shutil.which("node"):
    chk = subprocess.run(["node", "--check", str(tmp / "demo.js")], capture_output=True, text=True)
    ok(chk.returncode == 0, f"the page's JavaScript parses: {chk.stderr[:200]}")
else:
    print("  (node not found: JavaScript syntax not checked)")


# ---------------------------------------------------------------- 7. two models: base and SFT
print("7. model choice (base / sft)")
import ft_data  # noqa: E402  (tests may import fine-tuning/; the server may not: the image does not contain it)
import ft_sample  # noqa: E402

c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=10)
c.request("GET", "/v1/models")
r = c.getresponse()
lst = json.loads(r.read())
ids = [m["id"] for m in lst["data"]]
ok(r.status == 200 and lst["object"] == "list" and ids == ["base", "sft", "rl"], f"/v1/models lists base, sft and rl: {ids}")
ok(lst["data"][0]["dlm"]["version"] == "test-v1" and lst["data"][0]["dlm"]["schedule"] == "cosine", "base card: version and schedule")
ok(lst["data"][1]["dlm"]["version"] == "sft_run" and lst["data"][1]["dlm"]["schedule"] == "linear"
   and lst["data"][1]["dlm"]["instruction_tuned"] is True, "sft card: version from the run folder, schedule from run_info.json")
c.request("GET", "/healthz")
hz = json.loads(c.getresponse().read())
ok(hz["default_model"] == "base" and [m["id"] for m in hz["models"]] == ["base", "sft", "rl"] and hz["model_version"] == "test-v1",
   "/healthz keeps its old fields and adds the model list")
SFT_MODEL, SFT_TOK = load_checkpoint(tmp / "sft_run" / "final", "cpu")
SFT_MODEL.eval()

# the instruction text and the prompt tokens equal what fine-tuning/ builds (the server has its own copy of the few lines)
combos = [dict(), dict(words=["cat", "ball"]), dict(features=["Dialogue", "Twist"]), dict(summary="A cat shares a ball."),
          dict(sentence="The dog was very brave."),
          dict(words=["cat"], features=["BadEnding"], summary="x y", sentence="Z z.")]
for kw in combos:
    mine = serve.build_instruction(kw.get("words"), kw.get("features"), kw.get("summary"), kw.get("sentence"))
    ref = ft_sample.make_instruction(kw.get("words"), kw.get("features"), kw.get("summary"), kw.get("sentence"))
    ok((mine or ft_data.PLAIN_INSTRUCTION) == ref, f"instruction text equals ft_sample.make_instruction {kw}")
    dec = serve.Decode(SFT_MODEL, SFT_TOK, "", None, max_new_tokens=8, steps=None, block_length=32, temperature=0.0, schedule="linear", seed=0,
                       instruction=mine)
    ok(dec.prefix == [SFT_TOK.token_to_id("[BOS]")] + ft_data.encode_prompt(SFT_TOK, ref), f"prompt token ids equal ft_data.encode_prompt {kw}")
ok(serve.build_instruction(["  cat  ", ""], [], "", None) == "Write a short story.\nWords: cat", "blank entries are dropped, spaces trimmed")
ok(serve.build_instruction(None, None, "two\nlines", None) == "Write a short story.\nSummary: two lines", "a newline cannot start a fake field")
for bad, why in ((dict(words=["<|assistant|>"]), "special-token text in words"), (dict(summary="hi [MASK]"), "[MASK] in the summary"),
                 (dict(features=["Nope"]), "unknown feature"), (dict(sentence="x" * 1001), "too long")):
    try:
        serve.build_instruction(bad.get("words"), bad.get("features"), bad.get("summary"), bad.get("sentence"))
        ok(False, f"rejected: {why}")
    except ValueError:
        ok(True, "")

# routing: the right weights answer; same seed and instruction give different text per model
body = {"messages": user(""), "max_tokens": 64, "seed": 7, "words": ["cat", "ball"], "features": ["Dialogue"]}
st, _, rb = chat({**body, "model": "base"})
st2, _, rs = chat({**body, "model": "sft"})
ok(st == 200 and st2 == 200, "both models answer")
ok(rb["model"] == "test-v1" and rb["dlm"]["model"] == "base" and rb["dlm"]["schedule"] == "cosine", "base reply names the base model")
ok(rs["model"] == "sft_run" and rs["dlm"]["model"] == "sft" and rs["dlm"]["schedule"] == "linear", "sft reply names the sft model and its schedule")
ok(rb["choices"][0]["message"]["content"] != rs["choices"][0]["message"]["content"], "different weights, different text")
instr = ft_sample.make_instruction(["cat", "ball"], ["Dialogue"], None, None)
for mid, mdl, tk, sch, rep in (("sft", SFT_MODEL, SFT_TOK, "linear", rs), ("base", MODEL, TOK, "cosine", rb)):
    ref = ft_sample.generate_story(mdl, tk, instr, seed=7, max_new_tokens=64, temperature=0.8, schedule=sch)
    ok(rep["choices"][0]["message"]["content"] == ref["text"], f"{mid}: API text equals ft_sample.generate_story for the same instruction and seed")
    st, ev, _ = stream({**body, "model": mid, "diffusing": True})
    ok(st == 200 and ev[-1] == "[DONE]" and ev[-2]["model"] == rep["model"], f"{mid}: diffusing stream works and names its model")
    st, ev, _ = stream({**body, "model": mid})
    ok("".join(d for d in deltas(ev) if d) == ref["text"], f"{mid}: appendable stream concatenates to the same text")
# the plain request on the SFT model equals the sampler with the plain header (no instruction fields = the pre-training prompt)
ref = ft_sample.generate_story(SFT_MODEL, SFT_TOK, ft_data.PLAIN_INSTRUCTION, seed=2, max_new_tokens=48, temperature=0.8, schedule="linear")
st, _, r = chat({"model": "sft", "messages": user(""), "max_tokens": 48, "seed": 2})
ok(st == 200 and r["choices"][0]["message"]["content"] == ref["text"], "sft without fields = the plain 'Write a short story.' prompt")
# opening words still work on the sft model, and fields lengthen the prompt (usage counts the protected header)
st, _, plain = chat({"model": "sft", "messages": user("Tom had a ball"), "max_tokens": 16, "seed": 1})
st2, _, withf = chat({"model": "sft", "messages": user("Tom had a ball"), "max_tokens": 16, "seed": 1, "words": ["cat"]})
ok(st == 200 and st2 == 200 and withf["usage"]["prompt_tokens"] > plain["usage"]["prompt_tokens"], "instruction fields extend the protected prompt")
# selection rules
st, _, r = chat({**body, "model": "gpt-4"})
ok(st == 200 and r["model"] == "test-v1" and r["dlm"]["model"] == "base", "an unknown model name (OpenAI clients send one) means base")
st, _, r = chat({**body, "model": "sft_run"})
ok(st == 200 and r["dlm"]["model"] == "sft", "a loaded model's version also selects it")
st, _, r = chat({**body})
ok(st == 200 and r["dlm"]["model"] == "base", "no model field = base")
# errors are 422 before any byte is streamed, and say what is wrong
for extra, frag in (({"features": ["Nope"]}, "unknown feature"), ({"words": ["<|end|>"]}, "special-token"), ({"words": ["a"] * 21}, "words"),
                    ({"summary": "x" * 1001}, "summary")):
    st, _, r = chat({**body, "model": "sft", **extra})
    ok(st == 422 and frag in json.dumps(r), f"422 for {list(extra)}")
st, _, r = chat({"model": "sft", "messages": [{"role": "assistant", "content": "x"}]})
ok(st == 422 and "words / features" in json.dumps(r), "the last-message error points at the instruction fields")
# SFT not loaded -> a clear 422, base keeps working
saved = serve.app.state.sft
serve.app.state.sft = None
st, _, r = chat({**body, "model": "sft"})
ok(st == 422 and "DLM_SFT_MODEL_DIR" in json.dumps(r), "model 'sft' without an SFT model: 422 names DLM_SFT_MODEL_DIR")
st, _, r = chat({**body, "model": "base"})
ok(st == 200, "base still answers")
c.request("GET", "/v1/models")
ok([m["id"] for m in json.loads(c.getresponse().read())["data"]] == ["base", "rl"], "/v1/models lists only what is loaded")
serve.app.state.sft = saved
# one lock for both models: a running SFT stream makes a base request wait (503)
slow_sft = Slow(SFT_MODEL, 0.05)
serve.app.state.sft = {**saved, "model": slow_sft}
res7 = {}
th7 = threading.Thread(target=lambda: res7.update(r=stream({"model": "sft", "messages": user(""), "max_tokens": 48, "seed": 1})))
th7.start()
time.sleep(0.5)
st, h, _ = chat({"model": "base", "messages": user(""), "max_tokens": 2})
ok(st == 503 and h.get("retry-after") == "1", f"one generation at a time across both models (got {st})")
th7.join()
serve.app.state.sft = saved
ok(res7["r"][0] == 200 and res7["r"][1][-1] == "[DONE]", "the running sft stream finished")

# ---------------------------------------------------------------- 7b. the RL model (RL_model in the demo drop-down)
print("7b. RL_model")
def get(path):  # a fresh connection per call: the server closes idle keep-alive connections after 5 s and this section has slow requests
    cc = http.client.HTTPConnection("127.0.0.1", PORT, timeout=10)
    cc.request("GET", path)
    return cc.getresponse().read()


rl_card = lst["data"][2]["dlm"]
ok(rl_card["id"] == "rl" and rl_card["label"] == "RL_model (RL fine-tuned)" and rl_card["instruction_tuned"] is True,
   f"rl card: label RL_model, instruction trained ({rl_card})")
ok(rl_card["version"] == "rl-test-v1" and rl_card["schedule"] == "linear", "rl card: version and schedule from its deployment.json")
RL_MODEL, RL_TOK = load_checkpoint(tmp / "rl_model", "cpu")
RL_MODEL.eval()
st, _, rr = chat({**body, "model": "rl"})
ok(st == 200 and rr["model"] == "rl-test-v1" and rr["dlm"]["model"] == "rl" and rr["dlm"]["schedule"] == "linear", "rl reply names the rl model and its schedule")
ok(rr["choices"][0]["message"]["content"] not in (rs["choices"][0]["message"]["content"], rb["choices"][0]["message"]["content"]),
   "rl weights give different text from sft and base (same seed and instruction)")
ref = ft_sample.generate_story(RL_MODEL, RL_TOK, instr, seed=7, max_new_tokens=64, temperature=0.8, schedule="linear")
ok(rr["choices"][0]["message"]["content"] == ref["text"], "rl: API text equals ft_sample.generate_story for the same instruction and seed")
st, ev, _ = stream({**body, "model": "rl", "diffusing": True})
ok(st == 200 and ev[-1] == "[DONE]" and ev[-2]["model"] == "rl-test-v1", "rl: diffusing stream works and names its model")
for alias in ("RL_model", "rl_model", "RL-MODEL", "rl-test-v1"):
    st, _, r = chat({**body, "model": alias})
    ok(st == 200 and r["dlm"]["model"] == "rl" and r["choices"][0]["message"]["content"] == rr["choices"][0]["message"]["content"], f"model name {alias!r} selects rl")
# an extra model's release is not compared with the container's code revision; the base model's is
try:
    serve._load_one(tmp / "rl_model", "cpu", "fp32", "base")
    ok(False, "base with a different code_ref must be refused")
except ValueError as exc:
    ok("code revision" in str(exc), "base: a release made for another code revision is refused")
ok(serve._load_one(tmp / "rl_model", "cpu", "fp32", "rl")["release"]["code_ref"] == "other-commit", "rl: the code revision is not compared")
# not loaded -> 422 that names the variable; the others keep answering
saved_rl = serve.app.state.rl
serve.app.state.rl = None
for name in ("rl", "RL_model"):
    st, _, r = chat({**body, "model": name})
    ok(st == 422 and "DLM_RL_MODEL_DIR" in json.dumps(r), f"model {name!r} without an RL model: 422 names DLM_RL_MODEL_DIR")
st, _, r = chat({**body, "model": "sft"})
ok(st == 200 and r["dlm"]["model"] == "sft", "sft still answers without the RL model")
ok([m["id"] for m in json.loads(get("/v1/models"))["data"]] == ["base", "sft"], "/v1/models lists base and sft only")
serve.app.state.rl = saved_rl
# the demo page offers all three in this order
page = get("/demo").decode()
ok('rl: "RL_model (RL fine-tuned)"' in page and 'const ORDER = ["base", "sft", "rl"]' in page and "for (const id of ORDER)" in page,
   "demo drop-down is built from base, sft, rl")
# one lock across all three: a running RL stream makes a request for another model wait (503)
slow_rl = Slow(RL_MODEL, 0.05)
serve.app.state.rl = {**saved_rl, "model": slow_rl}
res7b = {}
th7b = threading.Thread(target=lambda: res7b.update(r=stream({"model": "rl", "messages": user(""), "max_tokens": 48, "seed": 1})))
th7b.start()
time.sleep(0.5)
st, h, _ = chat({"model": "sft", "messages": user(""), "max_tokens": 2})
ok(st == 503 and h.get("retry-after") == "1", f"one generation at a time across all three models (got {st})")
th7b.join()
serve.app.state.rl = saved_rl
ok(res7b["r"][0] == 200 and res7b["r"][1][-1] == "[DONE]", "the running rl stream finished")

# ---------------------------------------------------------------- 6. healthz
c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=10)
c.request("GET", "/healthz")
hz = json.loads(c.getresponse().read())
ok(hz["status"] == "ready" and hz["schedule"] == "cosine", "/healthz unchanged")

server.should_exit = True
time.sleep(0.5)
import gc  # noqa: E402

gc.collect()  # close leftover generators now, not while the interpreter is tearing torch down
shutil.rmtree(tmp, ignore_errors=True)
print(f"\n{PASS} passed, {FAIL} failed")
sys.exit(1 if FAIL else 0)
