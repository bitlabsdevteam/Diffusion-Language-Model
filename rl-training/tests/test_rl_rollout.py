"""Offline tests for rl-training/rl_rollout.py: masks, stop boundary, unvisited blocks, seeds, prompt formatting.
CPU, seconds: python rl-training/tests/test_rl_rollout.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _rlpath  # noqa: E402,F401
from _check import check, exit_with  # noqa: E402

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

import ft_data as D  # noqa: E402
import rl_data as RD  # noqa: E402
import rl_rollout as RO  # noqa: E402
from dlm.model import DLMConfig, DiffusionTransformerLM  # noqa: E402
from rl_rewards import RewardConfig  # noqa: E402

TOK_JSON = _rlpath.DLM_ROOT / "tokenizer" / "tokenizer.json"
tok = Tokenizer.from_file(str(TOK_JSON))
BOS, PAD, MASK, END = tok.token_to_id("[BOS]"), tok.token_to_id("[PAD]"), tok.token_to_id("[MASK]"), tok.token_to_id("<|end|>")
EOS = tok.token_to_id("[EOS]")
req = {"w": ["cat", "ball", "moon"], "f": [], "s": None, "r": None}
PROMPT = RD.make_prompt("train-00000001", "words", req, "rl_train", tok)
P = PROMPT["prefix_len"]
CFG = DLMConfig.from_preset("tiny", vocab_size=8192, seq_len=256, pad_id=PAD, mask_id=MASK)


class TableModel(nn.Module):
    """Scripted 'model': at absolute position i it puts all its mass on table[i] (default: a filler token). The sampler then
    reproduces exactly the table, so every bookkeeping field has a known right answer."""

    def __init__(self, table, default):
        super().__init__()
        self.config = CFG
        self.dummy = nn.Parameter(torch.zeros(1))
        self.table, self.default = table, default
        self.calls = 0

    def forward(self, ids, attention_mask=None):
        self.calls += 1
        B, L = ids.shape
        logits = torch.zeros(B, L, CFG.vocab_size)
        for i in range(L):
            logits[:, i, self.table.get(i, self.default)] = 20.0
        return logits


def enc(text):
    return tok.encode(text, add_special_tokens=False).ids


FILLER = enc(" the")[0]
GEN = RO.GenConfig(capacity=64, steps=32, block_length=32, temperature=0.0)

# ---- doc example: [word, <|end|>, word, [MASK]] with only the first three generated -> [True, True, False, False]
comp = torch.tensor([[11, END, 12, MASK]])
gen_pos = torch.tensor([[True, True, True, False]])
check(RO.completion_loss_mask(comp, gen_pos, [END, EOS]).tolist() == [[True, True, False, False]], "stop mask: first stop included, tail and unvisited excluded")
check(RO.completion_loss_mask(torch.tensor([[11, 12, 13]]), torch.tensor([[True, True, True]]), [END, EOS]).tolist() == [[True, True, True]], "no stop: every generated position is in the loss")
check(RO.completion_loss_mask(torch.tensor([[EOS, END, 5]]), torch.tensor([[True, True, True]]), [END, EOS]).tolist() == [[True, False, False]], "[EOS] also stops; only the first stop counts")
check(RO.completion_loss_mask(torch.tensor([[END, 5, 5]]), torch.tensor([[False, True, True]]), [END, EOS]).tolist() == [[False, True, True]],
      "a stop id in an UNGENERATED slot does not end the mask")

# ---- stop in the middle of the first decoding block; later blocks are never visited
story = enc("the cat sat")
table = {P + i: t for i, t in enumerate(story)}
table[P + len(story)] = END
for i, t in enumerate(enc(" ball moon")):  # AFTER the first stop: must earn nothing
    table[P + len(story) + 1 + i] = t
model = TableModel(table, FILLER)
g = RO.generate_group(model, tok, PROMPT, [1, 2], GEN)
n = len(story)
check(g["ids"].shape == (2, P + 64) and g["prefix_len"] == P and g["gen_len"] == 64, f"canvas is prompt + capacity ({tuple(g['ids'].shape)})")
check(g["prefix_len"] == PROMPT["prefix_len"], "manifest prefix_len equals the sampler's prefix length")
row = g["rows"][0]
check(row["end_index"] == n and row["finished"] and row["covered"] == P + 32, f"stops after the first block (covered {row['covered'] - P})")
check(bool(g["canvas"][0, :P].sum() == 0) and int(g["canvas"][0].sum()) == 64, "response_canvas = every allocated response slot, none of the prompt")
check(int(g["generated"][0].sum()) == 32 and bool(g["generated"][0, P:P + 32].all()), "generated_positions = the one visited decoding block")
check(int(g["loss_mask"][0].sum()) == n + 1 and bool(g["loss_mask"][0, P:P + n + 1].all()), "loss mask = story tokens + the first stop token")
check(not bool(g["loss_mask"][0, P + n + 1:].any()), "tokens after the first stop are not in the loss")
check(bool((g["ids"][0, P + 32:] == MASK).all()), "unvisited blocks stay [MASK] (not trained on)")
check(row["text"] == "the cat sat", f"reward text excludes the stop token and the tail ({row['text']!r})")
check(row["coverage"] == 1 / 3 and row["words"] == 1 / 3, "words occurring only after the first stop earn nothing")
check(row["story_tokens"] == n, "story_tokens excludes the stop token")
check(row["forward_calls"] == 16 and g["forward_calls"] == 32, f"later blocks cost no forward calls ({row['forward_calls']})")
check(bool((g["ids"][:, :P] == g["ids"][0, :P]).all()) and int(g["ids"][0, 0]) == BOS, "the prompt is identical across the group and starts with [BOS]")

# ---- prompt formatting contract
expected = [BOS] + D.encode_prompt(tok, PROMPT["instruction"])
check(g["ids"][0, :P].tolist() == expected, "prefix = [BOS] + chat header")
check(expected.count(BOS) == 1, "exactly one [BOS]")
check(tok.token_to_id("<|user|>") in expected and tok.token_to_id("<|assistant|>") in expected, "role markers present")
check(END not in expected and EOS not in expected, "no end marker in the generation prompt")
check(expected[-1] == enc("\n")[0] or tok.decode(expected[-2:], skip_special_tokens=False).endswith("\n"), "prompt ends with the assistant header's newline")

# ---- no stop at all: every block runs, all generated positions are targets, the story is 'unfinished'
nostop = TableModel({}, FILLER)
g2 = RO.generate_group(nostop, tok, PROMPT, [3], GEN)
r2 = g2["rows"][0]
check(r2["end_index"] is None and not r2["finished"] and r2["covered"] == P + 64, "no stop: the whole canvas is generated")
check(int(g2["loss_mask"][0].sum()) == 64 and int(g2["generated"][0].sum()) == 64, "no stop: loss mask = every generated position")
check(r2["unfinished"] and r2["forward_calls"] == 32, "unfinished flag set; both blocks ran")

# ---- stop at the very first slot: empty story (reward -1) but the stop token is still a loss target
first = TableModel({P: END}, FILLER)
g3 = RO.generate_group(first, tok, PROMPT, [4], GEN)
r3 = g3["rows"][0]
check(r3["text"] == "" and r3["reward"] == -1.0 and r3["empty"], "stop first -> empty story -> reward -1")
check(int(g3["loss_mask"][0].sum()) == 1 and bool(g3["loss_mask"][0, P]), "the stop token alone is the loss target")

# ---- integrity checks refuse broken rollouts
good = {"ids": [BOS, 9, 9, 7, 7], "prefix_len": 2, "covered": 5}
RO.check_rollout(good, [BOS, 9], MASK, PAD)
for bad, why in (({**good, "ids": [BOS, 8, 9, 7, 7]}, "prompt changed"), ({**good, "ids": [BOS, 9, 9, MASK, 7]}, "mask in covered region"),
                 ({**good, "ids": [BOS, 9, 9, PAD, 7]}, "pad in covered region"), ({**good, "covered": 2}, "nothing generated")):
    try:
        RO.check_rollout(bad, [BOS, 9], MASK, PAD)
        check(False, f"check_rollout must reject: {why}")
    except ValueError:
        check(True)
check(RO.check_rollout({**good, "ids": [BOS, 9, 9, 7, MASK], "covered": 4}, [BOS, 9], MASK, PAD) is None, "[MASK] in an UNVISITED slot is fine")

# ---- seeds: distinct streams per candidate, deterministic, and they really diversify a stochastic model
seeds = {RO.rollout_seed(0, b, s, c) for b in range(4) for s in range(4) for c in range(4)}
check(len(seeds) == 64, "rollout seeds are distinct across batch/prompt/candidate")
check(RO.rollout_seed(1, 0, 0, 0) != RO.rollout_seed(2, 0, 0, 0) and RO.rollout_seed(1, 0, 0, 0) == RO.rollout_seed(1, 0, 0, 0), "seed depends on the run seed, deterministically")
torch.manual_seed(0)
tiny = DiffusionTransformerLM(CFG)
gs = [RO.rollout_seed(0, 0, 0, c) for c in range(3)]
stoch = RO.GenConfig(capacity=32, steps=16, block_length=16, temperature=1.0)
a = RO.generate_group(tiny, tok, PROMPT, gs, stoch)
b = RO.generate_group(tiny, tok, PROMPT, gs, stoch)
check(torch.equal(a["ids"], b["ids"]), "same seeds -> identical group")
check(len({tuple(r) for r in a["ids"].tolist()}) == 3, "different candidate seeds -> different responses")
check(RO.stop_ids(tok) == [END, EOS], "stop ids resolve from the tokenizer")
exit_with("test_rl_rollout")
