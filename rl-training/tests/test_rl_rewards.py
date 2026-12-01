"""Offline tests for rl-training/rl_rewards.py (pure Python, instant): python rl-training/tests/test_rl_rewards.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _rlpath  # noqa: E402,F401
from _check import check, exit_with  # noqa: E402

import rl_rewards as R  # noqa: E402

W = {"w": ["cat", "ball", "moon"]}
GOOD = "The cat played with a red ball under the moon. They were happy and went home to sleep."
WORDLIST = "cat ball moon cat ball moon cat ball moon cat ball moon"


def near(a, b, tol=1e-9):
    return abs(a - b) <= tol


# coherent story with every word: full coverage, no repetition, finished
s = R.score_story(GOOD, W, finished=True)
check(near(s["coverage"], 1.0) and s["all_words"] and s["all_constraints"], "all three words -> coverage 1")
check(near(s["reward"], 1.0 - 0.2 * s["repeat4"]) and s["repeat4"] == 0.0, f"clean story reward is 1.0 ({s})")
check(s["sentence"] is None and s["words"] == 1.0, "absent sentence component is None, not a free point")

# partial coverage
s = R.score_story("The cat sat on the mat and looked at the ball.", W, True)
check(near(s["coverage"], 2 / 3) and not s["all_words"], "two of three words -> 2/3")
check(s["reward"] < R.score_story(GOOD, W, True)["reward"], "partial story scores below the full one")

# whole-word matching: substrings and possessives are not credited
check(R.words_coverage("They will concatenate the cats.", ["cat"]) == 0.0, "'cat' inside 'concatenate'/'cats' earns nothing")
check(R.words_coverage("The cat's ball.", ["cat"]) == 0.0, "'cat's' is a different token (documented)")
check(R.words_coverage("He said 'cat' and left.", ["cat"]) == 1.0, "quote marks around a word do not hide it")
check(R.words_coverage("The CAT sat.", ["cat"]) == 1.0, "case folded")
check(R.words_coverage("It was the end of the story", ["Moon"]) == 0.0, "absent word")

# deduplication and repeated words
check(R.words_coverage("The cat and the dog.", ["cat", "cat", "Cat", "dog"]) == 1.0, "duplicate requirements are deduplicated")
check(R.words_coverage("cat cat cat cat cat cat", ["cat", "dog"]) == 0.5, "a repeated word earns no extra coverage")

# word list containing all requirements: full coverage, so its reward must not rival the coherent story's
wl = R.score_story(WORDLIST, W, True)
check(near(wl["coverage"], 1.0) and wl["repeat4"] > 0.5, "word list: full coverage but heavy 4-gram repetition")
check(wl["reward"] < R.score_story(GOOD, W, True)["reward"] - 0.1, "word list scores clearly below the coherent story")

# repeated sentence
rep = R.score_story("The cat saw the ball. " * 6, W, True)
check(rep["repeat4"] > 0.5 and rep["reward"] < 0.9, "repeated sentence is penalised")

# empty response
for empty in ("", "   \n  "):
    e = R.score_story(empty, W, True)
    check(e["reward"] == -1.0 and e["empty"] and e["coverage"] == 0.0, "empty story -> -1")
check(R.repeat4("one two three") == 0.0, "fewer than four words: no repetition measured")

# unfinished
f = R.score_story(GOOD, W, finished=True)
u = R.score_story(GOOD, W, finished=False)
check(near(f["reward"] - u["reward"], 0.1) and u["unfinished"], "unfinished costs exactly 0.1")
short = R.score_story("The cat ball moon.", W, True)
check(short["coverage"] == 1.0 and short["reward"] == 1.0, "a very short finished story is not penalised (documented limitation)")

# constraint text only in the prompt / after the stop token never reaches the scorer: the caller passes the cut story
check(R.score_story("A quiet day.", W, True)["coverage"] == 0.0, "words absent from the returned story earn nothing")

# sentence constraint
SENT = {"r": "The sun was bright."}
check(R.score_story("Tom woke up. The sun was bright. He smiled.", SENT, True)["sentence"] == 1.0, "sentence present")
check(R.score_story("tom woke up.   the SUN was\nbright. he smiled", SENT, True)["sentence"] == 1.0, "normalized match: case + whitespace")
check(R.score_story("The sun was not bright.", SENT, True)["sentence"] == 0.0, "near-miss sentence earns nothing")
check(R.sentence_present("She said “hi”.", 'She said "hi".'), "curly quotes fold to ASCII")

# applicable components only: words+sentence average; each missing constraint adds no automatic point
both = R.score_story("The cat and the ball. The sun was bright.", {"w": ["cat", "ball", "moon"], "r": "The sun was bright."}, True)
check(near(both["coverage"], (2 / 3 + 1.0) / 2), f"coverage averages applicable components ({both['coverage']})")
only_sent = R.score_story("Nothing here.", {"w": [], "r": "The sun was bright."}, True)
check(only_sent["words"] is None and only_sent["sentence"] == 0.0 and only_sent["coverage"] == 0.0, "no words requested: words component is None")

# unrequested fields are ignored
ig = R.score_story(GOOD, {"w": ["cat"], "f": ["Dialogue"], "s": "A summary that is absent"}, True)
check(ig["coverage"] == 1.0, "features/summary are never rewarded")

# no constraint at all is an error, not a free reward
for bad in ({}, {"w": [], "r": None}, {"w": ["", "  "]}):
    try:
        R.score_story(GOOD, bad, True)
        check(False, f"{bad} should raise")
    except ValueError:
        check(True)

# config is versioned and recorded
cfg = R.RewardConfig(repeat_coef=0.0, unfinished_coef=0.0)
check(near(R.score_story(WORDLIST, W, False, cfg)["reward"], 1.0), "coefficients are configurable")
d = R.RewardConfig().to_dict()
check(d["version"] == R.REWARD_VERSION and d["sentence_match"] == "normalized", "config dict carries the version and matching semantics")
exit_with("test_rl_rewards")
