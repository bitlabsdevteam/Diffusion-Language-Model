"""Verifiable rewards for the RL stage (RL_training.md Step 4). Pure Python: no model, no torch, nothing learned.

    reward = -1                                                   if the returned Story is empty
           = C - REPEAT_COEF * repeat4 - UNFINISHED_COEF * 1[unfinished]   otherwise

  C         mean of the APPLICABLE constraint components (missing constraints never earn points):
              words     share of the requested DISTINCT words present as WHOLE words ("cat" is not credited inside "concatenate"
                        or "cat's"; repeats earn nothing extra)
              sentence  1 if the requested sentence occurs in the Story, matched after case folding, quote folding and
                        whitespace normalisation (label: sentence_match = "normalized", NOT byte-identical)
  repeat4   1 - unique 4-grams / total 4-grams over LEXICAL words (0 when the Story has fewer than 4 words)
  unfinished the sampler never produced an end token within the response capacity

The reward text is the Story only: the caller passes the text cut at the first stop token, so words that occur only in the
prompt, or only after the first stop token, earn nothing. The coefficients are local design choices (not from d1). The
reward is NOT a coherence measure: record the components and read samples (a word list can still score well on C).
Version it independently of the actor weights: REWARD_VERSION is stored in every run manifest and resume refuses a change.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass

REWARD_VERSION = "words-sentence-v1"
SENTENCE_MATCH = "normalized"
_WORD = re.compile(r"[a-z0-9']+")
_QUOTES = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-"})


@dataclass(frozen=True)
class RewardConfig:
    repeat_coef: float = 0.2
    unfinished_coef: float = 0.1
    empty_reward: float = -1.0
    version: str = REWARD_VERSION
    sentence_match: str = SENTENCE_MATCH

    def to_dict(self) -> dict:
        return asdict(self)


def normalize(text: str) -> str:
    """Case-folded, quote-folded, whitespace-collapsed text."""
    return " ".join(text.translate(_QUOTES).lower().split())


def lexical_words(text: str) -> list[str]:
    """Lower-cased words; apostrophes inside a word stay ("don't"), quote marks around a word are stripped."""
    out = []
    for w in _WORD.findall(normalize(text)):
        w = w.strip("'")
        if w:
            out.append(w)
    return out


def _contains(words: list[str], target: list[str]) -> bool:
    """target occurs as a contiguous run of whole words."""
    n = len(target)
    if n == 0:
        return False
    if n == 1:
        return target[0] in set(words)
    return any(words[i:i + n] == target for i in range(len(words) - n + 1))


def words_coverage(story: str, required: list[str]) -> float:
    """Share of the requested distinct words present as whole words. Requires at least one valid requested word."""
    targets, seen = [], set()
    for w in required:
        t = lexical_words(w)
        key = tuple(t)
        if t and key not in seen:
            seen.add(key)
            targets.append(t)
    if not targets:
        raise ValueError("words_coverage needs at least one requested word")
    words = lexical_words(story)
    return sum(1 for t in targets if _contains(words, t)) / len(targets)


def sentence_present(story: str, sentence: str) -> bool:
    """The requested sentence occurs in the Story (normalized match)."""
    s = normalize(sentence)
    if not s:
        raise ValueError("sentence_present needs a non-empty sentence")
    return s in normalize(story)


def repeat4(story: str) -> float:
    """1 - unique 4-grams / total 4-grams over lexical words; 0.0 when there is no 4-gram."""
    w = lexical_words(story)
    grams = [tuple(w[i:i + 4]) for i in range(len(w) - 3)]
    return 0.0 if not grams else 1.0 - len(set(grams)) / len(grams)


def score_story(story: str, requirements: dict, finished: bool, cfg: RewardConfig = RewardConfig()) -> dict:
    """Reward and its components for one Story.

    requirements: {"w": [words], "r": sentence | None, ...}; only "w" and "r" are rewarded, other keys are ignored.
    story: the text cut at the first stop token. finished: an end token was generated (end_index is not None).
    Returns {"reward", "coverage", "words", "sentence", "all_words", "all_constraints", "repeat4", "empty", "unfinished"}
    where an absent constraint is None."""
    req_w = [w for w in (requirements.get("w") or []) if lexical_words(w)]
    req_r = requirements.get("r") or None
    if not req_w and not req_r:
        raise ValueError("requirements contain neither words ('w') nor a sentence ('r'): nothing to reward")
    empty = not story.strip()
    comp_words = None if not req_w else (0.0 if empty else words_coverage(story, req_w))
    comp_sent = None if not req_r else (0.0 if empty else float(sentence_present(story, req_r)))
    applicable = [c for c in (comp_words, comp_sent) if c is not None]
    coverage = sum(applicable) / len(applicable)
    rep = 0.0 if empty else repeat4(story)
    reward = cfg.empty_reward if empty else coverage - cfg.repeat_coef * rep - cfg.unfinished_coef * (0.0 if finished else 1.0)
    return {"reward": float(reward), "coverage": float(coverage), "words": comp_words, "sentence": comp_sent,
            "all_words": None if comp_words is None else comp_words >= 1.0,
            "all_constraints": coverage >= 1.0, "repeat4": float(rep), "empty": bool(empty), "unfinished": not finished}
