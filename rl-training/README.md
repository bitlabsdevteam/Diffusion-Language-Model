# rl-training: RL fine-tuning of the SFT diffusion language model

Implements Algorithm A (d1-style diffu-GRPO surrogate) of [`../RL_training.md`](../RL_training.md) on top of the SFT checkpoint.
Everything RL lives in this folder; `../dlm/` and `../fine-tuning/` are reused **read-only** (nothing in them was edited, and
`tests/test_rl_layout.py` guards that). Run everything from `DLM/` with the venv.

```text
.venv/bin/python rl-training/run_rl.py prep                               # prompt manifest (words prompts) -> rl-training/data/
.venv/bin/python rl-training/run_rl.py audit --ckpt $SFT_DIR              # Experiment B: audit the SFT model's rollouts + rewards
.venv/bin/python rl-training/run_rl.py train --init-from $SFT_DIR --out rl-training/checkpoints/rl_words_v1 --updates 50
.venv/bin/python rl-training/run_rl.py eval  --sft $SFT_DIR --rl rl-training/checkpoints/rl_words_v1/best --n 100   # (or /final)
.venv/bin/python rl-training/run_rl.py publish --run rl-training/checkpoints/rl_words_v1 --repo-id bitlabsdb/dlm-tinystories-36m-rl --dry-run   # build + check the upload folder (drop --dry-run to upload, private)
.venv/bin/python rl-training/run_rl.py test                               # 514 offline checks
```

`SFT_DIR` is any SFT checkpoint folder: a run's `final/`/`best/` or a Hub snapshot (here
`~/.cache/huggingface/hub/models--bitlabsdb--dlm-tinystories-36m-instruct/snapshots/*`). The actor loads with the checkpoint's own
tokenizer; ids, tied embeddings and the noise schedule are asserted/recorded (`rl_common.load_policy`).

## Colab

`rl_colab.ipynb` runs the whole pipeline on a Colab GPU with outputs on Drive (`MyDrive/diffusion_lm_outputs/checkpoints/<RUN_NAME>`, prompts in `.../rl-data`):
settings -> clone repo (or copy `rl-training/` from Drive) -> offline tests -> SFT model from the Hub -> prompt manifest -> GPU check -> audit -> train (`--resume`, re-run after a
disconnect; raise `UPDATES` to continue a finished run) -> curves -> generate -> `rl_test` comparison -> publish to the Hub (cell 14, `PUSH_TO_HUB = True`, private, needs the Colab secret `HF_TOKEN` with write access) -> optional session end.
`tests/test_rl_publish.py` runs the upload path against a fake Hub API (right checkpoint, private by default, token never logged, card embeds the report); the real huggingface.co round trip has never run. `tests/test_rl_colab.py` checks that the notebook compiles and that every command in it parses with the real argument parsers; the notebook itself has never run on Colab.
The repo on GitHub must contain `rl-training/` (it is not committed yet); otherwise upload the folder to `MyDrive/diffusion_lm_outputs/rl-training/`.

## What each file does (RL_training.md Section 10)

| File | Responsibility |
|---|---|
| `_rlpath.py` | puts `DLM/`, `fine-tuning/`, `rl-training/` on `sys.path` (named `_rlpath`, **not** `_path`: every `ft_*` module runs `import _path`) |
| `rl_rewards.py` | versioned verifiable reward: whole-word coverage (+ optional normalized sentence match) minus 4-gram repetition and unfinished penalties; no model |
| `rl_data.py` | prompt manifest (instruction + requested constraints only), split by source record, deterministic order as a pure function of (seed, batch) |
| `rl_rollout.py` | group generation with the **unchanged** `dlm.sample` sampler; `response_canvas` / `generated_positions` / `response_loss_mask`; integrity checks; per-candidate seeds |
| `rl_objective.py` | advantages, scoring views, same-position log-probs, clipped surrogate + sampled-KL proxy, token-weighted reduction |
| `rl_train.py` | actor + frozen reference, cached old/reference scores per view, microbatch accumulation, evaluation, best/final export, resume |
| `rl_eval.py` | matched-seed SFT-vs-RL report with prompt-level paired bootstrap; retention probes; the checkpoint-selection gate |
| `rl_audit.py` | Experiment B (rollout/reward audit before any training) |
| `rl_publish.py` | Hub upload of the selected checkpoint (`best/` else `final/`) with an RL model card that embeds the comparison report; private by default |
| `run_rl.py` | entry point (`prep`, `audit`, `train`, `eval`, `test`) |
| `rl_colab.ipynb` | thin Colab runner for all of the above (see below) |
| `tests/` | 514 offline checks on tiny CPU models and synthetic prompts |

## Decisions beyond the document (all recorded in the run manifest)

- **Own entry point, not `run_ft.py`.** Section 10 proposes extending `fine-tuning/run_ft.py`; that would edit the fine-tuning folder, so RL has `run_rl.py`.
- **Prompts come from the raw TinyStoriesInstruct files** (`ft_parse` + `ft_data.record_fields`), not `SftCache`, because no SFT cache exists locally and the RL stage
  needs no tokens. `rl_train` = first 100k usable records of the train file (seeded sample); `rl_val`/`rl_test` = the valid file split by a hashed source-record id.
  Exposure history (SFT selected on the valid records; pre-training overlaps the domain) is stored in `data/manifest.json`.
- **First experiment = words only** (`--conditions words`); the reward and manifest already support `sentence` and `words+sentence` (Experiment E).
- **`best/` selection.** `rl_val` is evaluated every `--eval-every` updates (single sample per prompt, fixed seeds, so evaluations are comparable).
  An evaluation may replace `best/` only if its `--select-metric` (default mean coverage) beats the best so far **and** the gate passes against the step-0 SFT
  evaluation: 4-gram repeat rise <= 0.05, finished-rate drop <= 0.10, plain-prompt validation bound rise <= 0.15 nats (needs `--pretrain-cache`).
  If nothing qualifies there is no `best/`, only `final/` (the log says so). Tolerances are fixed before training and stored in the recipe.
- **Old scores are always cached** on a separate no-grad pass, even for `mu=1` (cost is negligible next to ~64 rollout forwards per response), so one code path serves `mu>1`.
- **Resume** only at rollout-batch boundaries; everything stochastic is a pure function of (seed, batch index), so an interrupted run is bit-identical on CPU.
  The recipe (SFT/reference/tokenizer hashes, reward version + coefficients, manifest id, scoring convention, all hyperparameters) must match.
- Optional pieces implemented and tested: `--lora-r` (fresh RL adapter on the merged SFT model; export is merged/plain), `--lambda-sft` replay (needs `--sft-cache`),
  `--updates-per-rollout > 1`, `--prompt-mask-probability` (protects `[BOS]` and chat markers).

## Experiment B on the real SFT model (8 prompts x G=4, 256 slots, MPS)

| steps | mean reward | mean coverage | all words | groups with all-equal rewards | forward calls / s per response |
|---|---|---|---|---|---|
| 64 (doc default) | 0.539 | 0.552 | 25% | 0% | 64 / 1.7 s |
| 128 | 0.485 | 0.500 | 19% | 0% | 128 / 3.4 s |

The SFT model neither saturates nor fails the task, so group-relative advantages carry signal. Doubling denoising steps did not help coverage, so 64 stays the default.
Stories average 253 tokens at capacity 256 (they fill the window; 31/32 end on punctuation) and `unfinished` is rare (3%), so the unfinished penalty is almost inert at this capacity.
That "fills the window" is the **length leak** (found 2026-12-05): the base was pre-trained on story blocks and the SFT model on packed blocks, so both end at the edge of the canvas whatever its size.

## Response capacity and the length leak (changed 2026-12-05)

- Defaults are now **448 response slots and 112 steps** (were 256 / 64). 448 is far above real story length (median 198 tokens, p90 333), so no real story has to be cut, and it leaves 64 window slots for the prompt. With a capacity that cuts stories, the unfinished penalty would reward "end before the last `[MASK]`", which teaches the window-length habit again.
- `--steps 0` (the default) means 8 steps per 32-token decoding block (`rl_rollout.steps_for`): 112 at 448, the same density as 64 at 256. A fixed total would make the sampler coarser at larger capacities, so RL would optimise a different policy from the one being evaluated.
- Cost: rollouts stop after the decoding block holding the end token, so the number of calls follows story length. But every call, and the scorer's forward and backward pass, works on the full prefix + capacity canvas. Expect about 1.7x the time per update and more activation memory than at 256 slots.
- `train` warns when the SFT checkpoint was not trained on the row layout, and notes when its base was not pre-trained on stream blocks. Both layouts are recorded in `run_info.json` (`sft_layout`, `base_packing`). The forgetting guard evaluates on the base's own layout. The SFT replay (`--lambda-sft`) uses the SFT model's layout and tail weight.
- A run started under the old defaults refuses to resume with the new ones; the message says to add `--capacity 256 --steps 64`.
- `eval --length-n N` adds a length-vs-capacity check (plain prompt, 128/256/480 slots, one token per step, the same seeds) for both models.
Visible text quality is low (repeated phrases, fragments) at 4 tokens/step; coverage is a proxy, read samples before trusting it. Outputs were written to `reports/audit_sft*/` (deleted from the Mac on 2026-12-01 to free disk space; re-run `audit` to regenerate).

## Pilot run on the real SFT model (debugging budget, not a convergence study)

**The test numbers below are for `final/` (update 50), not for the selected `best/` (update 25)**; `best/` was not evaluated on `rl_test`, so the test split was not used for selection.
`train --updates 50 --lr 1e-5` (2 prompts x G=4 per update, full fine-tune, MPS, ~15 s/update, ~14 min). Log, reports and prompt manifest were deleted from the Mac on 2026-12-01 to free disk space (regenerate with `prep`, `train`, `eval`);
checkpoint `checkpoints/pilot_words_v1/{best,final}` (also deleted on 2026-12-01; the base data and checkpoints under `DLM/data` and `DLM/checkpoints` were removed too: rebuild with `run.py phase0`/`phase2`, and the SFT/base models download from the Hub); comparison: `reports/pilot_final_vs_sft/` (100 untouched `rl_test` prompts, one sample each, matched seeds).

| | SFT | RL `final` (update 50) | RL - SFT (95% paired CI) |
|---|---|---|---|
| mean coverage | 0.563 | 0.610 | +0.047 [-0.010, +0.100] |
| all-words rate | 0.150 | 0.180 | +0.030 [-0.060, +0.120] |
| 4-gram repeat | 0.042 | 0.039 | -0.003 [-0.012, +0.006] |
| finished rate | 0.990 | 1.000 | |
| plain-prompt validation bound (nats/token) | 1.9953 | 1.9991 | +0.004 |
| plain-prompt token repetition / distinct-2 (16 samples) | 0.204 / 0.389 | 0.254 / 0.378 | +0.050 / -0.011 |

Reading: the full collect-score-update path works on the real model (finite gradients, ratio 1.0 on the shared view at the first update, KL proxy growing from 0 to ~0.04,
no clipping at mu=1), and the test-split metrics did not regress (plain-prompt repetition rose by 0.05 on only 16 samples: too few to judge, watch it in longer runs). The gain in constraint success is positive but **not statistically established** (intervals include zero); `rl_val` coverage
went 0.542 -> 0.667 (update 25) -> 0.611 (update 50) on only 24 prompts. `best/` is the update-25 checkpoint (gate passed); `final/` is update 50. Next steps per the
document: more updates / a short learning-rate sweep (1e-6, 3e-6, 1e-5), more training prompts per update, then Experiments D-H.

## Not built / not claimed

- **Story length is set by the canvas, not chosen by the model.** Every evaluated sample is exactly 253 tokens (SFT, RL and plain prompts alike), so the `unfinished`
  penalty is inert and the `finished_rate` part of the selection gate cannot fire: the gate effectively checks only the 4-gram repeat and the retention bound. This comes
  from SFT plus the fixed-canvas sampler, not from the RL code, but length and termination are NOT being guarded here.

- **Publishing a result that is not established.** The upload card embeds whatever the cell-13 report says and claims no improvement without one; if the paired interval includes zero the card says so.
- **Algorithm B** (stored-trajectory REINFORCE, needs a new exogenous-schedule sampler) is out of scope for this first build.
- No batched rollouts: the sampler generates one response at a time (the main cost). No blind-pair reader or LLM judge; `samples.jsonl` holds every text for manual reading.
- `rl_eval` does not report the SFT *validation* bound (needs an SFT cache); it reports the pre-training plain-prompt bound when `--pretrain-cache` exists.
- Nothing here shows RL improves real Story quality: the tests prove the mechanism on a controlled synthetic task, and the pilot below is a debugging run, not a convergence study.
