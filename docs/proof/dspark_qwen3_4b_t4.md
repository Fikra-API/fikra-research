# DSpark acceptance on a real target: Qwen3-4B + deepseek-ai/dspark_qwen3_4b_block7

**Status 2026-12-30: measured on 2x Tesla T4. Speculative decoding is 0.71x
target-only (slower) on this pair; the arithmetic reproduces the clock within
1.1%.**
`results/releases/2026-12-30_dspark_qwen3_4b_t4.json`

## Question

Does one reader for the December drafter formats agree with the reference
implementation on real weights, and what does the arithmetic say when the
measured alpha is fed into it?

A drafter is worth shipping when it raises tokens per step enough that the
verify cost is paid back:

    speedup = (1 + alpha) / c

where alpha is the mean accepted draft tokens per verification step and c is the
cost of one verification step as a multiple of one target step. Phase 1 measured
c and alpha for Inkling 2 Mini on 2x T4 (70 W): DSpark was token-identical to
greedy but slower (35.6 vs 41.0 tok/s). This run does the same for a pair that
was released for exactly this purpose.

## Setup

| | |
|---|---|
| Target | `Qwen/Qwen3-4B` (4.02B params, bf16, 8.05 GB) |
| Drafter | `deepseek-ai/dspark_qwen3_4b_block7` (1.39B params, bf16, 2.79 GB) |
| Reference code | [`deepseek-ai/DeepSpec`](https://github.com/deepseek-ai/DeepSpec) (MIT) |
| Hardware | Kaggle 2x Tesla T4 (15.64 GB each), 70 W cap |
| Decode | greedy, 6 prompts x 48 tokens, 5 layers, block 7, 7 proposals |
| Drafter config | hidden 2560, 32 heads / 8 kv, head_dim 128, vocab 151936, target layers 1, 9, 17, 25, 33, markov rank 256, confidence head on |

## Why this pair

* It is the checkpoint DeepSpec trained and evaluated. Running its own modules
  means a mismatch is our reading of the config, not a reimplementation of the
  drafter.
* Both fit on one T4 (4.0B + 1.4B in bf16 = 10.8 GB), so the run is ~2 minutes
  of GPU time after the downloads.
* It is a DSpark pair, the format with the most December activity: Cohere's
  North Mini Code drafter and LiquidAI's LFM3 DSpark share the flat-config shape.

## Kaggle scheduling incident (2026-12-30)

The T4 kernel sat in `QUEUED` for hours across several pushes. That is a
platform-wide capacity incident, not our account: Kaggle's Product Feedback forum
has open December 2026 threads on it (`/discussions/product-feedback/760923`,
`/750694`), with reporters at queue positions above 2000 and 30h of GPU quota
unused. Kaggle's published API docs only cover rate limits (HTTP 429), not
queueing. One reported workaround is to cancel and re-push until a session
starts; version 5 got a GPU and completed.

Two failures before it were ours or the image's, not the scheduler's:

- version 2 imported `fikra.drafters`, which was not on GitHub yet
- version 4 hit Kaggle's newer `transformers` (5.27) breaking DeepSpec's
  `DynamicCache.crop(start)`; fixed by installing DeepSpec's pinned 5.10.2

## Measured on 2x T4, 2026-12-30

| | |
|---|---|
| Prompts x tokens | 6 x 48, greedy (temperature 0) |
| Block size / proposals | 7 / 7 |
| alpha, mean accepted per step | **2.1709** (1.58 to 2.57 per prompt) |
| median spec tok/s | **12.15** |
| median target-only tok/s | **17.20** |
| measured speedup | **0.706x** |
| c, seconds per verify step / seconds per target token | **4.441** |
| (1 + alpha) / c | **0.714** |

The arithmetic reproduces the clock to 1.1%. A 7-token DSpark block on a 4B
target on a 70 W T4 costs 4.44 target steps to verify and accepts 2.17 tokens per
step, so speculative decoding is slower. Acceptance is real; the verify block is
what loses. Break-even needs c < 1 + alpha = 3.17, and the measured c is 4.44.

The earlier CPU run gave alpha 1.8063 on 3 shorter prompts (24 tokens); the
difference from 2.1709 is the prompt set, not the device. Both are in
`results/releases/`.

## What the arithmetic says

## Two bugs this run caught

1. **DSpark's `block_size` is the proposal count, not the block length.** DeepSpec
   sets `proposal_draft_tokens = int(block_size)`. My reader assumed `block - 1`
   for all families; fixed in `fikra/drafters/spec.py` with the released
   `deepseek-ai/dspark_qwen3_4b_block7` config pinned as a test fixture.
2. **Kaggle's transformers 5.27 breaks DeepSpec.** `DynamicCache.crop()` now
   rejects a positive argument, and `forward_dspark_draft_block` calls
   `crop(start)`. DeepSpec pins `transformers==5.10.2`; the kernel now installs
   that version.

## How to reproduce

Kernels are private under `lacesseapp`:

- `fikra-dspark-acceptance-cpu` — alpha only, completed 2026-12-30
  (`kaggle kernels push -p /home/ben/kag/dspark_accept_cpu`)
- `fikra-dspark-acceptance-t4` — alpha + tok/s + c on 2x T4
  (`kaggle kernels push -p /home/ben/kag/dspark_accept`)

Outputs land in `/kaggle/working/results/*.json`. Local unit tests for the reader
and the verifier are `pytest fikra/drafters/tests` (25 tests, no GPU).

## What is checked

1. `spec.read_config` on the released config -> 5 layers, block 7, proposals 6
   (the block holds one anchor), target layers (1, 9, 17, 25, 33), markov 256.
2. Greedy acceptance against target argmax, the same rule as
   `fikra.drafters.verify.greedy_accept`.
3. alpha, tokens emitted per step, measured tok/s for speculative and
   target-only on the same prompts, and c measured as seconds per verify step
   over seconds per target-only token.
4. The arithmetic check: measured speedup vs `(1 + alpha) / c`.

## Limits

This is a 4B target on a T4 with 70 W caps, so c is near 1 and the drafter's own
forward is on the same card. It is a sanity check of the format and the verifier,
not a claim about large models. Absolute tok/s on Kaggle T4s varies with clock
throttling; the median over prompts is reported and the spread is in the JSON.
