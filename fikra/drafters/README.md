# fikra.drafters — one reader for the published speculative drafters

December 2026 shipped speculative drafters from several labs, each in its own
format:

| Repo | Family | Config | Layers | Block | Proposals | Target layers |
|---|---|---|---|---|---|---|
| `tencent/Qwen4-35B-A3B-DSpine2-b8` | DSpine2 | `dspine2_config` | 5 | 8 | 7 | 19, 23, 27, 31, 35 (of 40) |
| `tencent/DeepSeek-V4.1-Flash-1214-DSpine2-b8` | DSpine2 | `dspine2_config` | 3 stages | 8 | 7 | 21, 37, 38, 39 |
| `CohereLabs/North-Mini-Code-1.0-dspark` | DSpark | flat | 5 | 7 | 6 | 2, 13, 24, 35, 46 |
| `LiquidAI/LFM3-1.7B-DSpark` | DSpark | flat | 5 | 9 | 8 | 2, 6, 10, 18, 22 (of 24) |
| `LiquidAI/LFM3-1.7B-DFlash2` | DFlash2 | flat | 5 | 16 | 15 | 2, 6, 10, 18, 22 (of 24) |

What this package does:

- `spec.read_config` turns any of those config.json files into one `DraftSpec`.
- `spec.verify_block` checks it against the target's layer count, block size,
  proposal count and target layer set, so a config is rejected before 600 MB of
  weights are downloaded.
- `verify` implements greedy prefix acceptance and distribution-exact
  rejection sampling, free of any drafter's shapes.
- `spec_bench` turns acceptance into the two numbers that matter: tokens per
  step (1 + alpha) and speedup over target-only decoding.
- `acceptance.run_acceptance` measures alpha through a small `Adapter` protocol.

## The measurement

`proof/dspark_qwen3_4b_t4.md` is the write-up for the Kaggle 2x T4 run
(`lacesseapp/fikra-dspark-acceptance-t4`): target `Qwen/Qwen3-4B`, drafter
`deepseek-ai/dspark_qwen3_4b_block7`, run through DeepSeek's own `DeepSpec`
modules (MIT), greedy decode, 6 prompts x 64 tokens. Raw JSON is in
`results/releases/`.

## Why the split

A drafter is a small block-attention model; the only lab-specific parts are where
the config keeps its shapes and which target layers it taps. Keeping the verifier
and the speed arithmetic generic means a new lab's drafter needs a config reader
branch, not a fork.

## Contract checks that matter

- DSpine2 repos carry the *target's* `text_config` next to their own
  `dspine2_config`. The drafter's layer count is `num_stages` (3 for DeepSeek-V4.1,
  5 for Qwen4), never the target's 40 layers. Pinned in `tests/test_spec.py`.
- DSpark and DFlash2 state target layer ids as indices into the target, so
  `verify_block(spec, n_target_layers)` needs the target's layer count. When a
  config does not state `num_target_layers` (DFlash2), checking is skipped rather
  than guessed.
- Greedy acceptance is token-exact: accept the longest prefix whose target
  argmax equals the proposal, then emit the target's own token at the mismatch.

## Measured baseline this arithmetic must explain

Inkling 2 Mini on 2x T4 at 70 W (published): greedy 41.0 tok/s; DSpark verifies
cost 1.60 / 1.94 / 2.44x a target step for k=1/2/3 and accepts 0.66 / 1.05 /
1.29 extra tokens, giving 35.6 / 35.6 / 31.7 tok/s. `spec_bench` reproduces those
speedups only when the draft forward is charged its own cost, which is the
finding: a drafter that is not free loses at low acceptance.
