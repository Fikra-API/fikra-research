# fikra-research

Fikra Research: open, reproducible systems work. Apache 2.0.

## Why

We work on systems efficiency, not parameter scale. The goal is to make
frontier open models run and fine-tune fast on GPUs anyone can access — a free
Kaggle T4 or a cheap Colab L4 — with every result open and reproducible.

## Phase 1 (active): Inkling 2 Mini on T4 and L4

Thinking Machines' Apache 2.0 looped MoE. 26.4B total, 3.4B active, layers
6-17 run three times (48 layer-equivalents). Experts ship in NVFP4 (layers
0-19) and MXFP8 (20-23), which T4 and L4 have no hardware for; everything
else is bf16/fp32, so only the MoE path needs software dequant.

In `fikra/inkling_t4l4/`:

- one benchmark harness — every number goes through it
- FP4-dequant MoE GEMV kernels (Triton, kernel #1)
- memory planner for a 16 GB card
- loop-aware execution
- compressed KV cache
- MTP speculative decoding using the shipped `mtp.safetensors` head; our own
  draft head only if its acceptance is poor or it will not fit
- loop-aware QLoRA

**Measured result: 41.0 tok/s on 2x T4, 98.1% top-1 agreement with fp16.** See
below and `Fikra-API/inkling-2-mini-t4`.

Checkpoint facts the code relies on, all verified against the released files
rather than assumed:

| Fact | Value |
|---|---|
| Main weights | 19.53 GB, 1244 tensors, NVFP4 layers 0-19, MXFP8 20-23 |
| Expert bytes, NVFP4 | 4,478,984 B per expert (4.5 bits/weight incl. scales) |
| Expert bytes, MXFP8 | 8,211,456 B per expert (8.25 bits/weight incl. scales) |
| NVFP4 scales | one FP8 E4M3 per 16 **K** elements, `[128, 2304, K/16]` |
| MXFP8 scales | one ue8m0 per 32 **K** elements, `[128, 2304, K/32]` |
| NVFP4 global scale | `amax / outer_scale_denominator`, denominator 2688 |
| MTP head | `mtp.safetensors`, 635,801,416 B, 3 dense layers, intermediate 9216 |
| MTP targets | layer ids 5, 23, 41, 48; block 8; markov_rank 256 |
| Vision | in the main weights (`model.visual.*`, 636 MB), skipped in Phase 1 |

The NVFP4 global scale and the K-major scale axis both cost a full `[N, K]`
tensor of correctness if missed; `nvfp4.py` refuses a scale tensor that does
not expand to the code shape instead of broadcasting. `research/nvfp4_probe.py`
checks a checkpoint on disk and prints the inferred block width.

Targets: 100+ tok/s on L4, 60+ tok/s on T4 within 16 GB, within about 1-2
points of full-precision quality on Fikra Benchmark 500, 32k+ context on L4,
QLoRA on 1x L4 and 2x T4, one-click Kaggle notebooks.

Targets are not results. Numbers appear here only once measured, with the
raw JSON in `results/`.

## Where the numbers actually stand

**Status 2026-12-01: Inkling 2 Mini runs at 41.0 tok/s on 2x Tesla T4, and the
output is correct.**

Measured on 2x Tesla T4 (`sm_75`) at a 70 W cap, layer-split layout, greedy
decode, 10 prompts / 4,476 steps:

| | measured |
|---|---|
| decode | **41.0 tok/s** (40.9 median, 21.2 ms/step) |
| quality | **+1.16%** perplexity vs fp16, **98.1%** top-1 agreement |
| DSpark speculation | token-identical to greedy, slower at 70 W |
| Strata SQ-15, single T4 (reference) | 22.6 tok/s |

Method, notebook, Triton kernels and raw JSON:
[`Fikra-API/inkling-2-mini-t4`](https://github.com/Fikra-API/inkling-2-mini-t4),
write-up at [fikraapi.co.ke/research/inkling-2-mini](https://fikraapi.co.ke/research/inkling-2-mini).

Kept for history: `results/releases/2026-11-28_first_real_token.json` records an
earlier 0.15 tok/s run with degenerate output. That engine had been built from a
guessed architecture (the router scored against the vocabulary matrix instead of
the expert gate). The engine was rebuilt from transformers' own `inkling2_loop`
reference and the checkpoint's official name mapping; it is not a throughput
result and not current.

## Phase 1b (started): speculative drafters, one reader for all labs

December 2026 published drafters in three incompatible formats: DSpine2
(Tencent), DSpark (Cohere, LiquidAI) and DFlash2 (LiquidAI). `fikra/drafters/`
reads any of them into one `DraftSpec`, checks it against a target, and provides
the greedy and rejection-sampling verifiers plus the speed arithmetic.

Measured on 2x T4 (2026-12-30, `docs/proof/dspark_qwen3_4b_t4.md`): target
`Qwen/Qwen3-4B`, drafter `deepseek-ai/dspark_qwen3_4b_block7`, greedy, 6 prompts
x 48 tokens. alpha 2.1709 accepted tokens per step, 12.15 tok/s speculative vs
17.20 tok/s target-only, measured speedup 0.706x against (1 + alpha) / c = 0.714
with c = 4.441. The arithmetic reproduces the clock to 1.1%.

Why it is worth having: it is the same shape as the Inkling DSpark result on
70 W T4s (token-identical to greedy, 35.6 vs 41.0 tok/s). Acceptance is real;
the verify block is what loses. A shared reader and verifier is what makes the
next drafter measurable instead of a guess.

## Benchmark 500

Quality is measured on the frozen 500-task suite (LiveCodeBench 100, MMLU-Pro
100, GSM8K 75, IFEval 75, BFCL 50, FRES 50, GPQA-Diamond 50). The manifest is
read from [`Fikra-API/fikra-benchmark`](https://github.com/Fikra-API/fikra-benchmark)
at a pinned commit, never copied here, so there is one frozen version.

```sh
git clone https://github.com/Fikra-API/fikra-benchmark
export FIKRA_BENCHMARK_DIR=$(pwd)/fikra-benchmark
pytest -q
```

## Published: 2x T4 kernels and benchmark

The Turing (`sm_75`) implementation - custom Triton kernels, the executed Kaggle
notebook, and the standalone CLI runner - is published separately:

- [`Fikra-API/inkling-2-mini-t4`](https://github.com/Fikra-API/inkling-2-mini-t4) -
  kernels, notebook, runner, method
- Write-up: [fikraapi.co.ke/research/inkling-2-mini](https://fikraapi.co.ke/research/inkling-2-mini)

Measured on 2x Tesla T4 at a 70 W cap: **41.0 tok/s** greedy decode
(40.9 median, 21.2 ms/step), int8 dense vs fp16 within **+1.16%** perplexity at
**98.1%** top-1 agreement, and DSpark speculative decoding token-identical to
greedy but slower, because extra experts per verify block cost more than the
accepted tokens save at that power cap.

## Phase 2 (planning)

Train our own ~27B looped MoE from scratch at a fraction of the usual cost,
reusing the Phase 1 kernels plus FP8/FP4 training, MFU work and distillation.
No architecture is locked yet.

## Built on open research

DeepSeek, Moonshot, Thinking Machines and the open kernel work cited per
module.
