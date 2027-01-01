"""Pin the drafter configs against the published checkpoints.

Fixtures are the real config.json files from the December 2026 repos, copied
verbatim (except dsv41, trimmed to the drafter fields plus a target subset so
the flattening path is still exercised).
"""
from pathlib import Path

from fikra.drafters import DraftSpec, read_config, verify_block

FIX = Path(__file__).parent / "fixtures"


def test_dspine2_qwen4_reads_as_five_layer_block_eight():
    s = read_config(FIX / "qwen4_dspine2_b8.json")
    assert s.family == "dspine2"
    assert s.num_layers == 5
    assert s.hidden == 2048
    assert s.head_dim == 256
    assert s.block_size == 8
    assert s.predicted_tokens_per_step == 7
    assert s.target_layer_ids == (19, 23, 27, 31, 35)
    assert s.n_target_layers == 40
    assert s.sliding_window == 0
    assert verify_block(s) == []


def test_dspine2_deepseek_uses_stage_count_not_the_target_layer_count():
    # The repo carries the target's text_config with num_hidden_layers=40.
    # The drafter has three stages; reading 40 here would size the draft
    # model 13x too large.
    s = read_config(FIX / "dsv41_dspine2_b8.json")
    assert s.family == "dspine2"
    assert s.num_layers == 3
    assert s.hidden == 5120
    assert s.block_size == 8
    assert s.target_layer_ids == (21, 37, 38, 39)
    assert verify_block(s) == []


def test_cohere_dspark_reads_sliding_window_and_markov_head():
    s = read_config(FIX / "north_mini_code_dspark.json")
    assert s.family == "dspark"
    assert s.num_layers == 5
    assert s.hidden == 2048
    assert s.head_dim == 128
    assert s.block_size == 7
    # DeepSpec's build_dspark_proposal sets proposal_draft_tokens = int(block_size):
    # for DSpark the block size is the proposal count, not block - 1.
    assert s.predicted_tokens_per_step == 7
    assert s.target_layer_ids == (2, 13, 24, 35, 46)
    assert s.markov_rank == 256
    assert s.confidence_head is True
    assert s.sliding_window == 4096
    assert s.draft_vocab == 32000
    assert s.vocab == 262144
    assert verify_block(s) == []


def test_liquid_dspark_and_dflash2_differ_only_where_they_should():
    dspark = read_config(FIX / "lfm3_dspark.json")
    dflash = read_config(FIX / "lfm3_dflash2.json")
    assert dspark.family == "dspark"
    assert dflash.family == "dflash2"
    # Both tap the same five target layers of the 24-layer LFM3.
    assert dspark.target_layer_ids == dflash.target_layer_ids == (2, 6, 10, 18, 22)
    # DSpark states the target's layer count; DFlash2's config does not, so it
    # stays unknown and range checking is skipped rather than guessed.
    assert dspark.n_target_layers == 24
    assert dflash.n_target_layers == 0
    # Block sizes differ: DSpark proposes block_size (9), DFlash2 proposes
    # prediction_tokens (15) out of a 16-token block.
    assert (dspark.block_size, dspark.predicted_tokens_per_step) == (9, 9)
    assert (dflash.block_size, dflash.predicted_tokens_per_step) == (16, 15)


def test_verify_block_catches_a_target_with_too_few_layers():
    s = read_config(FIX / "north_mini_code_dspark.json")
    problems = verify_block(s, n_target_layers=32)
    assert any("out of range" in p for p in problems)


def test_deepseek_released_dspark_config_reads_seven_proposals():
    # deepseek-ai/dspark_qwen3_4b_block7: the reference pair this repo is
    # measured against on the T4 run.
    s = read_config(FIX / "deepseek_dspark_qwen3_4b_block7.json")
    assert s.family == "dspark"
    assert s.num_layers == 5
    assert s.hidden == 2560
    assert s.block_size == 7
    assert s.predicted_tokens_per_step == 7
    assert s.target_layer_ids == (1, 9, 17, 25, 33)
    assert s.n_target_layers == 36
    assert s.markov_rank == 256
    assert s.confidence_head is True
    assert verify_block(s) == []


def test_verify_block_rejects_duplicate_target_layers():
    s = read_config(FIX / "qwen4_dspine2_b8.json")
    dup = DraftSpec(**{**s.__dict__, "target_layer_ids": (19, 19, 27)})
    assert "duplicate target_layer_ids" in verify_block(dup)


def test_verify_block_rejects_proposals_at_or_above_block_size():
    s = read_config(FIX / "qwen4_dspine2_b8.json")
    bad = DraftSpec(**{**s.__dict__, "num_proposals": s.block_size + 1})
    assert any("exceed block" in p for p in verify_block(bad))
