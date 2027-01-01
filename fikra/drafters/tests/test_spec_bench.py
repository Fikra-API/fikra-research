import numpy as np
import pytest

from fikra.drafters import spec_bench, verify


def test_speedup_is_one_when_nothing_is_accepted_and_verify_is_free():
    s = spec_bench.speedup_for(draft_len=7, alpha=0.0, verify_cost=1.0)
    assert s.speedup == pytest.approx(1.0)


def test_speedup_matches_the_closed_form():
    # 3 accepted per step, verify costs 1.6 target steps: 4 / 1.6 = 2.5x
    s = spec_bench.speedup_for(draft_len=4, alpha=3.0, verify_cost=1.6)
    assert s.tokens_per_step == pytest.approx(4.0)
    assert s.speedup == pytest.approx(2.5)


def test_break_even_alpha_is_the_verify_cost_minus_one():
    s = spec_bench.speedup_for(draft_len=7, alpha=0.0, verify_cost=1.94)
    assert s.break_even_alpha == pytest.approx(0.94)


def test_inkling_dspark_measured_speedups_follow_from_alpha_c_and_draft_cost():
    # Inkling 2 Mini on 70 W T4s (published): verify 1.60 / 1.94 / 2.44x a
    # target step for k=1/2/3, accepting 0.66 / 1.05 / 1.29 extra tokens, and
    # measured 35.6 / 35.6 / 31.7 tok/s against 41.0 greedy. The draft forward
    # is not free: it costs ~0.31 / 0.42 / 0.52 target steps, which is what
    # turns the k=1 case from a 1.04x arithmetic win into the measured 0.87x.
    measured = ((0.66, 1.60, 0.31, 0.868), (1.05, 1.94, 0.42, 0.868), (1.29, 2.44, 0.52, 0.773))
    for alpha, c, draft_cost, want in measured:
        s = spec_bench.speedup_for(draft_len=3, alpha=alpha, verify_cost=c, draft_cost=draft_cost)
        assert s.speedup == pytest.approx(want, abs=0.01)
        assert s.speedup < 1.0


def test_speedup_rejects_alpha_beyond_the_draft_len():
    with pytest.raises(ValueError):
        spec_bench.speedup_for(draft_len=2, alpha=3.0, verify_cost=1.2)


def test_a_cheap_drafter_with_high_acceptance_is_worth_it():
    # DFlash2 block 16 (15 proposals), alpha 9, verify 2.44x, draft 0.2x: 10/2.64
    s = spec_bench.speedup_for(draft_len=15, alpha=9.0, verify_cost=2.44, draft_cost=0.2)
    assert s.speedup == pytest.approx(10.0 / 2.64)


def test_measure_acceptance_counts_tokens_per_step_over_prompts():
    def propose(prefix):
        return [1, 2, 3]

    def target_argmax(prefix, proposed):
        # accept two proposals then disagree at position 2, bonus token 9
        return [proposed[0], proposed[1], 99, 9]

    stats = spec_bench.measure_acceptance(propose, target_argmax, prompts=[[0]], steps_per_prompt=4)
    assert stats.steps == 4
    assert stats.mean_accepted == 2.0
    assert stats.mean_emitted == 3.0


def test_measure_acceptance_agrees_with_greedy_verification_directly():
    proposed = np.array([4, 5, 6])
    target = np.array([4, 5, 88, 7])
    assert verify.greedy_accept(proposed, target) == verify.Verdict(accepted=2, token=88, all_accepted=False)
