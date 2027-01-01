import numpy as np
import pytest

from fikra.drafters import verify


def test_greedy_accepts_the_full_prefix_then_takes_the_bonus_token():
    v = verify.greedy_accept(np.array([5, 6, 7]), np.array([5, 6, 7, 9]))
    assert (v.accepted, v.token, v.all_accepted, v.emitted) == (3, 9, True, 4)


def test_greedy_stops_at_the_first_mismatch_and_uses_the_target_token():
    v = verify.greedy_accept(np.array([5, 6, 7]), np.array([5, 99, 7, 9]))
    assert (v.accepted, v.token, v.all_accepted, v.emitted) == (1, 99, False, 2)


def test_greedy_rejects_a_block_whose_first_token_is_wrong():
    v = verify.greedy_accept(np.array([5, 6]), np.array([42, 6, 9]))
    assert (v.accepted, v.token, v.emitted) == (0, 42, 1)


def test_greedy_requires_one_more_target_position_than_proposals():
    with pytest.raises(ValueError):
        verify.greedy_accept(np.array([5, 6]), np.array([5, 6]))


def test_rejection_sample_with_identical_distributions_accepts_everything():
    rng = np.random.default_rng(0)
    probs = np.tile(np.array([[0.1, 0.2, 0.7]]), (3, 1))
    proposed = np.array([2, 2])
    v = verify.rejection_sample(proposed, probs, probs, rng=rng)
    assert v.accepted == 2 and v.all_accepted


def test_rejection_sample_falls_back_to_the_residual_when_target_disagrees():
    rng = np.random.default_rng(1)
    q = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
    p = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    v = verify.rejection_sample(np.array([2]), p, q, rng=rng)
    assert v.accepted == 0
    assert v.token == 0


def test_acceptance_stats_average_across_steps():
    s = verify.AcceptanceStats()
    s.add(verify.Verdict(accepted=2, token=1, all_accepted=False))
    s.add(verify.Verdict(accepted=4, token=2, all_accepted=True))
    assert s.steps == 2
    assert s.mean_accepted == 3.0
    assert s.mean_emitted == 4.0
    assert s.summary()["all_accepted_rate"] == 0.5
