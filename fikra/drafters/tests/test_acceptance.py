"""The acceptance harness measures alpha on a fake adapter, and the fake is
constructed so alpha is known by hand.
"""
import pytest

from fikra.drafters.acceptance import run_acceptance


class HalfAcceptingAdapter:
    """Accepts the first two of a three-token block, then disagrees."""

    def propose(self, prefix):
        return [10, 11, 12]

    def target_argmax(self, prefix, proposed):
        return [proposed[0], proposed[1], 99, 7]


def test_run_acceptance_measures_alpha_and_emits_the_implied_speedup():
    r = run_acceptance(
        HalfAcceptingAdapter(),
        prompts=[[0, 1]],
        verify_cost=1.60,
        draft_cost=0.31,
        draft_len=3,
        steps_per_prompt=5,
    )
    assert r.stats.steps == 5
    assert r.alpha == 2.0
    # (1 + 2) / (1.60 + 0.31) = 3 / 1.91
    assert r.speedup().speedup == pytest.approx(3.0 / 1.91)


def test_run_acceptance_prefix_grows_by_the_committed_tokens():
    seen = []

    class Recorder(HalfAcceptingAdapter):
        def propose(self, prefix):
            seen.append(len(prefix))
            return super().propose(prefix)

    run_acceptance(
        Recorder(), prompts=[[0, 1]], verify_cost=1.6, draft_cost=0.0,
        draft_len=3, steps_per_prompt=3,
    )
    # each step commits accepted 2 + target token 1 = 3 new tokens
    assert seen == [2, 5, 8]
