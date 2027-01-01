"""Turn draft acceptance into the only two numbers that matter.

A drafter is worth shipping when it raises tokens per step enough that the
verify cost is paid back. That needs two measurements:

* alpha: the mean number of accepted draft tokens per verification step,
  measured with ``verify.greedy_accept`` over real target and draft logits
  (or with ``verify.rejection_sample`` for distribution-exact sampling);
* c: the verify cost of one block as a multiple of a single target step.

Everything else is arithmetic: for a draft block of length ``n`` with
acceptance ``alpha`` (mean accepted tokens, 0..n),

    tokens per step = 1 + alpha

and the speedup over target-only decoding is

    (1 + alpha) / (1 + c - 1)   ==   (1 + alpha) / c

when the draft itself is free (a 0.6B drafter next to a 30B target is close
enough), and

    (1 + alpha) / (c + draft_cost_ratio)

when it is not. Both are stated here so a measured number can be checked
against the arithmetic instead of a hunch, the same way ``decode_budget.py``
does for bandwidth.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from . import verify


@dataclass(frozen=True)
class Speedup:
    """Arithmetic result for one (alpha, c) pair."""

    draft_len: int
    alpha: float
    verify_cost: float
    draft_cost: float

    @property
    def tokens_per_step(self) -> float:
        return 1.0 + self.alpha

    @property
    def speedup(self) -> float:
        cost = self.verify_cost + self.draft_cost
        return self.tokens_per_step / cost if cost > 0 else 0.0

    @property
    def break_even_alpha(self) -> float:
        """Smallest alpha that pays for the verify cost at this c."""
        return max(0.0, (self.verify_cost + self.draft_cost) - 1.0)


def speedup_for(draft_len: int, alpha: float, verify_cost: float, draft_cost: float = 0.0) -> Speedup:
    """Speedup of speculative decoding over target-only decoding.

    ``verify_cost`` is one verify block as a multiple of one target step
    (1.0 means a verify step costs exactly one target step, i.e. perfect
    through-put per token, which is the idealised case). ``draft_cost`` is the
    draft forward as a multiple of one target step.
    """
    if draft_len < 1:
        raise ValueError("draft_len must be at least 1")
    if not (0.0 <= alpha <= draft_len):
        raise ValueError(f"alpha must be within [0, {draft_len}], got {alpha}")
    if verify_cost <= 0:
        raise ValueError("verify_cost must be positive")
    return Speedup(draft_len=draft_len, alpha=alpha, verify_cost=verify_cost, draft_cost=draft_cost)


def measure_acceptance(
    propose: Callable[[Sequence[int]], Sequence[int]],
    target_argmax: Callable[[Sequence[int], Sequence[int]], Sequence[int]],
    prompts: Sequence[Sequence[int]],
    steps_per_prompt: int = 8,
) -> verify.AcceptanceStats:
    """Measure acceptance over real prompts.

    ``propose(prefix)`` returns draft tokens for the next block (length n).
    ``target_argmax(prefix, proposed)`` returns the target's argmax for each
    proposal position plus one bonus position (length n+1). Both are plain
    callables so the loop works with numpy logits, fake logits in tests, or a
    torch model on a GPU without importing torch here.
    """
    stats = verify.AcceptanceStats()
    for prompt in prompts:
        prefix = list(prompt)
        for _ in range(steps_per_prompt):
            proposed = list(propose(prefix))
            if not proposed:
                break
            target = list(target_argmax(prefix, proposed))
            verdict = verify.greedy_accept(np.array(proposed), np.array(target))
            stats.add(verdict)
            prefix.append(verdict.token)
            prefix.extend(proposed[: verdict.accepted])
    return stats
