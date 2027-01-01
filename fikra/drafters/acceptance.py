"""Acceptance harness: draft block against target logits on a real checkpoint.

Everything upstream of this is arithmetic or config reading. This module is the
one that needs a model: it counts how many proposed tokens a target accepts the
way ``verify.greedy_accept`` defines acceptance, so alpha is measured instead of
estimated.

The model is passed in as a small adapter (three callables) rather than a torch
module, so the same loop runs on GPU with vLLM/SGLang, on a CPU with numpy
logits in tests, and on a T4 with the Inkling engine without importing torch
here. ``Adapter`` is the whole interface.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol, Sequence

import numpy as np

from . import verify


class Adapter(Protocol):
    """How to ask a target and a drafter for token scores."""

    def target_argmax(self, prefix: Sequence[int], proposed: Sequence[int]) -> Sequence[int]:
        """Target argmax: one per proposal position, then one bonus position."""

    def propose(self, prefix: Sequence[int]) -> Sequence[int]:
        """Draft tokens for the next block (length = draft spec proposals)."""


@dataclass
class AcceptanceRun:
    """One measured acceptance run: alpha over steps and the speedup it implies."""

    stats: verify.AcceptanceStats
    verify_cost: float
    draft_cost: float
    draft_len: int

    @property
    def alpha(self) -> float:
        return self.stats.mean_accepted

    def speedup(self):
        from .spec_bench import speedup_for
        return speedup_for(self.draft_len, self.alpha, self.verify_cost, self.draft_cost)


def run_acceptance(
    adapter: Adapter,
    prompts: Sequence[Sequence[int]],
    *,
    verify_cost: float,
    draft_cost: float,
    draft_len: int,
    steps_per_prompt: int = 16,
) -> AcceptanceRun:
    """Measure alpha with the shared greedy verifier, then convert to speedup."""
    stats = verify.AcceptanceStats()
    for prompt in prompts:
        prefix = list(prompt)
        for _ in range(steps_per_prompt):
            proposed = list(adapter.propose(prefix))
            if not proposed:
                break
            target = list(adapter.target_argmax(prefix, proposed))
            verdict = verify.greedy_accept(np.array(proposed), np.array(target))
            stats.add(verdict)
            prefix.append(verdict.token)
            prefix.extend(proposed[: verdict.accepted])
    return AcceptanceRun(
        stats=stats, verify_cost=verify_cost, draft_cost=draft_cost, draft_len=draft_len
    )
