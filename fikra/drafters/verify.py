"""Verification arithmetic for any drafter.

The drafter proposes a block of tokens; the target scores the block once and we
keep a prefix. Every lab's drafter (DSpine2, DSpark, DFlash2, MTP) feeds the
same verifier, so this module is deliberately free of any drafter's shapes.

Two paths:

* greedy (temperature 0): accept the longest prefix where the target's argmax
  equals the proposed token, then emit the target's own token at the first
  mismatch. Token-exact against target-only decoding, which is what makes a
  speedup measurable without a quality caveat.
* rejection sampling: accept proposed token ``y`` with probability
  ``min(1, p(y)/q(y))``, otherwise sample from the residual ``max(0, p-q)``
  renormalised. Distribution-exact, which is the standard speculative-sampling
  guarantee.

Acceptance statistics are plain ratios so a benchmark result is one number:
tokens accepted per step, and tokens emitted per step (accepted prefix plus the
target's own token).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Verdict:
    """What one verification step kept."""

    accepted: int
    """Number of proposed tokens accepted (0 .. len(proposed))."""

    token: int
    """The target's own token at the first mismatch, or the bonus token when
    every proposal was accepted."""

    all_accepted: bool

    @property
    def emitted(self) -> int:
        """Tokens this step commits: accepted proposals plus the target token."""
        return self.accepted + 1


def greedy_accept(proposed: np.ndarray, target_argmax: np.ndarray) -> Verdict:
    """Greedy verification.

    ``proposed`` are the draft tokens for one block, ``target_argmax`` the
    target's argmax at each position: position 0 scores the token after the
    anchor, so its argmax is what the target would emit instead of
    ``proposed[0]``, and ``target_argmax[-1]`` is the bonus token.

    ``len(target_argmax)`` must be ``len(proposed) + 1``: each proposal gets one
    target position to verify against, and the last position is the bonus.
    """
    proposed = np.asarray(proposed).reshape(-1)
    target_argmax = np.asarray(target_argmax).reshape(-1)
    if target_argmax.size != proposed.size + 1:
        raise ValueError(
            f"need len(target_argmax) == len(proposed) + 1, got "
            f"{target_argmax.size} and {proposed.size}"
        )
    accepted = 0
    for i, tok in enumerate(proposed):
        if int(target_argmax[i]) != int(tok):
            return Verdict(accepted=accepted, token=int(target_argmax[i]), all_accepted=False)
        accepted += 1
    return Verdict(accepted=accepted, token=int(target_argmax[-1]), all_accepted=True)


def rejection_sample(
    proposed: np.ndarray,
    target_probs: np.ndarray,
    draft_probs: np.ndarray,
    rng: np.random.Generator | None = None,
) -> Verdict:
    """Distribution-exact verification (Leviathan et al. 2023).

    ``target_probs`` and ``draft_probs`` are ``(len(proposed)+1, V)`` rows of
    probabilities, normalised. Row ``i`` scores ``proposed[i]``; the final row
    is the bonus distribution used when every proposal is accepted.
    """
    proposed = np.asarray(proposed).reshape(-1)
    target_probs = np.asarray(target_probs, dtype=np.float64)
    draft_probs = np.asarray(draft_probs, dtype=np.float64)
    n = proposed.size
    if target_probs.shape[0] != n + 1 or draft_probs.shape[0] != n + 1:
        raise ValueError(
            f"target_probs and draft_probs must have {n + 1} rows, got "
            f"{target_probs.shape[0]} and {draft_probs.shape[0]}"
        )
    if rng is None:
        rng = np.random.default_rng()
    accepted = 0
    for i, tok in enumerate(proposed):
        p = target_probs[i, int(tok)]
        q = draft_probs[i, int(tok)]
        if q <= 0.0:
            break
        if rng.random() < min(1.0, p / q):
            accepted += 1
            continue
        residual = np.clip(target_probs[i] - draft_probs[i], 0.0, None)
        total = residual.sum()
        if total <= 0.0:
            # p and q agree; accept the proposal deterministically.
            accepted += 1
            continue
        tok2 = int(rng.choice(residual.size, p=residual / total))
        return Verdict(accepted=accepted, token=tok2, all_accepted=False)
    bonus = int(rng.choice(target_probs[-1].size, p=target_probs[-1] / target_probs[-1].sum()))
    return Verdict(accepted=accepted, token=bonus, all_accepted=True)


@dataclass
class AcceptanceStats:
    """Accumulates verification outcomes for a benchmark run."""

    steps: int = 0
    accepted_total: int = 0
    emitted_total: int = 0
    blocks_all_accepted: int = 0

    def add(self, v: Verdict) -> None:
        self.steps += 1
        self.accepted_total += v.accepted
        self.emitted_total += v.emitted
        if v.all_accepted:
            self.blocks_all_accepted += 1

    @property
    def mean_accepted(self) -> float:
        return self.accepted_total / self.steps if self.steps else 0.0

    @property
    def mean_emitted(self) -> float:
        return self.emitted_total / self.steps if self.steps else 0.0

    def summary(self) -> dict[str, float]:
        return {
            "steps": self.steps,
            "mean_accepted": self.mean_accepted,
            "mean_emitted": self.mean_emitted,
            "tokens_per_step": self.mean_emitted,
            "all_accepted_rate": (self.blocks_all_accepted / self.steps) if self.steps else 0.0,
        }
