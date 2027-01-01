"""Portable speculative-decoding drafters.

One reader for the drafter formats labs publish separately: DSpine2
(Tencent, for DeepSeek-V4.1-Flash and Qwen4-35B-A3B), DSpark (Cohere
North-Mini-Code, LiquidAI LFM3) and DFlash2 (LiquidAI LFM3). Each is a
five-or-six layer block-attention drafter with a target layer set, a draft
block size and (usually) a recurrent Markov head.

The point is not to reimplement a server. It is to turn the published
config.json into one normalised spec, so a verifier can check acceptance and a
loader can build the draft model without a fork per lab.
"""
from .spec import DraftSpec, read_config, verify_block

__all__ = ["DraftSpec", "read_config", "verify_block"]
