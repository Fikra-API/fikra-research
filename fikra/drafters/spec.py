"""A drafter config, normalised across labs.

A draft model is a small block-attention transformer that predicts several
tokens per step and is then verified against the target. Labs publish the
config.json but each in its own shape:

  * DSpine2 (Tencent): ``dspine2_config`` + ``dflash_config``, 5 layers,
    block 8, target layers [19, 23, 27, 31, 35] for Qwen4 and
    [21, 37, 38, 39] for DeepSeek-V4.1, proposals 7, a GQA draft over the
    target's sparse MLA cache for the DeepSeek variant.
  * DSpark (Cohere, LiquidAI): ``block_size``, ``markov_rank``,
    ``enable_confidence_head``, ``target_layer_ids``; 5 layers, block 7-9.
  * DFlash2 (LiquidAI): ``block_size`` 16, ``prediction_tokens`` 15,
    ``selector_rank``/``selector_top_k``, ``conv_kernel_size``.

This module reads any of those configs into one DraftSpec. No checkpoint bytes
are loaded here; shape fields come from config.json so a config can be checked
before downloading 600 MB of weights.

Target layer ids are indices into the target's layer list, not into the
draft's. They say where the drafter taps hidden states.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class DraftSpec:
    """One drafter, described independently of which lab published it."""

    family: str
    name: str
    num_layers: int
    hidden: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    intermediate: int
    vocab: int
    draft_vocab: int
    block_size: int
    num_proposals: int
    target_layer_ids: tuple[int, ...]
    markov_rank: int = 0
    confidence_head: bool = False
    sliding_window: int = 0
    tied_embeddings: bool = True
    has_embed_tokens: bool = False
    source_config_key: str = ""
    n_target_layers: int = 0
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def predicted_tokens_per_step(self) -> int:
        """Draft tokens one step can propose before verification.

        ``num_proposals`` is explicit in DSpine2 configs and ``prediction_tokens``
        in DFlash2. DSpark configs carry only ``block_size``, and there
        ``block_size`` *is* the proposal count: the block's first position
        consumes the anchor token and emits the first proposal (DeepSpec
        ``build_dspark_proposal`` sets ``proposal_draft_tokens = int(block_size)``).
        For DFlash2 the anchor is inside the block, so proposals = block - 1.
        """
        if self.num_proposals:
            return self.num_proposals
        if self.family == "dspark":
            return self.block_size
        return self.block_size - 1

    def summary(self) -> str:
        return (
            f"{self.name} [{self.family}] "
            f"{self.num_layers}L h={self.hidden} "
            f"heads={self.num_heads}/{self.num_kv_heads} "
            f"block={self.block_size} propose={self.predicted_tokens_per_step} "
            f"targets={list(self.target_layer_ids)} "
            f"markov={self.markov_rank}"
        )


def _first(d: dict[str, Any], *keys: str, default: Any = None) -> Any:
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return default


def _shape_from(cfg: dict[str, Any]) -> dict[str, Any]:
    """Flatten the places a lab may have put the drafter's shapes.

    A config is either a plain drafter config (Cohere, LiquidAI) or a full
    target config with a nested drafter block (Tencent's DSpine2 repos carry
    both the target's text_config and their own dspine2_config).
    """
    out: dict[str, Any] = dict(cfg)
    for key in ("text_config", "draft_config", "drafter_config"):
        sub = cfg.get(key)
        if isinstance(sub, dict):
            for k, v in sub.items():
                out.setdefault(k, v)
    return out


def read_config(path: str | Path) -> DraftSpec:
    """Read one drafter config.json into a DraftSpec."""
    p = Path(path)
    cfg = json.loads(p.read_text(encoding="utf-8"))
    compact = _shape_from(cfg)

    dspine = cfg.get("dspine2_config") if isinstance(cfg.get("dspine2_config"), dict) else {}
    dflash = cfg.get("dflash_config") if isinstance(cfg.get("dflash_config"), dict) else {}
    dspark = cfg.get("dspark_config") if isinstance(cfg.get("dspark_config"), dict) else {}
    model_type = str(_first(compact, "model_type", default=p.parent.name))

    arch0 = str(compact.get("architectures", [""])[0]).lower()
    if dspine or "dspine2" in arch0:
        family = "dspine2"
        source_key = "dspine2_config"
    elif "dflash2" in model_type or "dflash2" in arch0:
        family = "dflash2"
        source_key = "dflash_config" if dflash else "config"
    elif "dspark" in model_type or "dspark" in arch0 or dspark:
        family = "dspark"
        source_key = "dspark_config" if dspark else "config"
    else:
        family = model_type
        source_key = "config"

    block = int(
        _first(
            dspine, "block_size",
            default=_first(
                compact, "block_size",
                default=_first(dflash, "block_size", default=0),
            ),
        )
    )
    explicit_proposals = int(_first(
        dspine, "num_proposals",
        default=_first(compact, "num_proposals",
                       default=_first(compact, "prediction_tokens", default=0)),
    ))
    proposals = explicit_proposals
    target_layers = tuple(
        int(x) for x in (
            _first(dspine, "target_layer_ids",
                   default=_first(dflash, "target_layer_ids",
                                  default=_first(compact, "target_layer_ids", default=[])))
        )
    )
    if family == "dspine2":
        # A DSpine2 repo carries the target's text_config next to its own
        # dspine2_config; the drafter's layer count is its stage count, never
        # the target's 40 layers.
        num_layers = int(_first(dspine, "num_stages", default=5))
    else:
        num_layers = int(_first(compact, "num_hidden_layers", default=0))
    n_target_layers = int(
        _first(dflash, "num_target_layers",
               default=_first(dspine, "num_target_layers",
                              default=_first(compact, "num_target_layers", default=0)))
    )

    return DraftSpec(
        family=family,
        name=str(_first(compact, "base_model_name_or_path", default=_first(compact, "target_model", default=model_type))),
        num_layers=num_layers,
        hidden=int(_first(compact, "hidden_size", default=0)),
        num_heads=int(_first(compact, "num_attention_heads", default=0)),
        num_kv_heads=int(_first(compact, "num_key_value_heads", default=0)),
        head_dim=int(_first(compact, "head_dim", default=0)),
        intermediate=int(_first(compact, "intermediate_size", default=0)),
        vocab=int(_first(compact, "vocab_size", default=0)),
        draft_vocab=int(_first(compact, "draft_vocab_size", default=_first(compact, "vocab_size", default=0))),
        block_size=block,
        num_proposals=proposals,
        target_layer_ids=target_layers,
        markov_rank=int(_first(compact, "markov_rank", default=_first(dspark, "markov_rank", default=0))),
        confidence_head=bool(_first(compact, "enable_confidence_head", default=False)),
        sliding_window=int(_first(compact, "sliding_window", default=0)),
        tied_embeddings=bool(_first(compact, "tie_word_embeddings", default=True)),
        has_embed_tokens=bool(_first(compact, "has_embed_tokens", default=False)),
        source_config_key=source_key,
        n_target_layers=n_target_layers,
        extra={"model_type": model_type, "architectures": compact.get("architectures", [])},
    )


def verify_block(spec: DraftSpec, n_target_layers: int = 0) -> list[str]:
    """Check a spec against a target model. Returns problems, empty if fine.

    ``n_target_layers`` defaults to whatever the config declared, which is the
    only count available for a draft-only repo.
    """
    n_target_layers = n_target_layers or spec.n_target_layers
    problems: list[str] = []
    if not spec.target_layer_ids:
        problems.append("no target_layer_ids")
    if n_target_layers and any(not (0 <= i < n_target_layers) for i in spec.target_layer_ids):
        problems.append(
            f"target layer id out of range for {n_target_layers} layers: "
            f"{list(spec.target_layer_ids)}"
        )
    if spec.block_size <= 1:
        problems.append(f"block_size must be > 1, got {spec.block_size}")
    if spec.predicted_tokens_per_step > spec.block_size:
        problems.append(
            f"proposals {spec.predicted_tokens_per_step} exceed block {spec.block_size}"
        )
    if len(set(spec.target_layer_ids)) != len(spec.target_layer_ids):
        problems.append("duplicate target_layer_ids")
    if spec.num_kv_heads and spec.num_heads and spec.num_kv_heads > spec.num_heads:
        problems.append("num_kv_heads exceeds num_heads")
    return problems
