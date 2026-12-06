"""Model code shared by SFT and RL: the added tokens and the grounding heads.

Pure PyTorch, with no dependency on a transformers version. The Qwen3-VL patches (rope index, forward shims)
stay in each trainer, because SFT and RL pin different transformers versions.
"""
from .heads import CoMTHeads, load_heads
from .tokens import ADDED_TOKENS, channel_ids

__all__ = ["CoMTHeads", "load_heads", "ADDED_TOKENS", "channel_ids"]
