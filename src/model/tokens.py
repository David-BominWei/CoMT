"""The 27 tokens CoMT adds to the Qwen3-VL tokenizer, and the per-channel token-id table.

The order of ADDED_TOKENS is the order passed to the tokenizer in SFT (`add_tokens` in the v96 SFT config).
It decides the new token ids, so it must not change.
"""

N_SAM_PADS = 4
N_GDINO_PADS = 16
N_GDEPTH_PADS = 4

SAM_TOKENS = ["<|sam_start|>", "<|sam_end|>", "<|sam_pad|>", "<|sam_empty|>"]
GDINO_TOKENS = ["<|gdino_start|>", "<|gdino_end|>"] + [f"<|gdino_pad_{k}|>" for k in range(1, N_GDINO_PADS + 1)]
GDEPTH_TOKENS = ["<|gdepth_start|>", "<|gdepth_end|>", "<|gdepth_pad|>"]
POINT_TOKENS = ["<point>", "<point_end>"]

ADDED_TOKENS = SAM_TOKENS + GDINO_TOKENS + GDEPTH_TOKENS + POINT_TOKENS
assert len(ADDED_TOKENS) == 27


def token_id(tok, t):
    """Id of token t, or None when the tokenizer does not have it."""
    v = tok.convert_tokens_to_ids(t)
    return None if v is None or (tok.unk_token_id is not None and v == tok.unk_token_id) else v


def channel_ids(tok):
    """channel -> {start, end, seq (pad ids in order), empty (alternative closing id or None)}.

    Same table as the RL span guard and head losses. A sam or gdepth span is start + 4 pads + end.
    A gdino span is start + <|gdino_pad_1|> .. <|gdino_pad_16|> + end. A sam span may close with <|sam_empty|>.
    """
    ch = {
        "sam": {
            "start": token_id(tok, "<|sam_start|>"),
            "end": token_id(tok, "<|sam_end|>"),
            "seq": [token_id(tok, "<|sam_pad|>")] * N_SAM_PADS,
            "empty": token_id(tok, "<|sam_empty|>"),
        },
        "gdepth": {
            "start": token_id(tok, "<|gdepth_start|>"),
            "end": token_id(tok, "<|gdepth_end|>"),
            "seq": [token_id(tok, "<|gdepth_pad|>")] * N_GDEPTH_PADS,
            "empty": None,
        },
        "gdino": {
            "start": token_id(tok, "<|gdino_start|>"),
            "end": token_id(tok, "<|gdino_end|>"),
            "seq": [token_id(tok, f"<|gdino_pad_{k}|>") for k in range(1, N_GDINO_PADS + 1)],
            "empty": None,
        },
    }
    for c, d in ch.items():
        if d["start"] is None or d["end"] is None or any(q is None for q in d["seq"]):
            raise ValueError(f"channel {c} is missing tokens in this tokenizer")
    return ch
