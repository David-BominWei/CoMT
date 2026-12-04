"""CoMT grounding-span guard as a vLLM V1 logits processor (standalone port of the release's _SamPadV1LP).

Rules (CoMT-v80 inference spec, span cap raised to 20):
  * inside an open span <|X_start|>: only <|X_pad|> until 4 pads, then only <|X_end|>   (X in sam/dino/gdino/gdepth)
  * no open span: ban every pad and end token ("ban_free_span_tokens"); also ban legacy tokens v80 never emits
    (<|depth_*|>, <|visual_token|>, <point_pad>)
  * span cap: after COMT_MAX_SPANS (default 20) spans have opened, ban every <|X_start|>
  * <point> is always followed by a forced <point_end>; total <point> budget 24
  * EOS/<|im_end|> banned for the one step right after a span closes
  * gated no-repeat 4-gram (only in the degenerate regime: cap reached or one token >=6x in the last 16; off when COMT_GUARD_RL=1),
    never banning grounding special tokens
Forced tokens (pads, ends, <point_end>) were CE-masked in CoMT training; the RL actor must also exclude them
from the policy-gradient loss (see comt_rl.tokens.forced_token_mask).

Token ids are read from the served model's tokenizer inside the engine process, so the class can be passed
to vLLM by reference (e.g. logits_processors=["comt_rl.guard:CoMTSpanGuard"]).
"""
import os

import torch
from vllm.v1.sample.logits_processor import AdapterLogitsProcessor

CHANNELS = ("sam", "dino", "gdino", "gdepth")
N_PADS = 4
NEG = -float("inf")


def _is_loop(ids, min_p=8, max_p=128, min_len=96):
    """True if the tail of ids is one block of period p (8..128) repeated back to back, covering >= min_len tokens."""
    n = len(ids)
    for p in range(min_p, min(max_p, n // 2) + 1):
        reps = max(2, -(-min_len // p))
        if reps * p > n:
            break
        block = ids[n - p:]
        if all(ids[n - (r + 1) * p: n - r * p] == block for r in range(1, reps)):
            return True
    return False


def span_token_ids(tokenizer):
    tid = lambda t: tokenizer.convert_tokens_to_ids(t)
    ids = {c: {k: tid(f"<|{c}_{k}|>") for k in ("start", "pad", "end")} for c in CHANNELS}
    extra = {"point": tid("<point>"), "point_end": tid("<point_end>"),
             # vision placeholders: always banned (a sampled <|image_pad|> crashes the trainer's image-token count)
             "banned_hard": [tid(t) for t in ("<|vision_start|>", "<|vision_end|>", "<|vision_pad|>", "<|image_pad|>", "<|video_pad|>")],
             # legacy CoMT tokens and chat tool-call tokens: banned at evaluation only. In RL rollouts (COMT_GUARD_RL=1) they
             # are left to the policy and penalized by the reward: a token that is banned while sampling never receives a
             # policy-gradient push-down, so its probability drifts up unseen (DAPO run: <tool_call> reached p~1.0).
             "banned_soft": [tid(t) for t in ("<|depth_start|>", "<|depth_pad|>", "<|depth_end|>", "<|visual_token|>", "<point_pad>",
                                             "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>")],
             "eos": [tid("<|im_end|>"), tid("<|endoftext|>")]}
    return ids, extra


class CoMTSpanGuard(AdapterLogitsProcessor):
    def __init__(self, vllm_config, device, is_pin_memory):
        super().__init__(vllm_config, device, is_pin_memory)
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(vllm_config.model_config.tokenizer, trust_remote_code=True)
        self.ids, self.extra = span_token_ids(tok)
        self.max_spans = int(os.environ.get("COMT_MAX_SPANS", "20"))
        self.point_budget = int(os.environ.get("COMT_POINT_BUDGET", "24"))
        self.norepeat_n = int(os.environ.get("COMT_NOREPEAT_NGRAM", "4"))
        # RL rollouts: no soft bans, no repetition blocker (sampling must match the policy the trainer optimizes)
        self.rl_mode = os.environ.get("COMT_GUARD_RL", "0") == "1"
        # RL rollouts: stop a response that has entered an exact repetition loop (a block of 8-128 tokens repeated back to
        # back over >= 96 tokens) by forcing <|endoftext|>. Every token before it is an on-policy sample; the forced stop token
        # is excluded from the PG loss and the response is scored like one that hit the length cap (comt_rl reward).
        self.loop_stop = self.rl_mode and os.environ.get("COMT_LOOP_STOP", "1") == "1"
        self.stop_id = tok.convert_tokens_to_ids("<|endoftext|>")
        self.start2c = {v["start"]: c for c, v in self.ids.items()}
        self.end_ids = {v["end"] for v in self.ids.values()}
        self.pad_ids = {v["pad"] for v in self.ids.values()}
        self.special = set(self.start2c) | self.end_ids | self.pad_ids | {self.extra["point"], self.extra["point_end"]}

    def is_argmax_invariant(self):
        return False

    def new_req_logits_processor(self, params):
        st = {"seen": 0, "open": None, "pads": 0, "spans": 0, "points": 0, "just_closed": False}
        ids, ex = self.ids, self.extra

        def fn(out_ids, logits):
            # incremental state update over newly generated tokens
            for t in out_ids[st["seen"]:]:
                st["just_closed"] = False
                if t in self.start2c and st["open"] is None:
                    st["open"], st["pads"] = self.start2c[t], 0
                    st["spans"] += 1
                elif st["open"] is not None and t == ids[st["open"]]["pad"]:
                    st["pads"] += 1
                elif st["open"] is not None and t == ids[st["open"]]["end"]:
                    st["open"], st["just_closed"] = None, True
                elif t == ex["point"]:
                    st["points"] += 1
            st["seen"] = len(out_ids)
            last = out_ids[-1] if out_ids else -1

            def only(tok):
                logits[:] = NEG
                logits[tok] = 0.0
                return logits

            if st.get("stopped"):
                return only(self.stop_id)
            if st["open"] is not None:                       # inside a span: forced pads then end
                c = ids[st["open"]]
                return only(c["pad"] if st["pads"] < N_PADS else c["end"])
            if last == ex["point"]:                          # <point> -> forced <point_end>
                return only(ex["point_end"])
            if self.loop_stop and len(out_ids) >= 96 and len(out_ids) % 16 == 0 and _is_loop(out_ids):
                st["stopped"] = True                         # repetition loop: forced stop (never inside a span)
                return only(self.stop_id)
            for t in self.pad_ids | self.end_ids | {ex["point_end"]} | set(ex["banned_hard"]) | (set() if self.rl_mode else set(ex["banned_soft"])):
                logits[t] = NEG                              # no free-floating span internals
            if st["spans"] >= self.max_spans:
                for t in self.start2c:
                    logits[t] = NEG
            if st["points"] >= self.point_budget:
                logits[ex["point"]] = NEG
            if st["just_closed"]:
                for t in ex["eos"]:
                    logits[t] = NEG
            recent = out_ids[-16:]
            degen = len(recent) >= 12 and max(recent.count(t) for t in set(recent)) >= 6
            n = self.norepeat_n
            if n >= 2 and not self.rl_mode and (st["spans"] >= self.max_spans or degen) and len(out_ids) >= n:
                prev = tuple(out_ids[-(n - 1):])
                for i in range(len(out_ids) - (n - 1)):
                    if tuple(out_ids[i:i + n - 1]) == prev:
                        nxt = out_ids[i + n - 1]
                        if nxt not in self.special:
                            logits[nxt] = NEG
            return logits

        return fn
