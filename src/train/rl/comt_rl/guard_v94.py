"""CoMT span guard for the v94 token set (27 added tokens), as a vLLM V1 logits processor.

Channels and their forced interiors (the g16m SFT targets, comt_v86_g16m.json):
  sam     <|sam_start|>    -> 4 x <|sam_pad|>  -> <|sam_end|>        (an object was segmented)
                                               or <|sam_empty|>      (nothing matched: the empty token REPLACES the end token)
  gdino   <|gdino_start|>  -> <|gdino_pad_1|> ... <|gdino_pad_16|> in order -> <|gdino_end|>
  gdepth  <|gdepth_start|> -> 4 x <|gdepth_pad|>                -> <|gdepth_end|>
The end-or-empty decision of a SAM span is the policy's (both sides are CE-trained in the SFT: <|sam_end|> on object
spans, <|sam_empty|> on the 2,953 empty spans); COMT_SAM_EMPTY_MODE selects how the guard treats it:
  choice       both tokens keep their logits, everything else is banned (default; RL rollouts)
  never        <|sam_end|> forced (V92 behaviour; the apples-to-apples lite-eval setting)
  threshold:P  <|sam_empty|> iff its probability renormalised over {end, empty} exceeds P
(The first version of this guard asked pad-vs-empty right after <|sam_start|>, a position the SFT never trains, which is
why checkpoint-600 "chose" empty 97% of the time there.)
Outside a span every pad / end / <|sam_empty|> / <point_end> is banned; <point> is always followed by a forced <point_end>;
span cap COMT_MAX_SPANS (32, was 20); <point> budget 24; EOS banned right after a span closes; gated no-repeat n-gram and
repetition-loop stop as in guard.py. COMT_GUARD_RL=1 = rollout mode (no soft bans, no repetition blocker, loop stop on).
Pads, <|gdino_end|>, <|gdepth_end|> and <point_end> are forced, so the RL actor must exclude them from the policy-gradient
loss (ray_trainer._comt_forced_ids); every <|X_start|> and, in choice mode, <|sam_end|> / <|sam_empty|> stay in the loss.
Usage: logits_processors=["comt_rl.guard_v94:CoMTSpanGuardV94"] (comt_rl installed with src/train/rl).
2026-10-23 (vectorised): the per-request step used ~30 scalar GPU writes (one CUDA launch each) plus a set union per
token, which made 12k-token rollouts CPU-bound (GPU idle, NCCL watchdog abort of the other ranks). The bans are now
one indexed write from a per-device cached index tensor, `only()` is a fill_ plus one write, and the end-vs-empty
choice keeps both logits without a host sync. Same logits as before (checked against the scalar version).
"""
import os
import random
import re

import torch
from vllm.v1.sample.logits_processor import AdapterLogitsProcessor

from comt_rl.guard import _is_loop

NEG = -float("inf")
N_GDINO = int(os.environ.get("COMT_N_GDINO_PADS", "16"))
# 2026-10-30 multi-image nudge (rollout only, off unless COMT_MI_NUDGE_P > 0): when the text names a later image ("Image 2",
# "second picture") and fewer gdino blocks than that ordinal have been emitted, add COMT_MI_NUDGE_BIAS to the gdino start
# logit for the next COMT_MI_NUDGE_WIN tokens, on a random COMT_MI_NUDGE_P fraction of requests. The start token stays in the
# policy-gradient loss (not a forced token), so a positive advantage raises its own probability: RL with a hint.
MI_CUE_RE = re.compile(r"(?:(?:image|picture|photo|frame|img)\s*#?\s*([2-4])\b)|(?:(second|third|fourth|right)\s+(?:image|picture|photo|frame))", re.I)
MI_ORD = {"second": 2, "third": 3, "fourth": 4, "right": 2}
SAM_EMPTY_MODE = os.environ.get("COMT_SAM_EMPTY_MODE", "choice")


def _tid(tok, t):
    v = tok.convert_tokens_to_ids(t)
    return None if v is None or (tok.unk_token_id is not None and v == tok.unk_token_id) else v


def channel_table(tok):
    """name -> {start, end, seq (forced interior ids in order), empty (alternative closing token or None)}"""
    ch = {}
    if _tid(tok, "<|sam_start|>") is not None:
        ch["sam"] = {"start": _tid(tok, "<|sam_start|>"), "end": _tid(tok, "<|sam_end|>"), "seq": [_tid(tok, "<|sam_pad|>")] * 4,
                     "empty": _tid(tok, "<|sam_empty|>")}
    if _tid(tok, "<|gdino_start|>") is not None:
        pads = [_tid(tok, f"<|gdino_pad_{k}|>") for k in range(1, N_GDINO + 1)]
        if any(p is None for p in pads):                      # single-pad legacy layout
            pads = [_tid(tok, "<|gdino_pad|>")] * 4
        ch["gdino"] = {"start": _tid(tok, "<|gdino_start|>"), "end": _tid(tok, "<|gdino_end|>"), "seq": pads, "empty": None}
    if _tid(tok, "<|gdepth_start|>") is not None:
        ch["gdepth"] = {"start": _tid(tok, "<|gdepth_start|>"), "end": _tid(tok, "<|gdepth_end|>"), "seq": [_tid(tok, "<|gdepth_pad|>")] * 4, "empty": None}
    for name, c in ch.items():
        if c["end"] is None or any(p is None for p in c["seq"]):
            raise ValueError(f"guard_v94: channel {name} is missing tokens in this tokenizer")
    return ch


class CoMTSpanGuardV94(AdapterLogitsProcessor):
    def __init__(self, vllm_config, device, is_pin_memory):
        super().__init__(vllm_config, device, is_pin_memory)
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(vllm_config.model_config.tokenizer, trust_remote_code=True)
        self.ch = channel_table(tok)
        self.point, self.point_end = _tid(tok, "<point>"), _tid(tok, "<point_end>")
        self.banned_hard = [i for i in (_tid(tok, t) for t in ("<|vision_start|>", "<|vision_end|>", "<|vision_pad|>", "<|image_pad|>", "<|video_pad|>")) if i is not None]
        self.banned_soft = [i for i in (_tid(tok, t) for t in ("<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>",
                                                                "<|depth_start|>", "<|depth_pad|>", "<|depth_end|>", "<|visual_token|>", "<point_pad>",
                                                                "<|dino_start|>", "<|dino_pad|>", "<|dino_end|>")) if i is not None]
        self.eos = [i for i in (_tid(tok, "<|im_end|>"), _tid(tok, "<|endoftext|>")) if i is not None]
        self.stop_id = _tid(tok, "<|endoftext|>")
        self.max_spans = int(os.environ.get("COMT_MAX_SPANS", "32"))   # 2026-10-23: 20 -> 32 (user)
        self.point_budget = int(os.environ.get("COMT_POINT_BUDGET", "24"))
        self.norepeat_n = int(os.environ.get("COMT_NOREPEAT_NGRAM", "4"))
        self.rl_mode = os.environ.get("COMT_GUARD_RL", "0") == "1"
        self.loop_stop = self.rl_mode and os.environ.get("COMT_LOOP_STOP", "1") == "1"
        self.empty_mode = SAM_EMPTY_MODE
        self.empty_thr = float(SAM_EMPTY_MODE.split(":")[1]) if SAM_EMPTY_MODE.startswith("threshold:") else None
        self.start2c = {c["start"]: n for n, c in self.ch.items()}
        self.interior = {t for c in self.ch.values() for t in c["seq"]}
        self.closers = {c["end"] for c in self.ch.values()} | {c["empty"] for c in self.ch.values() if c["empty"] is not None}
        self.special = set(self.start2c) | self.closers | self.interior | {t for t in (self.point, self.point_end) if t is not None}
        self.outside_ban = sorted(self.interior | self.closers | ({self.point_end} if self.point_end is not None else set())
                                  | set(self.banned_hard) | (set() if self.rl_mode else set(self.banned_soft)))
        self._dev = {}   # device -> cached index tensors (one indexed write instead of ~30 scalar writes per step)
        self.tok = tok
        self.mi_nudge_p = float(os.environ.get("COMT_MI_NUDGE_P", "0"))
        self.mi_nudge_bias = float(os.environ.get("COMT_MI_NUDGE_BIAS", "6"))
        self.mi_nudge_win = int(os.environ.get("COMT_MI_NUDGE_WIN", "24"))
        self.gdino_start = self.ch["gdino"]["start"] if "gdino" in self.ch else None
        self._rng = random.Random(int(os.environ["COMT_MI_NUDGE_SEED"])) if os.environ.get("COMT_MI_NUDGE_SEED") else random.Random()

    def is_argmax_invariant(self):
        return False

    def new_req_logits_processor(self, params):
        st = {"seen": 0, "open": None, "pos": 0, "spans": 0, "points": 0, "just_closed": False, "stopped": False,
              "nudge": self.mi_nudge_p > 0 and self.gdino_start is not None and self._rng.random() < self.mi_nudge_p,
              "gdino_n": 0, "nudge_left": 0, "cue_at": -100}

        def idx(logits):
            d = self._dev.get(logits.device)
            if d is None:
                mk = lambda xs: torch.tensor(sorted(xs), device=logits.device, dtype=torch.long)
                d = {"outside": mk(self.outside_ban), "starts": mk(self.start2c), "eos": mk(self.eos)}
                self._dev[logits.device] = d
            return d

        def fn(out_ids, logits):
            for t in out_ids[st["seen"]:]:
                st["just_closed"] = False
                if st["open"] is None:
                    if t in self.start2c:
                        st["open"], st["pos"] = self.start2c[t], 0
                        st["spans"] += 1
                        if t == self.gdino_start:
                            st["gdino_n"] += 1
                            st["nudge_left"] = 0
                    elif t == self.point:
                        st["points"] += 1
                else:
                    c = self.ch[st["open"]]
                    if t == c["end"] or (c["empty"] is not None and t == c["empty"]):
                        st["open"], st["just_closed"] = None, True
                    else:
                        st["pos"] += 1
            st["seen"] = len(out_ids)
            last = out_ids[-1] if out_ids else -1

            def only(t):
                logits.fill_(NEG)
                logits[t] = 0.0
                return logits

            if st["stopped"]:
                return only(self.stop_id)
            if st["open"] is not None:
                c = self.ch[st["open"]]
                if st["pos"] < len(c["seq"]):
                    return only(c["seq"][st["pos"]])
                if c["empty"] is None or self.empty_mode == "never":
                    return only(c["end"])
                pair = [c["end"], c["empty"]]
                if self.empty_thr is not None:
                    le, lm = logits[pair].tolist()
                    pe = torch.sigmoid(torch.tensor(lm - le)).item()
                    return only(c["empty"] if pe > self.empty_thr else c["end"])
                keep = logits[pair].clone()
                logits.fill_(NEG)
                logits[pair] = keep
                return logits
            if self.point is not None and last == self.point:
                return only(self.point_end)
            if self.loop_stop and len(out_ids) >= 96 and len(out_ids) % 16 == 0 and _is_loop(out_ids):
                st["stopped"] = True
                return only(self.stop_id)
            d = idx(logits)
            logits[d["outside"]] = NEG
            if st["spans"] >= self.max_spans:
                logits[d["starts"]] = NEG
            if self.point is not None and st["points"] >= self.point_budget:
                logits[self.point] = NEG
            if st["just_closed"]:
                logits[d["eos"]] = NEG
            if st["nudge"] and st["spans"] < self.max_spans:
                if st["nudge_left"] > 0:
                    logits[self.gdino_start] += self.mi_nudge_bias
                    st["nudge_left"] -= 1
                elif len(out_ids) - st["cue_at"] >= 6:
                    m = MI_CUE_RE.search(self.tok.decode(out_ids[-10:], skip_special_tokens=False)) if out_ids else None
                    if m:
                        k = int(m.group(1)) if m.group(1) else MI_ORD[m.group(2).lower()]
                        st["cue_at"] = len(out_ids)
                        if st["gdino_n"] < k:
                            st["nudge_left"] = self.mi_nudge_win - 1
                            logits[self.gdino_start] += self.mi_nudge_bias
            n = self.norepeat_n
            if self.rl_mode or n < 2 or len(out_ids) < n:
                return logits
            recent = out_ids[-16:]
            degen = len(recent) >= 12 and max(recent.count(t) for t in set(recent)) >= 6
            if st["spans"] >= self.max_spans or degen:
                prev = tuple(out_ids[-(n - 1):])
                for i in range(len(out_ids) - (n - 1)):
                    if tuple(out_ids[i:i + n - 1]) == prev:
                        nxt = out_ids[i + n - 1]
                        if nxt not in self.special:
                            logits[nxt] = NEG
            return logits

        return fn
