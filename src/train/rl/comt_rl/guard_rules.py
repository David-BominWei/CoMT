"""The span guard's rules without vLLM: token tables, the loop test, and the per-position constraints of a response.

span_guard.CoMTSpanGuard changes the sampling distribution during RL rollouts: some tokens are forced, a SAM span
closes only on <|sam_end|> or <|sam_empty|>, and outside a span some tokens are banned (pads, closers, vision tokens,
new spans past the span cap, <point> past its budget, EOS right after a span closes). The actor scores the sampled
tokens with the same model, so without these rules its log probabilities belong to the unconstrained distribution and
the importance ratio compares the wrong probabilities. `constraints` replays the guard on a sampled response and
returns, per position, what the guard allowed; the actor applies it to its logits (comt.guard_renorm).

Rollout mode only (COMT_GUARD_RL=1): the soft bans and the no-repeat n-gram blocker of the evaluation mode are not
replayed. The multi-image nudge (COMT_MI_NUDGE_P > 0) adds a random logit bias that cannot be replayed, so GuardRules
refuses to run with it.
"""
import os

N_GDINO = int(os.environ.get("COMT_N_GDINO_PADS", "16"))


def _tid(tok, t):
    v = tok.convert_tokens_to_ids(t)
    return None if v is None or (tok.unk_token_id is not None and v == tok.unk_token_id) else v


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
            raise ValueError(f"guard: channel {name} is missing tokens in this tokenizer")
    return ch


class GuardRules:
    """The rollout-mode guard as a function of the sampled response (same settings as CoMTSpanGuard)."""

    def __init__(self, tok):
        self.ch = channel_table(tok)
        self.point, self.point_end = _tid(tok, "<point>"), _tid(tok, "<point_end>")
        banned_hard = [i for i in (_tid(tok, t) for t in ("<|vision_start|>", "<|vision_end|>", "<|vision_pad|>", "<|image_pad|>",
                                                          "<|video_pad|>")) if i is not None]
        self.eos = [i for i in (_tid(tok, "<|im_end|>"), _tid(tok, "<|endoftext|>")) if i is not None]
        self.stop_id = _tid(tok, "<|endoftext|>")
        self.max_spans = int(os.environ.get("COMT_MAX_SPANS", "32"))
        self.point_budget = int(os.environ.get("COMT_POINT_BUDGET", "24"))
        if os.environ.get("COMT_GUARD_RL", "0") != "1":
            raise RuntimeError("guard_renorm replays the rollout-mode guard; set COMT_GUARD_RL=1")
        if float(os.environ.get("COMT_MI_NUDGE_P", "0") or 0) > 0:
            raise RuntimeError("guard_renorm cannot replay the random multi-image nudge; set COMT_MI_NUDGE_P=0 "
                               "or comt.guard_renorm=false")
        self.loop_stop = os.environ.get("COMT_LOOP_STOP", "1") == "1"
        mode = os.environ.get("COMT_SAM_EMPTY_MODE", "choice")
        self.empty_choice = mode == "choice"            # "never" and "threshold:P" decide end vs empty deterministically
        self.start2c = {c["start"]: n for n, c in self.ch.items()}
        interior = {t for c in self.ch.values() for t in c["seq"]}
        closers = {c["end"] for c in self.ch.values()} | {c["empty"] for c in self.ch.values() if c["empty"] is not None}
        self.outside_ban = sorted(interior | closers | ({self.point_end} if self.point_end is not None else set()) | set(banned_hard))
        self.starts = sorted(self.start2c)

    def _decisions(self, resp):
        """Yields (position, only, ids) for every position: only=True -> the guard allowed just `ids`;
        only=False -> it banned `ids` (a tuple of flags (span cap, point budget, just closed) over the fixed ban list)."""
        st = {"open": None, "pos": 0, "spans": 0, "points": 0, "just_closed": False, "stopped": False}
        n = len(resp)
        for i in range(n):
            if i > 0:                                   # the guard's state update for the previous token
                t = resp[i - 1]
                st["just_closed"] = False
                if st["open"] is None:
                    if t in self.start2c:
                        st["open"], st["pos"] = self.start2c[t], 0
                        st["spans"] += 1
                    elif t == self.point:
                        st["points"] += 1
                else:
                    c = self.ch[st["open"]]
                    if t == c["end"] or (c["empty"] is not None and t == c["empty"]):
                        st["open"], st["just_closed"] = None, True
                    else:
                        st["pos"] += 1
            if st["stopped"]:
                yield i, True, (self.stop_id,)
                continue
            if st["open"] is not None:
                c = self.ch[st["open"]]
                if st["pos"] < len(c["seq"]):
                    yield i, True, (c["seq"][st["pos"]],)
                elif c["empty"] is None:
                    yield i, True, (c["end"],)
                elif self.empty_choice:
                    yield i, True, (c["end"], c["empty"])
                else:
                    yield i, True, (resp[i],)
                continue
            if self.point is not None and i > 0 and resp[i - 1] == self.point:
                yield i, True, (self.point_end,)
                continue
            # a loop stop ends the response, so it can only be the last token (earlier tests were all negative)
            if (self.loop_stop and i == n - 1 and resp[i] == self.stop_id and i >= 96 and i % 16 == 0
                    and _is_loop(resp[:i])):
                st["stopped"] = True
                yield i, True, (self.stop_id,)
                continue
            yield i, False, (st["spans"] >= self.max_spans, self.point is not None and st["points"] >= self.point_budget,
                             st["just_closed"])

    def banned_ids(self, flags):
        cap, budget, closed = flags
        return list(self.outside_ban) + (self.starts if cap else []) + ([self.point] if budget else []) + (self.eos if closed else [])

    def constraints(self, resp):
        """resp: the sampled response ids (list). -> (allowed, banned): {position: [ids]} where the guard allowed only
        these tokens, and {position: [ids]} where it banned these."""
        allowed, banned = {}, {}
        for i, only, ids in self._decisions(resp):
            if only:
                allowed[i] = list(ids)
            else:
                banned[i] = self.banned_ids(ids)
        return allowed, banned

    # ---- tensors for the actor -------------------------------------------------------------------------------------
    def universe(self):
        """Every token id that any allowed or banned set can contain (a few dozen)."""
        if not hasattr(self, "_U"):
            u = set(self.outside_ban) | set(self.starts) | set(self.eos) | {self.stop_id}
            u |= {t for c in self.ch.values() for t in c["seq"] + [c["end"]] + ([c["empty"]] if c["empty"] is not None else [])}
            u |= {t for t in (self.point, self.point_end) if t is not None}
            self._U = sorted(u)
            self._uidx = {t: j for j, t in enumerate(self._U)}
            self._variants, self._vidx = [], {}
        return self._U

    def _variant(self, only, ids):
        key = (only, ids)
        v = self._vidx.get(key)
        if v is None:
            v = self._vidx[key] = len(self._variants)
            self._variants.append(key)
        return v

    def codes(self, resp):
        """One variant index per position (see variant_tables)."""
        self.universe()
        return [self._variant(only, ids) for _, only, ids in self._decisions(resp)]

    def variant_tables(self, device):
        """-> (member [n_variants, |U|] bool, only [n_variants] bool) for the variants seen so far."""
        import torch
        U = self.universe()
        member = torch.zeros(len(self._variants), len(U), dtype=torch.bool)
        only = torch.zeros(len(self._variants), dtype=torch.bool)
        for v, (o, ids) in enumerate(self._variants):
            only[v] = o
            for t in (ids if o else self.banned_ids(ids)):
                member[v, self._uidx[t]] = True
        return member.to(device), only.to(device)


# Banned-set rows whose banned mass is above 1 - EXACT_BELOW are rescored from the full logits row: 1 - P(B) cancels
# catastrophically there (in float32 the old closed form was off by 5 nats in log q and gave negative entropies once
# P(B) > ~0.9999). Below the threshold the closed form (float64 on float32 inputs) is accurate to ~1e-5.
EXACT_BELOW = 1e-2


def renorm(log_probs, entropy, rows, l_u, l_t, member, only, U=None, t_ids=None, full_logits=None):
    """Log probabilities and entropies under the guard (the distribution renormalised over what the guard allowed).

    log_probs [nnz] and entropy [nnz] (or None) of the unconstrained distribution, rows [n] the constrained positions,
    l_u [n, |U|] and l_t [n] the tempered logits of the universe tokens and of the sampled token there, member [n, |U|]
    and only [n] the guard's sets (only: the allowed set, else: the banned set). log p(u) = l_u - l_t + log p(t), so no
    full-vocabulary pass is needed for most rows; gradients flow through all inputs.
      allowed set A:  log q(t) = l_t - logsumexp_A l_u;          H = -sum_A q log q   (exact, from l_u alone)
      banned set B:   log q(t) = log p(t) - log(1 - P(B));       H = (H_raw + sum_B p log p) / (1 - P(B)) + log(1 - P(B))
    The banned closed form loses all precision when P(B) -> 1, so rows with 1 - P(B) < EXACT_BELOW are recomputed as
    log_softmax / entropy of the full tempered logits row with B masked out. That needs U [|U|] (vocabulary ids of the
    universe), t_ids [n] (the sampled ids) and full_logits(idx) -> [k, V] (tempered logits of rows[idx], differentiable).
    Without them such rows raise instead of returning wrong numbers.
    -> (log_probs, entropy) with the rows replaced (entropy None when not given).
    """
    import torch
    f64 = torch.float64
    NEG = -1e30                                   # finite mask value: exp() underflows to 0 and 0 * NEG stays 0 (no NaN grads)
    lp = log_probs[rows].to(f64)
    lu, lt = l_u.to(f64), l_t.to(f64)
    # allowed rows: renormalise over A using the logits alone (stable for any mass)
    lu_a = lu.masked_fill(~member, NEG)
    lse_a = torch.logsumexp(lu_a, -1)
    lq_a = lu_a - lse_a.unsqueeze(1)
    h_only = -(lq_a.exp() * lq_a).masked_fill(~member, 0.0).sum(-1)
    lp_only = lt - lse_a
    # banned rows: closed form in float64, only where 1 - P(B) is well conditioned
    logp_u = lu - lt.unsqueeze(1) + lp.unsqueeze(1)
    with torch.no_grad():
        mass_nograd = torch.exp(logp_u).masked_fill(~member, 0.0).sum(-1)
        bad = (~only) & (1.0 - mass_nograd < EXACT_BELOW)
        use_closed = (~only) & (~bad)
    keep = member & use_closed.unsqueeze(1)       # allowed and ill-conditioned rows contribute no mass (and no inf/NaN)
    logp_k = logp_u.masked_fill(~keep, NEG)
    p_b = logp_k.exp()
    mass_b = p_b.sum(-1)
    log_z_ban = torch.log1p(-mass_b)              # mass_b <= 1 - EXACT_BELOW here, 0 elsewhere
    lp_ban = lp - log_z_ban
    new_lp = torch.where(only, lp_only, lp_ban)
    new_h = None
    if entropy is not None:
        h = entropy[rows].to(f64)
        plogp = (p_b * logp_k).sum(-1)
        h_ban = (h + plogp) / torch.exp(log_z_ban) + log_z_ban
        new_h = torch.where(only, h_only, h_ban)
    if bool(bad.any()):
        if full_logits is None or U is None or t_ids is None:
            raise RuntimeError(f"guard_renorm: {int(bad.sum())} rows have banned mass > 1 - {EXACT_BELOW}; the closed form "
                               "is inaccurate there and no full-logits callback was given")
        idx = bad.nonzero(as_tuple=True)[0]
        z = full_logits(idx).to(f64)                                     # [k, V]
        ban = torch.zeros(z.shape, dtype=torch.bool, device=z.device)
        ban[:, U] = member[idx]
        zm = z.masked_fill(ban, NEG)
        lq = torch.log_softmax(zm, -1)
        ex_lp = lq.gather(1, t_ids[idx].long().unsqueeze(1)).squeeze(1)
        new_lp = new_lp.index_put((idx,), ex_lp)
        if new_h is not None:
            ex_h = -(lq.exp() * lq).masked_fill(ban, 0.0).sum(-1)
            new_h = new_h.index_put((idx,), ex_h)
    out_lp = log_probs.clone()
    out_lp[rows] = new_lp.to(out_lp.dtype)
    if entropy is None:
        return out_lp, None
    out_h = entropy.clone()
    out_h[rows] = new_h.to(out_h.dtype)
    return out_lp, out_h


def renorm_log_probs(log_probs, rows, l_u, l_t, member, only, **kw):
    return renorm(log_probs, None, rows, l_u, l_t, member, only, **kw)[0]
