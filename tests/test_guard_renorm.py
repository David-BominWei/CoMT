"""CPU-only checks of comt.guard_renorm: python -m unittest discover -s tests -p test_guard_renorm.py (needs torch).

1. comt_rl.guard_rules replays the rollout guard (comt_rl.span_guard, run here with vLLM and the tokenizer stubbed) exactly.
2. renorm equals log_softmax / entropy over the guard-masked logits, gradients included.
3. GuardRules refuses the random multi-image nudge, which it cannot replay.
"""
import os
import random
import sys
import types
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/train/rl"))
os.environ.update(COMT_GUARD_RL="1", COMT_SAM_EMPTY_MODE="choice", COMT_MAX_SPANS="5", COMT_POINT_BUDGET="3",
                  COMT_MI_NUDGE_P="0")

NAMES = ["<|sam_start|>", "<|sam_end|>", "<|sam_pad|>", "<|sam_empty|>", "<|gdino_start|>", "<|gdino_end|>",
         *[f"<|gdino_pad_{k}|>" for k in range(1, 17)], "<|gdepth_start|>", "<|gdepth_end|>", "<|gdepth_pad|>",
         "<point>", "<point_end>", "<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|im_end|>", "<|endoftext|>"]
V = 80
VOCAB = {n: i for i, n in enumerate(NAMES)}


class Tok:
    unk_token_id = V + 1

    def convert_tokens_to_ids(self, t):
        return VOCAB.get(t, self.unk_token_id)

    def decode(self, ids, **kw):
        return ""


def load_guard():
    stub = types.ModuleType("vllm.v1.sample.logits_processor")
    stub.AdapterLogitsProcessor = type("AdapterLogitsProcessor", (), {"__init__": lambda self, *a, **k: None})
    for name in ("vllm", "vllm.v1", "vllm.v1.sample"):
        sys.modules.setdefault(name, types.ModuleType(name))
    sys.modules["vllm.v1.sample.logits_processor"] = stub
    import transformers
    transformers.AutoTokenizer.from_pretrained = staticmethod(lambda *a, **k: Tok())
    from comt_rl.span_guard import CoMTSpanGuard
    cfg = types.SimpleNamespace(model_config=types.SimpleNamespace(tokenizer="stub"))
    return CoMTSpanGuard(cfg, "cpu", False)


def sample(guard, rng, loopy):
    """A response drawn under the guard, biased toward special tokens; `loopy` repeats a block to hit the loop stop."""
    fn, out, allowed = guard.new_req_logits_processor(None), [], []
    for i in range(rng.randint(20, 260)):
        ok = (fn(out, torch.zeros(V)) > -float("inf")).nonzero().flatten().tolist()
        allowed.append(set(ok))
        if loopy and i >= 8 and out[i - 8] in ok:
            t = out[i - 8]
        else:
            special = [x for x in ok if x < len(NAMES)]
            t = rng.choice(special if special and rng.random() < 0.35 else ok)
        out.append(t)
        if t in (VOCAB["<|endoftext|>"], VOCAB["<|im_end|>"]):
            break
    return out, allowed


class GuardReplay(unittest.TestCase):
    def test_replay_matches_guard(self):
        from comt_rl.guard_rules import GuardRules
        guard, rules, rng = load_guard(), GuardRules(Tok()), random.Random(0)
        seen = {"loop_stop": 0, "span_cap": 0, "point_budget": 0, "sam_choice": 0}
        for trial in range(300):
            out, allowed_by_guard = sample(guard, rng, loopy=trial % 10 == 0)
            allowed, banned = rules.constraints(out)
            for i, got in enumerate(allowed_by_guard):
                want = set(allowed[i]) if i in allowed else set(range(V)) - set(banned[i])
                self.assertEqual(want, got, f"trial {trial} position {i}")
            seen["loop_stop"] += any(i >= 96 and a == [VOCAB["<|endoftext|>"]] for i, a in allowed.items())
            seen["span_cap"] += any(VOCAB["<|sam_start|>"] in b for b in banned.values())
            seen["point_budget"] += any(VOCAB["<point>"] in b for b in banned.values())
            seen["sam_choice"] += any(len(a) == 2 for a in allowed.values())
        self.assertTrue(all(seen.values()), seen)


class Renorm(unittest.TestCase):
    def test_matches_masked_log_softmax(self):
        from comt_rl.guard_rules import renorm
        torch.manual_seed(0)
        nnz, T = 50, 0.7
        U = torch.tensor(sorted(torch.randperm(V)[:20].tolist()))
        logits = (torch.randn(nnz, V) * 3).requires_grad_(True)
        rows = torch.tensor([3, 7, 8, 20, 21, 33, 40])
        only = torch.tensor([False, True, True, False, True, False, True])
        member = torch.zeros(len(rows), len(U), dtype=torch.bool)
        labels = torch.randint(0, V, (nnz,))
        for r in range(len(rows)):
            if only[r]:
                k = torch.randperm(len(U))[: 1 if r % 2 else 2]
                member[r, k] = True
                labels[rows[r]] = U[k[0]]
            else:
                member[r, torch.randperm(len(U))[:8]] = True
                free = [v for v in range(V) if v not in set(U[member[r]].tolist())]
                labels[rows[r]] = free[r]

        def entropy(z):
            p = torch.softmax(z, -1)
            return -(p * torch.log_softmax(z, -1)).nan_to_num(0.0).sum(-1)

        def ours(lg):
            z = lg / T
            lp = torch.log_softmax(z, -1).gather(1, labels[:, None]).squeeze(1)
            return renorm(lp, entropy(z), rows, z[rows][:, U], z[rows, labels[rows]], member, only)

        def brute(lg):
            z = (lg / T).clone()
            for r in range(len(rows)):
                m = torch.zeros(V, dtype=torch.bool)
                m[U[member[r]]] = True
                z[rows[r]] = z[rows[r]].masked_fill(~m if only[r] else m, -1e9)
            return torch.log_softmax(z, -1).gather(1, labels[:, None]).squeeze(1), entropy(z)

        (a, ha), (b, hb) = ours(logits), brute(logits)
        w, v = torch.randn(nnz), torch.randn(nnz)
        ga, = torch.autograd.grad((a * w + ha * v).sum(), logits)
        gb, = torch.autograd.grad((b * w + hb * v).sum(), logits)
        self.assertLess(float((a - b).abs().max()), 1e-4)
        self.assertLess(float((ha - hb).abs().max()), 1e-4)
        self.assertLess(float((ga - gb).abs().max()), 1e-4)

    def test_banned_mass_near_one(self):
        """Banned mass up to 1 - 1e-12: log q, entropy and gradients stay equal to the masked log_softmax (the closed
        form alone was off by ~5 nats and gave negative entropies here)."""
        from comt_rl.guard_rules import renorm
        torch.manual_seed(1)
        T = 1.0
        U = torch.arange(6)
        boosts = torch.tensor([0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0])
        nnz = len(boosts)
        base = torch.randn(nnz, V)
        base[:, U] += boosts[:, None]
        logits = base.requires_grad_(True)
        rows = torch.arange(nnz)
        only = torch.zeros(nnz, dtype=torch.bool)
        member = torch.ones(nnz, len(U), dtype=torch.bool)
        labels = torch.full((nnz,), len(U) + 3)

        def entropy(z):
            p = torch.softmax(z, -1)
            return -(p * torch.log_softmax(z, -1)).nan_to_num(0.0).sum(-1)

        def ours(lg):
            z = lg / T
            lp = torch.log_softmax(z, -1).gather(1, labels[:, None]).squeeze(1)
            return renorm(lp, entropy(z), rows, z[rows][:, U], z[rows, labels[rows]], member, only,
                          U=U, t_ids=labels[rows], full_logits=lambda idx: z[rows[idx]])

        def brute(lg):
            z = (lg / T).double().clone()
            z[:, U] = -1e30
            return torch.log_softmax(z, -1).gather(1, labels[:, None]).squeeze(1), entropy(z)

        (a, ha), (b, hb) = ours(logits), brute(logits)
        w, v = torch.randn(nnz), torch.randn(nnz)
        ga, = torch.autograd.grad((a * w + ha * v).sum(), logits)
        gb, = torch.autograd.grad((b.float() * w + hb.float() * v).sum(), logits)
        self.assertTrue(bool(torch.isfinite(ga).all()))
        self.assertLess(float((a - b.float()).abs().max()), 1e-4)
        self.assertLess(float((ha - hb.float()).abs().max()), 1e-4)
        self.assertLess(float((ga - gb).abs().max()), 1e-4)
        self.assertTrue(bool((ha >= 0).all()))

    def test_near_one_without_callback_raises(self):
        from comt_rl.guard_rules import renorm
        z = torch.randn(1, V)
        z[0, :6] += 30.0
        lp = torch.log_softmax(z, -1)[:, 9]
        with self.assertRaises(RuntimeError):
            renorm(lp, None, torch.tensor([0]), z[:, :6], z[:, 9], torch.ones(1, 6, dtype=torch.bool),
                   torch.tensor([False]))

    def test_nudge_refused(self):
        from comt_rl.guard_rules import GuardRules
        os.environ["COMT_MI_NUDGE_P"] = "0.3"
        try:
            with self.assertRaises(RuntimeError):
                GuardRules(Tok())
        finally:
            os.environ["COMT_MI_NUDGE_P"] = "0"


if __name__ == "__main__":
    unittest.main()
