"""CoMT additions to the FSDP actor (verl.workers.actor.dp_actor.DataParallelPPOActor inherits CoMTActorMixin).

Moved out of DataParallelPPOActor unchanged, except that comt_rl is imported as an installed package instead of through a
sys.path insert. The inline CoMT hooks in update_policy / compute_log_prob stay in dp_actor.py and are inactive unless
COMT_AUX=1.
"""
import os

import torch
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

from verl.utils.fsdp_utils import FSDPModule, fsdp2_clip_grad_norm_


class CoMTActorMixin:
    def _comt_norm_module(self):
        if getattr(self, "_comt_norm", None) is None:
            self._comt_norm = next(m for n, m in self.actor_module.named_modules() if n.endswith("language_model.norm"))
        return self._comt_norm

    def _comt_aux_init(self):
        """[CoMT] run B: grounding-head losses on the sampled spans (comt_rl.actor_aux), enabled by COMT_AUX=1."""
        if getattr(self, "_comt_aux_ready", False):
            return self.comt_aux
        self._comt_aux_ready, self.comt_aux = True, None
        if os.environ.get("COMT_AUX", "0") != "1":
            return None
        assert self.use_remove_padding and not self.use_ulysses_sp, "CoMT aux losses need rmpad without SP"
        from transformers import AutoTokenizer
        from comt_rl.actor_aux import CoMTAux
        tok = AutoTokenizer.from_pretrained(os.environ["COMT_AUX_TOKENIZER"])
        self.comt_aux = CoMTAux(tok, device=f"cuda:{torch.cuda.current_device()}",
                                coef=float(os.environ.get("COMT_AUX_COEF", "0.1")),
                                use_sam=os.environ.get("COMT_AUX_SAM", "1") == "1",
                                head_lr=float(os.environ.get("COMT_AUX_HEAD_LR", "1e-5")))
        self._comt_updates = 0
        return self.comt_aux

    # The heads, their optimizer state and the update count are saved in the policy's checkpoint
    # (global_step_N/actor/comt_heads.pt) and restored from it, so a resumed run continues policy and heads from the same
    # step. The heads are replicated: rank 0 writes, every rank reads.
    HEADS_FILE = "comt_heads.pt"

    def comt_save_heads(self, ckpt_dir, global_step):
        aux = self._comt_aux_init()
        if aux is None:
            return
        if torch.distributed.get_rank() == 0:
            sd = {"heads": aux.state_dict_heads(), "opt": aux.opt.state_dict(), "updates": self._comt_updates,
                  "global_step": int(global_step)}
            os.makedirs(ckpt_dir, exist_ok=True)
            tmp = os.path.join(ckpt_dir, self.HEADS_FILE + ".tmp")
            torch.save(sd, tmp)
            os.replace(tmp, os.path.join(ckpt_dir, self.HEADS_FILE))
        torch.distributed.barrier()

    def comt_load_heads(self, ckpt_dir):
        aux = self._comt_aux_init()
        if aux is None:
            return
        path = os.path.join(ckpt_dir, self.HEADS_FILE)
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path}: the checkpoint has no CoMT heads, so the run cannot resume with matching heads")
        sd = torch.load(path, map_location="cpu")
        aux.heads.load_state_dict(sd["heads"])
        aux.opt.load_state_dict(sd["opt"])
        self._comt_updates = aux.updates = int(sd["updates"])

    # ---- comt.guard_renorm -----------------------------------------------------------------------------------------
    # The rollout guard samples from a constrained distribution (comt_rl.guard_rules). With comt.guard_renorm the actor
    # scores the sampled tokens under the same constraints, so old and new log probs (and the GSPO ratio) refer to the
    # distribution the tokens were actually drawn from. The entropy is that of the constrained distribution too.
    def _comt_guard_spec(self, micro_batch, indices, seqlen):
        """-> {rows, member, only, U} for the rmpad positions that predict response tokens, or None when off."""
        if not getattr(self, "_comt_guard_renorm", False):
            return None
        if getattr(self, "_comt_guard_rules", None) is None:
            from transformers import AutoTokenizer
            from comt_rl.guard_rules import GuardRules
            self._comt_guard_rules = GuardRules(AutoTokenizer.from_pretrained(os.environ["COMT_AUX_TOKENIZER"]))
            self._comt_codes_cache = {}
        rules = self._comt_guard_rules
        resp = micro_batch["responses"]
        bsz, R = resp.shape
        valid = micro_batch["attention_mask"][:, -R:].sum(-1).tolist()
        resp_cpu = resp.cpu()
        pos_map = torch.full((bsz * seqlen,), -1, dtype=torch.long)
        pos_map[indices.cpu()] = torch.arange(indices.numel())
        rows, var, labels = [], [], []
        if len(self._comt_codes_cache) > 4096:
            self._comt_codes_cache.clear()
        for b in range(bsz):
            ids = resp_cpu[b, : int(valid[b])].tolist()
            key = tuple(ids)
            codes = self._comt_codes_cache.get(key)
            if codes is None:
                codes = self._comt_codes_cache[key] = rules.codes(ids)
            base = b * seqlen + seqlen - R - 1          # the position whose logits predict response token 0
            rows.append(pos_map[base: base + len(codes)])
            var.append(torch.tensor(codes, dtype=torch.long))
            labels.append(torch.tensor(ids, dtype=torch.long))
        rows, var, labels = torch.cat(rows), torch.cat(var), torch.cat(labels)
        keep = rows >= 0
        rows, var, labels = rows[keep], var[keep], labels[keep]
        member_t, only_t = rules.variant_tables("cpu")
        U = torch.tensor(rules.universe(), dtype=torch.long)
        member, only = member_t[var], only_t[var]
        # the sampled token must be one the guard allowed; anything else means the replay does not match the rollout
        j = torch.searchsorted(U, labels).clamp(max=len(U) - 1)
        in_u = U[j] == labels
        hit = in_u & member[torch.arange(len(j)), j]
        bad = (only & ~hit) | (~only & hit)
        if bool(bad.any()):
            raise RuntimeError(f"guard_renorm: {int(bad.sum())} sampled tokens violate the replayed guard rules "
                               "(rollout guard settings differ from the actor's environment?)")
        dev = indices.device
        return {"rows": rows.to(dev), "member": member.to(dev), "only": only.to(dev), "U": U.to(dev)}

    def _comt_total_grad_norm(self):
        """total gradient norm over the (sharded) parameters without clipping: the optimizer's own collective with max_norm=inf."""
        inf = float("inf")
        if isinstance(self.actor_module, FSDP):
            return self.actor_module.clip_grad_norm_(max_norm=inf)
        if isinstance(self.actor_module, FSDPModule):
            return fsdp2_clip_grad_norm_(self.actor_module.parameters(), max_norm=inf)
        return torch.nn.utils.clip_grad_norm_(self.actor_module.parameters(), max_norm=inf)
