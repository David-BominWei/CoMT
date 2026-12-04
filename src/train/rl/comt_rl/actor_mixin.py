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
        self._comt_save_dir = os.environ.get("COMT_AUX_SAVE_DIR", "")
        self._comt_updates = 0
        latest = os.path.join(self._comt_save_dir, "heads_latest.pt") if self._comt_save_dir else ""
        if latest and os.path.exists(latest):   # resume after a crash
            sd = torch.load(latest, map_location="cpu")
            self.comt_aux.heads.load_state_dict(sd["heads"])
            self._comt_updates = int(sd.get("updates", 0))
        return self.comt_aux

    def _comt_total_grad_norm(self):
        """[v2.21] total gradient norm over the (sharded) parameters without clipping: the optimizer's own collective with max_norm=inf."""
        inf = float("inf")
        if isinstance(self.actor_module, FSDP):
            return self.actor_module.clip_grad_norm_(max_norm=inf)
        if isinstance(self.actor_module, FSDPModule):
            return fsdp2_clip_grad_norm_(self.actor_module.parameters(), max_norm=inf)
        return torch.nn.utils.clip_grad_norm_(self.actor_module.parameters(), max_norm=inf)
