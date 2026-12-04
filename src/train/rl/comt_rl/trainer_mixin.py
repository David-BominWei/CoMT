"""CoMT additions to the PPO trainer (verl.trainer.ppo.ray_trainer.RayPPOTrainer inherits CoMTTrainerMixin).

These methods were written inside RayPPOTrainer and moved here unchanged, except that comt_rl is now imported as an
installed package instead of through a sys.path insert. The trainer calls them every step. With the CoMT options off they
only log metrics or return {}, so they do not change the training of a plain Vero run (the Vero-I teacher was trained with
this same code).
"""
import os
from collections import defaultdict

import numpy as np
import torch


class CoMTTrainerMixin:
    def _comt_span_metrics(self, batch):
        """Per-step visual-token usage in the sampled responses (spans per response), so a collapse is visible live."""
        try:
            if not hasattr(self, "_comt_start_ids"):
                tid = self.tokenizer.convert_tokens_to_ids
                self._comt_start_ids = {c: tid(f"<|{c}_start|>") for c in ("sam", "gdino", "gdepth")}
                self._comt_start_ids["point"] = tid("<point>")
                if any(v is None or v == self.tokenizer.unk_token_id for v in self._comt_start_ids.values()):
                    self._comt_start_ids = {}
            if not self._comt_start_ids:
                return {}
            resp = batch.batch["responses"]
            mask = batch.batch["attention_mask"][:, -resp.shape[1]:].bool()
            n = max(1, resp.shape[0])
            out = {f"comt/spans_{c}_per_resp": float(((resp == i) & mask).sum().item() / n) for c, i in self._comt_start_ids.items()}
            out["comt/frac_resp_with_object"] = float((((resp == self._comt_start_ids["sam"]) & mask).any(-1)).float().mean().item())
            return out
        except Exception as exc:   # metrics only
            print(f"[comt_span_metrics] skipped: {exc}")
            return {}

    def _comt_reward_metrics(self, batch):
        """[CoMT] wandb monitor: the mean of every reward sub-term the judge / trainer wrote per sample (R_ground parts, junk
        inventory, presence, evidence counts, task parts) plus channel-presence fractions and the total reward."""
        try:
            nt = batch.non_tensor_batch
            keys = ["grounding_reward", "r_gdino", "r_depth", "r_local", "r_pen", "s_local", "g_gdino", "g_gdepth", "g_quality", "g_cov",
                    "n_junk", "n_contra", "n_dup", "n_ungrounded", "n_unsure", "n_extra_global", "n_pt_ok", "n_pt_wrong", "n_point",
                    "n_sam", "n_gdino", "n_gdepth", "n_grounded", "n_empty", "n_empty_ok", "n_empty_bad", "n_empty_unc",
                    "accuracy", "format", "overlong_reward", "truncated", "forced_stop", "n_forbidden", "length_budget",
                    "n_bound_gdino", "n_bound_gdepth", "n_unbound_global", "n_dup_pen", "n_empty_nophrase",   # v2.12
                    "n_zero_contra", "first_miss", "r_abs", "n_blind"]   # v2.13 / v2.14
            out = {}
            for k in keys:
                if k in nt:
                    try:
                        v = np.asarray([float(x) for x in nt[k]], dtype=np.float64)
                    except Exception:
                        continue
                    if v.size:
                        out[f"reward/{k}_mean"] = float(np.nanmean(v))
            for k, name in (("n_gdino", "has_gdino"), ("n_gdepth", "has_gdepth"), ("n_sam", "has_sam"), ("n_empty", "has_empty"),
                            ("n_junk", "has_junk"), ("n_grounded", "has_grounded")):
                if k in nt:
                    v = np.asarray([float(x) for x in nt[k]], dtype=np.float64)
                    out[f"reward/{name}_frac"] = float((v > 0).mean())
            if "n_img" in nt and "n_bound_gdino" in nt:   # v2.12 multi-image binding monitor (rows with >= 2 images)
                ni = np.asarray([float(x) for x in nt["n_img"]]); nb = np.asarray([float(x) for x in nt["n_bound_gdino"]])
                nu = np.asarray([float(x) for x in nt["n_unbound_global"]]) if "n_unbound_global" in nt else np.zeros_like(ni)
                mi = ni >= 2
                out["reward/mi_rows_frac"] = float(mi.mean())
                if mi.any():
                    out["reward/mi_full_bound_frac"] = float((nb[mi] >= ni[mi]).mean())
                    out["reward/mi_bound_gdino_mean"] = float(nb[mi].mean())
                    out["reward/mi_unbound_global_mean"] = float(nu[mi].mean())
            if "token_level_scores" in batch.batch:
                tot = batch.batch["token_level_scores"].sum(-1).float()
                out["reward/total_mean"] = float(tot.mean()); out["reward/total_std"] = float(tot.std())
                if "accuracy" in nt:
                    acc = np.asarray([float(x) for x in nt["accuracy"]]) >= 1.0
                    if acc.any(): out["reward/total_mean_correct"] = float(tot.numpy()[acc].mean())
                    if (~acc).any(): out["reward/total_mean_wrong"] = float(tot.numpy()[~acc].mean())
            return out
        except Exception as exc:
            print(f"[comt_reward_metrics] skipped: {exc}")
            return {}

    def _comt_log_panels(self):
        """[CoMT] wandb monitor: rank 0 of the actor renders a decode panel every COMT_VIZ_EVERY updates (actor_aux.render_panel:
        image, SAM3 instance mask, mask decoded from the span's pads, depth map decoded vs teacher, gdino field residual
        cosine) into $COMT_AUX_SAVE_DIR/viz; new panels are logged here as wandb images at the current step."""
        try:
            import os
            d = os.environ.get("COMT_AUX_SAVE_DIR", "")
            if not d or "wandb" not in list(self.config.trainer.logger):
                return
            vd = os.path.join(d, "viz")
            if not os.path.isdir(vd):
                return
            done = getattr(self, "_comt_panels_logged", set())
            new = sorted(f for f in os.listdir(vd) if f.endswith(".png") and f not in done)
            if not new:
                return
            import wandb
            if wandb.run is not None:
                for f in new[-2:]:
                    wandb.log({"comt/decode_panel": wandb.Image(os.path.join(vd, f), caption=f)}, step=self.global_steps)
            done.update(new); self._comt_panels_logged = done
        except Exception as exc:
            print(f"[comt_log_panels] skipped: {exc}")

    def _comt_quality_topup(self, batch):
        """[CoMT] reward v2.5 quality top-up: the judge paid the emission floors of the global blocks (lam*rho_min*g); here
        the decode-and-verify quality from the actor's old-log-prob pass (comt_q_gdino / comt_q_gdepth, NaN = no block or
        no target) adds lam*(1-rho_min)*g*kappa(q) at the response's last token. Every top-up needs a correct answer
        (the gdino PRESENCE floor, paid by the judge, does not); depth and local also need a natural-image domain. Returns metrics."""
        try:
            cg = self.config.reward_model.get("reward_kwargs", {}).get("comt_grounding", None)
            if cg is None or not cg.get("enable", False) or "comt_q_gdino" not in batch.batch:
                return {}
            nt = batch.non_tensor_batch
            if any(k not in nt for k in ("g_gdino", "g_gdepth", "s_local", "accuracy", "format", "ability")):
                return {}
            from comt_rl.grounding_v2 import LAM_D, LAM_G, LAM_L, MATH_LIKE_DOMAINS, Q_D, Q_G, RHO_MIN
            lam_g, lam_d, rho = float(cg.get("lam_g", LAM_G)), float(cg.get("lam_d", LAM_D)), float(cg.get("rho_min", RHO_MIN))
            lam_l = float(cg.get("lam_l", LAM_L))
            qg_lo, qg_hi = float(cg.get("q_g_lo", Q_G[0])), float(cg.get("q_g_hi", Q_G[1]))
            qd_lo, qd_hi = float(cg.get("q_d_lo", Q_D[0])), float(cg.get("q_d_hi", Q_D[1]))
            kappa = lambda q, lo, hi: ((q - lo) / max(hi - lo, 1e-6)).clamp(0.0, 1.0).nan_to_num(0.0)
            n = len(batch)
            qg, qd = batch.batch["comt_q_gdino"].float().cpu(), batch.batch["comt_q_gdepth"].float().cpu()
            flt = lambda key: torch.tensor([float(x) for x in nt[key]], dtype=torch.float32)
            gg, gd, sl = flt("g_gdino"), flt("g_gdepth"), flt("s_local")   # s_local is already 0 for wrong answers / math prompts
            ql = batch.batch["comt_q_local"].float().cpu() if "comt_q_local" in batch.batch else torch.full((n,), float("nan"))
            c = (flt("accuracy") >= 1.0).float()
            f = (flt("format") > 0).float()
            m = torch.tensor([str(a) not in MATH_LIKE_DOMAINS for a in nt["ability"]], dtype=torch.float32)
            fin = torch.tensor([not bool(t) for t in nt["truncated"]], dtype=torch.float32) if "truncated" in nt else torch.ones(n)
            top_g = lam_g * (1.0 - rho) * gg * kappa(qg, qg_lo, qg_hi) * c     # v2.11: the gdino reconstruction top-up needs a correct answer (user 05:05)
            top_d = lam_d * (1.0 - rho) * gd * kappa(qd, qd_lo, qd_hi) * c * m
            top_l = lam_l * (1.0 - rho) * sl * ql.nan_to_num(0.0).clamp(0.0, 1.0) * c * m   # kappa_loc already in [0,1]
            topup = f * fin * (top_g + top_d + top_l)
            # [v2.23, 2026-11-08] decoded-mask verdict (comt_rl.actor_aux): -comt.dec_junk_pen per span whose DECODED mask duplicated an
            # earlier decoded mask of the response or missed every SAM3 instance of its own phrase, any answer / format, cap dec_junk_cap.
            dec_out = {}
            if "comt_q_dec_n" in batch.batch:
                dd = batch.batch["comt_q_dec_dup"].float().cpu().nan_to_num(0.0); dm = batch.batch["comt_q_dec_miss"].float().cpu().nan_to_num(0.0)
                dn = batch.batch["comt_q_dec_n"].float().cpu().nan_to_num(0.0)
                comt_cfg = self.config.get("comt", {})
                dec_pen = float(comt_cfg.get("dec_junk_pen", 0.0) or 0.0); dec_cap = float(comt_cfg.get("dec_junk_cap", 10) or 10)
                pen = dec_pen * (dd + dm).clamp(max=dec_cap)
                topup = topup - pen
                dec_out = {"comt/dec_dup_mean": float(dd.mean()), "comt/dec_miss_mean": float(dm.mean()), "comt/dec_n_mean": float(dn.mean()),
                           "comt/dec_pen_mean": float(pen.mean()), "comt/dec_junk_frac": float(((dd + dm) / dn.clamp(min=1))[dn > 0].mean()) if bool((dn > 0).any()) else 0.0}
            resp_len = batch.batch["responses"].shape[1]
            last = (batch.batch["attention_mask"][:, -resp_len:].sum(-1) - 1).clamp(min=0).cpu()
            scores = batch.batch["token_level_scores"]
            scores[torch.arange(n), last] += topup.to(scores.dtype).to(scores.device)
            out = {"comt/topup_mean": float(topup.mean()), "comt/topup_gdino_mean": float((f * fin * top_g).mean()),
                   "comt/topup_depth_mean": float((f * fin * top_d).mean()), "comt/topup_local_mean": float((f * fin * top_l).mean())}
            out.update(dec_out)   # v2.23
            for name in ("local", "mask_iou", "dino_obj", "empty"):
                key = f"comt_q_{name}"
                if key in batch.batch:
                    q = batch.batch[key].float().cpu(); ok = torch.isfinite(q)
                    out[f"comt/q_{name}_n"] = float(ok.sum())
                    if ok.any():
                        out[f"comt/q_{name}_mean"] = float(q[ok].mean())
            for name, q, lo, hi in (("gdino", qg, qg_lo, qg_hi), ("gdepth", qd, qd_lo, qd_hi)):
                ok = torch.isfinite(q)
                out[f"comt/q_{name}_n"] = float(ok.sum())
                if ok.any():
                    out[f"comt/q_{name}_mean"] = float(q[ok].mean())
                    out[f"comt/q_{name}_full_frac"] = float((q[ok] >= hi).float().mean())
            return out
        except Exception as exc:   # never let the top-up kill a step
            print(f"[comt_quality_topup] skipped: {exc}")
            return {}

    def _comt_struct_ids(self):
        """[CoMT] ids whose per-response counts describe the visual-token structure: the three start tokens, <|sam_empty|>, <point>."""
        if not hasattr(self, "_comt_struct_ids_cache"):
            tid = self.tokenizer.convert_tokens_to_ids
            ids = {t: tid(t) for t in ("<|sam_start|>", "<|gdino_start|>", "<|gdepth_start|>", "<|sam_empty|>", "<point>")}
            self._comt_struct_ids_cache = {t: i for t, i in ids.items() if i is not None and i != self.tokenizer.unk_token_id}
        return self._comt_struct_ids_cache

    # ------------------------------------------------------------------ [OPD + tok-adv, 2026-10-24] --------------------
    def _comt_visual_ids(self, device):
        """Every CoMT visual-token id (span starts, pads, ends, <|sam_empty|>, <point>, <point_end>, legacy dino/depth): the
        tokens excluded from the on-policy-distillation term (a text teacher never emits them)."""
        if not hasattr(self, "_comt_visual_ids_cache"):
            names = ["<|sam_start|>", "<|sam_pad|>", "<|sam_end|>", "<|sam_empty|>", "<|gdino_start|>", "<|gdino_pad|>", "<|gdino_end|>",
                     "<|gdepth_start|>", "<|gdepth_pad|>", "<|gdepth_end|>", "<|dino_start|>", "<|dino_pad|>", "<|dino_end|>",
                     "<|depth_start|>", "<|depth_pad|>", "<|depth_end|>", "<|visual_token|>", "<point>", "<point_end>", "<point_pad>"]
            names += [f"<|gdino_pad_{k}|>" for k in range(1, 17)]
            ids = [self.tokenizer.convert_tokens_to_ids(t) for t in names]
            ids = sorted({i for i in ids if i is not None and i != self.tokenizer.unk_token_id})
            self._comt_visual_ids_cache = torch.tensor(ids)
        return self._comt_visual_ids_cache.to(device)

    def _comt_opd_ids(self, device):
        """[OPD v2] cached id sets for the mask rules: sentence-end tokens (text ends in . ! ? -- short and not a number -- or
        holds a newline), tokens whose text starts with a digit (a dot right before one is a decimal point), and the global-block
        end tokens. One pass over the vocabulary (~0.5 s), done once."""
        if not hasattr(self, "_comt_opd_ids_cache"):
            tok = self.tokenizer; ends, digits = [], []
            for i in range(len(tok)):
                s = tok.decode([i]); st = s.rstrip(" ")
                if ("\n" in s) or (st.endswith((".", "!", "?")) and len(st.strip()) <= 3 and not st[:-1].strip().isdigit()):
                    ends.append(i)
                if s[:1].isdigit():
                    digits.append(i)
            g = [tok.convert_tokens_to_ids(t) for t in ("<|gdino_end|>", "<|gdepth_end|>", "<|dino_end|>", "<|depth_end|>")]
            g = sorted({i for i in g if i is not None and i != tok.unk_token_id})
            self._comt_opd_ids_cache = (torch.tensor(ends, dtype=torch.long), torch.tensor(digits, dtype=torch.long),
                                        torch.tensor(g if g else [-1], dtype=torch.long))
        return tuple(t.to(device) for t in self._comt_opd_ids_cache)

    def _comt_opd_mask(self, batch):
        """[OPD] Mark the tokens the KL-to-reference term applies to when the reference worker holds a teacher
        (actor_rollout_ref.ref.model.path): response tokens of prompts whose ability is in comt.opd.domains, minus every
        visual token and every guard-forced token. Writes batch.batch["opd_mask"] (dp_actor restricts the KL loss to it)
        and returns metrics, including the student-teacher k3 gap on those tokens. Off unless comt.opd.enable.
        v2 (user, 2026-10-24) -- the teacher never saw the CoMT narration, so the KL also skips it:
          comt.opd.start_after_global (default true): the term starts after the sentence that holds the LAST global block
            (gdino/gdepth end), so the opening template ("Scene survey: <gdino> Near-to-far: <gdepth> ...") is never pulled
            toward plain text; a response without a global block starts at its first token;
          comt.opd.exclude_span_sentences (default true): a sentence containing any visual token (a SAM / point narration
            such as "Searching for X, I find <sam>, a ...") is left out whole, lead-in included;
          comt.opd.think_only (default false): nothing after </think> (for a teacher with another answer format).
        Sentence ends are tokens whose text ends in . ! ? (short, not a number, and not followed by a digit token) or holds a newline."""
        try:
            opd = self.config.get("comt", {}).get("opd", None)
            if not opd or not opd.get("enable", False) or "ref_log_prob" not in batch.batch:
                return {}
            domains = set(str(d) for d in opd.get("domains", ["stem", "chart_ocr"]))
            resp = batch.batch["responses"]; dev = resp.device
            rm = batch.batch["response_mask"].bool() if "response_mask" in batch.batch else batch.batch["attention_mask"][:, -resp.shape[1]:].bool()
            # real response tokens incl. the guard-forced ones: comt.mask_forced_tokens zeroes response_mask at every forced token
            # (pads AND the gdino/gdepth end tags) before this runs, so the global-block search must not use rm (v2.1 fix, 2026-10-24)
            am = batch.batch["attention_mask"][:, -resp.shape[1]:].bool() if "attention_mask" in batch.batch else rm
            dom = torch.tensor([str(a) in domains for a in batch.non_tensor_batch["ability"]], dtype=torch.bool, device=dev)
            vis = torch.isin(resp, self._comt_visual_ids(dev)) | torch.isin(resp, self._comt_forced_ids(dev))
            mask = rm & dom.unsqueeze(1) & ~vis
            extra = {}
            n_rows, L = resp.shape; pos = torch.arange(L, device=dev).unsqueeze(0).expand(n_rows, L)
            sent_end, digit_start, glob_end = self._comt_opd_ids(dev)
            is_end = torch.isin(resp, sent_end) & rm
            not_decimal = torch.cat([~torch.isin(resp[:, 1:], digit_start), torch.ones(n_rows, 1, dtype=torch.bool, device=dev)], 1)
            is_end = is_end & not_decimal                                   # "3.14": the dot before a digit is no sentence end
            if bool(opd.get("start_after_global", True)):
                last_g = torch.where(torch.isin(resp, glob_end) & am, pos, torch.full_like(pos, -1)).max(dim=1).values      # -1 = no block
                first_end = torch.where(is_end & (pos > last_g.unsqueeze(1)), pos, torch.full_like(pos, L)).min(dim=1).values
                # v2.2 (2026-10-25): comt.opd.noblock = what a domain row WITHOUT a global block gets.
                #   "first" (default = v2/v2.1 behaviour): taught from its first token;
                #   "after_lead_in": taught from the 2nd token after its first sentence end, so neither the lead-in nor the token
                #       at the branch point (where "Global scan: <gdino>" would have started) is pulled toward the teacher;
                #   "none": not taught at all -- the teacher's reasoning is reachable only through the gdino branch.
                # Why: with "first", at the branch point the teacher is far more confident in plain text than the student
                # (it never saw a gdino block), so the KL pushed the no-gdino branch up: stem/chart gdino presence fell
                # 92% -> 69% by step 38 of COMTV96_opd_tokadv_from_ck400 while the control held 82-86%.
                nb = str(opd.get("noblock", "first"))
                if nb == "none":
                    nb_start = torch.full_like(first_end, L)
                elif nb == "after_lead_in":
                    nb_start = torch.where(is_end, pos, torch.full_like(pos, L)).min(dim=1).values + 2
                else:
                    nb_start = torch.zeros_like(first_end)
                start = torch.where(last_g >= 0, first_end + 1, nb_start)
                mask = mask & (pos >= start.unsqueeze(1))
                sel = dom & (last_g >= 0)
                extra["comt/opd_start_mean"] = float(start[sel].float().mean()) if bool(sel.any()) else 0.0
                extra["comt/opd_frac_noblock"] = float((dom & (last_g < 0)).sum()) / max(1.0, float(dom.sum()))
            if bool(opd.get("exclude_span_sentences", True)):
                seg = torch.cumsum(is_end.long(), dim=1) - is_end.long()           # tokens up to and incl. a sentence end share a segment
                vis_seg = torch.zeros(n_rows, L + 1, dtype=torch.long, device=dev)
                vis_seg.scatter_add_(1, seg, (torch.isin(resp, self._comt_visual_ids(dev)) & rm).long())
                before = float(mask.sum())
                mask = mask & (vis_seg.gather(1, seg) == 0)
                extra["comt/opd_excl_span_sent_tokens"] = before - float(mask.sum())
            if bool(opd.get("think_only", False)):
                tid_end = self.tokenizer.convert_tokens_to_ids("</think>")
                if tid_end is not None and tid_end != self.tokenizer.unk_token_id:
                    first_close = torch.where((resp == tid_end) & rm, pos, torch.full_like(pos, L)).min(dim=1).values
                    mask = mask & (pos < first_close.unsqueeze(1))
            batch.batch["opd_mask"] = mask.to(torch.int64)
            n = float(mask.sum()); out = {"comt/opd_frac_tokens": n / max(1.0, float(rm.sum())),
                                          "comt/opd_frac_resp": float(dom.float().mean()), "comt/opd_tokens": n, **extra}
            # [OPD schedule, user 2026-10-24] comt.opd.hold_steps / decay_steps / floor_coef: the KL coefficient stays at its
            # configured value for hold_steps, decays linearly to floor_coef over decay_steps, then holds the floor (a weak
            # anchor to the teacher, 0 = none) so the policy is free to move past the teacher later. Steps count from the run
            # start (global_steps). Passed to the actor as batch.meta_info["opd_kl_coef"]; without a schedule nothing is passed.
            hold = int(opd.get("hold_steps", 0) or 0); decay = int(opd.get("decay_steps", 0) or 0)
            if hold > 0 or decay > 0:
                floor = float(opd.get("floor_coef", 0.0) or 0.0)
                try:
                    coef0 = float(self.config.actor_rollout_ref.actor.kl_loss_coef)
                except Exception:
                    coef0 = float(opd.get("coef", 0.1))
                step = int(getattr(self, "global_steps", 0) or 0)
                if step <= hold:
                    coef = coef0
                elif decay > 0 and step < hold + decay:
                    coef = coef0 + (floor - coef0) * (step - hold) / float(decay)
                else:
                    coef = floor
                batch.meta_info["opd_kl_coef"] = float(coef); out["comt/opd_coef"] = float(coef)
            if n > 0 and "old_log_probs" in batch.batch:
                d = (batch.batch["ref_log_prob"] - batch.batch["old_log_probs"]).clamp(-10, 10)
                k3 = (torch.exp(d) - d - 1.0)                      # low_var_kl estimator, same as the actor's loss
                out["comt/opd_kl_mean"] = float((k3 * mask).sum() / n)
                out["comt/opd_logp_gap_mean"] = float(((batch.batch["old_log_probs"] - batch.batch["ref_log_prob"]) * mask).sum() / n)
            return out
        except Exception as exc:   # never let the mask kill a step
            print(f"[comt_opd_mask] skipped: {exc}")
            return {}

    def _comt_uniform_group_advantage(self, batch):
        """[v2.17, 2026-10-31] Groups whose rollouts all have the same task accuracy (the uniform-correct quota keeps them so the
        policy learns grounding on prompts it already solves) get their sequence advantage recomputed. GRPO divides by the
        group std, which in those groups is the grounding spread alone: median 0.017 in COMTV96_v216_from_s150 steps 41-56,
        below 0.01 in 106 of 223 groups, sometimes 1e-6 float noise, yet |adv| ~ 1.4 = as strong as right-vs-wrong; those
        groups carried 23% of the gradient mass. With comt.uniform_adv_scale = s > 0:
            adv = clip((r - mean_r) / s, +-comt.uniform_adv_clip)   if max(r) - min(r) >= comt.uniform_min_spread
            adv = 0                                                 otherwise (nothing to learn; the token credit still applies)
        s = 0.5 ~ the reward std of a mixed group, so a 0.05 better grounding earns +0.1. Mixed-accuracy groups are untouched.
        Off unless uniform_adv_scale > 0."""
        try:
            comt_cfg = self.config.get("comt", {})
            s = float(comt_cfg.get("uniform_adv_scale", 0.0) or 0.0)
            if s <= 0 or "advantages" not in batch.batch or "accuracy" not in batch.non_tensor_batch:
                return {}
            min_spread = float(comt_cfg.get("uniform_min_spread", 0.02) or 0.0)
            clip = float(comt_cfg.get("uniform_adv_clip", 1.0) or 1.0)
            acc = np.asarray(batch.non_tensor_batch["accuracy"], dtype=np.float64)
            r = batch.batch["token_level_rewards"].sum(dim=-1).float().cpu().numpy()
            adv = batch.batch["advantages"]
            rm = batch.batch["response_mask"] if "response_mask" in batch.batch else batch.batch["attention_mask"][:, -adv.shape[1]:]
            groups = defaultdict(list)
            for i, u in enumerate(batch.non_tensor_batch["uid"]):
                groups[u].append(i)
            n_uni = n_zero = n_scaled = 0
            absvals = []
            for idx in groups.values():
                if len(idx) < 2 or float(np.std(acc[idx])) > 1e-9:
                    continue                                           # mixed-accuracy group: GRPO advantage as is
                n_uni += 1
                ri = r[idx]
                spread = float(ri.max() - ri.min())
                if spread < min_spread:
                    new = np.zeros(len(idx)); n_zero += 1
                else:
                    new = np.clip((ri - ri.mean()) / s, -clip, clip); n_scaled += 1
                for j, v in zip(idx, new):
                    adv[j] = float(v) * rm[j].to(adv.dtype)
                    absvals.append(abs(float(v)))
            return {"comt/uniform_groups": float(n_uni), "comt/uniform_zeroed": float(n_zero), "comt/uniform_scaled": float(n_scaled),
                    "comt/uniform_adv_absmean": float(np.mean(absvals)) if absvals else 0.0,
                    "comt/uniform_frac": float(n_uni) / max(1.0, float(len(groups)))}
        except Exception as exc:   # never let the rescale kill a step
            print(f"[comt_uniform_group_advantage] skipped: {exc}")
            return {}

    def _comt_std_floor_advantage(self, batch):
        """[v2.18, 2026-11-01] Mixed-accuracy groups with a tiny reward std. In COMTV96_v217_from_s150 steps 1-56 the judge's
        partial credit (0.022 / 0.033 / 0.067 / 0.1 ...) made 8% of the mixed groups "all nearly wrong" with std < 0.1 (10% of
        the gradient mass): GRPO divided the 0.05 junk price of a SAM span by that std, so a SAM row sat 0.64 below a no-SAM
        row of the same prompt at equal accuracy (-0.17 for std 0.1-0.2; about 0 above 0.2). With comt.adv_std_floor = f > 0:
            adv = (r - mean_r) / f    for mixed-accuracy groups whose unbiased reward std is below f
        Groups with std >= f and uniform-accuracy groups (see _comt_uniform_group_advantage) are untouched, so the right-vs-wrong
        signal keeps GRPO's scale. f = 0.25 would have moved the natural-image SAM-vs-no-SAM advantage gap from -0.068 to
        -0.023, f = 0.5 to -0.008. Off unless adv_std_floor > 0."""
        try:
            comt_cfg = self.config.get("comt", {})
            f = float(comt_cfg.get("adv_std_floor", 0.0) or 0.0)
            if f <= 0 or "advantages" not in batch.batch or "accuracy" not in batch.non_tensor_batch:
                return {}
            acc = np.asarray(batch.non_tensor_batch["accuracy"], dtype=np.float64)
            r = batch.batch["token_level_rewards"].sum(dim=-1).float().cpu().numpy()
            adv = batch.batch["advantages"]
            rm = batch.batch["response_mask"] if "response_mask" in batch.batch else batch.batch["attention_mask"][:, -adv.shape[1]:]
            groups = defaultdict(list)
            for i, u in enumerate(batch.non_tensor_batch["uid"]):
                groups[u].append(i)
            n_mixed = n_floored = 0
            before, after = [], []
            for idx in groups.values():
                if len(idx) < 2 or float(np.std(acc[idx])) <= 1e-9:
                    continue                                           # uniform-accuracy group: handled elsewhere
                n_mixed += 1
                ri = r[idx]
                sd = float(np.std(ri, ddof=1))                         # verl's torch.std is unbiased
                if sd >= f:
                    continue
                n_floored += 1
                new = (ri - ri.mean()) / f
                for j, v in zip(idx, new):
                    before.append(float(adv[j][rm[j].bool()].abs().max()) if rm[j].any() else 0.0)
                    adv[j] = float(v) * rm[j].to(adv.dtype)
                    after.append(abs(float(v)))
            return {"comt/stdfloor_groups": float(n_floored), "comt/stdfloor_frac": float(n_floored) / max(1.0, float(n_mixed)),
                    "comt/stdfloor_adv_before": float(np.mean(before)) if before else 0.0,
                    "comt/stdfloor_adv_after": float(np.mean(after)) if after else 0.0}
        except Exception as exc:   # never let the rescale kill a step
            print(f"[comt_std_floor_advantage] skipped: {exc}")
            return {}

    def _comt_svc_guard(self, batch, metrics):
        """[CoMT] v2.21 (2026-11-04): grounding-service completeness guard, right before the advantages. The judge records
        svc_status per row ("ok" / "failed" / "unknown" = old service without status / "noreq" = no visual spans, nothing
        asked). With comt.svc_strict a failed or unknown row raises here (defence in depth: the judge already raises in
        strict mode), so an incomplete grounding reward can never reach the optimizer update. Off: metrics only."""
        st = batch.non_tensor_batch.get("svc_status")
        if st is None:
            return
        st = [str(x) for x in st]
        n_fail, n_unk = sum(x == "failed" for x in st), sum(x == "unknown" for x in st)
        metrics["comt/svc_failed_rows"] = float(n_fail)
        metrics["comt/svc_unknown_rows"] = float(n_unk)
        metrics["comt/svc_ok_rows"] = float(sum(x == "ok" for x in st))
        att = batch.non_tensor_batch.get("svc_attempts")
        if att is not None and len(att):
            metrics["comt/svc_attempts_max"] = float(np.max(np.asarray(att, dtype=float)))
        if bool(self.config.get("comt", {}).get("svc_strict", False)) and (n_fail or n_unk):
            raise RuntimeError(f"[comt] {n_fail} row(s) with a failed grounding-service status and {n_unk} without status reached "
                               f"the trainer at step {self.global_steps}; aborting before the optimizer update (comt.svc_strict)")

    def _comt_token_advantage(self, batch):
        """[tok-adv] Local credit for the visual tokens: the actor's old-log-prob pass scored every span at its START token
        (comt_q_tok: SAM 0.5+0.5*kappa_mask or -1 for junk; gdino kappa_g; gdepth kappa_d; comt_q_tok_type 1/2/3). For each
        prompt group and token type the scores are centred on the group mean and lam * z is ADDED to the advantage at that
        token, so the policy learns which spans were good without any push on how many to emit. v2 (user, 2026-10-24):
        z is the within-group z-score clipped to +-comt.tok_adv_clip (default 1), so every channel can reach +-lam whatever
        its raw spread (gdino's kappa differences are ~0.03 at the current quality, SAM's junk-vs-grounded ~1);
        comt.tok_adv_standardize=false restores the raw centring lam * (q - mean).
        SAM and depth credits need a natural-image prompt; truncated responses are skipped. Off unless comt.tok_adv_coef > 0."""
        try:
            comt_cfg = self.config.get("comt", {})
            lam = float(comt_cfg.get("tok_adv_coef", 0.0) or 0.0)
            if lam <= 0 or "comt_q_tok" not in batch.batch or "advantages" not in batch.batch:
                return {}   # (v2.17: tok_junk_pen needs tok_adv_coef > 0 too, since the actor pass only ships comt_q_tok with COMT_TOK_ADV=1)
            standardize = bool(comt_cfg.get("tok_adv_standardize", True)); clip = float(comt_cfg.get("tok_adv_clip", 1.0) or 1.0)
            split = bool(comt_cfg.get("sam_split", False))   # [v2.20] SAM split: no SAM z-credit / junk floor; <|sam_start|> gets alpha*A_task + beta*A_use below
            from comt_rl.grounding_v2 import MATH_LIKE_DOMAINS
            q = batch.batch["comt_q_tok"].float().cpu(); tt = batch.batch["comt_q_tok_type"].cpu()
            adv = batch.batch["advantages"]; n_rows, rl = q.shape
            rm = (batch.batch["response_mask"] if "response_mask" in batch.batch else batch.batch["attention_mask"][:, -rl:]).bool().cpu()
            nt = batch.non_tensor_batch
            nat = torch.tensor([str(a) not in MATH_LIKE_DOMAINS for a in nt["ability"]], dtype=torch.bool)
            fin = torch.tensor([not bool(t) for t in nt["truncated"]], dtype=torch.bool) if "truncated" in nt else torch.ones(n_rows, dtype=torch.bool)
            uid = list(nt["uid"])
            add = torch.zeros_like(q); stats = {}
            for t, name in ((1, "sam"), (2, "gdino"), (3, "gdepth")):
                if split and t == 1:
                    stats["comt/tokadv_n_sam"] = 0.0; stats["comt/tokadv_sum_sam"] = 0.0; continue   # [v2.20] SAM quality is the mask loss's job
                ok = torch.isfinite(q) & (tt == t) & rm & fin.unsqueeze(1)
                if t in (1, 3):
                    ok &= nat.unsqueeze(1)
                groups = {}
                for i, pos in zip(*torch.nonzero(ok, as_tuple=True)):
                    groups.setdefault(uid[int(i)], []).append((int(i), int(pos)))
                n_used = 0
                for g in groups.values():
                    if len(g) < 2:
                        continue
                    vals = torch.tensor([max(float(q[i, p]), -1.0) for i, p in g]); mu = vals.mean()   # v2.23: -2 (decoded-mask junk) counts as junk (-1) here
                    if float((vals - mu).abs().max()) < 1e-6:
                        continue
                    if standardize:   # [tok-adv v2] z-score within the group and channel, clipped
                        z = ((vals - mu) / (vals.std(unbiased=False) + 1e-6)).clamp(-clip, clip)
                    else:             # original raw centring
                        z = vals - mu
                    for (i, p), v in zip(g, z):
                        add[i, p] = lam * float(v); n_used += 1
                stats[f"comt/tokadv_n_{name}"] = float(n_used)
                stats[f"comt/tokadv_sum_{name}"] = float(add[tt == t].sum())    # net credit per channel: clipping can skew it
            # [v2.17, 2026-10-31] comt.tok_junk_pen = lam_j > 0: every junk SAM span (ungrounded or duplicate, q = -1 from the actor
            # pass) gets AT LEAST -lam_j at its start token, in every domain, whatever the group (the z-credit above is relative,
            # so an all-junk group, a lone span or a stem/chart row got nothing). The sequence-level price (lam_j_seq = 0.05 per
            # junk unit) is 20x smaller than the correctness advantage, so junk spans rode along in correct answers; this puts
            # the penalty on the span tokens themselves. Spans the sequence reward does not price (blind-forgiven, low-confidence
            # "unsure", the dup_free duplicates) are exempt: E = raw junk spans - priced junk units, taken from the row's info.
            lam_j = float(comt_cfg.get("tok_junk_pen", 0.0) or 0.0)
            if lam_j > 0 and not split:   # [v2.20] under the split the only SAM-start price is the duplicate signal below
                cols = {}
                for k in ("n_sam", "n_empty", "n_grounded", "n_ungrounded", "n_dup_pen"):
                    cols[k] = np.asarray(nt[k], dtype=np.float64) if k in nt else None
                have_cols = all(v is not None for v in cols.values())
                junk = (tt == 1) & rm & fin.unsqueeze(1) & torch.isfinite(q) & (q <= -0.5)
                n_j, n_ex = 0, 0
                for i in range(n_rows):
                    pos_all = torch.nonzero(junk[i]).flatten().tolist()
                    if not pos_all:
                        continue
                    # [v2.23] q = -2 marks a span the actor's DECODED mask convicted (duplicate / miss); the reward never saw it, so the
                    # text-side exemption (blind, unsure, dup_free) does not apply to it: always priced.
                    pos = [p for p in pos_all if float(q[i, p]) > -1.5]; pos_dec = [p for p in pos_all if float(q[i, p]) <= -1.5]
                    ex = 0
                    if have_cols:
                        raw = cols["n_sam"][i] - cols["n_empty"][i] - cols["n_grounded"][i]
                        ex = int(max(0, round(raw - (cols["n_ungrounded"][i] + cols["n_dup_pen"][i]))))
                    n_ex += min(ex, len(pos))
                    for p in pos[ex:] + pos_dec:
                        add[i, p] = min(float(add[i, p]), -lam_j); n_j += 1
                stats["comt/tokjunk_n"] = float(n_j); stats["comt/tokjunk_exempt"] = float(n_ex)
            # [v2.19, 2026-11-01] comt.tok_pt_pen = lam_pt > 0: every pointer the reward priced as junk (info pt_wrong_idx, text-order
            # ordinals) gets -lam_pt ADDED at its own <point> token (same additive form as the junk floor above: it replaces a smaller
            # token credit, never a larger penalty), in every domain, so the price for "pointing at nothing" lands on the pointer
            # instead of on the whole response (and on the SAM-span decision it shares the sequence with).
            # comt.tok_tgt_credit = lam_t > 0: +lam_t at the <|sam_start|> of up to comt.tok_tgt_cap grounded question-target object
            # spans (info tgt_span_idx), natural prompts, finished responses, answers with accuracy >= comt.tok_tgt_thr unless
            # comt.tok_tgt_gate=false: a non-zero-sum push towards the spans that are useful by construction (the z-credit above sums
            # to ~0 within a group). Token ids come from the tokenizer (comt.point_id / comt.sam_start_id override, for tests).
            lam_pt = float(comt_cfg.get("tok_pt_pen", 0.0) or 0.0); lam_t = float(comt_cfg.get("tok_tgt_credit", 0.0) or 0.0)
            if (lam_pt > 0 or lam_t > 0) and "responses" in batch.batch:
                resp = batch.batch["responses"].cpu()
                def _tid(name, key):
                    v = comt_cfg.get(key, None)
                    if v: return int(v)
                    tk = getattr(self, "tokenizer", None)
                    return int(tk.convert_tokens_to_ids(name)) if tk is not None else None
                def _ordinals(i, field):
                    v = nt[field][i] if field in nt else None
                    return [int(x) for x in v.split(",") if x.strip().isdigit()] if isinstance(v, str) else []
                tgt_cap = int(comt_cfg.get("tok_tgt_cap", 2) or 2); tgt_gate = bool(comt_cfg.get("tok_tgt_gate", True)); thr = float(comt_cfg.get("tok_tgt_thr", 1.0))
                acc = np.asarray(nt["accuracy"], dtype=np.float64) if "accuracy" in nt else None
                pid = _tid("<point>", "point_id") if lam_pt > 0 else None
                sid = _tid("<|sam_start|>", "sam_start_id") if lam_t > 0 else None
                n_pt = n_tg = 0
                for i in range(n_rows):
                    if not bool(fin[i]):
                        continue
                    if pid is not None:
                        pos = torch.nonzero((resp[i] == pid) & rm[i]).flatten().tolist()
                        for k in _ordinals(i, "pt_wrong_idx"):
                            if 0 <= k < len(pos):
                                add[i, pos[k]] = min(float(add[i, pos[k]]), -lam_pt); n_pt += 1
                    if sid is not None and bool(nat[i]) and (not tgt_gate or (acc is not None and acc[i] >= thr)):
                        pos = torch.nonzero((resp[i] == sid) & rm[i]).flatten().tolist()
                        for k in _ordinals(i, "tgt_span_idx")[:tgt_cap]:
                            if 0 <= k < len(pos):
                                add[i, pos[k]] = float(add[i, pos[k]]) + lam_t; n_tg += 1
                if lam_pt > 0: stats["comt/tokpt_n"] = float(n_pt)
                if lam_t > 0: stats["comt/toktgt_n"] = float(n_tg)
            # [v2.20, 2026-11-03] comt.sam_split: the advantage at every <|sam_start|> becomes alpha * A_task + beta * A_use. A_task is the
            # row's sequence advantage (after the uniform / std-floor hooks); A_use is the reward's local emission signal: +use_pos at the
            # ordinals in use_pos_idx (grounded, non-duplicate, question-relevant spans, one per expected instance, capped), -use_neg at
            # use_neg_idx (priced duplicate instances), 0 elsewhere (poor mask, blind, unsure, large region, irrelevant: no emission
            # price). Every other token keeps its sequence advantage; finished rows only. Stats: comt/split_*.
            if split and "responses" in batch.batch:
                alpha = float(comt_cfg.get("split_alpha", 0.5)); beta = float(comt_cfg.get("split_beta", 1.0))
                u_pos = float(comt_cfg.get("use_pos", 0.3)); u_neg = float(comt_cfg.get("use_neg", 0.5))
                resp = batch.batch["responses"].cpu()
                v = comt_cfg.get("sam_start_id", None); tk = getattr(self, "tokenizer", None)
                sid = int(v) if v else (int(tk.convert_tokens_to_ids("<|sam_start|>")) if tk is not None else None)
                ords = lambda i, f: ([int(x) for x in nt[f][i].split(",") if x.strip().isdigit()] if (f in nt and isinstance(nt[f][i], str)) else [])
                n_st = n_pos = n_neg = 0; task_abs = use_abs = 0.0
                if sid is not None:
                    for i in range(n_rows):
                        if not bool(fin[i]):
                            continue
                        pos = torch.nonzero((resp[i] == sid) & rm[i]).flatten().tolist()
                        if not pos:
                            continue
                        P = set(ords(i, "use_pos_idx")); N = set(ords(i, "use_neg_idx"))
                        for k, p in enumerate(pos):
                            use = u_pos if k in P else (-u_neg if k in N else 0.0)
                            base = float(adv[i, p])
                            add[i, p] = float(add[i, p]) + (alpha - 1.0) * base + beta * use
                            n_st += 1; n_pos += int(k in P); n_neg += int(k in N); task_abs += abs(alpha * base); use_abs += abs(beta * use)
                stats.update({"comt/split_starts": float(n_st), "comt/split_pos": float(n_pos), "comt/split_neg": float(n_neg),
                              "comt/split_task_abs": task_abs / max(1, n_st), "comt/split_use_abs": use_abs / max(1, n_st)})
            if float((add != 0).sum()) > 0:
                adv += add.to(adv.dtype).to(adv.device)
            stats["comt/tokadv_n"] = float((add != 0).sum()); stats["comt/tokadv_abs_mean"] = float(add[add != 0].abs().mean()) if stats["comt/tokadv_n"] > 0 else 0.0
            stats["comt/tokadv_standardized"] = float(standardize)
            return stats
        except Exception as exc:   # never let the credit kill a step
            print(f"[comt_token_advantage] skipped: {exc}")
            return {}

    def _comt_forced_ids(self, device):
        """Response tokens the span guard forces (excluded from the policy-gradient loss): every pad, the gdino/gdepth/dino
        ends, <point_end>, and <|endoftext|> (the guard's forced stop of a repetition loop; the model's own end token is
        <|im_end|>). v94 token set (2026-10-22): <|gdino_pad_1..16|>; <|sam_end|> vs <|sam_empty|> is the policy's own
        choice under COMT_SAM_EMPTY_MODE=choice (both stay in the loss), forced under never (end) / threshold (both).
        Names the tokenizer lacks are skipped, so the same code serves the v92 (20-token) and v94 (27-token) models."""
        if not hasattr(self, "_comt_forced_ids_cache"):
            import os
            mode = os.environ.get("COMT_SAM_EMPTY_MODE", "choice")
            names = ["<|sam_pad|>", "<|gdino_pad|>", "<|gdino_end|>", "<|gdepth_pad|>", "<|gdepth_end|>", "<|dino_pad|>", "<|dino_end|>",
                     "<point_end>", "<|endoftext|>"] + [f"<|gdino_pad_{k}|>" for k in range(1, 17)]
            has_empty = self.tokenizer.convert_tokens_to_ids("<|sam_empty|>") not in (None, self.tokenizer.unk_token_id)
            if not has_empty or mode == "never":
                names.append("<|sam_end|>")
            elif mode.startswith("threshold:"):
                names += ["<|sam_end|>", "<|sam_empty|>"]
            ids = [self.tokenizer.convert_tokens_to_ids(t) for t in names]
            ids = sorted({i for i in ids if i is not None and i != self.tokenizer.unk_token_id})
            print(f"[comt] forced-token PG mask: {len(ids)} ids (sam_empty mode {mode}): {ids}")
            self._comt_forced_ids_cache = torch.tensor(ids)
        return self._comt_forced_ids_cache.to(device)
