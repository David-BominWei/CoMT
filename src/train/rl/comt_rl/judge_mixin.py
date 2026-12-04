"""CoMT grounding reward for the Vero judge (verl.workers.reward_manager.vero_vllm_judge.VeroVLLMJudgeRewardManager inherits
CoMTJudgeMixin).

Moved out of the reward manager unchanged. _apply_comt_grounding runs only when reward_kwargs.comt_grounding.enable is true.
"""
import logging
import os
import time

# same logger as the reward manager, so the log lines keep their source name
_LOGGER = logging.getLogger("verl.workers.reward_manager.vero_vllm_judge")


class CoMTJudgeMixin:
    def _comt_wait_healthy(self, wait_s):
        """v2.21: pause until the grounding service answers /health (its restart loop brings it back in ~1-2 min), at most wait_s."""
        import requests
        url = self.comt["url"].rsplit("/", 1)[0] + "/health"
        t0 = time.time()
        while True:
            try:
                r = requests.get(url, timeout=10)
                if r.status_code == 200 and r.json().get("ok"):
                    return True
            except Exception:
                pass
            if time.time() - t0 > wait_s:
                return False
            print(f"[comt] grounding service not healthy; waiting ({time.time() - t0:.0f}/{wait_s:.0f} s)", flush=True)
            time.sleep(min(15.0, max(1.0, wait_s / 20)))

    def _comt_post(self, items, want_targets, version, v24):
        """v2.21 (2026-11-04): one grounding-service request, with explicit per-item status.
        -> (results: list of per-item dict or None, meta {status, error, attempts, svc_id}); status per item is
           "ok" (service reported ok), "failed" (service reported an infrastructure failure on it, or no answer at all),
           "unknown" (an old service without the status block).
        comt_grounding.svc_strict (default off): a request error pauses until /health answers (svc_wait_s) and re-posts; the
        items the service reports as failed are re-posted alone (svc_retries times); if any item is still failed or without
        status, RuntimeError -> compute_reward raises -> the trainer never reaches the optimizer with an incomplete reward.
        Off: exactly the old behaviour (one request, a warning on failure, training continues) + the status recorded."""
        import requests
        url, strict = self.comt["url"], bool(self.comt.get("svc_strict", False))
        retries, wait_s = int(self.comt.get("svc_retries", 3)), float(self.comt.get("svc_wait_s", 900))
        timeout = float(self.comt.get("timeout", 1800))
        n = len(items)
        results, st, err, attempts = [None] * n, [None] * n, [""] * n, [0] * n
        todo, last_exc, svc_id = list(range(n)), None, ""
        for attempt in range(1, (retries + 1 if strict else 1) + 1):
            if not todo:
                break
            if attempt > 1:
                self._comt_wait_healthy(wait_s)
            try:
                resp = requests.post(url, json={"items": [items[j] for j in todo], "targets": want_targets, "version": version, "v24": v24},
                                     timeout=timeout)
                resp.raise_for_status()
                body = resp.json()
                res = body["results"]
                if len(res) != len(todo):
                    raise ValueError(f"service returned {len(res)} results for {len(todo)} items")
            except Exception as exc:  # service failure (HTTP / connection / non-JSON): no grounding credit this step unless strict
                last_exc = exc
                for j in todo:
                    attempts[j] += 1
                    err[j] = f"request: {exc}"[:200]
                _LOGGER.warning("CoMT grounding service failed: %s", exc)
                print(f"[comt] grounding service failed (attempt {attempt}): {str(exc)[:200]}", flush=True)
                continue
            meta = body.get("status") or {}
            svc_id = str(meta.get("svc_id", svc_id))
            still = []
            for j, r in zip(todo, res):
                attempts[j] += 1
                results[j] = r
                s_ = r.get("svc_status") if isinstance(r, dict) else None
                if s_ is None:
                    st[j] = "unknown"
                elif s_ == "ok":
                    st[j], err[j] = "ok", ""
                else:
                    st[j], err[j] = "failed", str(r.get("svc_error", ""))[:200]
                    still.append(j)
            if still:
                print(f"[comt] grounding service: {len(still)}/{len(todo)} item(s) failed on attempt {attempt}: {err[still[0]]}", flush=True)
            todo = still if strict else []
        for j in range(n):
            if st[j] is None:
                st[j] = "failed"
        n_failed, n_unknown = sum(s_ == "failed" for s_ in st), sum(s_ == "unknown" for s_ in st)
        if strict and (n_failed or n_unknown):
            raise RuntimeError(f"[comt] grounding service: {n_failed} item(s) failed and {n_unknown} without status after "
                               f"{retries + 1} attempt(s) (last: {last_exc or next((e for e in err if e), '')}); aborting the step "
                               f"before the optimizer update (comt_grounding.svc_strict)")
        return results, {"status": st, "error": err, "attempts": attempts, "svc_id": svc_id}

    def _apply_comt_grounding(self, data, reward_tensor, reward_extra_info, comt_raw, comt_format, comt_vlen, comt_correct=None):
        """[CoMT] question-type grounding reward (+ per-<sam>-span mask targets) for every rule-scored rollout."""
        import os, uuid
        import requests
        from comt_rl.grounding import reward_from_flags
        from comt_rl.phrases import SPAN_RE
        from comt_rl.repair import SPAN_TOK as SPAN_TOK_ANY
        n = len(data)
        version = int(self.comt.get("version", 1))   # 2: grounding-quality reward (comt_rl.grounding_v2)
        keys = ["grounding_reward", "n_gdino", "n_gdepth", "n_sam", "n_dino", "n_grounded", "n_dup", "n_ungrounded"]
        if version == 2:
            from comt_rl.grounding_v2 import reward_v2, LAM_E as LAM_E_DEFAULT, blind_source_ok   # v2.17
            keys += ["g_quality", "g_explore", "g_loc", "g_tgt", "g_rel", "g_red", "g_target_frac", "g_mean_area", "n_extra_global", "n_rel", "n_point", "n_pt_new", "g_cov",
                     "n_empty", "n_empty_ok", "n_empty_bad",   # v94: <|sam_empty|> absence claims
                     "g_gdino", "g_gdepth", "r_gdino", "r_depth", "r_local", "r_pen",   # v2.5 groups + presence (trainer top-up)
                     "s_local", "n_junk", "n_empty_unc"]   # v2.6 local evidence score (trainer top-up) + junk count; v2.8 uncertain absence claims
            keys += ["n_img", "n_bound_gdino", "n_bound_gdepth", "n_unbound_global", "n_dup_pen", "n_empty_nophrase"]   # v2.12 binding monitor
            keys += ["n_zero_contra", "first_miss", "r_abs", "n_blind"]   # v2.13 hallucination rules; v2.14 blind cap
            keys += ["n_pt_wrong", "n_pt_wrong_priced", "pt_wrong_idx", "tgt_span_idx"]   # v2.19: pointer cap + token-level ordinals (strings)
            keys += ["use_pos_idx", "use_neg_idx", "n_use_pos", "n_use_neg"]   # v2.20: SAM split local emission signal (strings + counts)
        keys += ["n_forbidden", "forced_stop"]
        # tokens the RL span guard no longer bans (COMT_GUARD_RL=1): sampling them is a format failure with a -1 reward,
        # so the policy gets a real push-down on them instead of an unseen probability drift
        self._comt_stop_id = self.tokenizer.convert_tokens_to_ids("<|endoftext|>")
        if not hasattr(self, "_comt_forbidden_ids"):
            tid = self.tokenizer.convert_tokens_to_ids
            self._comt_forbidden_ids = {i for i in (tid(t) for t in ("<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>",
                                        "<|depth_start|>", "<|depth_pad|>", "<|depth_end|>", "<|visual_token|>", "<point_pad>"))
                                        if i is not None and i != self.tokenizer.unk_token_id}
        for k in keys:
            reward_extra_info[k] = [0.0] * n
        reward_extra_info["comt_mask_path"] = [""] * n
        reward_extra_info["comt_target_path"] = [""] * n      # per-image v80 teacher targets (actor CoMT losses)
        reward_extra_info["comt_image"] = [""] * n
        reward_extra_info["svc_status"] = ["noreq"] * n      # v2.21: grounding-service status per row (dumped with the rollouts)
        reward_extra_info["svc_attempts"] = [0.0] * n
        reward_extra_info["svc_error"] = [""] * n
        root = self.comt.get("image_root", "")
        want_targets = bool(self.comt.get("targets", False))
        v24 = bool(self.comt.get("v24", False)) and version == 2   # count-aware coverage + pointer check (grounding_v2)
        items, idx = [], []
        for i in comt_vlen:
            ei = data[i].non_tensor_batch.get("extra_info", {}) or {}
            imgs = ei.get("images") or []
            if not imgs:
                continue
            paths = [p if os.path.isabs(p) else os.path.join(root, p) for p in imgs]
            img = paths[0]
            reward_extra_info["comt_image"][i] = "|".join(paths)   # v2.7: every image, '|'-joined (actor splits)
            if SPAN_RE["sam"].search(comt_raw[i]) is None and not (want_targets and SPAN_TOK_ANY.search(comt_raw[i])) \
                    and not (v24 and "<point>" in comt_raw[i]):
                continue
            q = str(ei.get("question") or "")
            items.append({"key": uuid.uuid4().hex, "text": comt_raw[i], "image": img, "images": paths, "question": q}); idx.append(i)
        results = {}
        if items:
            res_list, meta = self._comt_post(items, want_targets, version, v24)   # v2.21 (was: one post, warning on failure)
            for j, i in enumerate(idx):
                reward_extra_info["svc_status"][i] = meta["status"][j]
                reward_extra_info["svc_attempts"][i] = float(meta["attempts"][j])
                reward_extra_info["svc_error"][i] = meta["error"][j]
                if res_list[j] is not None:
                    results[i] = res_list[j]
        resp_ids = data.batch["responses"]
        for i in comt_vlen:
            res = results.get(i, {"grounded": [], "dup": [], "mask_path": ""})
            domain = data[i].non_tensor_batch.get("ability", "")
            ei = data[i].non_tensor_batch.get("extra_info", {}) or {}
            n_img = max(1, len(ei.get("images") or []))
            ids_i = set(resp_ids[i, : comt_vlen[i]].tolist())
            n_forbidden = len(ids_i & self._comt_forbidden_ids)
            # the RL guard ends a repetition loop with a forced <|endoftext|>: score it like a response that hit the cap
            forced_stop = int(resp_ids[i, comt_vlen[i] - 1].item()) == self._comt_stop_id
            fmt_ok = n_forbidden == 0 and not forced_stop   # v2.11: grounding credit no longer needs f; it needs a clean finish
            if version == 2:
                g, info = reward_v2(comt_raw[i], domain, res, fmt_ok, (comt_correct or {}).get(i, False), n_img=n_img,
                                    lam_e=float(self.comt.get("lam_e", LAM_E_DEFAULT)),
                                    explore_always=bool(self.comt.get("explore_always", False)),
                                    lam_d=float(self.comt.get("lam_d", 0.0)),
                                    explore_cap=int(self.comt.get("explore_cap", 1)),
                                    explore_step=float(self.comt.get("explore_step", 0.5)),
                                    lam_p=float(self.comt.get("lam_p", 0.0)),
                                    lam_c=float(self.comt.get("lam_c", 0.0)),
                                    lam_pn=float(self.comt.get("lam_pn", 0.0)),
                                    lam_empty=float(self.comt.get("lam_empty", 0.0)),
                                    lam_empty_bad=float(self.comt.get("lam_empty_bad", 0.0)),
                                    gt=data[i].non_tensor_batch.get("reward_model", {}).get("ground_truth"),
                                    bind_global=bool(self.comt.get("bind_global", False)),      # v2.12 opt-in rules (launcher
                                    dup_free=int(self.comt.get("dup_free", 0)),                 # BIND_GLOBAL / DUP_FREE /
                                    empty_nophrase=bool(self.comt.get("empty_nophrase", False)),  # EMPTY_NOPHRASE)
                                    zero_gt_contra=bool(self.comt.get("zero_gt_contra", False)),   # v2.13 (ZERO_GT_CONTRA /
                                    first_span_miss=int(self.comt.get("first_span_miss", 0)),      # FIRST_SPAN_MISS / LAM_ABS)
                                    lam_abs=float(self.comt.get("lam_abs", 0.0)),
                                    blind_cap=int(self.comt.get("blind_cap", 0)),                  # v2.14 (BLIND_CAP)
                                    gdino_per_image=bool(self.comt.get("gdino_per_image", False)),  # v2.15 (GDINO_PER_IMAGE)
                                    question=str(ei.get("question") or ""),                          # v2.16: zero_gt_contra on plain
                                    zero_gt_plain_only=bool(self.comt.get("zero_gt_plain_only", False)),   # counts only (ZERO_GT_CONTRA=plain)
                                    blind_ok=(not bool(self.comt.get("blind_sources", False)))                # v2.17 (BLIND_SOURCES): no blind cap
                                             or blind_source_ok(data[i].non_tensor_batch.get("data_source")),  # on rendered/synthetic sources
                                    pt_junk_cap=int(self.comt.get("pt_junk_cap", 0)),                              # v2.19 (PT_JUNK_CAP /
                                    blind_any_answer=bool(self.comt.get("blind_any_answer", False)),               # BLIND_ANY)
                                    sam_split=bool(self.comt.get("sam_split", False)),                            # v2.20 (SAM_SPLIT /
                                    use_cap=int(self.comt.get("use_cap", 3)),                                     # USE_CAP)
                                    split_keep_global=bool(self.comt.get("split_keep_global", False)),          # v2.22 (SPLIT_KEEP_GLOBAL): SAM quality/coverage back in the global reward
                                    **{k: float(self.comt[k]) for k in ("lam_g", "rho_min", "lam_l", "lam_j") if k in self.comt})
            else:
                g, info = reward_from_flags(comt_raw[i], domain, res["grounded"], res["dup"], fmt_ok)
            info["n_forbidden"] = n_forbidden
            info["forced_stop"] = int(forced_stop)
            if self._lp is not None:
                if n_forbidden or forced_stop:   # not a clean finish: the flat unfinished reward replaces everything (no grounding term either)
                    g = 0.0
                    reward_tensor[i, comt_vlen[i] - 1] = self._lp["unfinished_reward"]
                    self._log_length(reward_extra_info, i, 1.0, self._length_budget(domain), True)
                else:
                    reward_tensor[i, comt_vlen[i] - 1] += g
            else:
                if n_forbidden:
                    g -= 1.0
                if forced_stop:   # same as the length cap: full overlong penalty (-1) + truncation penalty
                    g -= 1.0 + float(getattr(self, "truncation_penalty", 0.5) or 0.5)
                reward_tensor[i, comt_vlen[i] - 1] += g
            for k in keys:
                reward_extra_info[k][i] = info[k]
            reward_extra_info["comt_mask_path"][i] = res.get("mask_path", "")
            reward_extra_info["comt_target_path"][i] = res.get("target_path", "")
