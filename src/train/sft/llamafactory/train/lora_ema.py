# src/llamafactory/train/utils/lora_ema.py
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
from transformers import TrainerCallback, TrainerControl, TrainerState, TrainingArguments


def _as_bool(x: str, default: bool = False) -> bool:
    if x is None:
        return default
    x = x.strip().lower()
    return x in ("1", "true", "yes", "y", "on")

class LoraEmaCallback(TrainerCallback):
    """
    LoRA-only EMA for HuggingFace Trainer-compatible loops.
    Tracks trainable (requires_grad=True) parameters only.
    Swaps to EMA weights during evaluation and saving.
    """

    def __init__(self, finetuning_args, *, enabled: bool | None = None):
        # 1) enable switch
        self.enabled = bool(
            enabled if enabled is not None else getattr(finetuning_args, "use_lora_ema", False)
        )

        # 2) hyperparams (with robust defaults)
        self.decay = float(getattr(finetuning_args, "lora_ema_decay", 0.999))
        self.update_after_step = int(getattr(finetuning_args, "lora_ema_update_after_step", 0))
        self.update_every = int(getattr(finetuning_args, "lora_ema_update_every", 1))

        # 3) storage choices
        self.cpu_offload = bool(getattr(finetuning_args, "lora_ema_cpu_offload", True))
        self.fp32_shadow = bool(getattr(finetuning_args, "lora_ema_fp32_shadow", True))

        # 4) when to swap
        self.apply_on_eval = bool(getattr(finetuning_args, "lora_ema_apply_on_eval", True))
        self.apply_on_save = bool(getattr(finetuning_args, "lora_ema_apply_on_save", True))

        # 5) internal states
        self._ema = {}      # name -> shadow tensor
        self._backup = {}   # name -> original tensor (for swap back)
        self._initialized = False
        self._applied_eval = False
        self._applied_save = False

        # 6) basic sanity checks (fail fast, but don’t crash unless truly invalid)
        if not (0.0 < self.decay < 1.0):
            raise ValueError(f"lora_ema_decay must be in (0, 1), got {self.decay}.")
        if self.update_every < 1:
            raise ValueError(f"lora_ema_update_every must be >= 1, got {self.update_every}.")
        if self.update_after_step < 0:
            raise ValueError(f"lora_ema_update_after_step must be >= 0, got {self.update_after_step}.")
        

    def _iter_trainable_named_params(self, model):
        # Trainer may wrap model (e.g., DDP); named_parameters still works.
        for n, p in model.named_parameters():
            if p.requires_grad and p.data is not None:
                yield n, p

    def _shadow_device_dtype(self, param: torch.Tensor) -> Tuple[torch.device, torch.dtype]:
        dev = torch.device("cpu") if self.cpu_offload else param.device
        dt = torch.float32 if self.fp32_shadow else param.dtype
        return dev, dt

    @torch.no_grad()
    def _init_ema(self, model):
        self._ema.clear()
        for n, p in self._iter_trainable_named_params(model):
            dev, dt = self._shadow_device_dtype(p)
            self._ema[n] = p.detach().to(device=dev, dtype=dt, copy=True)
        self._initialized = True

    @torch.no_grad()
    def _update_ema(self, model):
        d = self.decay
        for n, p in self._iter_trainable_named_params(model):
            if n not in self._ema:
                # handle cases where new trainable params appear (rare)
                dev, dt = self._shadow_device_dtype(p)
                self._ema[n] = p.detach().to(device=dev, dtype=dt, copy=True)
                continue

            src = p.detach()
            # move src to shadow space
            dev, dt = self._shadow_device_dtype(p)
            src = src.to(device=dev, dtype=dt)

            ema = self._ema[n]
            ema.mul_(d).add_(src, alpha=(1.0 - d))

    @torch.no_grad()
    def _apply_ema_to_model(self, model):
        self._backup.clear()
        for n, p in self._iter_trainable_named_params(model):
            if n not in self._ema:
                continue
            self._backup[n] = p.detach().clone()
            # copy EMA -> param (match param device/dtype)
            p.data.copy_(self._ema[n].to(device=p.device, dtype=p.dtype))

    @torch.no_grad()
    def _restore_model(self, model):
        for n, p in self._iter_trainable_named_params(model):
            if n in self._backup:
                p.data.copy_(self._backup[n].to(device=p.device, dtype=p.dtype))
        self._backup.clear()

    # ---------------- HF Callback hooks ----------------

    def on_train_begin(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        if not self.enabled:
            return
        model = kwargs.get("model")
        if model is not None and not self._initialized:
            self._init_ema(model)

    def on_optimizer_step(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        # Most correct place: called exactly when optimizer.step() happens.
        if not self.enabled:
            return
        if state.global_step < self.update_after_step:
            return
        if (state.global_step % self.update_every) != 0:
            return
        model = kwargs.get("model")
        if model is None:
            return
        if not self._initialized:
            self._init_ema(model)
        self._update_ema(model)

    def on_step_begin(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        """
        SELF-HEAL for the on_save/on_save_end split: HuggingFace's CallbackHandler does NOT dispatch
        `on_save_end` (verified: transformers has no such hook), so if `apply_on_save` swapped EMA weights
        into the live model during on_save, they were NEVER restored -> training silently continued on the
        (undertrained) EMA weights until the next save clobbered them again. That corrupted v73_ema:
        loss spiked to ~11 one step after every save_steps checkpoint. Restore here, at the top of the next
        step, before any forward/backward runs. No-op when nothing is pending (the common case).
        """
        if not self.enabled or not self._applied_save:
            return
        model = kwargs.get("model")
        if model is not None:
            self._restore_model(model)
        self._applied_save = False

    def on_step_end(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        """
        Backward-compat fallback: some trainer versions may not call on_optimizer_step.
        If on_optimizer_step is called, this becomes redundant but harmless if update_every is large.
        """
        if not self.enabled:
            return
        if hasattr(state, "_lora_ema_updated_at") and state._lora_ema_updated_at == state.global_step:
            return

        # Conservative: update here too, but mark to avoid double-update same step.
        if state.global_step < self.update_after_step:
            return
        if (state.global_step % self.update_every) != 0:
            return
        model = kwargs.get("model")
        if model is None:
            return
        if not self._initialized:
            self._init_ema(model)
        self._update_ema(model)
        state._lora_ema_updated_at = state.global_step

    def on_evaluate(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        if not self.enabled or not self._initialized or not self.apply_on_eval:
            return
        model = kwargs.get("model")
        if model is None:
            return
        self._apply_ema_to_model(model)
        self._applied_eval = True

    def on_evaluate_end(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        if not self.enabled or not self._applied_eval:
            return
        model = kwargs.get("model")
        if model is None:
            return
        self._restore_model(model)
        self._applied_eval = False

    def on_save(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        if not self.enabled or not self._initialized or not self.apply_on_save:
            return
        model = kwargs.get("model")
        if model is None:
            return
        self._apply_ema_to_model(model)
        self._applied_save = True

    def on_save_end(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        if not self.enabled or not self._applied_save:
            return
        model = kwargs.get("model")
        if model is None:
            return
        self._restore_model(model)
        self._applied_save = False
