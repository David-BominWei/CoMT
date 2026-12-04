# Copyright 2025 HuggingFace Inc. and the LlamaFactory team.
#
# This code is inspired by the HuggingFace's transformers library.
# https://github.com/huggingface/transformers/blob/v4.40.0/src/transformers/trainer_seq2seq.py
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
import os
from types import MethodType
from typing import TYPE_CHECKING, Any, Optional, Union

import numpy as np
import torch
from transformers import Seq2SeqTrainer
from typing_extensions import override

from ...extras import logging
from ...extras.constants import IGNORE_INDEX
from ...extras.packages import is_transformers_version_greater_than
from ..callbacks import SaveProcessorCallback
from ..fp8_utils import configure_fp8_environment, verify_fp8_status
from ..trainer_utils import compute_think_weighted_ce_loss, create_custom_optimizer, create_custom_scheduler


if TYPE_CHECKING:
    from torch.utils.data import Dataset
    from transformers import PreTrainedTokenizer, ProcessorMixin
    from transformers.trainer import PredictionOutput

    from ...hparams import FinetuningArguments, ModelArguments


logger = logging.get_logger(__name__)

NEW_TOKENS = [
    "<SUMMARY>", "</SUMMARY>",
    "<CAPTION>", "</CAPTION>",
    "<REASONING>", "</REASONING>",
    "<CONCLUSION>", "</CONCLUSION>",
]

class CustomSeq2SeqTrainer(Seq2SeqTrainer):
    r"""Inherits Seq2SeqTrainer to compute generative metrics such as BLEU and ROUGE."""

    def __init__(
        self,
        finetuning_args: "FinetuningArguments",
        processor: Optional["ProcessorMixin"],
        model_args: Optional["ModelArguments"] = None,
        gen_kwargs: Optional[dict[str, Any]] = None,
        **kwargs,
    ) -> None:
        # Configure FP8 environment if enabled
        if model_args is not None and model_args.fp8:
            configure_fp8_environment(model_args)
        if is_transformers_version_greater_than("4.46"):
            kwargs["processing_class"] = kwargs.pop("tokenizer")
        else:
            self.processing_class: PreTrainedTokenizer = kwargs.get("tokenizer")

        super().__init__(**kwargs)
        if processor is not None:
            # avoid wrong loss under gradient accumulation
            # https://github.com/huggingface/transformers/pull/36044#issuecomment-2746657112
            self.model_accepts_loss_kwargs = False

        self.finetuning_args = finetuning_args
        if gen_kwargs is not None:
            # https://github.com/huggingface/transformers/blob/v4.45.0/src/transformers/trainer_seq2seq.py#L287
            self._gen_kwargs = gen_kwargs

        if processor is not None:
            self.add_callback(SaveProcessorCallback(processor))

        if finetuning_args.use_badam:
            from badam import BAdamCallback, clip_grad_norm_old_version  # type: ignore

            self.accelerator.clip_grad_norm_ = MethodType(clip_grad_norm_old_version, self.accelerator)
            self.add_callback(BAdamCallback)

        if finetuning_args.use_dft_loss:
            from ..trainer_utils import dft_loss_func

            self.compute_loss_func = dft_loss_func

        # Verify FP8 status after trainer initialization (accelerator should be available)
        if model_args is not None and model_args.fp8 and hasattr(self, "accelerator"):
            verify_fp8_status(self.accelerator, model_args)
            
        self._only_update_new_token_rows = getattr(finetuning_args, "apply_embed_lr", False)
        if self._only_update_new_token_rows:
            logger.info_rank0("CustomSeq2SeqTrainer: only updating new token rows in embedding/lm_head.")
        
        self._new_token_ids = None
        if self._only_update_new_token_rows:
            self._new_token_ids = self._build_new_token_ids()
            
    def _build_new_token_ids(self):
        """
        返回 shape [K] 的 LongTensor，内容是新增 tokens 的 ids。
        """
        tok = self.processing_class  # tokenizer
        ids = []
        for t in NEW_TOKENS:
            tid = tok.convert_tokens_to_ids(t)
            if tid is None or tid == tok.unk_token_id:
                raise ValueError(f"Token {t} not in tokenizer vocab (id={tid}).")
            ids.append(tid)
        # 先放 CPU，真正用的时候再搬到 device
        return torch.tensor(ids, dtype=torch.long)

    @staticmethod
    def _mask_grad_rows_(W: torch.Tensor, keep_ids: torch.Tensor):
        """
        原地把 W.grad 除 keep_ids 行之外全部清零。
        W: embedding / lm_head weight
        keep_ids: [K] long tensor on same device
        """
        if W is None or W.grad is None:
            return
        grad = W.grad
        # grad: [vocab, dim]
        mask = torch.zeros(grad.size(0), device=grad.device, dtype=torch.bool)
        mask[keep_ids] = True
        grad.mul_(mask.unsqueeze(1))

    def _apply_new_token_grad_mask_(self, model: torch.nn.Module):
        """
        只更新新增 token 对应的 embedding/lm_head 行，并对这些行的梯度做放大（等效更高 lr）。
        兼容 DDP / Deepspeed：先 unwrap 得到底层模型。
        """
        if not self._only_update_new_token_rows:
            return
        if self._new_token_ids is None:
            return

        # ===== 关键：unwrap DDP / DeepSpeed =====
        raw_model = model
        if hasattr(raw_model, "module"):  # DDP
            raw_model = raw_model.module
        # accelerate 提供的 unwrap（更通用），如果可用优先
        if hasattr(self, "accelerator") and self.accelerator is not None:
            try:
                raw_model = self.accelerator.unwrap_model(model)
            except Exception:
                pass

        device = next(raw_model.parameters()).device
        keep_ids = self._new_token_ids.to(device)

        grad_scale = float(getattr(self.finetuning_args, "new_token_grad_scale", 1.0))

        def _mask_and_scale_(W: torch.Tensor):
            if W is None or W.grad is None:
                return
            g = W.grad
            mask = torch.zeros(g.size(0), device=g.device, dtype=torch.bool)
            mask[keep_ids] = True
            g.mul_(mask.unsqueeze(1))
            if grad_scale != 1.0:
                g[keep_ids] *= grad_scale

        # input embeddings
        in_emb = raw_model.get_input_embeddings()
        if in_emb is not None and hasattr(in_emb, "weight"):
            _mask_and_scale_(in_emb.weight)

        # output embeddings (lm_head)
        out_emb = raw_model.get_output_embeddings()
        if out_emb is not None and hasattr(out_emb, "weight"):
            _mask_and_scale_(out_emb.weight)



    def training_step(self, model: torch.nn.Module, inputs: dict, *args, **kwargs) -> torch.Tensor:
        model.train()
        inputs = self._prepare_inputs(inputs)

        with self.compute_loss_context_manager():
            loss = self.compute_loss(model, inputs)

        if self.args.gradient_accumulation_steps > 1:
            loss = loss / self.args.gradient_accumulation_steps

        self.accelerator.backward(loss)
        self._apply_new_token_grad_mask_(model)
        return loss.detach()

    
    @override
    def create_optimizer(self) -> "torch.optim.Optimizer":
        if self.optimizer is None:
            self.optimizer = create_custom_optimizer(self.model, self.args, self.finetuning_args)
        return super().create_optimizer()

    @override
    def create_scheduler(
        self, num_training_steps: int, optimizer: Optional["torch.optim.Optimizer"] = None
    ) -> "torch.optim.lr_scheduler.LRScheduler":
        create_custom_scheduler(self.args, num_training_steps, optimizer)
        return super().create_scheduler(num_training_steps, optimizer)

    @override
    def _get_train_sampler(self, *args, **kwargs) -> Optional["torch.utils.data.Sampler"]:
        if self.finetuning_args.disable_shuffling:
            return torch.utils.data.SequentialSampler(self.train_dataset)

        return super()._get_train_sampler(*args, **kwargs)

    # def compute_loss(self, model, inputs, *args, **kwargs):
    #     return super().compute_loss(model, inputs, *args, **kwargs)
    @override
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        think_weight = float(getattr(self.finetuning_args, "think_output_weight", 1.0))
        outputs = model(**inputs)
        labels = inputs.get("labels", None)
        if labels is None:
            loss = outputs.loss if hasattr(outputs, "loss") and outputs.loss is not None else None
            if return_outputs:
                return loss, outputs
            return loss

        raw_loss = outputs.loss if hasattr(outputs, "loss") and outputs.loss is not None else None
        if think_weight >= 0.999 or not hasattr(outputs, "logits") or outputs.logits is None:
            loss = raw_loss
        else:
            loss = compute_think_weighted_ce_loss(
                outputs.logits,
                labels,
                self.processing_class,
                think_weight,
                ignore_index=IGNORE_INDEX,
            )

        if return_outputs:
            return loss, outputs
        return loss

    @override
    def prediction_step(
        self,
        model: "torch.nn.Module",
        inputs: dict[str, Union["torch.Tensor", Any]],
        prediction_loss_only: bool,
        ignore_keys: Optional[list[str]] = None,
        **gen_kwargs,
    ) -> tuple[Optional[float], Optional["torch.Tensor"], Optional["torch.Tensor"]]:
        r"""Remove the prompt part in the generated tokens.

        Subclass and override to inject custom behavior.
        """
        if self.args.predict_with_generate:  # do not pass labels to model when generate
            labels = inputs.pop("labels", None)
        else:
            labels = inputs.get("labels")

        loss, generated_tokens, _ = super().prediction_step(
            model, inputs, prediction_loss_only=prediction_loss_only, ignore_keys=ignore_keys, **gen_kwargs
        )
        if generated_tokens is not None and self.args.predict_with_generate:
            generated_tokens[:, : inputs["input_ids"].size(-1)] = self.processing_class.pad_token_id
            generated_tokens = generated_tokens.contiguous()

        return loss, generated_tokens, labels

    def save_predictions(
        self, dataset: "Dataset", predict_results: "PredictionOutput", skip_special_tokens: bool = True
    ) -> None:
        r"""Save model predictions to `output_dir`.

        A custom behavior that not contained in Seq2SeqTrainer.
        """
        if not self.is_world_process_zero():
            return

        output_prediction_file = os.path.join(self.args.output_dir, "generated_predictions.jsonl")
        logger.info_rank0(f"Saving prediction results to {output_prediction_file}")

        labels = np.where(
            predict_results.label_ids != IGNORE_INDEX, predict_results.label_ids, self.processing_class.pad_token_id
        )
        preds = np.where(
            predict_results.predictions != IGNORE_INDEX,
            predict_results.predictions,
            self.processing_class.pad_token_id,
        )

        for i in range(len(preds)):
            pad_len = np.nonzero(preds[i] != self.processing_class.pad_token_id)[0]
            if len(pad_len):  # move pad token to last
                preds[i] = np.concatenate((preds[i][pad_len[0] :], preds[i][: pad_len[0]]), axis=-1)

        decoded_inputs = self.processing_class.batch_decode(dataset["input_ids"], skip_special_tokens=False)
        decoded_preds = self.processing_class.batch_decode(preds, skip_special_tokens=skip_special_tokens)
        decoded_labels = self.processing_class.batch_decode(labels, skip_special_tokens=skip_special_tokens)

        with open(output_prediction_file, "w", encoding="utf-8") as f:
            for text, pred, label in zip(decoded_inputs, decoded_preds, decoded_labels):
                f.write(json.dumps({"prompt": text, "predict": pred, "label": label}, ensure_ascii=False) + "\n")
