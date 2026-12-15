# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright 2023-2024 SGLang Team
# Copyright 2025 ModelBest Inc. and/or its affiliates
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
"""
Single Process Actor
"""

import itertools
import logging
import os
from types import SimpleNamespace
from typing import List, Tuple

import numpy as np
import torch
from torch import nn
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

import verl.utils.torch_functional as verl_F
from verl import DataProto
from verl.trainer.ppo.core_algos import (
    agg_loss,
    compute_crpo_group_weights,
    compute_crpo_grpo_loss,
    compute_crpo_token_stats,
    compute_policy_loss,
    kl_penalty,
)
from verl.utils.debug import GPUMemoryLogger
from verl.utils.device import get_device_name, get_torch_device, is_cuda_available, is_npu_available
from verl.utils.fsdp_utils import FSDPModule, fsdp2_clip_grad_norm_
from verl.utils.py_functional import append_to_dict
from verl.utils.seqlen_balancing import get_reverse_idx, rearrange_micro_batches
from verl.utils.torch_functional import logprobs_from_logits
from verl.utils.ulysses import gather_outpus_and_unpad, get_ulysses_sequence_parallel_group, ulysses_pad, ulysses_pad_and_slice_inputs
from verl.workers.actor import BasePPOActor

if is_cuda_available:
    from flash_attn.bert_padding import index_first_axis, pad_input, rearrange, unpad_input
elif is_npu_available:
    from transformers.integrations.npu_flash_attention import index_first_axis, pad_input, rearrange, unpad_input


__all__ = ["DataParallelPPOActor", "TrustRegionTeacher"]

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


class TrustRegionTeacher(nn.Module):
    """Trust-region teacher that interpolates between reference and student logits."""

    def __init__(self, ref_module: nn.Module, student_module: nn.Module, mix_coef: float) -> None:
        super().__init__()
        self.ref_module = ref_module
        self.student_module = student_module
        self.mix_coef = float(mix_coef)

    def forward(self, *args, **kwargs):
        ref_out = self.ref_module(*args, **kwargs)
        student_out = self.student_module(*args, **kwargs)
        ref_logits = ref_out.logits if hasattr(ref_out, "logits") else ref_out[0]
        student_logits = student_out.logits if hasattr(student_out, "logits") else student_out[0]
        logits = torch.lerp(ref_logits, student_logits, self.mix_coef)
        return SimpleNamespace(logits=logits)


def _crpo_check_groups_on_rank(uids: np.ndarray) -> None:
    """Fail if the rollouts of one prompt are spread over several data-parallel ranks."""
    local_uids = set(uids.tolist())
    sp_group = get_ulysses_sequence_parallel_group()
    owner = torch.distributed.get_global_rank(sp_group, 0) if sp_group is not None else torch.distributed.get_rank()
    gathered = [None] * torch.distributed.get_world_size()
    torch.distributed.all_gather_object(gathered, (owner, local_uids))
    for rank, (rank_owner, rank_uids) in enumerate(gathered):
        # Only actual sequence-parallel peers may hold the same rollout groups.
        if rank_owner != owner and rank_uids & local_uids:
            raise RuntimeError(
                f"CRPO needs all rollouts of a prompt on one data-parallel rank, but rank {torch.distributed.get_rank()} "
                f"shares uids with rank {rank}. Keep trainer.balance_batch enabled and make data.train_batch_size a "
                f"multiple of the data-parallel size."
            )


def _crpo_group_mini_batches(uids: np.ndarray, mini_batch_size: int) -> List[np.ndarray]:
    """Split the local samples into mini-batches of exactly ``mini_batch_size`` samples made of whole groups."""
    groups = {}
    for i, uid in enumerate(uids):
        groups.setdefault(uid, []).append(i)

    mini_batches, current = [], []
    for indices in groups.values():
        current.extend(indices)
        if len(current) == mini_batch_size:
            mini_batches.append(np.asarray(current))
            current = []
        elif len(current) > mini_batch_size:
            break
    if current or len(mini_batches) * mini_batch_size != len(uids):
        raise ValueError(
            f"CRPO needs every mini-batch to hold whole rollout groups, but {len(uids)} local samples with group sizes "
            f"{sorted({len(g) for g in groups.values()})} cannot be split into mini-batches of {mini_batch_size}. "
            f"Make actor.ppo_mini_batch_size (in prompts) a multiple of the data-parallel size."
        )
    return mini_batches


class DataParallelPPOActor(BasePPOActor):
    def __init__(self, config, actor_module: nn.Module, actor_optimizer: torch.optim.Optimizer = None):
        """When optimizer is None, it is Reference Policy"""
        super().__init__(config)
        self.actor_module = actor_module
        self.actor_optimizer = actor_optimizer

        # Teacher module for CRPO mode - will be assigned externally by fsdp_workers
        self.teacher_module = None

        self.use_remove_padding = self.config.get("use_remove_padding", False)
        if torch.distributed.get_rank() == 0:
            print(f"Actor use_remove_padding={self.use_remove_padding}")
        self.use_fused_kernels = self.config.get("use_fused_kernels", False)
        if torch.distributed.get_rank() == 0:
            print(f"Actor use_fused_kernels={self.use_fused_kernels}")

        self.ulysses_sequence_parallel_size = self.config.ulysses_sequence_parallel_size
        self.use_ulysses_sp = self.ulysses_sequence_parallel_size > 1

        self.compute_entropy_from_logits = (
            torch.compile(verl_F.entropy_from_logits, dynamic=True)
            if self.config.get("use_torch_compile", True)  #  use torch compile by default
            else verl_F.entropy_from_logits
        )
        self.device_name = get_device_name()

    def _forward_micro_batch(
        self, micro_batch, temperature, calculate_entropy=False, distill_topk=None, topk_indices=None,
        module=None, return_distribution=False,
    ) -> Tuple[torch.Tensor, ...]:
        """Return entropy and action log probabilities, optionally with a distribution.

        Distributions use the student's top-K support when requested, or the full
        vocabulary when ``distill_topk`` and ``topk_indices`` are both None. The
        full-vocabulary path returns None for indices and never materializes them.
        """
        use_distribution = return_distribution or distill_topk is not None or topk_indices is not None
        if use_distribution and self.use_fused_kernels:
            raise ValueError("CRPO distribution log probabilities require use_fused_kernels=False.")
        if distill_topk is not None and distill_topk <= 0:
            raise ValueError("distillation_topk must be positive or None for the full vocabulary.")
        model = self.actor_module if module is None else module
        response_length = micro_batch["responses"].size(-1)
        multi_modal_inputs = {}
        if "multi_modal_inputs" in micro_batch:
            for key in micro_batch["multi_modal_inputs"][0]:
                multi_modal_inputs[key] = torch.cat([inputs[key] for inputs in micro_batch["multi_modal_inputs"]], dim=0)

        def distribution(logits, support):
            if support is not None:
                selected = logits.gather(-1, support)
            elif distill_topk is not None:
                selected, support = logits.topk(min(distill_topk, logits.size(-1)), dim=-1)
            else:
                return logits.log_softmax(-1), None
            return selected - logits.logsumexp(-1, keepdim=True), support

        with torch.autocast(device_type=self.device_name, dtype=torch.bfloat16):
            input_ids = micro_batch["input_ids"]
            batch_size, seqlen = input_ids.shape
            attention_mask = micro_batch["attention_mask"]
            position_ids = micro_batch["position_ids"]
            entropy = None
            distribution_log_probs = None
            support = topk_indices
            if position_ids.dim() == 3:  # qwen2vl mrope
                position_ids = position_ids.transpose(0, 1)

            if self.use_remove_padding:
                input_ids_rmpad, indices, *_ = unpad_input(input_ids.unsqueeze(-1), attention_mask)
                input_ids_rmpad = input_ids_rmpad.transpose(0, 1)
                # Unpad positions in the same order as tokens to align rotary embeddings.
                if position_ids.dim() == 3:
                    position_ids_rmpad = index_first_axis(rearrange(position_ids, "c b s ... -> (b s) c ..."), indices).transpose(0, 1).unsqueeze(1)
                else:
                    position_ids_rmpad = index_first_axis(rearrange(position_ids.unsqueeze(-1), "b s ... -> (b s) ..."), indices).transpose(0, 1)
                input_ids_rmpad_rolled = torch.roll(input_ids_rmpad, shifts=-1, dims=1)

                if support is not None:
                    full_support = support.new_zeros((batch_size, seqlen, support.size(-1)))
                    full_support[:, -response_length - 1 : -1] = support
                    support = index_first_axis(rearrange(full_support, "b s k -> (b s) k"), indices)
                    if self.use_ulysses_sp:
                        # Teacher contexts may have different lengths; slice the supplied
                        # student support in this forward's unpadded token coordinates.
                        support, _, _ = ulysses_pad_and_slice_inputs(
                            support.transpose(0, 1), sp_size=self.ulysses_sequence_parallel_size,
                        )
                        support = support.transpose(0, 1)

                if self.use_ulysses_sp:
                    if "multi_modal_inputs" in micro_batch:
                        # Multimodal models slice their inputs after embedding.
                        input_ids_rmpad, position_ids_rmpad, pad_size = ulysses_pad(
                            input_ids_rmpad, position_ids_rmpad=position_ids_rmpad,
                            sp_size=self.ulysses_sequence_parallel_size,
                        )
                    else:
                        input_ids_rmpad, position_ids_rmpad, pad_size = ulysses_pad_and_slice_inputs(
                            input_ids_rmpad, position_ids_rmpad=position_ids_rmpad,
                            sp_size=self.ulysses_sequence_parallel_size,
                        )
                    input_ids_rmpad_rolled, _, _ = ulysses_pad_and_slice_inputs(
                        input_ids_rmpad_rolled, sp_size=self.ulysses_sequence_parallel_size,
                    )
                input_ids_rmpad_rolled = input_ids_rmpad_rolled.squeeze(0)
                extra_args = {"temperature": temperature} if self.use_fused_kernels else {}
                output = model(
                    input_ids=input_ids_rmpad, attention_mask=None, position_ids=position_ids_rmpad,
                    **multi_modal_inputs, use_cache=False, **extra_args,
                )
                if self.use_fused_kernels:
                    log_probs = output.log_probs.squeeze(0)
                    entropy_rmpad = output.entropy.squeeze(0)
                else:
                    logits = output.logits.squeeze(0)
                    if use_distribution:
                        logits = logits.to(torch.promote_types(logits.dtype, torch.float32))
                    if temperature != 1.0:
                        logits.div_(temperature)
                    if use_distribution:
                        distribution_log_probs, support = distribution(logits, support)
                    if use_distribution and support is None:
                        log_probs = distribution_log_probs.gather(-1, input_ids_rmpad_rolled.unsqueeze(-1)).squeeze(-1)
                    else:
                        log_probs = logprobs_from_logits(
                            logits, input_ids_rmpad_rolled,
                            inplace_backward=not (calculate_entropy or use_distribution),
                        )
                    if calculate_entropy:
                        entropy_rmpad = (
                            self.compute_entropy_from_logits(logits)
                            if not self.config.get("entropy_checkpointing", False)
                            else torch.utils.checkpoint.checkpoint(self.compute_entropy_from_logits, logits)
                        )

                if self.use_ulysses_sp:
                    log_probs = gather_outpus_and_unpad(log_probs, gather_dim=0, unpad_dim=0, padding_size=pad_size)
                    if calculate_entropy:
                        entropy_rmpad = gather_outpus_and_unpad(entropy_rmpad, gather_dim=0, unpad_dim=0, padding_size=pad_size)
                    if use_distribution:
                        distribution_log_probs = gather_outpus_and_unpad(distribution_log_probs, gather_dim=0, unpad_dim=0, padding_size=pad_size)
                        if support is not None:
                            support = gather_outpus_and_unpad(support, gather_dim=0, unpad_dim=0, padding_size=pad_size)

                def restore(tensor):
                    return pad_input(tensor, indices=indices, batch=batch_size, seqlen=seqlen)[:, -response_length - 1 : -1]

                log_probs = restore(log_probs.unsqueeze(-1)).squeeze(-1)
                if calculate_entropy:
                    entropy = restore(entropy_rmpad.unsqueeze(-1)).squeeze(-1)
                if use_distribution:
                    distribution_log_probs = restore(distribution_log_probs)
                    if support is not None:
                        support = restore(support)
            else:
                extra_args = {"temperature": temperature} if self.use_fused_kernels else {}
                output = model(
                    input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                    **multi_modal_inputs, use_cache=False, **extra_args,
                )
                if self.use_fused_kernels:
                    log_probs = output.log_probs[:, -response_length - 1 : -1]
                    entropy = output.entropy[:, -response_length - 1 : -1]
                else:
                    logits = output.logits[:, -response_length - 1 : -1]
                    if use_distribution:
                        # Normalize low-precision logits in fp32, retaining float64 inputs.
                        logits = logits.to(torch.promote_types(logits.dtype, torch.float32))
                    if temperature != 1.0:
                        logits.div_(temperature)
                    if use_distribution:
                        distribution_log_probs, support = distribution(logits, support)
                    if use_distribution and support is None:
                        log_probs = distribution_log_probs.gather(-1, micro_batch["responses"].unsqueeze(-1)).squeeze(-1)
                    else:
                        log_probs = logprobs_from_logits(
                            logits, micro_batch["responses"],
                            inplace_backward=not (calculate_entropy or use_distribution),
                        )
                    if calculate_entropy:
                        entropy = (
                            self.compute_entropy_from_logits(logits)
                            if not self.config.get("entropy_checkpointing", False)
                            else torch.utils.checkpoint.checkpoint(self.compute_entropy_from_logits, logits)
                        )
            if use_distribution:
                return entropy, log_probs, distribution_log_probs, support
            return entropy, log_probs

    def _optimizer_step(self):
        assert self.config.grad_clip is not None

        if isinstance(self.actor_module, FSDP):
            grad_norm = self.actor_module.clip_grad_norm_(max_norm=self.config.grad_clip)
        elif isinstance(self.actor_module, FSDPModule):
            grad_norm = fsdp2_clip_grad_norm_(self.actor_module.parameters(), max_norm=self.config.grad_clip)
        else:
            grad_norm = torch.nn.utils.clip_grad_norm_(self.actor_module.parameters(), max_norm=self.config.grad_clip)

        # if grad_norm is not finite, skip the update
        if not torch.isfinite(grad_norm):
            print(f"WARN: rank {torch.distributed.get_rank()} grad_norm is not finite: {grad_norm}")
            self.actor_optimizer.zero_grad()
        else:
            self.actor_optimizer.step()
        return grad_norm

    @GPUMemoryLogger(role="dp actor", logger=logger)
    def compute_log_prob(self, data: DataProto, calculate_entropy=False) -> torch.Tensor:
        """Compute the log probability of the responses given input_ids, attention_mask and position_ids

        Args:
            data (DataProto): a DataProto containing keys

                ``input_ids``: tensor of shape [batch_size, sequence_length]. torch.int64. Note that input_ids is the
                concatenation of prompt and response. Note that ``sequence_length = prompt_length + response_length``.

                ``attention_mask``: tensor of shape [batch_size, sequence_length]. torch.int64.

                ``position_ids``: tensor of shape [batch_size, sequence_length]. torch.int64.

                ``responses``:  tensor of shape [batch_size, response_length]. torch.int64.

        Returns:
            torch.Tensor: the log_prob tensor
        """
        # set to eval
        self.actor_module.eval()

        micro_batch_size = data.meta_info["micro_batch_size"]
        temperature = data.meta_info["temperature"]  # temperature must be in the data.meta_info to avoid silent error
        use_dynamic_bsz = data.meta_info["use_dynamic_bsz"]

        select_keys = ["responses", "input_ids", "attention_mask", "position_ids"]
        batch = data.select(batch_keys=select_keys).batch
        has_multi_modal_inputs = "multi_modal_inputs" in data.non_tensor_batch.keys()

        if use_dynamic_bsz:
            max_token_len = data.meta_info["max_token_len"] * self.ulysses_sequence_parallel_size
            micro_batches, indices = rearrange_micro_batches(batch=batch, max_token_len=max_token_len)
            if has_multi_modal_inputs:
                selected = data.select(select_keys, ["multi_modal_inputs"])
                micro_batches = [selected.select_idxs(idx) for idx in indices]
        elif has_multi_modal_inputs:
            selected = data.select(select_keys, ["multi_modal_inputs"])
            micro_batches = [selected.select_idxs(list(range(start, min(start + micro_batch_size, len(data))))) for start in range(0, len(data), micro_batch_size)]
        else:
            micro_batches = batch.split(micro_batch_size)

        log_probs_lst = []
        entropy_lst = []
        for micro_batch in micro_batches:
            if isinstance(micro_batch, DataProto):
                micro_batch = {**micro_batch.batch, **micro_batch.non_tensor_batch}
            with torch.no_grad():
                entropy, log_probs = self._forward_micro_batch(micro_batch, temperature=temperature, calculate_entropy=calculate_entropy)
            log_probs_lst.append(log_probs)
            if calculate_entropy:
                entropy_lst.append(entropy)

        log_probs = torch.concat(log_probs_lst, dim=0)
        entropys = None
        if calculate_entropy:
            entropys = torch.concat(entropy_lst, dim=0)
        if use_dynamic_bsz:
            indices = list(itertools.chain.from_iterable(indices))
            assert len(indices) == log_probs.size(0), f"{len(indices)} vs. {log_probs.size()}"
            revert_indices = torch.tensor(get_reverse_idx(indices), dtype=torch.long, device=log_probs.device)
            log_probs = log_probs[revert_indices]
            if calculate_entropy:
                entropys = entropys[revert_indices]

        return log_probs, entropys

    def _update_teacher(self):
        """Update teacher model weights via EMA. Only called when loss_mode=crpo."""
        crpo_cfg = self.config.get("crpo", {})
        if not crpo_cfg:
            return
        teacher_regularization = crpo_cfg.get("teacher_regularization", "ema")
        if teacher_regularization != "ema":
            return
        update_rate = crpo_cfg.get("teacher_update_rate", 0.05)
        if update_rate == 0.0:
            return
        if self.teacher_module is None or self.teacher_module is self.actor_module:
            return
        with torch.no_grad():
            for teacher_param, student_param in zip(
                self.teacher_module.parameters(),
                self.actor_module.parameters(),
            ):
                student_data = student_param.data.to(device=teacher_param.device)
                teacher_param.data.mul_(1.0 - update_rate).add_(student_data, alpha=update_rate)

    @GPUMemoryLogger(role="dp actor", logger=logger)
    def update_policy(self, data: DataProto):
        loss_mode = self.config.get("policy_loss", {}).get("loss_mode", "vanilla")
        crpo_enabled = loss_mode == "crpo"
        if crpo_enabled:
            required = {"teacher_input_ids", "teacher_attention_mask", "teacher_position_ids"}
            missing = required.difference(data.batch.keys())
            if "uid" not in data.non_tensor_batch:
                missing.add("uid")
            if missing:
                raise ValueError(f"CRPO requires teacher context and rollout groups; missing: {', '.join(sorted(missing))}.")
            if self.teacher_module is None:
                raise ValueError("CRPO requires an initialized teacher_module.")
            return self._update_policy_crpo(data)

        self.actor_module.train()

        temperature = data.meta_info["temperature"]
        multi_turn = data.meta_info.get("multi_turn", False)

        select_keys = ["responses", "input_ids", "attention_mask", "position_ids", "old_log_probs", "advantages"]
        if multi_turn or "loss_mask" in data.batch.keys():
            select_keys.append("loss_mask")
        if self.config.use_kl_loss:
            select_keys.append("ref_log_prob")

        has_multi_modal_inputs = "multi_modal_inputs" in data.non_tensor_batch.keys()

        non_tensor_select_keys = []
        if has_multi_modal_inputs:
            non_tensor_select_keys.append("multi_modal_inputs")

        if non_tensor_select_keys:
            num_mini_batches = data.batch.batch_size[0] // self.config.ppo_mini_batch_size
            dataloader = data.select(select_keys, non_tensor_select_keys).chunk(num_mini_batches)
        else:
            batch = data.select(batch_keys=select_keys).batch
            dataloader = batch.split(self.config.ppo_mini_batch_size)

        metrics = {}
        for epoch in range(self.config.ppo_epochs):
            for batch_idx, mini_batch in enumerate(dataloader):
                if has_multi_modal_inputs:
                    self.gradient_accumulation = self.config.ppo_mini_batch_size // self.config.ppo_micro_batch_size_per_gpu
                    num_micro_batches = mini_batch.batch.batch_size[0] // self.config.ppo_micro_batch_size_per_gpu
                    micro_batches = mini_batch.chunk(num_micro_batches)
                elif self.config.use_dynamic_bsz:
                    max_token_len = self.config.ppo_max_token_len_per_gpu * self.ulysses_sequence_parallel_size
                    if isinstance(mini_batch, DataProto):
                        micro_batches, _ = rearrange_micro_batches(batch=mini_batch.batch, max_token_len=max_token_len)
                    else:
                        micro_batches, _ = rearrange_micro_batches(batch=mini_batch, max_token_len=max_token_len)
                else:
                    self.gradient_accumulation = self.config.ppo_mini_batch_size // self.config.ppo_micro_batch_size_per_gpu
                    if isinstance(mini_batch, DataProto):
                        micro_batches = mini_batch.batch.split(self.config.ppo_micro_batch_size_per_gpu)
                    else:
                        micro_batches = mini_batch.split(self.config.ppo_micro_batch_size_per_gpu)

                self.actor_optimizer.zero_grad()

                for micro_data in micro_batches:
                    if isinstance(micro_data, DataProto):
                        micro_data = {**micro_data.batch.to(get_torch_device().current_device()), **micro_data.non_tensor_batch}
                    else:
                        micro_data = micro_data.to(get_torch_device().current_device())

                    responses = micro_data["responses"]
                    response_length = responses.size(1)
                    attention_mask = micro_data["attention_mask"]
                    if multi_turn or "loss_mask" in micro_data.keys():
                        response_mask = micro_data["loss_mask"][:, -response_length:]
                    else:
                        response_mask = attention_mask[:, -response_length:]

                    old_log_prob = micro_data["old_log_probs"]
                    advantages = micro_data["advantages"]
                    micro_bs = responses.size(0)

                    clip_ratio = self.config.clip_ratio
                    clip_ratio_low = self.config.clip_ratio_low if self.config.clip_ratio_low is not None else clip_ratio
                    clip_ratio_high = self.config.clip_ratio_high if self.config.clip_ratio_high is not None else clip_ratio
                    clip_ratio_c = self.config.get("clip_ratio_c", 3.0)
                    entropy_coeff = self.config.entropy_coeff
                    loss_agg_mode = self.config.loss_agg_mode

                    calculate_entropy = entropy_coeff != 0
                    entropy, log_prob = self._forward_micro_batch(micro_batch=micro_data, temperature=temperature, calculate_entropy=calculate_entropy)

                    pg_loss, pg_clipfrac, ppo_kl, pg_clipfrac_lower = compute_policy_loss(
                        old_log_prob=old_log_prob, log_prob=log_prob, advantages=advantages,
                        response_mask=response_mask, cliprange=clip_ratio,
                        cliprange_low=clip_ratio_low, cliprange_high=clip_ratio_high,
                        clip_ratio_c=clip_ratio_c, loss_agg_mode=loss_agg_mode,
                    )

                    if calculate_entropy:
                        entropy_loss = agg_loss(loss_mat=entropy, loss_mask=response_mask, loss_agg_mode=loss_agg_mode)
                        policy_loss = pg_loss - entropy_loss * entropy_coeff
                    else:
                        policy_loss = pg_loss

                    if self.config.use_kl_loss:
                        ref_log_prob = micro_data["ref_log_prob"]
                        kld = kl_penalty(logprob=log_prob, ref_logprob=ref_log_prob, kl_penalty=self.config.kl_loss_type)
                        kl_loss = agg_loss(loss_mat=kld, loss_mask=response_mask, loss_agg_mode=loss_agg_mode)
                        policy_loss = policy_loss + kl_loss * self.config.kl_loss_coef
                        metrics["actor/kl_loss"] = kl_loss.detach().item()
                        metrics["actor/kl_coef"] = self.config.kl_loss_coef

                    step_metrics = {
                        "actor/pg_loss": pg_loss.detach().item(),
                        "actor/pg_clipfrac": pg_clipfrac.detach().item(),
                        "actor/ppo_kl": ppo_kl.detach().item(),
                        "actor/pg_clipfrac_lower": pg_clipfrac_lower.detach().item(),
                    }

                    if self.config.use_dynamic_bsz:
                        loss = policy_loss * (micro_bs / self.config.ppo_mini_batch_size)
                    else:
                        loss = policy_loss / self.gradient_accumulation
                    loss.backward()

                    append_to_dict(metrics, step_metrics)

                grad_norm = self._optimizer_step()
                append_to_dict(metrics, {"actor/grad_norm": grad_norm.detach().item()})
        self.actor_optimizer.zero_grad()
        return metrics

    def _crpo_teacher_forward(self, micro_data, temperature, student_topk_indices):
        teacher_micro_batch = {
            "input_ids": micro_data["teacher_input_ids"],
            "attention_mask": micro_data["teacher_attention_mask"],
            "position_ids": micro_data["teacher_position_ids"],
            "responses": micro_data["responses"],
        }
        if "multi_modal_inputs" in micro_data:
            teacher_micro_batch["multi_modal_inputs"] = micro_data["multi_modal_inputs"]
        student_training = self.actor_module.training
        self.teacher_module.eval()
        try:
            with torch.no_grad():
                _, _, teacher_distribution, _ = self._forward_micro_batch(
                    micro_batch=teacher_micro_batch, temperature=temperature,
                    topk_indices=student_topk_indices, module=self.teacher_module, return_distribution=True,
                )
        finally:
            # A trust-region teacher also contains the live student module.
            self.actor_module.train(student_training)
        return teacher_distribution

    def _update_policy_crpo(self, data: DataProto):
        """Evaluate complete groups, then backpropagate their detached KL coefficients.

        Replay each micro-batch's RNG state in the gradient pass so its dropout
        matches the judging pass. Keeping the student in train mode preserves
        transformer gradient checkpointing. Teacher evaluation disables dropout.
        """
        self.teacher_module.eval()
        self.actor_module.train()
        temperature = data.meta_info["temperature"]
        multi_turn = data.meta_info.get("multi_turn", False)
        crpo_cfg = self.config.get("crpo", {})
        distill_topk = crpo_cfg.get("distillation_topk", None)
        add_tail = crpo_cfg.get("distillation_add_tail", True)
        combine_grpo = crpo_cfg.get("combine_grpo", False)
        crpo_weight = crpo_cfg.get("crpo_weight", 1.0) if combine_grpo else 1.0
        grpo_weight = crpo_cfg.get("grpo_weight", 1.0)
        entropy_coeff = self.config.entropy_coeff
        loss_agg_mode = self.config.loss_agg_mode
        if loss_agg_mode not in {"token-mean", "seq-mean-token-sum", "seq-mean-token-mean", "seq-mean-token-sum-norm"}:
            raise ValueError(f"Invalid loss_agg_mode: {loss_agg_mode}")
        calculate_entropy = entropy_coeff != 0
        device = next(self.actor_module.parameters()).device
        world_size = torch.distributed.get_world_size()

        select_keys = [
            "responses", "input_ids", "attention_mask", "position_ids", "old_log_probs", "advantages",
            "teacher_input_ids", "teacher_attention_mask", "teacher_position_ids",
        ]
        if multi_turn or "loss_mask" in data.batch:
            select_keys.append("loss_mask")
        if "self_distillation_mask" in data.batch:
            select_keys.append("self_distillation_mask")
        has_multi_modal_inputs = "multi_modal_inputs" in data.non_tensor_batch
        non_tensor_select_keys = ["uid"] + (["multi_modal_inputs"] if has_multi_modal_inputs else [])
        data = data.select(select_keys, non_tensor_select_keys)
        uids = data.non_tensor_batch["uid"]
        _crpo_check_groups_on_rank(uids)
        mini_batch_indices = _crpo_group_mini_batches(uids, self.config.ppo_mini_batch_size)

        def to_device(micro_data):
            if isinstance(micro_data, DataProto):
                return {**micro_data.batch.to(device), **micro_data.non_tensor_batch}
            return micro_data.to(device)

        metrics = {}
        for epoch in range(self.config.ppo_epochs):
            for mini_idx in mini_batch_indices:
                mini_batch = data.select_idxs(mini_idx)
                mini_size = len(mini_batch)
                group_index = torch.as_tensor(np.unique(mini_batch.non_tensor_batch["uid"], return_inverse=True)[1], device=device)
                if self.config.use_dynamic_bsz:
                    max_token_len = self.config.ppo_max_token_len_per_gpu * self.ulysses_sequence_parallel_size
                    token_cost = torch.maximum(
                        mini_batch.batch["attention_mask"].sum(-1), mini_batch.batch["teacher_attention_mask"].sum(-1),
                    )
                    micro_batches, micro_indices = rearrange_micro_batches(
                        batch=mini_batch.batch, max_token_len=max_token_len, seq_len_effective=token_cost,
                    )
                    if has_multi_modal_inputs:
                        micro_batches = [mini_batch.select_idxs(idx) for idx in micro_indices]
                elif has_multi_modal_inputs:
                    micro_size = self.config.ppo_micro_batch_size_per_gpu
                    micro_indices = [np.arange(start, min(start + micro_size, mini_size)) for start in range(0, mini_size, micro_size)]
                    micro_batches = [mini_batch.select_idxs(idx) for idx in micro_indices]
                else:
                    micro_size = self.config.ppo_micro_batch_size_per_gpu
                    micro_batches = mini_batch.batch.split(micro_size)
                    micro_indices = [np.arange(start, min(start + micro_size, mini_size)) for start in range(0, mini_size, micro_size)]
                micro_indices = [torch.as_tensor(np.asarray(idx), dtype=torch.long, device=device) for idx in micro_indices]

                responses = mini_batch.batch["responses"].to(device)
                response_length = responses.size(1)
                mask_key = "loss_mask" if multi_turn or "loss_mask" in mini_batch.batch else "attention_mask"
                response_mask = mini_batch.batch[mask_key][:, -response_length:].to(device)
                crpo_mask = response_mask.float()
                if "self_distillation_mask" in mini_batch.batch:
                    crpo_mask = crpo_mask * mini_batch.batch["self_distillation_mask"].to(device).unsqueeze(1)

                # The first pass holds only token statistics and cached teacher targets.
                kl = student_entropy = teacher_entropy = None
                teacher_cache = []
                rng_states = []
                with torch.no_grad():
                    for micro_data, idx in zip(micro_batches, micro_indices):
                        micro_data = to_device(micro_data)
                        rng_states.append((torch.get_rng_state(), None if device.type == "cpu" else get_torch_device().get_rng_state(device)))
                        _, _, student_distribution, student_support = self._forward_micro_batch(
                            micro_batch=micro_data, temperature=temperature,
                            distill_topk=distill_topk, return_distribution=True,
                        )
                        teacher_distribution = self._crpo_teacher_forward(micro_data, temperature, student_support)
                        micro_kl, micro_student_entropy, micro_teacher_entropy = compute_crpo_token_stats(
                            student_distribution, teacher_distribution, add_tail=add_tail,
                        )
                        if kl is None:
                            kl = micro_kl.new_zeros(responses.shape)
                            student_entropy = torch.zeros_like(kl)
                            teacher_entropy = torch.zeros_like(kl)
                        kl[idx] = micro_kl
                        student_entropy[idx] = micro_student_entropy
                        teacher_entropy[idx] = micro_teacher_entropy
                        teacher_cache.append((None if student_support is None else student_support.cpu(), teacher_distribution.cpu()))

                kl_grad, crpo_stats = compute_crpo_group_weights(kl, student_entropy - teacher_entropy, crpo_mask, group_index, crpo_cfg)
                global_stats = torch.tensor(
                    [crpo_stats["num_groups"], crpo_stats["loss_sum"].item(), response_mask.sum().item(), mini_size, torch.count_nonzero(kl_grad).item()],
                    dtype=torch.float64, device=device,
                )
                torch.distributed.all_reduce(global_stats)
                global_groups, global_loss_sum, global_tokens, global_samples, global_kl_grad = global_stats.tolist()
                # FSDP averages gradients. Counting repeated SP peers in both the
                # numerator and denominator cancels their duplicated samples.
                kl_grad = kl_grad * (world_size / global_groups if global_groups > 0 else 0.0)
                crpo_loss_value = global_loss_sum / global_groups if global_groups > 0 else 0.0
                valid_mask = crpo_mask > 0
                mini_metrics = {
                    "crpo/crpo_loss": crpo_loss_value,
                    "crpo/positive_ratio": crpo_stats["num_positive"] / max(crpo_stats["num_valid"], 1),
                    "crpo/num_active_groups": crpo_stats["num_groups"],
                    "crpo/temperature": crpo_cfg.get("temperature", 0.1),
                    "crpo/entropy_deviation_threshold": crpo_cfg.get("entropy_deviation_threshold", 0.3),
                }
                if valid_mask.any():
                    mini_metrics["crpo/student_entropy"] = student_entropy[valid_mask].mean().item()
                    mini_metrics["crpo/teacher_entropy"] = teacher_entropy[valid_mask].mean().item()
                    mini_metrics["crpo/mean_entropy_deviation"] = (student_entropy - teacher_entropy)[valid_mask].mean().item()

                self.actor_optimizer.zero_grad()
                has_objective = (crpo_weight != 0 and global_kl_grad > 0) or (
                    global_tokens > 0 and ((combine_grpo and grpo_weight != 0) or calculate_entropy)
                )
                if not has_objective:
                    # Adam momentum and weight decay must not move either model on
                    # a batch whose standalone contrastive objective is constant.
                    mini_metrics["actor/crpo_loss"] = crpo_weight * crpo_loss_value
                    mini_metrics["crpo/total_loss"] = crpo_weight * crpo_loss_value
                    append_to_dict(metrics, mini_metrics)
                    continue

                sample_loss_value = 0.0
                for micro_data, idx, (student_support, teacher_distribution), (cpu_rng, device_rng) in zip(micro_batches, micro_indices, teacher_cache, rng_states):
                    micro_data = to_device(micro_data)
                    student_support = None if student_support is None else student_support.to(device)
                    teacher_distribution = teacher_distribution.to(device)
                    # fork_rng preserves the progression from the judging pass;
                    # recomputation does not consume a second set of dropout draws.
                    with torch.random.fork_rng(devices=[] if device.type == "cpu" else [device], device_type="cuda" if device.type == "cpu" else device.type):
                        torch.set_rng_state(cpu_rng)
                        if device_rng is not None:
                            get_torch_device().set_rng_state(device_rng, device)
                        entropy, log_prob, student_distribution, _ = self._forward_micro_batch(
                            micro_batch=micro_data, temperature=temperature, calculate_entropy=calculate_entropy,
                            topk_indices=student_support, return_distribution=True,
                        )
                    micro_kl, _, _ = compute_crpo_token_stats(student_distribution, teacher_distribution, add_tail=add_tail)
                    micro_mask = valid_mask[idx]
                    loss = crpo_weight * (micro_kl[micro_mask] * kl_grad[idx][micro_mask]).sum()
                    micro_response_mask = response_mask[idx]
                    old_log_prob = micro_data["old_log_probs"]
                    token_count = micro_response_mask.sum().item()
                    if token_count > 0:
                        # Empty sequences contribute zero to sequence means. Remove
                        # them before reducing, but keep them in the global divisor.
                        rows = micro_response_mask.sum(-1) > 0 if loss_agg_mode == "seq-mean-token-mean" else slice(None)
                        sample_mask = micro_response_mask[rows]
                        if loss_agg_mode == "token-mean":
                            sample_scale = world_size * token_count / global_tokens
                        elif loss_agg_mode in {"seq-mean-token-sum", "seq-mean-token-mean"}:
                            sample_scale = world_size * sample_mask.size(0) / global_samples
                        else:
                            sample_scale = world_size / self.ulysses_sequence_parallel_size
                        if combine_grpo:
                            grpo_loss, grpo_metrics = compute_crpo_grpo_loss(
                                old_log_prob=old_log_prob[rows], log_prob=log_prob[rows], advantages=micro_data["advantages"][rows],
                                response_mask=sample_mask, crpo_config=crpo_cfg, loss_agg_mode=loss_agg_mode,
                            )
                            loss = loss + grpo_weight * grpo_loss * sample_scale
                            sample_loss_value += grpo_weight * grpo_loss.detach().item() * sample_scale
                            for key, value in grpo_metrics.items():
                                metric_scale = sample_scale if key == "crpo/grpo_loss" else world_size * token_count / global_tokens
                                mini_metrics[key] = mini_metrics.get(key, 0.0) + value * metric_scale
                        if calculate_entropy:
                            entropy_agg = agg_loss(loss_mat=entropy[rows], loss_mask=sample_mask, loss_agg_mode=loss_agg_mode)
                            loss = loss - entropy_coeff * entropy_agg * sample_scale
                            entropy_value = entropy_agg.detach().item() * sample_scale
                            sample_loss_value -= entropy_coeff * entropy_value
                            mini_metrics["actor/entropy"] = mini_metrics.get("actor/entropy", 0.0) + entropy_value
                        with torch.no_grad():
                            log_ratio = log_prob - old_log_prob
                            ratio = log_ratio.exp()
                            approx_kl = (ratio - 1) - log_ratio
                            clipped = (ratio > (1 + self.config.clip_ratio)) | (ratio < (1 - self.config.clip_ratio))
                            token_scale = world_size / global_tokens
                            for key, values in (("actor/ppo_kl", approx_kl), ("actor/pg_clipfrac", clipped.float())):
                                mini_metrics[key] = mini_metrics.get(key, 0.0) + (values * micro_response_mask).sum().item() * token_scale
                    loss.backward()

                grad_norm = self._optimizer_step()
                if torch.isfinite(grad_norm).item():
                    self._update_teacher()
                mini_metrics["actor/grad_norm"] = grad_norm.detach().item()
                mini_metrics["actor/crpo_loss"] = crpo_weight * crpo_loss_value + sample_loss_value
                mini_metrics["crpo/total_loss"] = mini_metrics["actor/crpo_loss"]
                append_to_dict(metrics, mini_metrics)

        self.actor_optimizer.zero_grad()
        return metrics
