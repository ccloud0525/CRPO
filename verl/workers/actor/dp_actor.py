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
from typing import List, Optional, Tuple

import numpy as np
import torch
import copy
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
from verl.utils.ulysses import gather_outpus_and_unpad, ulysses_pad, ulysses_pad_and_slice_inputs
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
    gathered = [None] * torch.distributed.get_world_size()
    torch.distributed.all_gather_object(gathered, sorted(local_uids))
    for rank, rank_uids in enumerate(gathered):
        rank_uids = set(rank_uids)
        # sequence-parallel peers hold identical data
        if rank_uids != local_uids and rank_uids & local_uids:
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

    def _forward_micro_batch(self, micro_batch, temperature, calculate_entropy=False, distill_topk=None, topk_indices=None, module=None) -> Tuple[torch.Tensor, ...]:
        """
        Returns:
            (entropy, log_probs) when distill_topk is None
            (entropy, log_probs, topk_log_probs, topk_indices) when distill_topk is set
              - topk_log_probs: (bs, response_len, k)
              - topk_indices: (bs, response_len, k)
        """
        use_topk = distill_topk is not None or topk_indices is not None
        model = module or self.actor_module
        response_length = micro_batch["responses"].size(-1)
        multi_modal_inputs = {}
        if "multi_modal_inputs" in micro_batch.keys():
            for key in micro_batch["multi_modal_inputs"][0].keys():
                multi_modal_inputs[key] = torch.cat([inputs[key] for inputs in micro_batch["multi_modal_inputs"]], dim=0)

        with torch.autocast(device_type=self.device_name, dtype=torch.bfloat16):
            input_ids = micro_batch["input_ids"]
            batch_size, seqlen = input_ids.shape
            attention_mask = micro_batch["attention_mask"]
            position_ids = micro_batch["position_ids"]
            entropy = None
            topk_log_probs = None
            topk_indices_input = topk_indices
            topk_indices = None
            if position_ids.dim() == 3:  # qwen2vl mrope
                position_ids = position_ids.transpose(0, 1)  # (bsz, 3, seqlen) -> (3, bsz, seqlen)

            if self.use_remove_padding:
                input_ids_rmpad, indices, *_ = unpad_input(input_ids.unsqueeze(-1), attention_mask)  # input_ids_rmpad (total_nnz, ...)
                input_ids_rmpad = input_ids_rmpad.transpose(0, 1)  # (1, total_nnz)

                # unpad the position_ids to align the rotary
                if position_ids.dim() == 3:
                    position_ids_rmpad = index_first_axis(rearrange(position_ids, "c b s ... -> (b s) c ..."), indices).transpose(0, 1).unsqueeze(1)  # (3, bsz, seqlen) -> (3, 1, bsz * seqlen)
                else:
                    position_ids_rmpad = index_first_axis(rearrange(position_ids.unsqueeze(-1), "b s ... -> (b s) ..."), indices).transpose(0, 1)

                # for compute the log_prob
                input_ids_rmpad_rolled = torch.roll(input_ids_rmpad, shifts=-1, dims=1)  # (1, total_nnz)

                # pad and slice the inputs if sp > 1
                if self.use_ulysses_sp:
                    is_vlm_model = "multi_modal_inputs" in micro_batch
                    if is_vlm_model:
                        # vlm model's inputs will be sliced after embedding
                        input_ids_rmpad, position_ids_rmpad, pad_size = ulysses_pad(
                            input_ids_rmpad,
                            position_ids_rmpad=position_ids_rmpad,
                            sp_size=self.ulysses_sequence_parallel_size,
                        )
                    else:
                        input_ids_rmpad, position_ids_rmpad, pad_size = ulysses_pad_and_slice_inputs(
                            input_ids_rmpad,
                            position_ids_rmpad=position_ids_rmpad,
                            sp_size=self.ulysses_sequence_parallel_size,
                        )
                    input_ids_rmpad_rolled, _, _ = ulysses_pad_and_slice_inputs(
                        input_ids_rmpad_rolled,
                        position_ids_rmpad=None,
                        sp_size=self.ulysses_sequence_parallel_size,
                    )

                input_ids_rmpad_rolled = input_ids_rmpad_rolled.squeeze(0)  # ((total_nnz / sp) + pad)

                # only pass input_ids and position_ids to enable flash_attn_varlen
                extra_args = {}
                if self.use_fused_kernels:
                    extra_args["temperature"] = temperature

                output = model(
                    input_ids=input_ids_rmpad,
                    attention_mask=None,
                    position_ids=position_ids_rmpad,
                    **multi_modal_inputs,
                    use_cache=False,
                    **extra_args,
                )  # prevent model thinks we are generating

                if self.use_fused_kernels:
                    log_probs = output.log_probs.squeeze(0)  # (total_nnz,)
                    entropy_rmpad = output.entropy.squeeze(0)  # (total_nnz,)

                else:
                    logits_rmpad = output.logits.squeeze(0)  # (total_nnz, vocab_size)
                    logits_rmpad.div_(temperature)

                    # the in-place backward overwrites logits_rmpad, which entropy and top-k still read
                    inplace_backward = not (calculate_entropy or use_topk)
                    log_probs = logprobs_from_logits(
                        logits=logits_rmpad,
                        labels=input_ids_rmpad_rolled,
                        inplace_backward=inplace_backward,
                    )

                    # compute entropy
                    if calculate_entropy:
                        entropy_rmpad = (
                            self.compute_entropy_from_logits(logits_rmpad)
                            if not self.config.get("entropy_checkpointing", False)
                            else torch.utils.checkpoint.checkpoint(self.compute_entropy_from_logits, logits_rmpad)
                        )

                    # compute topk in rmpad space (memory efficient)
                    if use_topk:
                        if topk_indices_input is not None:
                            # Pad topk_indices to full [batch, seqlen, k] then rmpad
                            topk = topk_indices_input.size(-1)
                            full_topk_indices = torch.zeros(
                                batch_size, seqlen, topk,
                                device=topk_indices_input.device, dtype=topk_indices_input.dtype,
                            )
                            full_topk_indices[:, -response_length - 1 : -1, :] = topk_indices_input
                            topk_indices_rmpad = index_first_axis(
                                rearrange(full_topk_indices, "b s k -> (b s) k"), indices
                            )
                            topk_logits_rmpad = torch.gather(logits_rmpad, dim=-1, index=topk_indices_rmpad)
                        else:
                            topk = min(distill_topk, logits_rmpad.shape[-1])
                            topk_logits_rmpad, topk_indices_rmpad = torch.topk(logits_rmpad, topk, dim=-1)
                        logsumexp_rmpad = torch.logsumexp(logits_rmpad, dim=-1, keepdim=True)
                        topk_logps_rmpad = topk_logits_rmpad - logsumexp_rmpad

                # gather log_prob if sp > 1
                if self.use_ulysses_sp:
                    # gather and unpad for the ulysses sp
                    log_probs = gather_outpus_and_unpad(
                        log_probs,
                        gather_dim=0,
                        unpad_dim=0,
                        padding_size=pad_size,
                    )
                    if calculate_entropy:
                        entropy_rmpad = gather_outpus_and_unpad(
                            entropy_rmpad,
                            gather_dim=0,
                            unpad_dim=0,
                            padding_size=pad_size,
                        )
                    if use_topk:
                        topk_logps_rmpad = gather_outpus_and_unpad(
                            topk_logps_rmpad,
                            gather_dim=0,
                            unpad_dim=0,
                            padding_size=pad_size,
                        )
                        topk_indices_rmpad = gather_outpus_and_unpad(
                            topk_indices_rmpad,
                            gather_dim=0,
                            unpad_dim=0,
                            padding_size=pad_size,
                        )

                # pad back to (bsz, seqlen)
                if calculate_entropy:
                    full_entropy = pad_input(
                        hidden_states=entropy_rmpad.unsqueeze(-1),
                        indices=indices,
                        batch=batch_size,
                        seqlen=seqlen,
                    )
                full_log_probs = pad_input(
                    hidden_states=log_probs.unsqueeze(-1),
                    indices=indices,
                    batch=batch_size,
                    seqlen=seqlen,
                )
                if use_topk:
                    full_topk_logps = pad_input(
                        hidden_states=topk_logps_rmpad,
                        indices=indices,
                        batch=batch_size,
                        seqlen=seqlen,
                    )
                    full_topk_indices = pad_input(
                        hidden_states=topk_indices_rmpad.float(),
                        indices=indices,
                        batch=batch_size,
                        seqlen=seqlen,
                    )

                # only return response part:
                if calculate_entropy:
                    entropy = full_entropy.squeeze(-1)[:, -response_length - 1 : -1]  # (bsz, response_length)
                log_probs = full_log_probs.squeeze(-1)[:, -response_length - 1 : -1]  # (bsz, response_length)
                if use_topk:
                    topk_log_probs = full_topk_logps[:, -response_length - 1 : -1, :]
                    topk_indices = full_topk_indices[:, -response_length - 1 : -1, :].long()

            else:  # not using rmpad and no ulysses sp
                extra_args = {}
                if self.use_fused_kernels:
                    extra_args["temperature"] = temperature
                output = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    **multi_modal_inputs,
                    use_cache=False,
                    **extra_args,
                )  # prevent model thinks we are generating

                if self.use_fused_kernels:
                    log_probs = output.log_probs[:, -response_length - 1 : -1]
                    entropy = output.entropy[:, -response_length - 1 : -1]  # (bsz, response_length)

                else:
                    logits = output.logits

                    logits.div_(temperature)
                    logits = logits[:, -response_length - 1 : -1, :]  # (bsz, response_length, vocab_size)
                    log_probs = logprobs_from_logits(
                        logits,
                        micro_batch["responses"],
                        inplace_backward=not (calculate_entropy or use_topk),
                    )
                    if use_topk:
                        if topk_indices_input is not None:
                            topk_logits = torch.gather(logits, dim=-1, index=topk_indices_input)
                            topk_indices = topk_indices_input
                        else:
                            topk = min(distill_topk, logits.size(-1))
                            topk_logits, topk_indices = torch.topk(logits, topk, dim=-1)
                        logsumexp = torch.logsumexp(logits, dim=-1, keepdim=True)
                        topk_log_probs = topk_logits - logsumexp
                    if calculate_entropy:
                        if not self.config.get("entropy_checkpointing", False):
                            entropy = verl_F.entropy_from_logits(logits)  # (bsz, response_length)
                        else:
                            entropy = torch.utils.checkpoint.checkpoint(verl_F.entropy_from_logits, logits)

            if use_topk:
                return entropy, log_probs, topk_log_probs, topk_indices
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

        if has_multi_modal_inputs:
            num_micro_batches = data.batch.batch_size[0] // micro_batch_size
            non_tensor_select_keys = ["multi_modal_inputs"]
            micro_batches = data.select(select_keys, non_tensor_select_keys).chunk(num_micro_batches)
        elif use_dynamic_bsz:
            # split using dynamic bsz
            max_token_len = data.meta_info["max_token_len"] * self.ulysses_sequence_parallel_size
            micro_batches, indices = rearrange_micro_batches(batch=batch, max_token_len=max_token_len)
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
            revert_indices = torch.tensor(get_reverse_idx(indices), dtype=torch.long)
            log_probs = log_probs[revert_indices]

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
        if crpo_enabled and "teacher_input_ids" in data.batch.keys() and "uid" in data.non_tensor_batch.keys():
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
        did_update = False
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
                if torch.isfinite(grad_norm).item():
                    did_update = True
                append_to_dict(metrics, {"actor/grad_norm": grad_norm.detach().item()})

        if crpo_enabled and did_update:
            self._update_teacher()
        self.actor_optimizer.zero_grad()
        return metrics

    def _crpo_teacher_forward(self, micro_data, temperature, student_topk_indices):
        teacher_module = self.teacher_module if self.teacher_module is not None else self.actor_module
        teacher_micro_batch = {
            "input_ids": micro_data["teacher_input_ids"],
            "attention_mask": micro_data["teacher_attention_mask"],
            "position_ids": micro_data["teacher_position_ids"],
            "responses": micro_data["responses"],
        }
        with torch.no_grad():
            teacher_result = self._forward_micro_batch(
                micro_batch=teacher_micro_batch, temperature=temperature, calculate_entropy=False,
                topk_indices=student_topk_indices, module=teacher_module,
            )
        if student_topk_indices is not None:
            _, teacher_log_probs, teacher_topk_log_probs, _ = teacher_result
        else:
            _, teacher_log_probs = teacher_result
            teacher_topk_log_probs = None
        return teacher_log_probs, teacher_topk_log_probs

    def _update_policy_crpo(self, data: DataProto):
        """CRPO update with the contrastive loss computed over complete rollout groups.

        The Bottom-p% partition and the InfoNCE denominator couple all positions of a group, while a group is
        spread over several micro-batches. Every mini-batch therefore holds whole groups and runs two passes: a
        no-grad pass evaluates KL and entropies of all its samples and turns them into d(loss)/d(KL) with
        compute_crpo_group_weights, then a gradient pass backpropagates sum(d(loss)/d(KL) * KL) micro-batch by
        micro-batch, which gives exactly the gradient of the group-level loss.
        """
        self.actor_module.train()

        temperature = data.meta_info["temperature"]
        multi_turn = data.meta_info.get("multi_turn", False)
        crpo_cfg = self.config.get("crpo", {})
        distill_topk = crpo_cfg.get("distillation_topk", None)
        combine_grpo = crpo_cfg.get("combine_grpo", False)
        crpo_weight = crpo_cfg.get("crpo_weight", 1.0)
        grpo_weight = crpo_cfg.get("grpo_weight", 1.0)
        clip_ratio = self.config.clip_ratio
        entropy_coeff = self.config.entropy_coeff
        loss_agg_mode = self.config.loss_agg_mode
        calculate_entropy = entropy_coeff != 0
        device = get_torch_device().current_device()
        world_size = torch.distributed.get_world_size()

        select_keys = [
            "responses", "input_ids", "attention_mask", "position_ids", "old_log_probs", "advantages",
            "teacher_input_ids", "teacher_attention_mask", "teacher_position_ids",
        ]
        if multi_turn or "loss_mask" in data.batch.keys():
            select_keys.append("loss_mask")
        if "self_distillation_mask" in data.batch.keys():
            select_keys.append("self_distillation_mask")
        has_multi_modal_inputs = "multi_modal_inputs" in data.non_tensor_batch.keys()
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
        did_update = False
        for epoch in range(self.config.ppo_epochs):
            for mini_idx in mini_batch_indices:
                mini_batch = data.select_idxs(mini_idx)
                mini_size = len(mini_batch)
                group_index = torch.as_tensor(np.unique(mini_batch.non_tensor_batch["uid"], return_inverse=True)[1], device=device)

                if has_multi_modal_inputs:
                    num_micro_batches = mini_size // self.config.ppo_micro_batch_size_per_gpu
                    micro_batches = mini_batch.chunk(num_micro_batches)
                    micro_indices = np.array_split(np.arange(mini_size), num_micro_batches)
                elif self.config.use_dynamic_bsz:
                    max_token_len = self.config.ppo_max_token_len_per_gpu * self.ulysses_sequence_parallel_size
                    micro_batches, micro_indices = rearrange_micro_batches(batch=mini_batch.batch, max_token_len=max_token_len)
                else:
                    micro_size = self.config.ppo_micro_batch_size_per_gpu
                    micro_batches = mini_batch.batch.split(micro_size)
                    micro_indices = [np.arange(start, min(start + micro_size, mini_size)) for start in range(0, mini_size, micro_size)]
                micro_indices = [torch.as_tensor(np.asarray(idx), dtype=torch.long, device=device) for idx in micro_indices]

                responses = mini_batch.batch["responses"].to(device)
                response_length = responses.size(1)
                if multi_turn or "loss_mask" in mini_batch.batch.keys():
                    response_mask = mini_batch.batch["loss_mask"][:, -response_length:].to(device)
                else:
                    response_mask = mini_batch.batch["attention_mask"][:, -response_length:].to(device)
                crpo_mask = response_mask.float()
                if "self_distillation_mask" in mini_batch.batch.keys():
                    crpo_mask = crpo_mask * mini_batch.batch["self_distillation_mask"].to(device).unsqueeze(1)

                # pass 1: per-token KL and entropies of the whole mini-batch
                kl = torch.zeros(responses.shape, dtype=torch.float32, device=device)
                student_entropy = torch.zeros_like(kl)
                teacher_entropy = torch.zeros_like(kl)
                teacher_cache = []
                with torch.no_grad():
                    for micro_data, idx in zip(micro_batches, micro_indices):
                        micro_data = to_device(micro_data)
                        if distill_topk is not None:
                            _, log_prob, student_topk_log_probs, student_topk_indices = self._forward_micro_batch(
                                micro_batch=micro_data, temperature=temperature, distill_topk=distill_topk,
                            )
                        else:
                            _, log_prob = self._forward_micro_batch(micro_batch=micro_data, temperature=temperature)
                            student_topk_log_probs, student_topk_indices = None, None
                        teacher_log_probs, teacher_topk_log_probs = self._crpo_teacher_forward(micro_data, temperature, student_topk_indices)
                        micro_kl, micro_student_entropy, micro_teacher_entropy = compute_crpo_token_stats(
                            crpo_cfg, log_prob, teacher_log_probs, student_topk_log_probs, teacher_topk_log_probs,
                        )
                        kl[idx] = micro_kl.float()
                        student_entropy[idx] = micro_student_entropy.float()
                        teacher_entropy[idx] = micro_teacher_entropy.float()
                        teacher_cache.append(tuple(
                            None if t is None else t.cpu() for t in (student_topk_indices, teacher_log_probs, teacher_topk_log_probs)
                        ))

                kl_grad, crpo_stats = compute_crpo_group_weights(kl, student_entropy - teacher_entropy, crpo_mask, group_index, crpo_cfg)
                global_stats = torch.tensor([crpo_stats["num_groups"], crpo_stats["loss_sum"].item()], dtype=torch.float64, device=device)
                torch.distributed.all_reduce(global_stats)
                global_groups, global_loss_sum = global_stats.tolist()
                # FSDP averages gradients over all ranks, so this makes the update the mean over all groups;
                # sequence-parallel peers count their shared groups alike, which cancels out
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
                append_to_dict(metrics, mini_metrics)

                # pass 2: backpropagate sum(kl_grad * KL) plus the per-sample terms
                self.actor_optimizer.zero_grad()
                for micro_data, idx, cached in zip(micro_batches, micro_indices, teacher_cache):
                    micro_data = to_device(micro_data)
                    student_topk_indices, teacher_log_probs, teacher_topk_log_probs = (
                        None if t is None else t.to(device) for t in cached
                    )
                    if student_topk_indices is not None:
                        entropy, log_prob, student_topk_log_probs, _ = self._forward_micro_batch(
                            micro_batch=micro_data, temperature=temperature,
                            calculate_entropy=calculate_entropy, topk_indices=student_topk_indices,
                        )
                    else:
                        entropy, log_prob = self._forward_micro_batch(
                            micro_batch=micro_data, temperature=temperature, calculate_entropy=calculate_entropy,
                        )
                        student_topk_log_probs = None
                    micro_kl, _, _ = compute_crpo_token_stats(
                        crpo_cfg, log_prob, teacher_log_probs, student_topk_log_probs, teacher_topk_log_probs,
                    )
                    micro_mask = valid_mask[idx]
                    crpo_loss = (micro_kl[micro_mask].float() * kl_grad[idx][micro_mask]).sum()

                    micro_response_mask = response_mask[idx]
                    old_log_prob = micro_data["old_log_probs"]
                    sample_loss = torch.zeros((), dtype=torch.float32, device=device)
                    total_loss_value = crpo_weight * crpo_loss_value
                    if combine_grpo:
                        grpo_loss, grpo_metrics = compute_crpo_grpo_loss(
                            old_log_prob=old_log_prob, log_prob=log_prob, advantages=micro_data["advantages"],
                            response_mask=micro_response_mask, crpo_config=crpo_cfg,
                        )
                        sample_loss = sample_loss + grpo_weight * grpo_loss
                        total_loss_value += grpo_weight * grpo_metrics["crpo/grpo_loss"]
                        append_to_dict(metrics, grpo_metrics)
                    if calculate_entropy:
                        entropy_agg = agg_loss(loss_mat=entropy, loss_mask=micro_response_mask, loss_agg_mode=loss_agg_mode)
                        sample_loss = sample_loss - entropy_coeff * entropy_agg

                    loss = crpo_weight * crpo_loss + sample_loss * (idx.numel() / mini_size)
                    loss.backward()

                    with torch.no_grad():
                        ratio = torch.exp(log_prob - old_log_prob)
                        approx_kl = (ratio - 1) - (log_prob - old_log_prob)
                        ppo_kl = (approx_kl * micro_response_mask).sum() / micro_response_mask.sum()
                        clipped = (ratio > (1 + clip_ratio)) | (ratio < (1 - clip_ratio))
                        pg_clipfrac = (clipped.float() * micro_response_mask).sum() / micro_response_mask.sum()
                    step_metrics = {
                        "actor/crpo_loss": total_loss_value,
                        "crpo/total_loss": total_loss_value,
                        "actor/pg_clipfrac": pg_clipfrac.item(),
                        "actor/ppo_kl": ppo_kl.item(),
                    }
                    if calculate_entropy:
                        step_metrics["actor/entropy"] = entropy_agg.detach().item()
                    append_to_dict(metrics, step_metrics)

                grad_norm = self._optimizer_step()
                if torch.isfinite(grad_norm).item():
                    did_update = True
                append_to_dict(metrics, {"actor/grad_norm": grad_norm.detach().item()})

        if did_update:
            self._update_teacher()
        self.actor_optimizer.zero_grad()
        return metrics
