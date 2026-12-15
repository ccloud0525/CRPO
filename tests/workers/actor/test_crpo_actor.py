# Copyright 2026
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0

"""Small real-model regressions for CRPO's two-pass actor update."""

from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from omegaconf import OmegaConf
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.checkpoint import checkpoint

from verl import DataProto
from verl.trainer.ppo.core_algos import compute_crpo_token_stats
from verl.utils.debug import performance
from verl.utils.seqlen_balancing import rearrange_micro_batches
from verl.utils.ulysses import get_ulysses_sequence_parallel_group, set_ulysses_sequence_parallel_group
from verl.workers.actor.dp_actor import DataParallelPPOActor, TrustRegionTeacher, _crpo_check_groups_on_rank


class TinyPolicy(nn.Module):
    """Token/position logits with real dropout and optional gradient checkpointing."""

    def __init__(self, dtype=torch.float64, dropout=0.0, shift=0.0, gradient_checkpointing=False):
        super().__init__()
        values = torch.arange(49, dtype=torch.float64).reshape(7, 7)
        self.embedding = nn.Embedding.from_pretrained((values.sin() * 0.6 + shift).to(dtype), freeze=False)
        self.position_bias = nn.Parameter(torch.linspace(-0.12, 0.15, 7, dtype=dtype))
        self.dropout = nn.Dropout(dropout)
        self.gradient_checkpointing = gradient_checkpointing
        self.calls = []

    def forward(self, input_ids, attention_mask=None, position_ids=None, **kwargs):
        logits = self.embedding(input_ids) + position_ids.unsqueeze(-1).to(self.position_bias.dtype) * self.position_bias
        if self.gradient_checkpointing and self.training:
            logits = checkpoint(self.dropout, logits, use_reentrant=False)
        else:
            logits = self.dropout(logits)
        self.calls.append((self.training, torch.is_grad_enabled(), input_ids.detach().clone(), logits.detach().clone()))
        return SimpleNamespace(logits=logits)


def make_config(micro_size=1, topk=3, combine=True, agg_mode="token-mean", dynamic=False, mini_size=4):
    return OmegaConf.create({
        "policy_loss": {"loss_mode": "crpo"},
        "crpo": {
            "distillation_topk": topk, "distillation_add_tail": True,
            "entropy_deviation_threshold": 0.3, "temperature": 0.7,
            "combine_grpo": combine, "crpo_weight": 0.8, "grpo_weight": 0.6,
            "grpo_clip_ratio": 0.2, "teacher_regularization": "ema", "teacher_update_rate": 0.0,
        },
        "use_remove_padding": False, "use_fused_kernels": False, "use_torch_compile": False,
        "ulysses_sequence_parallel_size": 1, "use_dynamic_bsz": dynamic,
        "ppo_mini_batch_size": mini_size, "ppo_micro_batch_size_per_gpu": micro_size,
        "ppo_max_token_len_per_gpu": 9, "ppo_epochs": 1, "grad_clip": 100.0,
        "clip_ratio": 0.2, "entropy_coeff": 0.03, "loss_agg_mode": agg_mode,
    })


def make_data():
    responses = torch.tensor([[2, 3, 4], [3, 4, 0], [4, 5, 0], [5, 6, 1]])
    student_ids = torch.cat((torch.tensor([[0, 1], [1, 2], [2, 3], [3, 4]]), responses), dim=-1)
    teacher_ids = torch.cat((torch.tensor([[1, 2, 3, 4, 5, 6], [2, 3, 4, 5, 6, 1], [3, 4, 5, 6, 1, 2], [4, 5, 6, 1, 2, 3]]), responses), dim=-1)
    student_mask = torch.tensor([[1, 1, 1, 1, 1], [0, 1, 1, 0, 0], [1, 1, 1, 1, 0], [1, 1, 1, 1, 1]])
    teacher_mask = torch.cat((torch.ones((4, 6), dtype=torch.long), student_mask[:, -3:]), dim=-1)
    return DataProto.from_dict(
        tensors={
            "responses": responses, "input_ids": student_ids, "attention_mask": student_mask,
            "position_ids": torch.arange(5).expand(4, -1),
            "teacher_input_ids": teacher_ids, "teacher_attention_mask": teacher_mask,
            "teacher_position_ids": torch.arange(9).expand(4, -1),
            "loss_mask": torch.tensor([[1, 0, 1], [1, 0, 0], [0, 1, 0], [0, 0, 0]]),
            "old_log_probs": torch.tensor([[-1.8, -2.0, -2.2], [-2.1, -1.5, -1.2], [-2.0, -1.9, -1.4], [-2.3, -2.0, -1.0]], dtype=torch.float64),
            "advantages": torch.tensor([[0.5, 0.5, 0.5], [-0.7, -0.7, -0.7], [0.8, 0.8, 0.8], [-0.3, -0.3, -0.3]], dtype=torch.float64),
            "self_distillation_mask": torch.tensor([1.0, 1.0, 0.0, 1.0]),
        },
        non_tensors={"uid": np.asarray(["a", "a", "b", "b"], dtype=object)},
        meta_info={"temperature": 0.9, "micro_batch_size": 1, "use_dynamic_bsz": False, "max_token_len": 9},
    )


def make_actor(config=None, model=None, teacher=None, optimizer=None):
    config = make_config() if config is None else config
    model = TinyPolicy() if model is None else model
    optimizer = torch.optim.SGD(model.parameters(), lr=0.04) if optimizer is None else optimizer
    actor = DataParallelPPOActor(config, model, optimizer)
    actor.teacher_module = TinyPolicy(shift=0.13) if teacher is None else teacher
    return actor


@pytest.fixture
def cpu_actor_runtime(tmp_path, monkeypatch):
    """Use real gloo collectives; only GPU memory telemetry has no CPU API."""
    previous_sp = get_ulysses_sequence_parallel_group()
    set_ulysses_sequence_parallel_group(None)
    created = not dist.is_initialized()
    if created:
        dist.init_process_group("gloo", init_method=(tmp_path / "gloo").as_uri(), rank=0, world_size=1, timeout=timedelta(seconds=30))
    monkeypatch.setattr(performance, "_get_current_mem_info", lambda: ("0", "0", "0", "0"))
    try:
        yield
    finally:
        set_ulysses_sequence_parallel_group(previous_sp)
        if created:
            dist.destroy_process_group()


def direct_loss(student, teacher, data, config, micro_size=None):
    """Differentiate the paper objective directly, keeping all micro-batch graphs."""
    student.train()
    teacher.eval()
    micro_size = len(data) if micro_size is None else micro_size
    student_distributions, teacher_distributions, action_log_probs, entropies = [], [], [], []
    for micro in data.batch.split(micro_size):
        logits = student(input_ids=micro["input_ids"], attention_mask=micro["attention_mask"], position_ids=micro["position_ids"]).logits[:, -4:-1]
        log_probs = (logits / data.meta_info["temperature"]).log_softmax(-1)
        with torch.no_grad():
            teacher_logits = teacher(input_ids=micro["teacher_input_ids"], attention_mask=micro["teacher_attention_mask"], position_ids=micro["teacher_position_ids"]).logits[:, -4:-1]
            teacher_log_probs = (teacher_logits / data.meta_info["temperature"]).log_softmax(-1)
        action_log_probs.append(log_probs.gather(-1, micro["responses"].unsqueeze(-1)).squeeze(-1))
        entropies.append(-(log_probs.exp() * log_probs).sum(-1))
        topk = config.crpo.distillation_topk
        if topk is not None:
            support = log_probs.topk(min(topk, log_probs.size(-1)), dim=-1).indices
            student_distributions.append(log_probs.gather(-1, support))
            teacher_distributions.append(teacher_log_probs.gather(-1, support))
        else:
            student_distributions.append(log_probs)
            teacher_distributions.append(teacher_log_probs)
    kl, student_entropy, teacher_entropy = compute_crpo_token_stats(
        torch.cat(student_distributions), torch.cat(teacher_distributions), add_tail=config.crpo.distillation_add_tail,
    )
    mask = data.batch["loss_mask"]
    feedback_mask = mask.bool() & data.batch["self_distillation_mask"].bool().unsqueeze(-1)
    gaps = student_entropy - teacher_entropy
    group_losses = []
    for uid in np.unique(data.non_tensor_batch["uid"]):
        group_rows = torch.from_numpy(data.non_tensor_batch["uid"] == uid)
        positions = feedback_mask & group_rows.unsqueeze(-1)
        if positions.any():
            group_gaps = gaps[positions]
            positive = group_gaps <= torch.quantile(group_gaps, config.crpo.entropy_deviation_threshold)
            scores = -kl[positions] / config.crpo.temperature
            group_losses.append(scores.logsumexp(0) - scores[positive].logsumexp(0))
    contrastive_weight = config.crpo.crpo_weight if config.crpo.combine_grpo else 1.0
    loss = contrastive_weight * (torch.stack(group_losses).mean() if group_losses else kl.sum() * 0)

    def aggregate(values):
        sums = (values * mask).sum(-1)
        if config.loss_agg_mode == "token-mean":
            return sums.sum() / mask.sum().clamp_min(1)
        if config.loss_agg_mode == "seq-mean-token-sum":
            return sums.mean()
        if config.loss_agg_mode == "seq-mean-token-mean":
            return (sums / mask.sum(-1).clamp_min(1)).mean()
        return sums.sum() / mask.size(-1)

    if config.crpo.combine_grpo:
        ratio = (torch.cat(action_log_probs) - data.batch["old_log_probs"]).exp()
        advantages = data.batch["advantages"]
        surrogate = torch.maximum(-advantages * ratio, -advantages * ratio.clamp(0.8, 1.2))
        loss = loss + config.crpo.grpo_weight * aggregate(surrogate)
    return loss - config.entropy_coeff * aggregate(torch.cat(entropies))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_distribution_forward_normalizes_precisely_on_student_support(cpu_actor_runtime, dtype):
    model = TinyPolicy(dtype=dtype, shift=100.0)
    actor = make_actor(model=model, teacher=TinyPolicy(dtype=dtype, shift=99.0))
    data = make_data()
    temperature = data.meta_info["temperature"]
    entropy, action, full, indices = actor._forward_micro_batch(data.batch, temperature, return_distribution=True)
    expected_dtype = torch.float64 if dtype == torch.float64 else torch.float32
    raw = model(input_ids=data.batch["input_ids"], position_ids=data.batch["position_ids"]).logits[:, -4:-1].to(expected_dtype)
    expected = (raw / temperature).log_softmax(-1)
    assert entropy is None
    assert indices is None
    assert full.dtype == expected_dtype
    torch.testing.assert_close(full, expected)
    torch.testing.assert_close(action, expected.gather(-1, data.batch["responses"].unsqueeze(-1)).squeeze(-1))
    _, _, topk, support = actor._forward_micro_batch(data.batch, temperature, distill_topk=3)
    torch.testing.assert_close(topk, expected.gather(-1, support), atol=2e-5, rtol=2e-5)
    teacher_topk = actor._crpo_teacher_forward(data.batch, temperature, support)
    teacher_raw = actor.teacher_module(input_ids=data.batch["teacher_input_ids"], position_ids=data.batch["teacher_position_ids"]).logits[:, -4:-1].to(expected_dtype)
    expected_teacher = (teacher_raw / temperature).log_softmax(-1).gather(-1, support)
    torch.testing.assert_close(teacher_topk, expected_teacher, atol=2e-5, rtol=2e-5)
    assert not teacher_topk.requires_grad
    assert all(parameter.grad is None for parameter in actor.teacher_module.parameters())


@pytest.mark.parametrize("topk", [None, 3])
@pytest.mark.parametrize("agg_mode", ["token-mean", "seq-mean-token-sum", "seq-mean-token-mean", "seq-mean-token-sum-norm"])
@pytest.mark.parametrize("dynamic", [False, True])
def test_two_pass_update_matches_direct_objective_with_unequal_masks(cpu_actor_runtime, topk, agg_mode, dynamic):
    data = make_data()
    config = make_config(topk=topk, agg_mode=agg_mode, dynamic=dynamic)
    reference = make_actor(config=config)
    loss = direct_loss(reference.actor_module, reference.teacher_module, data, config)
    loss.backward()
    reference.actor_optimizer.step()
    actor = make_actor(config=config)
    metrics = actor.update_policy(data)
    for actual, expected in zip(actor.actor_module.parameters(), reference.actor_module.parameters()):
        torch.testing.assert_close(actual, expected, rtol=2e-9, atol=2e-10)
    assert metrics["crpo/total_loss"][0] == pytest.approx(loss.item(), rel=2e-8, abs=2e-9)
    assert all(np.isfinite(values).all() for values in metrics.values())
    assert all(parameter.grad is None for parameter in actor.teacher_module.parameters())


@pytest.mark.parametrize("combine", [False, True])
def test_mixture_weight_only_scales_combined_crpo(cpu_actor_runtime, combine):
    config = make_config(combine=combine)
    config.crpo.crpo_weight = 5.0
    config.entropy_coeff = 0.0
    data = make_data()
    reference = make_actor(config=config)
    loss = direct_loss(reference.actor_module, reference.teacher_module, data, config)
    loss.backward()
    reference.actor_optimizer.step()
    actor = make_actor(config=config)
    actor.update_policy(data)
    for actual, expected in zip(actor.actor_module.parameters(), reference.actor_module.parameters()):
        torch.testing.assert_close(actual, expected, rtol=2e-9, atol=2e-10)


@pytest.mark.parametrize("dynamic", [False, True])
def test_actor_intersects_loss_mask_with_padding_and_ignores_extreme_tool_ratios(cpu_actor_runtime, dynamic):
    data = make_data()
    reference = make_actor(config=make_config(dynamic=dynamic))
    reference.update_policy(data)
    data.batch["loss_mask"][1, 1:] = 1
    data.batch["old_log_probs"][0, 1] = -1000.0
    data.batch["old_log_probs"][1, 1:] = -1000.0
    actor = make_actor(config=make_config(dynamic=dynamic))
    metrics = actor.update_policy(data)
    for actual, expected in zip(actor.actor_module.parameters(), reference.actor_module.parameters()):
        torch.testing.assert_close(actual, expected)
    assert all(np.isfinite(values).all() for values in metrics.values())


def test_dropout_replay_matches_stochastic_direct_gradient_and_rng(cpu_actor_runtime):
    data = make_data()
    config = make_config(micro_size=1)
    reference = make_actor(config=config, model=TinyPolicy(dropout=0.4, gradient_checkpointing=True), teacher=TinyPolicy(dropout=0.6))
    torch.manual_seed(37)
    loss = direct_loss(reference.actor_module, reference.teacher_module, data, config, micro_size=1)
    loss.backward()
    reference.actor_optimizer.step()
    expected_rng = torch.get_rng_state()
    actor = make_actor(config=config, model=TinyPolicy(dropout=0.4, gradient_checkpointing=True), teacher=TinyPolicy(dropout=0.6))
    torch.manual_seed(37)
    actor.update_policy(data)
    assert actor.actor_module.training
    assert actor.actor_module.gradient_checkpointing
    for actual, expected in zip(actor.actor_module.parameters(), reference.actor_module.parameters()):
        torch.testing.assert_close(actual, expected, rtol=2e-9, atol=2e-10)
    torch.testing.assert_close(torch.get_rng_state(), expected_rng)
    calls = actor.actor_module.calls
    for judging, gradient in zip(calls[:4], calls[4:]):
        assert judging[0] and gradient[0]
        assert not judging[1] and gradient[1]
        torch.testing.assert_close(judging[3], gradient[3], rtol=0, atol=0)
    assert all(not training and not grad for training, grad, _, _ in actor.teacher_module.calls)


@pytest.mark.parametrize("empty_case", ["feedback", "response", "all_positive"])
def test_constant_standalone_loss_does_not_step_adamw_or_teacher(cpu_actor_runtime, empty_case):
    config = make_config(combine=False)
    config.entropy_coeff = 0.0
    config.crpo.teacher_update_rate = 0.4
    data = make_data()
    if empty_case == "feedback":
        data.batch["self_distillation_mask"].zero_()
    elif empty_case == "response":
        data.batch["loss_mask"].zero_()
    else:
        config.crpo.entropy_deviation_threshold = 1.0
    model = TinyPolicy()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.04, weight_decay=0.2)
    for parameter in model.parameters():
        parameter.grad = torch.ones_like(parameter)
    optimizer.step()
    optimizer.zero_grad()
    actor = make_actor(config=config, model=model, optimizer=optimizer)
    before = [parameter.detach().clone() for parameter in model.parameters()]
    teacher_before = [parameter.detach().clone() for parameter in actor.teacher_module.parameters()]
    steps = [state["step"].clone() for state in optimizer.state.values()]
    metrics = actor.update_policy(data)
    for actual, expected in zip(model.parameters(), before):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for actual, expected in zip(actor.teacher_module.parameters(), teacher_before):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for state, step in zip(optimizer.state.values(), steps):
        torch.testing.assert_close(state["step"], step, rtol=0, atol=0)
    assert metrics["crpo/total_loss"] == [0.0]


def test_ema_tracks_every_successful_optimizer_step(cpu_actor_runtime):
    config = make_config(mini_size=2)
    config.crpo.teacher_update_rate = 0.35
    actor = make_actor(config=config)
    expected_teacher = [parameter.detach().clone() for parameter in actor.teacher_module.parameters()]
    snapshots = []
    handle = actor.actor_optimizer.register_step_post_hook(lambda optimizer, args, kwargs: snapshots.append([parameter.detach().clone() for parameter in actor.actor_module.parameters()]))
    try:
        actor.update_policy(make_data())
    finally:
        handle.remove()
    assert len(snapshots) == 2
    for snapshot in snapshots:
        expected_teacher = [torch.lerp(old, current, 0.35) for old, current in zip(expected_teacher, snapshot)]
    for actual, expected in zip(actor.teacher_module.parameters(), expected_teacher):
        torch.testing.assert_close(actual, expected, rtol=2e-12, atol=2e-12)


def test_nonfinite_step_leaves_teacher_and_student_unchanged(cpu_actor_runtime):
    config = make_config()
    config.crpo.teacher_update_rate = 0.5
    actor = make_actor(config=config)
    data = make_data()
    data.batch["advantages"].fill_(float("inf"))
    before = [parameter.detach().clone() for parameter in actor.actor_module.parameters()]
    teacher_before = [parameter.detach().clone() for parameter in actor.teacher_module.parameters()]
    metrics = actor.update_policy(data)
    assert not np.isfinite(metrics["actor/grad_norm"][0])
    for actual, expected in zip(actor.actor_module.parameters(), before):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for actual, expected in zip(actor.teacher_module.parameters(), teacher_before):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("missing", ["uid", "teacher_input_ids", "teacher_attention_mask", "teacher_position_ids", "teacher_module"])
def test_missing_crpo_inputs_raise_instead_of_using_ppo(cpu_actor_runtime, missing):
    actor = make_actor()
    data = make_data()
    if missing == "uid":
        del data.non_tensor_batch[missing]
    elif missing == "teacher_module":
        actor.teacher_module = None
    else:
        del data.batch[missing]
    with pytest.raises(ValueError, match=missing):
        actor.update_policy(data)


def test_trust_region_teacher_restores_student_training_mode(cpu_actor_runtime):
    actor = make_actor(model=TinyPolicy(dropout=0.5))
    reference = TinyPolicy(dropout=0.5)
    actor.teacher_module = TrustRegionTeacher(reference, actor.actor_module, 0.3)
    actor.actor_module.train()
    distribution = actor._crpo_teacher_forward(make_data().batch, 1.0, None)
    assert actor.actor_module.training
    assert not reference.training
    assert not distribution.requires_grad
    assert not actor.actor_module.calls[-1][0]


def test_dynamic_log_prob_and_entropy_restore_original_order(cpu_actor_runtime):
    actor = make_actor()
    data = make_data()
    static_log_probs, static_entropy = actor.compute_log_prob(data, calculate_entropy=True)
    data.meta_info["use_dynamic_bsz"] = True
    dynamic_log_probs, dynamic_entropy = actor.compute_log_prob(data, calculate_entropy=True)
    torch.testing.assert_close(dynamic_log_probs, static_log_probs)
    torch.testing.assert_close(dynamic_entropy, static_entropy)


def test_dynamic_partition_accounts_for_longer_teacher_contexts(cpu_actor_runtime):
    data = make_data()
    token_cost = torch.maximum(data.batch["attention_mask"].sum(-1), data.batch["teacher_attention_mask"].sum(-1))
    micro_batches, indices = rearrange_micro_batches(data.batch, max_token_len=9, seq_len_effective=token_cost)
    assert sorted(index for partition in indices for index in partition) == list(range(len(data)))
    for micro, partition in zip(micro_batches, indices):
        assert token_cost[partition].sum() <= 9
        torch.testing.assert_close(micro["responses"], data.batch["responses"][partition])
    actor = make_actor(config=make_config(dynamic=True))
    actor.update_policy(data)
    assert all(input_ids.size(0) == 1 for _, _, input_ids, _ in actor.teacher_module.calls)
    with pytest.raises(ValueError, match="max_token_len"):
        rearrange_micro_batches(data.batch, max_token_len=8, seq_len_effective=token_cost)


def test_indivisible_teacher_costs_respect_hard_budget_and_pipeline_count():
    batch = make_data().batch
    costs = torch.tensor([6, 6, 6, 2])
    for multiple in (None, 2):
        micros, partitions = rearrange_micro_batches(batch, 10, seq_len_effective=costs, num_batches_divided_by=multiple)
        assert sorted(i for part in partitions for i in part) == list(range(4))
        assert all(costs[part].sum() <= 10 for part in partitions)
        if multiple:
            assert len(micros) % multiple == 0
        for micro, indices in zip(micros, partitions):
            torch.testing.assert_close(micro["responses"], batch["responses"][indices])


def _distributed_actor_worker(rank, rendezvous):
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=30))
    try:
        with pytest.raises(RuntimeError, match="shares uids"):
            _crpo_check_groups_on_rank(np.asarray(["same", "same"], dtype=object))
        set_ulysses_sequence_parallel_group(dist.group.WORLD)
        _crpo_check_groups_on_rank(np.asarray(["same", "same"], dtype=object))
        set_ulysses_sequence_parallel_group(None)
        data = make_data()
        costs = torch.tensor([6, 6, 6, 2] if rank == 0 else [2, 2, 2, 2])
        _, parts = rearrange_micro_batches(data.batch, 10, seq_len_effective=costs)
        assert all(costs[part].sum() <= 10 for part in parts)
        counts = [None, None]
        dist.all_gather_object(counts, len(parts))
        assert counts[0] == counts[1]
        with pytest.raises(ValueError, match="max_token_len"):
            rearrange_micro_batches(data.batch, 5, seq_len_effective=costs)
        data.batch["self_distillation_mask"].zero_()
        # The second DP rank has no supervised positions but participates in DDP.
        data.batch["loss_mask"][2:].zero_()
        config = make_config(mini_size=2, micro_size=1)
        reference = make_actor(config=config)
        expected_loss = direct_loss(reference.actor_module, reference.teacher_module, data, config)
        expected_loss.backward()
        reference.actor_optimizer.step()
        model = DistributedDataParallel(TinyPolicy())
        actor = make_actor(config=config, model=model)
        local = data.select_idxs([2 * rank, 2 * rank + 1])
        # The actor's memory-logging decorator is the only CUDA-specific boundary.
        with patch.object(performance, "_get_current_mem_info", return_value=("0", "0", "0", "0")):
            metrics = actor.update_policy(local)
        for actual, expected in zip(model.parameters(), reference.actor_module.parameters()):
            torch.testing.assert_close(actual, expected, rtol=2e-9, atol=2e-10)
        assert all(np.isfinite(values).all() for values in metrics.values())
    finally:
        set_ulysses_sequence_parallel_group(None)
        dist.destroy_process_group()


def test_distributed_token_mean_and_uid_ownership(tmp_path):
    mp.spawn(_distributed_actor_worker, args=((tmp_path / "two-rank-gloo").as_uri(),), nprocs=2, join=True)


def _ulysses_forward_worker(rank, rendezvous):
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=30))
    set_ulysses_sequence_parallel_group(dist.group.WORLD)
    try:
        data = make_data().to(torch.device("cuda", rank))
        model = TinyPolicy(dtype=torch.float32).cuda(rank)
        teacher = TinyPolicy(dtype=torch.float32, shift=0.13).cuda(rank)
        config = make_config()
        config.use_remove_padding = True
        config.ulysses_sequence_parallel_size = 2
        actor = make_actor(config=config, model=model, teacher=teacher)
        dense = make_actor(model=model, teacher=teacher)
        valid = data.batch["attention_mask"][:, -3:].bool()
        with torch.no_grad():
            for topk in (3, None):
                _, action, distribution, support = actor._forward_micro_batch(data.batch, 0.9, distill_topk=topk, return_distribution=True)
                _, expected_action, expected_distribution, expected_support = dense._forward_micro_batch(data.batch, 0.9, distill_topk=topk, return_distribution=True)
                torch.testing.assert_close(action[valid], expected_action[valid])
                torch.testing.assert_close(distribution[valid], expected_distribution[valid])
                if topk is None:
                    assert support is None
                else:
                    torch.testing.assert_close(support[valid], expected_support[valid])
                teacher_distribution = actor._crpo_teacher_forward(data.batch, 0.9, support)
                expected_teacher = dense._crpo_teacher_forward(data.batch, 0.9, expected_support)
                torch.testing.assert_close(teacher_distribution[valid], expected_teacher[valid])
    finally:
        set_ulysses_sequence_parallel_group(None)
        dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="Ulysses unpadding regression requires two CUDA devices and FlashAttention")
def test_ulysses_teacher_support_is_padded_and_sliced(tmp_path):
    pytest.importorskip("flash_attn.bert_padding")
    mp.spawn(_ulysses_forward_worker, args=((tmp_path / "ulysses-nccl").as_uri(),), nprocs=2, join=True)
