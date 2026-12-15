# Copyright 2026 CRPO Authors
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

import math

import pytest
import torch
from torch.distributions import Categorical, kl_divergence

from verl.trainer.ppo.core_algos import (
    compute_crpo_group_weights,
    compute_crpo_grpo_loss,
    compute_crpo_token_stats,
)


@pytest.mark.parametrize("k", [1, 2, 4])
def test_topk_kl_and_entropy_follow_coarse_graining_identity(k):
    student_logits = torch.tensor([[[1.3, 0.5, -0.7, -1.6]]], dtype=torch.float64, requires_grad=True)
    teacher_logits = torch.tensor([[[-0.4, 1.1, 0.8, -0.9]]], dtype=torch.float64, requires_grad=True)
    student = student_logits.softmax(-1)
    teacher = teacher_logits.detach().softmax(-1)
    indices = student.topk(k, dim=-1).indices
    selected_student = student.gather(-1, indices)
    selected_teacher = teacher.gather(-1, indices)
    student_topk = student_logits.log_softmax(-1).gather(-1, indices)
    teacher_topk = teacher_logits.log_softmax(-1).gather(-1, indices)
    actual, student_entropy, teacher_entropy = compute_crpo_token_stats(student_topk, teacher_topk)

    if k < student.shape[-1]:
        tail_mask = torch.ones_like(student, dtype=torch.bool).scatter(-1, indices, False)
        student_tail = student[tail_mask].reshape(1, 1, -1)
        teacher_tail = teacher[tail_mask].reshape(1, 1, -1)
        student_mass = student_tail.sum(-1, keepdim=True)
        teacher_mass = teacher_tail.sum(-1, keepdim=True)
        coarse_student = torch.cat((selected_student, student_mass), -1)
        coarse_teacher = torch.cat((selected_teacher, teacher_mass), -1)
        residual_kl = student_mass.squeeze(-1) * kl_divergence(Categorical(probs=student_tail), Categorical(probs=teacher_tail))
        residual_student_entropy = student_mass.squeeze(-1) * Categorical(probs=student_tail).entropy()
        residual_teacher_entropy = teacher_mass.squeeze(-1) * Categorical(probs=teacher_tail).entropy()
    else:
        coarse_student, coarse_teacher = selected_student, selected_teacher
        residual_kl = residual_student_entropy = residual_teacher_entropy = torch.zeros_like(actual)

    expected = kl_divergence(Categorical(probs=coarse_student), Categorical(probs=coarse_teacher))
    torch.testing.assert_close(actual, expected)
    full_kl = kl_divergence(Categorical(probs=student), Categorical(probs=teacher))
    torch.testing.assert_close(full_kl - actual, residual_kl)
    torch.testing.assert_close(Categorical(probs=student).entropy() - student_entropy, residual_student_entropy)
    torch.testing.assert_close(Categorical(probs=teacher).entropy() - teacher_entropy, residual_teacher_entropy)
    assert not student_entropy.requires_grad
    assert not teacher_entropy.requires_grad

    expected_gradient = torch.autograd.grad(expected.sum(), student_logits, retain_graph=True)[0]
    actual.sum().backward()
    torch.testing.assert_close(student_logits.grad, expected_gradient)
    assert teacher_logits.grad is None


def test_without_tail_uses_normalized_shared_support():
    student = torch.tensor([[[0.5, 0.2]]], dtype=torch.float64).log().requires_grad_()
    teacher = torch.tensor([[[0.1, 0.6]]], dtype=torch.float64).log().requires_grad_()
    actual, student_entropy, teacher_entropy = compute_crpo_token_stats(student, teacher, add_tail=False)
    p, q = Categorical(logits=student), Categorical(logits=teacher.detach())
    torch.testing.assert_close(actual, kl_divergence(p, q))
    torch.testing.assert_close(student_entropy, p.entropy())
    torch.testing.assert_close(teacher_entropy, q.entropy())
    actual.sum().backward()
    assert teacher.grad is None


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("k", [1, 3])
def test_saturated_distribution_has_finite_tail_gradient(dtype, k):
    logits = torch.tensor([[[1000.0, -1000.0, -1200.0]]], dtype=dtype, requires_grad=True)
    log_probs = logits.log_softmax(-1)[..., :k]
    teacher = torch.tensor([[[0.2, 0.5, 0.3]]]).log()[..., :k]
    kl, student_entropy, teacher_entropy = compute_crpo_token_stats(log_probs, teacher)
    kl.sum().backward()
    assert torch.isfinite(kl).all()
    assert torch.isfinite(student_entropy).all()
    assert torch.isfinite(teacher_entropy).all()
    assert torch.isfinite(logits.grad).all()
    torch.testing.assert_close(kl, torch.full_like(kl, -math.log(0.2)))


def test_group_loss_gradient_matches_paper_with_masks_and_interleaved_groups():
    kl = torch.tensor([[0.4, 0.2, float("nan")], [0.1, 0.9, 0.8], [0.6, 0.3, 0.7], [float("nan")] * 3], dtype=torch.float64, requires_grad=True)
    gaps = torch.tensor([[-2.0, 2.0, float("nan")], [0.0, 3.0, -1.0], [1.0, -1.0, 4.0], [float("nan")] * 3], dtype=torch.float64)
    mask = torch.tensor([[1, 1, 0], [1, 0, 1], [1, 1, 1], [0, 0, 0]], dtype=torch.bool)
    groups = torch.tensor([7, 2, 7, 9])
    config = {"entropy_deviation_threshold": 0.3, "temperature": 0.7}
    gradients, stats = compute_crpo_group_weights(kl, gaps, mask, groups, config)

    # Group 7 has positive gaps -2 and -1; group 2 has the single positive -1.
    all_a = torch.stack((kl[0, 0], kl[0, 1], kl[2, 0], kl[2, 1], kl[2, 2]))
    positive_a = torch.stack((kl[0, 0], kl[2, 1]))
    all_b = torch.stack((kl[1, 0], kl[1, 2]))
    expected = (-all_a / 0.7).logsumexp(0) - (-positive_a / 0.7).logsumexp(0)
    expected += (-all_b / 0.7).logsumexp(0) + kl[1, 2] / 0.7
    expected_gradient = torch.autograd.grad(expected, kl)[0]
    torch.testing.assert_close(stats["loss_sum"], expected)
    torch.testing.assert_close(gradients, expected_gradient)
    assert stats["num_groups"] == 2
    assert stats["num_positive"] == 3
    assert stats["num_valid"] == 7
    assert not gradients.requires_grad
    assert (gradients[~mask] == 0).all()
    assert gradients[0, 0] > 0 and gradients[2, 1] > 0 and gradients[1, 2] > 0
    assert gradients[0, 1] < 0 and gradients[1, 0] < 0


@pytest.mark.parametrize("proportion", [0.0, 0.3, 1.0])
def test_tied_gaps_and_empty_groups_have_zero_loss(proportion):
    kl = torch.tensor([[0.1, 4.0], [float("nan"), float("nan")]])
    gradients, stats = compute_crpo_group_weights(
        kl, torch.zeros_like(kl), torch.tensor([[1, 1], [0, 0]]), torch.tensor([0, 1]),
        {"entropy_deviation_threshold": proportion},
    )
    torch.testing.assert_close(gradients, torch.zeros_like(kl))
    assert stats["loss_sum"].item() == 0
    assert stats["num_groups"] == 1
    assert stats["num_positive"] == 2


def test_all_masked_group_has_no_training_signal():
    kl = torch.full((2, 3), float("nan"))
    gradients, stats = compute_crpo_group_weights(kl, kl, torch.zeros_like(kl), torch.tensor([0, 0]), {})
    torch.testing.assert_close(gradients, torch.zeros_like(kl))
    assert stats["loss_sum"].item() == 0
    assert stats["num_groups"] == 0


@pytest.mark.parametrize("config", [{"temperature": 0.0}, {"temperature": -1.0}, {"temperature": float("nan")}, {"entropy_deviation_threshold": -0.1}, {"entropy_deviation_threshold": 1.1}])
def test_invalid_contrastive_parameters_are_rejected(config):
    with pytest.raises(ValueError):
        compute_crpo_group_weights(torch.zeros(1, 2), torch.zeros(1, 2), torch.ones(1, 2), torch.tensor([0]), config)


def test_contrastive_loss_is_stable_for_small_temperature():
    kl = torch.tensor([[10000.0, 10001.0, 10002.0]], dtype=torch.float64)
    gaps = torch.tensor([[2.0, 0.0, 1.0]])
    gradients, stats = compute_crpo_group_weights(kl, gaps, torch.ones_like(kl), torch.tensor([0]), {"temperature": 0.001})
    assert torch.isfinite(gradients).all()
    torch.testing.assert_close(stats["loss_sum"], torch.tensor(1000.0, dtype=torch.float64))
    torch.testing.assert_close(gradients, torch.tensor([[-1000.0, 1000.0, 0.0]], dtype=torch.float64))


@pytest.mark.parametrize("mode", ["token-mean", "seq-mean-token-sum", "seq-mean-token-mean"])
def test_crpo_star_uses_standard_clipped_grpo(mode):
    old = torch.full((2, 3), -5.0, dtype=torch.float64, requires_grad=True)
    ratios = torch.tensor([[0.5, 1.5, 10.0], [0.7, 1.1, 1.7]], dtype=torch.float64)
    current = (old.detach() + ratios.log()).requires_grad_()
    advantages = torch.tensor([[2.0, 2.0, -1.0], [-2.0, 3.0, 1.0]], dtype=torch.float64, requires_grad=True)
    mask = torch.tensor([[1.0, 1.0, 1.0], [1.0, 0.0, 0.0]], dtype=torch.float64)
    loss, _ = compute_crpo_grpo_loss(old, current, advantages, mask, {}, loss_agg_mode=mode)
    expected_tokens = torch.tensor([[-1.0, -2.4, 10.0], [1.6, 0.0, 0.0]], dtype=torch.float64)
    if mode == "token-mean":
        expected = expected_tokens.sum() / mask.sum()
    elif mode == "seq-mean-token-sum":
        expected = expected_tokens.sum(-1).mean()
    else:
        expected = (expected_tokens.sum(-1) / mask.sum(-1)).mean()
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert current.grad[0, 2] > 0
    assert current.grad[0, 1] == 0 and current.grad[1, 0] == 0
    assert (current.grad[mask == 0] == 0).all()
    assert old.grad is None and advantages.grad is None


def test_zero_clipping_width_is_respected():
    loss, _ = compute_crpo_grpo_loss(
        torch.zeros(1, 2), torch.tensor([[0.8, 1.2]]).log(), torch.tensor([[-1.0, 1.0]]), torch.ones(1, 2),
        {"grpo_clip_ratio_low": 0.0, "grpo_clip_ratio_high": 0.0},
    )
    torch.testing.assert_close(loss, torch.zeros(()))
