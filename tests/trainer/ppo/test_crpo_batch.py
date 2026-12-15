import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from verl import DataProto
from verl.trainer.ppo.core_algos import FixedKLController
from verl.trainer.ppo.ray_trainer import (
    RayPPOTrainer,
    _response_loss_mask,
    apply_kl_penalty,
    compute_advantage,
    compute_response_mask,
)
from verl.trainer.ppo.reward import compute_reward
from verl.utils.tracking import config_for_logging
from verl.workers.reward_manager.naive import NaiveRewardManager
from verl.workers.reward_manager.prime import PrimeRewardManager


@pytest.fixture
def trainer():
    config = OmegaConf.load(Path(__file__).resolve().parents[3] / "scripts/config/crpo_trainer.yaml")
    config.trainer.n_gpus_per_node = 4
    config.trainer.nnodes = 1
    config.data.train_batch_size = 4
    config.actor_rollout_ref.actor.ppo_mini_batch_size = 2
    config.actor_rollout_ref.actor.ppo_micro_batch_size = None
    config.actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu = 1
    config.actor_rollout_ref.actor.ulysses_sequence_parallel_size = 2
    config.actor_rollout_ref.actor.use_kl_loss = False
    config.actor_rollout_ref.actor.crpo.combine_grpo = False
    config.actor_rollout_ref.model.use_remove_padding = True
    config.actor_rollout_ref.rollout.n = 2
    config.algorithm.use_kl_in_reward = False
    config.algorithm.use_pf_ppo = False
    config.algorithm.adv_estimator = "grpo"
    config.data.return_raw_chat = True
    instance = RayPPOTrainer.__new__(RayPPOTrainer)
    instance.config = config
    instance.use_reference_policy = False
    instance.use_critic = False
    instance.actor_rollout_wg = SimpleNamespace(world_size=4)
    return instance


@pytest.mark.parametrize("full_sequence_mask", [False, True])
@pytest.mark.parametrize("multi_turn", [False, True])
def test_grpo_and_reward_kl_exclude_tools_without_erasing_context(full_sequence_mask, multi_turn):
    attention_mask = torch.tensor([[1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 1, 0]])
    loss_mask = torch.tensor([[1, 0, 1, 0], [1, 0, 1, 0]])
    if full_sequence_mask:
        loss_mask = torch.cat((torch.zeros(2, 2, dtype=torch.long), loss_mask), dim=1)
    batch = DataProto.from_dict(
        tensors={
            "responses": torch.ones(2, 4, dtype=torch.long),
            "attention_mask": attention_mask,
            "loss_mask": loss_mask,
            "token_level_rewards": torch.tensor([[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 0.0]]),
            "token_level_scores": torch.zeros(2, 4),
            "old_log_probs": torch.tensor([[0.2, 100.0, 0.4, 500.0]] * 2),
            "ref_log_prob": torch.zeros(2, 4),
        },
        non_tensors={"uid": np.array(["same", "same"], dtype=object)},
    )
    compute_advantage(batch, "grpo", multi_turn=multi_turn, norm_adv_by_std_in_grpo=False)
    torch.testing.assert_close(batch.batch["advantages"], torch.tensor([[0.5, 0.0, 0.5, 0.0], [-0.5, 0.0, -0.5, 0.0]]))
    torch.testing.assert_close(batch.batch["response_mask"], attention_mask[:, 2:])
    assert _response_loss_mask(batch).shape == batch.batch["responses"].shape
    _, metrics = apply_kl_penalty(batch, FixedKLController(0.5), multi_turn=multi_turn)
    torch.testing.assert_close(batch.batch["token_level_rewards"], torch.tensor([[-0.1, 0.0, -0.2, 0.0]] * 2))
    assert metrics["actor/reward_kl_penalty"] == pytest.approx(0.3)
    assert batch.batch["response_mask"][0, 1] == 1


def _teacher_batch(trainer):
    words = ["[PAD]", "[UNK]", "system", "user", "assistant", "instruction", "question_a", "question_b", "DEMO", "FEEDBACK"]
    words += [f"{prefix}_{i}" for prefix in ("attempt", "context", "answer", "feedback") for i in range(4)]
    backend = Tokenizer(models.WordLevel(dict(zip(words, range(len(words)))), unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="[PAD]", unk_token="[UNK]", padding_side="left")
    tokenizer.chat_template = "{% for message in messages %}{{ message['role'] }} {{ message['content'] }} {% endfor %}{% if add_generation_prompt %}assistant {% endif %}"
    trainer.tokenizer = tokenizer
    cfg = trainer.config.actor_rollout_ref.actor.self_distillation
    cfg.reprompt_template = "{prompt} {solution} {feedback}"
    cfg.solution_template = "DEMO {successful_previous_attempt}"
    cfg.feedback_template = "FEEDBACK {feedback_raw}"
    cfg.max_reprompt_len = 64
    cfg.reprompt_truncation = "error"
    cfg.dont_reprompt_on_self_success = True
    cfg.remove_thinking_from_demonstration = False
    cfg.include_environment_feedback = True
    cfg.environment_feedback_only_without_solution = True
    cfg.success_reward_threshold = 1.0
    prompts = tokenizer(["system question_a"] * 2 + ["system question_b"] * 2, return_tensors="pt")["input_ids"]
    responses = torch.tensor([[tokenizer.convert_tokens_to_ids(f"{part}_{i}") for part in ("attempt", "context", "answer")] + [tokenizer.pad_token_id] for i in range(4)])
    attention_mask = torch.tensor([[1, 1, 1, 1, 1, 0]] * 4)
    raw_prompt = np.empty(4, dtype=object)
    for i in range(4):
        raw_prompt[i] = [{"role": "system", "content": "instruction"}, {"role": "user", "content": "question_a" if i < 2 else "question_b"}]
    batch = DataProto.from_dict(
        tensors={
            "prompts": prompts,
            "responses": responses,
            "input_ids": torch.cat((prompts, responses), dim=1),
            "attention_mask": attention_mask,
            "loss_mask": torch.tensor([[1, 0, 1, 0]] * 4),
            "row_id": torch.arange(4),
            "rm_scores": torch.tensor([[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0] * 4, [0.0] * 4]),
        },
        non_tensors={"uid": np.array(["a", "a", "b", "b"], dtype=object), "raw_prompt": raw_prompt},
    )
    batch.batch["response_mask"] = compute_response_mask(batch)
    extras = {"feedback": [f"feedback_{i}" for i in range(4)], "f1_score": [0.9, 1.0, 0.0, 0.0], "success": [False, True, False, False], "uid": ["scorer label"] * 4}
    trainer._attach_reward_extra_info(batch, extras)
    return batch


def test_logging_does_not_publish_resolved_search_credentials(trainer, monkeypatch):
    monkeypatch.setenv("BRIGHTDATA_API_KEY", "private-search-credential")
    monkeypatch.setenv("BRIGHTDATA_ZONE", "test-zone")
    OmegaConf.resolve(trainer.config)
    logged = config_for_logging(trainer.config)
    assert "private-search-credential" not in json.dumps(logged)
    params = trainer.config.actor_rollout_ref.rollout.tools.tool_instances.search.params
    assert params.api_key == "private-search-credential"
    assert logged["actor_rollout_ref"]["rollout"]["tools"]["tool_instances"]["search"]["params"]["zone"] == "test-zone"


def test_reward_manager_errors_are_not_retried_without_metadata(trainer):
    batch = _teacher_batch(trainer)
    calls = []

    def broken_reward(data, return_dict=False):
        calls.append(return_dict)
        raise RuntimeError("scoring failed")

    with pytest.raises(RuntimeError, match="scoring failed"):
        compute_reward(batch, broken_reward)
    assert len(calls) == 1
    scores, extra = compute_reward(batch, PrimeRewardManager(trainer.tokenizer, 0))
    torch.testing.assert_close(scores, batch.batch["rm_scores"])
    assert extra == {}


def test_balancing_precomputed_rewards_feedback_and_teacher_context_stay_aligned(trainer):
    batch = _teacher_batch(trainer)
    batch.reorder(torch.tensor([2, 0, 3, 1]))
    trainer._balance_batch(batch, {})
    manager = NaiveRewardManager(trainer.tokenizer, 0)
    rewards, extra = compute_reward(batch, manager)
    teacher_batch, _ = trainer._maybe_build_self_distillation_batch(batch, rewards, extra)
    response_length = batch.batch["responses"].size(1)
    teacher_prompts = trainer.tokenizer.batch_decode(teacher_batch.batch["teacher_input_ids"][:, :-response_length], skip_special_tokens=True)
    for i, row_id in enumerate(batch.batch["row_id"].tolist()):
        assert batch.non_tensor_batch["uid"][i] == ("a" if row_id < 2 else "b")
        assert batch.non_tensor_batch["raw_prompt"][i][-1]["content"] == ("question_a" if row_id < 2 else "question_b")
        assert extra["feedback"][i] == f"feedback_{row_id}"
        assert extra["uid"][i] == "scorer label"
        assert rewards[i].sum() == (1.0 if row_id < 2 else 0.0)
        if row_id == 0:
            assert "DEMO attempt_1 context_1 answer_1" in teacher_prompts[i]
            assert "FEEDBACK" not in teacher_prompts[i]
        else:
            assert f"FEEDBACK feedback_{row_id}" in teacher_prompts[i]
            assert "DEMO" not in teacher_prompts[i]
    torch.testing.assert_close(teacher_batch.batch["teacher_attention_mask"][:, -response_length:], batch.batch["response_mask"])
    assert torch.all(teacher_batch.batch["teacher_attention_mask"][:, -3] == 1)
    assert torch.all(_response_loss_mask(batch)[:, 1] == 0)

    # DP_COMPUTE dispatches world-size chunks; Ulysses gathers adjacent SP peers.
    chunks = batch.chunk(4)
    dp_batches = [DataProto.concat(chunks[start:start + 2]) for start in (0, 2)]
    for gathered in dp_batches:
        assert len(set(gathered.non_tensor_batch["uid"])) == 1
        assert len(gathered) == 2
        for row, row_id in zip(gathered.non_tensor_batch["reward_extra_info"], gathered.batch["row_id"].tolist()):
            assert row["feedback"] == f"feedback_{row_id}"


def test_f1_success_selection_precedes_tool_bonus_and_reward_threshold(trainer):
    batch = _teacher_batch(trainer)
    selected = trainer._collect_solutions_by_uid(batch, batch.batch["rm_scores"], 0.5, {"f1_score": [0.9, 1.0, 0.0, None]})
    assert dict(selected) == {"a": [1]}
    explicit = trainer._collect_solutions_by_uid(batch, batch.batch["rm_scores"], 0.5, {"success": [False, False, True, None]})
    assert dict(explicit) == {"b": [2]}


def test_reprompt_error_mode_rejects_overflow_and_restores_tokenizer(trainer):
    batch = _teacher_batch(trainer)
    rewards, extra = compute_reward(batch, NaiveRewardManager(trainer.tokenizer, 0))
    cfg = trainer.config.actor_rollout_ref.actor.self_distillation
    cfg.max_reprompt_len = 3
    old_side = trainer.tokenizer.truncation_side
    with pytest.raises(ValueError, match="max_reprompt_len"):
        trainer._maybe_build_self_distillation_batch(batch, rewards, extra)
    assert trainer.tokenizer.truncation_side == old_side
    cfg.reprompt_truncation = "left"
    teacher_batch, _ = trainer._maybe_build_self_distillation_batch(batch, rewards, extra)
    assert teacher_batch.batch["teacher_input_ids"].size(1) == 3 + batch.batch["responses"].size(1)
    assert trainer.tokenizer.truncation_side == old_side


def test_misaligned_reward_metadata_is_rejected_before_teacher_selection(trainer):
    batch = _teacher_batch(trainer)
    with pytest.raises(ValueError, match="one entry per rollout"):
        trainer._attach_reward_extra_info(batch, {"feedback": ["wrong row"]})
    with pytest.raises(ValueError, match="one entry per rollout"):
        trainer._collect_feedback(True, {"feedback": ["wrong row"]}, len(batch))


@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("combine_grpo", [False, True])
def test_crpo_accepts_static_dynamic_and_sequence_parallel_configs(trainer, dynamic, combine_grpo):
    trainer.config.actor_rollout_ref.actor.use_dynamic_bsz = dynamic
    trainer.config.actor_rollout_ref.actor.crpo.combine_grpo = combine_grpo
    trainer._validate_config()


@pytest.mark.parametrize("path,value,message", [
    ("actor_rollout_ref.actor.self_distillation", None, "self_distillation"),
    ("actor_rollout_ref.actor.crpo", None, "actor.crpo"),
    ("actor_rollout_ref.actor.crpo.teacher_regularization", "eam", "teacher_regularization"),
    ("actor_rollout_ref.actor.crpo.teacher_update_rate", 1.2, "teacher_update_rate"),
    ("actor_rollout_ref.model.use_fused_kernels", True, "use_fused_kernels"),
    ("data.return_raw_chat", False, "return_raw_chat"),
    ("algorithm.use_pf_ppo", True, "pf_ppo"),
    ("actor_rollout_ref.actor.use_kl_loss", True, "frozen-reference KL"),
    ("algorithm.use_kl_in_reward", True, "use_kl_in_reward=False"),
    ("actor_rollout_ref.actor.ulysses_sequence_parallel_size", 3, "sequence-parallel size"),
    ("actor_rollout_ref.actor.ppo_mini_batch_size", 3, "data-parallel size"),
    ("data.gen_batch_size", 6, None),
])
def test_crpo_configuration_constraints(trainer, path, value, message):
    OmegaConf.update(trainer.config, path, value, force_add=True)
    if message is None:
        trainer._validate_config()
    else:
        with pytest.raises(ValueError, match=message):
            trainer._validate_config()


@pytest.mark.parametrize("path,value,message", [
    ("algorithm.adv_estimator", "rloo", "adv_estimator=grpo"),
    ("algorithm.use_kl_in_reward", True, "use_kl_in_reward=False"),
])
def test_crpo_star_rejects_changes_to_grpo_outcome_objective(trainer, path, value, message):
    trainer.config.actor_rollout_ref.actor.crpo.combine_grpo = True
    OmegaConf.update(trainer.config, path, value)
    with pytest.raises(ValueError, match=message):
        trainer._validate_config()


def test_log_prob_batch_validation_uses_its_own_dynamic_setting(trainer):
    actor = trainer.config.actor_rollout_ref.actor
    rollout = trainer.config.actor_rollout_ref.rollout
    actor.use_dynamic_bsz = True
    rollout.log_prob_use_dynamic_bsz = False
    rollout.log_prob_micro_batch_size = None
    rollout.log_prob_micro_batch_size_per_gpu = None
    with pytest.raises(ValueError, match="actor_rollout_ref.rollout"):
        trainer._validate_config()
    actor.use_dynamic_bsz = False
    rollout.log_prob_use_dynamic_bsz = True
    trainer._validate_config()


def test_validation_keeps_optional_metadata_aligned_and_preserves_outcome_scores(trainer, tmp_path):
    source_batch = _teacher_batch(trainer)
    trainer.config.actor_rollout_ref.rollout.val_kwargs.n = 1
    trainer.config.trainer.log_val_generations = 0
    trainer.config.trainer.validation_data_dir = str(tmp_path)
    trainer.global_steps = 1
    trainer.async_rollout_mode = False
    trainer.val_dataloader = []
    for source in ("first", "second"):
        trainer.val_dataloader.append({
            "input_ids": source_batch.batch["prompts"][:1],
            "attention_mask": torch.ones(1, 2, dtype=torch.long),
            "position_ids": torch.tensor([[0, 1]]),
            "raw_prompt_ids": np.array([[1, 2]], dtype=object),
            "data_source": np.array([source], dtype=object),
            "reward_model": np.array([{"ground_truth": "correct"}], dtype=object),
        })

    def generate_sequences(data):
        return DataProto.from_dict(tensors={
            "prompts": data.batch["input_ids"],
            "responses": source_batch.batch["responses"][:1],
            "attention_mask": source_batch.batch["attention_mask"][:1],
        })

    def score(data_source, **kwargs):
        return 0.5 if data_source == "first" else {"score": 0.25, "feedback": "retry"}

    trainer.actor_rollout_wg = SimpleNamespace(world_size=1, generate_sequences=generate_sequences)
    trainer.val_reward_fn = NaiveRewardManager(trainer.tokenizer, 0, compute_score=score)
    metrics = trainer._validate()
    assert metrics["val-core/first/reward/mean@1"] == pytest.approx(0.5)
    assert metrics["val-core/second/reward/mean@1"] == pytest.approx(0.25)
    records = [json.loads(line) for path in tmp_path.glob("*.jsonl") for line in path.read_text().splitlines()]
    assert [record["score"] for record in records] == [0.5, 0.25]
    assert [record["feedback"] for record in records] == [None, "retry"]
