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

import copy
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from transformers import AutoModelForCausalLM, GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

from convert_checkpoint_from_verl_to_hf import FSDPModelMerger, ModelMergerConfig
from scripts import model_merger
from verl.utils.checkpoint.fsdp_checkpoint_manager import FSDPCheckpointManager
from verl.utils.checkpoint.fsdp_merger import load_fsdp_state_dict


@pytest.mark.parametrize("merger_cls", [FSDPModelMerger, model_merger.FSDPModelMerger])
def test_export_restores_plain_shards_without_concatenating_replicas(tmp_path, merger_cls):
    config = Qwen2Config(vocab_size=9, hidden_size=8, intermediate_size=16, num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=16)
    reference = Qwen2ForCausalLM(config)
    reference.save_pretrained(tmp_path / "hf")
    shards = [{}, {}]
    for key, value in reference.state_dict().items():
        for rank in range(2):
            shards[rank][key] = value.tensor_split(2, dim=0)[rank].clone() if value.ndim == 2 else value
    for rank, state in enumerate(shards):
        torch.save(state, tmp_path / f"model_world_size_2_rank_{rank}.pt")
    merger = merger_cls(ModelMergerConfig(operation="test", backend="fsdp", local_dir=str(tmp_path), hf_model_config_path=str(tmp_path / "hf"), test_hf_dir=str(tmp_path / "hf")))
    merger.merge_and_save()
    actual = load_fsdp_state_dict(tmp_path, merger.get_transformers_auto_model_class(), config)
    for key, expected in reference.state_dict().items():
        torch.testing.assert_close(actual[key], expected.bfloat16())


def test_export_rejects_missing_rank_instead_of_saving_a_partial_model(tmp_path):
    config = GPT2Config(vocab_size=8, n_positions=8, n_embd=8, n_layer=1, n_head=1)
    torch.save({"lm_head.weight": torch.ones(4, 8)}, tmp_path / "model_world_size_2_rank_0.pt")
    with pytest.raises(FileNotFoundError, match="rank_1"):
        load_fsdp_state_dict(tmp_path, AutoModelForCausalLM, config)


def test_export_mixed_dtensor_and_replicated_scalar(checkpoint_models, tmp_path):
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import DTensor, Shard

    mesh = init_device_mesh("cpu", (1,), mesh_dim_names=("fsdp",))
    local = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    state = {"counter": torch.tensor(7), "weight": DTensor.from_local(local, mesh, [Shard(0)])}
    torch.save(state, tmp_path / "model_world_size_1_rank_0.pt")
    actual = load_fsdp_state_dict(tmp_path, AutoModelForCausalLM, checkpoint_models[0].config)
    torch.testing.assert_close(actual["counter"], state["counter"])
    torch.testing.assert_close(actual["weight"], local.bfloat16())


@pytest.fixture
def checkpoint_models(tmp_path):
    dist.init_process_group("gloo", init_method=(tmp_path / "rendezvous").as_uri(), rank=0, world_size=1, timeout=timedelta(seconds=15))
    try:
        config = GPT2Config(vocab_size=8, n_positions=8, n_embd=8, n_layer=1, n_head=1, resid_pdrop=0, embd_pdrop=0, attn_pdrop=0)
        student = GPT2LMHeadModel(config)
        teacher = copy.deepcopy(student)
        student = FSDP(student, device_id=torch.device("cpu"))
        teacher = FSDP(teacher, device_id=torch.device("cpu"))
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(WordLevel({"[UNK]": 0, "x": 1}, unk_token="[UNK]")), unk_token="[UNK]")
        optimizer = torch.optim.SGD(student.parameters(), lr=0.2, momentum=0.9)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
        manager = FSDPCheckpointManager(student, optimizer, scheduler, processing_class=tokenizer, teacher_model=teacher)
        yield student, teacher, optimizer, scheduler, manager
    finally:
        dist.destroy_process_group()


def _update(student, teacher, optimizer, scheduler):
    optimizer.zero_grad()
    input_ids = torch.tensor([[1, 2, 3, 4]])
    student(input_ids=input_ids, labels=input_ids).loss.backward()
    optimizer.step()
    scheduler.step()
    with torch.no_grad():
        for teacher_parameter, student_parameter in zip(teacher.parameters(), student.parameters()):
            teacher_parameter.lerp_(student_parameter, 0.1)


def test_resume_preserves_ema_history_and_next_update(tmp_path, checkpoint_models):
    student, teacher, optimizer, scheduler, manager = checkpoint_models
    _update(student, teacher, optimizer, scheduler)
    directory = str(tmp_path / "checkpoint")
    manager.save_checkpoint(directory, global_step=1)
    _update(student, teacher, optimizer, scheduler)
    expected_student = [parameter.detach().clone() for parameter in student.parameters()]
    expected_teacher = [parameter.detach().clone() for parameter in teacher.parameters()]
    expected_step = scheduler.last_epoch

    manager.load_checkpoint(directory)
    _update(student, teacher, optimizer, scheduler)
    for actual, expected in zip(student.parameters(), expected_student):
        torch.testing.assert_close(actual, expected)
    for actual, expected in zip(teacher.parameters(), expected_teacher):
        torch.testing.assert_close(actual, expected)
    assert scheduler.last_epoch == expected_step
    assert any(not torch.equal(p, q) for p, q in zip(student.parameters(), teacher.parameters()))


def test_missing_ema_checkpoint_is_rejected_before_mutating_actor(tmp_path, checkpoint_models):
    student, teacher, optimizer, scheduler, manager = checkpoint_models
    directory = str(tmp_path / "legacy")
    legacy_manager = FSDPCheckpointManager(student, optimizer, scheduler, processing_class=manager.processing_class)
    legacy_manager.save_checkpoint(directory)
    _update(student, teacher, optimizer, scheduler)
    expected = [parameter.detach().clone() for parameter in student.parameters()]
    with pytest.raises(ValueError, match="no EMA teacher state"):
        manager.load_checkpoint(directory)
    for actual, value in zip(student.parameters(), expected):
        torch.testing.assert_close(actual, value)
