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
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

from verl.utils.checkpoint.fsdp_checkpoint_manager import FSDPCheckpointManager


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
