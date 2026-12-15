# Copyright 2024 Bytedance Ltd. and/or its affiliates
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

"""Read verl's rank-local FSDP checkpoints for Hugging Face export."""

import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from accelerate import init_empty_weights
from torch.distributed._tensor import DTensor


def load_fsdp_state_dict(local_dir, model_class, model_config):
    """Merge one FSDP replica, retaining replicated buffers and integer dtypes."""
    root = Path(local_dir)
    sizes = [int(m[1]) for path in root.glob("model_world_size_*_rank_0.pt") if (m := re.fullmatch(r"model_world_size_(\d+)_rank_0\.pt", path.name))]
    if not sizes:
        raise FileNotFoundError(f"No FSDP rank-zero checkpoint in {root}")
    if len(sizes) != 1:
        raise ValueError(f"Ambiguous checkpoint: multiple world sizes in {root}: {sizes}")
    world_size = sizes[0]

    def load_rank(rank):
        return torch.load(root / f"model_world_size_{world_size}_rank_{rank}.pt", map_location="cpu", weights_only=False)

    first = load_rank(0)
    # An ordinary buffer may sort before the first sharded parameter.
    mesh = next((t.device_mesh for t in first.values() if isinstance(t, DTensor)), None)
    shapes = None
    if mesh is not None:
        if mesh.mesh_dim_names not in (("fsdp",), ("ddp", "fsdp")):
            raise ValueError(f"Unsupported FSDP mesh: {mesh.mesh_dim_names}")
        ranks = mesh.mesh.reshape(-1, mesh.mesh.shape[-1])[0].tolist()
    else:
        ranks = range(world_size)
        if world_size > 1:
            # Legacy tensor-only checkpoints have no placement metadata. A full
            # parameter is replicated; a smaller one must be sharded on dim 0.
            with init_empty_weights(include_buffers=True):
                model = model_class.from_config(model_config)
            shapes = {name: tensor.shape for name, tensor in model.state_dict().items()}
            del model

    with ThreadPoolExecutor(max_workers=min(len(ranks), 32)) as executor:
        shards = list(executor.map(lambda rank: first if rank == 0 else load_rank(rank), ranks))
    if any(shard.keys() != first.keys() for shard in shards):
        raise ValueError("FSDP rank files do not contain the same model keys.")

    merged = {}
    for key in list(first):
        tensors = [shard.pop(key) for shard in shards]
        weight = tensors[0]
        dim = None
        expected = None
        if isinstance(weight, DTensor):
            expected = weight.shape
            if any(t.placements != weight.placements for t in tensors[1:]):
                raise ValueError(f"Inconsistent FSDP placements for {key}")
            placement = weight.placements[-1]
            if placement.is_shard():
                dim = placement.dim
            elif not placement.is_replicate():
                raise ValueError(f"Unsupported FSDP placement for {key}: {placement}")
            tensors = [t.to_local() for t in tensors]
        elif shapes is not None:
            expected = shapes[key]
            if weight.shape != expected:
                dim = 0
            elif any(not torch.equal(t, weight) for t in tensors[1:]):
                raise ValueError(f"Conflicting replicas for {key}")

        if dim is not None and len(tensors) > 1:
            if tensors[0].is_floating_point():
                tensors = [t.bfloat16() for t in tensors]
            value = torch.cat(tensors, dim=dim)
        else:
            value = tensors[0]
        if expected is not None and value.shape != expected:
            raise ValueError(f"Incomplete FSDP parameter {key}: got {tuple(value.shape)}, expected {tuple(expected)}")
        merged[key] = value.bfloat16() if value.is_floating_point() else value
    return merged
