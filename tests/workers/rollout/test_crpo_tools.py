import json
import sys
from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf
from tokenizers import Tokenizer, models

from verl.workers.agent.tools.tool_executor import ToolExecutor
from verl.workers.rollout.tool_response import pack_tool_responses


@pytest.mark.parametrize("name", ["crpo_trainer.yaml", "crpo_trainer_dr.yaml"])
def test_configured_tools_run_offline_and_keep_python_errors(name, tmp_path, monkeypatch):
    monkeypatch.setenv("BRIGHTDATA_API_KEY", "unused-offline")
    monkeypatch.setenv("BRIGHTDATA_ZONE", "unused-offline")
    monkeypatch.setenv("WANDB_API_KEY", "unused-offline")
    tools = OmegaConf.load(Path(__file__).resolve().parents[3] / "scripts/config" / name).actor_rollout_ref.rollout.tools
    python_params = tools.tool_instances.python.params
    python_params.conda_path = str(tmp_path)
    cache = tmp_path / "cache.json"
    cache.write_text(json.dumps({"query": "Page 1: evidence"}))
    search_params = tools.tool_instances.search.params
    search_params.cache_file = str(cache)
    search_params.async_cache_write = False

    with pytest.raises(FileNotFoundError, match="conda_path"):
        ToolExecutor(tools)
    executable = tmp_path / "envs" / python_params.conda_env / "bin/python"
    executable.parent.mkdir(parents=True)
    executable.symlink_to(sys.executable)
    executor = ToolExecutor(tools)
    python = executor.get_tool("python")
    result = executor.execute_with_retry(python, 'import os\nprint(6 * 7, "BRIGHTDATA_API_KEY" in os.environ, "WANDB_API_KEY" in os.environ)')
    assert result["result"] == "42 False False"
    assert result["success"]
    error = executor.execute_with_retry(python, "1/0")
    assert not error["success"] and error["retry_count"] == 0
    assert "ZeroDivisionError" in error["result"]

    search = executor.get_tool("search")
    assert executor.execute_with_retry(search, "query")["result"] == "Page 1: evidence"
    # Another worker can publish a new file while our writer has pending results.
    cache.write_text(json.dumps({"other": "Page 1: external"}))
    search._load_cache()
    search._save_cache_sync()
    assert json.loads(cache.read_text()) == {"query": "Page 1: evidence", "other": "Page 1: external"}


def test_malformed_closing_tag_does_not_reexecute_an_earlier_call():
    tokenizer = Tokenizer(models.WordLevel({"<python>": 0, "2+3": 1, "</python>": 2}))
    assert ToolExecutor.extract_content(tokenizer, [0, 1, 2], "python") == "2+3"
    assert ToolExecutor.extract_content(tokenizer, [2], "python") == ""
    assert ToolExecutor.extract_content(tokenizer, [0, 1, 2, 2], "python") == ""


def test_branch_order_observation_eos_and_non_eos_padding():
    # The first prompt's late branch follows both initial samples in generation
    # order. Token 2 occurs inside a tool result, then the model continues.
    responses, loss, attention = pack_tool_responses(
        [[11], [12, 13]], {0: [0, 2], 1: [1, 3]},
        [[11, 3, 2, 4, 5, 6], [12, 13, 7], [11, 3, 2, 8], [12, 13, 9, 10, 11, 12, 13, 14]],
        [[1, 0, 1, 0, 1], [1], [1, 0, 1], [1, 0, 0, 0, 0, 0]],
        num_samples=2, max_length=5, pad_token_id=0, device="cpu", attention_dtype=torch.long,
    )
    assert responses.tolist() == [[3, 2, 4, 5, 6], [3, 2, 8, 0, 0], [7, 0, 0, 0, 0], [9, 10, 11, 12, 13]]
    assert attention.tolist() == [[1, 1, 1, 1, 1], [1, 1, 1, 0, 0], [1, 0, 0, 0, 0], [1, 1, 1, 1, 1]]
    assert loss.tolist() == [[1, 0, 1, 0, 1], [1, 0, 1, 0, 0], [1, 0, 0, 0, 0], [1, 0, 0, 0, 0]]
