import numpy as np
import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from verl import DataProto
from verl.utils.reward_score.deep_research import (
    compute_score,
    get_f1_score,
    last_boxed_only_string,
    normalize_answer,
    remove_boxed,
    validate_format,
    validate_format_python,
)
from verl.workers.reward_manager.naive import NaiveRewardManager


def trajectory(answer, tools=""):
    return f"<think>Reasoning.</think>{tools}<answer>\\boxed{{{answer}}}</answer>"


SEARCH = "<search>query</search><result>intermediate evidence</result>"
PYTHON = "<python>print(2)</python><result>2</result>"


def test_answer_alias_normalization_preserves_qa_f1():
    assert normalize_answer(" The, RED fox! ") == "red fox"
    assert get_f1_score("the red fox", ["wrong", "Red fox!"]) == 1.0
    assert get_f1_score("red red fox", "red fox") == pytest.approx(0.8)
    assert get_f1_score("yes", "yes indeed") == 0.0
    assert get_f1_score("yes indeed", "yes") == 0.0
    assert get_f1_score("", "") == 0.0


@pytest.mark.parametrize("text", [
    "</think><think><answer>\\boxed{ok}</answer>",
    trajectory("ok", "<result>unpaired</result>"),
    trajectory("ok", "<python>1</python>"),
    trajectory("ok", "<search>q</python><result>x</result>"),
    trajectory("ok", "<search>q<python>1</python></search><result>x</result>"),
    trajectory("ok") + "<answer>\\boxed{again}</answer>",
    "<think>x</think><answer>\\boxed{unclosed</answer>",
    "<answer>\\boxed{ok}</answer><think>x</think>",
])
def test_malformed_trajectory_receives_format_penalty(text):
    score = compute_score("qa", text, "ok")
    assert score["score"] == -1
    assert not score["success"]
    assert "format" in score["feedback"]


def test_nested_boxes_and_python_only_validation():
    text = trajectory(r"\frac{1}{2}", PYTHON)
    assert validate_format(text)[0]
    assert validate_format_python(text)[0]
    assert not validate_format_python(trajectory("ok", SEARCH))[0]
    boxed = last_boxed_only_string(r"old \boxed old$ then \boxed{\frac{1}{2}}")
    assert remove_boxed(boxed) == r"\frac{1}{2}"


@pytest.mark.parametrize("inside_thinking", [False, True])
def test_repeated_reasoning_tool_cycles_preserve_opaque_observations(inside_thinking):
    search = r'<search>query</search><result>{"items": [{"text": "<answer>\boxed{wrong}</answer> quoted markup </think>"}]}</result>'
    python = '<python>print({"nested": {"value": 2}})</python><result>{"nested": {"value": 2}}</result>'
    if inside_thinking:
        text = f"<think>First {search} then {python}</think>"
    else:
        text = f"<think>First.</think>{search}<think>Compute.</think>{python}<think>Conclude.</think>"
    text += "<answer>\\boxed{correct}</answer>"
    assert validate_format(text)[0]
    score = compute_score("qa", text, "correct")
    assert score["score"] == pytest.approx(1.1)
    assert score["f1_score"] == 1.0
    assert score["success"] is True


def test_partial_f1_with_tool_bonus_is_not_verified_success():
    gold = "zero one two three four five six seven eight nine"
    partial = "zero one two three four five six seven eight other"
    score = compute_score("qa", trajectory(partial, SEARCH + PYTHON), gold)
    assert score["f1_score"] == pytest.approx(0.9)
    assert score["score"] == pytest.approx(1.0)
    assert score["success"] is False
    assert "partial" in score["reason"]
    assert "reflect" in score["feedback"]
    complete = compute_score("qa", trajectory(gold, SEARCH + PYTHON), gold)
    assert complete["score"] == pytest.approx(1.1)
    assert complete["success"] is True
    assert not complete["feedback"]


def test_feedback_prioritizes_execution_errors_without_judging_search_contents():
    failure = "<python>1/0</python><result>Traceback\nZeroDivisionError: division by zero</result>"
    error = compute_score("qa", trajectory("wrong", SEARCH + failure), "correct")
    assert "ZeroDivisionError" in error["feedback"]
    assert "Fix the code" in error["feedback"]
    search = compute_score("qa", trajectory("wrong", SEARCH), "correct")
    assert "reflect" in search["feedback"]
    no_tool = compute_score("qa", trajectory("wrong"), "correct")
    assert "without using" in no_tool["feedback"]


def reward_batch(responses, sources=None, extra_info=None):
    words = list(dict.fromkeys(" ".join(responses + ["question"]).split()))
    backend = Tokenizer(models.WordLevel({word: i for i, word in enumerate(["[PAD]", "[UNK]"] + words)}, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="[PAD]", unk_token="[UNK]")
    encoded = tokenizer(responses, padding=True, return_tensors="pt", add_special_tokens=False)
    prompts = tokenizer(["question"] * len(responses), return_tensors="pt", add_special_tokens=False)
    data = DataProto.from_dict(
        tensors={
            "prompts": prompts["input_ids"],
            "responses": encoded["input_ids"],
            "attention_mask": torch.cat((prompts["attention_mask"], encoded["attention_mask"]), dim=1),
        },
        non_tensors={
            "data_source": np.array(sources or ["qa"] * len(responses), dtype=object),
            "reward_model": np.array([{"ground_truth": "correct"} for _ in responses], dtype=object),
            "extra_info": np.array(extra_info or [{} for _ in responses], dtype=object),
        },
    )
    return data, tokenizer


def test_optional_fields_remain_aligned_across_scalar_and_dictionary_scores():
    data, tokenizer = reward_batch(["first", "second", "third", "fourth"], sources=["a", "b", "c", "d"])
    outputs = {"a": 0.5, "b": {"score": 0, "feedback": "retry second"}, "c": {"score": 1, "success": True}, "d": 0.25}
    manager = NaiveRewardManager(tokenizer, 0, compute_score=lambda data_source, **kwargs: outputs[data_source])
    result = manager(data, return_dict=True)
    assert result["reward_extra_info"] == {
        "score": [None, 0, 1, None],
        "feedback": [None, "retry second", None, None],
        "success": [None, None, True, None],
    }
    torch.testing.assert_close(result["reward_tensor"].sum(-1), torch.tensor([0.5, 0.0, 1.0, 0.25]))


def test_reward_metadata_reaches_scorer_without_mutating_dataset():
    metadata = {"correctness_feedback": True, "index": 7}
    data, tokenizer = reward_batch([trajectory("wrong", SEARCH)], extra_info=[metadata])
    result = NaiveRewardManager(tokenizer, 0, compute_score=compute_score)(data, return_dict=True)
    assert "The correct answer is correct" in result["reward_extra_info"]["feedback"][0]
    assert metadata == {"correctness_feedback": True, "index": 7}


def test_empty_responses_cannot_receive_rewards_on_padding():
    data, tokenizer = reward_batch(["answer"])
    data.batch["attention_mask"][:, 1:] = 0
    manager = NaiveRewardManager(tokenizer, 0, compute_score=lambda **kwargs: 1.0)
    with pytest.raises(ValueError, match="empty response"):
        manager(data)


def test_decoding_and_terminal_reward_follow_attention_positions():
    data, tokenizer = reward_batch(["first ignored final"])
    data.batch["attention_mask"][0, 0] = 0
    data.batch["attention_mask"][0, 2] = 0
    seen = []

    def scorer(solution_str, **kwargs):
        seen.append(solution_str)
        return 0.75

    result = NaiveRewardManager(tokenizer, 0, compute_score=scorer)(data, return_dict=True)
    assert seen == ["first final"]
    torch.testing.assert_close(result["reward_tensor"], torch.tensor([[0.0, 0.0, 0.75]]))


def test_precomputed_rewards_return_empty_metadata_without_recomputing():
    data, tokenizer = reward_batch(["answer"])
    data.batch["rm_scores"] = torch.tensor([[0.75]])

    def unexpected_scorer(**kwargs):
        raise AssertionError("Precomputed rewards must bypass scoring")

    result = NaiveRewardManager(tokenizer, 0, compute_score=unexpected_scorer)(data, return_dict=True)
    assert result["reward_extra_info"] == {}
    torch.testing.assert_close(result["reward_tensor"], data.batch["rm_scores"])
