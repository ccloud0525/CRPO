import asyncio
import json
import runpy
from pathlib import Path

import pytest

from evaluation.src.data_loader import DataLoader
from evaluation.src.evaluator import Evaluator


def test_search_cache_round_trip(tmp_path):
    # Load the SQLite module without importing the GPU-backed browser tools.
    path = Path(__file__).parents[1] / "evaluation/src/tools/cache_manager.py"
    cache_type = runpy.run_path(str(path))["PreprocessCacheManager"]
    db = tmp_path / "search.db"
    cache = cache_type(db)
    response = {"organic": [{"description": "北京", "link": "https://example.org"}]}
    asyncio.run(cache.add_to_cache(" 中国首都 ", response))
    assert cache_type(db).hit_cache("中国首都") == response


@pytest.mark.parametrize(
    "dataset,record,expected",
    [
        ("xbench", {"question": "总计多少？", "answer": ["一百", "100"]}, ["一百", "100"]),
        ("gaia", {"Question": "Which city?", "answer": "London"}, "London"),
        ("aime25", {"problem": "2+3?", "answer": 5}, 5),
    ],
)
def test_dataset_schema_is_independent_of_parent_directory(tmp_path, dataset, record, expected):
    root = tmp_path / "gsm8k-and-other-benchmarks"
    directory = root / dataset
    directory.mkdir(parents=True)
    (directory / "test.jsonl").write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")
    questions, answers = DataLoader(dataset, root).load_data()
    assert questions == [next(iter(record.values()))]
    assert answers == [expected]


def test_qa_fallback_does_not_score_search_evidence_as_an_answer(tmp_path):
    evaluator = Evaluator("qa", str(tmp_path / "qa_output_1.json"))
    transcript = "<search>name</search><result>\nParis\n</result>"
    samples = [
        {"output": transcript, "answer": ["Paris"]},
        {"output": transcript + "London", "answer": ["City of London", "London"]},
    ]
    overall = asyncio.run(evaluator.run(samples))
    assert overall["num_valid_answer"] == "1 of 2"
    assert overall["f1"] == 0.5
