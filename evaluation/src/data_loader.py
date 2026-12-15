import sys
import os

sys.path.append(os.getcwd())

import json
from typing import List, Tuple

from .utils import extract_solution, last_boxed_only_string, remove_boxed


class DataLoader:
    """Loading Datasets"""

    def __init__(self, dataset_name, data_path: str):
        """
        Args:
            dataset_name
            data_path
        """
        self.dataset_name = dataset_name
        self.data_path = os.path.join(data_path, dataset_name, 'test.jsonl')

    def load_data(self) -> Tuple[List[str], List[str]]:
        """
        Load dataset

        Returns:
            (questions, answers)
        """
        questions = []
        answers = []

        print(f"Loading dataset from {self.data_path}")

        if self.dataset_name in {"aime24", "amc23", "gsm8k", "tabmwp", "gaokao2023en", "college_math"}:
            with open(self.data_path, "r", encoding="utf-8") as f:
                for line in f:
                    data = json.loads(line)
                    questions.append(data["question"])
                    answer = data["answer"]
                    if self.dataset_name == "gsm8k":
                        answer = extract_solution(answer)
                    answers.append(answer)
        elif self.dataset_name in {"svamp", "asdiv"}:
            with open(self.data_path, "r", encoding="utf-8") as f:
                for line in f:
                    data = json.loads(line)
                    body = data["body"] if "body" in data else data["Body"]
                    question = (
                        data["question"] if "question" in data else data["Question"]
                    )
                    answer = data["answer"] if "answer" in data else data["Answer"]
                    if self.dataset_name == "asdiv":
                        answer = answer.split(" (")[0]
                    questions.append(body + " " + question)
                    answers.append(answer)
        elif self.dataset_name == "mawps":
            with open(self.data_path, "r", encoding="utf-8") as f:
                for line in f:
                    data = json.loads(line)
                    questions.append(data["input"])
                    answers.append(data["target"])
        elif self.dataset_name == "carp_en":
            with open(self.data_path, "r", encoding="utf-8") as f:
                for line in f:
                    data = json.loads(line)
                    questions.append(data["content"])
                    answers.append(data["answer"])
        elif self.dataset_name == "minerva_math":
            with open(self.data_path, "r", encoding="utf-8") as f:
                for line in f:
                    data = json.loads(line)
                    question = data["problem"]
                    answer = data["solution"]
                    try:
                        answer = remove_boxed(last_boxed_only_string(answer))
                    except:
                        pass
                    questions.append(question)
                    answers.append(answer)
        elif self.dataset_name == "olympiadbench":
            with open(self.data_path, "r", encoding="utf-8") as f:
                for line in f:
                    data = json.loads(line)
                    questions.append(data["question"])
                    answers.append(data["final_answer"][0])
        elif self.dataset_name in {"math", "aime25"}:
            with open(self.data_path, "r", encoding="utf-8") as f:
                for line in f:
                    data = json.loads(line)
                    questions.append(data["problem"])
                    answers.append(data["answer"])
        elif self.dataset_name == "gaia":
            with open(self.data_path, "r", encoding="utf-8") as f:
                for line in f:
                    data = json.loads(line)
                    questions.append(data["Question"])
                    answers.append(data["answer"])
        else:
            with open(self.data_path, "r", encoding="utf-8") as f:
                for line in f:
                    data = json.loads(line)
                    questions.append(data["question"])
                    answers.append(data["answer"])

        print(f"Loading {len(questions)} samples from {self.data_path}...")
        return questions, answers
