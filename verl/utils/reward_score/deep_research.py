import re
import string
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple, Union

_TAGS = re.compile(r"</?(?:think|answer|search|python|result)>")


def _validate_format(text: str, allowed_tools: set[str]) -> Tuple[bool, str]:
    """Validate paired reasoning, tool/result, and final-answer blocks."""
    stack = []
    pending_tool = None
    thought = False
    answered = False
    for match in _TAGS.finditer(text):
        token = match.group()
        tag = token.strip("</>")
        closing = token.startswith("</")
        # Tool observations are opaque context and may quote trajectory tags.
        if stack and stack[-1] == "result" and token != "</result>":
            continue
        if closing:
            if not stack or stack[-1] != tag:
                return False, f"{token} has no matching opening tag"
            stack.pop()
            if tag in allowed_tools:
                pending_tool = tag
            elif tag == "result":
                pending_tool = None
            elif tag == "think":
                thought = True
            elif tag == "answer":
                answered = True
            continue
        if answered:
            return False, "<answer> must be the final block"
        if tag in {"search", "python"} and tag not in allowed_tools:
            return False, f"<{tag}> is not an allowed tool"
        if pending_tool is not None and tag != "result":
            return False, f"{pending_tool}/result tags are incomplete"
        if tag == "result":
            if pending_tool is None:
                return False, "<result> must follow a tool call"
            if stack not in ([], ["think"]):
                return False, "tool/result tags are nested in the wrong order"
        elif tag in allowed_tools:
            if stack not in ([], ["think"]):
                return False, "tool tags are nested in the wrong order"
        elif tag == "think":
            if stack:
                return False, "<think> tags must not be nested"
        elif tag == "answer":
            if stack or not thought:
                return False, "<answer> must follow a completed <think> block"
        stack.append(tag)
    if stack or pending_tool is not None:
        return False, "reasoning or tool/result tags are incomplete"
    if not thought:
        return False, "<think> or </think> not found"
    if not answered:
        return False, "<answer> or </answer> not found"
    answer = extract_answer(text)
    boxed = last_boxed_only_string(answer)
    if boxed is None or not boxed.startswith("\\boxed{"):
        return False, "answer is missing \\boxed{} format"
    return True, "format is correct"


def validate_format(text: str) -> Tuple[bool, str]:
    """Validate a trajectory containing search and/or Python tool calls."""
    return _validate_format(text, {"search", "python"})


def validate_format_python(text: str) -> Tuple[bool, str]:
    """Validate a trajectory restricted to Python tool calls."""
    return _validate_format(text, {"python"})


def extract_answer(text: str) -> Optional[str]:
    """Extract the content of the final-answer block."""
    start = text.rfind("<answer>")
    if start == -1:
        return None
    start += len("<answer>")
    end = text.find("</answer>", start)
    return text[start:end] if end != -1 else None


def remove_boxed(s: str) -> str:
    """Remove a complete LaTeX box wrapper."""
    if s.startswith("\\boxed "):
        return s[len("\\boxed "):]
    for prefix in ("\\boxed{", "\\fbox{"):
        if s.startswith(prefix) and s.endswith("}"):
            return s[len(prefix):-1]
    raise ValueError("Expected a complete LaTeX box")


def last_boxed_only_string(text: str) -> Optional[str]:
    """Extract the last LaTeX box, preserving nested braces."""
    match = None
    for candidate in re.finditer(r"\\(?:boxed|fbox)(?:\{| )", text):
        match = candidate
    if match is None:
        return None
    if match.group().endswith(" "):
        return text[match.start():].split("$", 1)[0]
    depth = 1
    for i in range(match.end(), len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[match.start():i + 1]
    return None


def normalize_answer(s: str) -> str:
    """Apply the QA reward's lowercase, punctuation, article, and whitespace normalization."""
    text = "".join(ch for ch in s.lower() if ch not in string.punctuation)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def get_f1_score(prediction: str, ground_truths: Union[str, List[str]]) -> float:
    """Return the best normalized token F1 over all accepted answer aliases."""
    if isinstance(ground_truths, str):
        ground_truths = [ground_truths]
    normalized_prediction = normalize_answer(prediction)
    prediction_tokens = normalized_prediction.split()
    prediction_counts = Counter(prediction_tokens)
    best_f1 = 0.0
    categorical_answers = {"yes", "no", "noanswer"}
    for ground_truth in ground_truths:
        normalized_ground_truth = normalize_answer(ground_truth)
        if (normalized_prediction in categorical_answers or normalized_ground_truth in categorical_answers) and normalized_prediction != normalized_ground_truth:
            continue
        ground_truth_tokens = normalized_ground_truth.split()
        num_same = sum((prediction_counts & Counter(ground_truth_tokens)).values())
        if num_same:
            best_f1 = max(best_f1, 2.0 * num_same / (len(prediction_tokens) + len(ground_truth_tokens)))
    return best_f1


# Markers written by python_tool.py into <result> when execution fails.
_PYTHON_ERROR_MARKERS = ("Traceback", "Error:", "Execution timeout", "Execution exception")


def extract_tool_blocks(text: str) -> List[Tuple[str, str]]:
    """Extract tool types and their result contents in trajectory order."""
    pattern = re.compile(r"<(python|search)>.*?</\1>\s*<result>(.*?)</result>", re.DOTALL)
    return [(match.group(1), match.group(2).strip()) for match in pattern.finditer(text)]


def detect_python_error(result_content: str) -> bool:
    """Return whether a Python result reports an execution failure."""
    return any(marker in result_content for marker in _PYTHON_ERROR_MARKERS)


def format_python_error(result_content: str, max_trace_lines: int = 3, max_line_chars: int = 200, max_total_chars: int = 600) -> str:
    """Render a bounded failure header and traceback tail for teacher feedback."""
    content = result_content.strip()
    if "Execution timeout" in content:
        return "Time Limit Exceeded: your code did not finish in time. Make it more efficient."
    header = "Execution Error" if "Execution exception" in content else "Runtime Error"
    lines = [line.rstrip() for line in content.splitlines() if line.strip()]
    if not lines:
        return f"{header}: execution failed."
    tail = [line[:max_line_chars] + ("..." if len(line) > max_line_chars else "") for line in lines[-max_trace_lines:]]
    rendered = "\n".join(tail)
    if len(rendered) > max_total_chars:
        rendered = rendered[:max_total_chars] + "..."
    return f"{header}:\n{rendered}"


def build_wrong_answer_feedback(response: str, answer: str, ground_truth: Any, correctness_feedback: bool = False) -> str:
    """Prefer execution errors, missing tool use, then general reflection feedback.

    Search results may contain intermediate evidence; they are not judged by
    whether they contain the final answer.
    """
    blocks = extract_tool_blocks(response)
    python_errors = [content for tool, content in blocks if tool == "python" and detect_python_error(content)]
    if python_errors:
        return (
            f"Your answer is incorrect. {len(python_errors)} of your python code executions failed. The last failure was:\n"
            + format_python_error(python_errors[-1])
            + "\nFix the code and recompute before answering."
        )
    if not blocks:
        return (
            "Your answer is incorrect. You answered without using the search or python tool. "
            "Gather evidence or compute before giving the final answer."
        )
    if correctness_feedback:
        return f"Your answer is incorrect. The correct answer is {ground_truth}."
    return "Your answer is incorrect. Please reflect on your reasoning and search process, and try again."


def compute_score(data_source: str, solution_str: str, ground_truth: Any, extra_info: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Score format (-1), answer F1, and the existing 0.1 multi-tool bonus.

    ``success`` reports complete answer correctness independently of that bonus,
    so partial-credit trajectories cannot become successful teacher examples.
    """
    result = {"score": 0, "reason": "", "feedback": "", "answer": "", "f1_score": 0.0, "success": False}
    valid_template, reason = validate_format(solution_str)
    if not valid_template:
        result.update(
            score=-1,
            reason=f"bad format: {reason}",
            feedback=(
                f"Your answer had the wrong format. {reason}. Use paired <think>...</think> blocks, "
                "follow each <search> or <python> call with <result>...</result>, "
                "and end with <answer>\\boxed{your_answer}</answer>."
            ),
        )
        return result
    answer = remove_boxed(last_boxed_only_string(extract_answer(solution_str)))
    f1_score = get_f1_score(answer, ground_truth)
    result.update(answer=answer, f1_score=f1_score, success=f1_score == 1.0)
    if f1_score > 0:
        multi_tool = {tool for tool, _ in extract_tool_blocks(solution_str)} == {"search", "python"}
        result["score"] = f1_score + (0.1 if multi_tool else 0.0)
        outcome = "correct" if result["success"] else "partial"
        result["reason"] = f"{outcome} answer, F1: {f1_score}" + (" and multi-tool bonus: 0.1" if multi_tool else "")
    else:
        result["reason"] = f"wrong answer but good format: {answer}"
    if not result["success"]:
        correctness_feedback = bool(extra_info.get("correctness_feedback", False)) if extra_info else False
        result["feedback"] = build_wrong_answer_feedback(solution_str, answer, ground_truth, correctness_feedback)
    return result
