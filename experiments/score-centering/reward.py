"""Grade GSM8K responses by their last boxed answer."""

import re

BOXED_ANSWER = re.compile(r"\\boxed\{([^}]+)\}")


def canonical_number(value):
    return value.replace(",", "").strip().rstrip(".")


def reference_answer(solution):
    _, marker, answer = solution.partition("####")
    if not marker or not answer.strip():
        raise ValueError("Expected a GSM8K solution with a final answer after ####")
    return canonical_number(answer)


def judge(response, reference):
    """Return the reported answer and its binary exact-match reward."""
    prediction = None
    for match in BOXED_ANSWER.finditer(response):
        prediction = match[1].strip()
    correct = prediction is not None and canonical_number(prediction) == reference
    return prediction, int(correct)
