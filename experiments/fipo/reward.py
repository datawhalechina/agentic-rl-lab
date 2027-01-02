"""Exact match on the last complete LaTeX box in a GSM8K response."""

import re


def extract_boxed(response):
    # Pairs of backslashes are line breaks, not the start of a box command.
    boxes = re.finditer(r"(?<!\\)(?:\\\\)*\\boxed\s*\{", response)
    for match in reversed(list(boxes)):
        depth = 1
        escaped = False
        for i in range(match.end(), len(response)):
            char = response[i]
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    return response[match.end() : i].strip() or None
    return None


def canonical_answer(value):
    text = str(value).strip().rstrip(".").strip()
    if re.fullmatch(r"[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?", text):
        return text.replace(",", "")
    return text


def reference_answer(solution):
    _, marker, answer = solution.rpartition("####")
    if not marker or not canonical_answer(answer):
        raise ValueError("Expected a GSM8K final answer after ####")
    return canonical_answer(answer)


def judge(response, reference) -> tuple[str | None, int]:
    prediction = extract_boxed(response)
    correct = prediction is not None and canonical_answer(
        prediction
    ) == canonical_answer(reference)
    return prediction, int(correct)
