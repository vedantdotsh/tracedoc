"""MMLongBench-Doc answer-type scoring, adapted from eval/eval_score.py.

Upstream revision d73f0dc0be7e0a2ff6a403d5fe65fcd96461f384, Apache-2.0.
See docs/third-party/MMLongBench-Doc-LICENSE.txt. Changes include literal-only
list parsing, zero for malformed predictions, and removal of diagnostic prints.
"""
import ast
import json
import math
import re


def clean(value):
    text = re.sub(r"\s*\([^)]*\)", "", str(value).lower().strip()).strip()
    text = re.sub(r"""^['"]|['"]$""", "", text).strip()
    return text.lstrip("$").strip().rstrip("%").strip()


def exact_string(text):
    return (
        "https://" in text or text.endswith((".py", "ipynb"))
        or text.startswith("page") or "a.m." in text or "p.m." in text
        or re.fullmatch(r"\b\d+(-\d+|\s\d+)?\b", text)
        or re.fullmatch(r"\b\d{4}[-\s]\d{2}([-\s]\d{2})?\b", text)
        or re.fullmatch(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}", text)
    )


def anls(reference, prediction):
    previous = list(range(len(reference) + 1))
    for index, char in enumerate(prediction, 1):
        current = [index]
        for column, expected in enumerate(reference, 1):
            current.append(min(current[-1] + 1, previous[column] + 1,
                               previous[column - 1] + (char != expected)))
        previous = current
    length = max(len(reference.upper()), len(prediction.upper()))
    similarity = 1 - (previous[-1] / length if length else 0)
    return similarity if similarity > 0.5 else 0.0


def number_matches(reference, prediction):
    def precision(value):
        return len(str(value).split(".")[-1]) if "." in str(value) else 3

    for value in (reference / 100, reference, reference * 100):
        decimals = max(min(precision(prediction), precision(value)), 2)
        if math.isclose(value, prediction, rel_tol=0.01) or round(value, decimals) == round(prediction, decimals):
            return True
    return False


def list_values(value):
    if isinstance(value, str) and value.startswith("["):
        try:
            value = ast.literal_eval(value)
        except (SyntaxError, ValueError):
            value = json.loads(value)
    return sorted(clean(item) for item in (value if isinstance(value, list) else [value]))


def numeric(value):
    try:
        float(value)
    except ValueError:
        return False
    return True


def score(reference, prediction, kind):
    """Score a structured answer. A malformed prediction receives zero."""
    if kind == "Int":
        try:
            return float(int(reference) == int(float(prediction)))
        except (ValueError, OverflowError):
            return 0.0
    if kind == "Float":
        try:
            return float(number_matches(float(clean(reference)), float(clean(prediction))))
        except ValueError:
            return 0.0
    if kind in ("Str", "None"):
        expected, actual = clean(reference), clean(prediction)
        return float(expected == actual) if exact_string(expected) else anls(expected, actual)
    if kind != "List":
        raise ValueError(f"Unknown benchmark answer type: {kind}")
    expected = list_values(reference)
    try:
        actual = list_values(prediction)
    except (ValueError, RecursionError):
        return 0.0
    if len(expected) != len(actual):
        return 0.0
    if not expected or numeric(expected[0]) or exact_string(expected[0]):
        return float("-".join(expected) == "-".join(actual))
    return min(anls(left, right) for left, right in zip(expected, actual))
