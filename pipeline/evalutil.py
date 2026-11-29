"""GSM8K exact-match scoring (pure Python)."""
from __future__ import annotations

import re

_NUM = re.compile(r"-?\d[\d,]*\.?\d*")


def _norm(s: str) -> str | None:
    s = s.replace(",", "").rstrip(".")
    try:
        f = float(s)
    except ValueError:
        return None
    return str(int(f)) if f == int(f) else str(f)


def gold_answer(answer_field: str) -> str | None:
    """GSM8K gold answers end with '#### <number>'."""
    return _norm(answer_field.split("####")[-1].strip()) if "####" in answer_field else None


def predicted_answer(generation: str) -> str | None:
    """Use '#### N' if present, else the last number in the text."""
    if "####" in generation:
        m = _NUM.search(generation.split("####")[-1])
        return _norm(m.group()) if m else None
    nums = _NUM.findall(generation)
    return _norm(nums[-1]) if nums else None


def exact_match(generations: list[str], gold_fields: list[str]) -> float:
    assert len(generations) == len(gold_fields)
    hits = sum(1 for g, a in zip(generations, gold_fields)
               if gold_answer(a) is not None and predicted_answer(g) == gold_answer(a))
    return hits / len(gold_fields) if gold_fields else 0.0
