# Copyright 2020-2026 The HuggingFace Team. All rights reserved.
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

import re
from collections.abc import Sequence


_BOXED_PATTERN = re.compile(r"\\boxed\{([^{}]+)\}")
_HASH_PATTERN = re.compile(r"####\s*([-+]?\d[\d,]*(?:\.\d+)?)")
_NUMBER_PATTERN = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")


def _extract_completion_text(completion: str | list[dict[str, str]]) -> str:
    if isinstance(completion, str):
        return completion
    if completion and isinstance(completion, list) and isinstance(completion[0], dict):
        return completion[0].get("content", "")
    return ""


def _parse_last_number(text: str) -> float | None:
    for pattern in (_BOXED_PATTERN, _HASH_PATTERN):
        matches = pattern.findall(text)
        if matches:
            inner = _NUMBER_PATTERN.findall(matches[-1])
            if inner:
                return float(inner[-1].replace(",", ""))
    matches = _NUMBER_PATTERN.findall(text)
    if not matches:
        return None
    return float(matches[-1].replace(",", ""))


def arithmetic_accuracy_reward(
    completions: list[str] | list[list[dict[str, str]]],
    solution: list[str | int | float],
    tolerance: float = 1e-6,
    **kwargs,
) -> list[float]:
    """
    Reward function for verifiable arithmetic tasks that extracts the final numeric answer from each completion.

    Supports answers formatted inside ``\\boxed{...}``, after ``####``, or as the final number in the completion.
    Returns ``1.0`` when the parsed number matches ``solution`` within ``tolerance``, and ``0.0`` otherwise.

    Args:
        completions (`list[str]` or `list[list[dict[str, str]]]`):
            Model completions to grade.
        solution (`list[str | int | float]`):
            Ground-truth numeric answers corresponding to each completion.
        tolerance (`float`, *optional*, defaults to `1e-6`):
            Absolute tolerance used when comparing parsed floating-point values.
        **kwargs:
            Additional unused keyword arguments passed by trainers such as [`GRPOTrainer`].

    Returns:
        `list[float]`: Binary rewards (`1.0` or `0.0`) for each completion.
    """
    if not completions and not solution:
        return []
    if len(completions) != len(solution):
        raise ValueError(
            f"Length mismatch between completions ({len(completions)}) and solution ({len(solution)})."
        )

    rewards: list[float] = []
    for completion, gold in zip(completions, solution, strict=True):
        gold_val = _parse_last_number(str(gold))
        pred_val = _parse_last_number(_extract_completion_text(completion))
        if gold_val is None or pred_val is None:
            rewards.append(0.0)
        else:
            rewards.append(1.0 if abs(pred_val - gold_val) <= tolerance else 0.0)
    return rewards


def ngram_repetition_rate(token_ids: Sequence[int], ngram_size: int = 3) -> float:
    """
    Compute the fraction of repeated n-grams in ``token_ids``.

    Returns ``0.0`` when ``len(token_ids) < ngram_size``.
    """
    if ngram_size <= 0:
        raise ValueError(f"ngram_size {ngram_size} should be positive")
    if len(token_ids) < ngram_size:
        return 0.0
    ngrams = list(zip(*[token_ids[i:] for i in range(ngram_size)], strict=False))
    return 1.0 - len(set(ngrams)) / len(ngrams)


def distinct_ngram_ratio(token_ids: Sequence[int], ngram_size: int = 3) -> float:
    """
    Compute the fraction of unique n-grams in ``token_ids`` (``1.0 - ngram_repetition_rate``).

    Returns ``1.0`` when ``len(token_ids) < ngram_size``.
    """
    return 1.0 - ngram_repetition_rate(token_ids, ngram_size=ngram_size)


def arithmetic_step_reward(
    completions: list[str] | list[list[dict[str, str]]],
    solution: list[str | int | float],
    format_weight: float = 0.25,
    tolerance: float = 1e-6,
    **kwargs,
) -> list[float]:
    """
    Shaped reward for arithmetic tasks combining format credit and exact numeric accuracy.

    Awards ``format_weight`` when the completion explicitly presents its answer using ``\\boxed{...}`` or ``####``,
    and awards the remaining ``1.0 - format_weight`` when the parsed answer matches ``solution`` within ``tolerance``.
    """
    if not 0.0 <= format_weight <= 1.0:
        raise ValueError(f"format_weight {format_weight} must be in [0.0, 1.0]")
    if not completions and not solution:
        return []
    if len(completions) != len(solution):
        raise ValueError(
            f"Length mismatch between completions ({len(completions)}) and solution ({len(solution)})."
        )

    rewards: list[float] = []
    for completion, gold in zip(completions, solution, strict=True):
        text = _extract_completion_text(completion)
        has_marker = bool(_BOXED_PATTERN.search(text) or _HASH_PATTERN.search(text))
        gold_val = _parse_last_number(str(gold))
        pred_val = _parse_last_number(text)
        correct = gold_val is not None and pred_val is not None and abs(pred_val - gold_val) <= tolerance
        score = (format_weight if has_marker else 0.0) + ((1.0 - format_weight) if correct else 0.0)
        rewards.append(score)
    return rewards


def exact_match_reward(
    completions: list[str] | list[list[dict[str, str]]],
    solution: list[str],
    normalize_whitespace: bool = True,
    case_sensitive: bool = False,
    **kwargs,
) -> list[float]:
    """
    Verifiable string-matching reward for QA and short-answer tasks.

    Extracts text inside ``\\boxed{...}`` or after ``####`` if present; otherwise compares the full completion.
    """
    if not completions and not solution:
        return []
    if len(completions) != len(solution):
        raise ValueError(
            f"Length mismatch between completions ({len(completions)}) and solution ({len(solution)})."
        )

    def _norm(s: str) -> str:
        out = " ".join(s.split()) if normalize_whitespace else s.strip()
        return out if case_sensitive else out.lower()

    hash_text_re = re.compile(r"####\s*(.+)")
    rewards: list[float] = []
    for completion, gold in zip(completions, solution, strict=True):
        raw = _extract_completion_text(completion)
        boxed = _BOXED_PATTERN.findall(raw)
        hashed = hash_text_re.findall(raw)
        pred = boxed[-1] if boxed else (hashed[-1] if hashed else raw)
        rewards.append(1.0 if _norm(pred) == _norm(str(gold)) else 0.0)
    return rewards


_MCQ_CHOICE_RE = re.compile(
    r"(?:\\boxed\{\s*\(?([A-E])\)?\s*\}|(?:answer|choice)\s*(?:is|:)\s*\(?([A-E])\)?|\b([A-E])\b)",
    re.IGNORECASE,
)


def multiple_choice_reward(
    completions: list[str] | list[list[dict[str, str]]],
    solution: list[str],
    **kwargs,
) -> list[float]:
    """
    Verifiable reward for multiple-choice questions (choices ``A`` through ``E``).

    Extracts answers formatted as ``\\boxed{B}``, ``Answer: B``, ``(B)``, or the final standalone choice letter.
    """
    if not completions and not solution:
        return []
    if len(completions) != len(solution):
        raise ValueError(
            f"Length mismatch between completions ({len(completions)}) and solution ({len(solution)})."
        )

    rewards: list[float] = []
    for completion, gold in zip(completions, solution, strict=True):
        gold_letter = str(gold).strip().strip("()").upper()
        matches = _MCQ_CHOICE_RE.findall(_extract_completion_text(completion))
        if not matches:
            rewards.append(0.0)
            continue
        last_groups = matches[-1]
        pred_letter = next((g.upper() for g in last_groups if g), "")
        rewards.append(1.0 if pred_letter == gold_letter else 0.0)
    return rewards

