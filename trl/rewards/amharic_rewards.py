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
import unicodedata


_ETHIOPIC_PUNCTUATION = set("፡።፣፤፥፦፧፨")


def is_ethiopic_char(ch: str) -> bool:
    """Return ``True`` if ``ch`` is a character in the Unicode Ethiopic blocks."""
    if len(ch) != 1:
        return False
    code = ord(ch)
    return (
        0x1200 <= code <= 0x137F  # Ethiopic
        or 0x1380 <= code <= 0x139F  # Ethiopic Supplement
        or 0x2D80 <= code <= 0x2DDF  # Ethiopic Extended
        or 0xAB00 <= code <= 0xAB2F  # Ethiopic Extended-A
    )


def ethiopic_char_ratio(text: str) -> float:
    """Compute the fraction of non-whitespace characters in ``text`` that belong to Ethiopic script."""
    non_space = [ch for ch in text if not ch.isspace()]
    if not non_space:
        return 0.0
    ethiopic_count = sum(1 for ch in non_space if is_ethiopic_char(ch))
    return ethiopic_count / len(non_space)


_HOMOPHONE_GROUPS = (
    # h-series (ሀ/ሐ/ኀ -> ሀ)
    ("ሀሁሂሃሄህሆ", "ሐሑሒሓሔሕኾ"),
    ("ሀሁሂሃሄህሆ", "ኀኁኂኃኄኅኆ"),
    # s-series (ሠ -> ሰ)
    ("ሰሱሲሳሴስሶ", "ሠሡሢሣሤሥሦ"),
    # a-series (ዐ -> አ)
    ("አኡኢአኤእኦ", "ዐዑዒዓዔዕዖ"),
    # ts-series (ፀ -> ጸ)
    ("ጸጹጺጻጼጽጾ", "ፀፁፂፃፄፅፆ"),
)
_HOMOPHONE_TABLE = str.maketrans(
    "".join(src for _, src in _HOMOPHONE_GROUPS),
    "".join(dst for dst, _ in _HOMOPHONE_GROUPS),
)


def normalize_amharic_homophones(text: str) -> str:
    """
    Canonicalize standard Amharic homophone series (``ሐ/ኀ -> ሀ``, ``ሠ -> ሰ``, ``ዐ -> አ``, ``ፀ -> ጸ``).

    Useful for verifiable QA and exact-match grading where alternative Ethiopic spellings represent the same word.
    """
    return text.translate(_HOMOPHONE_TABLE)


def normalize_amharic_text(
    text: str,
    convert_wordspace: bool = True,
    normalize_homophones: bool = False,
) -> str:
    """
    Normalize Amharic text for verifiable comparison.

    Applies Unicode NFC normalization, optionally converts Ethiopic wordspace (``፡``) to ASCII space,
    optionally canonicalizes Amharic homophone characters, and collapses repeated whitespace.
    """
    out = unicodedata.normalize("NFC", text)
    if convert_wordspace:
        out = out.replace("፡", " ")
    if normalize_homophones:
        out = normalize_amharic_homophones(out)
    return " ".join(out.split())


_ETHIOPIC_UNITS = {"፩": 1, "፪": 2, "፫": 3, "፬": 4, "፭": 5, "፮": 6, "፯": 7, "፰": 8, "፱": 9}
_ETHIOPIC_TENS = {"፲": 10, "፳": 20, "፴": 30, "፵": 40, "፶": 50, "፷": 60, "፸": 70, "፹": 80, "፺": 90}
_REV_UNITS = {v: k for k, v in _ETHIOPIC_UNITS.items()}
_REV_TENS = {v: k for k, v in _ETHIOPIC_TENS.items()}


def ethiopic_to_int(text: str) -> int:
    """
    Parse an Ethiopic (Ge'ez) numeral string (``፩``..``፼``) into a positive integer.

    Examples: ``"፵፪" -> 42``, ``"፻" -> 100``, ``"፪፻፴፬" -> 234``.
    """
    s = text.strip()
    if not s:
        raise ValueError("Empty Ethiopic numeral string")
    total = 0
    hundred_group = 0
    current = 0
    for ch in s:
        if ch in _ETHIOPIC_UNITS or ch in _ETHIOPIC_TENS:
            current += _ETHIOPIC_UNITS.get(ch, 0) + _ETHIOPIC_TENS.get(ch, 0)
        elif ch == "፻":
            hundred_group += (current if current > 0 else 1) * 100
            current = 0
        elif ch == "፼":
            total += ((hundred_group + current) if (hundred_group + current) > 0 else 1) * 10000
            hundred_group = 0
            current = 0
        else:
            raise ValueError(f"Unsupported Ethiopic numeral character: {ch!r}")
    return total + hundred_group + current


def int_to_ethiopic(n: int) -> str:
    """Convert a positive integer (``1 <= n < 100_000_000``) into an Ethiopic (Ge'ez) numeral string."""
    if n <= 0 or n >= 100_000_000:
        raise ValueError(f"n ({n}) must be in [1, 99999999]")

    def _under_10000(val: int) -> str:
        if val == 0:
            return ""
        hundreds, rem = divmod(val, 100)
        parts: list[str] = []
        if hundreds:
            if hundreds > 1:
                parts.append(_under_100(hundreds))
            parts.append("፻")
        if rem:
            parts.append(_under_100(rem))
        return "".join(parts)

    def _under_100(val: int) -> str:
        tens, units = divmod(val, 10)
        return (_REV_TENS.get(tens * 10, "") if tens else "") + (_REV_UNITS.get(units, "") if units else "")

    myriads, rem = divmod(n, 10000)
    out: list[str] = []
    if myriads:
        if myriads > 1:
            out.append(_under_10000(myriads))
        out.append("፼")
    if rem:
        out.append(_under_10000(rem))
    return "".join(out)


def _extract_text(completion: str | list[dict[str, str]]) -> str:
    if isinstance(completion, str):
        return completion
    if completion and isinstance(completion, list) and isinstance(completion[0], dict):
        return completion[0].get("content", "")
    return ""


def amharic_script_reward(
    completions: list[str] | list[list[dict[str, str]]],
    min_ethiopic_ratio: float = 0.6,
    **kwargs,
) -> list[float]:
    """
    Reward function that enforces Amharic / Ethiopic script usage and prevents language drift.

    Returns ``1.0`` when ``ethiopic_char_ratio(text) >= min_ethiopic_ratio``, otherwise returns the scaled ratio
    ``ratio / min_ethiopic_ratio`` (or ``0.0`` for empty text).
    """
    if not 0.0 < min_ethiopic_ratio <= 1.0:
        raise ValueError(f"min_ethiopic_ratio {min_ethiopic_ratio} must be in (0.0, 1.0]")
    if not completions:
        return []
    rewards: list[float] = []
    for completion in completions:
        ratio = ethiopic_char_ratio(_extract_text(completion))
        if ratio >= min_ethiopic_ratio:
            rewards.append(1.0)
        else:
            rewards.append(ratio / min_ethiopic_ratio)
    return rewards


def amharic_punctuation_reward(completions: list[str] | list[list[dict[str, str]]], **kwargs) -> list[float]:
    """
    Reward function that checks whether non-empty Amharic completions end with proper Ethiopic punctuation
    (``።``, ``፧``) or standard terminal punctuation (``?``, ``!``).
    """
    if not completions:
        return []
    terminal = {"።", "፧", "?", "!"}
    rewards: list[float] = []
    for completion in completions:
        text = _extract_text(completion).strip()
        if not text:
            rewards.append(0.0)
        else:
            rewards.append(1.0 if text[-1] in terminal else 0.0)
    return rewards


_AMHARIC_ANSWER_RE = re.compile(r"(?:መልስ\s*[:፦]\s*|####\s*|\\boxed\{([^{}]+)\})(.+)?")


def amharic_exact_match_reward(
    completions: list[str] | list[list[dict[str, str]]],
    solution: list[str],
    normalize_homophones: bool = True,
    **kwargs,
) -> list[float]:
    """
    Verifiable Amharic QA exact-match reward.

    Extracts the answer after ``መልስ:`` / ``መልስ፦``, ``####``, or inside ``\\boxed{...}`` when present, normalizes
    Ethiopic wordspace, whitespace, and optionally homophone variants, and compares against ``solution``.
    """
    if not completions and not solution:
        return []
    if len(completions) != len(solution):
        raise ValueError(
            f"Length mismatch between completions ({len(completions)}) and solution ({len(solution)})."
        )

    boxed_re = re.compile(r"\\boxed\{([^{}]+)\}")
    marker_re = re.compile(r"(?:መልስ\s*[:፦]|####)\s*(.+)")
    rewards: list[float] = []
    for completion, gold in zip(completions, solution, strict=True):
        raw = _extract_text(completion)
        boxed = boxed_re.findall(raw)
        marked = marker_re.findall(raw)
        pred = boxed[-1] if boxed else (marked[-1] if marked else raw)
        pred_norm = normalize_amharic_text(pred, normalize_homophones=normalize_homophones).rstrip("።፧.!?,")
        gold_norm = normalize_amharic_text(str(gold), normalize_homophones=normalize_homophones).rstrip("።፧.!?,")
        rewards.append(1.0 if pred_norm == gold_norm else 0.0)
    return rewards


_ANY_NUM_OR_ETHIOPIC_RE = re.compile(r"([፩-፼]+|[-+]?\d[\d,]*(?:\.\d+)?)")


def _parse_numeric_or_ethiopic(text: str) -> float | None:
    boxed_re = re.compile(r"\\boxed\{([^{}]+)\}")
    marker_re = re.compile(r"(?:መልስ\s*[:፦]|####)\s*([^\n]+)")
    target = text
    for pat in (boxed_re, marker_re):
        found = pat.findall(text)
        if found:
            target = found[-1]
            break
    tokens = _ANY_NUM_OR_ETHIOPIC_RE.findall(target)
    if not tokens:
        return None
    last = tokens[-1]
    if any(ch in _ETHIOPIC_UNITS or ch in _ETHIOPIC_TENS or ch in ("፻", "፼") for ch in last):
        try:
            return float(ethiopic_to_int(last))
        except ValueError:
            return None
    return float(last.replace(",", ""))


def amharic_arithmetic_reward(
    completions: list[str] | list[list[dict[str, str]]],
    solution: list[str | int | float],
    tolerance: float = 1e-6,
    **kwargs,
) -> list[float]:
    """
    Verifiable arithmetic reward for Amharic completions supporting both Arabic (``42``) and Ethiopic (``፵፪``) numerals.
    """
    if not completions and not solution:
        return []
    if len(completions) != len(solution):
        raise ValueError(
            f"Length mismatch between completions ({len(completions)}) and solution ({len(solution)})."
        )

    rewards: list[float] = []
    for completion, gold in zip(completions, solution, strict=True):
        gold_val = _parse_numeric_or_ethiopic(str(gold))
        pred_val = _parse_numeric_or_ethiopic(_extract_text(completion))
        if gold_val is None or pred_val is None:
            rewards.append(0.0)
        else:
            rewards.append(1.0 if abs(pred_val - gold_val) <= tolerance else 0.0)
    return rewards


_AMHARIC_MCQ_RE = re.compile(
    r"(?:\\boxed\{\s*\(?([A-Eሀለሐመሠ])\)?\s*\}|(?:መልስ|answer|choice)\s*(?:[:፦]|is)\s*\(?([A-Eሀለሐመሠ])\)?|\b([A-E])\b|([ሀለሐመሠ]))",
    re.IGNORECASE,
)


def amharic_multiple_choice_reward(
    completions: list[str] | list[list[dict[str, str]]],
    solution: list[str],
    **kwargs,
) -> list[float]:
    """
    Verifiable multiple-choice reward supporting both Latin (``A``–``E``) and Ge'ez (``ሀ``, ``ለ``, ``ሐ``, ``መ``, ``ሠ``) labels.
    """
    if not completions and not solution:
        return []
    if len(completions) != len(solution):
        raise ValueError(
            f"Length mismatch between completions ({len(completions)}) and solution ({len(solution)})."
        )

    rewards: list[float] = []
    for completion, gold in zip(completions, solution, strict=True):
        gold_tok = str(gold).strip().strip("()").upper()
        matches = _AMHARIC_MCQ_RE.findall(_extract_text(completion))
        if not matches:
            rewards.append(0.0)
            continue
        last_groups = matches[-1]
        pred_tok = next((g.upper() for g in last_groups if g), "")
        rewards.append(1.0 if pred_tok == gold_tok else 0.0)
    return rewards


_PUNCT_STRIP_CHARS = "".join(_ETHIOPIC_PUNCTUATION) + ".,!?;:\"'()[]{}"


def amharic_word_tokens(text: str, normalize_homophones: bool = False) -> list[str]:
    """
    Split Amharic text into word tokens, converting Ethiopic wordspace (``፡``) and stripping Ethiopic/ASCII
    punctuation from token boundaries.
    """
    normalized = normalize_amharic_text(text, convert_wordspace=True, normalize_homophones=normalize_homophones)
    tokens: list[str] = []
    for raw in normalized.split():
        tok = raw.strip(_PUNCT_STRIP_CHARS)
        if tok:
            tokens.append(tok)
    return tokens


def get_amharic_repetition_penalty_reward(
    ngram_size: int = 2,
    max_penalty: float = -1.0,
    normalize_homophones: bool = True,
):
    """
    Word-level n-gram repetition penalty tailored for Amharic completions.

    Uses :func:`amharic_word_tokens` so repeated words separated by Ethiopic punctuation (``፡``, ``።``, ``፣``)
    or homophone variants are accurately penalized.
    """
    if ngram_size <= 0:
        raise ValueError(f"ngram_size {ngram_size} should be positive")
    if max_penalty > 0:
        raise ValueError(f"max_penalty {max_penalty} should not be positive")
    return _AmharicRepetitionPenalty(ngram_size, max_penalty, normalize_homophones)


class _AmharicRepetitionPenalty:
    __name__ = "amharic_repetition_penalty_reward"

    def __init__(self, ngram_size: int, max_penalty: float, normalize_homophones: bool):
        self.ngram_size = ngram_size
        self.max_penalty = max_penalty
        self.normalize_homophones = normalize_homophones

    def __call__(self, completions: list[str] | list[list[dict[str, str]]], **kwargs) -> list[float]:
        rewards: list[float] = []
        for completion in completions:
            words = amharic_word_tokens(_extract_text(completion), normalize_homophones=self.normalize_homophones)
            if len(words) < self.ngram_size:
                rewards.append(0.0)
                continue
            ngrams = list(zip(*[words[i:] for i in range(self.ngram_size)], strict=False))
            scaling = 1.0 - len(set(ngrams)) / len(ngrams)
            rewards.append(scaling * self.max_penalty if scaling else 0.0)
        return rewards


_LATIN_WORD_RE = re.compile(r"\b[A-Za-z]{2,}\b")


def amharic_code_switch_penalty(
    completions: list[str] | list[list[dict[str, str]]],
    allowed_terms: set[str] | None = None,
    max_penalty: float = -1.0,
    **kwargs,
) -> list[float]:
    """
    Penalize unintended Latin-alphabet code-switching inside Amharic completions.

    Computes the fraction of word tokens containing ASCII Latin words (excluding ``allowed_terms`` such as
    acronyms like ``AI`` or ``GRPO``) and scales by ``max_penalty``.
    """
    if max_penalty > 0:
        raise ValueError(f"max_penalty {max_penalty} should not be positive")
    if not completions:
        return []
    allowed = {t.lower() for t in (allowed_terms or ())}
    rewards: list[float] = []
    for completion in completions:
        text = _extract_text(completion)
        words = amharic_word_tokens(text)
        if not words:
            rewards.append(0.0)
            continue
        latin_words = [w for w in _LATIN_WORD_RE.findall(text) if w.lower() not in allowed]
        ratio = min(1.0, len(latin_words) / len(words))
        rewards.append(ratio * max_penalty if ratio > 0 else 0.0)
    return rewards
