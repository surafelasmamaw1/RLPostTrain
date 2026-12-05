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

import json
import re


def think_format_reward(completions: list[list[dict[str, str]]], **kwargs) -> list[float]:
    r"""
    Reward function that checks if the reasoning process is enclosed within `"<think>"` and `"</think>"` tags. The
    function returns a reward of 1.0 if the format is correct, otherwise 0.0.

    Args:
        completions (`list[list[dict[str, str]]]`):
            List of completions to be evaluated. Each completion must be a list of one message, i.e., a dictionary
            containing the key `"content"` with the value being the text of the completion.
        **kwargs:
            Additional keyword arguments. This function does not use them, but they are required in the function
            signature to ensure compatibility with trainers like [`GRPOTrainer`].

    Returns:
        `list[float]`:
            A list of rewards, where each reward is 1.0 if the completion matches the expected format, otherwise 0.0.

    Example:
    ```python
    >>> from trl.rewards import think_format_reward

    >>> completions = [
    ...     [{"content": "<think>\nThis is my reasoning.\n</think>\nThis is my answer."}],
    ...     [{"content": "<think>\nThis is my reasoning.\nThis is my answer."}],
    ... ]
    >>> think_format_reward(completions)
    [1.0, 0.0]
    ```
    """
    if not completions:
        return []
    pattern = r"^<think>(?!.*<think>)(.*?)</think>.*$"
    completion_contents = [completion[0]["content"] for completion in completions]
    matches = [re.match(pattern, content, re.DOTALL | re.MULTILINE) for content in completion_contents]
    return [1.0 if match else 0.0 for match in matches]


def tag_format_reward(
    completions: list[str] | list[list[dict[str, str]]],
    tag: str = "answer",
    require_non_empty: bool = True,
    **kwargs,
) -> list[float]:
    """
    Reward function that checks whether each completion contains a single well-formed ``<tag>...</tag>`` block.

    Args:
        completions (`list[str]` or `list[list[dict[str, str]]]`):
            Completions to evaluate.
        tag (`str`, *optional*, defaults to `"answer"`):
            XML-style tag name to match.
        require_non_empty (`bool`, *optional*, defaults to `True`):
            Whether the text inside the tags must contain at least one non-whitespace character.
        **kwargs:
            Additional unused keyword arguments passed by trainers such as [`GRPOTrainer`].

    Returns:
        `list[float]`: `1.0` for each completion matching the tag format, `0.0` otherwise.
    """
    if not tag or not tag.isidentifier():
        raise ValueError(f"tag must be a non-empty identifier, got {tag!r}")
    if not completions:
        return []
    escaped = re.escape(tag)
    inner = r"(?=.*?\S)(.*?)" if require_non_empty else r"(.*?)"
    pattern = re.compile(rf"<{escaped}>(?!.*<{escaped}>){inner}</{escaped}>", re.DOTALL)
    rewards: list[float] = []
    for completion in completions:
        content = completion if isinstance(completion, str) else completion[0]["content"]
        matches = re.findall(rf"<{escaped}>", content)
        closing = re.findall(rf"</{escaped}>", content)
        ok = len(matches) == 1 and len(closing) == 1 and bool(pattern.search(content))
        rewards.append(1.0 if ok else 0.0)
    return rewards


def boxed_format_reward(completions: list[str] | list[list[dict[str, str]]], **kwargs) -> list[float]:
    r"""
    Reward function that checks whether each completion contains a non-empty ``\boxed{...}`` answer.

    Args:
        completions (`list[str]` or `list[list[dict[str, str]]]`):
            Completions to evaluate.
        **kwargs:
            Additional unused keyword arguments.

    Returns:
        `list[float]`: `1.0` if a non-empty ``\boxed{...}`` block is present, `0.0` otherwise.
    """
    if not completions:
        return []
    pattern = re.compile(r"\\boxed\{\s*([^{}]*\S[^{}]*)\s*\}")
    rewards: list[float] = []
    for completion in completions:
        content = completion if isinstance(completion, str) else completion[0]["content"]
        rewards.append(1.0 if pattern.search(content) else 0.0)
    return rewards


def json_format_reward(
    completions: list[str] | list[list[dict[str, str]]],
    required_keys: list[str] | None = None,
    **kwargs,
) -> list[float]:
    """
    Reward function that checks whether each completion is valid JSON (optionally fenced in ````json``)
    and contains all ``required_keys`` when specified.

    Args:
        completions (`list[str]` or `list[list[dict[str, str]]]`):
            Completions to evaluate.
        required_keys (`list[str]`, *optional*):
            Keys that must exist when the parsed JSON value is a dictionary.
        **kwargs:
            Additional unused keyword arguments.

    Returns:
        `list[float]`: `1.0` for valid matching JSON, `0.0` otherwise.
    """
    if not completions:
        return []
    fence_pattern = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)
    rewards: list[float] = []
    for completion in completions:
        raw = (completion if isinstance(completion, str) else completion[0]["content"]).strip()
        fenced = fence_pattern.search(raw)
        candidate = fenced.group(1).strip() if fenced else raw
        try:
            parsed = json.loads(candidate)
        except (ValueError, TypeError):
            rewards.append(0.0)
            continue
        if required_keys is not None:
            ok = isinstance(parsed, dict) and all(k in parsed for k in required_keys)
            rewards.append(1.0 if ok else 0.0)
        else:
            rewards.append(1.0)
    return rewards


def regex_format_reward(
    completions: list[str] | list[list[dict[str, str]]],
    pattern: str,
    flags: int = 0,
    **kwargs,
) -> list[float]:
    """
    Reward function that checks whether each completion matches a regular expression ``pattern``.

    Args:
        completions (`list[str]` or `list[list[dict[str, str]]]`):
            Completions to evaluate.
        pattern (`str`):
            Regular expression pattern to search for in each completion.
        flags (`int`, *optional*, defaults to `0`):
            Regex flags passed to `re.compile` (e.g. `re.DOTALL | re.MULTILINE`).
        **kwargs:
            Additional unused keyword arguments.

    Returns:
        `list[float]`: `1.0` if `pattern` matches, `0.0` otherwise.
    """
    if not pattern:
        raise ValueError("pattern must not be empty")
    if not completions:
        return []
    compiled = re.compile(pattern, flags)
    rewards: list[float] = []
    for completion in completions:
        content = completion if isinstance(completion, str) else completion[0]["content"]
        rewards.append(1.0 if compiled.search(content) else 0.0)
    return rewards


def markdown_code_block_reward(
    completions: list[str] | list[list[dict[str, str]]],
    language: str | None = None,
    require_non_empty: bool = True,
    **kwargs,
) -> list[float]:
    """
    Reward function that checks whether each completion contains a fenced Markdown code block.

    Args:
        completions (`list[str]` or `list[list[dict[str, str]]]`):
            Completions to evaluate.
        language (`str`, *optional*):
            Expected fence language tag (e.g. `"python"` or `"sql"`). If `None`, any fence tag is accepted.
        require_non_empty (`bool`, *optional*, defaults to `True`):
            Whether the fenced block must contain non-whitespace code.
        **kwargs:
            Additional unused keyword arguments.

    Returns:
        `list[float]`: `1.0` if a matching fenced code block is found, `0.0` otherwise.
    """
    if not completions:
        return []
    lang_part = re.escape(language) if language else r"[a-zA-Z0-9_+-]*"
    body_part = r"(?=.*?\S)(.*?)" if require_non_empty else r"(.*?)"
    pattern = re.compile(rf"```{lang_part}[ \t]*\r?\n{body_part}```", re.DOTALL)
    rewards: list[float] = []
    for completion in completions:
        content = completion if isinstance(completion, str) else completion[0]["content"]
        rewards.append(1.0 if pattern.search(content) else 0.0)
    return rewards

