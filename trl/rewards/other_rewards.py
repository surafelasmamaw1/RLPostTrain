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

from collections.abc import Callable


def get_repetition_penalty_reward(ngram_size: int = 3, max_penalty: float = -1.0) -> Callable:
    # docstyle-ignore
    r"""
    Reward function that penalizes repeated n-grams in a completion, used to discourage degenerate, repetitive text
    (a common failure mode and reward-hacking strategy when length- or format-shaping rewards are used). Reference:
    Appendix C.2 of the "Demystifying Long Chain-of-Thought Reasoning" paper (https://huggingface.co/papers/2502.03373).

    The penalty is proportional to the fraction of repeated n-grams in the completion:

    $$
    R_{\text{repetition}}(y) = \left(1 - \frac{\#\,\text{unique } n\text{-grams}}{\#\,\text{total } n\text{-grams}}\right) \times p
    $$

    where $p$ is `max_penalty`. A completion with no repeated n-gram gets a reward of `0.0`, while a fully repetitive
    one approaches `max_penalty`. The n-grams are computed over the completion token ids (the paper applies the penalty
    to repeated tokens), so the reward is tokenizer-defined and language-agnostic. Completions with fewer than
    `ngram_size` tokens get a reward of `0.0`.

    Args:
        ngram_size (`int`, *optional*, defaults to `3`):
            Size of the token n-grams to consider.
        max_penalty (`float`, *optional*, defaults to `-1.0`):
            Most negative penalty, applied to a fully repetitive completion. Must be non-positive.

    Returns:
        `Callable`:
            A reward function that takes a list of completion token ids and returns a list of penalties (each in
            `[max_penalty, 0.0]`).

    Example:
    ```python
    >>> from trl.rewards import get_repetition_penalty_reward

    >>> repetition_penalty = get_repetition_penalty_reward(ngram_size=2, max_penalty=-1.0)
    >>> completion_ids = [[1, 2, 3, 4], [5, 5, 5, 5, 5]]
    >>> repetition_penalty(completion_ids)
    [0.0, -0.75]
    ```
    """
    if ngram_size <= 0:
        raise ValueError(f"ngram_size {ngram_size} should be positive")
    if max_penalty > 0:
        raise ValueError(f"max_penalty {max_penalty} should not be positive")
    return _RepetitionPenalty(ngram_size, max_penalty)


class _RepetitionPenalty:
    # Callable class rather than a closure so the reward stays picklable: the async GRPO rollout
    # worker forwards reward funcs to a spawned child process, and closures can't be pickled.
    __name__ = "repetition_penalty_reward"

    def __init__(self, ngram_size: int, max_penalty: float):
        self.ngram_size = ngram_size
        self.max_penalty = max_penalty

    def __call__(self, completion_ids: list[list[int]], **kwargs) -> list[float]:
        rewards = []
        for ids in completion_ids:
            if len(ids) < self.ngram_size:
                rewards.append(0.0)
                continue
            ngrams = list(zip(*[ids[i:] for i in range(self.ngram_size)], strict=False))
            scaling = 1 - len(set(ngrams)) / len(ngrams)
            rewards.append(scaling * self.max_penalty if scaling else 0.0)
        return rewards


def get_soft_overlong_punishment(max_completion_len: int, soft_punish_cache: int) -> Callable:
    # docstyle-ignore
    r"""
    Reward function that penalizes overlong completions. It is used to penalize overlong completions, but not to reward
    shorter completions. Reference: Eq. (13) from the DAPO paper (https://huggingface.co/papers/2503.14476)

    $$
    R_{\text{length}}(y) = \begin{cases}
    0, & |y| \le L_{\max} - L_{\text{cache}} \\
    \dfrac{(L_{\max} - L_{\text{cache}}) - |y|}{L_{\text{cache}}}, & L_{\max} - L_{\text{cache}} < |y| \le L_{\max} \\
    -1, & L_{\max} < |y|
    \end{cases}
    $$

    Args:
        max_completion_len (`int`):
            Maximum length of the completion,  \( L_{\max} \).
        soft_punish_cache (`int`):
            Minimum length of the completion,  \( L_{\text{cache}} \). If set to `0`, no minimum length is applied.

    Example:
    ```python
    >>> from trl.rewards import get_soft_overlong_punishment

    >>> soft_overlong_punishment = get_soft_overlong_punishment(max_completion_len=100, soft_punish_cache=20)
    >>> completion_ids = [[1] * 90]  # simulating a completion with 90 tokens. 90 is between 80 and 100.
    >>> soft_overlong_punishment(completion_ids)
    [-0.5]
    ```
    """
    if max_completion_len <= 0:
        raise ValueError(f"max_completion_len {max_completion_len} should be positive")
    if soft_punish_cache < 0:
        raise ValueError(f"soft_punish_cache {soft_punish_cache} should be non-negative")
    return _SoftOverlongPunishment(max_completion_len, soft_punish_cache)


class _SoftOverlongPunishment:
    # Callable class rather than a closure so the reward stays picklable: the async GRPO rollout
    # worker forwards reward funcs to a spawned child process, and closures can't be pickled.
    # `__name__` mirrors the old inner-function name so metric logging keys are unchanged.
    __name__ = "soft_overlong_punishment_reward"

    def __init__(self, max_completion_len: int, soft_punish_cache: int):
        self.max_completion_len = max_completion_len
        self.soft_punish_cache = soft_punish_cache

    def __call__(self, completion_ids: list[list[int]], **kwargs) -> list[float]:
        rewards = []
        for ids in completion_ids:
            completion_length = len(ids)
            if completion_length <= self.max_completion_len - self.soft_punish_cache:
                rewards.append(0.0)
            elif self.max_completion_len - self.soft_punish_cache < completion_length <= self.max_completion_len:
                rewards.append(
                    (self.max_completion_len - self.soft_punish_cache - completion_length) / self.soft_punish_cache
                )
            else:
                rewards.append(-1.0)
        return rewards


def get_length_target_reward(
    target_length: int,
    tolerance: int = 16,
    max_penalty: float = -1.0,
) -> Callable:
    """
    Reward function that encourages completions near ``target_length`` tokens.

    Completions within ``[target_length - tolerance, target_length + tolerance]`` receive ``0.0``; deviations beyond
    that band are penalized linearly down to ``max_penalty``.
    """
    if target_length <= 0:
        raise ValueError(f"target_length {target_length} should be positive")
    if tolerance < 0:
        raise ValueError(f"tolerance {tolerance} should be non-negative")
    if max_penalty > 0:
        raise ValueError(f"max_penalty {max_penalty} should not be positive")
    return _LengthTargetReward(target_length, tolerance, max_penalty)


class _LengthTargetReward:
    __name__ = "length_target_reward"

    def __init__(self, target_length: int, tolerance: int, max_penalty: float):
        self.target_length = target_length
        self.tolerance = tolerance
        self.max_penalty = max_penalty

    def __call__(self, completion_ids: list[list[int]], **kwargs) -> list[float]:
        rewards: list[float] = []
        scale_denom = max(self.target_length, 1)
        for ids in completion_ids:
            dist = abs(len(ids) - self.target_length)
            if dist <= self.tolerance:
                rewards.append(0.0)
            else:
                excess = (dist - self.tolerance) / scale_denom
                rewards.append(max(self.max_penalty, excess * self.max_penalty))
        return rewards


def combine_rewards(reward_funcs: list[Callable], weights: list[float] | None = None) -> Callable:
    """
    Combine multiple picklable reward functions into a single weighted-sum reward callable.

    Args:
        reward_funcs (`list[Callable]`):
            Non-empty list of reward functions accepting ``**kwargs`` or positional arguments.
        weights (`list[float]`, *optional*):
            Per-function scalar weights. Defaults to ``1.0`` for each function.

    Returns:
        `Callable`: A picklable callable returning the weighted sum of all reward functions.
    """
    if not reward_funcs:
        raise ValueError("reward_funcs must not be empty")
    resolved_weights = [1.0] * len(reward_funcs) if weights is None else list(weights)
    if len(resolved_weights) != len(reward_funcs):
        raise ValueError(
            f"weights length ({len(resolved_weights)}) must match reward_funcs length ({len(reward_funcs)})"
        )
    return _CombinedReward(reward_funcs, resolved_weights)


class _CombinedReward:
    __name__ = "combined_reward"

    def __init__(self, reward_funcs: list[Callable], weights: list[float]):
        self.reward_funcs = reward_funcs
        self.weights = weights

    def __call__(self, *args, **kwargs) -> list[float]:
        total: list[float] | None = None
        for func, weight in zip(self.reward_funcs, self.weights, strict=True):
            scores = func(*args, **kwargs)
            if total is None:
                total = [weight * float(s) for s in scores]
            else:
                total = [t + weight * float(s) for t, s in zip(total, scores, strict=True)]
        return [] if total is None else total


def clip_reward(reward_func: Callable, min_value: float = -1.0, max_value: float = 1.0) -> Callable:
    """Wrap a reward function in a picklable callable that clips outputs to ``[min_value, max_value]``."""
    if min_value > max_value:
        raise ValueError(f"min_value ({min_value}) must not exceed max_value ({max_value})")
    return _ClippedReward(reward_func, min_value, max_value)


class _ClippedReward:
    __name__ = "clipped_reward"

    def __init__(self, reward_func: Callable, min_value: float, max_value: float):
        self.reward_func = reward_func
        self.min_value = min_value
        self.max_value = max_value

    def __call__(self, *args, **kwargs) -> list[float]:
        scores = self.reward_func(*args, **kwargs)
        return [min(self.max_value, max(self.min_value, float(s))) for s in scores]


def normalize_rewards(scores: list[float], eps: float = 1e-8) -> list[float]:
    """Normalize a group of reward scores to zero mean and unit standard deviation."""
    if not scores:
        return []
    mean = sum(scores) / len(scores)
    var = sum((s - mean) ** 2 for s in scores) / len(scores)
    std = var**0.5
    if std < eps:
        return [0.0 for _ in scores]
    return [(s - mean) / (std + eps) for s in scores]


def get_vocabulary_diversity_reward(min_unique_ratio: float = 0.5, max_penalty: float = -1.0) -> Callable:
    """
    Penalize completions whose unique-token ratio falls below ``min_unique_ratio``.

    Helps prevent token-level mode collapse and repetitive filler when training with length or format bonuses.
    """
    if not 0.0 < min_unique_ratio <= 1.0:
        raise ValueError(f"min_unique_ratio {min_unique_ratio} must be in (0.0, 1.0]")
    if max_penalty > 0:
        raise ValueError(f"max_penalty {max_penalty} should not be positive")
    return _VocabularyDiversityReward(min_unique_ratio, max_penalty)


class _VocabularyDiversityReward:
    __name__ = "vocabulary_diversity_reward"

    def __init__(self, min_unique_ratio: float, max_penalty: float):
        self.min_unique_ratio = min_unique_ratio
        self.max_penalty = max_penalty

    def __call__(self, completion_ids: list[list[int]], **kwargs) -> list[float]:
        rewards: list[float] = []
        for ids in completion_ids:
            if not ids:
                rewards.append(0.0)
                continue
            unique_ratio = len(set(ids)) / len(ids)
            if unique_ratio >= self.min_unique_ratio:
                rewards.append(0.0)
            else:
                deficit = (self.min_unique_ratio - unique_ratio) / self.min_unique_ratio
                rewards.append(deficit * self.max_penalty)
        return rewards
