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

from dataclasses import asdict, dataclass
import statistics
from collections.abc import Sequence


@dataclass(frozen=True)
class RewardSummary:
    """Aggregate summary statistics for a reward evaluation run."""

    count: int
    accuracy: float
    mean_length_tokens: float
    std_length_tokens: float
    mean_repetition_rate: float
    max_repetition_rate: float

    def to_dict(self) -> dict[str, int | float]:
        return asdict(self)


def summarize_reward_metrics(
    accuracies: Sequence[float],
    lengths: Sequence[int | float],
    repetition_rates: Sequence[float],
) -> RewardSummary:
    """Compute aggregate accuracy, length, and repetition statistics for held-out evaluation."""
    if not (len(accuracies) == len(lengths) == len(repetition_rates)):
        raise ValueError("accuracies, lengths, and repetition_rates must have the same length")
    if not accuracies:
        raise ValueError("Cannot summarize empty metric sequences")

    n = len(accuracies)
    std_len = statistics.pstdev(lengths) if n > 1 else 0.0
    return RewardSummary(
        count=n,
        accuracy=sum(accuracies) / n,
        mean_length_tokens=sum(lengths) / n,
        std_length_tokens=std_len,
        mean_repetition_rate=sum(repetition_rates) / n,
        max_repetition_rate=max(repetition_rates),
    )
