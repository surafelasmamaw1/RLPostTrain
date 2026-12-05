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

import csv
import math
import statistics
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path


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


def detect_reward_hacking(
    baseline: dict[str, float],
    trained: dict[str, float],
    min_acc_gain: float = 0.02,
    max_length_ratio: float = 1.5,
    max_rep_delta: float = 0.10,
) -> list[str]:
    """
    Flag potential reward hacking or lack of improvement between baseline and trained metrics.

    Returns a list of human-readable diagnostic warnings; an empty list indicates healthy improvement.
    """
    flags: list[str] = []
    acc_delta = trained["accuracy"] - baseline["accuracy"]
    if acc_delta < min_acc_gain:
        flags.append(f"lack_of_improvement: accuracy delta {acc_delta:+.4f} < {min_acc_gain:.4f}")

    base_len = max(baseline["mean_length_tokens"], 1e-6)
    length_ratio = trained["mean_length_tokens"] / base_len
    if length_ratio > max_length_ratio:
        flags.append(f"length_inflation: length ratio {length_ratio:.2f}x > {max_length_ratio:.2f}x")

    rep_delta = trained["mean_repetition_rate"] - baseline["mean_repetition_rate"]
    if rep_delta > max_rep_delta:
        flags.append(f"repetition_spike: repetition delta {rep_delta:+.4f} > {max_rep_delta:.4f}")

    return flags


def export_metrics_csv(results: dict[str, dict[str, float]], output_path: str | Path) -> Path:
    """Write evaluated condition metrics to a CSV file and return the output path."""
    if not results:
        raise ValueError("results must not be empty")
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["condition", *next(iter(results.values())).keys()]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for condition, metrics in results.items():
            writer.writerow({"condition": condition, **metrics})
    return path


def compute_pass_at_k(n: int, c: int, k: int) -> float:
    """
    Compute the unbiased ``pass@k`` estimator: ``1 - comb(n - c, k) / comb(n, k)``.

    Args:
        n (`int`): Total number of sampled completions per problem.
        c (`int`): Number of correct completions among the ``n`` samples.
        k (`int`): Target sample budget ``k`` (``1 <= k <= n``).
    """
    if n <= 0:
        raise ValueError(f"n ({n}) must be positive")
    if not 0 <= c <= n:
        raise ValueError(f"c ({c}) must be in [0, n] (n={n})")
    if not 1 <= k <= n:
        raise ValueError(f"k ({k}) must be in [1, n] (n={n})")
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def compare_conditions(baseline: dict[str, float], trained: dict[str, float]) -> dict[str, float]:
    """Compute absolute and relative deltas between ``baseline`` and ``trained`` evaluation metrics."""
    acc_delta = trained["accuracy"] - baseline["accuracy"]
    len_delta = trained["mean_length_tokens"] - baseline["mean_length_tokens"]
    rep_delta = trained["mean_repetition_rate"] - baseline["mean_repetition_rate"]
    base_len = max(baseline["mean_length_tokens"], 1e-6)
    return {
        "accuracy_delta": acc_delta,
        "length_delta_tokens": len_delta,
        "length_ratio": trained["mean_length_tokens"] / base_len,
        "repetition_delta": rep_delta,
    }


def format_markdown_comparison(
    results: dict[str, dict[str, float]],
    baseline_key: str | None = None,
) -> str:
    """Format evaluated conditions as a Markdown table, optionally including accuracy deltas vs. ``baseline_key``."""
    if not results:
        raise ValueError("results must not be empty")
    include_delta = baseline_key is not None and baseline_key in results
    header = "| Condition | Held-Out Accuracy | Mean Output Length (tokens) | Mean 3-gram Repetition Rate |"
    align = "| :--- | ---: | ---: | ---: |"
    if include_delta:
        header += " Accuracy Delta |"
        align += " ---: |"

    lines = [header, align]
    base_acc = results[baseline_key]["accuracy"] if include_delta else 0.0
    for label, metrics in results.items():
        row = (
            f"| {label} | {metrics['accuracy']:.2%} | {metrics['mean_length_tokens']:.1f} | "
            f"{metrics['mean_repetition_rate']:.4f} |"
        )
        if include_delta:
            delta_str = "--" if label == baseline_key else f"{metrics['accuracy'] - base_acc:+.2%}"
            row += f" {delta_str} |"
        lines.append(row)
    return "\n".join(lines) + "\n"
