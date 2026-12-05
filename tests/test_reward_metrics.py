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

import pytest

from trl.extras.reward_metrics import (
    compare_conditions,
    compute_pass_at_k,
    detect_reward_hacking,
    export_metrics_csv,
    format_markdown_comparison,
    summarize_reward_metrics,
)


class TestRewardMetrics:
    def test_summarize_reward_metrics(self):
        summary = summarize_reward_metrics([1.0, 0.0, 1.0], [10, 20, 30], [0.0, 0.5, 0.25])
        assert summary.count == 3
        assert summary.accuracy == pytest.approx(2 / 3)
        assert summary.mean_length_tokens == pytest.approx(20.0)
        assert summary.max_repetition_rate == pytest.approx(0.5)

    def test_detect_reward_hacking_flags_all_modes(self):
        baseline = {"accuracy": 0.5, "mean_length_tokens": 20.0, "mean_repetition_rate": 0.05}
        hacked = {"accuracy": 0.5, "mean_length_tokens": 50.0, "mean_repetition_rate": 0.30}
        flags = detect_reward_hacking(baseline, hacked)
        assert len(flags) == 3

        healthy = {"accuracy": 0.8, "mean_length_tokens": 22.0, "mean_repetition_rate": 0.04}
        assert detect_reward_hacking(baseline, healthy) == []

    def test_export_metrics_csv(self, tmp_path):
        out = export_metrics_csv(
            {"Baseline": {"accuracy": 0.5, "mean_length_tokens": 20.0}},
            tmp_path / "metrics.csv",
        )
        with out.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 1
        assert rows[0]["condition"] == "Baseline"

    def test_pass_at_k_compare_and_markdown(self):
        assert compute_pass_at_k(n=10, c=0, k=1) == 0.0
        assert compute_pass_at_k(n=10, c=10, k=1) == 1.0
        assert compute_pass_at_k(n=4, c=1, k=2) == pytest.approx(0.5)

        base = {"accuracy": 0.5, "mean_length_tokens": 20.0, "mean_repetition_rate": 0.1}
        trained = {"accuracy": 0.75, "mean_length_tokens": 30.0, "mean_repetition_rate": 0.05}
        deltas = compare_conditions(base, trained)
        assert deltas["accuracy_delta"] == pytest.approx(0.25)
        assert deltas["length_ratio"] == pytest.approx(1.5)

        table = format_markdown_comparison({"Base": base, "Trained": trained}, baseline_key="Base")
        assert "Accuracy Delta" in table
        assert "+25.00%" in table

