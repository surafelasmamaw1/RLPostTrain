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

"""
CPU-only benchmark exercising verifiable format, QA, MCQ, diversity, clipping, and Pass@k utilities.

Run without GPU or PyTorch dependencies:
    python examples/scripts/evaluate_reward_suite.py
"""

import importlib.util
from pathlib import Path


def _load_module(name: str, relative_path: str):
    path = Path(__file__).resolve().parents[2] / relative_path
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    fr = _load_module("format_rewards", "trl/rewards/format_rewards.py")
    ar = _load_module("arithmetic_rewards", "trl/rewards/arithmetic_rewards.py")
    orr = _load_module("other_rewards", "trl/rewards/other_rewards.py")
    rm = _load_module("reward_metrics", "trl/extras/reward_metrics.py")

    print("1. Format rewards:")
    print("   tag_format_reward:", fr.tag_format_reward(["<answer>42</answer>", "42"], tag="answer"))
    print("   boxed_format_reward:", fr.boxed_format_reward([r"\boxed{42}", "42"]))
    print("   markdown_code_block_reward:", fr.markdown_code_block_reward(["```python\nx=1\n```", "x=1"], language="python"))

    print("2. Verifiable QA & MCQ rewards:")
    print("   exact_match_reward:", ar.exact_match_reward([r"\boxed{Paris}", "London"], ["paris", "paris"]))
    print("   multiple_choice_reward:", ar.multiple_choice_reward(["Answer: (B)", "Choice: A"], ["B", "C"]))

    print("3. Clipped diversity + group normalization:")
    div_fn = orr.clip_reward(orr.get_vocabulary_diversity_reward(min_unique_ratio=0.5, max_penalty=-1.0), -0.4, 0.0)
    raw_div = div_fn([[1, 2, 3, 4], [1, 1, 1, 1], [1, 2, 1, 2]])
    print("   clipped diversity scores:", raw_div)
    print("   normalized group scores:", [round(x, 3) for x in orr.normalize_rewards(raw_div)])

    print("4. Pass@k & Markdown comparison:")
    print("   pass@1 (n=8, c=2):", round(rm.compute_pass_at_k(n=8, c=2, k=1), 4))
    print("   pass@4 (n=8, c=2):", round(rm.compute_pass_at_k(n=8, c=2, k=4), 4))
    table = rm.format_markdown_comparison(
        {
            "Baseline": {"accuracy": 0.45, "mean_length_tokens": 32.0, "mean_repetition_rate": 0.12},
            "GRPO + Penalty": {"accuracy": 0.72, "mean_length_tokens": 28.0, "mean_repetition_rate": 0.03},
        },
        baseline_key="Baseline",
    )
    print(table)


if __name__ == "__main__":
    main()

