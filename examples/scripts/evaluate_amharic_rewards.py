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
CPU-only benchmark demonstrating Amharic RLVR rewards, Ethiopic numeral parsing, and language-drift detection.

Run without GPU or PyTorch dependencies:
    python examples/scripts/evaluate_amharic_rewards.py
"""

import importlib.util
from pathlib import Path


def _load_amharic_module():
    path = Path(__file__).resolve().parents[2] / "trl/rewards/amharic_rewards.py"
    spec = importlib.util.spec_from_file_location("amharic_rewards", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    am = _load_amharic_module()

    cases = [
        ("Amharic + Ethiopic numeral", "12 + 30 ስሌት። መልስ: ፵፪።", "42"),
        ("Amharic + Arabic numeral", "አስራ ሁለት ሲደመር ሰላሳ። መልስ: 42።", "፵፪"),
        ("English drift (correct)", "The answer is 42.", "42"),
        ("Amharic wrong answer", "መልሱ አርባ አንድ ነው። መልስ: ፵፩።", "42"),
    ]

    completions = [c[1] for c in cases]
    solutions = [c[2] for c in cases]
    acc = am.amharic_arithmetic_reward(completions, solutions)
    script = am.amharic_script_reward(completions, min_ethiopic_ratio=0.6)
    punct = am.amharic_punctuation_reward(completions)

    print(f"{'Case':<28} | {'Acc':>5} | {'Script':>6} | {'Punct':>5} | {'Total':>5}")
    print("-" * 62)
    for idx, (label, _, _) in enumerate(cases):
        total = 0.6 * acc[idx] + 0.3 * script[idx] + 0.1 * punct[idx]
        print(f"{label:<28} | {acc[idx]:>5.2f} | {script[idx]:>6.2f} | {punct[idx]:>5.2f} | {total:>5.2f}")

    print("\nGe'ez MCQ check (ሀ/ለ/ሐ/መ):", am.amharic_multiple_choice_reward(["መልስ: ሐ", "መልስ: ሀ"], ["ሐ", "ለ"]))
    print("Ethiopic numeral 234 ->", am.int_to_ethiopic(234), "->", am.ethiopic_to_int(am.int_to_ethiopic(234)))
    print(
        "Homophone QA match (ሠላም vs ሰላም):",
        am.amharic_exact_match_reward(["መልስ: ሠላም"], ["ሰላም"]),
    )
    rep_fn = am.get_amharic_repetition_penalty_reward(ngram_size=2, max_penalty=-1.0)
    print("Amharic word repetition penalty:", rep_fn(["ሰላም ዓለም እንዴት ነህ", "ሰላም፡ሰላም፡ሰላም፡ሰላም"]))
    print(
        "Code-switch penalty (GRPO allowed):",
        am.amharic_code_switch_penalty(["ይህ GRPO ምሳሌ ነው።", "ይህ hello world ምሳሌ ነው።"], allowed_terms={"GRPO"}),
    )


if __name__ == "__main__":
    main()

