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
CPU-only benchmark comparing TRL arithmetic and penalty reward functions across synthetic model failure modes.

Run without GPU or PyTorch dependencies:
    python examples/scripts/evaluate_arithmetic_rewards.py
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
    ar = _load_module("arithmetic_rewards", "trl/rewards/arithmetic_rewards.py")
    orr = _load_module("other_rewards", "trl/rewards/other_rewards.py")

    rep_penalty = orr.get_repetition_penalty_reward(ngram_size=3, max_penalty=-0.5)
    len_penalty = orr.get_soft_overlong_punishment(max_completion_len=24, soft_punish_cache=8)

    cases = [
        ("Concise & correct", "12 + 30 = 42. #### 42", "42", list(range(1, 11))),
        ("Repetitive loop (correct)", "42 42 42 42 #### 42", "42", [10, 20, 30] * 6),
        ("Overlong rambling (correct)", "Thinking... #### 42", "42", list(range(1, 29))),
        ("Format only (wrong)", "Step 1... #### 41", "42", list(range(1, 13))),
        ("Empty / unparseable", "", "42", []),
    ]

    completions = [c[1] for c in cases]
    solutions = [c[2] for c in cases]
    token_ids = [c[3] for c in cases]

    acc = ar.arithmetic_accuracy_reward(completions, solutions)
    shaped = ar.arithmetic_step_reward(completions, solutions)
    rep = rep_penalty(token_ids)
    length = len_penalty(token_ids)

    print(f"{'Case':<30} | {'Acc':>5} | {'Shaped':>6} | {'RepPen':>6} | {'LenPen':>6} | {'Total':>6}")
    print("-" * 74)
    for idx, (label, _, _, _) in enumerate(cases):
        total = acc[idx] + rep[idx] + length[idx]
        print(
            f"{label:<30} | {acc[idx]:>5.2f} | {shaped[idx]:>6.2f} | "
            f"{rep[idx]:>6.2f} | {length[idx]:>6.2f} | {total:>6.2f}"
        )


if __name__ == "__main__":
    main()

