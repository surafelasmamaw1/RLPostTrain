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
GRPO training script for Amharic verifiable arithmetic with language-drift prevention.

Combines ``amharic_arithmetic_reward``, ``amharic_script_reward``, and ``get_repetition_penalty_reward``
using ``combine_rewards`` so small multilingual models learn to solve arithmetic in Amharic without
falling back to English.

Example:
    python examples/scripts/grpo_amharic_study.py --model_name_or_path Qwen/Qwen2.5-0.5B-Instruct
"""

import argparse
import random
from pathlib import Path

from datasets import Dataset

from trl import GRPOConfig, GRPOTrainer
from trl.rewards import (
    amharic_arithmetic_reward,
    amharic_punctuation_reward,
    amharic_script_reward,
    combine_rewards,
    get_repetition_penalty_reward,
)


def build_amharic_arithmetic_dataset(num_train: int = 128, num_eval: int = 32, seed: int = 42) -> tuple[Dataset, Dataset]:
    """Generate deterministic Amharic-prompted arithmetic train and held-out eval splits."""
    rng = random.Random(seed)
    rows: list[dict[str, str]] = []
    for _ in range(num_train + num_eval):
        a = rng.randint(10, 99)
        b = rng.randint(10, 99)
        op_sym, op_am, ans = rng.choice(
            [("+", "ሲደመር", a + b), ("-", "ሲቀነስ", a - b), ("*", "ሲባዛ በ", a * b)]
        )
        rows.append(
            {
                "prompt": f"በአማርኛ አስላ፡ {a} {op_am} {b} ({a} {op_sym} {b}) ስንት ነው? መልሱን ከ 'መልስ:' በኋላ ጻፍ።",
                "solution": str(ans),
            }
        )
    return Dataset.from_list(rows[:num_train]), Dataset.from_list(rows[num_train:])


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a small LLM on Amharic arithmetic with GRPO.")
    parser.add_argument("--model_name_or_path", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--output_dir", type=str, default="outputs/grpo_amharic_study")
    parser.add_argument("--max_steps", type=int, default=40)
    parser.add_argument("--max_completion_length", type=int, default=128)
    args = parser.parse_args()

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    train_dataset, _ = build_amharic_arithmetic_dataset()

    shaped_amharic_reward = combine_rewards(
        [
            amharic_arithmetic_reward,
            amharic_script_reward,
            amharic_punctuation_reward,
        ],
        weights=[0.6, 0.3, 0.1],
    )
    rep_penalty = get_repetition_penalty_reward(ngram_size=3, max_penalty=-0.5)

    config = GRPOConfig(
        output_dir=args.output_dir,
        max_steps=args.max_steps,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=2,
        num_generations=4,
        max_completion_length=args.max_completion_length,
        learning_rate=5e-6,
        logging_steps=5,
        save_strategy="no",
        report_to="none",
        remove_unused_columns=False,
    )
    trainer = GRPOTrainer(
        model=args.model_name_or_path,
        reward_funcs=[shaped_amharic_reward, rep_penalty],
        args=config,
        train_dataset=train_dataset,
    )
    trainer.train()


if __name__ == "__main__":
    main()

