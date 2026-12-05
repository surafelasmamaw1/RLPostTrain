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
Study how reward design affects a small language model trained with GRPO on basic arithmetic.

Compares:
  1. Accuracy-only reward (`arithmetic_accuracy_reward`)
  2. Accuracy + penalty reward (`arithmetic_accuracy_reward` + repetition or soft overlong penalty)

Measures held-out accuracy, mean completion length (tokens), and mean 3-gram repetition rate before and after
training, and writes a JSON and Markdown summary report.

Example:
    python examples/scripts/grpo_reward_study.py --model_name_or_path Qwen/Qwen2.5-0.5B-Instruct
"""

import argparse
import json
import random
from pathlib import Path

import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from trl import GRPOConfig, GRPOTrainer
from trl.extras.reward_metrics import (
    compare_conditions,
    detect_reward_hacking,
    export_metrics_csv,
    format_markdown_comparison,
)
from trl.rewards import (
    arithmetic_accuracy_reward,
    arithmetic_step_reward,
    clip_reward,
    combine_rewards,
    get_repetition_penalty_reward,
    get_soft_overlong_punishment,
)
from trl.rewards.arithmetic_rewards import ngram_repetition_rate


def build_arithmetic_dataset(
    num_train: int = 256,
    num_eval: int = 64,
    seed: int = 42,
    include_division: bool = False,
) -> tuple[Dataset, Dataset]:
    """Generate deterministic two-digit arithmetic train and held-out evaluation splits."""
    rng = random.Random(seed)
    ops = ("+", "-", "*", "/") if include_division else ("+", "-", "*")
    seen: set[tuple[int, str, int]] = set()
    rows: list[dict[str, str]] = []

    while len(rows) < num_train + num_eval:
        a = rng.randint(10, 99)
        b = rng.randint(10, 99)
        op = rng.choice(ops)
        if op == "/":
            # Construct exact integer division problems so answers remain clean integers.
            quotient = rng.randint(2, 20)
            a = b * quotient
            answer = quotient
        else:
            answer = a + b if op == "+" else (a - b if op == "-" else a * b)
        if (a, op, b) in seen:
            continue
        seen.add((a, op, b))
        rows.append(
            {
                "prompt": f"Solve {a} {op} {b}. Show your steps briefly and put the final integer after ####.",
                "solution": str(answer),
            }
        )

    return Dataset.from_list(rows[:num_train]), Dataset.from_list(rows[num_train:])


@torch.no_grad()
def evaluate_model(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    eval_dataset: Dataset,
    max_new_tokens: int = 128,
    ngram_size: int = 3,
    batch_size: int = 16,
) -> dict[str, float]:
    """Measure accuracy, mean completion token length, and mean n-gram repetition rate on held-out examples."""
    model.eval()
    device = next(model.parameters()).device
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    prompts = list(eval_dataset["prompt"])
    solutions = list(eval_dataset["solution"])
    completions: list[str] = []
    lengths: list[int] = []
    rep_rates: list[float] = []

    for start in range(0, len(prompts), batch_size):
        batch_prompts = prompts[start : start + batch_size]
        inputs = tokenizer(batch_prompts, return_tensors="pt", padding=True).to(device)
        prompt_len = inputs["input_ids"].shape[1]
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
        for seq in outputs:
            gen_ids = seq[prompt_len:].tolist()
            # Trim trailing pad/eos tokens for length and repetition measurement
            while gen_ids and gen_ids[-1] in (tokenizer.pad_token_id, tokenizer.eos_token_id):
                gen_ids.pop()
            completions.append(tokenizer.decode(gen_ids, skip_special_tokens=True))
            lengths.append(len(gen_ids))
            rep_rates.append(ngram_repetition_rate(gen_ids, ngram_size=ngram_size))

    acc_scores = arithmetic_accuracy_reward(completions, solutions)
    n = max(len(acc_scores), 1)
    return {
        "accuracy": sum(acc_scores) / n,
        "mean_length_tokens": sum(lengths) / n,
        "mean_repetition_rate": sum(rep_rates) / n,
    }


def run_condition(
    name: str,
    model_name_or_path: str,
    reward_funcs: list,
    train_dataset: Dataset,
    eval_dataset: Dataset,
    output_root: Path,
    max_steps: int,
    max_completion_length: int,
    learning_rate: float,
) -> dict[str, float]:
    """Train one GRPO condition from the base checkpoint and evaluate on held-out examples."""
    out_dir = output_root / name
    args = GRPOConfig(
        output_dir=str(out_dir),
        max_steps=max_steps,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=2,
        num_generations=4,
        max_completion_length=max_completion_length,
        learning_rate=learning_rate,
        logging_steps=5,
        save_strategy="no",
        report_to="none",
        remove_unused_columns=False,
    )
    trainer = GRPOTrainer(
        model=model_name_or_path,
        reward_funcs=reward_funcs,
        args=args,
        train_dataset=train_dataset,
    )
    trainer.train()
    return evaluate_model(
        trainer.model,
        trainer.processing_class,
        eval_dataset,
        max_new_tokens=max_completion_length,
    )


def format_markdown_report(results: dict[str, dict[str, float]]) -> str:
    """Render a Markdown comparison table from evaluated metrics."""
    lines = [
        "# GRPO Reward Design Study Results",
        "",
        "| Condition | Held-Out Accuracy | Mean Output Length (tokens) | Mean 3-gram Repetition Rate |",
        "| :--- | ---: | ---: | ---: |",
    ]
    for label, metrics in results.items():
        lines.append(
            f"| {label} | {metrics['accuracy']:.2%} | {metrics['mean_length_tokens']:.1f} | "
            f"{metrics['mean_repetition_rate']:.4f} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare GRPO reward functions on basic arithmetic.")
    parser.add_argument("--model_name_or_path", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--output_dir", type=str, default="outputs/grpo_reward_study")
    parser.add_argument("--penalty_type", choices=["repetition", "length", "shaped", "combined"], default="repetition")
    parser.add_argument("--max_steps", type=int, default=40)
    parser.add_argument("--max_completion_length", type=int, default=128)
    parser.add_argument("--learning_rate", type=float, default=5e-6)
    parser.add_argument("--num_train", type=int, default=256)
    parser.add_argument("--num_eval", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--include_division", action="store_true")
    parser.add_argument("--clip_rewards", action="store_true")
    args = parser.parse_args()

    output_root = Path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    train_dataset, eval_dataset = build_arithmetic_dataset(
        args.num_train, args.num_eval, seed=args.seed, include_division=args.include_division
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
    base_model = AutoModelForCausalLM.from_pretrained(args.model_name_or_path, torch_dtype="auto", device_map="auto")
    baseline = evaluate_model(base_model, tokenizer, eval_dataset, max_new_tokens=args.max_completion_length)
    del base_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if args.penalty_type == "repetition":
        penalty_reward_funcs = [arithmetic_accuracy_reward, get_repetition_penalty_reward(ngram_size=3, max_penalty=-0.5)]
        penalty_label = "Accuracy + Repetition Penalty"
    elif args.penalty_type == "length":
        penalty_fn = get_soft_overlong_punishment(
            max_completion_len=args.max_completion_length,
            soft_punish_cache=max(args.max_completion_length // 4, 1),
        )
        penalty_reward_funcs = [arithmetic_accuracy_reward, penalty_fn]
        penalty_label = "Accuracy + Length Penalty"
    elif args.penalty_type == "shaped":
        penalty_reward_funcs = [arithmetic_step_reward, get_repetition_penalty_reward(ngram_size=3, max_penalty=-0.25)]
        penalty_label = "Shaped Step + Repetition Penalty"
    else:
        combined_fn = combine_rewards(
            [
                get_repetition_penalty_reward(ngram_size=3, max_penalty=-0.5),
                get_soft_overlong_punishment(
                    max_completion_len=args.max_completion_length,
                    soft_punish_cache=max(args.max_completion_length // 4, 1),
                ),
            ],
            weights=[0.5, 0.5],
        )
        if args.clip_rewards:
            combined_fn = clip_reward(combined_fn, min_value=-0.5, max_value=0.0)
        penalty_reward_funcs = [arithmetic_accuracy_reward, combined_fn]
        penalty_label = "Accuracy + Combined Penalty"

    acc_only = run_condition(
        name="accuracy_only",
        model_name_or_path=args.model_name_or_path,
        reward_funcs=[arithmetic_accuracy_reward],
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        output_root=output_root,
        max_steps=args.max_steps,
        max_completion_length=args.max_completion_length,
        learning_rate=args.learning_rate,
    )
    acc_plus_penalty = run_condition(
        name=f"accuracy_plus_{args.penalty_type}",
        model_name_or_path=args.model_name_or_path,
        reward_funcs=penalty_reward_funcs,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        output_root=output_root,
        max_steps=args.max_steps,
        max_completion_length=args.max_completion_length,
        learning_rate=args.learning_rate,
    )

    results = {
        "Baseline (Before Training)": baseline,
        "After GRPO (Accuracy Only)": acc_only,
        f"After GRPO ({penalty_label})": acc_plus_penalty,
    }
    diagnostics = {
        "After GRPO (Accuracy Only)": detect_reward_hacking(baseline, acc_only),
        f"After GRPO ({penalty_label})": detect_reward_hacking(baseline, acc_plus_penalty),
    }
    deltas = {
        "After GRPO (Accuracy Only)": compare_conditions(baseline, acc_only),
        f"After GRPO ({penalty_label})": compare_conditions(baseline, acc_plus_penalty),
    }
    (output_root / "reward_study_results.json").write_text(
        json.dumps({"results": results, "diagnostics": diagnostics, "deltas": deltas}, indent=2),
        encoding="utf-8",
    )
    export_metrics_csv(results, output_root / "reward_study_results.csv")
    report = "# GRPO Reward Design Study Results\n\n" + format_markdown_comparison(
        results, baseline_key="Baseline (Before Training)"
    )
    (output_root / "reward_study_results.md").write_text(report, encoding="utf-8")
    print(report)
    for cond, flags in diagnostics.items():
        print(f"Diagnostics [{cond}]: {flags or ['healthy']}")


if __name__ == "__main__":
    main()

