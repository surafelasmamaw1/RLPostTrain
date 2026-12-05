# Reward Design Study: GRPO on Basic Arithmetic

This study compares how reward shaping affects a small language model (e.g., `Qwen/Qwen2.5-0.5B-Instruct`) trained with TRL's `GRPOTrainer` on a verifiable two-digit arithmetic task (`+`, `-`, `*`).

## Experimental Setup

- **Script:** [`examples/scripts/grpo_reward_study.py`](../../examples/scripts/grpo_reward_study.py)
- **CPU-Only Benchmark:** [`examples/scripts/evaluate_arithmetic_rewards.py`](../../examples/scripts/evaluate_arithmetic_rewards.py)
- **Reward Functions Compared:**
  1. **Accuracy Only:** [`arithmetic_accuracy_reward`](../../trl/rewards/arithmetic_rewards.py) (`1.0` for matching the ground-truth integer, `0.0` otherwise).
  2. **Accuracy + Penalty / Shaping:**
     - `repetition` (default): `arithmetic_accuracy_reward` + `get_repetition_penalty_reward(ngram_size=3, max_penalty=-0.5)`
     - `length`: `arithmetic_accuracy_reward` + `get_soft_overlong_punishment(...)`
     - `shaped`: `arithmetic_step_reward` + `get_repetition_penalty_reward(ngram_size=3, max_penalty=-0.25)`
     - `combined`: `arithmetic_accuracy_reward` + `combine_rewards(...)` blending repetition and length penalties
- **Held-Out Metrics (Before vs. After Training):**
  - Held-out accuracy
  - Mean completion length (tokens)
  - Mean 3-gram repetition rate (`ngram_repetition_rate`)

## Running the Experiment

```bash
pip install -e .
python examples/scripts/grpo_reward_study.py \
    --model_name_or_path Qwen/Qwen2.5-0.5B-Instruct \
    --penalty_type repetition \
    --max_steps 40
```

Outputs are saved to `outputs/grpo_reward_study/reward_study_results.json`, `reward_study_results.csv`, and `reward_study_results.md`, along with automated `detect_reward_hacking` diagnostics.

To test the reward functions on synthetic failure modes without a GPU:

```bash
python examples/scripts/evaluate_arithmetic_rewards.py
python examples/scripts/evaluate_reward_suite.py
```

Additional reward utilities available in `trl.rewards` and `trl.extras.reward_metrics`:
- **Format rewards:** `tag_format_reward`, `boxed_format_reward`, `json_format_reward`, `regex_format_reward`, `markdown_code_block_reward`
- **Verifiable task rewards:** `arithmetic_accuracy_reward`, `arithmetic_step_reward`, `exact_match_reward`, `multiple_choice_reward`
- **Shaping & normalization:** `get_length_target_reward`, `get_vocabulary_diversity_reward`, `combine_rewards`, `clip_reward`, `normalize_rewards`
- **Evaluation helpers:** `compute_pass_at_k`, `compare_conditions`, `format_markdown_comparison`, `detect_reward_hacking`

## Results (Pending GPU Execution)

> [!NOTE]
> Training was not executed in the current environment because `torch`, `transformers`, `datasets`, and `accelerate` are not installed. Run the command above on a CUDA-enabled environment to populate the table below.

| Condition | Held-Out Accuracy | Mean Output Length (tokens) | Mean 3-gram Repetition Rate |
| :--- | ---: | ---: | ---: |
| Baseline (Before Training) | _TBD_ | _TBD_ | _TBD_ |
| After GRPO (Accuracy Only) | _TBD_ | _TBD_ | _TBD_ |
| After GRPO (Accuracy + Repetition Penalty) | _TBD_ | _TBD_ | _TBD_ |

## Expected Failure Modes & Reward Hacking to Watch For

- **Verbose / repetitive reasoning under Accuracy Only:** Without a length or repetition penalty, GRPO can reinforce longer or repetitive scratchpads whenever they happen to end in the right number.
- **Over-penalization / terse collapse:** If `max_penalty` is too large relative to the `+1.0` accuracy reward, the model may skip intermediate arithmetic steps and guess directly, lowering held-out accuracy on multiplication.
- **Format gaming:** Returning a number without reasoning can satisfy `arithmetic_accuracy_reward` on easy addition/subtraction while failing on harder two-digit multiplication.

