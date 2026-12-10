# Amharic / Ethiopic RLVR Guide

`trl.rewards.amharic_rewards` provides verifiable rewards and Ethiopic (Ge'ez) text utilities for post-training Amharic and multilingual language models with `GRPOTrainer`.

## Included Utilities & Rewards

- **Ethiopic Script, Normalization & Code-Switching:**
  - `is_ethiopic_char`, `ethiopic_char_ratio`, `amharic_word_tokens`, and `normalize_amharic_text` (Unicode NFC normalization, `፡` wordspace handling, and optional homophone canonicalization).
  - `normalize_amharic_homophones`: canonicalizes merged Ge'ez homophone series (`ሐ/ኀ -> ሀ`, `ሠ -> ሰ`, `ዐ -> አ`, `ፀ -> ጸ`) for spelling-tolerant QA grading.
  - `amharic_script_reward`: rewards completions written predominantly in Ethiopic script to prevent English language drift during RL.
  - `amharic_code_switch_penalty`: penalizes unintended Latin-alphabet words inside Amharic completions while allowing specified technical terms (e.g., `allowed_terms={"GRPO"}`).
  - `get_amharic_repetition_penalty_reward`: word-level n-gram repetition penalty using `amharic_word_tokens`.
  - `amharic_punctuation_reward`: checks for proper Ethiopic sentence-ending punctuation (`።`, `፧`) or `?`/`!`.
- **Ethiopic (Ge'ez) Numerals:**
  - `ethiopic_to_int` and `int_to_ethiopic` supporting `፩`–`፼` (e.g., `፵፪` <-> `42`, `፪፻፴፬` <-> `234`).
- **Verifiable Task Rewards:**
  - `amharic_exact_match_reward`: grades Amharic QA answers (`መልስ:`, `መልስ፦`, `####`, `\boxed{...}`).
  - `amharic_arithmetic_reward`: grades arithmetic completions containing either Arabic (`42`) or Ethiopic (`፵፪`) numerals.
  - `amharic_multiple_choice_reward`: supports both Ge'ez (`ሀ`, `ለ`, `ሐ`, `መ`, `ሠ`) and Latin (`A`–`E`) option labels.

## Running the Scripts

Run the CPU-only Amharic reward benchmark (no GPU or PyTorch required):

```bash
python examples/scripts/evaluate_amharic_rewards.py
```

Run GRPO training on Amharic arithmetic (requires CUDA + `pip install -e .`):

```bash
python examples/scripts/grpo_amharic_study.py --model_name_or_path Qwen/Qwen2.5-0.5B-Instruct --max_steps 40
```

