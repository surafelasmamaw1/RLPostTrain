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

import pickle
import threading

import pytest

from trl.rewards import (
    accuracy_reward,
    arithmetic_accuracy_reward,
    arithmetic_step_reward,
    boxed_format_reward,
    clip_reward,
    combine_rewards,
    distinct_ngram_ratio,
    exact_match_reward,
    get_cosine_scaled_reward,
    get_length_target_reward,
    get_repetition_penalty_reward,
    get_soft_overlong_punishment,
    get_vocabulary_diversity_reward,
    json_format_reward,
    markdown_code_block_reward,
    multiple_choice_reward,
    ngram_repetition_rate,
    normalize_rewards,
    reasoning_accuracy_reward,
    regex_format_reward,
    tag_format_reward,
    think_format_reward,
)

from .testing_utils import TrlTestCase, require_math_latex


class TestThinkFormatReward(TrlTestCase):
    def test_valid_format(self):
        completions = [
            "<think>This is my reasoning.</think>This is my answer.",  # Simple, one-line reasoning
            "<think>\nThis is my reasoning.\n</think>\nThis is my answer.",  # Multiline reasoning
            "<think>\nThis is\nmy reasoning.\n</think>\nThis is my answer.",  # Multiline reasoning
            "<think>\nThis is <some tag> my reasoning.</think>\nThis is my answer.",  # Reasoning including other tags
            "<think></think>\nThis is my answer.",  # Empty reasoning
        ]
        completions = [[{"content": completion}] for completion in completions]
        expected_rewards = [1.0, 1.0, 1.0, 1.0, 1.0]  # All should be valid
        rewards = think_format_reward(completions)
        assert rewards == expected_rewards

    def test_invalid_format(self):
        completions = [
            "<think>\nThis is my reasoning.\nThis is my answer.",  # No closing </think>
            "<think>This is my reasoning.\nThis is my answer.",  # No closing </think>
            "This is my reasoning. This is my answer.",  # No <think> tags
            "This is my reasoning.\nThis is my answer.",  # No <think> tags
            "This is my reasoning.</think>\nThis is my answer.",  # No opening <think>
            "This is my reasoning.</think>This is my answer.",  # No opening <think>
            "This<think>is my reasoning.</think>\nThis is my answer.",  # <think> tag in the middle
            "<think>This is<think>my reasoning.</think></think>This is my answer.",  # Nested <think> tags
            "<think>This is</think>\nmy\n<think>reasoning.</think>\nThis is my answer.",  # Multiline <think>
        ]
        completions = [[{"content": completion}] for completion in completions]
        expected_rewards = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]  # All should be invalid
        rewards = think_format_reward(completions)
        assert rewards == expected_rewards

    def test_mixed_format(self):
        completions = [
            "<think>This is my reasoning.</think>This is my answer.",  # Valid
            "<think>\nThis is my reasoning.\n</think>\nThis is my answer.",  # Valid
            "<think>This is my reasoning.\nThis is my answer.",  # Invalid
            "This is my reasoning. This is my answer.",  # Invalid
        ]
        completions = [[{"content": completion}] for completion in completions]
        expected_rewards = [1.0, 1.0, 0.0, 0.0]
        rewards = think_format_reward(completions)
        assert rewards == expected_rewards


class TestSoftOverlongPunishmentReward:
    def test_soft_overlong_punishment_short_completion(self):
        """Test soft overlong punishment reward function with a short completion."""
        # length 50, with max=100 and soft cache=20, reward should be 0.
        reward_fn = get_soft_overlong_punishment(max_completion_len=100, soft_punish_cache=20)
        completion_ids = [[1] * 50]  # 50 <= 80
        rewards = reward_fn(completion_ids=completion_ids)
        assert rewards == [0]

    def test_soft_overlong_punishment_long_completion(self):
        """Test soft overlong punishment reward function with a longer than max completion."""
        # 110 > 100, reward should be -1.
        reward_fn = get_soft_overlong_punishment(max_completion_len=100, soft_punish_cache=20)
        completion_ids = [[1] * 110]
        rewards = reward_fn(completion_ids)
        assert rewards == [-1]

    def test_soft_overlong_punishment_intermediate_completion(self):
        """Test soft overlong punishment reward function for intermediate length completion."""
        reward_fn = get_soft_overlong_punishment(max_completion_len=100, soft_punish_cache=20)
        completion_ids = [[1] * 90]  # 90 is between 80 and 100
        rewards = reward_fn(completion_ids)
        assert round(abs(rewards[0] - -0.5), 4) == 0

    def test_invalid_bounds_raise(self):
        with pytest.raises(ValueError):
            get_soft_overlong_punishment(max_completion_len=0, soft_punish_cache=10)
        with pytest.raises(ValueError):
            get_soft_overlong_punishment(max_completion_len=100, soft_punish_cache=-1)


class TestRepetitionPenaltyReward:
    def test_no_repetition_yields_zero(self):
        """A completion with only unique n-grams gets no penalty."""
        reward_fn = get_repetition_penalty_reward(ngram_size=2, max_penalty=-1.0)
        completion_ids = [[1, 2, 3, 4]]
        assert reward_fn(completion_ids) == [0.0]

    def test_full_repetition_approaches_max_penalty(self):
        """A fully repetitive completion approaches max_penalty."""
        reward_fn = get_repetition_penalty_reward(ngram_size=2, max_penalty=-1.0)
        # [5, 5, 5, 5, 5] -> 4 bigrams, 1 unique -> scaling = 1 - 1/4 = 0.75
        completion_ids = [[5, 5, 5, 5, 5]]
        assert reward_fn(completion_ids) == [pytest.approx(-0.75)]

    def test_partial_repetition(self):
        reward_fn = get_repetition_penalty_reward(ngram_size=2, max_penalty=-1.0)
        # [1, 2, 1, 2, 1, 2] -> 5 bigrams, 2 unique -> scaling = 1 - 2/5 = 0.6
        completion_ids = [[1, 2, 1, 2, 1, 2]]
        assert reward_fn(completion_ids) == [pytest.approx(-0.6)]

    def test_completion_shorter_than_ngram_size_yields_zero(self):
        reward_fn = get_repetition_penalty_reward(ngram_size=3, max_penalty=-1.0)
        completion_ids = [[1, 2]]  # 2 tokens < ngram_size
        assert reward_fn(completion_ids) == [0.0]

    def test_completion_exactly_ngram_size_yields_zero(self):
        reward_fn = get_repetition_penalty_reward(ngram_size=3, max_penalty=-1.0)
        completion_ids = [[1, 2, 3]]  # a single, unique n-gram
        assert reward_fn(completion_ids) == [0.0]

    def test_empty_completion_yields_zero(self):
        reward_fn = get_repetition_penalty_reward(ngram_size=3, max_penalty=-1.0)
        completion_ids = [[]]
        assert reward_fn(completion_ids) == [0.0]

    def test_max_penalty_scales_reward(self):
        reward_fn = get_repetition_penalty_reward(ngram_size=2, max_penalty=-0.5)
        # scaling 0.75 * max_penalty -0.5 = -0.375
        completion_ids = [[5, 5, 5, 5, 5]]
        assert reward_fn(completion_ids) == [pytest.approx(-0.375)]

    def test_ngram_size_changes_reward(self):
        completion_ids = [[1, 2, 3, 1, 2, 3]]
        # bigrams: 5 total, 3 unique -> 1 - 3/5 = 0.4
        reward_bigram = get_repetition_penalty_reward(ngram_size=2, max_penalty=-1.0)
        assert reward_bigram(completion_ids) == [pytest.approx(-0.4)]
        # trigrams: 4 total, 3 unique -> 1 - 3/4 = 0.25
        reward_trigram = get_repetition_penalty_reward(ngram_size=3, max_penalty=-1.0)
        assert reward_trigram(completion_ids) == [pytest.approx(-0.25)]

    def test_batch_of_completions(self):
        reward_fn = get_repetition_penalty_reward(ngram_size=2, max_penalty=-1.0)
        completion_ids = [
            [1, 2, 3, 4],  # no repetition
            [5, 5, 5, 5, 5],  # full repetition
            [9],  # shorter than ngram_size
        ]
        assert reward_fn(completion_ids) == [pytest.approx(0.0), pytest.approx(-0.75), pytest.approx(0.0)]

    def test_positive_max_penalty_raises(self):
        with pytest.raises(ValueError):
            get_repetition_penalty_reward(ngram_size=2, max_penalty=0.5)

    def test_non_positive_ngram_size_raises(self):
        with pytest.raises(ValueError):
            get_repetition_penalty_reward(ngram_size=0, max_penalty=-1.0)
        with pytest.raises(ValueError):
            get_repetition_penalty_reward(ngram_size=-2, max_penalty=-1.0)


class TestArithmeticAccuracyReward:
    def test_exact_and_formatted_answers(self):
        completions = [
            [{"content": "Let's calculate: 12 + 30 = 42."}],
            [{"content": "Step by step...\n#### 1,024"}],
            [{"content": r"Therefore the answer is \boxed{-15}."}],
            [{"content": "The result is 3.5"}],
        ]
        solutions = ["42", "1024", -15, 3.5]
        assert arithmetic_accuracy_reward(completions, solutions) == [1.0, 1.0, 1.0, 1.0]

    def test_incorrect_and_unparseable(self):
        completions = [
            [{"content": "I think it is 41."}],
            [{"content": "No numbers here."}],
            [{"content": ""}],
        ]
        solutions = ["42", "42", "42"]
        assert arithmetic_accuracy_reward(completions, solutions) == [0.0, 0.0, 0.0]

    def test_string_completions_and_empty_batch(self):
        assert arithmetic_accuracy_reward([], []) == []
        assert arithmetic_accuracy_reward(["Answer: 99", "Answer: 100"], [99, 99]) == [1.0, 0.0]

    def test_length_mismatch_raises(self):
        with pytest.raises(ValueError):
            arithmetic_accuracy_reward([[{"content": "42"}]], ["42", "43"])

    def test_extra_kwargs_are_ignored(self):
        """Trainers pass prompts/completions/etc. as kwargs; the reward must accept and ignore them."""
        reward_fn = get_repetition_penalty_reward(ngram_size=2, max_penalty=-1.0)
        completion_ids = [[5, 5, 5, 5, 5]]
        rewards = reward_fn(completion_ids, prompts=["x"], completions=[[{"content": "5 5 5 5 5"}]])
        assert rewards == [pytest.approx(-0.75)]

    def test_reward_is_picklable(self):
        """The reward must survive pickling for the async GRPO rollout worker."""
        reward_fn = get_repetition_penalty_reward(ngram_size=2, max_penalty=-1.0)
        unpickled = pickle.loads(pickle.dumps(reward_fn))
        completion_ids = [[5, 5, 5, 5, 5]]
        assert unpickled(completion_ids) == [pytest.approx(-0.75)]
        assert unpickled.__name__ == "repetition_penalty_reward"


class TestAccuracyReward:
    @require_math_latex
    def test_accuracy_reward_correct_answer(self):
        """Test accuracy_reward with a correct answer."""
        completion = [[{"content": r"\boxed{\frac{63}{400}}"}], [{"content": r"\boxed{\frac{63}{400}}"}]]
        solution = [r"\frac{63}{400}", "63/400"]
        rewards = accuracy_reward(completion, solution)
        assert rewards[0] == 1.0
        assert rewards[1] == 1.0

    @require_math_latex
    def test_accuracy_reward_wrong_answer(self):
        """Test accuracy_reward with an incorrect answer."""
        completion = [[{"content": r"\boxed{\frac{64}{400}}"}]]
        solution = [r"\frac{63}{400}"]
        rewards = accuracy_reward(completion, solution)
        assert rewards[0] == 0.0

    @require_math_latex
    def test_accuracy_reward_wrong_answer_no_latex(self):
        """Test accuracy_reward with an incorrect answer and gold solution with no latex."""
        completion = [[{"content": r"\boxed{3}"}]]
        solution = ["6"]
        rewards = accuracy_reward(completion, solution)
        assert rewards[0] == 0.0

    @require_math_latex
    def test_accuracy_reward_unparsable_gold(self):
        """Test accuracy_reward with an unparsable gold solution."""
        completion = [
            [{"content": "Answer is forty two."}],
            [{"content": r"Some other content. \boxed{43}."}],
        ]
        solution = [
            "Answer is forty two.",
            "Answer is forty three.",
        ]
        rewards = accuracy_reward(completion, solution)
        assert rewards[0] is None
        assert rewards[1] is None

    @require_math_latex
    def test_accuracy_reward_in_worker_thread(self):
        """Test that accuracy_reward works when called from a non-main thread."""
        completions = [[{"content": r"\boxed{\frac{1}{3}}"}]]
        solutions = [r"\frac{1}{3}"]
        results = []
        exceptions = []

        def target():
            try:
                results.extend(accuracy_reward(completions, solutions))
            except Exception as e:
                exceptions.append(e)

        t = threading.Thread(target=target)
        t.start()
        t.join()

        assert not exceptions, f"accuracy_reward raised in worker thread: {exceptions[0]}"
        assert results == [1.0]

    @require_math_latex
    def test_accuracy_reward_does_not_hang(self, monkeypatch):
        """An answer that makes sympy compute forever scores 0 instead of hanging (huggingface/Math-Verify#65)."""
        from trl.rewards import accuracy_rewards

        monkeypatch.setattr(accuracy_rewards, "GRADE_TIMEOUT", 10)
        completions = [
            [{"content": r"\boxed{\dfrac{5^{\left(5^{\left(5^{\left(5^5\right)}\right)} - 4\right)} - 5}{16}}"}],
            [{"content": r"\boxed{\frac{1}{3}}"}],
        ]
        solutions = [r"\frac{1}{3}", r"\frac{1}{3}"]
        results = []

        # Off the main thread, as in the async GRPO rollout worker
        t = threading.Thread(target=lambda: results.extend(accuracy_reward(completions, solutions)))
        t.start()
        t.join(timeout=60)

        assert not t.is_alive(), "accuracy_reward hung"
        # The grading process is restarted after the timeout, so the next answer is still graded
        assert results == [0.0, 1.0]

    @require_math_latex
    def test_accuracy_reward_after_grading_process_died(self):
        """If the grading process died (e.g. out of memory), the next call starts a new one."""
        from trl.rewards import accuracy_rewards

        completions = [[{"content": r"\boxed{\frac{1}{3}}"}]]
        solutions = [r"\frac{1}{3}"]
        assert accuracy_reward(completions, solutions) == [1.0]
        accuracy_rewards._grader._process.kill()
        accuracy_rewards._grader._process.wait()
        assert accuracy_reward(completions, solutions) == [1.0]


class TestReasoningAccuracyReward:
    @require_math_latex
    def test_correct_answer_yields_unit_reward(self):
        completions = [
            [{"content": r"<think> Reasoning content </think> \boxed{\frac{63}{400}}"}],
            [{"content": r"Reasoning content </think> \boxed{\frac{63}{400}}"}],
        ]
        solutions = [r"\frac{63}{400}", r"\frac{63}{400}"]
        rewards = reasoning_accuracy_reward(completions, solutions)
        assert rewards[0] == 1.0
        assert rewards[1] == 1.0

    @require_math_latex
    def test_correct_answer_with_custom_tags_yields_unit_reward(self):
        completions = [
            [{"content": r"<REASONING_START> Reasoning content </REASONING_END> \boxed{\frac{63}{400}}"}],
        ]
        solutions = [
            r"\frac{63}{400}",
        ]
        rewards = reasoning_accuracy_reward(completions, solutions, reasoning_delimiters=["</REASONING_END>"])
        assert rewards[0] == 1.0

    @require_math_latex
    def test_incorrect_answer_yields_zero_reward(self):
        completion = [[{"content": r"<think> Reasoning content </think> \boxed{\frac{64}{400}}"}]]
        solution = [r"\frac{63}{400}"]
        rewards = reasoning_accuracy_reward(completion, solution)
        assert rewards[0] == 0.0

    @require_math_latex
    def test_correct_answer_in_reasoning_yields_zero_reward(self):
        completions = [
            [{"content": r"<think> My answer is \boxed{42} </think> Some other text."}],
            [{"content": r"<think> The answer is \boxed{42} </think> Here's a wrong answer: \boxed{43}."}],
        ]
        solutions = [r"\boxed{42}", r"\boxed{42}"]
        rewards = reasoning_accuracy_reward(completions, solutions)
        assert rewards[0] == 0.0
        assert rewards[1] == 0.0

    @require_math_latex
    def test_incomplete_reasoning_yields_zero_reward(self):
        completions = [
            [{"content": r"<think> Incomplete reasoning without closing tag"}],
            [{"content": r"Correct answer \frac{63}{400} but completely missing reasoning content"}],
        ]
        solutions = [r"\frac{63}{400}", r"\frac{63}{400}"]
        rewards = reasoning_accuracy_reward(completions, solutions)
        assert rewards[0] == 0.0
        assert rewards[1] == 0.0

    @require_math_latex
    def test_unparsable_gold_solution_yields_none_reward(self):
        completions = [
            [{"content": r"<think> Reasoning content </think> \boxed{42}"}],
        ]
        solutions = [
            "forty two",
        ]
        rewards = reasoning_accuracy_reward(completions, solutions)
        assert rewards[0] is None


class TestCosineScaledReward:
    @require_math_latex
    def test_correct_shorter_rewarded_more(self):
        """For correct completions, a shorter one gets a higher reward."""
        reward_fn = get_cosine_scaled_reward(max_len=100)
        completions = [[{"content": r"\boxed{\frac{1}{3}}"}], [{"content": r"\boxed{\frac{1}{3}}"}]]
        solution = [r"\frac{1}{3}", r"\frac{1}{3}"]
        completion_ids = [[1] * 25, [1] * 75]
        rewards = reward_fn(completions, solution, completion_ids)
        assert rewards[0] > rewards[1]
        assert rewards == [pytest.approx(0.92678, abs=1e-4), pytest.approx(0.57322, abs=1e-4)]

    @require_math_latex
    def test_wrong_longer_penalized_less(self):
        """For wrong completions, a longer one is penalized less (closer to zero)."""
        reward_fn = get_cosine_scaled_reward(max_len=100)
        completions = [[{"content": r"\boxed{\frac{1}{2}}"}], [{"content": r"\boxed{\frac{1}{2}}"}]]
        solution = [r"\frac{1}{3}", r"\frac{1}{3}"]
        completion_ids = [[1] * 25, [1] * 75]
        rewards = reward_fn(completions, solution, completion_ids)
        assert rewards[1] > rewards[0]
        assert rewards == [pytest.approx(-0.92678, abs=1e-4), pytest.approx(-0.57322, abs=1e-4)]

    @require_math_latex
    def test_midpoint_values(self):
        """At half of max_len (cosine = 0), correct -> 0.75 and wrong -> -0.75 with default bounds."""
        reward_fn = get_cosine_scaled_reward(max_len=100)
        completions = [[{"content": r"\boxed{\frac{1}{3}}"}], [{"content": r"\boxed{\frac{1}{2}}"}]]
        solution = [r"\frac{1}{3}", r"\frac{1}{3}"]
        completion_ids = [[1] * 50, [1] * 50]
        rewards = reward_fn(completions, solution, completion_ids)
        assert rewards == [pytest.approx(0.75), pytest.approx(-0.75)]

    @require_math_latex
    def test_correct_boundary_values(self):
        """Correct: shortest -> max_value_correct (1.0), longest -> min_value_correct (0.5)."""
        reward_fn = get_cosine_scaled_reward(max_len=100)
        completions = [[{"content": r"\boxed{\frac{1}{3}}"}], [{"content": r"\boxed{\frac{1}{3}}"}]]
        solution = [r"\frac{1}{3}", r"\frac{1}{3}"]
        completion_ids = [[], [1] * 100]
        rewards = reward_fn(completions, solution, completion_ids)
        assert rewards == [pytest.approx(1.0), pytest.approx(0.5)]

    @require_math_latex
    def test_wrong_boundary_values(self):
        """Wrong: shortest -> min_value_wrong (-1.0), longest -> max_value_wrong (-0.5)."""
        reward_fn = get_cosine_scaled_reward(max_len=100)
        completions = [[{"content": r"\boxed{\frac{1}{2}}"}], [{"content": r"\boxed{\frac{1}{2}}"}]]
        solution = [r"\frac{1}{3}", r"\frac{1}{3}"]
        completion_ids = [[], [1] * 100]
        rewards = reward_fn(completions, solution, completion_ids)
        assert rewards == [pytest.approx(-1.0), pytest.approx(-0.5)]


class TestTagFormatReward:
    def test_custom_tag_and_non_empty(self):
        completions = [
            [{"content": "<answer>42</answer>"}],
            [{"content": "Reasoning...\n<answer>  42  </answer>"}],
            [{"content": "<answer>   </answer>"}],
            [{"content": "<answer>1</answer><answer>2</answer>"}],
        ]
        assert tag_format_reward(completions, tag="answer") == [1.0, 1.0, 0.0, 0.0]
        assert tag_format_reward([[{"content": "<answer></answer>"}]], tag="answer", require_non_empty=False) == [1.0]

    def test_empty_and_invalid_tag(self):
        assert tag_format_reward([], tag="answer") == []
        with pytest.raises(ValueError):
            tag_format_reward(["<123>x</123>"], tag="123")


class TestBoxedFormatReward:
    def test_boxed_valid_and_invalid(self):
        completions = [
            [{"content": r"Result: \boxed{42}"}],
            [{"content": r"\boxed{   }"}],
            [{"content": "No box here"}],
        ]
        assert boxed_format_reward(completions) == [1.0, 0.0, 0.0]
        assert boxed_format_reward([]) == []


class TestJsonFormatReward:
    def test_json_and_required_keys(self):
        completions = [
            [{"content": '{"answer": 42, "steps": ["a"]}'}],
            [{"content": '```json\n{"answer": 42}\n```'}],
            [{"content": "not json"}],
        ]
        assert json_format_reward(completions) == [1.0, 1.0, 0.0]
        assert json_format_reward(completions, required_keys=["answer", "steps"]) == [1.0, 0.0, 0.0]
        assert json_format_reward([]) == []


class TestArithmeticStepReward:
    def test_shaped_credit_breakdown(self):
        completions = [
            [{"content": "steps\n#### 42"}],  # format + correct -> 1.0
            [{"content": "steps\n#### 41"}],  # format only -> 0.25
            [{"content": "42"}],  # correct only -> 0.75
            [{"content": "no"}],  # neither -> 0.0
        ]
        assert arithmetic_step_reward(completions, ["42", "42", "42", "42"]) == [1.0, 0.25, 0.75, 0.0]

    def test_invalid_format_weight_raises(self):
        with pytest.raises(ValueError):
            arithmetic_step_reward(["42"], ["42"], format_weight=1.5)


class TestNgramMetrics:
    def test_repetition_and_distinct_complement(self):
        tokens = [1, 2, 1, 2, 1, 2]
        rep = ngram_repetition_rate(tokens, ngram_size=2)
        dist = distinct_ngram_ratio(tokens, ngram_size=2)
        assert rep == pytest.approx(0.6)
        assert dist == pytest.approx(0.4)
        assert rep + dist == pytest.approx(1.0)


class TestLengthTargetReward:
    def test_in_band_and_out_of_band(self):
        reward_fn = get_length_target_reward(target_length=20, tolerance=5, max_penalty=-1.0)
        rewards = reward_fn([[1] * 20, [1] * 25, [1] * 35])
        assert rewards[0] == 0.0
        assert rewards[1] == 0.0
        assert rewards[2] == pytest.approx(-0.5)

    def test_is_picklable(self):
        reward_fn = get_length_target_reward(target_length=20, tolerance=5)
        unpickled = pickle.loads(pickle.dumps(reward_fn))
        assert unpickled([[1] * 20]) == [0.0]


class TestCombineRewards:
    def test_weighted_combination_and_pickling(self):
        rep_fn = get_repetition_penalty_reward(ngram_size=2, max_penalty=-1.0)
        len_fn = get_length_target_reward(target_length=4, tolerance=0, max_penalty=-1.0)
        combined = combine_rewards([rep_fn, len_fn], weights=[1.0, 0.5])
        unpickled = pickle.loads(pickle.dumps(combined))
        assert unpickled([[1, 2, 3, 4]]) == [pytest.approx(0.0)]
        assert unpickled([[5, 5, 5, 5]]) == [pytest.approx(-1.0)]

    def test_validation_errors(self):
        with pytest.raises(ValueError):
            combine_rewards([])
        with pytest.raises(ValueError):
            combine_rewards([get_repetition_penalty_reward()], weights=[1.0, 2.0])


class TestRegexFormatReward:
    def test_regex_match_and_empty(self):
        assert regex_format_reward(["id: 123", "no id"], pattern=r"id:\s*\d+") == [1.0, 0.0]
        assert regex_format_reward([], pattern=r"\d+") == []
        with pytest.raises(ValueError):
            regex_format_reward(["a"], pattern="")


class TestMarkdownCodeBlockReward:
    def test_fenced_code_blocks(self):
        completions = [
            "```python\nprint(1)\n```",
            "```python\n   \n```",
            "```sql\nSELECT 1;\n```",
        ]
        assert markdown_code_block_reward(completions, language="python") == [1.0, 0.0, 0.0]
        assert markdown_code_block_reward(completions) == [1.0, 0.0, 1.0]


class TestExactMatchReward:
    def test_normalization_and_markers(self):
        completions = [
            [{"content": r"\boxed{Paris}"}],
            [{"content": "####   new   york "}],
            [{"content": "London"}],
        ]
        assert exact_match_reward(completions, ["paris", "New York", "berlin"]) == [1.0, 1.0, 0.0]


class TestMultipleChoiceReward:
    def test_extracts_mcq_letters(self):
        completions = [
            [{"content": "Thinking... Answer: (B)"}],
            [{"content": r"Therefore \boxed{C}."}],
            [{"content": "No valid option here."}],
        ]
        assert multiple_choice_reward(completions, ["B", "c", "A"]) == [1.0, 1.0, 0.0]


class TestClipAndNormalizeRewards:
    def test_clip_reward_and_pickling(self):
        rep_fn = get_repetition_penalty_reward(ngram_size=2, max_penalty=-1.0)
        clipped = clip_reward(rep_fn, min_value=-0.3, max_value=0.0)
        unpickled = pickle.loads(pickle.dumps(clipped))
        assert unpickled([[5, 5, 5, 5, 5], [1, 2, 3, 4]]) == [pytest.approx(-0.3), 0.0]

    def test_normalize_rewards(self):
        normed = normalize_rewards([1.0, 2.0, 3.0])
        assert sum(normed) == pytest.approx(0.0)
        assert normalize_rewards([1.0, 1.0]) == [0.0, 0.0]
        assert normalize_rewards([]) == []


class TestVocabularyDiversityReward:
    def test_penalizes_low_unique_ratio(self):
        reward_fn = get_vocabulary_diversity_reward(min_unique_ratio=0.5, max_penalty=-1.0)
        rewards = reward_fn([[1, 2, 3, 4], [1, 1, 1, 1], []])
        assert rewards[0] == 0.0
        assert rewards[1] == pytest.approx(-0.5)
        assert rewards[2] == 0.0

    @require_math_latex
    def test_length_exceeding_max_len_is_clamped(self):
        """Completions longer than max_len stay at the long-length bound (no climb back up past max_len)."""
        reward_fn = get_cosine_scaled_reward(max_len=100)
        completions = [[{"content": r"\boxed{\frac{1}{3}}"}], [{"content": r"\boxed{\frac{1}{2}}"}]]
        solution = [r"\frac{1}{3}", r"\frac{1}{3}"]
        completion_ids = [[1] * 200, [1] * 200]  # both 2x max_len
        rewards = reward_fn(completions, solution, completion_ids)
        # correct -> min_value_correct (0.5), wrong -> max_value_wrong (-0.5); same as at exactly max_len
        assert rewards == [pytest.approx(0.5), pytest.approx(-0.5)]

    @require_math_latex
    def test_unparsable_gold_yields_none(self):
        """An unparseable gold solution is skipped, as in accuracy_reward."""
        reward_fn = get_cosine_scaled_reward(max_len=100)
        completions = [[{"content": r"\boxed{42}"}]]
        solution = ["forty two"]
        completion_ids = [[1] * 50]
        rewards = reward_fn(completions, solution, completion_ids)
        assert rewards == [None]

    @require_math_latex
    def test_custom_value_bounds(self):
        reward_fn = get_cosine_scaled_reward(max_len=100, min_value_correct=0.0, max_value_correct=2.0)
        completions = [[{"content": r"\boxed{\frac{1}{3}}"}]]
        solution = [r"\frac{1}{3}"]
        completion_ids = [[1] * 50]  # progress 0.5, cosine 0 -> 0.0 + 0.5 * (2.0 - 0.0) * 1 = 1.0
        rewards = reward_fn(completions, solution, completion_ids)
        assert rewards == [pytest.approx(1.0)]

    @require_math_latex
    def test_reward_is_picklable(self):
        """The reward must survive pickling for the async GRPO rollout worker."""
        reward_fn = get_cosine_scaled_reward(max_len=100)
        unpickled = pickle.loads(pickle.dumps(reward_fn))
        completions = [[{"content": r"\boxed{\frac{1}{3}}"}]]
        solution = [r"\frac{1}{3}"]
        completion_ids = [[1] * 50]
        assert unpickled(completions, solution, completion_ids) == [pytest.approx(0.75)]
        assert unpickled.__name__ == "cosine_scaled_reward"
