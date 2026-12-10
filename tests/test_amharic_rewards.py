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

import pytest

from trl.rewards import (
    amharic_arithmetic_reward,
    amharic_code_switch_penalty,
    amharic_exact_match_reward,
    amharic_multiple_choice_reward,
    amharic_punctuation_reward,
    amharic_script_reward,
    amharic_word_tokens,
    ethiopic_char_ratio,
    ethiopic_to_int,
    get_amharic_repetition_penalty_reward,
    int_to_ethiopic,
    is_ethiopic_char,
    normalize_amharic_homophones,
    normalize_amharic_text,
)


class TestAmharicTextAndNumerals:
    def test_unicode_and_normalization(self):
        assert is_ethiopic_char("ሰ")
        assert not is_ethiopic_char("A")
        assert ethiopic_char_ratio("ሰላም ዓለም") == pytest.approx(1.0)
        assert ethiopic_char_ratio("") == 0.0
        assert normalize_amharic_text("ሰላም፡ዓለም   ነው") == "ሰላም ዓለም ነው"

    def test_ethiopic_numeral_roundtrip(self):
        for n in (1, 9, 10, 42, 100, 234, 1999, 10000, 20503):
            eth = int_to_ethiopic(n)
            assert ethiopic_to_int(eth) == n

        with pytest.raises(ValueError):
            ethiopic_to_int("")
        with pytest.raises(ValueError):
            int_to_ethiopic(0)


class TestAmharicScriptAndPunctuation:
    def test_script_reward_prevents_language_drift(self):
        completions = [
            [{"content": "ይህ የአማርኛ ዓረፍተ ነገር ነው።"}],
            [{"content": "This is English text."}],
            [{"content": ""}],
        ]
        scores = amharic_script_reward(completions, min_ethiopic_ratio=0.6)
        assert scores[0] == 1.0
        assert scores[1] == 0.0
        assert scores[2] == 0.0
        assert amharic_script_reward([]) == []

    def test_punctuation_reward(self):
        completions = [
            [{"content": "መልሱ አርባ ሁለት ነው።"}],
            [{"content": "ስንት ነው፧"}],
            [{"content": "መልሱ አርባ ሁለት ነው"}],
            [{"content": ""}],
        ]
        assert amharic_punctuation_reward(completions) == [1.0, 1.0, 0.0, 0.0]


class TestAmharicTaskRewards:
    def test_amharic_exact_match_reward(self):
        completions = [
            [{"content": "ስሌቱን ከሰራን በኋላ መልስ: አዲስ፡አበባ።"}],
            [{"content": r"መልስ፦ \boxed{ኢትዮጵያ}"}],
            [{"content": "መልስ: ጎንደር"}],
        ]
        assert amharic_exact_match_reward(completions, ["አዲስ አበባ", "ኢትዮጵያ", "ባህር ዳር"]) == [1.0, 1.0, 0.0]

    def test_amharic_arithmetic_reward_arabic_and_ethiopic(self):
        completions = [
            [{"content": "12 + 30 = 42። መልስ: ፵፪"}],
            [{"content": "#### 42"}],
            [{"content": "መልስ: ፵፩"}],
        ]
        assert amharic_arithmetic_reward(completions, [42, "፵፪", 42]) == [1.0, 1.0, 0.0]

    def test_amharic_multiple_choice_reward(self):
        completions = [
            [{"content": "ምክንያቱም... መልስ: ሐ"}],
            [{"content": r"Therefore \boxed{B}."}],
            [{"content": "መልስ: ሀ"}],
        ]
        assert amharic_multiple_choice_reward(completions, ["ሐ", "B", "ለ"]) == [1.0, 1.0, 0.0]


class TestAmharicHomophonesAndTokenization:
    def test_homophone_canonicalization_and_exact_match(self):
        assert normalize_amharic_homophones("ሠላም ፀሐይ ዓለም") == "ሰላም ጸሀይ አለም"
        completions = [[{"content": "መልስ: ሠላም"}], [{"content": "መልስ: ፀሐይ"}]]
        assert amharic_exact_match_reward(completions, ["ሰላም", "ጸሀይ"]) == [1.0, 1.0]

    def test_amharic_word_tokens(self):
        assert amharic_word_tokens("ሰላም፡ዓለም፣ እንዴት ነህ።") == ["ሰላም", "ዓለም", "እንዴት", "ነህ"]


class TestAmharicRepetitionAndCodeSwitch:
    def test_amharic_word_repetition_and_pickling(self):
        rep_fn = get_amharic_repetition_penalty_reward(ngram_size=2, max_penalty=-1.0)
        unpickled = pickle.loads(pickle.dumps(rep_fn))
        scores = unpickled(["ሰላም ዓለም እንዴት ነህ", "ሰላም፡ሰላም፡ሰላም፡ሰላም"])
        assert scores[0] == 0.0
        assert scores[1] < -0.5

    def test_code_switch_penalty(self):
        completions = [
            "ይህ የአማርኛ ጽሑፍ ነው።",
            "ይህ GRPO ምሳሌ ነው።",
            "ይህ hello world ምሳሌ ነው።",
        ]
        scores = amharic_code_switch_penalty(completions, allowed_terms={"GRPO"}, max_penalty=-1.0)
        assert scores[0] == 0.0
        assert scores[1] == 0.0
        assert scores[2] < 0.0

