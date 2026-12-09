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

import sys
from typing import TYPE_CHECKING

from .._lazy_module import _LazyModule


_import_structure = {
    "accuracy_rewards": ["accuracy_reward", "get_cosine_scaled_reward", "reasoning_accuracy_reward"],
    "amharic_rewards": [
        "amharic_arithmetic_reward",
        "amharic_code_switch_penalty",
        "amharic_exact_match_reward",
        "amharic_multiple_choice_reward",
        "amharic_punctuation_reward",
        "amharic_script_reward",
        "amharic_word_tokens",
        "ethiopic_char_ratio",
        "ethiopic_to_int",
        "get_amharic_repetition_penalty_reward",
        "int_to_ethiopic",
        "is_ethiopic_char",
        "normalize_amharic_homophones",
        "normalize_amharic_text",
    ],
    "arithmetic_rewards": [
        "arithmetic_accuracy_reward",
        "arithmetic_step_reward",
        "distinct_ngram_ratio",
        "exact_match_reward",
        "multiple_choice_reward",
        "ngram_repetition_rate",
    ],
    "format_rewards": [
        "boxed_format_reward",
        "json_format_reward",
        "markdown_code_block_reward",
        "regex_format_reward",
        "tag_format_reward",
        "think_format_reward",
    ],
    "other_rewards": [
        "clip_reward",
        "combine_rewards",
        "get_length_target_reward",
        "get_repetition_penalty_reward",
        "get_soft_overlong_punishment",
        "get_vocabulary_diversity_reward",
        "normalize_rewards",
    ],
}


if TYPE_CHECKING:
    from .accuracy_rewards import accuracy_reward, get_cosine_scaled_reward, reasoning_accuracy_reward
    from .amharic_rewards import (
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
    from .arithmetic_rewards import (
        arithmetic_accuracy_reward,
        arithmetic_step_reward,
        distinct_ngram_ratio,
        exact_match_reward,
        multiple_choice_reward,
        ngram_repetition_rate,
    )
    from .format_rewards import (
        boxed_format_reward,
        json_format_reward,
        markdown_code_block_reward,
        regex_format_reward,
        tag_format_reward,
        think_format_reward,
    )
    from .other_rewards import (
        clip_reward,
        combine_rewards,
        get_length_target_reward,
        get_repetition_penalty_reward,
        get_soft_overlong_punishment,
        get_vocabulary_diversity_reward,
        normalize_rewards,
    )


else:
    sys.modules[__name__] = _LazyModule(__name__, __file__, _import_structure, module_spec=__spec__)
