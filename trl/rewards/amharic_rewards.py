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

import re
import unicodedata


_ETHIOPIC_PUNCTUATION = set("፡።፣፤፥፦፧፨")


def is_ethiopic_char(ch: str) -> bool:
    """Return ``True`` if ``ch`` is a character in the Unicode Ethiopic blocks."""
    if len(ch) != 1:
        return False
    code = ord(ch)
    return (
        0x1200 <= code <= 0x137F  # Ethiopic
        or 0x1380 <= code <= 0x139F  # Ethiopic Supplement
        or 0x2D80 <= code <= 0x2DDF  # Ethiopic Extended
        or 0xAB00 <= code <= 0xAB2F  # Ethiopic Extended-A
    )


def ethiopic_char_ratio(text: str) -> float:
    """Compute the fraction of non-whitespace characters in ``text`` that belong to Ethiopic script."""
    non_space = [ch for ch in text if not ch.isspace()]
    if not non_space:
        return 0.0
    ethiopic_count = sum(1 for ch in non_space if is_ethiopic_char(ch))
    return ethiopic_count / len(non_space)


def normalize_amharic_text(text: str, convert_wordspace: bool = True) -> str:
    """
    Normalize Amharic text for verifiable comparison.

    Applies Unicode NFC normalization, optionally converts Ethiopic wordspace (``፡``) to ASCII space,
    and collapses repeated whitespace.
    """
    out = unicodedata.normalize("NFC", text)
    if convert_wordspace:
        out = out.replace("፡", " ")
    return " ".join(out.split())
