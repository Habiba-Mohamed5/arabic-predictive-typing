"""Turning text into the words a person would type.

One decision here: the vowel marks are stripped. Almost nobody types them, so a
keyboard that expected them would be predicting a language nobody writes. The
surface form of every word is kept as it appears in the corpus, because the
suggestions a user sees have to be spelled the way they would type them.
"""

from __future__ import annotations

import re

WORD = re.compile(r"[\u0621-\u064A\u0660-\u0669A-Za-z0-9_]+")
MARKS = re.compile(r"[\u064B-\u0652\u0670\u0640]")


def clean(text: str) -> str:
    return MARKS.sub("", text)


def words(text: str) -> list[str]:
    return WORD.findall(clean(text))
