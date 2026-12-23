"""Small text helpers shared by retrieval and verification."""

from __future__ import annotations

import re

STOPWORDS = frozenset(
    """a an and any are as at be been being but by can could did do does for from had has have how
    i if in into is it its many may me might much must my of on or our out per shall should so some
    such than that the their them then there these they this those to under up was we were what when
    where which who whom why will with would you your""".split()
)
NEGATIONS = frozenset(
    "no not never none neither nor without cannot can't don't doesn't isn't aren't won't".split()
)
# "Refused" and "may not" say the same thing, and "forbidden" is the opposite of "allowed".
REFUSALS = frozenset(
    """ban banned banning blocked denied deny forbid forbidden forbids prevent prevented prevents
    prohibited prohibits refuse refused refuses reject rejected rejects unavailable""".split()
)
_NUMBER_WORDS = {
    word: str(value)
    for value, word in enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve".split()
    )
}
_WORD = re.compile(r"[a-z0-9]+(?:[.,:][0-9]+)*(?:'[a-z]+)?")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


def words(text: str) -> list[str]:
    """Lowercase words and numbers; "1,500" becomes "1500" and "two" becomes "2"."""
    found = _WORD.findall(text.lower().replace("\u2019", "'"))
    return [_NUMBER_WORDS.get(w, w.replace(",", "") if w[0].isdigit() else w) for w in found]


def stem(word: str) -> str:
    """Strip common English endings. Crude on purpose: it only has to be consistent."""
    if word[0].isdigit():
        return word
    word = word.removesuffix("'s")
    for ending, replacement in (("ies", "y"), ("ing", ""), ("ed", ""), ("es", ""), ("s", "")):
        if word.endswith(ending) and len(word) - len(ending) >= 3:
            word = word[: -len(ending)] + replacement
            break
    return word.removesuffix("e") if len(word) > 3 else word


def content_stems(text: str) -> set[str]:
    return {stem(w) for w in words(text) if w not in STOPWORDS and w not in NEGATIONS}


def numbers(text: str) -> set[str]:
    return {w for w in words(text) if w[0].isdigit()}


def is_negative(text: str) -> bool:
    return any(w in NEGATIONS or w in REFUSALS for w in words(text))


def sentences(text: str) -> list[str]:
    """Split into sentences. Every line of a list or table counts as its own sentence."""
    parts: list[str] = []
    for line in text.splitlines():
        if not line.strip("|-: "):
            continue
        cleaned = line.strip().strip("|").lstrip("-*").strip()
        if cleaned:
            parts.extend(p.strip() for p in _SENTENCE_END.split(cleaned) if p.strip())
    return parts
