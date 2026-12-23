"""The gate between the model and the reader: a claim passes only if its source supports it."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher
from itertools import pairwise

from .chunking import Passage
from .text import content_stems, is_negative, numbers, sentences

MIN_QUOTE_MATCH = 0.85
MIN_WORD_SUPPORT = 0.6
_NOISE = re.compile(r"[\s\W_]+")


@dataclass(frozen=True)
class Claim:
    text: str
    source: int
    quote: str


@dataclass(frozen=True)
class Verdict:
    claim: Claim
    supported: bool
    reason: str
    quote: str


def _flat(text: str) -> str:
    return _NOISE.sub(" ", text.lower()).strip()


def locate(quote: str, passage: str) -> str | None:
    """Return the passage's own words for this quote, or None if they are not there.

    Models often change a comma or drop an article. A near match is replaced by the real
    sentence, so the reader never sees a quote that the document does not contain.
    """
    wanted = _flat(quote)
    if len(wanted) < 3:
        return None
    parts = sentences(passage)
    windows = parts + [f"{a} {b}" for a, b in pairwise(parts)]
    for window in windows:
        if wanted in _flat(window):
            return window
    if wanted in _flat(passage):
        return passage
    scored = [(SequenceMatcher(None, wanted, _flat(w)).ratio(), w) for w in windows]
    score, best = max(scored, default=(0.0, ""))
    return best if score >= MIN_QUOTE_MATCH else None


def check(claim: Claim, passages: Sequence[Passage], question: str = "") -> Verdict:
    def reject(reason: str, quote: str = "") -> Verdict:
        return Verdict(claim, False, reason, quote)

    if not claim.text.strip():
        return reject("empty claim")
    if not 1 <= claim.source <= len(passages):
        return reject(f"cites source {claim.source}, which was not provided")
    passage = passages[claim.source - 1]
    quote = locate(claim.quote, passage.text)
    if quote is None:
        return reject("the quoted text is not in the cited source")
    stated_numbers = numbers(claim.text)
    known = numbers(quote) | numbers(passage.heading)
    if stated_numbers & known:
        # "A 10 year old may borrow 12 items": 10 is from the question, 12 is the proof.
        # Without a number from the source, the claim may only repeat a false assumption.
        known |= numbers(question)
    invented = stated_numbers - known
    if invented:
        return reject(f"number not in the quoted text: {', '.join(sorted(invented))}", quote)
    if is_negative(claim.text) != is_negative(quote):
        return reject("the claim and the quoted text disagree on a negation", quote)
    stated = content_stems(claim.text)
    missing = stated - content_stems(f"{passage.document} {passage.heading} {passage.text}")
    if stated and 1 - len(missing) / len(stated) < MIN_WORD_SUPPORT:
        return reject(f"words not in the source: {', '.join(sorted(missing))}", quote)
    return Verdict(claim, True, "supported", quote)
