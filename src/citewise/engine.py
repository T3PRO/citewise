"""Retrieve, draft, verify, answer."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from .index import Hit, Index, Mode
from .providers import Provider
from .verify import Claim, Verdict, check

REFUSAL = "I could not find this in the documents."


@dataclass(frozen=True)
class Answer:
    question: str
    text: str
    refused: bool
    kept: list[Verdict] = field(default_factory=list)
    blocked: list[Verdict] = field(default_factory=list)
    hits: list[Hit] = field(default_factory=list)
    seconds: float = 0.0


def ask(
    question: str, index: Index, provider: Provider, limit: int = 4, mode: Mode = "hybrid"
) -> Answer:
    started = time.perf_counter()
    question = question.strip()
    if not question:
        raise ValueError("the question is empty")
    hits = index.search(question, limit, mode)
    kept: list[Verdict] = []
    blocked: list[Verdict] = []
    if hits:
        passages = [hit.passage for hit in hits]
        draft = provider.draft(question, passages)
        if draft.answerable:
            for item in draft.claims:
                verdict = check(Claim(item.text, item.source, item.quote), passages, question)
                (kept if verdict.supported else blocked).append(verdict)
    text = " ".join(f"{v.claim.text.strip()} [{v.claim.source}]" for v in kept) or REFUSAL
    return Answer(question, text, not kept, kept, blocked, hits, time.perf_counter() - started)
