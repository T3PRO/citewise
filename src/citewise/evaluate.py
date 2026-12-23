"""Measure retrieval and answers against a question set with known answers."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import median

from .engine import ask
from .index import Index, Mode
from .providers import Provider, ProviderError


@dataclass(frozen=True)
class Question:
    id: str
    question: str
    section: str = ""
    expect: tuple[str, ...] = ()
    answerable: bool = True


@dataclass(frozen=True)
class Outcome:
    id: str
    question: str
    result: str
    answer: str
    blocked: list[str]
    seconds: float


def load_questions(path: Path) -> list[Question]:
    questions = []
    for number, line in enumerate(path.read_text("utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        item = Question(**{**row, "expect": tuple(row.get("expect", ()))})
        if item.answerable and not (item.section and item.expect):
            raise ValueError(f"line {number}: an answerable question needs section and expect")
        questions.append(item)
    return questions


def retrieval(
    questions: Iterable[Question], index: Index, mode: Mode, limit: int = 4
) -> dict[str, float]:
    ranks: list[int | None] = []
    for item in questions:
        if item.answerable:
            headings = [h.passage.heading for h in index.search(item.question, limit, mode)]
            found = [i for i, heading in enumerate(headings, 1) if heading.endswith(item.section)]
            ranks.append(found[0] if found else None)
    total = len(ranks) or 1
    return {
        "hit@1": sum(r == 1 for r in ranks) / total,
        f"hit@{limit}": sum(r is not None for r in ranks) / total,
        "mrr": sum(1 / r for r in ranks if r) / total,
    }


def answers(
    questions: Iterable[Question],
    index: Index,
    provider: Provider,
    limit: int = 4,
    progress: Callable[[Outcome], None] = lambda _: None,
) -> list[Outcome]:
    """Results: correct, wrong, missed (refused but answerable), refused (correctly), invented."""
    outcomes = []
    for item in questions:
        try:
            answer = ask(item.question, index, provider, limit)
        except ProviderError as error:
            outcome = Outcome(item.id, item.question, "error", str(error), [], 0.0)
        else:
            if answer.refused:
                result = "missed" if item.answerable else "refused"
            elif not item.answerable:
                result = "invented"
            else:
                body = " ".join(v.claim.text for v in answer.kept).lower()
                result = "correct" if any(e.lower() in body for e in item.expect) else "wrong"
            blocked = [f"{v.claim.text} ({v.reason})" for v in answer.blocked]
            outcome = Outcome(
                item.id, item.question, result, answer.text, blocked, round(answer.seconds, 2)
            )
        outcomes.append(outcome)
        progress(outcome)
    return outcomes


def summarize(outcomes: list[Outcome]) -> dict[str, float | int]:
    count = {
        name: sum(o.result == name for o in outcomes)
        for name in ("correct", "wrong", "missed", "refused", "invented", "error")
    }
    answerable = count["correct"] + count["wrong"] + count["missed"]
    unanswerable = count["refused"] + count["invented"]
    given = count["correct"] + count["wrong"] + count["invented"]
    return {
        **count,
        "answered_correctly": round(count["correct"] / answerable, 3) if answerable else 0.0,
        "refused_correctly": round(count["refused"] / unanswerable, 3) if unanswerable else 0.0,
        "precision_when_answering": round(count["correct"] / given, 3) if given else 0.0,
        "claims_blocked": sum(len(o.blocked) for o in outcomes),
        "median_seconds": round(median(o.seconds for o in outcomes), 2) if outcomes else 0.0,
    }


def write_report(path: Path, settings: dict[str, object], outcomes: list[Outcome]) -> None:
    report = {
        "settings": settings,
        "summary": summarize(outcomes),
        "outcomes": [asdict(o) for o in outcomes],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", "utf-8")
