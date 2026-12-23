"""Turn files into passages that remember where they came from."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

SUPPORTED = {".md", ".txt", ".pdf"}
_HEADING = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")


@dataclass(frozen=True)
class Passage:
    document: str
    heading: str
    text: str
    location: str


def load(path: Path, name: str | None = None, max_chars: int = 700) -> list[Passage]:
    name = name or path.name
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED:
        raise ValueError(f"{path.name}: unsupported type, use one of {sorted(SUPPORTED)}")
    if suffix == ".pdf":
        passages: list[Passage] = []
        for number, page in enumerate(PdfReader(path).pages, start=1):
            for piece in split(page.extract_text() or "", name, max_chars, markdown=False):
                passages.append(Passage(name, "", piece.text, f"page {number}"))
        return passages
    return split(path.read_text("utf-8"), name, max_chars, markdown=suffix == ".md")


def split(text: str, document: str, max_chars: int = 700, markdown: bool = True) -> list[Passage]:
    """Pack whole paragraphs into passages, never crossing a heading."""
    passages: list[Passage] = []
    trail: list[str] = []
    block: list[str] = []
    block_start = 0
    held: list[tuple[int, int, str]] = []

    def flush() -> None:
        if held:
            body = "\n\n".join(part for _, _, part in held)
            where = f"lines {held[0][0]}-{held[-1][1]}"
            passages.append(Passage(document, " > ".join(trail), body, where))
            held.clear()

    def close_block(end: int) -> None:
        if not block:
            return
        paragraph = "\n".join(block)
        size = sum(len(part) for _, _, part in held)
        if held and size + len(paragraph) > max_chars:
            flush()
        held.append((block_start, end, paragraph))
        block.clear()

    lines = text.splitlines()
    for number, line in enumerate(lines, start=1):
        heading = _HEADING.match(line) if markdown else None
        if heading:
            close_block(number - 1)
            flush()
            del trail[len(heading[1]) - 1 :]
            trail.append(heading[2])
        elif not line.strip():
            close_block(number - 1)
        else:
            if not block:
                block_start = number
            elif sum(len(part) for part in block) + len(line) > max_chars:
                close_block(number - 1)
                block_start = number
            block.append(line.rstrip())
    close_block(len(lines))
    flush()
    return passages
