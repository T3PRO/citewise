from pathlib import Path

import pytest

from citewise.chunking import load, split

TEXT = """# Guide

Intro line.

## Setup

First paragraph.

Second paragraph.

### Linux

Run it.

## Use

Click.
"""


def test_passages_keep_the_heading_trail_and_real_line_numbers() -> None:
    found = [(p.heading, p.text, p.location) for p in split(TEXT, "guide.md")]
    assert found == [
        ("Guide", "Intro line.", "lines 3-3"),
        ("Guide > Setup", "First paragraph.\n\nSecond paragraph.", "lines 7-9"),
        ("Guide > Setup > Linux", "Run it.", "lines 13-13"),
        ("Guide > Use", "Click.", "lines 17-17"),
    ]


def test_long_text_is_split_without_losing_lines() -> None:
    lines = [f"Line {n} has a few words in it." for n in range(100)]
    passages = split("\n".join(lines), "long.txt", max_chars=300, markdown=False)
    assert len(passages) > 5
    assert "\n".join(p.text for p in passages).split("\n") == lines


def test_hash_signs_in_plain_text_are_not_headings() -> None:
    (passage,) = split("# not a heading", "notes.txt", markdown=False)
    assert passage.text == "# not a heading"


def test_empty_text_gives_no_passages() -> None:
    assert split("\n\n", "empty.md") == []


def test_unsupported_type_is_rejected(tmp_path: Path) -> None:
    file = tmp_path / "data.xlsx"
    file.write_text("x")
    with pytest.raises(ValueError, match="unsupported type"):
        load(file)


def tiny_pdf(*pages: str) -> bytes:
    """Build a small valid PDF by hand, so that the tests need no PDF writer."""
    kids = " ".join(f"{4 + 2 * n} 0 R" for n in range(len(pages)))
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    for number, text in enumerate(pages):
        stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET"
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {5 + 2 * number} 0 R"
            " /Resources << /Font << /F1 3 0 R >> >> >>"
        )
        objects.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")
    out = b"%PDF-1.4\n"
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n{body}\nendobj\n".encode()
    table = "".join(f"{offset:010} 00000 n \n" for offset in offsets)
    size = len(objects) + 1
    table_at = len(out)
    out += f"xref\n0 {size}\n0000000000 65535 f \n{table}".encode()
    return out + f"trailer\n<< /Size {size} /Root 1 0 R >>\nstartxref\n{table_at}\n%%EOF".encode()


def test_pdf_passages_point_to_their_page(tmp_path: Path) -> None:
    file = tmp_path / "manual.pdf"
    file.write_bytes(tiny_pdf("The pump is blue.", "The valve is red."))
    found = [(p.text.strip(), p.location) for p in load(file)]
    assert found == [("The pump is blue.", "page 1"), ("The valve is red.", "page 2")]
