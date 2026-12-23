import json
from collections.abc import Sequence
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from citewise.api import create_app
from citewise.chunking import Passage
from citewise.cli import main
from citewise.engine import REFUSAL, ask
from citewise.evaluate import Outcome, load_questions, retrieval, summarize
from citewise.index import Index
from citewise.providers import Draft, DraftClaim, ExtractiveProvider, ProviderError

from .conftest import HANDBOOK, QUESTIONS


class Scripted:
    """A model that says whatever the test tells it to."""

    name = "scripted"

    def __init__(self, *claims: tuple[int, str, str], fail: bool = False) -> None:
        self.claims = [DraftClaim(source=s, quote=q, text=t) for s, q, t in claims]
        self.fail = fail

    def draft(self, question: str, passages: Sequence[Passage]) -> Draft:
        if self.fail:
            raise ProviderError("model is down")
        return Draft(claims=self.claims, answerable=True)


COLOUR = "Colour printing costs 0.35 per page."


def test_only_verified_sentences_reach_the_answer(index: Index) -> None:
    model = Scripted((1, COLOUR, COLOUR), (1, COLOUR, "Colour printing costs 0.50 per page."))
    answer = ask("How much is colour printing?", index, model)
    assert answer.text == f"{COLOUR} [1]"
    assert [v.reason for v in answer.blocked] == ["number not in the quoted text: 0.50"]


def test_an_answer_with_nothing_verified_becomes_a_refusal(index: Index) -> None:
    answer = ask("How much is colour printing?", index, Scripted((1, "Free today!", "It is free.")))
    assert answer.refused
    assert answer.text == REFUSAL


def test_api_answers_with_sources(index: Index) -> None:
    client = TestClient(create_app(index, ExtractiveProvider()))
    reply = client.post("/ask", json={"question": "How much does colour printing cost?"}).json()
    assert reply["sentences"][0]["quote"] == COLOUR
    assert reply["sources"][0]["document"] == "fees.md"
    assert client.get("/health").json()["documents"] == 6
    assert "citewise" in client.get("/").text


def test_api_upload_makes_a_document_searchable(index: Index) -> None:
    client = TestClient(create_app(index, ExtractiveProvider()))
    body = b"# Garden\n\nThe roof garden opens at 11:00."
    assert client.post("/documents?name=garden.md", content=body).status_code == 201
    reply = client.post("/ask", json={"question": "When does the roof garden open?"}).json()
    assert "11:00" in reply["text"]


@pytest.mark.parametrize(
    ("name", "body", "status"),
    [
        ("../x.md", b"text", 422),
        ("x.exe", b"text", 422),
        ("x.md", b"", 422),
        ("x.md", b"\xff\xfe\x00", 422),
        ("x.pdf", b"not a pdf", 422),
        ("x.txt", b"a" * (5 * 1024 * 1024 + 1), 413),
    ],
)
def test_api_rejects_bad_uploads(index: Index, name: str, body: bytes, status: int) -> None:
    client = TestClient(create_app(index, ExtractiveProvider()))
    assert client.post("/documents", params={"name": name}, content=body).status_code == status


def test_api_errors(index: Index) -> None:
    client = TestClient(create_app(index, Scripted(fail=True)))
    assert client.post("/ask", json={"question": "Why?"}).status_code == 502
    assert client.post("/ask", json={"question": "   "}).status_code == 422
    assert client.post("/ask", json={"question": "x" * 501}).status_code == 422


def test_retrieval_does_not_regress(index: Index) -> None:
    scores = retrieval(load_questions(QUESTIONS), index, "hybrid")
    assert scores["hit@4"] == 1.0
    assert scores["mrr"] >= 0.85


def test_summary_counts() -> None:
    results = ["correct", "correct", "wrong", "missed", "refused", "invented"]
    summary = summarize([Outcome(r, "q", r, "a", [], 1.0) for r in results])
    assert summary["answered_correctly"] == 0.5
    assert summary["refused_correctly"] == 0.5
    assert summary["precision_when_answering"] == 0.5


def test_cli_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    common = ["--index", str(tmp_path / "i.db"), "--embedder", "hash"]
    assert main(["index", str(HANDBOOK), *common]) == 0
    offline = [*common, "--provider", "extractive"]
    assert main(["ask", "How much does colour printing cost?", *offline]) == 0
    assert f'fees.md, lines 18-20: "{COLOUR}"' in capsys.readouterr().out
    report = tmp_path / "r.json"
    assert main(["eval", str(QUESTIONS), *offline, "--report", str(report)]) == 0
    assert len(json.loads(report.read_text())["outcomes"]) == 44
    assert main(["eval", str(QUESTIONS), *offline, "--min-precision", "0.99"]) == 1


def test_cli_reports_a_missing_path(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    args = ["index", str(tmp_path / "no"), "--index", str(tmp_path / "i.db"), "--embedder", "hash"]
    assert main(args) == 2
    assert "does not exist" in capsys.readouterr().err
