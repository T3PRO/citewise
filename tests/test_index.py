from pathlib import Path

import pytest

from citewise.chunking import Passage
from citewise.embedding import HashEmbedder
from citewise.index import Index


def test_finds_the_right_section(index: Index) -> None:
    best = index.search("How much does colour printing cost?")[0]
    assert best.passage.heading == "Fees and charges > Printing"
    assert best.keyword_rank == 1


def test_replacing_a_document_removes_the_old_text() -> None:
    index = Index(":memory:", HashEmbedder())
    index.replace("a.md", [Passage("a.md", "Old", "The gate code is 1111.", "lines 1-1")])
    index.replace("a.md", [Passage("a.md", "New", "The gate code is 2222.", "lines 1-1")])
    assert [hit.passage.text for hit in index.search("gate code")] == ["The gate code is 2222."]
    assert index.documents() == [("a.md", 1)]


def test_index_survives_a_restart(tmp_path: Path) -> None:
    path = tmp_path / "i.db"
    Index(path, HashEmbedder()).replace("a.md", [Passage("a.md", "H", "Blue door.", "lines 1-1")])
    assert Index(path, HashEmbedder()).search("door")[0].passage.text == "Blue door."


def test_opening_with_another_embedder_is_refused(tmp_path: Path) -> None:
    Index(tmp_path / "i.db", HashEmbedder(512))
    with pytest.raises(ValueError, match="rebuild"):
        Index(tmp_path / "i.db", HashEmbedder(256))


@pytest.mark.parametrize("question", ['" OR 1=1 --', "NEAR(a b)", "col:x*", "???", "the of and"])
def test_search_syntax_in_a_question_is_harmless(index: Index, question: str) -> None:
    index.search(question)


def test_empty_index_returns_nothing() -> None:
    assert Index(":memory:", HashEmbedder()).search("anything") == []
