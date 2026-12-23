from pathlib import Path

import pytest

from citewise.chunking import load
from citewise.embedding import HashEmbedder
from citewise.index import Index

HANDBOOK = Path(__file__).parent.parent / "examples" / "library-handbook"
QUESTIONS = Path(__file__).parent.parent / "evals" / "questions.jsonl"


@pytest.fixture
def index() -> Index:
    built = Index(":memory:", HashEmbedder())
    for path in sorted(HANDBOOK.glob("*.md")):
        built.replace(path.name, load(path))
    return built
