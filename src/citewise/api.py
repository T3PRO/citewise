"""HTTP API and the single-page UI."""

from __future__ import annotations

import tempfile
import threading
from pathlib import Path, PurePosixPath
from typing import Annotated

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .chunking import SUPPORTED, load
from .engine import ask
from .index import Index
from .providers import Provider, ProviderError
from .verify import Verdict

MAX_UPLOAD = 5 * 1024 * 1024
PAGE = Path(__file__).parent / "web" / "index.html"


class Ask(BaseModel):
    question: str = Field(min_length=1, max_length=500, pattern=r"\S")


class Sentence(BaseModel):
    text: str
    source: int
    quote: str
    reason: str


class Source(BaseModel):
    number: int
    document: str
    heading: str
    location: str
    text: str
    keyword_rank: int | None
    vector_rank: int | None


class Reply(BaseModel):
    text: str
    refused: bool
    sentences: list[Sentence]
    blocked: list[Sentence]
    sources: list[Source]
    seconds: float


class Document(BaseModel):
    name: str
    passages: int


def _sentence(verdict: Verdict) -> Sentence:
    claim = verdict.claim
    return Sentence(
        text=claim.text, source=claim.source, quote=verdict.quote, reason=verdict.reason
    )


def create_app(index: Index, provider: Provider, top: int = 4) -> FastAPI:
    app = FastAPI(title="citewise", description="Answers with a checked source for every sentence")
    lock = threading.Lock()

    @app.get("/", include_in_schema=False)
    def page() -> FileResponse:
        return FileResponse(PAGE)

    @app.get("/health")
    def health() -> dict[str, str | int]:
        with lock:
            return {
                "status": "ok",
                "provider": provider.name,
                "documents": len(index.documents()),
            }

    @app.get("/documents")
    def documents() -> list[Document]:
        with lock:
            return [Document(name=name, passages=count) for name, count in index.documents()]

    @app.post("/documents", status_code=201)
    async def upload(
        request: Request, name: Annotated[str, Query(min_length=1, max_length=120)]
    ) -> Document:
        """Send the file as the raw request body, with its name in the query string."""
        suffix = PurePosixPath(name).suffix.lower()
        if suffix not in SUPPORTED or "/" in name or "\\" in name:
            raise HTTPException(422, f"name must be a plain file name in {sorted(SUPPORTED)}")
        body = bytearray()
        async for part in request.stream():
            body += part
            if len(body) > MAX_UPLOAD:
                raise HTTPException(413, "the file is larger than 5 MB")
        with tempfile.NamedTemporaryFile(suffix=suffix) as file:
            file.write(body)
            file.flush()
            try:
                passages = load(Path(file.name), name)
            except Exception as error:
                raise HTTPException(422, "the file could not be read") from error
        if not passages:
            raise HTTPException(422, "the file contains no text")
        with lock:
            return Document(name=name, passages=index.replace(name, passages))

    @app.post("/ask")
    def answer(body: Ask) -> Reply:
        try:
            with lock:
                result = ask(body.question, index, provider, top)
        except ProviderError as error:
            raise HTTPException(502, str(error)) from error
        return Reply(
            text=result.text,
            refused=result.refused,
            sentences=[_sentence(v) for v in result.kept],
            blocked=[_sentence(v) for v in result.blocked],
            sources=[
                Source(
                    number=number,
                    document=hit.passage.document,
                    heading=hit.passage.heading,
                    location=hit.passage.location,
                    text=hit.passage.text,
                    keyword_rank=hit.keyword_rank,
                    vector_rank=hit.vector_rank,
                )
                for number, hit in enumerate(result.hits, start=1)
            ],
            seconds=round(result.seconds, 2),
        )

    return app
