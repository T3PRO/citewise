"""One SQLite file that holds passages, a BM25 index and the vectors."""

from __future__ import annotations

import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from .chunking import Passage
from .embedding import Embedder, Vectors
from .text import STOPWORDS, words

Mode = Literal["hybrid", "keyword", "vector"]
RRF_K = 60

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS passage (
    id INTEGER PRIMARY KEY,
    document TEXT NOT NULL,
    heading TEXT NOT NULL,
    text TEXT NOT NULL,
    location TEXT NOT NULL,
    vector BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS passage_document ON passage (document);
CREATE VIRTUAL TABLE IF NOT EXISTS passage_fts USING fts5 (heading, text, tokenize = 'porter');
"""


@dataclass(frozen=True)
class Hit:
    passage: Passage
    score: float
    keyword_rank: int | None
    vector_rank: int | None


class Index:
    def __init__(self, path: Path | str, embedder: Embedder) -> None:
        self.embedder = embedder
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.executescript(SCHEMA)
        row = self.db.execute("SELECT value FROM meta WHERE key = 'embedder'").fetchone()
        if row and row[0] != embedder.name:
            raise ValueError(
                f"this index was built with {row[0]!r}, not {embedder.name!r}: rebuild it"
            )
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO meta VALUES ('embedder', ?)", (embedder.name,))
        self._load_vectors()

    def _load_vectors(self) -> None:
        rows = self.db.execute("SELECT id, vector FROM passage ORDER BY id").fetchall()
        self._ids = [row[0] for row in rows]
        self._matrix: Vectors = (
            np.stack([np.frombuffer(row[1], dtype=np.float32) for row in rows])
            if rows
            else np.zeros((0, 0), dtype=np.float32)
        )

    def replace(self, document: str, passages: Sequence[Passage]) -> int:
        """Store a document. Any earlier version of it is removed in the same transaction."""
        vectors = self.embedder.documents([f"{p.heading}\n{p.text}" for p in passages])
        with self.db:
            self._delete(document)
            for passage, vector in zip(passages, vectors, strict=True):
                row = self.db.execute(
                    "INSERT INTO passage (document, heading, text, location, vector)"
                    " VALUES (?, ?, ?, ?, ?)",
                    (document, passage.heading, passage.text, passage.location, vector.tobytes()),
                )
                self.db.execute(
                    "INSERT INTO passage_fts (rowid, heading, text) VALUES (?, ?, ?)",
                    (row.lastrowid, passage.heading, passage.text),
                )
        self._load_vectors()
        return len(passages)

    def _delete(self, document: str) -> None:
        self.db.execute(
            "DELETE FROM passage_fts WHERE rowid IN (SELECT id FROM passage WHERE document = ?)",
            (document,),
        )
        self.db.execute("DELETE FROM passage WHERE document = ?", (document,))

    def documents(self) -> list[tuple[str, int]]:
        return self.db.execute(
            "SELECT document, count(*) FROM passage GROUP BY document ORDER BY document"
        ).fetchall()

    def search(self, question: str, limit: int = 4, mode: Mode = "hybrid") -> list[Hit]:
        """Fuse the two rankings with reciprocal rank fusion, which needs no score scaling."""
        depth = max(limit * 5, 20)
        keyword = self._keyword(question, depth) if mode != "vector" else {}
        vector = self._vector(question, depth) if mode != "keyword" else {}
        fused = {
            key: sum(1 / (RRF_K + ranks[key]) for ranks in (keyword, vector) if key in ranks)
            for key in keyword.keys() | vector.keys()
        }
        best = sorted(fused, key=lambda key: (-fused[key], key))[:limit]
        return [
            Hit(self._passage(key), fused[key], keyword.get(key), vector.get(key)) for key in best
        ]

    def _keyword(self, question: str, depth: int) -> dict[int, int]:
        terms = [w for w in dict.fromkeys(words(question)) if w not in STOPWORDS]
        if not terms:
            return {}
        query = " OR ".join('"' + term.replace('"', "") + '"' for term in terms)
        rows = self.db.execute(
            "SELECT rowid FROM passage_fts WHERE passage_fts MATCH ?"
            " ORDER BY bm25(passage_fts, 2.0, 1.0), rowid LIMIT ?",
            (query, depth),
        )
        return {row[0]: rank for rank, row in enumerate(rows, start=1)}

    def _vector(self, question: str, depth: int) -> dict[int, int]:
        if not self._ids:
            return {}
        scores = self._matrix @ self.embedder.query(question)
        order = np.argsort(-scores, kind="stable")[:depth]
        return {self._ids[int(i)]: rank for rank, i in enumerate(order, start=1)}

    def _passage(self, key: int) -> Passage:
        row = self.db.execute(
            "SELECT document, heading, text, location FROM passage WHERE id = ?", (key,)
        ).fetchone()
        return Passage(*row)
