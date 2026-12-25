"""Long-term memory: hybrid retrieval over SQLite.

* Dense: normalised embeddings kept in an in-memory float32 matrix; a query is
  one matrix-vector product (sub-millisecond for tens of thousands of chunks).
* Sparse: SQLite FTS5 with BM25 ranking catches exact names, numbers and rare
  words that embeddings blur.
* Fusion: Reciprocal Rank Fusion (RRF) merges both rankings.

Two kinds of items share one index: `memory` (facts the user asked to keep)
and `doc` (chunks of uploaded documents).
"""

import asyncio
import re
import sqlite3
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal

import numpy as np

from app.memory.embeddings import Embedder

Kind = Literal["memory", "doc"]
RRF_K = 60
CANDIDATES = 30


@dataclass
class Hit:
    id: int
    kind: str
    source: str
    text: str
    similarity: float  # cosine similarity of the dense match (0 if only BM25 matched)
    score: float  # fused RRF score
    lexical: bool = False  # also matched by BM25 keyword search

    def as_dict(self) -> dict:
        return {"id": self.id, "kind": self.kind, "source": self.source, "text": self.text,
                "similarity": round(self.similarity, 3)}  # fmt: skip


_SCHEMA = """
CREATE TABLE IF NOT EXISTS items (
    id INTEGER PRIMARY KEY,
    kind TEXT NOT NULL,
    source TEXT NOT NULL,
    text TEXT NOT NULL,
    created TEXT NOT NULL,
    embedding BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS items_kind_source ON items(kind, source);
CREATE VIRTUAL TABLE IF NOT EXISTS items_fts USING fts5(text, content='items', content_rowid='id');
CREATE TRIGGER IF NOT EXISTS items_ai AFTER INSERT ON items BEGIN
    INSERT INTO items_fts(rowid, text) VALUES (new.id, new.text);
END;
CREATE TRIGGER IF NOT EXISTS items_ad AFTER DELETE ON items BEGIN
    INSERT INTO items_fts(items_fts, rowid, text) VALUES ('delete', old.id, old.text);
END;
"""


class MemoryStore:
    def __init__(self, db_path: str | Path, embedder: Embedder):
        self.embedder = embedder
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(db_path), check_same_thread=False)
        self.db.executescript(_SCHEMA)
        self._lock = asyncio.Lock()
        self._load_index()

    # ------------------------------------------------------------------ index
    def _load_index(self) -> None:
        rows = self.db.execute("SELECT id, kind, embedding FROM items ORDER BY id").fetchall()
        dim = self.embedder.dim
        self._ids = np.array([r[0] for r in rows], dtype=np.int64)
        self._kinds = np.array([r[1] for r in rows], dtype=object)
        vecs = [np.frombuffer(r[2], dtype=np.float32) for r in rows]
        if vecs and any(v.shape[0] != dim for v in vecs):
            raise RuntimeError("Embedding dimension changed; delete the memory database to re-index.")
        self._vecs = np.stack(vecs) if vecs else np.zeros((0, dim), dtype=np.float32)

    def __len__(self) -> int:
        return len(self._ids)

    def close(self) -> None:
        self.db.close()

    # ------------------------------------------------------------------ writes
    async def add(self, texts: list[str], kind: Kind, source: str) -> list[int]:
        texts = [t.strip() for t in texts if t.strip()]
        if not texts:
            return []
        vecs = await asyncio.to_thread(self.embedder.embed, texts)
        now = datetime.now().isoformat(timespec="seconds")
        async with self._lock:
            ids = []
            with self.db:
                for text, vec in zip(texts, vecs, strict=True):
                    cur = self.db.execute(
                        "INSERT INTO items(kind, source, text, created, embedding) VALUES (?,?,?,?,?)",
                        (kind, source, text, now, vec.astype(np.float32).tobytes()),
                    )
                    ids.append(cur.lastrowid)
            self._ids = np.concatenate([self._ids, np.array(ids, dtype=np.int64)])
            self._kinds = np.concatenate([self._kinds, np.array([kind] * len(ids), dtype=object)])
            self._vecs = np.vstack([self._vecs, vecs.astype(np.float32)])
        return ids

    async def delete(
        self, *, item_id: int | None = None, kind: Kind | None = None, source: str | None = None
    ) -> int:
        async with self._lock:
            with self.db:
                if item_id is not None and kind is not None:
                    n = self.db.execute(
                        "DELETE FROM items WHERE id = ? AND kind = ?", (item_id, kind)
                    ).rowcount
                elif item_id is not None:
                    n = self.db.execute("DELETE FROM items WHERE id = ?", (item_id,)).rowcount
                elif kind is not None and source is not None:
                    n = self.db.execute(
                        "DELETE FROM items WHERE kind = ? AND source = ?", (kind, source)
                    ).rowcount
                else:
                    raise ValueError("give item_id, or kind and source")
            self._load_index()
        return n

    # ------------------------------------------------------------------ reads
    def list_memories(self) -> list[dict]:
        rows = self.db.execute(
            "SELECT id, text, created FROM items WHERE kind = 'memory' ORDER BY id DESC"
        ).fetchall()
        return [{"id": r[0], "text": r[1], "created": r[2]} for r in rows]

    def list_documents(self) -> list[dict]:
        rows = self.db.execute(
            "SELECT source, COUNT(*), MIN(created) FROM items "
            "WHERE kind = 'doc' GROUP BY source ORDER BY 3 DESC"
        ).fetchall()
        return [{"name": r[0], "chunks": r[1], "created": r[2]} for r in rows]

    async def search(self, query: str, k: int = 5, kind: Kind | None = None) -> list[Hit]:
        if not len(self) or not query.strip():
            return []
        q = await asyncio.to_thread(self.embedder.embed_query, query)
        return self._search(query, q, k, kind)

    def _search(self, query: str, q: np.ndarray, k: int, kind: Kind | None) -> list[Hit]:
        # Dense ranking
        sims = self._vecs @ q
        if kind is not None:
            sims = np.where(self._kinds == kind, sims, -np.inf)
        top = np.argsort(-sims)[:CANDIDATES]
        dense = [(int(self._ids[i]), float(sims[i])) for i in top if np.isfinite(sims[i])]
        sim_by_id = dict(dense)

        # Sparse (BM25) ranking
        sparse: list[int] = []
        fts_query = _fts_query(query)
        if fts_query:
            sql = "SELECT rowid FROM items_fts WHERE items_fts MATCH ? ORDER BY bm25(items_fts) LIMIT ?"
            try:
                rows = self.db.execute(sql, (fts_query, CANDIDATES * 2)).fetchall()
            except sqlite3.OperationalError:
                rows = []
            sparse = [r[0] for r in rows]

        sparse_set = set(sparse)

        # Reciprocal Rank Fusion
        fused: dict[int, float] = {}
        for rank, (item_id, _) in enumerate(dense):
            fused[item_id] = fused.get(item_id, 0.0) + 1 / (RRF_K + rank + 1)
        for rank, item_id in enumerate(sparse):
            fused[item_id] = fused.get(item_id, 0.0) + 1 / (RRF_K + rank + 1)
        best = sorted(fused.items(), key=lambda x: -x[1])

        hits: list[Hit] = []
        for item_id, score in best:
            row = self.db.execute("SELECT kind, source, text FROM items WHERE id = ?", (item_id,)).fetchone()
            if row is None or (kind is not None and row[0] != kind):
                continue
            sim = sim_by_id.get(item_id)
            if sim is None:  # BM25-only candidate: score its similarity directly
                sim = float(self._vecs[np.searchsorted(self._ids, item_id)] @ q)
            hits.append(Hit(item_id, row[0], row[1], row[2], sim, score, item_id in sparse_set))
            if len(hits) == k:
                break
        return hits


_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "what", "who", "when", "where", "how", "do", "does", "did",
    "i", "my", "me", "you", "your", "of", "to", "in", "on", "for", "and", "or", "it", "about", "tell",
}  # fmt: skip


def _fts_query(text: str) -> str:
    """Turn free text into a safe FTS5 OR-query of quoted terms."""
    terms = [t for t in re.findall(r"\w+", text.lower()) if t not in _STOPWORDS and len(t) > 1]
    return " OR ".join(f'"{t}"' for t in terms[:16])
