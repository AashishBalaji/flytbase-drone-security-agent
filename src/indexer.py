"""
Frame index: Chroma-backed semantic search over captions.

Locked decision (ADR-005): text embeddings over captions via
sentence-transformers, not full CLIP image embeddings. Captions already
carry the structured meaning ("blue truck at main_gate, 12:00"); indexing
text is simpler to stand up with zero extra infra and is what the
assignment's own sample output asks for ("show all truck events" --
a text query against logged descriptions). The scaling note in the README
names CLIP-based image embeddings as the natural next step if raw-frame
similarity search (not just caption search) is ever needed.
"""
from __future__ import annotations

import time
from pathlib import Path

import chromadb

from src.models import LogEntry, QueryResult

CHROMA_PATH = Path(__file__).resolve().parent.parent / "data" / "chroma"


class FrameIndex:
    def __init__(self, path: Path = CHROMA_PATH, reset: bool = False) -> None:
        path.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(path))
        if reset:
            try:
                self.client.delete_collection("frames")
            except Exception:
                pass
        self.collection = self.client.get_or_create_collection("frames")

    def add(self, entry: LogEntry) -> None:
        self.collection.upsert(
            ids=[entry.frame_id],
            documents=[entry.caption],
            metadatas=[{
                "zone": entry.zone,
                "object_type": entry.object_type,
                "timestamp": entry.timestamp.isoformat(),
                "is_alert": entry.is_alert,
            }],
        )

    def query(self, text: str, n_results: int = 5) -> QueryResult:
        t0 = time.perf_counter()
        res = self.collection.query(query_texts=[text], n_results=n_results)
        latency_ms = (time.perf_counter() - t0) * 1000

        matches: list[LogEntry] = []
        if res["ids"] and res["ids"][0]:
            for i, doc_id in enumerate(res["ids"][0]):
                meta = res["metadatas"][0][i]
                matches.append(LogEntry(
                    frame_id=doc_id,
                    timestamp=meta["timestamp"],
                    zone=meta["zone"],
                    object_type=meta["object_type"],
                    caption=res["documents"][0][i],
                    confidence=1.0,
                    is_alert=bool(meta["is_alert"]),
                ))
        return QueryResult(query=text, matches=matches, latency_ms=round(latency_ms, 2))
