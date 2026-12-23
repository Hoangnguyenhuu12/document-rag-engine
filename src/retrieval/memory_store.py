"""
A vector store that lives in memory only, for documents that may not be written to disk in the clear.
A document can be taken out as bytes, for the application to encrypt, and put back later.
Search compares with every vector: exact, and fast enough for the documents of one person.
"""

import json
import struct
import threading
import zlib
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Union

import numpy as np

from ..embeddings.embedding_provider import BaseEmbeddingProvider
from ..schemas.rag_contracts import DocumentChunk
from .vector_store import chunk_metadata, sections_of


@dataclass(frozen=True)
class _Stored:
    ids: List[str]
    texts: List[str]
    metas: List[Dict[str, Any]]
    vectors: np.ndarray  # one row per chunk, of length 1


def _unit(vectors: Any, dimension: int) -> np.ndarray:
    rows = np.asarray(vectors, dtype=np.float32).reshape(-1, dimension)
    lengths = np.linalg.norm(rows, axis=1, keepdims=True)
    return rows / np.where(lengths == 0, 1, lengths)


class MemoryVectorStore:
    """Has the methods of VectorStoreManager that the pipeline and the retriever use."""

    def __init__(self, collection_name: str = "rag_knowledge_base"):
        self.collection_name = collection_name  # also says which embedding model the vectors are of
        self._documents: Dict[str, _Stored] = {}  # replaced as a whole, so readers need no lock
        self._change = threading.Lock()

    def _put(self, file_name: str, stored: Optional[_Stored]) -> None:
        with self._change:
            documents = {k: v for k, v in self._documents.items() if k != file_name}
            if stored is not None:
                documents[file_name] = stored
            self._documents = documents

    # ------------------------------------------------------ in and out as bytes
    def export_document(self, file_name: str) -> bytes:
        stored = self._documents[file_name]
        head = zlib.compress(json.dumps({
            "collection": self.collection_name, "dimension": stored.vectors.shape[1],
            "ids": stored.ids, "texts": stored.texts, "metas": stored.metas,
        }, ensure_ascii=False).encode("utf-8"), 1)
        return struct.pack("<Q", len(head)) + head + stored.vectors.astype("<f4").tobytes()

    def import_document(self, file_name: str, data: bytes) -> bool:
        """False if the vectors are of another embedding model: they could not be compared."""
        length, = struct.unpack_from("<Q", data)
        head = json.loads(zlib.decompress(data[8:8 + length]))
        if head["collection"] != self.collection_name:
            return False
        # Chunks of one block repeat its text: keep it once
        seen: Dict[str, str] = {}
        for meta in head["metas"]:
            meta["parent_text"] = seen.setdefault(meta["parent_text"], meta["parent_text"])
        vectors = np.frombuffer(data, dtype="<f4", offset=8 + length).reshape(-1, head["dimension"]).copy()
        self._put(file_name, _Stored(head["ids"], head["texts"], head["metas"], vectors))
        return True

    # --------------------------------------------- as in VectorStoreManager
    def list_indexed_documents(self, embedding_dim: int) -> List[Dict[str, Any]]:
        return [{"file_name": name, "chunk_count": len(d.ids)} for name, d in self._documents.items()]

    def get_document_sections(self, file_name: str, embedding_dim: int) -> List[Dict[str, Any]]:
        d = self._documents.get(file_name)
        return sections_of(d.ids, d.texts, d.metas) if d else []

    def delete_other_versions(self, file_name: str, doc_id: str, embedding_dim: int) -> None:
        """Nothing to do: a new version takes the place of the old one in a single step."""

    def delete_document(self, file_name: str, embedding_dim: int) -> bool:
        self._put(file_name, None)
        return True

    def clear_all_documents(self, embedding_dim: int) -> bool:
        with self._change:
            self._documents = {}
        return True

    def add_chunks(
        self,
        chunks: List[DocumentChunk],
        embedding_provider: BaseEmbeddingProvider,
        batch_size: int = 50,
        on_progress: Optional[Callable[[float], None]] = None
    ) -> None:
        if not chunks:
            return
        parts = []
        for i in range(0, len(chunks), batch_size):
            batch = [c.text for c in chunks[i:i + batch_size]]
            parts.append(_unit(embedding_provider.embed_documents(batch), embedding_provider.dimension))
            if on_progress:
                on_progress(min((i + batch_size) / len(chunks), 1.0))
        self._put(chunks[0].file_name, _Stored(
            [c.chunk_id for c in chunks], [c.text for c in chunks], [chunk_metadata(c) for c in chunks], np.vstack(parts)
        ))

    def get_all_chunk_ids(self, embedding_dim: int) -> Set[str]:
        return {i for d in self._documents.values() for i in d.ids}

    def get_corpus(self, embedding_dim: int) -> Tuple[List[str], List[str], List[Dict[str, Any]]]:
        documents = list(self._documents.values())
        return (
            [i for d in documents for i in d.ids], [t for d in documents for t in d.texts], [m for d in documents for m in d.metas]
        )

    @staticmethod
    def _candidate(d: _Stored, i: int, cosine: float) -> Dict[str, Any]:
        return {
            "chunk_id": d.ids[i], "text": d.texts[i], "metadata": d.metas[i],
            "distance": 1.0 - cosine, "vector_score": max(0.0, cosine),
        }

    def get_scored_chunks(self, chunk_ids: List[str], query_embedding: List[float], embedding_dim: int) -> List[Dict[str, Any]]:
        wanted, query = set(chunk_ids), _unit(query_embedding, embedding_dim)[0]
        return [
            self._candidate(d, i, float(d.vectors[i] @ query))
            for d in (self._documents.values() if wanted else ()) for i, cid in enumerate(d.ids) if cid in wanted
        ]

    def query_similar(
        self,
        query: str,
        embedding_provider: BaseEmbeddingProvider,
        top_k: int = 12,
        doc_name_filter: Union[str, List[str], None] = None,
        query_embedding: Optional[List[float]] = None
    ) -> List[Dict[str, Any]]:
        found = query_embedding if query_embedding is not None else embedding_provider.embed_query(query)
        vector = _unit(found, embedding_provider.dimension)[0]
        names = {doc_name_filter} if isinstance(doc_name_filter, str) else set(doc_name_filter or ())
        hits = []
        for name, d in self._documents.items():
            if names and name not in names:
                continue
            scores = d.vectors @ vector
            best = np.argpartition(-scores, top_k)[:top_k] if len(scores) > top_k else range(len(scores))
            hits += [(float(scores[i]), d, int(i)) for i in best]
        hits.sort(key=lambda hit: hit[0], reverse=True)
        return [self._candidate(d, i, score) for score, d, i in hits[:top_k]]
