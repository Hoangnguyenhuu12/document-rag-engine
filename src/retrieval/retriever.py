"""
Hybrid Retriever: dense vector search and Okapi BM25 search each scan the whole
knowledge base, their results are fused, then expanded to parent context.
"""

import math
import re
import unicodedata
from dataclasses import dataclass
from typing import List, Dict, Any, Optional, Sequence, Set, Tuple

from ..schemas.rag_contracts import Citation
from ..embeddings.embedding_provider import BaseEmbeddingProvider
from .vector_store import VectorStoreManager


class BM25Index:
    """Prebuilt Okapi BM25 index, so a query only visits chunks that share a term with it."""

    def __init__(
        self,
        corpus_texts: List[str],
        metadata_list: Optional[List[Dict[str, Any]]] = None,
        k1: float = 1.5,
        b: float = 0.75
    ):
        self.k1 = k1
        self.b = b
        self.size = len(corpus_texts)
        self._postings: Dict[str, Dict[int, int]] = {}
        self._location_postings: Dict[str, Set[int]] = {}
        self._doc_lens: List[int] = []

        for i, text in enumerate(corpus_texts):
            tokens = OkapiBM25Scorer.tokenize(text)
            self._doc_lens.append(len(tokens))
            for token in tokens:
                posting = self._postings.setdefault(token, {})
                posting[i] = posting.get(i, 0) + 1
            if metadata_list and i < len(metadata_list):
                meta = metadata_list[i]
                loc_text = f"{meta.get('location_label') or ''} {meta.get('struct_path') or ''}"
                for token in set(OkapiBM25Scorer.tokenize(loc_text)):
                    self._location_postings.setdefault(token, set()).add(i)

        self._avgdl = (sum(self._doc_lens) / self.size if self.size else 0.0) or 1.0

    def score(self, query: str) -> Dict[int, float]:
        """Return raw BM25 scores keyed by corpus position; non-matching chunks are omitted."""
        scores: Dict[int, float] = {}
        q_tokens = OkapiBM25Scorer.tokenize(query)
        for qt in q_tokens:
            posting = self._postings.get(qt)
            if not posting:
                continue
            # Robertson-Spärck Jones IDF
            idf = math.log((self.size - len(posting) + 0.5) / (len(posting) + 0.5) + 1.0)
            for i, tf in posting.items():
                norm = self.k1 * (1.0 - self.b + self.b * (self._doc_lens[i] / self._avgdl))
                scores[i] = scores.get(i, 0.0) + idf * tf * (self.k1 + 1.0) / (tf + norm)

        # Structural bonus for exact matches in location_label or struct_path
        for qt in set(q_tokens):
            for i in self._location_postings.get(qt, ()):
                scores[i] = scores.get(i, 0.0) + 0.3
        return scores


class OkapiBM25Scorer:
    """
    Standard Okapi BM25 Scorer.
    Computes inverse document frequency (IDF), term saturation (k1),
    and document length normalization (b).
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b

    @staticmethod
    def tokenize(text: str) -> List[str]:
        """Unicode-aware tokenization supporting Vietnamese and English."""
        # NFC keeps Vietnamese letters whole: decomposed accents are not \w and would split words
        text = unicodedata.normalize("NFC", text)
        return [w.lower() for w in re.findall(r'\b\w+\b', text, re.UNICODE) if w.strip()]

    def score_corpus(
        self,
        query: str,
        corpus_texts: List[str],
        metadata_list: Optional[List[Dict[str, Any]]] = None
    ) -> List[float]:
        """Compute normalized [0.0, 1.0] Okapi BM25 scores for candidate documents."""
        index = BM25Index(corpus_texts, metadata_list, k1=self.k1, b=self.b)
        scores = index.score(query)
        raw_scores = [scores.get(i, 0.0) for i in range(len(corpus_texts))]

        # Min-max normalization into [0.0, 1.0]
        max_s = max(raw_scores, default=0.0)
        min_s = min(raw_scores, default=0.0)

        if max_s <= 0.0:
            return [0.0] * len(raw_scores)

        if max_s == min_s:
            return [1.0] * len(raw_scores)

        return [round((s - min_s) / (max_s - min_s), 4) for s in raw_scores]


# Rank constant of Reciprocal Rank Fusion
RRF_K = 60


@dataclass(frozen=True)
class PartnerDocument:
    """One document of another store that is searched along with one's own; nothing else of that store is."""
    key: str
    file_name: str
    retriever: "HybridRetriever"


class HybridRetriever:
    """Combines vector semantic search with Okapi BM25 and RRF fusion."""

    def __init__(
        self,
        vector_store: VectorStoreManager,
        embedding_provider: BaseEmbeddingProvider,
        coarse_k: int = 12,
        top_k: int = 4,
        semantic_weight: float = 0.5,
        lexical_weight: float = 0.3,
        rrf_weight: float = 0.2,
        bm25_k1: float = 1.5,
        bm25_b: float = 0.75
    ):
        self.vector_store = vector_store
        self.embedding_provider = embedding_provider
        self.coarse_k = coarse_k
        self.top_k = top_k
        self.semantic_weight = semantic_weight
        self.lexical_weight = lexical_weight
        self.rrf_weight = rrf_weight
        self.bm25_scorer = OkapiBM25Scorer(k1=bm25_k1, b=bm25_b)
        # (chunk ids, file name per chunk, BM25 index) of the last seen knowledge base
        self._lexical_cache: Optional[Tuple[List[str], List[str], BM25Index]] = None

    def _lexical_search(self, query: str, dim: int, file_names: Optional[Set[str]]) -> Dict[str, float]:
        """BM25 scores of all matching chunks in the knowledge base, best first."""
        # Compare ids on every query: another session may have added or deleted documents
        cache = self._lexical_cache
        if cache is None or set(cache[0]) != self.vector_store.get_all_chunk_ids(dim):
            ids, texts, metas = self.vector_store.get_corpus(dim)
            index = BM25Index(texts, metas, k1=self.bm25_scorer.k1, b=self.bm25_scorer.b)
            cache = (ids, [m.get("file_name", "") for m in metas], index)
            self._lexical_cache = cache

        ids, names, index = cache
        hits = [
            (ids[i], score) for i, score in index.score(query).items()
            if not file_names or names[i] in file_names
        ]
        hits.sort(key=lambda hit: hit[1], reverse=True)
        return dict(hits)

    def _calculate_lexical_score(self, query: str, text: str, location_label: str = "") -> float:
        """Single-document lexical score backward compatibility helper."""
        scores = self.bm25_scorer.score_corpus(
            query=query,
            corpus_texts=[text],
            metadata_list=[{"location_label": location_label}]
        )
        return scores[0] if scores else 0.0

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        filter_doc_name: Optional[str] = None,
        coarse_k: Optional[int] = None,
        semantic_share: Optional[float] = None,
        partners: Sequence[PartnerDocument] = ()
    ) -> List[Citation]:
        """
        Search by meaning and by keyword, fuse both, and return expanded parent Citations.
        Partner documents are searched too, unless one document is chosen: a name belongs to one store.
        """
        k = top_k or self.top_k
        coarse_limit = max(k * 3, coarse_k or self.coarse_k)
        semantic_weight, lexical_weight = self.semantic_weight, self.lexical_weight
        if semantic_share is not None:
            both = semantic_weight + lexical_weight
            semantic_weight, lexical_weight = both * semantic_share, both * (1 - semantic_share)
        dim = self.embedding_provider.dimension

        # 1. Independent candidate lists from the whole knowledge base
        query_embedding = self.embedding_provider.embed_query(query)
        vector_hits: List[Dict[str, Any]] = []
        lexical_scores: Dict[str, float] = {}
        # Each store with the names to look at; None means all of them
        stores: List[Tuple[HybridRetriever, Optional[Set[str]]]] = [(self, {filter_doc_name} if filter_doc_name else None)]
        keys: Dict[Tuple[HybridRetriever, str], str] = {}
        if not filter_doc_name:
            for p in partners:
                keys[(p.retriever, p.file_name)] = p.key
            for store in dict.fromkeys(p.retriever for p in partners):
                stores.append((store, {name for (r, name) in keys if r is store}))
        owners: Dict[str, HybridRetriever] = {}
        for store, names in stores:
            for cand in store.vector_store.query_similar(
                query=query,
                embedding_provider=self.embedding_provider,
                top_k=coarse_limit,
                doc_name_filter=sorted(names) if names else None,
                query_embedding=query_embedding
            ):
                # The same file in two stores has the same chunk ids: it counts once
                if owners.setdefault(cand["chunk_id"], store) is store:
                    vector_hits.append(cand)
            for cid, score in store._lexical_search(query, dim, names).items():
                if owners.setdefault(cid, store) is store:
                    lexical_scores[cid] = score
        if len(stores) > 1:
            vector_hits = sorted(vector_hits, key=lambda c: c["vector_score"], reverse=True)[:coarse_limit]
            lexical_scores = dict(sorted(lexical_scores.items(), key=lambda hit: hit[1], reverse=True))
        lexical_ids = list(lexical_scores)[:coarse_limit]

        # Keyword hits missed by vector search still need their real vector score
        candidates = {cand["chunk_id"]: cand for cand in vector_hits}
        missing = [cid for cid in lexical_ids if cid not in candidates]
        for store, _ in stores:
            own = [cid for cid in missing if owners[cid] is store]
            for cand in store.vector_store.get_scored_chunks(own, query_embedding, dim):
                candidates[cand["chunk_id"]] = cand

        if not candidates:
            return []

        # 2. Fuse semantic score, BM25 score and Reciprocal Rank Fusion, each within [0, 1]
        vector_rank = {cand["chunk_id"]: r for r, cand in enumerate(vector_hits, start=1)}
        lexical_rank = {cid: r for r, cid in enumerate(lexical_ids, start=1)}
        best_lexical = max(lexical_scores.values(), default=0.0)
        best_rrf = 2.0 / (RRF_K + 1)

        scored_candidates = []
        for cid, cand in candidates.items():
            l_score = lexical_scores.get(cid, 0.0) / best_lexical if best_lexical else 0.0
            rrf_score = sum(
                1.0 / (RRF_K + ranks[cid]) for ranks in (vector_rank, lexical_rank) if cid in ranks
            ) / best_rrf
            combined_score = (
                semantic_weight * cand["vector_score"] +
                lexical_weight * l_score +
                self.rrf_weight * rrf_score
            )
            scored_candidates.append({
                **cand,
                "combined_score": combined_score,
                "bm25_score": l_score
            })

        # Sort by combined score descending
        scored_candidates.sort(key=lambda x: x["combined_score"], reverse=True)

        # 3. Context expansion & deduplication by parent_id
        seen_parents = set()
        citations: List[Citation] = []

        for cand in scored_candidates:
            meta = cand["metadata"]
            parent_id = meta.get("parent_id")
            parent_text = meta.get("parent_text") or cand["text"]

            # Avoid duplicating the same parent block
            dedup_key = parent_id if parent_id else cand["chunk_id"]
            if dedup_key in seen_parents:
                continue
            seen_parents.add(dedup_key)

            citations.append(
                Citation(
                    doc_name=meta.get("file_name", "document"),
                    page_number=meta.get("page_number", 1),
                    location_label=meta.get("location_label", "Trang 1"),
                    struct_path=meta.get("struct_path"),
                    text_snippet=parent_text,
                    partner=keys.get((owners[cand["chunk_id"]], meta.get("file_name"))),
                    score=round(cand["combined_score"], 4),
                    distance=round(cand["distance"], 4)
                )
            )

            if len(citations) >= k:
                break

        return citations
