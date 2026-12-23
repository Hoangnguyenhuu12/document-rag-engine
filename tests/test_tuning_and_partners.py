"""Per-question tuning, chunk sizes, and searching a partner store together with one's own."""

import json
from unittest.mock import MagicMock

import httpx
import pytest

from src.chunking.chunker import StructureAwareChunker
from src.embeddings.embedding_provider import BaseEmbeddingProvider
from src.generation.llm_provider import OllamaLLMProvider
from src.pipeline.rag_pipeline import DocumentRAGPipeline
from src.retrieval.retriever import HybridRetriever
from src.retrieval.vector_store import VectorStoreManager
from src.schemas.rag_contracts import IngestedDocument, IngestedPage, RAGQueryRequest

WORDS = ["leave", "rent", "cat", "tax"]


class WordEmbedding(BaseEmbeddingProvider):
    """Counts a few words, so that what is close to what is known."""
    model_name = "words"
    dimension = len(WORDS) + 1

    def embed_query(self, text):
        return [float(text.lower().count(w)) for w in WORDS] + [0.1]

    def embed_documents(self, texts):
        return [self.embed_query(t) for t in texts]


def doc(name, *pages):
    return IngestedDocument(
        doc_id="x", file_name=name, total_pages=len(pages),
        pages=[IngestedPage(page_number=i, text=t) for i, t in enumerate(pages, 1)],
    )


@pytest.fixture
def stores(tmp_path):
    def make(name):
        emb, store = WordEmbedding(), VectorStoreManager(str(tmp_path / name), "t")
        return DocumentRAGPipeline(emb, MagicMock(), store, HybridRetriever(store, emb))
    own, shared = make("own"), make("shared")
    own.index_document(doc("house.pdf", "The rent is due on the first day."))
    shared.index_document(doc("work.pdf", "Annual leave is twelve days."))
    own.retriever.partners = [shared.retriever]
    return own, shared


def test_partner_store_is_searched_and_marked(stores):
    own, shared = stores
    best = own.retriever.retrieve("How much annual leave?")[0]
    assert (best.doc_name, best.partner) == ("work.pdf", True)
    best = own.retriever.retrieve("When is the rent due?")[0]
    assert (best.doc_name, best.partner) == ("house.pdf", False)
    assert {c.doc_name for c in shared.retriever.retrieve("rent leave")} == {"work.pdf"}


def test_a_chosen_document_never_comes_from_a_partner(stores):
    own, _ = stores
    assert own.retriever.retrieve("annual leave", filter_doc_name="work.pdf") == []


def test_copied_document_keeps_its_vectors_and_counts_once(stores):
    own, shared = stores
    dim = own.embedding_provider.dimension
    assert own.vector_store.copy_document("house.pdf", dim, shared.vector_store) == 1
    assert [c.doc_name for c in own.retriever.retrieve("rent due")].count("house.pdf") == 1
    own.delete_document("house.pdf")
    best = own.retriever.retrieve("rent due")[0]
    assert (best.doc_name, best.partner) == ("house.pdf", True)


def test_share_of_meaning_changes_the_order(tmp_path):
    emb, store = WordEmbedding(), VectorStoreManager(str(tmp_path), "t")
    p = DocumentRAGPipeline(emb, MagicMock(), store, HybridRetriever(store, emb))
    p.index_document(doc("meaning.pdf", "cat cat cat cat"))
    p.index_document(doc("keyword.pdf", "tax tax zebra zebra zebra"))
    p.index_document(doc("other.pdf", "nothing here"))
    first = lambda share: p.retriever.retrieve("cat zebra zebra", semantic_share=share)[0].doc_name
    assert (first(1.0), first(0.0)) == ("meaning.pdf", "keyword.pdf")


def test_new_chunk_size_replaces_the_old_chunks(tmp_path):
    emb, store = WordEmbedding(), VectorStoreManager(str(tmp_path), "t")
    p = DocumentRAGPipeline(emb, MagicMock(), store, HybridRetriever(store, emb), StructureAwareChunker(1200, 400))
    text = "\n\n".join(f"Paragraph {i} about rent and tax. " * 8 for i in range(12))
    before = p.index_document(doc("a.pdf", text))
    p.chunker = StructureAwareChunker(400, 200)
    after = p.index_document(doc("a.pdf", text))
    assert after > before and p.list_documents() == [{"file_name": "a.pdf", "chunk_count": after}]


def test_tuning_reaches_the_model(monkeypatch):
    sent = []

    def answer(request):
        sent.append(json.loads(request.content)["options"])
        return httpx.Response(200, json={"message": {"content": "ok"}})

    real = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda **kw: real(transport=httpx.MockTransport(answer), **kw))
    retriever = MagicMock()
    retriever.retrieve.return_value = []
    p = DocumentRAGPipeline(MagicMock(), OllamaLLMProvider(num_ctx=4096, temperature=0.1), MagicMock(), retriever)
    p.query(RAGQueryRequest(query="?"))
    tuned = RAGQueryRequest(query="?", temperature=0.7, top_p=0.5, max_tokens=300, coarse_k=30, semantic_share=0.4)
    list(p.stream_query(tuned))
    assert sent[0] == {"temperature": 0.1, "num_ctx": 4096}
    assert sent[1] == {"temperature": 0.7, "num_ctx": 4096, "top_p": 0.5, "num_predict": 300}
    assert retriever.retrieve.call_args.kwargs["coarse_k"] == 30
    assert retriever.retrieve.call_args.kwargs["semantic_share"] == 0.4
