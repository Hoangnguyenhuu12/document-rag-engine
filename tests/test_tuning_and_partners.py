"""Per-question tuning, chunk sizes, and searching a partner store together with one's own."""

import json
from unittest.mock import MagicMock

import httpx
import pytest

from src.chunking.chunker import StructureAwareChunker
from src.embeddings.embedding_provider import BaseEmbeddingProvider
from src.generation.llm_provider import OllamaLLMProvider
from src.ingestion.document_loader import RAGDocumentLoader
from src.pipeline.rag_pipeline import DocumentRAGPipeline, DocumentTooLong
from src.retrieval.retriever import HybridRetriever, PartnerDocument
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
    shared.index_document(doc("secret.pdf", "The secret annual leave tax cat."))
    return own, shared


def test_only_the_partner_document_is_searched(stores):
    own, shared = stores
    partners = [PartnerDocument("k1", "work.pdf", shared.retriever)]
    found = own.retriever.retrieve("How much annual leave, secret cat tax?", top_k=10, coarse_k=50, partners=partners)
    assert {(c.doc_name, c.partner) for c in found} == {("work.pdf", "k1"), ("house.pdf", None)}
    assert own.retriever.retrieve("annual leave", partners=partners)[0].doc_name == "work.pdf"
    assert {c.doc_name for c in own.retriever.retrieve("annual leave")} == {"house.pdf"}


def test_a_chosen_document_never_comes_from_a_partner(stores):
    own, shared = stores
    partners = [PartnerDocument("k1", "work.pdf", shared.retriever)]
    assert own.retriever.retrieve("annual leave", filter_doc_name="work.pdf", partners=partners) == []


def test_the_same_file_in_two_stores_counts_once(stores):
    own, shared = stores
    shared.index_document(doc("house.pdf", "The rent is due on the first day."))
    partners = [PartnerDocument("k2", "house.pdf", shared.retriever)]
    found = own.retriever.retrieve("rent due", partners=partners)
    assert [(c.doc_name, c.partner) for c in found] == [("house.pdf", None)]


def test_progress_reaches_the_end(stores):
    own, _ = stores
    seen = []
    own.on_progress = seen.append
    own.index_document(doc("long.pdf", *[f"Page {i} about rent." for i in range(120)]))
    assert len(seen) == 3 and seen == sorted(seen) and seen[-1] == 1.0


def test_too_long_a_document_keeps_the_version_before(stores):
    own, _ = stores
    own.max_chunks = 2
    with pytest.raises(DocumentTooLong):
        own.index_document(doc("house.pdf", *[f"Page {i} about rent." for i in range(9)]))
    assert own.list_documents() == [{"file_name": "house.pdf", "chunk_count": 1}]


def test_a_lonely_cell_far_away_does_not_fill_the_memory(tmp_path):
    import openpyxl
    book = openpyxl.Workbook()
    book.active["A1"], book.active["B2"] = "Name", 5
    book.active["C900000"].number_format = "0.00"  # formatted but empty, as Excel often leaves behind
    book.save(tmp_path / "a.xlsx")
    assert RAGDocumentLoader.read_excel_sheets(tmp_path / "a.xlsx") == [("Sheet", [("Name", None), (None, 5)])]
    book.active["XFD1048576"] = "x"
    book.save(tmp_path / "b.xlsx")
    with pytest.raises(ValueError):
        RAGDocumentLoader.read_excel_sheets(tmp_path / "b.xlsx")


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
