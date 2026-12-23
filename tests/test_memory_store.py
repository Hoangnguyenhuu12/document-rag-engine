"""The store in memory finds the same as the one on disk, and documents survive being taken out and put back."""

from unittest.mock import MagicMock

import pytest

from src.pipeline.rag_pipeline import DocumentRAGPipeline
from src.retrieval.memory_store import MemoryVectorStore
from src.retrieval.retriever import HybridRetriever
from src.retrieval.vector_store import VectorStoreManager
from tests.test_tuning_and_partners import WordEmbedding, doc

PAGES = ["The rent is due on the first day.", "Annual leave is twelve days.", "The cat pays no tax.", "Tax and rent, rent and tax."]


def pipeline(store):
    emb = WordEmbedding()
    made = DocumentRAGPipeline(emb, MagicMock(), store, HybridRetriever(store, emb))
    made.index_document(doc("a.pdf", *PAGES))
    made.index_document(doc("b.pdf", "Leave the cat alone.", "Nothing here."))
    return made


@pytest.fixture
def both(tmp_path):
    return pipeline(MemoryVectorStore("t")), pipeline(VectorStoreManager(str(tmp_path / "db"), "t"))


@pytest.mark.parametrize("name", [None, "a.pdf"])
@pytest.mark.parametrize("question", ["rent", "annual leave of the cat", "tax", "nothing"])
def test_finds_the_same_as_the_store_on_disk(both, question, name):
    memory, disk = ([(c.doc_name, c.page_number, c.score) for c in p.retriever.retrieve(question, top_k=3, filter_doc_name=name)] for p in both)
    assert [m[:2] for m in memory] == [d[:2] for d in disk]
    assert [m[2] for m in memory] == pytest.approx([d[2] for d in disk], abs=1e-3)


def test_text_and_list_are_the_same(both):
    memory, disk = both
    assert sorted(map(str, memory.list_documents())) == sorted(map(str, disk.list_documents()))
    assert memory.vector_store.get_document_sections("a.pdf", 5) == disk.vector_store.get_document_sections("a.pdf", 5)


def test_out_and_in_again(both):
    memory, _ = both
    data, other = memory.vector_store.export_document("a.pdf"), MemoryVectorStore("t")
    assert other.import_document("a.pdf", data)
    alone = MemoryVectorStore("t")
    emb = WordEmbedding()
    DocumentRAGPipeline(emb, MagicMock(), alone, HybridRetriever(alone, emb)).index_document(doc("a.pdf", *PAGES))
    assert HybridRetriever(other, emb).retrieve("rent") == HybridRetriever(alone, emb).retrieve("rent")
    assert "b.pdf" not in str(other.list_indexed_documents(5))
    assert not MemoryVectorStore("another-model").import_document("a.pdf", data)


def test_new_version_replaces_and_delete_removes(both):
    memory, _ = both
    memory.index_document(doc("a.pdf", "Only rent now."))
    assert [s["text"] for s in memory.vector_store.get_document_sections("a.pdf", 5)][0].endswith("Only rent now.")
    memory.delete_document("a.pdf")
    assert {c.doc_name for c in memory.retriever.retrieve("rent tax")} == {"b.pdf"}
