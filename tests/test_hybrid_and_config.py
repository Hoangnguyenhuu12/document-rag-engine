"""
Tests for full-corpus hybrid retrieval and model overrides in from_configs.
"""

from pathlib import Path
import unicodedata

import pytest

from src.pipeline.rag_pipeline import DocumentRAGPipeline
from src.retrieval.retriever import HybridRetriever, OkapiBM25Scorer
from src.retrieval.vector_store import VectorStoreManager
from src.schemas.rag_contracts import DocumentChunk

CONFIGS = Path(__file__).resolve().parent.parent / "configs"


class SteeredEmbedding:
    """Cosine to any query: 0.5 for chunks containing 'far', about 0.8 for the rest (typical real spread)."""

    dimension = 2
    model_name = "steered"

    def embed_query(self, text):
        return [1.0, 0.0]

    def embed_documents(self, texts):
        return [[0.5, 0.866] if "far" in t else [0.8, 0.6 + 0.001 * i] for i, t in enumerate(texts)]


def make_chunk(i, text, file_name="a.pdf"):
    return DocumentChunk(
        chunk_id=f"{file_name}_{i}", doc_id=file_name, file_name=file_name, text=text,
        parent_id=f"{file_name}_p{i}", parent_text=text, chunk_type="child",
        page_number=i + 1, location_label=f"Trang {i + 1}"
    )


@pytest.fixture
def setup(tmp_path):
    emb = SteeredEmbedding()
    store = VectorStoreManager(str(tmp_path / "chroma"), "hybrid")
    chunks = [make_chunk(i, f"nội dung chung số {i}") for i in range(40)]
    chunks.append(make_chunk(40, "far mã văn bản HD-HR-2025"))
    store.add_chunks(chunks, emb)
    return store, emb, HybridRetriever(store, emb, coarse_k=12, top_k=4)


def test_keyword_match_missed_by_vector_search_is_found(setup):
    store, emb, retriever = setup
    vector_hits = store.query_similar("HD-HR-2025", emb, top_k=12)
    assert all("HD-HR-2025" not in hit["text"] for hit in vector_hits)

    assert any("HD-HR-2025" in c.text_snippet for c in retriever.retrieve("HD-HR-2025"))


def test_keyword_index_follows_changes_from_another_session(setup):
    store, emb, retriever = setup
    retriever.retrieve("khởi động")
    other = VectorStoreManager(store.persist_directory, "hybrid")

    other.add_chunks([make_chunk(0, "far zebra", "b.pdf")], emb)
    assert any(c.doc_name == "b.pdf" for c in retriever.retrieve("zebra"))

    other.delete_document("b.pdf", emb.dimension)
    assert all(c.doc_name != "b.pdf" for c in retriever.retrieve("zebra"))


def test_document_filter_applies_to_keyword_search(setup):
    store, emb, retriever = setup
    store.add_chunks([make_chunk(0, "nội dung khác", "b.pdf")], emb)
    citations = retriever.retrieve("HD-HR-2025", filter_doc_name="b.pdf")
    assert [c.doc_name for c in citations] == ["b.pdf"]


def test_tokenize_treats_composed_and_decomposed_vietnamese_alike():
    text = "nghỉ phép năm"
    assert OkapiBM25Scorer.tokenize(unicodedata.normalize("NFD", text)) == text.split()


def build(tmp_path, **overrides):
    return DocumentRAGPipeline.from_configs(
        CONFIGS / "embedding.yaml", CONFIGS / "retrieval.yaml", CONFIGS / "llm.yaml",
        vector_store_dir=tmp_path / "chroma", **overrides
    )


def test_from_configs_without_overrides_uses_yaml(tmp_path):
    pipeline = build(tmp_path)
    assert pipeline.embedding_provider.model_name == "nomic-embed-text"
    assert pipeline.llm_provider.model_name == "gemini-flash-latest"
    assert pipeline.vector_store.collection_name == "rag_knowledge_base"


def test_from_configs_applies_overrides_and_isolates_vectors(tmp_path):
    pipeline = build(
        tmp_path, embedding_model="bge-m3", llm_provider="ollama", llm_model="qwen2.5:3b",
        ollama_base_url="http://example.test:1"
    )
    assert pipeline.embedding_provider.model_name == "bge-m3"
    assert pipeline.embedding_provider.dimension == 1024
    assert pipeline.embedding_provider.base_url == "http://example.test:1"
    assert pipeline.llm_provider.model_name == "qwen2.5:3b"
    assert pipeline.llm_provider.base_url == "http://example.test:1"
    assert pipeline.vector_store.collection_name == "rag_knowledge_base_ollama-bge-m3"
    pipeline.vector_store.get_collection(1024)  # the name must be valid for ChromaDB


def test_unknown_ollama_embedding_model_needs_dimension(tmp_path):
    with pytest.raises(ValueError, match="EMBEDDING_DIMENSION"):
        build(tmp_path, embedding_model="custom-embed")
    pipeline = build(tmp_path, embedding_model="custom-embed", embedding_dimension=512)
    assert pipeline.embedding_provider.dimension == 512


def test_edited_file_replaces_its_earlier_version(rag_pipeline):
    from src.schemas.rag_contracts import IngestedDocument, IngestedPage

    def index(text):
        page = IngestedPage(page_number=1, text=text)
        rag_pipeline.index_document(IngestedDocument(doc_id="same", file_name="quyche.docx", total_pages=1, pages=[page]))
        dim = rag_pipeline.embedding_provider.dimension
        return [s["text"] for s in rag_pipeline.vector_store.get_document_sections("quyche.docx", dim)]

    assert "12" in index("Nghỉ phép 12 ngày mỗi năm.")[0]
    sections = index("Nghỉ phép 20 ngày mỗi năm.")
    assert len(sections) == 1 and "20" in sections[0]
