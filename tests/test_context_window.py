"""The prompt must fit the model's window, and legacy .xls files must load."""

from pathlib import Path
from unittest.mock import MagicMock

from src.evaluation.rag_triad import RAGTriadEvaluator
from src.generation.llm_provider import OllamaLLMProvider
from src.ingestion.document_loader import RAGDocumentLoader
from src.pipeline.rag_pipeline import DocumentRAGPipeline, STRICT_RAG_SYSTEM_PROMPT as SYSTEM
from src.schemas.rag_contracts import Citation


def cite(name, size=4000):
    return Citation(doc_name=name, page_number=1, location_label="Trang 1", text_snippet="x" * size, score=1)


def make(num_ctx=8192):
    return DocumentRAGPipeline(MagicMock(), OllamaLLMProvider(num_ctx=num_ctx), MagicMock(), MagicMock())


def test_oldest_history_then_weakest_passages_are_dropped():
    p = make()
    history = [{"role": "user", "content": f"{i}" * 3000} for i in range(6)]
    cites, kept = p._fit_context("hỏi?", [cite("a"), cite("b")], history, SYSTEM)
    assert [c.doc_name for c in cites] == ["a", "b"]
    assert 0 < len(kept) < 6 and kept == history[-len(kept):]

    cites, kept = p._fit_context("hỏi?", [cite(str(i)) for i in range(8)], history, SYSTEM)
    assert kept == [] and [c.doc_name for c in cites] == ["0", "1", "2", "3"]


def test_short_prompt_is_untouched_and_best_passage_always_kept():
    history = [{"role": "user", "content": "chào"}]
    assert make()._fit_context("hỏi?", [cite("a", 50)], history, SYSTEM)[1] == history
    assert len(make(512)._fit_context("hỏi?", [cite("a"), cite("b")], history, SYSTEM)[0]) == 1


def test_legacy_xls_loads():
    doc = RAGDocumentLoader().load_file(Path(__file__).parent / "fixtures" / "legacy.xls")
    assert "| Nguyễn An | 1500 | 2025-01-31 00:00:00 |" in doc.pages[0].text


def test_wrong_figure_is_not_grounded():
    c = [Citation(doc_name="a", page_number=1, location_label="", text_snippet="Nhân viên được nghỉ 12 ngày phép năm.", score=1)]
    e = RAGTriadEvaluator()
    assert e.evaluate_groundedness("Nhân viên được nghỉ 12 ngày phép năm.", c) == 1.0
    assert e.evaluate_groundedness("Nhân viên được nghỉ 20 ngày phép năm.", c) == 0.0


def test_a_summary_outlives_the_turns_after_it():
    p = make()
    summary = {"role": "summary", "content": "- Đang hỏi về nghỉ phép."}
    history = [summary] + [{"role": "user", "content": f"{i}" * 3000} for i in range(6)]
    _, kept = p._fit_context("hỏi?", [cite("a"), cite("b")], history, SYSTEM)
    assert kept[0] == summary and kept[-1] == history[-1] and len(kept) < len(history)
    assert "Tóm tắt phần trước đó:\n- Đang hỏi về nghỉ phép." in p._build_prompt("hỏi?", [cite("a")], kept)
