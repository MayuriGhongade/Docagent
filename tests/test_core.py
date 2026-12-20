import tempfile
from pathlib import Path

import pytest

from app.agent import ask, build_agent
from app.chunking import chunk_text
from app.ingest import ingest_dir
from app.tools import calculator
from app.vectorstore import VectorStore

DOCS = Path(__file__).resolve().parent.parent / "data" / "sample_docs"


@pytest.fixture()
def store(tmp_path):
    s = VectorStore(tmp_path)
    ingest_dir(s, DOCS)
    return s


def test_chunking_respects_size_and_overlap():
    text = " ".join(f"Sentence number {i} is here." for i in range(60))
    chunks = chunk_text(text, size=200, overlap=40)
    assert len(chunks) > 3
    assert all(len(c) <= 260 for c in chunks)


def test_calculator_safe():
    assert calculator("2 + 3 * 4") == 14
    with pytest.raises(Exception):
        calculator("__import__('os').system('ls')")


def test_vector_search_finds_right_doc(store):
    top = store.search("How many days of annual leave?", 1)[0][0]
    assert top.source == "leave_policy.md"


def test_store_save_load_roundtrip(store, tmp_path):
    store.dir = tmp_path / "saved"
    store.save()
    loaded = VectorStore.load(tmp_path / "saved", store.embedder)
    assert len(loaded.chunks) == len(store.chunks)
    assert loaded.search("password reset", 1)[0][0].source == "it_support_faq.md"


def test_agent_rag_answer_and_sources(store):
    out = ask(build_agent(store), "How long is maternity leave?")
    assert "26 weeks" in out["answer"]
    assert out["sources"] == ["leave_policy.md"] or "leave_policy.md" in out["sources"]


def test_agent_uses_calculator_tool(store):
    out = ask(build_agent(store), "what is 12 * (3 + 4)")
    assert "84" in out["answer"]
    assert any("calculator" in t for t in out["trace"])


def test_agent_declines_out_of_scope(store):
    out = ask(build_agent(store), "Who won the football world cup in 1998?")
    assert "couldn't find" in out["answer"].lower()


def test_agent_lists_documents(store):
    out = ask(build_agent(store), "which documents do you have?")
    assert "leave_policy.md" in out["answer"]


def test_sources_only_include_relevant_docs(store):
    out = ask(build_agent(store), "What is the hotel limit in metro cities?")
    assert out["sources"] == ["expense_policy.md"]
    assert not out["answer"].startswith("#")
