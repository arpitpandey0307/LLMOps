from pathlib import Path
from types import SimpleNamespace

from rag import get_context, retrieve_documents


class FakeVectorStore:
    def __init__(self, documents):
        self.documents = documents
        self.call = None

    def similarity_search(self, question, k):
        self.call = (question, k)
        return self.documents[:k]


def make_document(source, content):
    return SimpleNamespace(
        metadata={"source": source},
        page_content=content,
    )


def test_retrieve_documents_forwards_question_and_top_k():
    documents = [make_document("policy.txt", "policy detail")]
    vector_store = FakeVectorStore(documents)

    result = retrieve_documents(vector_store, "return window?", top_k=1)

    assert result == documents
    assert vector_store.call == ("return window?", 1)


def test_get_context_formats_documents_and_returns_unique_source_names():
    documents = [
        make_document(str(Path("data") / "returns.txt"), "First detail."),
        make_document(str(Path("data") / "returns.txt"), "Second detail."),
        make_document(str(Path("data") / "shipping.txt"), "Shipping detail."),
    ]
    vector_store = FakeVectorStore(documents)

    context, sources = get_context(vector_store, "policy?")

    assert context == (
        "Source: returns.txt\nContent: First detail.\n\n"
        "Source: returns.txt\nContent: Second detail.\n\n"
        "Source: shipping.txt\nContent: Shipping detail."
    )
    assert set(sources) == {"returns.txt", "shipping.txt"}


def test_get_context_handles_no_matching_documents():
    vector_store = FakeVectorStore([])

    context, sources = get_context(vector_store, "unknown?")

    assert context == ""
    assert sources == []
