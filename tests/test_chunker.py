from unittest.mock import patch
from app.ingestion.chunker import chunk_document


def test_chunk_document_basic():
    text = " ".join(["word"] * 1000)
    chunks = chunk_document(text, doc_id="doc1")
    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk.doc_id == "doc1"
        assert chunk.text


def test_chunk_overlap():
    text = " ".join([str(i) for i in range(200)])
    with patch("app.ingestion.chunker.settings") as mock:
        mock.chunk_size = 100
        mock.chunk_overlap = 20
        chunks = chunk_document(text, doc_id="doc1")
    assert len(chunks) >= 2
    # Verify overlap: last words of chunk N should appear in chunk N+1
    words_0 = chunks[0].text.split()
    words_1 = chunks[1].text.split()
    overlap = set(words_0[-20:]) & set(words_1[:20])
    assert len(overlap) > 0


def test_chunk_document_preserves_metadata():
    text = "Test document content " * 10
    meta = {"source": "wiki", "page": 5}
    chunks = chunk_document(text, doc_id="doc1", metadata=meta)
    for chunk in chunks:
        assert chunk.metadata["source"] == "wiki"
