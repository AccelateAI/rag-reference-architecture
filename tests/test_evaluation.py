from app.evaluation.evaluator import EvalSample, RetrievedChunk, compute_retrieval_metrics


def make_chunk(doc_id: str, score: float = 0.9) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=f"{doc_id}:0",
        doc_id=doc_id,
        text=f"Content from {doc_id}",
        metadata={},
        score=score,
    )


def test_perfect_recall():
    sample = EvalSample(
        query="test",
        expected_doc_ids=["doc1", "doc2"],
        expected_answer_keywords=[],
    )
    retrieved = [make_chunk("doc1"), make_chunk("doc2"), make_chunk("doc3")]
    metrics = compute_retrieval_metrics(sample, retrieved)
    assert metrics.recall_at_k == 1.0


def test_partial_recall():
    sample = EvalSample(
        query="test",
        expected_doc_ids=["doc1", "doc2"],
        expected_answer_keywords=[],
    )
    retrieved = [make_chunk("doc1"), make_chunk("doc3")]
    metrics = compute_retrieval_metrics(sample, retrieved)
    assert metrics.recall_at_k == 0.5


def test_mrr_first_hit():
    sample = EvalSample(
        query="test",
        expected_doc_ids=["doc2"],
        expected_answer_keywords=[],
    )
    retrieved = [make_chunk("doc1"), make_chunk("doc2"), make_chunk("doc3")]
    metrics = compute_retrieval_metrics(sample, retrieved)
    assert metrics.mrr == pytest.approx(1 / 2)


def test_zero_recall():
    sample = EvalSample(
        query="test",
        expected_doc_ids=["doc_missing"],
        expected_answer_keywords=[],
    )
    retrieved = [make_chunk("doc1"), make_chunk("doc2")]
    metrics = compute_retrieval_metrics(sample, retrieved)
    assert metrics.recall_at_k == 0.0
    assert metrics.mrr == 0.0


import pytest
