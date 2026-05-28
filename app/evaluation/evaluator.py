"""
RAG evaluation harness: retrieval recall + generation faithfulness.

Evaluation philosophy: don't rely exclusively on LLM-as-judge for production.
This harness mixes deterministic metrics (recall@k) with LLM-judge scoring
for generation quality — giving you numbers you can trend over time.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import openai

from app.core.config import settings
from app.core.logging import get_logger
from app.retrieval.hybrid_search import RetrievedChunk

logger = get_logger(__name__)

_client = openai.AsyncOpenAI(api_key=settings.openai_api_key)


@dataclass
class EvalSample:
    query: str
    expected_doc_ids: list[str]         # ground-truth docs that should be retrieved
    expected_answer_keywords: list[str]  # keywords that must appear in a correct answer
    reference_answer: str | None = None  # optional gold answer for faithfulness eval


@dataclass
class RetrievalMetrics:
    recall_at_k: float    # fraction of expected docs found in top-k
    mrr: float            # mean reciprocal rank
    k: int


@dataclass
class GenerationMetrics:
    faithfulness_score: float    # 0–1: is the answer grounded in the retrieved chunks?
    relevance_score: float       # 0–1: does the answer address the question?
    hallucination_detected: bool


@dataclass
class EvalResult:
    query: str
    retrieval: RetrievalMetrics
    generation: GenerationMetrics
    answer: str


def compute_retrieval_metrics(
    sample: EvalSample, retrieved: list[RetrievedChunk]
) -> RetrievalMetrics:
    retrieved_doc_ids = [c.doc_id for c in retrieved]
    expected_set = set(sample.expected_doc_ids)

    hits = sum(1 for doc_id in retrieved_doc_ids if doc_id in expected_set)
    recall = hits / len(expected_set) if expected_set else 0.0

    # MRR: reciprocal of rank of first relevant doc
    mrr = 0.0
    for i, doc_id in enumerate(retrieved_doc_ids, 1):
        if doc_id in expected_set:
            mrr = 1.0 / i
            break

    return RetrievalMetrics(recall_at_k=recall, mrr=mrr, k=len(retrieved))


async def compute_generation_metrics(
    query: str,
    answer: str,
    chunks: list[RetrievedChunk],
) -> GenerationMetrics:
    """LLM-judge evaluation of faithfulness and relevance."""
    context = "\n\n".join(c.text for c in chunks)
    prompt = f"""Evaluate this RAG answer. Respond with valid JSON only.

Query: {query}

Retrieved Context:
{context[:3000]}

Answer:
{answer}

Return JSON:
{{
  "faithfulness_score": <0.0-1.0, is the answer grounded in the context?>,
  "relevance_score": <0.0-1.0, does the answer address the question?>,
  "hallucination_detected": <true/false>,
  "reasoning": "<one sentence>"
}}"""

    try:
        response = await _client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=256,
            temperature=0,
            response_format={"type": "json_object"},
        )
        result = json.loads(response.choices[0].message.content or "{}")
        return GenerationMetrics(
            faithfulness_score=float(result.get("faithfulness_score", 0)),
            relevance_score=float(result.get("relevance_score", 0)),
            hallucination_detected=bool(result.get("hallucination_detected", False)),
        )
    except Exception as exc:
        logger.error("eval_judge_failed", error=str(exc))
        return GenerationMetrics(
            faithfulness_score=0.0, relevance_score=0.0, hallucination_detected=True
        )
