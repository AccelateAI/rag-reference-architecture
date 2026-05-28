# rag-reference-architecture

A production-grade RAG (Retrieval-Augmented Generation) pipeline built for engineering teams who need more than a tutorial. This is the full stack: document ingestion, hybrid search (BM25 + dense vector), cross-encoder reranking, LLM generation with source citation, an evaluation harness, and structured observability.

Built by [Accelate](https://github.com/AccelateAI) — AI engineering for startups.

---

## Architecture

```mermaid
graph TD
    subgraph Ingestion["Document Ingestion"]
        Raw["Raw Document"] --> Chunker["Chunker\n(fixed-size + overlap)"]
        Chunker --> Embedder["Embedder\n(text-embedding-3-small)"]
        Embedder --> PG[("pgvector\n(chunks + embeddings)")]
    end

    subgraph Retrieval["Hybrid Retrieval"]
        Query["User Query"] --> QEmbed["Query Embedder"]
        Query --> BM25["BM25\n(PostgreSQL FTS)"]
        QEmbed --> Dense["Dense Search\n(cosine, IVFFlat index)"]
        BM25 --> RRF["RRF Fusion\n(weighted reciprocal rank)"]
        Dense --> RRF
        PG --> Dense
        PG --> BM25
        RRF --> Reranker["Cross-encoder Reranker\n(Cohere Rerank API)"]
    end

    subgraph Generation["Generation"]
        Reranker --> CtxBuilder["Context Builder\n(numbered chunks)"]
        CtxBuilder --> LLM["LLM\n(GPT-4o-mini)"]
        LLM --> Answer["Answer + Citations"]
    end

    subgraph Evaluation["Evaluation Harness"]
        Answer --> FaithEval["Faithfulness\n(LLM judge)"]
        Reranker --> RecallEval["Recall@k + MRR\n(deterministic)"]
    end
```

---

## Quick Start

```bash
git clone https://github.com/AccelateAI/rag-reference-architecture
cd rag-reference-architecture
cp .env.example .env          # add OPENAI_API_KEY and COHERE_API_KEY
docker compose up             # starts PostgreSQL (pgvector) + API
```

The API is now running at `http://localhost:8000`. Interactive docs at `/docs`.

**Ingest a document:**
```bash
curl -X POST http://localhost:8000/v1/ingest \
  -H "Content-Type: application/json" \
  -d '{"doc_id": "doc1", "text": "Your document text here...", "metadata": {"source": "wiki"}}'
```

**Query:**
```bash
curl -X POST http://localhost:8000/v1/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What does the document say about X?"}'
```

---

## Configuration Reference

| Variable | Default | Description |
|---|---|---|
| `OPENAI_API_KEY` | — | Required for embeddings and generation |
| `LLM_MODEL` | `gpt-4o-mini` | Generation model |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | Embedding model |
| `COHERE_API_KEY` | — | Required for reranking (set `ENABLE_RERANKING=false` to skip) |
| `DATABASE_URL` | `postgresql://rag:rag@localhost:5432/ragdb` | PostgreSQL with pgvector |
| `BM25_WEIGHT` | `0.4` | RRF weight for sparse BM25 scores |
| `DENSE_WEIGHT` | `0.6` | RRF weight for dense cosine scores |
| `TOP_K_RETRIEVE` | `20` | Candidates retrieved before reranking |
| `TOP_K_FINAL` | `5` | Chunks passed to LLM after reranking |
| `CHUNK_SIZE` | `512` | Words per chunk |
| `CHUNK_OVERLAP` | `64` | Overlap words between consecutive chunks |
| `ENABLE_RERANKING` | `true` | Set to `false` to skip Cohere reranking |
| `TEMPERATURE` | `0.1` | Low temperature for factual accuracy |

---

## Design Decisions

**Why hybrid search instead of pure dense retrieval?**

Dense vector search excels at semantic similarity but fails on exact keyword matches, proper nouns, product names, and version numbers. BM25 handles these precisely. Hybrid search consistently outperforms either approach alone — typical improvement is 5–15% recall@5 on mixed-domain corpora. We use Reciprocal Rank Fusion (RRF) for fusion rather than linear score combination because RRF is robust to the different score distributions of BM25 and cosine similarity without requiring per-dataset calibration.

**Why pgvector instead of Pinecone or Weaviate?**

PostgreSQL is already in most stacks — adding `pgvector` keeps your infrastructure simple and your data in one place with ACID guarantees. The IVFFlat index is fast enough for millions of vectors. Pinecone makes sense at very large scale (100M+ vectors) or when you need managed infrastructure; for everything below that, pgvector with a proper index is the right trade.

**Why cross-encoder reranking as a second stage?**

Bi-encoder models (the kind used for dense retrieval) encode query and document independently — fast, but they lose the interaction between them. Cross-encoders see both at once and score relevance much more accurately. Using a cross-encoder on all 20 million vectors would be too slow; using it on 20 candidates is cheap. The two-stage approach gets the best of both: speed at scale, quality at the top.

**Why deterministic recall metrics alongside LLM-as-judge?**

LLM judges correlate well with human quality assessments but are non-deterministic, expensive, and can't be diff'd reliably across prompt changes. Recall@k and MRR are exact, cheap, and trend over time. We use both: deterministic metrics for retrieval regression testing in CI, LLM judge for generation quality in QA runs.

**Why not LangChain?**

This is an architectural showcase — we want you to see every component and understand why it's there. LangChain would hide the retrieval logic, fusion, and citation handling behind opinionated abstractions. The 400 lines of RAG code here are more legible and more auditable than the equivalent LangChain pipeline. You can always wrap these components in LangChain if you need its agent/chain ecosystem.

---

## Evaluation Harness

Run the eval suite against your dataset:

```python
from app.evaluation.evaluator import EvalSample, compute_retrieval_metrics

sample = EvalSample(
    query="What is RAG?",
    expected_doc_ids=["rag-intro", "rag-survey"],
    expected_answer_keywords=["retrieval", "augmented", "generation"],
)

# After retrieval:
metrics = compute_retrieval_metrics(sample, retrieved_chunks)
print(f"Recall@{metrics.k}: {metrics.recall_at_k:.2f}  MRR: {metrics.mrr:.2f}")
```

Metrics produced:
- **Recall@k** — fraction of expected source documents found in top-k
- **MRR** — mean reciprocal rank (how high does the first relevant doc appear?)
- **Faithfulness score** — is the answer grounded in retrieved context? (LLM judge, 0–1)
- **Relevance score** — does the answer address the question? (LLM judge, 0–1)
- **Hallucination detected** — did the LLM fabricate content not in context?

---

## Known Trade-offs

- **IVFFlat index requires tuning.** `lists = 100` is a reasonable default for up to ~500K chunks. Run `EXPLAIN ANALYZE` on your query pattern and adjust `lists` (more = slower insert, faster query at scale) and `probes` (higher = more accurate, slower).
- **BM25 via PostgreSQL FTS is not identical to Lucene BM25.** PostgreSQL uses `ts_rank_cd` which normalizes differently. Scores are not comparable across queries — RRF handles this correctly by using ranks, not raw scores.
- **Cohere reranking adds ~100–300ms latency per query.** For latency-critical paths, you can use a local cross-encoder (e.g., `cross-encoder/ms-marco-MiniLM-L-6-v2` via sentence-transformers) at slightly lower accuracy.
- **Chunking is word-count based, not token-count based.** Word count × 1.3 ≈ token count for English text. For multilingual content or code, use `tiktoken` for exact token counting.
- **No streaming.** Generation returns the complete answer. Add streaming with FastAPI's `StreamingResponse` if UX requires progressive rendering.

---

## Running Tests

```bash
pip install ".[dev]"
pytest tests/
```

---

## License

MIT — use freely, attribution appreciated.

---

*Built by [Accelate](https://github.com/AccelateAI) · Production AI engineering for startups*
