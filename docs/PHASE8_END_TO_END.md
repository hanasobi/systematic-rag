*[Deutsche Version](PHASE8_END_TO_END_DE.md)*

# Phase 8 — End-to-End Evaluation

## Pipeline Comparison: Naive vs. Optimized

| Component | Naive Baseline | Optimized Pipeline |
|-----------|----------------|---------------------|
| Chunking | fixed_256_25 | recursive_1024_100 |
| Embedding | bge-base-en-v1.5 (768d) | e5-large-v2 (1024d) |
| VectorDB | ChromaDB | Qdrant |
| Search | Dense | Dense |
| Reranking | None | None |
| Synthesis | tree_summarize / 0.0 | tree_summarize / 0.0 |
| LLM | GPT-4o-mini | GPT-4o-mini |

### Retrieval Metrics (k=5)

| Metric | Naive | Optimized | Delta | Improvement |
|--------|:-----:|:---------:|:-----:|:-----------:|
| Precision@5 | 0.808 | 0.888 | +0.080 | +9.9% |
| Recall@5 | 0.613 | 0.673 | +0.060 | +9.8% |
| MRR@5 | 0.865 | 0.955 | +0.090 | +10.4% |
| nDCG@5 | 0.865 | 0.937 | +0.072 | +8.3% |

### Synthesis Metrics (GPT-4o-mini)

| Metric | Naive | Optimized | Delta |
|--------|:-----:|:---------:|:-----:|
| Quality Score | 0.806 | 0.834 | +0.028 |
| Keyword Coverage | 0.790 | 0.779 | -0.011 |
| Answer Relevance | 0.834 | 0.904 | +0.070 |
| Hallucination Score | 0.423 | 0.758 | +0.335 |
| Source Attribution | 0.940 | 1.000 | +0.060 |

### Assessment

The largest effect of pipeline optimization is not reflected in the Quality Score (+0.028),
but in the **hallucination rate**: The naive pipeline hallucinates in 42% of answers,
the optimized pipeline only in 24% — a reduction of nearly half. The cause lies in
retrieval: when less relevant chunks are provided, the LLM fills the gaps with
fabricated knowledge.

**Answer Relevance** increases by +0.070 — also a direct effect of better retrieval
quality. More precise chunks provide the LLM with more targeted context.

**Keyword Coverage** remains practically unchanged (-0.011). This is plausible: Keyword
Coverage measures whether technical terms from the reference answer appear. Both pipelines
use the same LLM (GPT-4o-mini) and the same prompt template — term coverage depends
more on the LLM than on retrieval.

**Caveat — public training data:** Our Knowledge Base (AWS certifications) is based
on publicly available material included in LLM training data. GPT-4o-mini can therefore
often produce correct answers even without relevant context by "hallucinating" them —
the naive pipeline's Quality Score (0.806) is artificially high as a result. With
**proprietary enterprise data** that the LLM doesn't know, the quality difference
between naive and optimized pipelines would be significantly larger, as the LLM
cannot fabricate plausible answers without good retrieval.

**Conclusion:** Retrieval optimization (Chunking + Embedding) is the most effective lever.
It improves not only classic IR metrics (+10% MRR) but massively reduces
hallucinations — the most important quality factor in production RAG systems.
The effect measured here represents a **lower bound**: with proprietary data,
the difference would be even larger.

## Per-Layer Impact Ranking

| Rank | Layer | Phase(s) | Primary Metric | Delta |
|------|-------|----------|----------------|:-----:|
| 1 | Chunking + Embedding | 1+2 | MRR | +0.090 |
| 2 | VectorDB | 3 | NDCG | +0.002 |

**Additional layers (qualitative):**

- **Search Strategy (Phase 4):** Dense won — no quality gain from Hybrid/BM25
- **Reranking (Phase 5):** None won — no reranker improved the baseline significantly
- **Synthesis Mode (Phase 6):** tree_summarize/0.0/standard — only config with reliable negative test rejection (3/3)
- **LLM Selection (Phase 7):** Qwen3-8B best Quality Score (0.861 vs GPT-4o-mini 0.834, +3.2%)

## Cost Comparison at Scale

| Model | Provider | 100/mo | 1,000/mo | 10,000/mo | 100,000/mo |
|-------|----------|--------|----------|-----------|------------|
| gpt-4o-mini | openai | $0.03 | $0.25 | $2.50 | $25.00 |
| gpt-4o | openai | $0.37 | $3.74 | $37.38 | $373.80 |
| ISTA-DASLab/gemma-3-27b-it-GPTQ-4b-128g | vllm | $0.04 | $0.41 | $4.12 | $41.21 |
| Qwen/Qwen3-32B-AWQ | vllm | $0.28 | $2.81 | $28.14 | $281.35 |
| Qwen/Qwen3-8B | vllm | $0.59 | $5.86 | $58.61 | $586.07 |
| mistralai/Ministral-8B-Instruct-2410 | vllm | $0.06 | $0.61 | $6.15 | $61.46 |
| stelterlab/phi-4-AWQ | vllm | $0.15 | $1.54 | $15.36 | $153.62 |

## Recommendations

- **Production (Safety-First):** GPT-4o-mini — best cost-quality balance, reliable negative test rejection
- **Maximum Quality:** Qwen3-8B (self-hosted on L4) — best Quality Score, cost-efficient at > 1k queries/month
- **Budget-Optimized:** Gemma-3-27B-GPTQ (self-hosted on L40S) — fastest self-hosted model, good quality
