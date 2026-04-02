# Systematic RAG

Systematic, experiment-driven RAG pipeline optimization using **Layered Baseline Optimization**.
Each pipeline component is isolated, experimentally tuned, and frozen before the next layer is evaluated.

*[Deutsche Version](README_DE.md)*

## Key Results

Optimized pipeline vs. naive baseline (53 queries, AWS certification domain):

| Metric | Naive | Optimized | Improvement |
|--------|:-----:|:---------:|:-----------:|
| MRR@5 | 0.865 | 0.955 | **+10.4%** |
| Precision@5 | 0.808 | 0.888 | **+9.9%** |
| Hallucination Rate | 42% | 24% | **-43%** |
| Answer Relevance | 0.834 | 0.904 | **+8.4%** |

Biggest lever: **Chunking + Embedding** (Phase 1+2) — responsible for most of the retrieval improvement.
Full analysis in [docs/PHASE8_END_TO_END.md](docs/PHASE8_END_TO_END.md). All docs available in [English](docs/) and [German](docs/) (_DE.md).

## Methodology

Each phase optimizes exactly **one variable** while all others remain frozen:

```
Phase 1  Chunking Strategy        → recursive_1024_100
Phase 2  Embedding Model          → e5-large-v2 (1024d)
Phase 3  Vector Database          → Qdrant
Phase 4  Search Strategy          → Dense
Phase 5  Reranking                → None
Phase 6  Response Synthesis       → tree_summarize / temp 0.0
Phase 7  LLM Selection            → GPT-4o-mini (prod) / Qwen3-8B (quality)
Phase 8  End-to-End Evaluation    → Final report
```

This prevents combinatorial explosion: 8 phases with 3-7 candidates each would be
10,000+ combinations — instead we run ~40 targeted experiments.

## Eval Dataset

All experiments are based on a manually curated eval dataset with **53 queries** across 180 AWS certification documents (PDF + HTML).

```
data/evaluation/aws_cert_eval_v1.json
```

**Composition:**

| Dimension | Value |
|-----------|-------|
| Query types | 30 questions, 23 statements |
| Tests | 50 positive, 3 negative (out-of-scope) |
| Difficulty | 18 easy, 28 medium, 7 hard |
| Certifications | SAA-C03 (21), MLA-C01 (14), DVA-C02 (9), SOA-C02 (9) |

Each query contains:
- `expected_sources` — which documents the system should retrieve (retrieval evaluation)
- `must_contain_keywords` + `keyword_match_threshold` — for keyword coverage (generation evaluation)
- `reference_chunk_text` + `min_similarity_to_reference` — on selected queries for embedding-based generation evaluation

**Negative tests:** 3 queries about Google services (BigQuery, GKE, GCP orchestration) — questions the system should reliably decline to answer. These had a decisive influence on the synthesis decision in Phase 6: `tree_summarize` was the only mode that consistently rejected all three.

**Note on validity:** The knowledge base consists of publicly available AWS material likely present in LLM training data. GPT-4o-mini can therefore produce plausible answers even without strong retrieval — the measured quality gap between the naive and optimized pipeline is a **lower bound**. With proprietary data that the model has not seen, the effect would be larger.

## Architecture

```
Knowledge Base (PDFs/HTML)
    │
    ▼
┌──────────┐   ┌───────────┐   ┌──────────┐   ┌────────┐
│ Chunking │──▶│ Embedding │──▶│ VectorDB │──▶│ Search │
└──────────┘   └───────────┘   └──────────┘   └────────┘
                                                   │
                                    ┌──────────┐   │
                                    │ Reranker │◀──┘
                                    └──────────┘
                                         │
                                    ┌───────────┐   ┌─────┐
                                    │ Synthesis │──▶│ LLM │
                                    └───────────┘   └─────┘
```

All components implement abstract base classes (Strategy Pattern) and are swappable via YAML config.

## Quick Start

```bash
# Install
make install

# Run tests
make test

# Lint + type check + tests
make validate

# Generate end-to-end report
make end-to-end-report
```

## Experiment Phases

| Phase | Layer | Winner | Key Finding | Details |
|:-----:|-------|--------|-------------|---------|
| 1 | Chunking | `recursive_1024_100` | Larger chunks + recursive splitting outperform fixed | [Phase 1](docs/PHASE1_CHUNKING.md) |
| 2 | Embedding | `e5-large-v2` (1024d) | Higher dimensions + instruction-tuned model wins | [Phase 2](docs/PHASE2_EMBEDDING.md) |
| 3 | Vector DB | Qdrant | Lower latency than ChromaDB, Weaviate unusable at scale | [Phase 3](docs/PHASE3_VECTORDB.md) |
| 4 | Search | Dense | Hybrid/BM25 added no quality gain | [Phase 4](docs/PHASE4_SEARCH_STRATEGY.md) |
| 5 | Reranking | None | No reranker improved the already-strong baseline | [Phase 5](docs/PHASE5_RERANKING.md) |
| 6 | Synthesis | `tree_summarize` / 0.0 | Only config with reliable negative-test rejection | [Phase 6](docs/PHASE6_SYNTHESIS.md) |
| 7 | LLM | GPT-4o-mini / Qwen3-8B | Self-hosted can match API quality; GPT-4o ranked last | [Phase 7](docs/PHASE7_LLM_SHOOTOUT.md) |
| 8 | End-to-End | — | Retrieval optimization halves hallucination rate | [Phase 8](docs/PHASE8_END_TO_END.md) |

## Infrastructure

- **AWS EKS** cluster with GPU node groups (L4, L40S, A10G) — all scale-to-zero
- **Argo Workflows** for pipeline orchestration (embed → index → eval)
- **Qdrant** as vector database (server mode, HNSW)
- **vLLM** for self-hosted LLM inference (Qwen3, Gemma, Ministral, Phi-4)
- **MLflow** for experiment tracking
- **S3** for artifact storage (chunks, embeddings, results)

## Project Structure

```
src/rag_experiments/     # Source code (Strategy Pattern throughout)
  base/                  #   Abstract interfaces
  chunkers/              #   Fixed, Recursive
  embedders/             #   BGE, E5
  vectorstores/          #   ChromaDB, Qdrant, Weaviate
  rerankers/             #   Cross-Encoder, Similarity, LLM-based
  synthesis/             #   LlamaIndex response synthesis
  evaluation/            #   Metrics, MLflow logger
scripts/pipeline/        # CLI scripts (chunking, embedding, indexing, eval)
experiments/             # YAML experiment matrices
workflows/               # Argo WorkflowTemplates
k8s/                     # Kubernetes manifests (vectordbs, vLLM)
docs/                    # Phase reports, glossary, experiment plan
```

## Documentation

- [Experiment Plan](docs/EXPERIMENT_PLAN.md) — Phase timeline, frozen baselines, status
- [Glossary](docs/GLOSSARY.md) — Technical terms (metrics, strategies, infrastructure)
