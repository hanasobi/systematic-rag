*[Deutsche Version](PHASE5_RERANKING_DE.md)*

# Phase 5: Reranking

> Terms and metrics: [GLOSSARY.md](GLOSSARY.md)

**Goal:** Does a second-stage reranker improve retrieval quality over pure Dense Search?

**Frozen:** Knowledge Base, `BASELINE_CHUNKING` = `recursive_1024_100`, `BASELINE_EMBEDDING` = `intfloat/e5-large-v2`, `BASELINE_VECTOR_DB` = `qdrant`, `BASELINE_SEARCH` = `dense`
**Variable:** Reranking model (none / CrossEncoder / Seq-Cls / LLM-based)

## Approach

### Architecture

Reranking is an eval-time step — no new indexing needed. The pipeline retrieves
`retrieve_k=100` candidates via Dense Search from the existing Qdrant collection
and has the reranker re-sort them. The final top-k (5/10/20) are selected from
the reranked results.

```
Query → E5-large-v2 Embedding → Qdrant Dense Search (k=100)
         → Reranker (GPU) → Top-k (5/10/20) → Evaluation
```

### Three Reranker Architectures

The four models span three different architectures:

| Architecture | Model | Library | Scoring |
|-------------|--------|---------|---------|
| Cross-Encoder (Seq.Cls.) | `BAAI/bge-reranker-v2-m3` | sentence-transformers | `CrossEncoder.predict()` |
| Seq-Cls (generative-converted) | `michaelfeil/mxbai-rerank-*-v2-seq` | transformers | `logits[:, 1]` (relevant class) |
| LLM-based | `Qwen/Qwen3-Reranker-0.6B` | transformers | P(yes) via Softmax |

**Why three classes?** The mxbai-rerank-v2 models are Qwen2-based generative
rerankers (not standard CrossEncoders). They do not work with
`sentence_transformers.CrossEncoder`. Qwen3-Reranker uses a CausalLM with
yes/no token probabilities. Each architecture requires its own inference logic.

### Latency Tracking

Three separate latency metrics per query:
- `search_ms` — vector DB search only (comparable to baseline)
- `rerank_ms` — reranking model only
- `total_ms` — search + rerank (user-facing latency)

Each aggregated as mean, p50, p95, p99.

## Experiment Matrix

| # | Strategy | Model | Params | Architecture |
|---|----------|--------|--------|-------------|
| 1 | None (Baseline) | - | - | - |
| 2 | Cross-Encoder | BAAI/bge-reranker-v2-m3 | 568M | XLMRoberta Seq.Class. |
| 3 | Seq-Cls (generative) | michaelfeil/mxbai-rerank-base-v2-seq | 0.5B | Qwen2 Seq.Class. |
| 4 | Seq-Cls (generative) | michaelfeil/mxbai-rerank-large-v2-seq | 1.5B | Qwen2 Seq.Class. |
| 5 | LLM-based | Qwen/Qwen3-Reranker-0.6B | 0.6B | Qwen3 CausalLM |

All models Apache 2.0 licensed. Jina Reranker v3 (CC-BY-NC 4.0) deliberately excluded.
All experiments on T4 GPU (16 GB VRAM), `retrieve_k=100`.

### Pipeline

```bash
# Baseline (no reranking)
make argo-rerank-eval INDEX_CONFIG=recursive_1024_100__e5-large-v2 \
    MODEL=intfloat/e5-large-v2 MODEL_TYPE=e5 \
    VECTORDB_TYPE=qdrant VECTORDB_HOST=qdrant.ml-models.svc.cluster.local \
    VECTORDB_PORT=6333 MLFLOW_EXPERIMENT=rag-experiments-phase5-reranking

# Per reranker model:
make argo-rerank-eval INDEX_CONFIG=recursive_1024_100__e5-large-v2 \
    MODEL=intfloat/e5-large-v2 MODEL_TYPE=e5 \
    VECTORDB_TYPE=qdrant VECTORDB_HOST=qdrant.ml-models.svc.cluster.local \
    VECTORDB_PORT=6333 RERANK_MODEL={model_id} RERANK_MODEL_TYPE={type} \
    RETRIEVE_K=100 MLFLOW_EXPERIMENT=rag-experiments-phase5-reranking
```

## Results

### Retrieval Quality

#### k=5

| Strategy | Precision@5 | Recall@5 | MRR@5 | nDCG@5 |
|----------|------------|---------|-------|--------|
| **Baseline (no reranking)** | 0.888 | 0.673 | 0.955 | 0.937 |
| BGE-reranker-v2-m3 | 0.864 | 0.628 | 0.940 | 0.923 |
| mxbai-rerank-base-v2 | 0.864 | 0.545 | **0.965** | 0.943 |
| mxbai-rerank-large-v2 | 0.788 | 0.473 | 0.917 | 0.900 |
| **Qwen3-Reranker-0.6B** | **0.916** | **0.710** | 0.957 | **0.949** |

#### k=10

| Strategy | Precision@10 | Recall@10 | MRR@10 | nDCG@10 |
|----------|-------------|----------|--------|---------|
| **Baseline (no reranking)** | 0.858 | 0.775 | 0.955 | 0.931 |
| BGE-reranker-v2-m3 | 0.876 | 0.752 | 0.943 | 0.918 |
| mxbai-rerank-base-v2 | 0.828 | 0.677 | **0.965** | 0.921 |
| mxbai-rerank-large-v2 | 0.798 | 0.615 | 0.919 | 0.890 |
| **Qwen3-Reranker-0.6B** | **0.902** | **0.823** | 0.957 | **0.941** |

#### k=20

| Strategy | Precision@20 | Recall@20 | MRR@20 | nDCG@20 |
|----------|-------------|----------|--------|---------|
| **Baseline (no reranking)** | 0.850 | **0.832** | 0.955 | 0.924 |
| BGE-reranker-v2-m3 | 0.875 | 0.815 | 0.943 | 0.915 |
| mxbai-rerank-base-v2 | 0.819 | 0.795 | **0.965** | 0.913 |
| mxbai-rerank-large-v2 | 0.812 | 0.740 | 0.919 | 0.893 |
| **Qwen3-Reranker-0.6B** | **0.886** | 0.828 | 0.957 | **0.936** |

### Reranking Latency

| Model | Rerank p50 (ms) | Rerank p95 (ms) | Rerank Mean (ms) | Total Mean (ms) |
|-------|----------------|----------------|-------------------|-----------------|
| Baseline | - | - | - | ~50 |
| BGE-reranker-v2-m3 | 4,765 | 6,343 | 4,916 | 4,929 |
| mxbai-rerank-base-v2 | 10,634 | 14,561 | 10,969 | 10,986 |
| mxbai-rerank-large-v2 | 36,497 | 50,062 | 37,439 | 37,457 |
| Qwen3-Reranker-0.6B | 14,258 | 19,560 | 14,705 | 14,722 |

All latencies at retrieve_k=100 on T4 GPU (16 GB VRAM).

## Analysis

### Qwen3 Is the Only Winner

Qwen3-Reranker-0.6B is the only model that outperforms the baseline at k=5 in **all
four metrics**:

| Metric | Baseline | Qwen3 | Delta |
|--------|----------|-------|-------|
| Precision@5 | 0.888 | 0.916 | **+2.8%** |
| Recall@5 | 0.673 | 0.710 | **+5.5%** |
| MRR@5 | 0.955 | 0.957 | +0.2% |
| nDCG@5 | 0.937 | 0.949 | **+1.3%** |

Qwen3 also remains consistently the best reranking model at k=10 and k=20.

### BGE Degrades Almost Everything

BGE-reranker-v2-m3 (Cross-Encoder) degrades Precision, Recall, and nDCG
at k=5. Lowest reranking latency (~5s), but no quality gain.
Possible cause: Domain mismatch (trained on MS MARCO/web search, not
AWS certification content).

### mxbai: Best MRR, but Recall Collapse

mxbai-rerank-base-v2 achieves the highest MRR (0.965) but loses heavily
on Recall (0.545 at k=5 vs. 0.673 baseline). The reranker aggressively
reorders relevant documents, displacing some.

mxbai-rerank-large-v2 is the worst model: lowest metrics with simultaneously
the highest latency (37s per query). Bigger is not better here.

### Baseline Is Already Very Strong

The Dense Retrieval baseline (MRR 0.955, nDCG 0.937) leaves little headroom
for improvements. This is consistent with Phase 4 results:
E5-large-v2 captures the semantics of AWS documentation very well.

### Latency Is Prohibitive

Even the fastest reranking model (BGE, ~5s) increases query latency by
100x compared to pure Dense Search (~50ms). Qwen3 is at ~15s.
With optimizations (smaller retrieve_k, faster GPU, quantization) 1-2s
would be achievable, but that requires additional GPU infrastructure.

## Decision

**Winner: None (no reranking)**

Rationale:
- Baseline is already strong (MRR 0.955, nDCG 0.937)
- Qwen3 delivers moderate improvements (+1.3% nDCG, +2.8% Precision at k=5)
- But: ~15s latency per query (100x slower than baseline)
- GPU dependency for the reranking step
- Cost-benefit ratio does not justify the complexity

**Note for other corpora:** With weaker-ranking embedding models
or heterogeneous corpora, reranking can show significantly stronger improvements.
Qwen3-Reranker-0.6B would be the recommended choice. The infrastructure
remains available in the codebase.

## Output

`BASELINE_RERANKING` = **`none`** (no reranking, Dense Retrieval is sufficient)

Frozen configuration for Phase 6:
- `BASELINE_CHUNKING` = `recursive_1024_100`
- `BASELINE_EMBEDDING` = `intfloat/e5-large-v2` (1024d)
- `BASELINE_VECTOR_DB` = `qdrant`
- `BASELINE_SEARCH` = `dense`
- `BASELINE_RERANKING` = `none`

## New Code Components (Reusable)

Although no reranking was chosen as the baseline, the infrastructure
remains for future experiments:

- `src/rag_experiments/rerankers/cross_encoder_reranker.py` — sentence-transformers CrossEncoder
- `src/rag_experiments/rerankers/mxbai_reranker.py` — transformers AutoModelForSequenceClassification
- `src/rag_experiments/rerankers/qwen_reranker.py` — transformers AutoModelForCausalLM (yes/no scoring)
- Factory: `create_reranker({'strategy': 'cross_encoder|mxbai|qwen', 'model': ...})`
- Pipeline: `run_eval.py --rerank-model MODEL --rerank-model-type TYPE --retrieve-k K`
- Workflow: `workflows/rerank-eval-pipeline.yaml` (GPU-enabled)
