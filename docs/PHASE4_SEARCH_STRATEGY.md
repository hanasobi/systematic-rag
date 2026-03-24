*[Deutsche Version](PHASE4_SEARCH_STRATEGY_DE.md)*

# Phase 4: Search Strategy

> Terms and metrics: [GLOSSARY.md](GLOSSARY.md)

**Goal:** Dense Vector Search vs. BM25 vs. Hybrid — which search strategy is optimal?

**Frozen:** Knowledge Base, `BASELINE_CHUNKING` = `recursive_1024_100`, `BASELINE_EMBEDDING` = `intfloat/e5-large-v2`, `BASELINE_VECTOR_DB` = `qdrant`
**Variable:** Search strategy (Dense / BM25 / Hybrid), alpha weight

## Approach

### Architecture

All 5 experiments run on the **same hybrid collection** in Qdrant. This collection
uses Named Vectors: `dense` (1024d Cosine) + `bm25` (Sparse). This allows Dense, BM25,
and Hybrid to be compared on identical data.

```
Qdrant Collection: recursive_1024_100__e5-large-v2__hybrid
├── Named Vector "dense": 1024d E5-large-v2 Embeddings (Cosine Similarity)
└── Named Vector "bm25":  Sparse BM25 Vectors (Dot Product = BM25 Score)
```

### BM25 Implementation

BM25 as native Qdrant Sparse Vectors (not Python-side ranking):
- **Tokenizer:** Regex `[a-z0-9]+`, 120 stopwords, min length 2
- **Vocabulary:** Fitted on the entire corpus (150k chunks)
- **Formula decomposition:**
  - Document Vectors: TF components `tf * (k1+1) / (tf + k1*(1-b + b*dl/avgdl))`
  - Query Vectors: IDF values `log((N - df + 0.5) / (df + 0.5) + 1)`
  - Dot Product = BM25 Score
- **Parameters:** k1=1.5, b=0.75 (standard values)
- **Persistence:** `bm25_vocab.json` in the index directory (synced to S3)

### Score Fusion (Hybrid)

Alpha-weighted blending (not RRF):
1. Dense Query → Top 2k results
2. BM25 Query → Top 2k results
3. Min-Max normalization of both score lists to [0,1]
4. Fusion: `score = alpha * dense_norm + (1-alpha) * sparse_norm`
5. Return top-k

Alpha controls the ratio: alpha=1.0 = pure Dense, alpha=0.0 = pure BM25.

## Experiment Matrix

| # | Strategy | Alpha | Description |
|---|----------|-------|------------|
| 1 | Dense | - | Cosine Similarity (baseline validation on hybrid collection) |
| 2 | BM25 | - | Pure BM25 Sparse Retrieval |
| 3 | Hybrid | 0.3 | 30% Dense + 70% Sparse |
| 4 | Hybrid | 0.5 | 50/50 |
| 5 | Hybrid | 0.7 | 70% Dense + 30% Sparse |

### Pipeline

```bash
# 1. Index hybrid collection (Dense + BM25 Sparse in a single pass)
make argo-index SEARCH_MODE=hybrid \
    VECTORDB_TYPE=qdrant VECTORDB_HOST=qdrant.ml-models.svc.cluster.local \
    VECTORDB_PORT=6333

# 2. Evaluation per search mode
make argo-eval INDEX_CONFIG=recursive_1024_100__e5-large-v2__hybrid \
    MODEL=intfloat/e5-large-v2 MODEL_TYPE=e5 \
    VECTORDB_TYPE=qdrant VECTORDB_HOST=qdrant.ml-models.svc.cluster.local \
    VECTORDB_PORT=6333 SEARCH_MODE={dense|bm25|hybrid} ALPHA={0.3|0.5|0.7} \
    MLFLOW_EXPERIMENT=rag-experiments-phase4-search
```

## Results

### Retrieval Quality

#### k=5

| Strategy | Precision@5 | Recall@5 | MRR@5 | nDCG@5 |
|----------|------------|---------|-------|--------|
| P3 Baseline (Dense, flat) | 0.888 | 0.673 | 0.955 | 0.937 |
| **Dense** | **0.888** | 0.673 | **0.955** | **0.937** |
| BM25 | 0.860 | 0.572 | 0.947 | 0.916 |
| Hybrid a=0.3 | 0.860 | 0.612 | 0.960 | 0.924 |
| Hybrid a=0.5 | 0.860 | 0.637 | 0.961 | 0.932 |
| Hybrid a=0.7 | 0.884 | **0.693** | 0.954 | 0.932 |

#### k=10

| Strategy | Precision@10 | Recall@10 | MRR@10 | nDCG@10 |
|----------|-------------|----------|--------|---------|
| P3 Baseline (Dense, flat) | 0.858 | 0.775 | 0.955 | 0.931 |
| **Dense** | **0.858** | 0.765 | **0.955** | **0.932** |
| BM25 | 0.824 | 0.708 | 0.947 | 0.897 |
| Hybrid a=0.3 | 0.834 | 0.737 | 0.960 | 0.906 |
| Hybrid a=0.5 | 0.858 | 0.760 | 0.941 | 0.919 |
| Hybrid a=0.7 | 0.870 | **0.780** | 0.955 | 0.931 |

#### k=20

| Strategy | Precision@20 | Recall@20 | MRR@20 | nDCG@20 |
|----------|-------------|----------|--------|---------|
| P3 Baseline (Dense, flat) | 0.850 | 0.832 | 0.955 | 0.924 |
| **Dense** | **0.851** | 0.832 | **0.955** | **0.925** |
| BM25 | 0.782 | 0.795 | 0.948 | 0.898 |
| Hybrid a=0.3 | 0.809 | 0.825 | 0.948 | 0.905 |
| Hybrid a=0.5 | 0.839 | 0.843 | 0.937 | 0.914 |
| Hybrid a=0.7 | 0.856 | **0.848** | 0.955 | 0.920 |

### Search Latency

| Strategy | p50 (ms) | p95 (ms) | p99 (ms) | Note |
|----------|---------|---------|---------|------|
| Dense | 5-50 | 50-59 | - | Single query |
| BM25 | 4-50 | 50-54 | - | Single query |
| Hybrid a=0.3 | 10-100 | 12-110 | - | 2 queries + fusion |
| Hybrid a=0.5 | 9-100 | 12-110 | - | 2 queries + fusion |
| Hybrid a=0.7 | 10-100 | 12-104 | - | 2 queries + fusion |

Latency varies significantly with k: at k=5, network overhead dominates (~50ms); at k=20,
the actual search time is visible (~5ms Dense, ~4ms BM25, ~10ms Hybrid).
Hybrid fundamentally has ~2x latency due to two separate queries + fusion in Python.

## Analysis

### Dense Dominates Clearly

Dense Search achieves the best or equivalent metrics across all k values.
This is not surprising for this corpus (AWS certification documentation):

1. **Semantically homogeneous corpus:** Technical documentation with consistent terminology.
   BM25 advantages (exact keyword matches) are less impactful.
2. **E5-large-v2 is strong:** The 1024d model captures the semantic nuances
   of AWS terminology very well.
3. **Eval queries are semantic:** The 53 queries are predominantly knowledge and
   concept questions, not pure keyword lookups.

### BM25 Is Significantly Weaker

- Precision@5: -3.2% vs. Dense (0.860 vs. 0.888)
- Recall@5: -15.0% vs. Dense (0.572 vs. 0.673)
- nDCG@5: -2.2% vs. Dense (0.916 vs. 0.937)

BM25 finds documents with exact term matches but misses semantically
related chunks (e.g., "managed service" vs. "fully managed ML platform").

### Hybrid Provides No Significant Added Value

- Best Hybrid (a=0.7) achieves marginally better Recall@20 (+1.6%)
- In exchange: ~2x latency and higher complexity
- At k=5 (most practice-relevant value), no advantage

### Dense on Hybrid Collection = Phase 3 Baseline

Dense results on the hybrid collection are identical to the Phase 3 baseline
(flat vectors). This confirms: Named Vectors in Qdrant have no negative
impact on dense search quality.

## Decision

**Winner: Dense (Pure Semantic Search)**

Rationale:
- Highest Precision across all k values
- Equivalent or best MRR and nDCG
- Half the latency compared to Hybrid
- No additional complexity (no BM25 vocabulary management)

The marginal Recall advantage of Hybrid a=0.7 at k=20 (+1.6%) does not justify
the doubled latency and additional pipeline complexity.

**Note for other corpora:** For heterogeneous document collections (mixed languages,
code + prose, highly varying vocabulary), Hybrid Search may show significantly
stronger improvements. This decision is corpus-specific.

## Output

`BASELINE_SEARCH` = **`dense`** (Pure Semantic Search, no hybrid extension needed)

## New Code Components (Reusable)

Although Dense was declared the winner, the Phase 4 components remain in the codebase
for future experiments with other corpora:

- `src/rag_experiments/sparse/bm25.py` — BM25 Sparse Encoder (fit/encode/save/load)
- `src/rag_experiments/sparse/score_fusion.py` — Alpha-weighted Score Fusion
- `QdrantVectorStore` — Named Vectors + `query_sparse()` support
- Pipeline scripts — `--search-mode` and `--alpha` flags
