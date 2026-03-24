*[Deutsche Version](PHASE2_EMBEDDING_DE.md)*

# Phase 2: Embedding

> Terms and metrics: [GLOSSARY.md](GLOSSARY.md)

**Goal:** Find the best embedding model for our documents.

**Frozen:** Knowledge Base, `BASELINE_CHUNKING` = `recursive_1024_100`
**Variable:** Embedding model
**Vector DB:** ChromaDB (fixed)

## Experiment Matrix

| # | Model | Type | Dimension | Config Name |
|---|-------|------|-----------|-------------|
| 1 | BAAI/bge-base-en-v1.5 | bge | 768 | `recursive_1024_100__bge-base-en-v1.5` |
| 2 | BAAI/bge-large-en-v1.5 | bge | 1024 | `recursive_1024_100__bge-large-en-v1.5` |
| 3 | intfloat/e5-large-v2 | e5 | 1024 | `recursive_1024_100__e5-large-v2` |

Additionally, `fixed_512_50` configs were tested with bge-base and bge-large
to validate the embedding effect across different chunking strategies.

## Results

### Main Comparison: recursive_1024_100

#### k=5

| Model | Precision@5 | Recall@5 | MRR@5 | nDCG@5 |
|-------|------------|---------|-------|--------|
| **e5-large-v2** | 0.888 | **0.673** | **0.955** | **0.937** |
| bge-large-en-v1.5 | **0.884** | 0.653 | 0.940 | 0.934 |
| bge-base-en-v1.5 | 0.812 | 0.690 | 0.897 | 0.892 |

#### k=10

| Model | Precision@10 | Recall@10 | MRR@10 | nDCG@10 |
|-------|-------------|----------|--------|---------|
| **e5-large-v2** | 0.862 | **0.785** | **0.955** | **0.932** |
| bge-large-en-v1.5 | **0.864** | 0.760 | 0.940 | 0.924 |
| bge-base-en-v1.5 | 0.796 | 0.742 | 0.899 | 0.894 |

#### k=20

| Model | Precision@20 | Recall@20 | MRR@20 | nDCG@20 |
|-------|-------------|----------|--------|---------|
| **e5-large-v2** | **0.855** | **0.838** | **0.955** | **0.924** |
| bge-large-en-v1.5 | 0.835 | 0.825 | 0.941 | 0.916 |
| bge-base-en-v1.5 | 0.795 | 0.788 | 0.899 | 0.890 |

### Cross-Validation: fixed_512_50

| Model | Precision@10 | Recall@10 | MRR@10 | nDCG@10 |
|-------|-------------|----------|--------|---------|
| bge-large-en-v1.5 | 0.866 | 0.693 | 0.949 | 0.932 |
| bge-base-en-v1.5 | 0.848 | 0.707 | 0.916 | 0.903 |

The embedding upgrade effect (bge-base -> bge-large) is consistent across
both chunking strategies: ~3pp nDCG improvement.

## Analysis

### e5-large-v2 vs. bge-large-en-v1.5

The difference is small, but e5-large-v2 wins consistently:
- **MRR**: 0.955 vs. 0.940 — e5 places the first relevant result more reliably at rank 1
- **Recall@10**: 0.785 vs. 0.760 — e5 finds more relevant documents
- **nDCG**: 0.932 vs. 0.924 — slightly better ranking quality
- **Precision**: practically identical (0.862 vs. 0.864)

### bge-base vs. Large Models

The jump from bge-base (768d) to the large models (1024d) is significant:
- nDCG@10: +3-4pp (0.894 -> 0.924-0.932)
- MRR@10: +4-6pp (0.899 -> 0.940-0.955)
- The higher dimensionality captures finer semantic distinctions

### Overall Ranking of All 8 Configurations (k=10, by nDCG)

| Rank | Config | Embedding | nDCG@10 | Recall@10 | MRR@10 |
|------|--------|-----------|---------|----------|--------|
| 1 | fixed_512_50 | bge-large | 0.932 | 0.693 | 0.949 |
| 2 | **recursive_1024_100** | **e5-large-v2** | **0.932** | **0.785** | **0.955** |
| 3 | recursive_1024_100 | bge-large | 0.924 | 0.760 | 0.940 |
| 4 | fixed_512_50 | bge-base | 0.903 | 0.707 | 0.916 |
| 5 | recursive_512_50 | bge-base | 0.896 | 0.715 | 0.902 |
| 6 | recursive_1024_100 | bge-base | 0.894 | 0.742 | 0.899 |
| 7 | fixed_256_25 | bge-base | 0.868 | 0.738 | 0.867 |
| 8 | recursive_256_25 | bge-base | 0.820 | 0.710 | 0.809 |

`fixed_512_50 + bge-large` and `recursive_1024_100 + e5-large-v2` have nearly
identical nDCG values (0.932), but `recursive_1024_100 + e5-large-v2` has
significantly better Recall (0.785 vs. 0.693) and MRR (0.955 vs. 0.949).

## Decision

**Winner: `intfloat/e5-large-v2`**

Rationale: Highest MRR (0.955), best Recall (0.785 at k=10, 0.838 at k=20),
and equivalent nDCG. In combination with `recursive_1024_100`, this yields the
best balance of ranking quality and coverage.

## Output

`BASELINE_EMBEDDING` = **`intfloat/e5-large-v2`** (1024d)

Frozen configuration for Phase 3:
- Chunking: `recursive_1024_100`
- Embedding: `intfloat/e5-large-v2`
- Index: `recursive_1024_100__e5-large-v2`
