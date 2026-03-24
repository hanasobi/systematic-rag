*[Deutsche Version](PHASE1_CHUNKING_DE.md)*

# Phase 1: Chunking

> Terms and metrics: [GLOSSARY.md](GLOSSARY.md)

**Goal:** Find the optimal chunking strategy for AWS Certification Docs.

**Frozen:** Knowledge Base (180 Docs), Evaluation Dataset (53 Queries)
**Variable:** Chunking strategy, chunk size, overlap
**Embedding:** BGE-base-en-v1.5 (fixed for all variants)

## Experiment Matrix

| # | Strategy | Chunk Size | Overlap | Config Name | Chunks |
|---|----------|-----------|---------|-------------|--------|
| 1 | recursive | 256 | 25 | `recursive_256_25` | ~564k |
| 2 | recursive | 512 | 50 | `recursive_512_50` | ~112k |
| 3 | recursive | 1024 | 100 | `recursive_1024_100` | ~56k |
| 4 | fixed | 256 | 25 | `fixed_256_25` | ~564k |
| 5 | fixed | 512 | 50 | `fixed_512_50` | ~112k |

## Results

### k=5

| Config | Precision@5 | Recall@5 | MRR@5 | nDCG@5 |
|--------|------------|---------|-------|--------|
| fixed_512_50 | **0.876** | 0.643 | **0.913** | **0.899** |
| recursive_1024_100 | 0.812 | **0.690** | 0.897 | 0.892 |
| recursive_512_50 | 0.792 | 0.612 | 0.902 | 0.906 |
| fixed_256_25 | 0.808 | 0.613 | 0.865 | 0.865 |
| recursive_256_25 | 0.740 | 0.592 | 0.809 | 0.828 |

### k=10

| Config | Precision@10 | Recall@10 | MRR@10 | nDCG@10 |
|--------|-------------|----------|--------|---------|
| fixed_512_50 | **0.848** | 0.707 | **0.916** | **0.903** |
| recursive_1024_100 | 0.796 | **0.742** | 0.899 | 0.894 |
| recursive_512_50 | 0.758 | 0.715 | 0.902 | 0.896 |
| fixed_256_25 | 0.760 | 0.738 | 0.867 | 0.868 |
| recursive_256_25 | 0.714 | 0.710 | 0.809 | 0.820 |

### k=20

| Config | Precision@20 | Recall@20 | MRR@20 | nDCG@20 |
|--------|-------------|----------|--------|---------|
| fixed_512_50 | **0.806** | 0.743 | **0.916** | **0.902** |
| recursive_1024_100 | 0.795 | 0.788 | 0.899 | 0.890 |
| recursive_512_50 | 0.743 | 0.802 | 0.902 | 0.881 |
| fixed_256_25 | 0.739 | 0.788 | 0.867 | 0.864 |
| recursive_256_25 | 0.702 | **0.812** | 0.811 | 0.834 |

## Analysis

### Chunk Size

- **512-token chunks** provide the best balance of Precision and Recall
- **256-token chunks** are too fragmented: lower Precision, MRR, and nDCG
- **1024-token chunks** achieve the best Recall, as more context is captured per chunk

### Strategy

- **Fixed beats Recursive at the same chunk size** in Precision, MRR, and nDCG
- **Recursive has advantages in Recall**, especially with larger chunks (1024)
- The uniform chunk sizes of Fixed produce more consistent embeddings

### MRR Clusters

Clear clustering in MRR: Top 3 (~0.90) vs. Bottom 2 (~0.81-0.87).
The 256-token configs place the first relevant result less reliably.

## Decision

**Winner: `recursive_1024_100`**

The results with BGE-base (768d) were not conclusive: `fixed_512_50` led in most metrics,
but not significantly — and not in Recall.

Hypothesis: Larger chunks (1024 tokens) benefit disproportionately from higher embedding
dimensions (1024d instead of 768d), as more semantic context can be encoded.

To validate this, the top-2 configs were additionally tested with BGE-large (1024d).
Result (see [PHASE2_EMBEDDING.md](PHASE2_EMBEDDING.md)):
- `recursive_1024_100 + bge-large`: nDCG 0.924, Recall 0.760
- `fixed_512_50 + bge-large`: nDCG 0.932, Recall 0.693

With 1024d embeddings, `recursive_1024_100` closed the nDCG gap while retaining the
significant Recall advantage (+6.7pp at k=10). For a RAG system, Recall is critical:
missing documents cannot be compensated downstream, while Precision can be improved
through reranking (Phase 5).

## Output

`BASELINE_CHUNKING` = **`recursive_1024_100`**
