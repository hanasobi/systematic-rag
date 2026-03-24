*[Deutsche Version](PHASE3_VECTORDB_DE.md)*

# Phase 3: Vector Database

> Terms and metrics: [GLOSSARY.md](GLOSSARY.md)

**Goal:** Find the best self-hosted vector DB for our use case.

**Frozen:** Knowledge Base, `BASELINE_CHUNKING` = `recursive_1024_100`, `BASELINE_EMBEDDING` = `intfloat/e5-large-v2`
**Variable:** Vector Database Engine
**Mode:** Server (all DBs as StatefulSet on EKS, same hardware)

## Experiment Matrix

| # | DB | Version | HNSW | Port(s) |
|---|-----|---------|------|---------|
| 1 | ChromaDB | 1.5.5 | default | 8000 |
| 2 | Qdrant | 1.13.2 | default | 6333, 6334 (gRPC) |
| 3 | Weaviate | 1.28.4 | default | 8080, 50051 (gRPC) |

All DBs ran as a **single StatefulSet** (1 replica) on the same EKS node type
(`cpu-compute`), with identical PVC (20Gi, gp3) and identical resource limits
(Request: 2Gi/500m, Limit: 4Gi/2 CPU).

Same index: `recursive_1024_100__e5-large-v2` (150k chunks, 1024d vectors).

## Infrastructure

### Architecture

```
EKS Cluster (my-eks-cluster)
└── Namespace: ml-models
    ├── StatefulSet: {chromadb|qdrant|weaviate}  (sequential, not concurrent)
    │   ├── PVC: 20Gi (gp3)
    │   └── Service: ClusterIP
    ├── Argo Workflow: indexing-pipeline  → writes to running server
    └── Argo Workflow: eval-pipeline     → queries running server
```

### Workflow per DB

```
1. kubectl apply  (deploy StatefulSet)
2. make argo-index (load chunks + embeddings from S3, index into server)
3. make argo-eval  (evaluate 53 queries × k=5,10,20 against server)
4. Download results from S3
5. kubectl delete  (tear down StatefulSet)
6. Next DB
```

### Manifests

- `k8s/vectordbs/chromadb.yaml` — ChromaDB StatefulSet + Service
- `k8s/vectordbs/qdrant.yaml` — Qdrant StatefulSet + Service
- `k8s/vectordbs/weaviate.yaml` — Weaviate StatefulSet + Service

## Results

### Retrieval Quality

#### k=5

| DB | Precision@5 | Recall@5 | MRR@5 | nDCG@5 |
|----|------------|---------|-------|--------|
| ChromaDB | 0.888 | 0.673 | 0.945 | 0.935 |
| Qdrant | 0.888 | 0.673 | 0.955 | 0.937 |
| Weaviate | 0.888 | 0.673 | 0.955 | 0.937 |

#### k=10

| DB | Precision@10 | Recall@10 | MRR@10 | nDCG@10 |
|----|-------------|----------|--------|---------|
| ChromaDB | 0.862 | 0.785 | 0.945 | 0.930 |
| Qdrant | 0.858 | 0.775 | 0.955 | 0.931 |
| Weaviate | 0.860 | 0.790 | 0.955 | 0.932 |

#### k=20

| DB | Precision@20 | Recall@20 | MRR@20 | nDCG@20 |
|----|-------------|----------|--------|---------|
| ChromaDB | 0.856 | 0.838 | 0.945 | 0.924 |
| Qdrant | 0.850 | 0.832 | 0.955 | 0.924 |
| Weaviate | 0.850 | 0.832 | 0.955 | 0.924 |

**Conclusion:** Retrieval quality is practically identical across all three DBs. This is
expected — same embeddings, same chunks, same HNSW algorithm. Minimal differences in
Recall/Precision stem from numerical rounding differences in cosine distance computation.

### Search Latency

| k | ChromaDB (ms) | Qdrant (ms) | Weaviate (ms) |
|---|:-------------:|:-----------:|:-------------:|
| 5 | p50=4.65, mean=4.65 | p50=49.61, mean=49.78 | **p50=3.55, mean=3.55** |
| 10 | p50=5.17, mean=5.22 | p50=49.44, mean=50.23 | **p50=4.35, mean=4.37** |
| 20 | p50=6.17, mean=6.17 | p50=4.90, mean=9.21 | **p50=6.37, mean=6.34** |

#### Detailed Latency Distribution

**ChromaDB:**

| k | p50 | p95 | p99 | mean |
|---|-----|-----|-----|------|
| 5 | 4.65 | 4.93 | 5.06 | 4.65 |
| 10 | 5.17 | 5.63 | 5.94 | 5.22 |
| 20 | 6.17 | 6.48 | 6.63 | 6.17 |

**Qdrant:**

| k | p50 | p95 | p99 | mean |
|---|-----|-----|-----|------|
| 5 | 49.61 | 49.98 | 54.60 | 49.78 |
| 10 | 49.44 | 59.27 | 59.55 | 50.23 |
| 20 | 4.90 | 50.11 | 51.86 | 9.21 |

**Weaviate:**

| k | p50 | p95 | p99 | mean |
|---|-----|-----|-----|------|
| 5 | 3.55 | 3.88 | 3.90 | 3.55 |
| 10 | 4.35 | 4.72 | 5.01 | 4.37 |
| 20 | 6.37 | 6.99 | 7.37 | 6.34 |

## Analysis

### Latency Behavior

**Weaviate** shows the lowest and most consistent latency:
- 3.5ms at k=5 to 6.3ms at k=20
- Very tight distribution (p50 ≈ mean, p95 only ~10% above p50)
- Linear increase with k — expected behavior

**ChromaDB** is close behind:
- 4.6ms at k=5 to 6.2ms at k=20
- Also very consistent and linear

**Qdrant** has an anomaly:
- k=20 is fast (p50=4.9ms), but k=5 and k=10 show a ~50ms floor
- The anomaly is consistent (reproducible, independent of query order)
- Even after warmup (all queries with max(k) beforehand), the effect persists
- Since ChromaDB and Weaviate over the same network path (same namespace,
  same node type) show no such anomaly, it is Qdrant-specific
- Possible cause: Internal batching/buffering for small response payloads

### Why Quality Is Identical

All three DBs use the same HNSW algorithm with default parameters.
With identical input data (same embeddings, same chunks), HNSW delivers
deterministically the same nearest neighbors. Minimal differences in MRR
(ChromaDB 0.945 vs. Qdrant/Weaviate 0.955) may arise from differences in
cosine distance implementation (Float32 rounding, SIMD optimizations).

### Methodological Note

The experiments ran with **HNSW default parameters** for all three DBs.
A separate HNSW parameter search (ef_construction, M) was not conducted,
since retrieval quality is already practically identical at defaults. HNSW tuning
would primarily affect indexing speed and memory consumption, less so search
latency at 150k chunks (well below the scaling limit of HNSW).

### Lessons Learned

**1. Systematic benchmarking uncovers the unexpected.**
The Qdrant latency anomaly (~50ms floor at k=5/k=10) would not have been
noticed without a controlled comparison under identical conditions. In an
ad-hoc setup, one might have accepted the 50ms as "normal". Only the direct
comparison with ChromaDB and Weaviate (same namespace, same node type, same data)
made it clear that this is Qdrant-specific behavior.

**2. Performance alone is not sufficient as a decision criterion.**
When all candidates meet the minimum requirements (here: retrieval quality
identical, latency in the single-digit ms range), other aspects become more
important: feature maturity (Hybrid Search, Metadata Filtering), flexibility
(Replicas, Sharding), and compatibility with the next phases. The latency
winner (Weaviate) was ruled out due to slow indexing. The runner-up (ChromaDB)
due to missing features. The best overall rating went to Qdrant — despite the
latency anomaly.

**3. Results are dataset- and scale-dependent.**
Our dataset (150k chunks, 53 queries) is small. With significantly larger datasets
(millions of vectors), the ratios could shift — HNSW parameters become more
relevant, memory consumption and indexing speed gain more weight, and latency
differences can amplify or reverse. The right DB depends on the specific use
case: data volume, query patterns, scaling requirements, and which features
you actually need.

## Decision

**Winner: Qdrant**

Pure latency performance favors ChromaDB/Weaviate, but the decision also
considers feature maturity and requirements of the next phases:

- **Hybrid Search (Phase 4)**: Qdrant has native Sparse+Dense support (since v1.7,
  battle-tested). ChromaDB only added Sparse Vector support in November 2025 —
  still very fresh. Weaviate has native Hybrid Search but was ruled out due to
  indexing speed.
- **Metadata Filtering**: Qdrant offers the most powerful filtering —
  arbitrarily nested conditions, `text_match`, `geo_filter`, `is_null`,
  explicitly configurable payload indexing. Relevant for cert filtering
  (`cert_SAA-C03`, `cert_MLA-C01`) and future extensions.
- **Scaling**: Qdrant supports sharding and replicas out-of-the-box.
  ChromaDB is single-node without replication.
- **Indexing Speed**: Qdrant and ChromaDB are both fast.
  Weaviate was significantly slower — a disadvantage for iterative experiments.
- **Latency Anomaly**: Qdrant shows a ~50ms floor at k=5/k=10 that
  needs further investigation. At k=20, Qdrant is at p50=4.9ms, on par
  with ChromaDB/Weaviate. The anomaly could be resolved with config tuning
  or a version update.
- **Quality**: Identical across all three DBs.

## Output

`BASELINE_VECTOR_DB` = **Qdrant** (Server mode, Default HNSW)

Frozen configuration for Phase 4:
- Chunking: `recursive_1024_100`
- Embedding: `intfloat/e5-large-v2`
- Vector DB: Qdrant (Server, Port 6333)
- Index: `recursive_1024_100__e5-large-v2`

---

## Reproduction

### Prerequisites

- EKS Cluster with namespace `ml-models`
- Node group `cpu-compute` with tolerations
- StorageClass `gp3`
- Argo Workflows installed
- Docker image built and pushed to ECR
- Chunks + Embeddings in S3 (from Phase 1+2)

### Build Docker Image

```bash
make docker-build docker-push
```

### ChromaDB

```bash
# 1. Deploy
make k8s-deploy-vectordb VECTORDB_TYPE=chromadb

# 2. Index
make argo-index \
    VECTORDB_TYPE=chromadb \
    VECTORDB_HOST=chromadb.ml-models.svc.cluster.local \
    VECTORDB_PORT=8000

# 3. Evaluation
make argo-eval \
    VECTORDB_TYPE=chromadb \
    VECTORDB_HOST=chromadb.ml-models.svc.cluster.local \
    VECTORDB_PORT=8000 \
    MLFLOW_EXPERIMENT=phase3-vectordb

# 4. Download results
aws s3 sync s3://my-rag-experiments/data/evaluation/results/ \
    data/evaluation/results/

# 5. Teardown
make k8s-teardown-vectordb VECTORDB_TYPE=chromadb
```

### Qdrant

```bash
# 1. Deploy
make k8s-deploy-vectordb VECTORDB_TYPE=qdrant

# 2. Index
make argo-index \
    VECTORDB_TYPE=qdrant \
    VECTORDB_HOST=qdrant.ml-models.svc.cluster.local \
    VECTORDB_PORT=6333

# 3. Evaluation
make argo-eval \
    VECTORDB_TYPE=qdrant \
    VECTORDB_HOST=qdrant.ml-models.svc.cluster.local \
    VECTORDB_PORT=6333 \
    MLFLOW_EXPERIMENT=phase3-vectordb

# 4. Download results
aws s3 sync s3://my-rag-experiments/data/evaluation/results/ \
    data/evaluation/results/

# 5. Teardown
make k8s-teardown-vectordb VECTORDB_TYPE=qdrant
```

### Weaviate

```bash
# 1. Deploy
make k8s-deploy-vectordb VECTORDB_TYPE=weaviate

# 2. Index
make argo-index \
    VECTORDB_TYPE=weaviate \
    VECTORDB_HOST=weaviate.ml-models.svc.cluster.local \
    VECTORDB_PORT=8080

# 3. Evaluation
make argo-eval \
    VECTORDB_TYPE=weaviate \
    VECTORDB_HOST=weaviate.ml-models.svc.cluster.local \
    VECTORDB_PORT=8080 \
    MLFLOW_EXPERIMENT=phase3-vectordb

# 4. Download results
aws s3 sync s3://my-rag-experiments/data/evaluation/results/ \
    data/evaluation/results/

# 5. Teardown
make k8s-teardown-vectordb VECTORDB_TYPE=weaviate
```

### Makefile Reference

All relevant Makefile targets and variables:

```bash
# Variables (with defaults)
VECTORDB_TYPE=chromadb        # chromadb | qdrant | weaviate
VECTORDB_HOST=                # empty = embedded, set = server
VECTORDB_PORT=                # DB-specific (8000/6333/8080)
MLFLOW_EXPERIMENT=            # MLflow experiment name
INDEX_CONFIG=recursive_1024_100__e5-large-v2
MODEL=intfloat/e5-large-v2
MODEL_TYPE=e5
K_VALUES="5 10 20"

# Targets
make k8s-deploy-vectordb      # Deploy StatefulSet
make k8s-teardown-vectordb    # Tear down StatefulSet
make argo-index               # Start indexing workflow
make argo-eval                # Start evaluation workflow
make argo-apply               # Apply WorkflowTemplates to cluster
```
