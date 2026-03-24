*[Deutsche Version](EXPERIMENT_PLAN_DE.md)*

# Experiment Plan

Concrete roadmap for all experiments. Each phase optimizes exactly one component,
freezes the result, and forms the baseline for the next phase.

## Current State

**Frozen Baselines:**
- `BASELINE_CHUNKING` = `recursive_1024_100` (Recursive, 1024 Tokens, 100 Overlap)
- `BASELINE_EMBEDDING` = `intfloat/e5-large-v2` (1024 Dimensions)
- `BASELINE_VECTOR_DB` = `qdrant` (Server mode, Default HNSW)
- `BASELINE_SEARCH` = `dense` (Pure Semantic Search)
- `BASELINE_RERANKING` = `none` (no reranking)
- `BASELINE_SYNTHESIS` = `tree_summarize / 0.0` (Prompt: standard or detailed, see Phase 6)
- `BASELINE_LLM` = `GPT-4o-mini` (best cost-quality balance)
- **Phase 8 (End-to-End): Report generated** — Naive synthesis comparison pending (cluster)

**Pipeline Infrastructure (complete):**
- Decoupled 4-Step Pipeline: `run_chunking.py` → `run_embedding.py` → `run_indexing.py` → `run_eval.py`
- Argo WorkflowTemplates for Embedding, Indexing, Evaluation
- S3 as persistent intermediate storage (Chunks → Embeddings → Indexes → Results)
- Docker Image with all dependencies (ECR)
- GPU Node Group for Embedding, CPU Node Groups for Indexing/Evaluation

**Data:**
- Knowledge Base: 180 AWS Certification Docs (PDF + HTML)
- Evaluation Dataset: 53 Queries (`data/evaluation/aws_cert_eval_v1.json`)
- Small Dataset: 4 Docs (for fast iterations)

**Deviation from the original plan (Phase 1+2):**
Phase 1 (Chunking) was conducted with BGE-base (768d). The result was inconclusive:
`fixed_512_50` led in most metrics, but not significantly and not in Recall.
Hypothesis: Higher embedding dimensions (1024d) provide disproportionate advantages
with larger chunks (1024 tokens), as more semantic context can be encoded.
To validate this, the top-2 configs (`fixed_512_50`, `recursive_1024_100`) were additionally
tested with BGE-large (1024d). Result: `recursive_1024_100` closed the gap and was
selected as the winner due to better Recall. Phase 2 then confirmed `e5-large-v2` (also 1024d)
as the best model.

**Methodological note:** Strictly adhering to the sequential layer-by-layer approach
can be counterproductive when interactions between layers exist (here: Chunk Size ×
Embedding Dimension). Some flexibility — targeted cross-testing with inconclusive
results — is more pragmatic than a full grid search over all combinations,
which would require 15 experiments for 5 chunking configs × 3 models alone.

Details: [PHASE1_CHUNKING.md](PHASE1_CHUNKING.md), [PHASE2_EMBEDDING.md](PHASE2_EMBEDDING.md)

---

## Phase 1: Chunking (Blog Post 2)

**Goal:** Find the optimal chunking strategy for AWS Certification Docs.

**Frozen:** Knowledge Base, Evaluation Dataset
**Variable:** Chunking strategy, chunk size, overlap
**Embedding:** BGE-base-en-v1.5 (fixed for all variants)

### Experiment Matrix

| # | Strategy | Chunk Size | Overlap | Config Name |
|---|----------|-----------|---------|-------------|
| 1 | recursive | 256 | 25 | `recursive_256_25` |
| 2 | recursive | 512 | 50 | `recursive_512_50` |
| 3 | recursive | 1024 | 100 | `recursive_1024_100` |
| 4 | fixed | 256 | 25 | `fixed_256_25` |
| 5 | fixed | 512 | 50 | `fixed_512_50` |

### Pipeline per Config

```bash
# 1. Chunking (local)
python scripts/pipeline/run_chunking.py --strategy X --size Y --overlap Z
    → data/processed/chunks/{config_name}/

# 2. Embedding (Argo, GPU)
make argo-embed CHUNKING_CONFIG={config_name} \
    MODEL=BAAI/bge-base-en-v1.5 MODEL_TYPE=bge
    → s3://…/embeddings/{config_name}/bge-base-en-v1.5/

# 3. Indexing (Argo, CPU)
make argo-index CHUNKING_CONFIG={config_name} \
    MODEL_NAME=bge-base-en-v1.5
    → s3://…/indexes/{config_name}__bge-base-en-v1.5/

# 4. Evaluation (Argo, CPU)
make argo-eval INDEX_CONFIG={config_name}__bge-base-en-v1.5 \
    MODEL=BAAI/bge-base-en-v1.5 MODEL_TYPE=bge K_VALUES="5 10 20" \
    MLFLOW_EXPERIMENT="rag-experiments-phase1-chunking"
    → s3://…/evaluation/results/{config_name}__bge-base-en-v1.5_eval.json
```

### Metrics

- Precision@k, Recall@k, MRR, nDCG@k (k=5, 10, 20)
- Broken down by difficulty (easy/medium/hard) and query type (question/statement)
- Embedding latency, search latency

### Decision

Decision profile: `rag-quality` (Recall 40%, Precision 30%, Reliability 20%, Ranking 10%)

### Output

`BASELINE_CHUNKING` = **`recursive_1024_100`**

### Status

- [x] Chunks generated (5 configs × 180 docs)
- [x] Embeddings generated (5 configs × BGE-base)
- [x] Indexed (5 configs)
- [x] Evaluated (5 configs × k=5,10,20)
- [x] Winner determined + baseline frozen

Results: [PHASE1_CHUNKING.md](PHASE1_CHUNKING.md)

---

## Phase 2: Embedding (Blog Post 3)

**Goal:** Find the best embedding model for our docs.

**Frozen:** Knowledge Base, `BASELINE_CHUNKING`
**Variable:** Embedding model
**Vector DB:** ChromaDB (fixed)

### Experiment Matrix

| # | Model | Type | Dimension | Config Name |
|---|-------|------|-----------|-------------|
| 1 | BAAI/bge-large-en-v1.5 | bge | 1024 | `{BASELINE_CHUNKING}__bge-large-en-v1.5` |
| 2 | BAAI/bge-base-en-v1.5 | bge | 768 | `{BASELINE_CHUNKING}__bge-base-en-v1.5` |
| 3 | intfloat/e5-large-v2 | e5 | 1024 | `{BASELINE_CHUNKING}__e5-large-v2` |

Note: All 3 models were compared on `recursive_1024_100` (winner from Phase 1).
Additionally, bge-large was tested on `fixed_512_50` (cross-validation).

### Pipeline per Model

```bash
# Chunks already exist from Phase 1

# 1. Embedding (Argo, GPU)
make argo-embed CHUNKING_CONFIG={BASELINE_CHUNKING} \
    MODEL={model} MODEL_TYPE={type}
    → s3://…/embeddings/{BASELINE_CHUNKING}/{model_name}/

# 2. Indexing (Argo, CPU)
make argo-index CHUNKING_CONFIG={BASELINE_CHUNKING} \
    MODEL_NAME={model_name}
    → s3://…/indexes/{BASELINE_CHUNKING}__{model_name}/

# 3. Evaluation (Argo, CPU)
make argo-eval INDEX_CONFIG={BASELINE_CHUNKING}__{model_name} \
    MODEL={model} MODEL_TYPE={type} K_VALUES="5 10 20" \
    MLFLOW_EXPERIMENT="phase2-embedding"
    → s3://…/evaluation/results/{BASELINE_CHUNKING}__{model_name}_eval.json
```

### Metrics

- Precision@k, Recall@k, MRR, nDCG@k
- Embedding latency (per model)
- Index size (memory consumption)

### Decision

Decision profile: `rag-quality`
Bonus criterion: Embedding latency (at equal quality → faster model preferred)

### Output

`BASELINE_EMBEDDING` = **`intfloat/e5-large-v2`** (1024d)

### Status

- [x] Embeddings generated (3 models on `recursive_1024_100`)
- [x] Indexed (3 models)
- [x] Evaluated (3 models × k=5,10,20)
- [x] Winner determined + baseline frozen

Results: [PHASE2_EMBEDDING.md](PHASE2_EMBEDDING.md)

---

## Phase 3: Vector Database (Blog Post 4)

**Goal:** Best self-hosted vector DB for our use case.

**Frozen:** Knowledge Base, `BASELINE_CHUNKING`, `BASELINE_EMBEDDING`
**Variable:** Vector database engine + HNSW parameters

### Experiment Matrix

| # | DB | Mode | HNSW ef_construct | HNSW M |
|---|-----|------|-------------------|--------|
| 1 | ChromaDB | Server | default | default |
| 2 | Qdrant | Server | 128 | 16 |
| 3 | Qdrant | Server | 256 | 32 |
| 4 | Weaviate | Server | 128 | 16 |

All DBs run as servers on **the same hardware** (fair latency comparison).

### Infrastructure Prerequisite

- StatefulSets for ChromaDB, Qdrant, Weaviate (each as server)
- Snapshot restore via InitContainer (DB-specific)
- Same node class for all DBs

### Metrics

- Search latency: p50, p95, p99 (over N repetitions)
- Recall@k (should be identical with the same index, validates correctness)
- Memory consumption (RSS)
- Indexing speed

### Decision

Decision profile: `vectorstore-comparison` (Latency 50%, Quality 30%, Reliability 20%)

### Output

`BASELINE_VECTOR_DB` = **Qdrant** (Server mode, Default HNSW)

### Status

- [x] StatefulSets created (ChromaDB, Qdrant, Weaviate)
- [x] Indexed (150k chunks per DB)
- [x] Latency benchmarks run (53 queries × k=5,10,20)
- [x] Winner determined + baseline frozen

Results: [PHASE3_VECTORDB.md](PHASE3_VECTORDB.md)

---

## Phase 4: Search Strategy (Blog Post 5)

**Goal:** Vector Search vs. BM25 vs. Hybrid.

**Frozen:** KB, Chunking, Embedding, Vector DB
**Variable:** Search strategy, Hybrid alpha

### Experiment Matrix

| # | Strategy | Details |
|---|----------|---------|
| 1 | Pure Vector (Semantic) | Cosine Similarity |
| 2 | BM25 (Keyword) | Sparse Retrieval |
| 3 | Hybrid α=0.3 | 30% Semantic, 70% Keyword |
| 4 | Hybrid α=0.5 | 50/50 |
| 5 | Hybrid α=0.7 | 70% Semantic, 30% Keyword |

### Metrics

- Precision@k, Recall@k, MRR, nDCG@k
- Broken down by query type: factual questions vs. concept questions vs. term lookup
- Search latency

### Output

`BASELINE_SEARCH` = **`dense`** (Pure Semantic Search)

### Status

- [x] BM25 Sparse Encoder implemented (TDD, 34 tests)
- [x] Score Fusion implemented (TDD, 21 tests)
- [x] QdrantVectorStore Hybrid extension (Named Vectors, 13 tests)
- [x] Hybrid collection indexed (150k chunks, Dense + BM25 Sparse)
- [x] 5 experiments evaluated (Dense, BM25, Hybrid a=0.3/0.5/0.7)
- [x] Winner determined + baseline frozen

Results: [PHASE4_SEARCH_STRATEGY.md](PHASE4_SEARCH_STRATEGY.md)

---

## Phase 5: Reranking (Blog Post 6)

**Goal:** Whether and which reranking provides the greatest quality gain.

**Frozen:** KB, Chunking, Embedding, Vector DB, Search Strategy
**Variable:** Reranking model
**Over-Retrieval:** retrieve_k=100, evaluated at k=5, 10, 20

**Apache 2.0 licensed models only.** Jina Reranker v3 (CC-BY-NC 4.0) deliberately excluded.

### Experiment Matrix

| # | Strategy | Model | Params | Architecture |
|---|----------|--------|--------|-------------|
| 1 | None (Baseline) | - | - | - |
| 2 | Cross-Encoder | BAAI/bge-reranker-v2-m3 | 568M | XLMRoberta Seq.Class. |
| 3 | Seq-Cls (generative) | michaelfeil/mxbai-rerank-base-v2-seq | 0.5B | Qwen2 Seq.Class. |
| 4 | Seq-Cls (generative) | michaelfeil/mxbai-rerank-large-v2-seq | 1.5B | Qwen2 Seq.Class. |
| 5 | LLM-based | Qwen/Qwen3-Reranker-0.6B | 0.6B | Qwen3 CausalLM |

All models fit on T4 (16 GB VRAM).

### Pipeline

```bash
# No new indexing needed — reranking is an eval-time step

# Baseline (no reranking, validates Phase 4 result)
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

### Metrics

- nDCG@k, MRR (ranking quality)
- Precision@k, Recall@k
- 3-way latency: search_ms, rerank_ms, total_ms (search + rerank)
- Latency percentiles: p50, p95, p99

### Output

`BASELINE_RERANKING` = **none** (no reranking)

### Result

Qwen3-Reranker-0.6B is the only model delivering consistent improvements
(Precision +2.8%, Recall +5.5%, nDCG +1.3% at k=5), but with ~15s latency
per query (retrieve_k=100, T4 GPU). The other models degrade metrics or
deliver even higher latency (mxbai-large: 37s).

**Decision:** No reranking. The baseline is already strong (MRR 0.955,
nDCG 0.937) and the moderate quality gain does not justify the GPU
dependency and latency. The reranking infrastructure remains available
for later production optimization.

### Status

- [x] Reranker implementations (CrossEncoder, Mxbai, Qwen)
- [x] Factory + Eval Pipeline integration
- [x] Workflow YAML + Makefile
- [x] GPU Node Group scaled up
- [x] 5 experiments conducted
- [x] GPU Node Group scaled down
- [x] Results analyzed
- [x] Baseline frozen: BASELINE_RERANKING = none

---

## Phase 6: Response Synthesis (Blog Post 7)

**Goal:** Optimal synthesis mode and prompt.

**Frozen:** Entire retrieval pipeline
**Variable:** Synthesis mode, prompt, temperature
**LLM:** GPT-4o-mini as fixed reference (LLM comparison comes in Phase 7)

### Experiment Matrix

| # | Mode | Temperature | Prompt Variant |
|---|------|------------|----------------|
| 1 | tree_summarize | 0.0 | Standard |
| 2 | refine | 0.0 | Standard |
| 3 | compact | 0.0 | Standard |
| 4 | tree_summarize | 0.3 | Standard |
| 5 | tree_summarize | 0.0 | Concise |
| 6 | tree_summarize | 0.0 | Detailed |

### Metrics

Embedding-based (deterministic, no additional LLM call):
- Answer Relevance (Embedding Cosine Similarity: Query vs Response)
- Hallucination Score (Per-sentence embedding vs source chunks)
- Source Attribution (Embedding Response vs source chunks)

Rule-based:
- Keyword Coverage (must_contain_keywords from eval dataset, custom metric)
- Length Appropriateness (Gaussian Decay)

Operational:
- Token consumption, API costs (CostTracker), synthesis latency

Not used: Faithfulness (LLM-as-Judge) — implemented, but deferred in Phase 6
in favor of deterministic metrics. See PHASE6_SYNTHESIS.md.

### Output

`BASELINE_SYNTHESIS` = **`tree_summarize / 0.0`**

Prompt variant depending on use case:
- **Standard prompt**: Safest choice (3/3 negative tests passed, Keyword Cov. 0.791)
- **Detailed prompt**: Maximum answer quality (Keyword Cov. 0.878, but BigQuery hallucination)

### Result

tree_summarize is the only mode that reliably rejects out-of-scope queries.
refine and compact hallucinate on BigQuery (parametric LLM knowledge instead of context).
Temperature has no measurable effect (0.0 vs 0.3 practically identical).
Detailed prompt delivers +11% Keyword Coverage over Standard.

### Status

- [x] Feature branch created
- [x] Temperature support in ResponseSynthesizer
- [x] Prompt variants (standard/concise/detailed)
- [x] Synthesis Eval Pipeline script + tests
- [x] Glossary updated
- [x] Argo Workflow YAML
- [x] Makefile target
- [x] 6 experiments conducted
- [x] Results analyzed
- [x] Baseline frozen: BASELINE_SYNTHESIS = tree_summarize / 0.0

Results: [PHASE6_SYNTHESIS.md](PHASE6_SYNTHESIS.md)

---

## Phase 7: LLM Shootout (Blog Post 8)

**Goal:** Self-hosted LLM vs. API — quality, cost, latency.

**Frozen:** Entire pipeline including synthesis mode (tree_summarize / 0.0)
**Variable:** LLM model + hosting

### Experiment Matrix (planned vs. actual)

| # | Model (planned) | Actually deployed | Category | Hosting | Node Group | Quantization |
|---|----------------|-------------------|----------|---------|------------|-------------|
| 1 | GPT-4o-mini | gpt-4o-mini | API Baseline | OpenAI API | - | - |
| 2 | GPT-4o | gpt-4o | API Ceiling | OpenAI API | - | - |
| 3 | Qwen3-8B-Instruct | Qwen/Qwen3-8B | Small | vLLM | gpu-vllm (L4) | BF16 |
| 4 | Phi-4-reasoning (14B) | stelterlab/phi-4-AWQ | Small | vLLM | gpu-vllm (L4) | AWQ-INT4 |
| 5 | Ministral-8B-Instruct | mistralai/Ministral-8B-Instruct-2410 | Small | vLLM | gpu-vllm (L4) | BF16 |
| 6 | Gemma-3-27B-IT | ISTA-DASLab/gemma-3-27b-it-GPTQ-4b-128g | Mid | vLLM | gpu-vllm-mid (L40S) | GPTQ-INT4 |
| 7 | Qwen3-32B-Instruct | Qwen/Qwen3-32B-AWQ | Mid | vLLM | gpu-vllm-mid (L40S) | AWQ |
| 8 | Llama-3.3-70B-Instruct | ~~not conducted~~ | Large | vLLM | gpu-vllm-large | - |

**Deviations from plan:**
- **Phi-4:** BF16 (28GB) exceeds L4 (24GB) → AWQ variant (`stelterlab/phi-4-AWQ`)
- **Gemma-3-27B:** BF16 (54GB) exceeds L40S (48GB), TorchAO-AWQ (`pytorch/...`) incompatible with vLLM v0.14 → GPTQ variant
- **Qwen3-32B:** BF16 (64GB) exceeds L40S → official AWQ variant
- **Llama-3.3-70B:** Not conducted — no g5.12xlarge capacity in eu-central-1

### GPU Infrastructure

| Node Group | Instance | GPU | VRAM | Price/h | For |
|------------|---------|-----|------|---------|-----|
| gpu-vllm | g6.xlarge | 1x L4 | 24GB | ~$0.98 | 8B/14B models |
| gpu-vllm-mid | g6e.xlarge | 1x L40S | 48GB | ~$1.86 | 27B/32B (quantized) |
| gpu-vllm-large | g5.12xlarge | 4x A10G | 96GB | ~$7.09 | 70B-Q4 (TP=4) — not used |

### Metrics

- All synthesis metrics (Answer Relevance, Keyword Coverage, Hallucination, Source Attribution)
- Faithfulness (LLM-as-Judge, Claude Haiku 4.5 as evaluator)
- Latency: avg, p50, p95, p99
- Costs: API token costs vs. GPU-Time costs (gpu_hours * hourly_rate)
- Quality Composite Score (weighted mix of all metrics)
- Cost Efficiency (Quality / Cost)

### Result

**Quality Ranking:**

| Rank | Model | Quality Score | Answer Rel. | Keyword Cov. | Halluc. | Faithfulness |
|------|-------|--------------|-------------|-------------|---------|-------------|
| 1 | Qwen3-32B-AWQ | 0.862 | 0.884 | 0.929 | 0.779 | 0.98 |
| 2 | Qwen3-8B | 0.861 | 0.888 | 0.912 | 0.779 | 1.00 |
| 3 | Phi-4-AWQ | 0.853 | 0.901 | 0.869 | 0.754 | 0.96 |
| 4 | GPT-4o-mini | 0.834 | 0.904 | 0.779 | 0.758 | 0.98 |
| 5 | Gemma-3-27B GPTQ | 0.810 | 0.879 | 0.727 | 0.775 | 0.98 |
| 6 | Ministral-8B | 0.766 | 0.864 | 0.585 | 0.789 | 0.96 |
| 7 | GPT-4o | 0.762 | 0.852 | 0.596 | 0.775 | 0.92 |

**Latency (Avg ms):**

| Model | Avg | p50 | p95 | p99 |
|-------|-----|-----|-----|-----|
| GPT-4o | 817 | 708 | 1384 | 1592 |
| Gemma-3-27B GPTQ | 1514 | 1517 | 1978 | 2333 |
| GPT-4o-mini | 2130 | 2022 | 3278 | 4238 |
| Ministral-8B | 2258 | 1560 | 5728 | 9061 |
| Phi-4 AWQ | 5643 | 4966 | 9521 | 10266 |
| Qwen3-32B AWQ | 10335 | 9334 | 15240 | 22309 |
| Qwen3-8B | 21529 | 19605 | 36595 | 51467 |

**Recommendations:**
- **Quality-First:** Qwen3-32B-AWQ (Quality 0.862, Keyword Cov. 0.929)
- **Cost-First:** GPT-4o-mini (Quality 0.834, $0.013)
- **Balanced:** GPT-4o-mini (Quality 0.834, $0.013)
- **Latency-First (Self-Hosted):** Gemma-3-27B GPTQ (1514ms, faster than GPT-4o-mini)

**Key Findings:**
1. GPT-4o (most expensive API model) has the lowest Quality — empirical testing is essential
2. Self-hosted models can beat API models in both quality AND latency
3. Qwen3 Thinking Mode causes extreme latency (~10-21s), but delivers best Keyword Coverage
4. Quantization (AWQ/GPTQ) enables mid-tier models on consumer GPUs without relevant quality loss
5. There is no "best" model — the choice depends on the use case (quality vs. latency vs. cost)

### Output

`FINAL_PIPELINE` = Optimal end-to-end configuration (use-case-dependent, see recommendations)

### Status

- [x] Feature branch created
- [x] vLLM integration fixed (OpenAILike instead of OpenAI)
- [x] CostTracker + latency percentiles implemented
- [x] Faithfulness metric activatable
- [x] Filenames with model info
- [x] K8s vLLM Deployments (small, mid, large)
- [x] Workflow YAML + Makefile targets
- [x] 7 of 8 experiments conducted (Llama-70B: no GPU capacity)
- [x] Comparison report generated
- [x] Baseline frozen

Results: [PHASE7_LLM_SHOOTOUT.md](PHASE7_LLM_SHOOTOUT.md)

---

## Phase 8: End-to-End Evaluation (Blog Post 9)

**Goal:** Final assessment — optimized pipeline vs. naive baseline.

**No new experiments**, but analysis of results from Phase 1-7.

### Pipeline Comparison

| Component | Naive Baseline | Optimized Pipeline |
|-----------|---------------|---------------------|
| Chunking | fixed_256_25 | recursive_1024_100 |
| Embedding | bge-base-en-v1.5 (768d) | e5-large-v2 (1024d) |
| VectorDB | ChromaDB | Qdrant |
| Search | Dense | Dense |
| Reranking | None | None |
| Synthesis | tree_summarize / 0.0 | tree_summarize / 0.0 |
| LLM | GPT-4o-mini | GPT-4o-mini |

### Retrieval Results (k=5)

| Metric | Naive | Optimized | Delta |
|--------|:-----:|:---------:|:-----:|
| Precision@5 | 0.808 | 0.888 | **+9.9%** |
| Recall@5 | 0.613 | 0.673 | **+9.8%** |
| MRR@5 | 0.865 | 0.955 | **+10.4%** |
| nDCG@5 | 0.865 | 0.937 | **+8.3%** |

### Per-Layer Impact Ranking

1. **Chunking + Embedding (Phase 1+2):** largest effect (MRR +0.090)
2. **VectorDB (Phase 3):** marginal gain (nDCG +0.002), but better latency
3. **Search Strategy (Phase 4):** Dense won — Hybrid provided no gain
4. **Reranking (Phase 5):** None won — no reranker improved baseline
5. **Synthesis (Phase 6):** tree_summarize/0.0 — reliable negative test rejection
6. **LLM (Phase 7):** Qwen3-8B best Quality Score (+3.2% vs GPT-4o-mini)

### Status

- Report script: `scripts/pipeline/run_end_to_end_report.py`
- Report: `docs/PHASE8_END_TO_END.md`
- Naive Synthesis Eval: pending (cluster run needed, ~$0.01)
- `make end-to-end-report` regenerates the report after synthesis data is available
