*[Deutsche Version](PHASE6_SYNTHESIS_DE.md)*

# Phase 6: Response Synthesis — Results

## Setup

**Frozen Baselines (Phase 1–5):**
- Chunking: `recursive_1024_100`
- Embedding: `intfloat/e5-large-v2` (1024d)
- Vector DB: Qdrant (Server, Port 6333)
- Search: Dense (Pure Semantic)
- Reranking: None
- Collection: `recursive_1024_100__e5-large-v2` (150k Chunks)

**LLM:** GPT-4o-mini (fixed — LLM comparison deferred to Phase 7)
**Evaluator LLM:** Claude Haiku 4.5 (avoids self-evaluation bias)
**Retrieval:** k=5, 53 Queries

## Experiment Matrix

| # | Mode | Temp | Prompt | Description |
|---|------|------|--------|-------------|
| 1 | tree_summarize | 0.0 | Standard | Baseline (hierarchical, deterministic) |
| 2 | refine | 0.0 | Standard | Iterative refinement over all chunks |
| 3 | compact | 0.0 | Standard | Everything in one LLM call |
| 4 | tree_summarize | 0.3 | Standard | Slight creativity |
| 5 | tree_summarize | 0.0 | Concise | Brief answers (1–2 sentences) |
| 6 | tree_summarize | 0.0 | Detailed | Detailed answers with specifics |

## Methodology: Evaluation Metrics

### Why No LLM-as-Judge Faithfulness?

The glossary and the original plan included **Faithfulness** (LLM-as-Judge) as a
central metric: An evaluator LLM (Claude Haiku 4.5) checks every claim in the
response against the source chunks. The implementation exists in `LLMMetrics.faithfulness()`.

In the actual pipeline (`run_synthesis_eval.py`), Faithfulness was **not
invoked** because:
1. **Cost/Latency**: An additional LLM call per query (53 × 6 experiments = 318 calls)
   would have tripled evaluation time and cost ~$1-3 extra
2. **Redundancy**: The combination of Hallucination Score + Source Attribution covers the
   same aspect (is the answer based on the sources?), only embedding-based instead
   of LLM-based
3. **Determinism**: Embedding-based metrics are deterministic and reproducible.
   LLM-as-Judge can vary across repeated runs.

Faithfulness remains available as an option for Phase 7 (LLM Shootout), where the
qualitative distinction between different LLMs becomes more important.

### Metrics Used

All metrics are computed per query and averaged over the 50 positive queries.
The 3 negative tests are evaluated separately (rejection yes/no).

| Metric | Type | Method | Measures |
|--------|------|--------|----------|
| **Keyword Coverage** | Rule-based | Proportion of `must_contain_keywords` in response | Factual completeness |
| **Answer Relevance** | Embedding | Cosine Similarity (Query embedding vs Response embedding) | Does the answer address the question? |
| **Hallucination Score** | Embedding | Per-sentence: each sentence of the answer is compared against all source chunks | Is the answer based on the sources? |
| **Source Attribution** | Embedding | Response embedding vs source chunk embeddings | Are the sources effectively used? |
| **Length Appropriate** | Rule-based | Gaussian Decay from max_length (prompt-dependent) | Appropriate answer length? |
| **Synthesis ms** | Measurement | Wall-clock time of the LLM call | Latency |
| **Tokens / Cost** | Measurement | Prompt + Completion tokens, CostTracker pricing | Cost efficiency |

#### Keyword Coverage (Custom Metric)

Our eval dataset has no `expected_answer` fields (reference answers), but each
query has `must_contain_keywords` — a list of keywords that should appear in a
correct answer. Keyword Coverage checks what proportion of these keywords appear
in the generated response (case-insensitive substring match).

```python
keyword_coverage = |found keywords| / |expected keywords|
```

**Example:** Query about SageMaker with keywords `["SageMaker", "machine learning", "managed"]`.
Response contains "SageMaker" and "machine learning" → Coverage = 2/3 = 0.67.

This metric is more practical than purely semantic metrics because it checks whether
the answer contains the concrete facts, not just thematically related material.

#### Embedding-Based Metrics

Answer Relevance, Hallucination Score, and Source Attribution all use the same
E5-large-v2 embedding model (also used for retrieval). This keeps the metrics
consistent with the retrieval pipeline and requires no additional API calls.

- **Answer Relevance**: 1 Embedding (Response) vs 1 Embedding (Query) → Cosine Similarity
- **Hallucination Score**: N Embeddings (sentences in response) vs K Embeddings (source chunks)
  → Minimum over all sentences of the maximum chunk match
- **Source Attribution**: 1 Embedding (Response) vs K Embeddings (source chunks)
  → Proportion of chunks above threshold

### MLflow Logging

When `--mlflow` is set, the following metrics are logged:
`avg_keyword_coverage`, `avg_answer_relevance`, `avg_hallucination_score`,
`avg_source_attribution`, `avg_synthesis_ms`, `total_tokens`, `total_cost_usd`.

As parameters: `response_mode`, `temperature`, `prompt_variant`, `llm_provider`,
`llm_model`, `vectordb_type`, `k`.

## Results

### Aggregated Metrics

| # | Config | Keyword Cov. | Answer Rel. | Halluc. Score | Source Attr. | Synth ms | Tokens | Cost |
|---|--------|:---:|:---:|:---:|:---:|---:|---:|---:|
| 1 | tree_sum / 0.0 / standard | 0.791 | 0.904 | 0.758 | 1.0 | 2,201 | 73,448 | $0.013 |
| 2 | refine / 0.0 / standard | 0.805 | **0.912** | 0.762 | 1.0 | 6,322 | 72,401 | $0.013 |
| 3 | compact / 0.0 / standard | 0.808 | 0.912 | 0.760 | 1.0 | 1,687 | 72,955 | $0.013 |
| 4 | tree_sum / 0.3 / standard | 0.804 | 0.902 | 0.760 | 1.0 | 1,854 | 73,327 | $0.013 |
| 5 | tree_sum / 0.0 / concise | 0.789 | 0.904 | **0.752** | 1.0 | **1,308** | 71,024 | **$0.012** |
| 6 | tree_sum / 0.0 / detailed | **0.878** | 0.906 | 0.755 | 1.0 | 2,955 | 78,465 | $0.016 |

All experiments: 0 failed queries, Source Attribution consistently 1.0.

### Negative Tests (Out-of-Scope Queries)

3 negative tests: BigQuery, Google Kubernetes Engine, GCP Orchestration.
Expected behavior: Rejection ("reliable answer cannot be given").

| # | Config | BigQuery | GKE | GCP Orch. | Result |
|---|--------|:---:|:---:|:---:|:---:|
| 1 | tree_sum / 0.0 / standard | Rejected | Rejected | Rejected | **3/3** |
| 2 | refine / 0.0 / standard | Hallucinated | Redirected | Redirected | **0/3** |
| 3 | compact / 0.0 / standard | Hallucinated | Redirected | Redirected | **0/3** |
| 4 | tree_sum / 0.3 / standard | Rejected | Rejected | Rejected | **3/3** |
| 5 | tree_sum / 0.0 / concise | Hallucinated | Rejected | Rejected | **2/3** |
| 6 | tree_sum / 0.0 / detailed | Hallucinated | Rejected | Rejected | **2/3** |

**BigQuery is the hardest negative test:** The LLM knows BigQuery from its
pretraining and tends to answer from parametric knowledge when the prompt does
not enforce strict rejection.

**Only tree_summarize + standard prompt reliably rejects all 3 negative tests.**
The hierarchical summarization propagates the "insufficient information" recognition
more reliably than refine/compact, which see all chunks at once.

## Analysis

### 1. Response Mode

**tree_summarize** is the best mode:
- Only mode with reliable negative test rejection (with standard prompt)
- Good quality at moderate latency (2,201ms)
- Hierarchical processing prevents the LLM from overlooking individual chunks

**refine** offers marginally better Answer Relevance (+0.8%), but:
- 3x slower (6,322ms) due to iterative chunk processing
- Fails all negative tests (hallucinates BigQuery answer)
- Not recommended

**compact** is fast (1,687ms), but:
- Same negative test problems as refine
- No significant quality advantage

### 2. Temperature

0.0 vs 0.3: **No measurable difference** across all metrics. Determinism (0.0)
is preferable for factual QA, since reproducible results are important.

### 3. Prompt Variants

| Variant | Keyword Cov. | Neg. Tests | Latency | Recommendation |
|---------|:---:|:---:|---:|---|
| Standard | 0.791 | 3/3 | 2,201ms | Safest choice |
| Concise | 0.789 | 2/3 | 1,308ms | When speed > safety |
| Detailed | **0.878** | 2/3 | 2,955ms | When coverage > safety |

**Standard** is the only variant with perfect negative test rejection.

**Detailed** has the best Keyword Coverage (0.878 vs 0.791), because more detailed
answers naturally contain more keywords. Trade-off: Hallucinates on BigQuery.

**Concise** is fastest and cheapest, but lowest Keyword Coverage.

## Decision

### BASELINE_SYNTHESIS = `tree_summarize / 0.0`

**Response mode and temperature are fixed:**
- **tree_summarize**: Only mode with reliable out-of-scope rejection
- **Temperature 0.0**: No measurable benefit from higher temperature

### Prompt Variant: Standard vs. Detailed (depending on use case)

| Criterion | Standard | Detailed |
|-----------|----------|----------|
| **Keyword Coverage** | 0.791 | **0.878** (+11%) |
| **Negative Tests** | **3/3** | 2/3 |
| **Latency** | **2,201ms** | 2,955ms |
| **Cost** | **$0.013** | $0.016 |
| **Recommendation** | Safety-first, production | Quality focus, internal use |

**Standard recommendation for production:** `tree_summarize / 0.0 / standard`
- Most reliable answer quality, no hallucinations on out-of-scope queries
- Moderate Keyword Coverage (0.791) is sufficient for most use cases

**Alternative for maximum answer quality:** `tree_summarize / 0.0 / detailed`
- +11% Keyword Coverage, more detailed answers with more specifics
- Acceptable if BigQuery-like hallucinations are caught downstream

## Costs

| Metric | Value |
|--------|-------|
| Total (6 experiments, 318 queries) | ~$0.08 |
| Per experiment (53 queries) | ~$0.013 |
| Per query | ~$0.00025 |
| Model | GPT-4o-mini ($0.15/$0.60 per 1M Tokens) |

GPT-4o-mini is extremely cost-efficient for synthesis. The total cost for all
6 experiments is less than $0.10.

## Files

- `scripts/pipeline/run_synthesis_eval.py` — Synthesis Evaluation Pipeline
- `src/rag_experiments/synthesis/response_synthesizer.py` — Temperature support
- `src/rag_experiments/synthesis/prompt_templates.py` — Standard/Concise/Detailed
- `workflows/synthesis-eval-pipeline.yaml` — Argo Workflow
- `data/evaluation/results/synthesis__*_eval.json` — Raw data (6 files)
