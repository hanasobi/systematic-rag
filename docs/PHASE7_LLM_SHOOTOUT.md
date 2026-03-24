*[Deutsche Version](PHASE7_LLM_SHOOTOUT_DE.md)*

# Phase 7: LLM Shootout — Results

## Setup

**Frozen Baselines (Phase 1–6):**
- Chunking: `recursive_1024_100`
- Embedding: `intfloat/e5-large-v2` (1024d)
- Vector DB: Qdrant (Server, Port 6333)
- Search: Dense (Pure Semantic)
- Reranking: None
- Synthesis: `tree_summarize / 0.0 / standard`
- Collection: `recursive_1024_100__e5-large-v2` (152k Chunks)

**Retrieval:** k=5, 53 Queries (50 positive, 3 negative)
**Evaluator LLM (Faithfulness):** Claude Haiku 4.5

**Central question:** Can a self-hosted open-source LLM match the quality
of commercial API models — and at what cost (latency, infrastructure, pricing)?

## Approach

### Principle: Identical Retrieval, Only the LLM Varies

All 7 models receive exactly the same top-5 chunks per query. The entire
retrieval pipeline (Chunking → Embedding → Indexing → Search) is frozen.
The only difference is the LLM that generates the final answer.

This allows us to measure in isolation the LLM's ability to produce a correct,
complete, and relevant answer from identical source texts.

### Infrastructure: Three GPU Tiers

Self-hosted models run on vLLM (v0.14.1) in Kubernetes (EKS), with three
node groups for different model sizes:

| Node Group | Instance | GPU | VRAM | Price/h | For |
|------------|---------|-----|------|---------|-----|
| gpu-vllm | g6.xlarge | 1x L4 | 24GB | ~$0.98 | 8B/14B models |
| gpu-vllm-mid | g6e.xlarge | 1x L40S | 48GB | ~$1.86 | 27B/32B (quantized) |
| gpu-vllm-large | g5.12xlarge | 4x A10G | 96GB | ~$7.09 | 70B (not used) |

All node groups are scale-to-zero (min=0, desired=0). The cluster autoscaler
spins up nodes on demand and shuts them down after the experiment.

### Quantization: Necessity, Not Option

During planning, the intention was to run 27B/32B models in BF16 on the L40S (48GB).
In practice:

| Model | BF16 VRAM | L40S (48GB) | Solution |
|-------|-----------|-------------|---------|
| Phi-4 (14B) | ~28GB | Doesn't fit on L4 (24GB) | `stelterlab/phi-4-AWQ` (~8GB) |
| Gemma-3-27B | ~54GB | Exceeds L40S | `ISTA-DASLab/gemma-3-27b-it-GPTQ-4b-128g` (~14GB) |
| Qwen3-32B | ~64GB | Exceeds L40S | `Qwen/Qwen3-32B-AWQ` (~16GB) |

**Takeaway:** Quantization (AWQ/GPTQ → INT4) is not optional for mid-tier models,
but a prerequisite. The VRAM reduction is ~4x.

An additional stumbling block: `pytorch/gemma-3-27b-it-AWQ-INT4` uses the
TorchAO quantization format, which is not pre-installed in vLLM v0.14.
The GPTQ variant from ISTA-DASLab works out-of-the-box.

### What Didn't Work

**Llama-3.3-70B-Instruct (AWQ-INT4):** A g5.12xlarge instance
(4x A10G, 96GB, Tensor Parallelism=4) was planned for the 70B model. However,
AWS had no capacity in eu-central-1 for over 30 minutes. The experiment was skipped.

## Experiment Matrix

### Planned vs. Actual

| # | Model | Params | Hosting | GPU | Quantization | Status |
|---|-------|--------|---------|-----|--------------|--------|
| 1 | GPT-4o-mini | - | OpenAI API | - | - | Completed |
| 2 | GPT-4o | - | OpenAI API | - | - | Completed |
| 3 | Qwen/Qwen3-8B | 8B | vLLM | L4 (24GB) | BF16 | Completed |
| 4 | stelterlab/phi-4-AWQ | 14B | vLLM | L4 (24GB) | AWQ-INT4 | Completed |
| 5 | mistralai/Ministral-8B-Instruct-2410 | 8B | vLLM | L4 (24GB) | BF16 | Completed |
| 6 | ISTA-DASLab/gemma-3-27b-it-GPTQ-4b-128g | 27B | vLLM | L40S (48GB) | GPTQ-INT4 | Completed |
| 7 | Qwen/Qwen3-32B-AWQ | 32B | vLLM | L40S (48GB) | AWQ | Completed |
| 8 | ~~Llama-3.3-70B-Instruct~~ | 70B | ~~vLLM~~ | ~~4xA10G~~ | ~~AWQ-INT4~~ | No GPU capacity |

## Methodology: Evaluation Metrics

### Extensions Over Phase 6

Phase 6 used exclusively embedding-based and rule-based metrics.
For Phase 7, three extensions were activated:

**1. Faithfulness (LLM-as-Judge):**
Deferred in Phase 6, since the differences between synthesis modes were small.
For the LLM comparison, Faithfulness is more important: different LLMs
might hallucinate from parametric knowledge to varying degrees.
Claude Haiku 4.5 as evaluator avoids self-evaluation bias.

**2. Latency Percentiles (p50, p95, p99):**
The average obscures outliers. Especially with `tree_summarize`
(multiple sequential LLM calls), p95/p99 values are critical for
production suitability.

**3. GPU-Time Pricing:**
Self-hosted models have no token costs. Instead:
`cost = synthesis_ms / 1000 / 3600 * gpu_hourly_rate`.
The GPU hourly rate is configured per experiment ($0.98/h L4, $1.86/h L40S).

### Metrics Overview

| Metric | Type | New in Phase 7? | Measures |
|--------|------|:---:|---------|
| Keyword Coverage | Rule-based | - | Factual completeness |
| Answer Relevance | Embedding | - | Does the answer address the question? |
| Hallucination Score | Embedding | - | Is the answer based on the sources? |
| Source Attribution | Embedding | - | Are the sources effectively used? |
| Faithfulness | LLM-as-Judge | Yes | Are all claims supported by sources? |
| Synthesis ms (avg, p50, p95, p99) | Measurement | p50/p95/p99 new | Latency distribution |
| GPU-Time Cost | Calculation | Yes | Infrastructure costs |

### Quality Composite Score

Weighted score from all metrics (normalized to [0, 1]):

| Metric | Weight |
|--------|--------|
| Answer Relevance | 35% |
| Keyword Coverage | 25% |
| Source Attribution | 20% |
| Hallucination Penalty (1 - Score) | 10% |
| Faithfulness | 10% |

### Cost Efficiency

`Quality Composite Score / Total Cost (USD)` — higher is better.

## Results

### Quality Ranking

| Rank | Model | Quality | Relevance | Keywords | Halluc. | Src Attr. | Faithful. |
|------|-------|:---:|:---:|:---:|:---:|:---:|:---:|
| 1 | Qwen3-32B-AWQ | **0.862** | 0.884 | **0.929** | 0.779 | 1.000 | 0.98 |
| 2 | Qwen3-8B | 0.861 | 0.888 | 0.912 | 0.779 | 1.000 | **1.00** |
| 3 | Phi-4-AWQ | 0.853 | **0.901** | 0.869 | **0.754** | 1.000 | 0.96 |
| 4 | GPT-4o-mini | 0.834 | 0.904 | 0.779 | 0.758 | 1.000 | 0.98 |
| 5 | Gemma-3-27B GPTQ | 0.810 | 0.879 | 0.727 | 0.775 | 1.000 | 0.98 |
| 6 | Ministral-8B | 0.766 | 0.864 | 0.585 | **0.789** | 1.000 | 0.96 |
| 7 | GPT-4o | 0.762 | 0.852 | 0.596 | 0.775 | 1.000 | 0.92 |

All models: 0 failed queries, Source Attribution consistently 1.000.

### Latency

| Rank | Model | Avg (ms) | p50 (ms) | p95 (ms) | p99 (ms) | Hosting |
|------|-------|-------:|-------:|-------:|-------:|---------|
| 1 | GPT-4o | 817 | 708 | 1,384 | 1,592 | API |
| 2 | Gemma-3-27B GPTQ | 1,514 | 1,517 | 1,978 | 2,333 | L40S |
| 3 | GPT-4o-mini | 2,130 | 2,022 | 3,278 | 4,238 | API |
| 4 | Ministral-8B | 2,258 | 1,560 | 5,728 | 9,061 | L4 |
| 5 | Phi-4-AWQ | 5,643 | 4,966 | 9,521 | 10,266 | L4 |
| 6 | Qwen3-32B-AWQ | 10,335 | 9,334 | 15,240 | 22,309 | L40S |
| 7 | Qwen3-8B | 21,529 | 19,605 | 36,595 | 51,467 | L4 |

### Costs

| Rank | Model | Hosting | Total Cost | Cost/Query | Cost Efficiency |
|------|-------|---------|----------:|----------:|---:|
| 1 | GPT-4o-mini | API | $0.0133 | $0.000250 | 62.8 |
| 2 | Ministral-8B | vLLM/L4 | $0.0326 | $0.000615 | 23.5 |
| 3 | Gemma-3-27B GPTQ | vLLM/L40S | $0.0415 | $0.000782 | 19.5 |
| 4 | Phi-4-AWQ | vLLM/L4 | $0.0814 | $0.001536 | 10.5 |
| 5 | GPT-4o | API | $0.1981 | $0.003738 | 3.8 |
| 6 | Qwen3-32B-AWQ | vLLM/L40S | $0.2830 | $0.005340 | 3.0 |
| 7 | Qwen3-8B | vLLM/L4 | $0.2989 | $0.005640 | 2.9 |

**Note on GPU costs:** The vLLM costs only account for inference time
(synthesis_ms * gpu_hourly_rate). Not included: node startup time (~5-10 min),
model download (~2-5 min), idle time between queries. With only 53 queries,
these fixed costs dominate — in production with continuous traffic, their share
would be minimal.

## Analysis

### 1. GPT-4o Is Not the Best Model

The most surprising result: **GPT-4o (most expensive API model) ranks last**
in Quality. Keyword Coverage (0.596) and Faithfulness (0.92) are the lowest
of all models.

Possible explanation: GPT-4o tends toward shorter, more precise answers. This is
often advantageous for general chatbot use, but in our eval setup it leads to
fewer keywords being covered. The Quality Score is strongly driven by Keyword
Coverage (25%) and Answer Relevance (35%).

**Lesson:** Model quality is task-specific. Benchmarks and pricing do not
correlate with performance on a concrete task.

### 2. Qwen3 Thinking Mode: Quality at the Cost of Latency

Qwen3 models (8B and 32B-AWQ) generate `<think>...</think>` reasoning tokens
by default before the actual answer. This Thinking Mode could not be disabled
despite `--override-generation-config '{"enable_thinking": false}'`.

**Impact:**
- **Latency:** 5-10x slower than comparable models (8B: 21.5s vs Ministral-8B: 2.3s)
- **Quality:** Best Keyword Coverage (32B: 0.929, 8B: 0.912) and highest Quality Scores
- **Cost:** Due to high latency, GPU costs are also the highest

The thinking tokens produce more detailed, thorough answers — similar to the
effect of the `detailed` prompt in Phase 6, but model-inherent. For batch
processing (no latency constraint), Qwen3 would be the quality winner.

### 3. Gemma-3-27B GPTQ: Fastest Self-Hosted Model

Gemma-3-27B GPTQ on the L40S is at 1,514ms faster than GPT-4o-mini (2,130ms).
Three factors:

1. **L40S Bandwidth:** ~900 GB/s (vs. L4: 300 GB/s) → faster token decoding
2. **Quantization (GPTQ-INT4):** ~14GB VRAM → plenty of KV-Cache space
3. **No Thinking Mode:** Direct answer without reasoning overhead

However, quality (0.810) is below GPT-4o-mini (0.834) — primarily due to
lower Keyword Coverage (0.727 vs 0.779).

### 4. API vs. Self-Hosted

| Dimension | API Wins | Self-Hosted Wins |
|-----------|----------|------------------|
| **Quality** | - | Qwen3-32B-AWQ (0.862) > GPT-4o-mini (0.834) |
| **Latency** | GPT-4o (817ms) | Gemma-3-27B (1,514ms) < GPT-4o-mini (2,130ms) |
| **Cost (53 queries)** | GPT-4o-mini ($0.013) | - |
| **Cost (production, 24/7)** | - | Fixed GPU costs vs. linearly scaling token pricing |
| **Operational effort** | Zero ops | K8s, GPU management, model updates |

**Conclusion:** Self-hosted is competitive on quality and latency. The decisive
factor is operational effort — those who already have K8s/GPU infrastructure benefit.
For occasional use, GPT-4o-mini is more cost-efficient.

### 5. Small-Tier Comparison (8B/14B on L4)

| Model | Quality | Latency | Notable |
|-------|---------|---------|---------|
| Qwen3-8B | 0.861 | 21,529ms | Thinking Mode → high quality, extreme latency |
| Phi-4-AWQ | 0.853 | 5,643ms | Best Answer Relevance (0.901), moderate latency |
| Ministral-8B | 0.766 | 2,258ms | Fast, but lowest Keyword Coverage |

Ministral-8B confirms that the L4 is fundamentally fast enough (~2.3s/query).
The Qwen3 slowness is model-specific (Thinking Mode), not hardware-related.

### 6. Faithfulness and Source Attribution

Source Attribution is 1.000 for all models — all use the provided sources.
Faithfulness varies from 0.92 (GPT-4o) to 1.00 (Qwen3-8B), but is generally
high. These metrics barely differentiate between the models.

The most discriminating metrics in this phase are **Keyword Coverage** (spread:
0.585–0.929) and **Answer Relevance** (spread: 0.852–0.904).

## Decision

### Recommendations by Use Case

| Use Case | Recommendation | Quality | Latency | Cost |
|----------|---------------|---------|---------|------|
| **Production (latency-critical)** | Gemma-3-27B GPTQ on L40S | 0.810 | 1,514ms | GPU |
| **Production (convenience)** | GPT-4o-mini | 0.834 | 2,130ms | API token |
| **Batch / Offline** | Qwen3-32B-AWQ on L40S | 0.862 | 10,335ms | GPU |
| **Budget / Prototyping** | GPT-4o-mini | 0.834 | 2,130ms | $0.013/53 queries |
| **Maximum quality** | Qwen3-32B-AWQ | 0.862 | 10,335ms | $0.283/53 queries |

### FINAL_PIPELINE

There is no single "best" model. The choice depends on the use case:
- `BASELINE_LLM_BALANCED` = **GPT-4o-mini** (Quality 0.834, $0.013, 2.1s)
- `BASELINE_LLM_QUALITY` = **Qwen3-32B-AWQ** (Quality 0.862, $0.283, 10.3s)
- `BASELINE_LLM_LATENCY` = **Gemma-3-27B GPTQ** (Quality 0.810, $0.042, 1.5s)

## Total Cost Phase 7

| Item | Cost |
|------|------|
| GPT-4o-mini API (53 queries) | ~$0.013 |
| GPT-4o API (53 queries) | ~$0.198 |
| vLLM L4 (3 models, ~90 min) | ~$1.50 |
| vLLM L40S (2 models, ~60 min) | ~$1.86 |
| Faithfulness (Claude Haiku 4.5, 7×53 queries) | ~$2.50 |
| **Total** | **~$6.07** |

Without Faithfulness, Phase 7 would have been feasible for ~$3.50.

## Operational Lessons

### vLLM + LlamaIndex Integration

LlamaIndex's `OpenAI` LLM class internally calls `openai_modelname_to_contextsize()`,
which fails for non-OpenAI model names (e.g., `Qwen/Qwen3-8B`).
**Fix:** Use `OpenAILike` from `llama-index-llms-openai-like`, which accepts a manual
`context_window` parameter.

### K8s Resource Requests

The g6e.xlarge has 4 vCPU / 32 GiB, but K8s system daemons reserve ~0.5–1 vCPU
and ~2–4 GiB. Set requests to `cpu: "3"`, `memory: "28Gi"` (not the full
instance capacity), otherwise the cluster autoscaler fails with `NodeResourcesFit`.

### TorchAO vs. Standard AWQ

Not all "AWQ" models on HuggingFace use the same format. TorchAO-quantized
models (e.g., `pytorch/gemma-3-27b-it-AWQ-INT4`) require `torchao>=0.10.0`, which
is not included in vLLM v0.14. GPTQ variants work more reliably.

### GPU Capacity

g5.12xlarge (4x A10G) was not available in eu-central-1. For multi-GPU experiments,
a fallback (e.g., g6e.12xlarge with 4x L40S) should be planned, or experiments
should be run in a region with better availability.

## Files

- `scripts/pipeline/run_synthesis_eval.py` — Synthesis Evaluation Pipeline (extended)
- `scripts/pipeline/run_llm_comparison.py` — Comparison report generator
- `src/rag_experiments/synthesis/response_synthesizer.py` — vLLM/OpenAILike integration
- `src/rag_experiments/evaluation/llm_metrics.py` — GPT-4o pricing, Faithfulness
- `src/rag_experiments/evaluation/mlflow_logger.py` — Percentile logging
- `k8s/vllm/vllm-small.yaml` — vLLM Deployment L4 (8B/14B)
- `k8s/vllm/vllm-mid.yaml` — vLLM Deployment L40S (27B/32B)
- `k8s/vllm/vllm-large.yaml` — vLLM Deployment 4xA10G (70B)
- `workflows/llm-shootout-pipeline.yaml` — Argo Workflow
- `data/evaluation/results/synthesis__*__vllm_*_eval.json` — Raw data (5 vLLM)
- `data/evaluation/results/synthesis__*__openai_*_eval.json` — Raw data (2 API)
