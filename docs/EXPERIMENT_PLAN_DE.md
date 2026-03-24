# Experiment Plan

Konkreter Fahrplan für alle Experimente. Jede Phase optimiert genau eine Komponente,
friert das Ergebnis ein, und bildet die Baseline für die nächste Phase.

## Aktueller Stand

**Eingefrorene Baselines:**
- `BASELINE_CHUNKING` = `recursive_1024_100` (Recursive, 1024 Tokens, 100 Overlap)
- `BASELINE_EMBEDDING` = `intfloat/e5-large-v2` (1024 Dimensionen)
- `BASELINE_VECTOR_DB` = `qdrant` (Server-Modus, Default HNSW)
- `BASELINE_SEARCH` = `dense` (Pure Semantic Search)
- `BASELINE_RERANKING` = `none` (kein Reranking)
- `BASELINE_SYNTHESIS` = `tree_summarize / 0.0` (Prompt: standard oder detailed, siehe Phase 6)
- `BASELINE_LLM` = `GPT-4o-mini` (beste Kosten-Qualitaets-Balance)
- **Phase 8 (End-to-End): Report generiert** — Naive-Synthesis-Vergleich ausstehend (Cluster)

**Pipeline-Infrastruktur (fertig):**
- Decoupled 4-Step Pipeline: `run_chunking.py` → `run_embedding.py` → `run_indexing.py` → `run_eval.py`
- Argo WorkflowTemplates für Embedding, Indexing, Evaluation
- S3 als persistenter Zwischenspeicher (Chunks → Embeddings → Indexes → Results)
- Docker Image mit allen Dependencies (ECR)
- GPU Node Group für Embedding, CPU Node Groups für Indexing/Evaluation

**Daten:**
- Knowledge Base: 180 AWS Certification Docs (PDF + HTML)
- Evaluation Dataset: 53 Queries (`data/evaluation/aws_cert_eval_v1.json`)
- Small Dataset: 4 Docs (für schnelle Iterationen)

**Abweichung vom urspruenglichen Plan (Phase 1+2):**
Phase 1 (Chunking) wurde mit BGE-base (768d) durchgefuehrt. Das Ergebnis war nicht eindeutig:
`fixed_512_50` fuehrte in den meisten Metriken, aber nicht signifikant und nicht beim Recall.
Hypothese: Eine hoehere Embedding-Dimension (1024d) bringt bei groesseren Chunks (1024 Tokens)
ueberproportionale Vorteile, da mehr semantischer Kontext kodiert werden kann.
Um das zu validieren, wurden die Top-2 Configs (`fixed_512_50`, `recursive_1024_100`) zusaetzlich
mit BGE-large (1024d) getestet. Ergebnis: `recursive_1024_100` schloss die Luecke und wurde
aufgrund des besseren Recalls zum Winner. Phase 2 bestaetigte dann `e5-large-v2` (ebenfalls 1024d)
als bestes Modell.

**Methodische Anmerkung:** Ein zu strenges Festhalten am sequentiellen Layer-by-Layer-Vorgehen
kann kontraproduktiv sein, wenn Wechselwirkungen zwischen Layern bestehen (hier: Chunk Size x
Embedding-Dimension). Eine gewisse Flexibilitaet — gezieltes Quertesten bei nicht-eindeutigen
Ergebnissen — ist pragmatischer als ein vollstaendiger Grid Search ueber alle Kombinationen,
der bei 5 Chunking-Configs x 3 Modellen bereits 15 Experimente erfordern wuerde.

Details: [PHASE1_CHUNKING.md](PHASE1_CHUNKING.md), [PHASE2_EMBEDDING.md](PHASE2_EMBEDDING.md)

---

## Phase 1: Chunking (Blog Post 2)

**Ziel:** Optimale Chunking-Strategie für AWS Certification Docs finden.

**Frozen:** Knowledge Base, Evaluation Dataset
**Variable:** Chunking-Strategie, Chunk Size, Overlap
**Embedding:** BGE-base-en-v1.5 (fest für alle Varianten)

### Experiment-Matrix

| # | Strategie | Chunk Size | Overlap | Config-Name |
|---|-----------|-----------|---------|-------------|
| 1 | recursive | 256 | 25 | `recursive_256_25` |
| 2 | recursive | 512 | 50 | `recursive_512_50` |
| 3 | recursive | 1024 | 100 | `recursive_1024_100` |
| 4 | fixed | 256 | 25 | `fixed_256_25` |
| 5 | fixed | 512 | 50 | `fixed_512_50` |

### Pipeline pro Config

```bash
# 1. Chunking (lokal)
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

### Metriken

- Precision@k, Recall@k, MRR, nDCG@k (k=5, 10, 20)
- Aufgeschlüsselt nach Schwierigkeit (easy/medium/hard) und Query-Typ (question/statement)
- Embedding-Latenz, Search-Latenz

### Entscheidung

Decision-Profil: `rag-quality` (Recall 40%, Precision 30%, Reliability 20%, Ranking 10%)

### Output

`BASELINE_CHUNKING` = **`recursive_1024_100`**

### Status

- [x] Chunks generiert (5 Configs × 180 Docs)
- [x] Embeddings generiert (5 Configs × BGE-base)
- [x] Indexiert (5 Configs)
- [x] Evaluiert (5 Configs × k=5,10,20)
- [x] Winner bestimmt + Baseline eingefroren

Ergebnisse: [PHASE1_CHUNKING.md](PHASE1_CHUNKING.md)

---

## Phase 2: Embedding (Blog Post 3)

**Ziel:** Bestes Embedding-Modell für unsere Docs finden.

**Frozen:** Knowledge Base, `BASELINE_CHUNKING`
**Variable:** Embedding-Modell
**Vector DB:** ChromaDB (fest)

### Experiment-Matrix

| # | Modell | Typ | Dimension | Config-Name |
|---|--------|-----|-----------|-------------|
| 1 | BAAI/bge-large-en-v1.5 | bge | 1024 | `{BASELINE_CHUNKING}__bge-large-en-v1.5` |
| 2 | BAAI/bge-base-en-v1.5 | bge | 768 | `{BASELINE_CHUNKING}__bge-base-en-v1.5` |
| 3 | intfloat/e5-large-v2 | e5 | 1024 | `{BASELINE_CHUNKING}__e5-large-v2` |

Hinweis: Alle 3 Modelle wurden auf `recursive_1024_100` (Winner aus Phase 1) verglichen.
Zusaetzlich wurde bge-large auf `fixed_512_50` getestet (Kreuzvalidierung).

### Pipeline pro Modell

```bash
# Chunks existieren bereits aus Phase 1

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

### Metriken

- Precision@k, Recall@k, MRR, nDCG@k
- Embedding-Latenz (pro Modell)
- Index-Größe (Speicherverbrauch)

### Entscheidung

Decision-Profil: `rag-quality`
Bonus-Kriterium: Embedding-Latenz (bei gleicher Qualität → schnelleres Modell bevorzugt)

### Output

`BASELINE_EMBEDDING` = **`intfloat/e5-large-v2`** (1024d)

### Status

- [x] Embeddings generiert (3 Modelle auf `recursive_1024_100`)
- [x] Indexiert (3 Modelle)
- [x] Evaluiert (3 Modelle × k=5,10,20)
- [x] Winner bestimmt + Baseline eingefroren

Ergebnisse: [PHASE2_EMBEDDING.md](PHASE2_EMBEDDING.md)

---

## Phase 3: Vector Database (Blog Post 4)

**Ziel:** Beste self-hosted Vector DB für unseren Use Case.

**Frozen:** Knowledge Base, `BASELINE_CHUNKING`, `BASELINE_EMBEDDING`
**Variable:** Vector Database Engine + HNSW-Parameter

### Experiment-Matrix

| # | DB | Modus | HNSW ef_construct | HNSW M |
|---|-----|-------|-------------------|--------|
| 1 | ChromaDB | Server | default | default |
| 2 | Qdrant | Server | 128 | 16 |
| 3 | Qdrant | Server | 256 | 32 |
| 4 | Weaviate | Server | 128 | 16 |

Alle DBs laufen als Server auf **gleicher Hardware** (fairer Latenz-Vergleich).

### Infrastruktur-Voraussetzung

- StatefulSets für ChromaDB, Qdrant, Weaviate (jeweils als Server)
- Snapshot-Restore über InitContainer (DB-spezifisch)
- Gleiche Node-Klasse für alle DBs

### Metriken

- Search-Latenz: p50, p95, p99 (über N Wiederholungen)
- Recall@k (sollte bei gleichem Index identisch sein, validiert Korrektheit)
- Speicherverbrauch (RSS)
- Indexierungs-Geschwindigkeit

### Entscheidung

Decision-Profil: `vectorstore-comparison` (Latency 50%, Quality 30%, Reliability 20%)

### Output

`BASELINE_VECTOR_DB` = **Qdrant** (Server-Modus, Default HNSW)

### Status

- [x] StatefulSets erstellt (ChromaDB, Qdrant, Weaviate)
- [x] Indexiert (150k Chunks pro DB)
- [x] Latenz-Benchmarks gelaufen (53 Queries × k=5,10,20)
- [x] Winner bestimmt + Baseline eingefroren

Ergebnisse: [PHASE3_VECTORDB.md](PHASE3_VECTORDB.md)

---

## Phase 4: Search-Strategie (Blog Post 5)

**Ziel:** Vector Search vs. BM25 vs. Hybrid.

**Frozen:** KB, Chunking, Embedding, Vector DB
**Variable:** Search-Strategie, Hybrid-Alpha

### Experiment-Matrix

| # | Strategie | Details |
|---|-----------|---------|
| 1 | Pure Vector (Semantic) | Cosine Similarity |
| 2 | BM25 (Keyword) | Sparse Retrieval |
| 3 | Hybrid α=0.3 | 30% Semantic, 70% Keyword |
| 4 | Hybrid α=0.5 | 50/50 |
| 5 | Hybrid α=0.7 | 70% Semantic, 30% Keyword |

### Metriken

- Precision@k, Recall@k, MRR, nDCG@k
- Aufgeschlüsselt nach Query-Typ: Faktenfragen vs. Konzeptfragen vs. Fachbegriff-Suche
- Search-Latenz

### Output

`BASELINE_SEARCH` = **`dense`** (Pure Semantic Search)

### Status

- [x] BM25 Sparse Encoder implementiert (TDD, 34 Tests)
- [x] Score Fusion implementiert (TDD, 21 Tests)
- [x] QdrantVectorStore Hybrid-Erweiterung (Named Vectors, 13 Tests)
- [x] Hybrid-Collection indexiert (150k Chunks, Dense + BM25 Sparse)
- [x] 5 Experimente evaluiert (Dense, BM25, Hybrid a=0.3/0.5/0.7)
- [x] Winner bestimmt + Baseline eingefroren

Ergebnisse: [PHASE4_SEARCH_STRATEGY.md](PHASE4_SEARCH_STRATEGY.md)

---

## Phase 5: Reranking (Blog Post 6)

**Ziel:** Ob und welches Reranking den groessten Qualitaetsgewinn bringt.

**Frozen:** KB, Chunking, Embedding, Vector DB, Search-Strategie
**Variable:** Reranking-Modell
**Over-Retrieval:** retrieve_k=100, evaluiert bei k=5, 10, 20

**Nur Apache 2.0 lizenzierte Modelle.** Jina Reranker v3 (CC-BY-NC 4.0) bewusst ausgeschlossen.

### Experiment-Matrix

| # | Strategie | Modell | Params | Architektur |
|---|-----------|--------|--------|-------------|
| 1 | None (Baseline) | - | - | - |
| 2 | Cross-Encoder | BAAI/bge-reranker-v2-m3 | 568M | XLMRoberta Seq.Class. |
| 3 | Seq-Cls (generativ) | michaelfeil/mxbai-rerank-base-v2-seq | 0.5B | Qwen2 Seq.Class. |
| 4 | Seq-Cls (generativ) | michaelfeil/mxbai-rerank-large-v2-seq | 1.5B | Qwen2 Seq.Class. |
| 5 | LLM-based | Qwen/Qwen3-Reranker-0.6B | 0.6B | Qwen3 CausalLM |

Alle Modelle passen auf T4 (16 GB VRAM).

### Pipeline

```bash
# Kein neues Indexing noetig — Reranking ist ein Eval-Time-Schritt

# Baseline (kein Reranking, validiert Phase 4 Ergebnis)
make argo-rerank-eval INDEX_CONFIG=recursive_1024_100__e5-large-v2 \
    MODEL=intfloat/e5-large-v2 MODEL_TYPE=e5 \
    VECTORDB_TYPE=qdrant VECTORDB_HOST=qdrant.ml-models.svc.cluster.local \
    VECTORDB_PORT=6333 MLFLOW_EXPERIMENT=rag-experiments-phase5-reranking

# Pro Reranker-Modell:
make argo-rerank-eval INDEX_CONFIG=recursive_1024_100__e5-large-v2 \
    MODEL=intfloat/e5-large-v2 MODEL_TYPE=e5 \
    VECTORDB_TYPE=qdrant VECTORDB_HOST=qdrant.ml-models.svc.cluster.local \
    VECTORDB_PORT=6333 RERANK_MODEL={model_id} RERANK_MODEL_TYPE={type} \
    RETRIEVE_K=100 MLFLOW_EXPERIMENT=rag-experiments-phase5-reranking
```

### Metriken

- nDCG@k, MRR (Ranking-Qualitaet)
- Precision@k, Recall@k
- 3-fache Latenz: search_ms, rerank_ms, total_ms (search + rerank)
- Latenz-Percentile: p50, p95, p99

### Output

`BASELINE_RERANKING` = **none** (kein Reranking)

### Ergebnis

Qwen3-Reranker-0.6B liefert als einziges Modell konsistente Verbesserungen
(Precision +2.8%, Recall +5.5%, nDCG +1.3% bei k=5), aber mit ~15s Latenz
pro Query (retrieve_k=100, T4 GPU). Die uebrigen Modelle verschlechtern die
Metriken oder liefern noch hoehere Latenz (mxbai-large: 37s).

**Entscheidung:** Kein Reranking. Die Baseline ist bereits stark (MRR 0.955,
nDCG 0.937) und der moderate Qualitaetsgewinn rechtfertigt nicht die
GPU-Abhaengigkeit und Latenz. Fuer spaetere Produktionsoptimierung bleibt
die Reranking-Infrastruktur verfuegbar.

### Status

- [x] Reranker-Implementierungen (CrossEncoder, Mxbai, Qwen)
- [x] Factory + Eval Pipeline Integration
- [x] Workflow YAML + Makefile
- [x] GPU Node Group hochfahren
- [x] 5 Experimente durchgefuehrt
- [x] GPU Node Group runterfahren
- [x] Ergebnisse analysiert
- [x] Baseline eingefroren: BASELINE_RERANKING = none

---

## Phase 6: Response Synthesis (Blog Post 7)

**Ziel:** Optimaler Synthesis-Modus und Prompt.

**Frozen:** Gesamte Retrieval-Pipeline
**Variable:** Synthesis-Modus, Prompt, Temperatur
**LLM:** GPT-4o-mini als feste Referenz (LLM-Vergleich kommt erst in Phase 7)

### Experiment-Matrix

| # | Modus | Temperatur | Prompt-Variante |
|---|-------|------------|-----------------|
| 1 | tree_summarize | 0.0 | Standard |
| 2 | refine | 0.0 | Standard |
| 3 | compact | 0.0 | Standard |
| 4 | tree_summarize | 0.3 | Standard |
| 5 | tree_summarize | 0.0 | Concise |
| 6 | tree_summarize | 0.0 | Detailed |

### Metriken

Embedding-basiert (deterministisch, kein zusaetzlicher LLM-Call):
- Answer Relevance (Embedding Cosine Similarity: Query vs Response)
- Hallucination Score (Per-Sentence Embedding vs Source Chunks)
- Source Attribution (Embedding Response vs Source Chunks)

Rule-based:
- Keyword Coverage (must_contain_keywords aus Eval-Dataset, Custom-Metrik)
- Length Appropriateness (Gaussian Decay)

Operativ:
- Token-Verbrauch, API-Kosten (CostTracker), Synthesis-Latenz

Nicht verwendet: Faithfulness (LLM-as-Judge) — implementiert, aber in Phase 6
zugunsten deterministischer Metriken zurueckgestellt. Siehe PHASE6_SYNTHESIS.md.

### Output

`BASELINE_SYNTHESIS` = **`tree_summarize / 0.0`**

Prompt-Variante abhaengig vom Einsatzzweck:
- **Standard-Prompt**: Sicherste Wahl (3/3 Negative Tests bestanden, Keyword Cov. 0.791)
- **Detailed-Prompt**: Maximale Antwortqualitaet (Keyword Cov. 0.878, aber BigQuery-Halluzination)

### Ergebnis

tree_summarize ist der einzige Modus, der out-of-scope Queries zuverlaessig ablehnt.
refine und compact halluzinieren bei BigQuery (parametrisches LLM-Wissen statt Kontext).
Temperature hat keinen messbaren Einfluss (0.0 vs 0.3 praktisch identisch).
Detailed-Prompt liefert +11% Keyword Coverage gegenueber Standard.

### Status

- [x] Feature Branch erstellt
- [x] Temperature-Support in ResponseSynthesizer
- [x] Prompt-Varianten (standard/concise/detailed)
- [x] Synthesis Eval Pipeline Script + Tests
- [x] Glossar aktualisiert
- [x] Argo Workflow YAML
- [x] Makefile Target
- [x] 6 Experimente durchgefuehrt
- [x] Ergebnisse analysiert
- [x] Baseline eingefroren: BASELINE_SYNTHESIS = tree_summarize / 0.0

Ergebnisse: [PHASE6_SYNTHESIS.md](PHASE6_SYNTHESIS.md)

---

## Phase 7: LLM Shootout (Blog Post 8)

**Ziel:** Self-hosted LLM vs. API — Qualitaet, Kosten, Latenz.

**Frozen:** Gesamte Pipeline inkl. Synthesis-Modus (tree_summarize / 0.0)
**Variable:** LLM-Modell + Hosting

### Experiment-Matrix (geplant vs. tatsaechlich)

| # | Modell (geplant) | Tatsaechlich deployed | Kategorie | Hosting | Node Group | Quantisierung |
|---|------------------|-----------------------|-----------|---------|------------|---------------|
| 1 | GPT-4o-mini | gpt-4o-mini | API Baseline | OpenAI API | - | - |
| 2 | GPT-4o | gpt-4o | API Ceiling | OpenAI API | - | - |
| 3 | Qwen3-8B-Instruct | Qwen/Qwen3-8B | Small | vLLM | gpu-vllm (L4) | BF16 |
| 4 | Phi-4-reasoning (14B) | stelterlab/phi-4-AWQ | Small | vLLM | gpu-vllm (L4) | AWQ-INT4 |
| 5 | Ministral-8B-Instruct | mistralai/Ministral-8B-Instruct-2410 | Small | vLLM | gpu-vllm (L4) | BF16 |
| 6 | Gemma-3-27B-IT | ISTA-DASLab/gemma-3-27b-it-GPTQ-4b-128g | Mid | vLLM | gpu-vllm-mid (L40S) | GPTQ-INT4 |
| 7 | Qwen3-32B-Instruct | Qwen/Qwen3-32B-AWQ | Mid | vLLM | gpu-vllm-mid (L40S) | AWQ |
| 8 | Llama-3.3-70B-Instruct | ~~nicht durchgefuehrt~~ | Large | vLLM | gpu-vllm-large | - |

**Abweichungen vom Plan:**
- **Phi-4:** BF16 (28GB) spreng L4 (24GB) → AWQ-Variante (`stelterlab/phi-4-AWQ`)
- **Gemma-3-27B:** BF16 (54GB) sprengt L40S (48GB), TorchAO-AWQ (`pytorch/...`) inkompatibel mit vLLM v0.14 → GPTQ-Variante
- **Qwen3-32B:** BF16 (64GB) sprengt L40S → offizielle AWQ-Variante
- **Llama-3.3-70B:** Nicht durchgefuehrt — keine g5.12xlarge Kapazitaet in eu-central-1

### GPU-Infrastruktur

| Node Group | Instanz | GPU | VRAM | Preis/h | Fuer |
|------------|---------|-----|------|---------|------|
| gpu-vllm | g6.xlarge | 1x L4 | 24GB | ~$0.98 | 8B/14B Modelle |
| gpu-vllm-mid | g6e.xlarge | 1x L40S | 48GB | ~$1.86 | 27B/32B (quantisiert) |
| gpu-vllm-large | g5.12xlarge | 4x A10G | 96GB | ~$7.09 | 70B-Q4 (TP=4) — nicht genutzt |

### Metriken

- Alle Synthesis-Metriken (Answer Relevance, Keyword Coverage, Hallucination, Source Attribution)
- Faithfulness (LLM-as-Judge, Claude Haiku 4.5 als Evaluator)
- Latenz: avg, p50, p95, p99
- Kosten: API Token-Kosten vs. GPU-Time-Kosten (gpu_hours * hourly_rate)
- Quality Composite Score (gewichteter Mix aus allen Metriken)
- Cost Efficiency (Quality / Cost)

### Ergebnis

**Quality Ranking:**

| Rank | Modell | Quality Score | Answer Rel. | Keyword Cov. | Halluc. | Faithfulness |
|------|--------|--------------|-------------|-------------|---------|-------------|
| 1 | Qwen3-32B-AWQ | 0.862 | 0.884 | 0.929 | 0.779 | 0.98 |
| 2 | Qwen3-8B | 0.861 | 0.888 | 0.912 | 0.779 | 1.00 |
| 3 | Phi-4-AWQ | 0.853 | 0.901 | 0.869 | 0.754 | 0.96 |
| 4 | GPT-4o-mini | 0.834 | 0.904 | 0.779 | 0.758 | 0.98 |
| 5 | Gemma-3-27B GPTQ | 0.810 | 0.879 | 0.727 | 0.775 | 0.98 |
| 6 | Ministral-8B | 0.766 | 0.864 | 0.585 | 0.789 | 0.96 |
| 7 | GPT-4o | 0.762 | 0.852 | 0.596 | 0.775 | 0.92 |

**Latenz (Avg ms):**

| Modell | Avg | p50 | p95 | p99 |
|--------|-----|-----|-----|-----|
| GPT-4o | 817 | 708 | 1384 | 1592 |
| Gemma-3-27B GPTQ | 1514 | 1517 | 1978 | 2333 |
| GPT-4o-mini | 2130 | 2022 | 3278 | 4238 |
| Ministral-8B | 2258 | 1560 | 5728 | 9061 |
| Phi-4 AWQ | 5643 | 4966 | 9521 | 10266 |
| Qwen3-32B AWQ | 10335 | 9334 | 15240 | 22309 |
| Qwen3-8B | 21529 | 19605 | 36595 | 51467 |

**Empfehlungen:**
- **Quality-First:** Qwen3-32B-AWQ (Quality 0.862, Keyword Cov. 0.929)
- **Cost-First:** GPT-4o-mini (Quality 0.834, $0.013)
- **Balanced:** GPT-4o-mini (Quality 0.834, $0.013)
- **Latenz-First (Self-Hosted):** Gemma-3-27B GPTQ (1514ms, schneller als GPT-4o-mini)

**Key Findings:**
1. GPT-4o (teuerstes API-Modell) hat die niedrigste Quality — empirisches Testen ist essentiell
2. Self-Hosted Modelle koennen API-Modelle bei Qualitaet UND Latenz schlagen
3. Qwen3 Thinking Mode verursacht extreme Latenz (~10-21s), liefert aber beste Keyword Coverage
4. Quantisierung (AWQ/GPTQ) ermoeglicht Mid-Tier Modelle auf Consumer-GPUs ohne relevanten Qualitaetsverlust
5. Es gibt kein "bestes" Modell — die Wahl haengt vom Use Case ab (Quality vs. Latenz vs. Kosten)

### Output

`FINAL_PIPELINE` = Optimale End-to-End Konfiguration (Use-Case-abhaengig, siehe Empfehlungen)

### Status

- [x] Feature Branch erstellt
- [x] vLLM-Integration gefixt (OpenAILike statt OpenAI)
- [x] CostTracker + Latenz-Percentile implementiert
- [x] Faithfulness-Metrik aktivierbar
- [x] Dateinamen mit Modell-Info
- [x] K8s vLLM Deployments (small, mid, large)
- [x] Workflow YAML + Makefile Targets
- [x] 7 von 8 Experimenten durchgefuehrt (Llama-70B: keine GPU-Kapazitaet)
- [x] Vergleichsreport generiert
- [x] Baseline eingefroren

Ergebnisse: [PHASE7_LLM_SHOOTOUT.md](PHASE7_LLM_SHOOTOUT.md)

---

## Phase 8: End-to-End Evaluation (Blog Post 9)

**Ziel:** Finale Bilanz — optimierte Pipeline vs. naive Baseline.

**Keine neuen Experimente**, sondern Analyse der Ergebnisse aus Phase 1-7.

### Pipeline-Vergleich

| Komponente | Naive Baseline | Optimierte Pipeline |
|------------|----------------|---------------------|
| Chunking | fixed_256_25 | recursive_1024_100 |
| Embedding | bge-base-en-v1.5 (768d) | e5-large-v2 (1024d) |
| VectorDB | ChromaDB | Qdrant |
| Search | Dense | Dense |
| Reranking | None | None |
| Synthesis | tree_summarize / 0.0 | tree_summarize / 0.0 |
| LLM | GPT-4o-mini | GPT-4o-mini |

### Retrieval-Ergebnisse (k=5)

| Metrik | Naive | Optimiert | Delta |
|--------|:-----:|:---------:|:-----:|
| Precision@5 | 0.808 | 0.888 | **+9.9%** |
| Recall@5 | 0.613 | 0.673 | **+9.8%** |
| MRR@5 | 0.865 | 0.955 | **+10.4%** |
| nDCG@5 | 0.865 | 0.937 | **+8.3%** |

### Per-Layer Impact Ranking

1. **Chunking + Embedding (Phase 1+2):** groesster Effekt (MRR +0.090)
2. **VectorDB (Phase 3):** marginaler Gewinn (nDCG +0.002), aber bessere Latenz
3. **Search Strategy (Phase 4):** Dense gewann — Hybrid brachte keinen Gewinn
4. **Reranking (Phase 5):** None gewann — kein Reranker verbesserte Baseline
5. **Synthesis (Phase 6):** tree_summarize/0.0 — zuverlaessige Negative-Test-Ablehnung
6. **LLM (Phase 7):** Qwen3-8B bester Quality Score (+3.2% vs GPT-4o-mini)

### Status

- Report-Script: `scripts/pipeline/run_end_to_end_report.py`
- Report: `docs/PHASE8_END_TO_END.md`
- Naive Synthesis-Eval: ausstehend (Cluster-Run noetig, ~$0.01)
- `make end-to-end-report` regeneriert den Report nach Vorliegen der Synthesis-Daten
