# Phase 5: Reranking

> Begriffe und Metriken: [GLOSSARY.md](GLOSSARY.md)

**Ziel:** Verbessert ein Second-Stage Reranker die Retrieval-Qualitaet gegenueber reiner Dense Search?

**Frozen:** Knowledge Base, `BASELINE_CHUNKING` = `recursive_1024_100`, `BASELINE_EMBEDDING` = `intfloat/e5-large-v2`, `BASELINE_VECTOR_DB` = `qdrant`, `BASELINE_SEARCH` = `dense`
**Variable:** Reranking-Modell (none / CrossEncoder / Seq-Cls / LLM-based)

## Ansatz

### Architektur

Reranking ist ein Eval-Time-Schritt — kein neues Indexing noetig. Die Pipeline holt
`retrieve_k=100` Kandidaten per Dense Search aus der bestehenden Qdrant-Collection
und laesst sie vom Reranker neu sortieren. Aus den reranked Ergebnissen werden die
finalen Top-k (5/10/20) ausgewaehlt.

```
Query → E5-large-v2 Embedding → Qdrant Dense Search (k=100)
         → Reranker (GPU) → Top-k (5/10/20) → Evaluation
```

### Drei Reranker-Architekturen

Die vier Modelle verteilen sich auf drei unterschiedliche Architekturen:

| Architektur | Modell | Library | Scoring |
|-------------|--------|---------|---------|
| Cross-Encoder (Seq.Cls.) | `BAAI/bge-reranker-v2-m3` | sentence-transformers | `CrossEncoder.predict()` |
| Seq-Cls (generativ konvertiert) | `michaelfeil/mxbai-rerank-*-v2-seq` | transformers | `logits[:, 1]` (relevant class) |
| LLM-based | `Qwen/Qwen3-Reranker-0.6B` | transformers | P(yes) via Softmax |

**Warum drei Klassen?** Die mxbai-rerank-v2 Modelle sind Qwen2-basierte generative
Reranker (keine Standard-CrossEncoder). Sie funktionieren nicht mit
`sentence_transformers.CrossEncoder`. Qwen3-Reranker nutzt ein CausalLM mit
yes/no Token-Wahrscheinlichkeiten. Jede Architektur braucht eigene Inference-Logik.

### Latenz-Tracking

Drei separate Latenz-Metriken pro Query:
- `search_ms` — nur Vector-DB-Suche (vergleichbar mit Baseline)
- `rerank_ms` — nur Reranking-Modell
- `total_ms` — search + rerank (User-facing Latenz)

Jeweils als Mean, p50, p95, p99 aggregiert.

## Experiment-Matrix

| # | Strategie | Modell | Params | Architektur |
|---|-----------|--------|--------|-------------|
| 1 | None (Baseline) | - | - | - |
| 2 | Cross-Encoder | BAAI/bge-reranker-v2-m3 | 568M | XLMRoberta Seq.Class. |
| 3 | Seq-Cls (generativ) | michaelfeil/mxbai-rerank-base-v2-seq | 0.5B | Qwen2 Seq.Class. |
| 4 | Seq-Cls (generativ) | michaelfeil/mxbai-rerank-large-v2-seq | 1.5B | Qwen2 Seq.Class. |
| 5 | LLM-based | Qwen/Qwen3-Reranker-0.6B | 0.6B | Qwen3 CausalLM |

Alle Modelle Apache 2.0 lizenziert. Jina Reranker v3 (CC-BY-NC 4.0) bewusst ausgeschlossen.
Alle Experimente auf T4 GPU (16 GB VRAM), `retrieve_k=100`.

### Pipeline

```bash
# Baseline (kein Reranking)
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

## Ergebnisse

### Retrieval-Qualitaet

#### k=5

| Strategie | Precision@5 | Recall@5 | MRR@5 | nDCG@5 |
|-----------|------------|---------|-------|--------|
| **Baseline (kein Reranking)** | 0.888 | 0.673 | 0.955 | 0.937 |
| BGE-reranker-v2-m3 | 0.864 | 0.628 | 0.940 | 0.923 |
| mxbai-rerank-base-v2 | 0.864 | 0.545 | **0.965** | 0.943 |
| mxbai-rerank-large-v2 | 0.788 | 0.473 | 0.917 | 0.900 |
| **Qwen3-Reranker-0.6B** | **0.916** | **0.710** | 0.957 | **0.949** |

#### k=10

| Strategie | Precision@10 | Recall@10 | MRR@10 | nDCG@10 |
|-----------|-------------|----------|--------|---------|
| **Baseline (kein Reranking)** | 0.858 | 0.775 | 0.955 | 0.931 |
| BGE-reranker-v2-m3 | 0.876 | 0.752 | 0.943 | 0.918 |
| mxbai-rerank-base-v2 | 0.828 | 0.677 | **0.965** | 0.921 |
| mxbai-rerank-large-v2 | 0.798 | 0.615 | 0.919 | 0.890 |
| **Qwen3-Reranker-0.6B** | **0.902** | **0.823** | 0.957 | **0.941** |

#### k=20

| Strategie | Precision@20 | Recall@20 | MRR@20 | nDCG@20 |
|-----------|-------------|----------|--------|---------|
| **Baseline (kein Reranking)** | 0.850 | **0.832** | 0.955 | 0.924 |
| BGE-reranker-v2-m3 | 0.875 | 0.815 | 0.943 | 0.915 |
| mxbai-rerank-base-v2 | 0.819 | 0.795 | **0.965** | 0.913 |
| mxbai-rerank-large-v2 | 0.812 | 0.740 | 0.919 | 0.893 |
| **Qwen3-Reranker-0.6B** | **0.886** | 0.828 | 0.957 | **0.936** |

### Reranking-Latenz

| Modell | Rerank p50 (ms) | Rerank p95 (ms) | Rerank Mean (ms) | Total Mean (ms) |
|--------|----------------|----------------|-------------------|-----------------|
| Baseline | - | - | - | ~50 |
| BGE-reranker-v2-m3 | 4,765 | 6,343 | 4,916 | 4,929 |
| mxbai-rerank-base-v2 | 10,634 | 14,561 | 10,969 | 10,986 |
| mxbai-rerank-large-v2 | 36,497 | 50,062 | 37,439 | 37,457 |
| Qwen3-Reranker-0.6B | 14,258 | 19,560 | 14,705 | 14,722 |

Alle Latenzen bei retrieve_k=100 auf T4 GPU (16 GB VRAM).

## Analyse

### Qwen3 ist der einzige Gewinner

Qwen3-Reranker-0.6B ist das einzige Modell, das die Baseline bei k=5 in **allen
vier Metriken** uebertrifft:

| Metrik | Baseline | Qwen3 | Delta |
|--------|----------|-------|-------|
| Precision@5 | 0.888 | 0.916 | **+2.8%** |
| Recall@5 | 0.673 | 0.710 | **+5.5%** |
| MRR@5 | 0.955 | 0.957 | +0.2% |
| nDCG@5 | 0.937 | 0.949 | **+1.3%** |

Auch bei k=10 und k=20 bleibt Qwen3 konsistent das beste Reranking-Modell.

### BGE verschlechtert fast alles

BGE-reranker-v2-m3 (Cross-Encoder) verschlechtert Precision, Recall und nDCG
bei k=5. Niedrigste Reranking-Latenz (~5s), aber kein Qualitaetsgewinn.
Moegliche Ursache: Domain Mismatch (auf MS MARCO/Web-Suche trainiert, nicht
auf AWS-Zertifizierungsinhalte).

### mxbai: Bester MRR, aber Recall-Einbruch

mxbai-rerank-base-v2 erreicht den hoechsten MRR (0.965), verliert aber stark
beim Recall (0.545 bei k=5 vs. 0.673 Baseline). Der Reranker sortiert relevante
Dokumente aggressiv um, wobei einige verdraengt werden.

mxbai-rerank-large-v2 ist das schlechteste Modell: niedrigste Metriken bei
gleichzeitig hoechster Latenz (37s pro Query). Groesser ist hier nicht besser.

### Baseline ist bereits sehr stark

Die Dense-Retrieval-Baseline (MRR 0.955, nDCG 0.937) laesst wenig Headroom
fuer Verbesserungen. Das ist konsistent mit den Ergebnissen aus Phase 4:
E5-large-v2 erfasst die Semantik der AWS-Dokumentation sehr gut.

### Latenz ist prohibitiv

Selbst das schnellste Reranking-Modell (BGE, ~5s) verlaengert die Query-Latenz
um den Faktor 100x gegenueber reiner Dense Search (~50ms). Qwen3 liegt bei ~15s.
Mit Optimierungen (kleineres retrieve_k, schnellere GPU, Quantisierung) waere
1-2s erreichbar, aber das erfordert zusaetzliche GPU-Infrastruktur.

## Entscheidung

**Winner: None (kein Reranking)**

Begruendung:
- Baseline ist bereits stark (MRR 0.955, nDCG 0.937)
- Qwen3 liefert moderate Verbesserungen (+1.3% nDCG, +2.8% Precision bei k=5)
- Aber: ~15s Latenz pro Query (100x langsamer als Baseline)
- GPU-Abhaengigkeit fuer den Reranking-Schritt
- Kosten-Nutzen-Verhaeltnis rechtfertigt die Komplexitaet nicht

**Anmerkung fuer andere Corpora:** Bei schwaecher rankenden Embedding-Modellen
oder heterogenen Corpora kann Reranking deutlich staerkere Verbesserungen zeigen.
Qwen3-Reranker-0.6B waere die empfohlene Wahl. Die Infrastruktur bleibt im
Codebase verfuegbar.

## Output

`BASELINE_RERANKING` = **`none`** (kein Reranking, Dense Retrieval ist ausreichend)

Eingefrorene Konfiguration fuer Phase 6:
- `BASELINE_CHUNKING` = `recursive_1024_100`
- `BASELINE_EMBEDDING` = `intfloat/e5-large-v2` (1024d)
- `BASELINE_VECTOR_DB` = `qdrant`
- `BASELINE_SEARCH` = `dense`
- `BASELINE_RERANKING` = `none`

## Neue Code-Komponenten (wiederverwendbar)

Obwohl kein Reranking als Baseline gewaehlt wurde, bleibt die Infrastruktur
fuer kuenftige Experimente:

- `src/rag_experiments/rerankers/cross_encoder_reranker.py` — sentence-transformers CrossEncoder
- `src/rag_experiments/rerankers/mxbai_reranker.py` — transformers AutoModelForSequenceClassification
- `src/rag_experiments/rerankers/qwen_reranker.py` — transformers AutoModelForCausalLM (yes/no Scoring)
- Factory: `create_reranker({'strategy': 'cross_encoder|mxbai|qwen', 'model': ...})`
- Pipeline: `run_eval.py --rerank-model MODEL --rerank-model-type TYPE --retrieve-k K`
- Workflow: `workflows/rerank-eval-pipeline.yaml` (GPU-faehig)
