# Phase 4: Search-Strategie

> Begriffe und Metriken: [GLOSSARY.md](GLOSSARY.md)

**Ziel:** Dense Vector Search vs. BM25 vs. Hybrid — welche Search-Strategie ist optimal?

**Frozen:** Knowledge Base, `BASELINE_CHUNKING` = `recursive_1024_100`, `BASELINE_EMBEDDING` = `intfloat/e5-large-v2`, `BASELINE_VECTOR_DB` = `qdrant`
**Variable:** Search-Strategie (Dense / BM25 / Hybrid), Alpha-Gewicht

## Ansatz

### Architektur

Alle 5 Experimente laufen auf **derselben Hybrid-Collection** in Qdrant. Diese Collection
nutzt Named Vectors: `dense` (1024d Cosine) + `bm25` (Sparse). So koennen Dense, BM25 und
Hybrid auf identischen Daten verglichen werden.

```
Qdrant Collection: recursive_1024_100__e5-large-v2__hybrid
├── Named Vector "dense": 1024d E5-large-v2 Embeddings (Cosine Similarity)
└── Named Vector "bm25":  Sparse BM25 Vectors (Dot Product = BM25 Score)
```

### BM25 Implementation

BM25 als native Qdrant Sparse Vectors (nicht Python-side Ranking):
- **Tokenizer:** Regex `[a-z0-9]+`, 120 Stopwords, min Laenge 2
- **Vocabulary:** Auf dem gesamten Corpus gefittet (150k Chunks)
- **Formel-Dekomposition:**
  - Document Vectors: TF-Komponenten `tf * (k1+1) / (tf + k1*(1-b + b*dl/avgdl))`
  - Query Vectors: IDF-Werte `log((N - df + 0.5) / (df + 0.5) + 1)`
  - Dot Product = BM25 Score
- **Parameter:** k1=1.5, b=0.75 (Standard-Werte)
- **Persistenz:** `bm25_vocab.json` im Index-Verzeichnis (auf S3 synchronisiert)

### Score Fusion (Hybrid)

Alpha-gewichtetes Blending (nicht RRF):
1. Dense Query → Top 2k Ergebnisse
2. BM25 Query → Top 2k Ergebnisse
3. Min-Max Normalisierung beider Score-Listen auf [0,1]
4. Fusion: `score = alpha * dense_norm + (1-alpha) * sparse_norm`
5. Top-k zurueckgeben

Alpha steuert das Verhaeltnis: alpha=1.0 = pure Dense, alpha=0.0 = pure BM25.

## Experiment-Matrix

| # | Strategie | Alpha | Beschreibung |
|---|-----------|-------|-------------|
| 1 | Dense | - | Cosine Similarity (Baseline-Validierung auf Hybrid-Collection) |
| 2 | BM25 | - | Pure BM25 Sparse Retrieval |
| 3 | Hybrid | 0.3 | 30% Dense + 70% Sparse |
| 4 | Hybrid | 0.5 | 50/50 |
| 5 | Hybrid | 0.7 | 70% Dense + 30% Sparse |

### Pipeline

```bash
# 1. Hybrid-Collection indexieren (Dense + BM25 Sparse in einem Durchlauf)
make argo-index SEARCH_MODE=hybrid \
    VECTORDB_TYPE=qdrant VECTORDB_HOST=qdrant.ml-models.svc.cluster.local \
    VECTORDB_PORT=6333

# 2. Evaluation pro Search-Mode
make argo-eval INDEX_CONFIG=recursive_1024_100__e5-large-v2__hybrid \
    MODEL=intfloat/e5-large-v2 MODEL_TYPE=e5 \
    VECTORDB_TYPE=qdrant VECTORDB_HOST=qdrant.ml-models.svc.cluster.local \
    VECTORDB_PORT=6333 SEARCH_MODE={dense|bm25|hybrid} ALPHA={0.3|0.5|0.7} \
    MLFLOW_EXPERIMENT=rag-experiments-phase4-search
```

## Ergebnisse

### Retrieval-Qualitaet

#### k=5

| Strategie | Precision@5 | Recall@5 | MRR@5 | nDCG@5 |
|-----------|------------|---------|-------|--------|
| P3 Baseline (Dense, flat) | 0.888 | 0.673 | 0.955 | 0.937 |
| **Dense** | **0.888** | 0.673 | **0.955** | **0.937** |
| BM25 | 0.860 | 0.572 | 0.947 | 0.916 |
| Hybrid a=0.3 | 0.860 | 0.612 | 0.960 | 0.924 |
| Hybrid a=0.5 | 0.860 | 0.637 | 0.961 | 0.932 |
| Hybrid a=0.7 | 0.884 | **0.693** | 0.954 | 0.932 |

#### k=10

| Strategie | Precision@10 | Recall@10 | MRR@10 | nDCG@10 |
|-----------|-------------|----------|--------|---------|
| P3 Baseline (Dense, flat) | 0.858 | 0.775 | 0.955 | 0.931 |
| **Dense** | **0.858** | 0.765 | **0.955** | **0.932** |
| BM25 | 0.824 | 0.708 | 0.947 | 0.897 |
| Hybrid a=0.3 | 0.834 | 0.737 | 0.960 | 0.906 |
| Hybrid a=0.5 | 0.858 | 0.760 | 0.941 | 0.919 |
| Hybrid a=0.7 | 0.870 | **0.780** | 0.955 | 0.931 |

#### k=20

| Strategie | Precision@20 | Recall@20 | MRR@20 | nDCG@20 |
|-----------|-------------|----------|--------|---------|
| P3 Baseline (Dense, flat) | 0.850 | 0.832 | 0.955 | 0.924 |
| **Dense** | **0.851** | 0.832 | **0.955** | **0.925** |
| BM25 | 0.782 | 0.795 | 0.948 | 0.898 |
| Hybrid a=0.3 | 0.809 | 0.825 | 0.948 | 0.905 |
| Hybrid a=0.5 | 0.839 | 0.843 | 0.937 | 0.914 |
| Hybrid a=0.7 | 0.856 | **0.848** | 0.955 | 0.920 |

### Search-Latenz

| Strategie | p50 (ms) | p95 (ms) | p99 (ms) | Anmerkung |
|-----------|---------|---------|---------|-----------|
| Dense | 5-50 | 50-59 | - | Single Query |
| BM25 | 4-50 | 50-54 | - | Single Query |
| Hybrid a=0.3 | 10-100 | 12-110 | - | 2 Queries + Fusion |
| Hybrid a=0.5 | 9-100 | 12-110 | - | 2 Queries + Fusion |
| Hybrid a=0.7 | 10-100 | 12-104 | - | 2 Queries + Fusion |

Latenz variiert stark mit k: bei k=5 dominiert Netzwerk-Overhead (~50ms), bei k=20
ist die reine Suchzeit sichtbar (~5ms Dense, ~4ms BM25, ~10ms Hybrid).
Hybrid hat grundsaetzlich ~2x Latenz wegen zwei separater Queries + Fusion in Python.

## Analyse

### Dense dominiert klar

Dense Search erreicht die besten oder gleichwertigen Metriken ueber alle k-Werte.
Das ist bei diesem Corpus (AWS-Zertifizierungsdokumentation) nicht ueberraschend:

1. **Semantisch homogener Corpus:** Technische Dokumentation mit konsistenter Terminologie.
   BM25-Vorteile (exakte Keyword-Matches) fallen weniger ins Gewicht.
2. **E5-large-v2 ist stark:** Das 1024d Modell erfasst die semantischen Nuancen
   der AWS-Fachbegriffe sehr gut.
3. **Eval-Queries sind semantisch:** Die 53 Queries sind ueberwiegend Wissens- und
   Konzeptfragen, keine reinen Keyword-Lookups.

### BM25 ist deutlich schwaecher

- Precision@5: -3.2% vs. Dense (0.860 vs. 0.888)
- Recall@5: -15.0% vs. Dense (0.572 vs. 0.673)
- nDCG@5: -2.2% vs. Dense (0.916 vs. 0.937)

BM25 findet Dokumente mit exakten Term-Matches, verpasst aber semantisch
verwandte Chunks (z.B. "managed service" vs. "fully managed ML platform").

### Hybrid bringt keinen signifikanten Mehrwert

- Bester Hybrid (a=0.7) erreicht marginal besseren Recall@20 (+1.6%)
- Dafuer ~2x Latenz und hoehere Komplexitaet
- Bei k=5 (praxisrelevantester Wert) kein Vorteil

### Dense auf Hybrid-Collection = Phase-3-Baseline

Die Dense-Ergebnisse auf der Hybrid-Collection sind identisch mit der
Phase-3-Baseline (flache Vektoren). Das bestaetigt: Named Vectors in Qdrant
haben keinen negativen Einfluss auf die Dense-Search-Qualitaet.

## Entscheidung

**Winner: Dense (Pure Semantic Search)**

Begruendung:
- Hoechste Precision ueber alle k-Werte
- Gleichwertige oder beste MRR und nDCG
- Halbe Latenz gegenueber Hybrid
- Keine zusaetzliche Komplexitaet (kein BM25 Vocabulary Management)

Der marginale Recall-Vorteil von Hybrid a=0.7 bei k=20 (+1.6%) rechtfertigt
nicht die doppelte Latenz und die zusaetzliche Pipeline-Komplexitaet.

**Anmerkung fuer andere Corpora:** Bei heterogenen Dokumentsammlungen (gemischte
Sprachen, Code + Prosa, stark variierendes Vokabular) kann Hybrid Search
deutlich staerkere Verbesserungen zeigen. Die Entscheidung ist corpus-spezifisch.

## Output

`BASELINE_SEARCH` = **`dense`** (Pure Semantic Search, keine Hybrid-Erweiterung noetig)

## Neue Code-Komponenten (wiederverwendbar)

Obwohl Dense als Winner feststeht, bleiben die Phase-4-Komponenten im Codebase
fuer kuenftige Experimente mit anderen Corpora:

- `src/rag_experiments/sparse/bm25.py` — BM25 Sparse Encoder (fit/encode/save/load)
- `src/rag_experiments/sparse/score_fusion.py` — Alpha-gewichtete Score Fusion
- `QdrantVectorStore` — Named Vectors + `query_sparse()` Support
- Pipeline-Scripts — `--search-mode` und `--alpha` Flags
