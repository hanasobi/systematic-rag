# Phase 3: Vector Database

> Begriffe und Metriken: [GLOSSARY.md](GLOSSARY.md)

**Ziel:** Beste self-hosted Vector DB fuer unseren Use Case finden.

**Frozen:** Knowledge Base, `BASELINE_CHUNKING` = `recursive_1024_100`, `BASELINE_EMBEDDING` = `intfloat/e5-large-v2`
**Variable:** Vector Database Engine
**Modus:** Server (alle DBs als StatefulSet auf EKS, gleiche Hardware)

## Experiment-Matrix

| # | DB | Version | HNSW | Port(s) |
|---|-----|---------|------|---------|
| 1 | ChromaDB | 1.5.5 | default | 8000 |
| 2 | Qdrant | 1.13.2 | default | 6333, 6334 (gRPC) |
| 3 | Weaviate | 1.28.4 | default | 8080, 50051 (gRPC) |

Alle DBs liefen als **einzelnes StatefulSet** (1 Replica) auf dem gleichen EKS Node-Typ
(`cpu-compute`), mit identischem PVC (20Gi, gp3) und gleichen Resource Limits
(Request: 2Gi/500m, Limit: 4Gi/2 CPU).

Gleicher Index: `recursive_1024_100__e5-large-v2` (150k Chunks, 1024d Vektoren).

## Infrastruktur

### Architektur

```
EKS Cluster (my-eks-cluster)
└── Namespace: ml-models
    ├── StatefulSet: {chromadb|qdrant|weaviate}  (sequentiell, nicht gleichzeitig)
    │   ├── PVC: 20Gi (gp3)
    │   └── Service: ClusterIP
    ├── Argo Workflow: indexing-pipeline  → schreibt in laufenden Server
    └── Argo Workflow: eval-pipeline     → queried laufenden Server
```

### Workflow pro DB

```
1. kubectl apply  (StatefulSet deployen)
2. make argo-index (Chunks + Embeddings von S3 laden, in Server indexieren)
3. make argo-eval  (53 Queries × k=5,10,20 gegen Server auswerten)
4. Ergebnisse von S3 herunterladen
5. kubectl delete  (StatefulSet runterfahren)
6. Naechste DB
```

### Manifeste

- `k8s/vectordbs/chromadb.yaml` — ChromaDB StatefulSet + Service
- `k8s/vectordbs/qdrant.yaml` — Qdrant StatefulSet + Service
- `k8s/vectordbs/weaviate.yaml` — Weaviate StatefulSet + Service

## Ergebnisse

### Retrieval-Qualitaet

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

**Fazit:** Retrieval-Qualitaet ist ueber alle drei DBs praktisch identisch. Das ist
erwartet — gleiche Embeddings, gleiche Chunks, gleicher HNSW-Algorithmus. Minimale
Unterschiede bei Recall/Precision stammen von numerischen Rundungsdifferenzen bei der
Cosine-Distanz-Berechnung.

### Search-Latenz

| k | ChromaDB (ms) | Qdrant (ms) | Weaviate (ms) |
|---|:-------------:|:-----------:|:-------------:|
| 5 | p50=4.65, mean=4.65 | p50=49.61, mean=49.78 | **p50=3.55, mean=3.55** |
| 10 | p50=5.17, mean=5.22 | p50=49.44, mean=50.23 | **p50=4.35, mean=4.37** |
| 20 | p50=6.17, mean=6.17 | p50=4.90, mean=9.21 | **p50=6.37, mean=6.34** |

#### Detaillierte Latenz-Verteilung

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

## Analyse

### Latenz-Verhalten

**Weaviate** zeigt die niedrigste und konsistenteste Latenz:
- 3.5ms bei k=5 bis 6.3ms bei k=20
- Sehr enge Verteilung (p50 ≈ mean, p95 nur ~10% ueber p50)
- Linearer Anstieg mit k — erwartetes Verhalten

**ChromaDB** liegt knapp dahinter:
- 4.6ms bei k=5 bis 6.2ms bei k=20
- Ebenfalls sehr konsistent und linear

**Qdrant** hat eine Anomalie:
- k=20 ist schnell (p50=4.9ms), aber k=5 und k=10 zeigen einen ~50ms Floor
- Die Anomalie ist konsistent (reproduzierbar, unabhaengig von Query-Reihenfolge)
- Auch nach Warmup (alle Queries mit max(k) vorab) bleibt der Effekt bestehen
- Da ChromaDB und Weaviate ueber die gleiche Netzwerk-Strecke (gleicher Namespace,
  gleicher Node-Typ) keine solche Anomalie zeigen, ist sie Qdrant-spezifisch
- Moegliche Ursache: Internes Batching/Buffering bei kleinen Antwort-Payloads

### Warum die Qualitaet identisch ist

Alle drei DBs verwenden den gleichen HNSW-Algorithmus mit Default-Parametern.
Bei identischen Eingangsdaten (gleiche Embeddings, gleiche Chunks) liefert HNSW
deterministisch die gleichen Nearest Neighbors. Minimale Unterschiede bei MRR
(ChromaDB 0.945 vs. Qdrant/Weaviate 0.955) koennen durch Unterschiede in der
Cosine-Distanz-Implementierung (Float32-Rundung, SIMD-Optimierungen) entstehen.

### Methodische Anmerkung

Die Experimente liefen mit **HNSW Default-Parametern** fuer alle drei DBs.
Eine separate HNSW-Parametersuche (ef_construction, M) wurde nicht durchgefuehrt,
da die Retrieval-Qualitaet bereits bei Defaults praktisch identisch ist. HNSW-Tuning
wuerde primaer die Indexierungs-Geschwindigkeit und den Speicherverbrauch beeinflussen,
weniger die Search-Latenz bei 150k Chunks (weit unter dem Skalierungslimit von HNSW).

### Lessons Learned

**1. Systematisches Benchmarking deckt Unerwartetes auf.**
Die Qdrant-Latenz-Anomalie (~50ms Floor bei k=5/k=10) waere ohne kontrollierten
Vergleich unter identischen Bedingungen nicht aufgefallen. In einem Ad-hoc-Setup
haette man die 50ms womoeglich als "normal" akzeptiert. Erst der direkte Vergleich
mit ChromaDB und Weaviate (gleicher Namespace, gleicher Node-Typ, gleiche Daten)
machte klar, dass es sich um ein Qdrant-spezifisches Verhalten handelt.

**2. Performance allein reicht nicht als Entscheidungskriterium.**
Wenn alle Kandidaten die Mindestanforderungen erfuellen (hier: Retrieval-Qualitaet
identisch, Latenz im einstelligen ms-Bereich), werden andere Aspekte wichtiger:
Feature-Reife (Hybrid Search, Metadata Filtering), Flexibilitaet (Replicas, Sharding),
und Kompatibilitaet mit den naechsten Phasen. Der Latenz-Gewinner (Weaviate) schied
wegen langsamer Indexierung aus. Der zweitschnellste (ChromaDB) wegen fehlender
Features. Die beste Gesamtbewertung ging an Qdrant — trotz der Latenz-Anomalie.

**3. Ergebnisse sind Dataset- und Scale-abhaengig.**
Unser Dataset (150k Chunks, 53 Queries) ist klein. Bei deutlich groesseren Datasets
(Millionen von Vektoren) koennten sich die Verhaeltnisse verschieben — HNSW-Parameter
werden relevanter, Speicherverbrauch und Indexierungs-Geschwindigkeit bekommen mehr
Gewicht, und Latenz-Unterschiede koennen sich verstaerken oder umkehren. Die richtige
DB haengt vom konkreten Use Case ab: Datenvolumen, Query-Muster, Skalierungsanforderungen,
und welche Features man tatsaechlich braucht.

## Entscheidung

**Winner: Qdrant**

Die reine Latenz-Performance spricht fuer ChromaDB/Weaviate, aber die Entscheidung
beruecksichtigt auch Feature-Reife und Anforderungen der naechsten Phasen:

- **Hybrid Search (Phase 4)**: Qdrant hat nativen Sparse+Dense Support (seit v1.7,
  battle-tested). ChromaDB hat erst seit November 2025 Sparse-Vector-Support —
  noch sehr frisch. Weaviate hat nativen Hybrid Search, scheidet aber wegen
  Indexierungs-Geschwindigkeit aus.
- **Metadata Filtering**: Qdrant bietet das maechtigste Filtering —
  beliebig tief verschachtelte Conditions, `text_match`, `geo_filter`, `is_null`,
  explizit steuerbares Payload Indexing. Relevant fuer Cert-Filtering
  (`cert_SAA-C03`, `cert_MLA-C01`) und spaetere Erweiterungen.
- **Skalierung**: Qdrant unterstuetzt Sharding und Replicas out-of-the-box.
  ChromaDB ist Single-Node ohne Replikation.
- **Indexierungs-Geschwindigkeit**: Qdrant und ChromaDB sind beide schnell.
  Weaviate war deutlich langsamer — ein Nachteil fuer iterative Experimente.
- **Latenz-Anomalie**: Qdrant zeigt einen ~50ms Floor bei k=5/k=10, der
  weiter untersucht werden muss. Bei k=20 ist Qdrant mit p50=4.9ms auf
  dem Niveau von ChromaDB/Weaviate. Die Anomalie koennte mit Config-Tuning
  oder einem Versionsupdate behoben werden.
- **Qualitaet**: Identisch ueber alle drei DBs.

## Output

`BASELINE_VECTOR_DB` = **Qdrant** (Server-Modus, Default HNSW)

Eingefrorene Konfiguration fuer Phase 4:
- Chunking: `recursive_1024_100`
- Embedding: `intfloat/e5-large-v2`
- Vector DB: Qdrant (Server, Port 6333)
- Index: `recursive_1024_100__e5-large-v2`

---

## Reproduktion

### Voraussetzungen

- EKS Cluster mit Namespace `ml-models`
- Node-Group `cpu-compute` mit Tolerations
- StorageClass `gp3`
- Argo Workflows installiert
- Docker Image gebaut und in ECR gepusht
- Chunks + Embeddings in S3 vorhanden (aus Phase 1+2)

### Docker Image bauen

```bash
make docker-build docker-push
```

### ChromaDB

```bash
# 1. Deploy
make k8s-deploy-vectordb VECTORDB_TYPE=chromadb

# 2. Indexieren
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

# 4. Ergebnisse herunterladen
aws s3 sync s3://my-rag-experiments/data/evaluation/results/ \
    data/evaluation/results/

# 5. Teardown
make k8s-teardown-vectordb VECTORDB_TYPE=chromadb
```

### Qdrant

```bash
# 1. Deploy
make k8s-deploy-vectordb VECTORDB_TYPE=qdrant

# 2. Indexieren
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

# 4. Ergebnisse herunterladen
aws s3 sync s3://my-rag-experiments/data/evaluation/results/ \
    data/evaluation/results/

# 5. Teardown
make k8s-teardown-vectordb VECTORDB_TYPE=qdrant
```

### Weaviate

```bash
# 1. Deploy
make k8s-deploy-vectordb VECTORDB_TYPE=weaviate

# 2. Indexieren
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

# 4. Ergebnisse herunterladen
aws s3 sync s3://my-rag-experiments/data/evaluation/results/ \
    data/evaluation/results/

# 5. Teardown
make k8s-teardown-vectordb VECTORDB_TYPE=weaviate
```

### Makefile-Referenz

Alle relevanten Makefile-Targets und Variablen:

```bash
# Variablen (mit Defaults)
VECTORDB_TYPE=chromadb        # chromadb | qdrant | weaviate
VECTORDB_HOST=                # leer = embedded, gesetzt = server
VECTORDB_PORT=                # DB-spezifisch (8000/6333/8080)
MLFLOW_EXPERIMENT=            # MLflow Experiment-Name
INDEX_CONFIG=recursive_1024_100__e5-large-v2
MODEL=intfloat/e5-large-v2
MODEL_TYPE=e5
K_VALUES="5 10 20"

# Targets
make k8s-deploy-vectordb      # StatefulSet deployen
make k8s-teardown-vectordb    # StatefulSet runterfahren
make argo-index               # Indexierungs-Workflow starten
make argo-eval                # Evaluation-Workflow starten
make argo-apply               # WorkflowTemplates auf Cluster anwenden
```
