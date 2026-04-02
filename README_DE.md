# Systematic RAG

Systematische, experimentgetriebene RAG-Pipeline-Optimierung mit **Layered Baseline Optimization**.
Jede Pipeline-Komponente wird isoliert optimiert und eingefroren, bevor die naechste Schicht evaluiert wird.

*[English Version](README.md)*

## Kernergebnisse

Optimierte Pipeline vs. naive Baseline (53 Queries, AWS-Zertifizierungs-Domaene):

| Metrik | Naiv | Optimiert | Verbesserung |
|--------|:----:|:---------:|:------------:|
| MRR@5 | 0.865 | 0.955 | **+10.4%** |
| Precision@5 | 0.808 | 0.888 | **+9.9%** |
| Halluzinationsrate | 42% | 24% | **-43%** |
| Answer Relevance | 0.834 | 0.904 | **+8.4%** |

Groesster Hebel: **Chunking + Embedding** (Phase 1+2) — verantwortlich fuer den Grossteil der Retrieval-Verbesserung.
Vollstaendige Analyse in [docs/PHASE8_END_TO_END.md](docs/PHASE8_END_TO_END.md). Alle Docs auf [Englisch](docs/) und [Deutsch](docs/) (_DE.md) verfuegbar.

## Methodik

Jede Phase optimiert exakt **eine Variable**, waehrend alle anderen eingefroren bleiben:

```
Phase 1  Chunking-Strategie       → recursive_1024_100
Phase 2  Embedding-Modell         → e5-large-v2 (1024d)
Phase 3  Vektordatenbank          → Qdrant
Phase 4  Suchstrategie            → Dense
Phase 5  Reranking                → None
Phase 6  Antwortsynthese          → tree_summarize / Temp 0.0
Phase 7  LLM-Auswahl              → GPT-4o-mini (Prod) / Qwen3-8B (Qualitaet)
Phase 8  End-to-End-Evaluation    → Abschlussbericht
```

Dies verhindert kombinatorische Explosion: 8 Phasen mit je 3-7 Kandidaten ergaeben
10.000+ Kombinationen — stattdessen fuehren wir ~40 gezielte Experimente durch.

## Eval Dataset

Alle Experimente basieren auf einem manuell erstellten Eval Dataset mit **53 Queries** ueber 180 AWS-Zertifizierungsdokumente (PDF + HTML).

```
data/evaluation/aws_cert_eval_v1.json
```

**Zusammensetzung:**

| Dimension | Auspraegung |
|-----------|-------------|
| Query-Typen | 30 Fragen, 23 Statements |
| Tests | 50 Positive, 3 Negative (out-of-scope) |
| Schwierigkeit | 18 easy, 28 medium, 7 hard |
| Zertifizierungen | SAA-C03 (21), MLA-C01 (14), DVA-C02 (9), SOA-C02 (9) |

Jede Query enthaelt:
- `expected_sources` — welche Dokumente das System finden soll (Retrieval-Evaluation)
- `must_contain_keywords` + `keyword_match_threshold` — fuer Keyword Coverage (Generation)
- `reference_chunk_text` + `min_similarity_to_reference` — auf ausgewaehlten Queries fuer Embedding-basierte Generation-Evaluation

**Negative Tests:** 3 Queries zu Google-Diensten (BigQuery, GKE, GCP-Orchestration) — Fragen, die das System zuverlaessig ablehnen soll. Diese haben die Synthesis-Entscheidung in Phase 6 massgeblich beeinflusst: `tree_summarize` war der einzige Modus, der alle drei konsistent ablehnte.

**Hinweis zur Gueltigkeit:** Die Knowledge Base enthaelt oeffentlich bekanntes AWS-Material, das in LLM-Trainingsdaten enthalten ist. GPT-4o-mini kann daher auch ohne gutes Retrieval plausible Antworten erzeugen — der gemessene Qualitaetsunterschied zwischen naiver und optimierter Pipeline ist dadurch eine **Untergrenze**. Bei proprietaeren Daten faellt der Effekt groesser aus.

## Architektur

```
Knowledge Base (PDFs/HTML)
    │
    ▼
┌──────────┐   ┌───────────┐   ┌──────────┐   ┌────────┐
│ Chunking │──▶│ Embedding │──▶│ VectorDB │──▶│ Search │
└──────────┘   └───────────┘   └──────────┘   └────────┘
                                                   │
                                    ┌──────────┐   │
                                    │ Reranker │◀──┘
                                    └──────────┘
                                         │
                                    ┌───────────┐   ┌─────┐
                                    │ Synthese  │──▶│ LLM │
                                    └───────────┘   └─────┘
```

Alle Komponenten implementieren abstrakte Basisklassen (Strategy Pattern) und sind per YAML-Config austauschbar.

## Schnellstart

```bash
# Installation
make install

# Tests ausfuehren
make test

# Lint + Type-Check + Tests
make validate

# End-to-End-Report generieren
make end-to-end-report
```

## Experiment-Phasen

| Phase | Schicht | Gewinner | Kernerkenntnis | Details |
|:-----:|---------|----------|----------------|---------|
| 1 | Chunking | `recursive_1024_100` | Groessere Chunks + rekursives Splitting ueberlegen | [Phase 1](docs/PHASE1_CHUNKING.md) |
| 2 | Embedding | `e5-large-v2` (1024d) | Hoehere Dimensionen + Instruction-Tuning gewinnt | [Phase 2](docs/PHASE2_EMBEDDING.md) |
| 3 | Vektor-DB | Qdrant | Niedrigere Latenz als ChromaDB, Weaviate nicht skalierbar | [Phase 3](docs/PHASE3_VECTORDB.md) |
| 4 | Suche | Dense | Hybrid/BM25 brachten keinen Qualitaetsgewinn | [Phase 4](docs/PHASE4_SEARCH_STRATEGY.md) |
| 5 | Reranking | None | Kein Reranker verbesserte die starke Baseline | [Phase 5](docs/PHASE5_RERANKING.md) |
| 6 | Synthese | `tree_summarize` / 0.0 | Einzige Config mit zuverlaessiger Negativ-Test-Ablehnung | [Phase 6](docs/PHASE6_SYNTHESIS.md) |
| 7 | LLM | GPT-4o-mini / Qwen3-8B | Self-Hosted kann API-Qualitaet erreichen; GPT-4o letzter Platz | [Phase 7](docs/PHASE7_LLM_SHOOTOUT.md) |
| 8 | End-to-End | — | Retrieval-Optimierung halbiert Halluzinationsrate | [Phase 8](docs/PHASE8_END_TO_END.md) |

## Infrastruktur

- **AWS EKS**-Cluster mit GPU-Node-Groups (L4, L40S, A10G) — alle Scale-to-Zero
- **Argo Workflows** fuer Pipeline-Orchestrierung (Embed → Index → Eval)
- **Qdrant** als Vektordatenbank (Server-Modus, HNSW)
- **vLLM** fuer Self-Hosted LLM-Inferenz (Qwen3, Gemma, Ministral, Phi-4)
- **MLflow** fuer Experiment-Tracking
- **S3** fuer Artefakt-Speicherung (Chunks, Embeddings, Ergebnisse)

## Projektstruktur

```
src/rag_experiments/     # Quellcode (durchgehend Strategy Pattern)
  base/                  #   Abstrakte Interfaces
  chunkers/              #   Fixed, Recursive
  embedders/             #   BGE, E5
  vectorstores/          #   ChromaDB, Qdrant, Weaviate
  rerankers/             #   Cross-Encoder, Similarity, LLM-basiert
  synthesis/             #   LlamaIndex-Antwortsynthese
  evaluation/            #   Metriken, MLflow-Logger
scripts/pipeline/        # CLI-Skripte (Chunking, Embedding, Indexing, Eval)
experiments/             # YAML-Experiment-Matrizen
workflows/               # Argo WorkflowTemplates
k8s/                     # Kubernetes-Manifeste (VectorDBs, vLLM)
docs/                    # Phasenberichte, Glossar, Experimentplan
```

## Dokumentation

- [Experimentplan](docs/EXPERIMENT_PLAN.md) — Phasen-Timeline, eingefrorene Baselines, Status
- [Glossar](docs/GLOSSARY.md) — Fachbegriffe (Metriken, Strategien, Infrastruktur)
