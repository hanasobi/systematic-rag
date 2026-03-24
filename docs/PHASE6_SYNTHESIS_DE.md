# Phase 6: Response Synthesis — Ergebnisse

## Setup

**Eingefrorene Baselines (Phase 1–5):**
- Chunking: `recursive_1024_100`
- Embedding: `intfloat/e5-large-v2` (1024d)
- Vector DB: Qdrant (Server, Port 6333)
- Search: Dense (Pure Semantic)
- Reranking: None
- Collection: `recursive_1024_100__e5-large-v2` (150k Chunks)

**LLM:** GPT-4o-mini (fest — LLM-Vergleich erst Phase 7)
**Evaluator-LLM:** Claude Haiku 4.5 (vermeidet Self-Evaluation Bias)
**Retrieval:** k=5, 53 Queries

## Experiment-Matrix

| # | Modus | Temp | Prompt | Beschreibung |
|---|-------|------|--------|-------------|
| 1 | tree_summarize | 0.0 | Standard | Baseline (hierarchisch, deterministisch) |
| 2 | refine | 0.0 | Standard | Iteratives Verfeinern ueber alle Chunks |
| 3 | compact | 0.0 | Standard | Alles in einem LLM-Call |
| 4 | tree_summarize | 0.3 | Standard | Leichte Kreativitaet |
| 5 | tree_summarize | 0.0 | Concise | Knappe Antworten (1–2 Saetze) |
| 6 | tree_summarize | 0.0 | Detailed | Ausfuehrliche Antworten mit Details |

## Methodik: Evaluations-Metriken

### Warum keine LLM-as-Judge Faithfulness?

Das Glossar und die urspruengliche Planung sahen **Faithfulness** (LLM-as-Judge) als
zentrale Metrik vor: Ein Evaluator-LLM (Claude Haiku 4.5) prueft jeden Claim in der
Antwort gegen die Source-Chunks. Die Implementierung existiert in `LLMMetrics.faithfulness()`.

In der tatsaechlichen Pipeline (`run_synthesis_eval.py`) wurde Faithfulness **nicht
aufgerufen**, weil:
1. **Kosten/Latenz**: Ein zusaetzlicher LLM-Call pro Query (53 × 6 Experimente = 318 Calls)
   haette die Evaluationszeit verdreifacht und ~$1-3 extra gekostet
2. **Redundanz**: Die Kombination aus Hallucination Score + Source Attribution deckt den
   gleichen Aspekt ab (basiert die Antwort auf den Quellen?), nur Embedding-basiert statt
   LLM-basiert
3. **Determinismus**: Embedding-basierte Metriken sind deterministisch und reproduzierbar.
   LLM-as-Judge kann bei wiederholten Laeufen variieren.

Faithfulness bleibt als Option fuer Phase 7 (LLM Shootout) verfuegbar, wo die
qualitative Unterscheidung zwischen verschiedenen LLMs wichtiger wird.

### Tatsaechlich verwendete Metriken

Alle Metriken werden pro Query berechnet und ueber die 50 positiven Queries gemittelt.
Die 3 Negative Tests werden separat ausgewertet (Ablehnung ja/nein).

| Metrik | Typ | Methode | Misst |
|--------|-----|---------|-------|
| **Keyword Coverage** | Rule-based | Anteil der `must_contain_keywords` im Response | Faktische Vollstaendigkeit |
| **Answer Relevance** | Embedding | Cosine Similarity (Query-Embedding vs Response-Embedding) | Adressiert die Antwort die Frage? |
| **Hallucination Score** | Embedding | Per-Sentence: jeder Satz der Antwort wird gegen alle Source-Chunks verglichen | Basiert die Antwort auf den Quellen? |
| **Source Attribution** | Embedding | Response-Embedding vs Source-Chunk-Embeddings | Werden die Quellen effektiv genutzt? |
| **Length Appropriate** | Rule-based | Gaussian Decay ab max_length (prompt-abhaengig) | Angemessene Antwortlaenge? |
| **Synthesis ms** | Messung | Wall-clock Time des LLM-Calls | Latenz |
| **Tokens / Cost** | Messung | Prompt + Completion Tokens, CostTracker-Preise | Kosteneffizienz |

#### Keyword Coverage (Custom-Metrik)

Unser Eval-Dataset hat keine `expected_answer`-Felder (Reference Answers), aber jede
Query hat `must_contain_keywords` — eine Liste von Schluesselwoertern, die in einer
korrekten Antwort vorkommen sollten. Keyword Coverage prueft, welcher Anteil dieser
Keywords im generierten Response erscheint (case-insensitive Substring-Match).

```python
keyword_coverage = |gefundene Keywords| / |erwartete Keywords|
```

**Beispiel:** Query ueber SageMaker mit Keywords `["SageMaker", "machine learning", "managed"]`.
Response enthaelt "SageMaker" und "machine learning" → Coverage = 2/3 = 0.67.

Diese Metrik ist praxisnaeher als rein semantische Metriken, weil sie prueft, ob die
Antwort die konkreten Fakten enthaelt, nicht nur thematisch verwandt ist.

#### Embedding-basierte Metriken

Answer Relevance, Hallucination Score und Source Attribution nutzen alle dasselbe
E5-large-v2 Embedding-Modell (das auch fuer Retrieval verwendet wird). Dadurch sind
die Metriken konsistent mit der Retrieval-Pipeline und erfordern keine zusaetzlichen
API-Calls.

- **Answer Relevance**: 1 Embedding (Response) vs 1 Embedding (Query) → Cosine Similarity
- **Hallucination Score**: N Embeddings (Saetze im Response) vs K Embeddings (Source Chunks)
  → Minimum ueber alle Saetze des maximalen Chunk-Matches
- **Source Attribution**: 1 Embedding (Response) vs K Embeddings (Source Chunks)
  → Anteil der Chunks ueber Threshold

### MLflow-Logging

Wenn `--mlflow` gesetzt ist, werden folgende Metriken geloggt:
`avg_keyword_coverage`, `avg_answer_relevance`, `avg_hallucination_score`,
`avg_source_attribution`, `avg_synthesis_ms`, `total_tokens`, `total_cost_usd`.

Als Parameter: `response_mode`, `temperature`, `prompt_variant`, `llm_provider`,
`llm_model`, `vectordb_type`, `k`.

## Ergebnisse

### Aggregierte Metriken

| # | Config | Keyword Cov. | Answer Rel. | Halluc. Score | Source Attr. | Synth ms | Tokens | Cost |
|---|--------|:---:|:---:|:---:|:---:|---:|---:|---:|
| 1 | tree_sum / 0.0 / standard | 0.791 | 0.904 | 0.758 | 1.0 | 2,201 | 73,448 | $0.013 |
| 2 | refine / 0.0 / standard | 0.805 | **0.912** | 0.762 | 1.0 | 6,322 | 72,401 | $0.013 |
| 3 | compact / 0.0 / standard | 0.808 | 0.912 | 0.760 | 1.0 | 1,687 | 72,955 | $0.013 |
| 4 | tree_sum / 0.3 / standard | 0.804 | 0.902 | 0.760 | 1.0 | 1,854 | 73,327 | $0.013 |
| 5 | tree_sum / 0.0 / concise | 0.789 | 0.904 | **0.752** | 1.0 | **1,308** | 71,024 | **$0.012** |
| 6 | tree_sum / 0.0 / detailed | **0.878** | 0.906 | 0.755 | 1.0 | 2,955 | 78,465 | $0.016 |

Alle Experimente: 0 failed queries, Source Attribution durchgehend 1.0.

### Negative Tests (Out-of-Scope Queries)

3 Negative Tests: BigQuery, Google Kubernetes Engine, GCP Orchestration.
Erwartetes Verhalten: Ablehnung ("reliable answer cannot be given").

| # | Config | BigQuery | GKE | GCP Orch. | Ergebnis |
|---|--------|:---:|:---:|:---:|:---:|
| 1 | tree_sum / 0.0 / standard | Abgelehnt | Abgelehnt | Abgelehnt | **3/3** |
| 2 | refine / 0.0 / standard | Halluziniert | Umgeleitet | Umgeleitet | **0/3** |
| 3 | compact / 0.0 / standard | Halluziniert | Umgeleitet | Umgeleitet | **0/3** |
| 4 | tree_sum / 0.3 / standard | Abgelehnt | Abgelehnt | Abgelehnt | **3/3** |
| 5 | tree_sum / 0.0 / concise | Halluziniert | Abgelehnt | Abgelehnt | **2/3** |
| 6 | tree_sum / 0.0 / detailed | Halluziniert | Abgelehnt | Abgelehnt | **2/3** |

**BigQuery ist der haerteste Negative Test:** Das LLM kennt BigQuery aus seinem
Vortraining und tendiert dazu, aus parametrischem Wissen zu antworten, wenn der
Prompt keine strenge Ablehnung erzwingt.

**Nur tree_summarize + standard prompt lehnt alle 3 Negative Tests zuverlaessig ab.**
Die hierarchische Zusammenfassung propagiert die "keine ausreichende Info"-Erkenntnis
zuverlaessiger als refine/compact, die alle Chunks auf einmal sehen.

## Analyse

### 1. Response Mode

**tree_summarize** ist der beste Modus:
- Einziger Modus mit zuverlaessiger Negative-Test-Ablehnung (mit standard prompt)
- Gute Qualitaet bei moderater Latenz (2,201ms)
- Hierarchische Verarbeitung verhindert, dass das LLM einzelne Chunks uebersieht

**refine** bietet marginal bessere Answer Relevance (+0.8%), aber:
- 3x langsamer (6,322ms) wegen iterativer Chunk-Verarbeitung
- Versagt bei allen Negative Tests (halluziniert BigQuery-Antwort)
- Nicht empfehlenswert

**compact** ist schnell (1,687ms), aber:
- Gleiche Negative-Test-Probleme wie refine
- Kein signifikanter Qualitaetsvorteil

### 2. Temperature

0.0 vs 0.3: **Kein messbarer Unterschied** in allen Metriken. Determinismus (0.0)
ist fuer faktische QA vorzuziehen, da reproduzierbare Ergebnisse wichtig sind.

### 3. Prompt-Varianten

| Variante | Keyword Cov. | Neg. Tests | Latenz | Empfehlung |
|----------|:---:|:---:|---:|---|
| Standard | 0.791 | 3/3 | 2,201ms | Sicherste Wahl |
| Concise | 0.789 | 2/3 | 1,308ms | Wenn Speed > Safety |
| Detailed | **0.878** | 2/3 | 2,955ms | Wenn Coverage > Safety |

**Standard** ist die einzige Variante mit perfekter Negative-Test-Ablehnung.

**Detailed** hat die beste Keyword Coverage (0.878 vs 0.791), weil ausfuehrlichere
Antworten naturgemaess mehr Keywords enthalten. Trade-off: Halluziniert bei BigQuery.

**Concise** ist am schnellsten und guenstigsten, aber niedrigste Keyword Coverage.

## Entscheidung

### BASELINE_SYNTHESIS = `tree_summarize / 0.0`

**Response Mode und Temperature stehen fest:**
- **tree_summarize**: Einziger Modus mit zuverlaessiger out-of-scope Ablehnung
- **Temperature 0.0**: Kein messbarer Vorteil durch hoehere Temperatur

### Prompt-Variante: Standard vs. Detailed (abhaengig vom Einsatzzweck)

| Kriterium | Standard | Detailed |
|-----------|----------|----------|
| **Keyword Coverage** | 0.791 | **0.878** (+11%) |
| **Negative Tests** | **3/3** | 2/3 |
| **Latenz** | **2,201ms** | 2,955ms |
| **Kosten** | **$0.013** | $0.016 |
| **Empfehlung** | Safety-First, Produktion | Qualitaets-Fokus, interne Nutzung |

**Standard-Empfehlung fuer Produktion:** `tree_summarize / 0.0 / standard`
- Zuverlaessigste Antwortqualitaet, keine Halluzinationen bei out-of-scope Queries
- Moderate Keyword Coverage (0.791) ist fuer die meisten Anwendungsfaelle ausreichend

**Alternative fuer maximale Antwortqualitaet:** `tree_summarize / 0.0 / detailed`
- +11% Keyword Coverage, ausfuehrlichere Antworten mit mehr Details
- Akzeptabel, wenn BigQuery-aehnliche Halluzinationen downstream abgefangen werden

## Kosten

| Metrik | Wert |
|--------|------|
| Gesamt (6 Experimente, 318 Queries) | ~$0.08 |
| Pro Experiment (53 Queries) | ~$0.013 |
| Pro Query | ~$0.00025 |
| Modell | GPT-4o-mini ($0.15/$0.60 per 1M Tokens) |

GPT-4o-mini ist extrem kosteneffizient fuer Synthesis. Die Gesamtkosten fuer alle
6 Experimente betragen weniger als $0.10.

## Dateien

- `scripts/pipeline/run_synthesis_eval.py` — Synthesis Evaluation Pipeline
- `src/rag_experiments/synthesis/response_synthesizer.py` — Temperature-Support
- `src/rag_experiments/synthesis/prompt_templates.py` — Standard/Concise/Detailed
- `workflows/synthesis-eval-pipeline.yaml` — Argo Workflow
- `data/evaluation/results/synthesis__*_eval.json` — Rohdaten (6 Dateien)
