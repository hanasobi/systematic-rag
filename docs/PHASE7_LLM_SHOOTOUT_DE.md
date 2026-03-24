# Phase 7: LLM Shootout — Ergebnisse

## Setup

**Eingefrorene Baselines (Phase 1–6):**
- Chunking: `recursive_1024_100`
- Embedding: `intfloat/e5-large-v2` (1024d)
- Vector DB: Qdrant (Server, Port 6333)
- Search: Dense (Pure Semantic)
- Reranking: None
- Synthesis: `tree_summarize / 0.0 / standard`
- Collection: `recursive_1024_100__e5-large-v2` (152k Chunks)

**Retrieval:** k=5, 53 Queries (50 positive, 3 negative)
**Evaluator-LLM (Faithfulness):** Claude Haiku 4.5

**Zentrale Fragestellung:** Kann ein self-hosted Open-Source LLM die Qualitaet
kommerzieller API-Modelle erreichen — und zu welchem Preis (Latenz, Infrastruktur, Kosten)?

## Vorgehen

### Prinzip: Identisches Retrieval, nur das LLM variiert

Alle 7 Modelle erhalten exakt dieselben Top-5 Chunks pro Query. Die gesamte
Retrieval-Pipeline (Chunking → Embedding → Indexing → Search) ist eingefroren.
Der einzige Unterschied ist das LLM, das die finale Antwort generiert.

Dadurch messen wir isoliert die Faehigkeit des LLMs, aus identischen Quellentexten
eine korrekte, vollstaendige und relevante Antwort zu erzeugen.

### Infrastruktur: Drei GPU-Tiers

Self-hosted Modelle laufen auf vLLM (v0.14.1) in Kubernetes (EKS), mit drei
Node Groups fuer verschiedene Modellgroessen:

| Node Group | Instanz | GPU | VRAM | Preis/h | Fuer |
|------------|---------|-----|------|---------|------|
| gpu-vllm | g6.xlarge | 1x L4 | 24GB | ~$0.98 | 8B/14B Modelle |
| gpu-vllm-mid | g6e.xlarge | 1x L40S | 48GB | ~$1.86 | 27B/32B (quantisiert) |
| gpu-vllm-large | g5.12xlarge | 4x A10G | 96GB | ~$7.09 | 70B (nicht genutzt) |

Alle Node Groups sind scale-to-zero (min=0, desired=0). Der Cluster Autoscaler
faehrt Nodes erst bei Bedarf hoch und nach dem Experiment wieder runter.

### Quantisierung: Notwendigkeit, nicht Option

Waehrend der Planung war vorgesehen, 27B/32B Modelle in BF16 auf der L40S (48GB)
zu betreiben. In der Praxis zeigte sich:

| Modell | BF16 VRAM | L40S (48GB) | Loesung |
|--------|-----------|-------------|---------|
| Phi-4 (14B) | ~28GB | Passt nicht auf L4 (24GB) | `stelterlab/phi-4-AWQ` (~8GB) |
| Gemma-3-27B | ~54GB | Sprengt L40S | `ISTA-DASLab/gemma-3-27b-it-GPTQ-4b-128g` (~14GB) |
| Qwen3-32B | ~64GB | Sprengt L40S | `Qwen/Qwen3-32B-AWQ` (~16GB) |

**Erkenntnis:** Quantisierung (AWQ/GPTQ → INT4) ist fuer Mid-Tier Modelle nicht
optional, sondern Voraussetzung. Die VRAM-Reduktion betraegt ~4x.

Ein zusaetzlicher Stolperstein: `pytorch/gemma-3-27b-it-AWQ-INT4` verwendet das
TorchAO-Quantisierungsformat, das in vLLM v0.14 nicht vorinstalliert ist.
Die GPTQ-Variante von ISTA-DASLab funktioniert hingegen out-of-the-box.

### Was nicht funktioniert hat

**Llama-3.3-70B-Instruct (AWQ-INT4):** Fuer das 70B-Modell war eine g5.12xlarge
Instanz (4x A10G, 96GB, Tensor Parallelism=4) vorgesehen. AWS hatte jedoch ueber
30 Minuten keine Kapazitaet in eu-central-1 frei. Das Experiment wurde uebersprungen.

## Experiment-Matrix

### Geplant vs. tatsaechlich

| # | Modell | Params | Hosting | GPU | Quantisierung | Status |
|---|--------|--------|---------|-----|---------------|--------|
| 1 | GPT-4o-mini | - | OpenAI API | - | - | Durchgefuehrt |
| 2 | GPT-4o | - | OpenAI API | - | - | Durchgefuehrt |
| 3 | Qwen/Qwen3-8B | 8B | vLLM | L4 (24GB) | BF16 | Durchgefuehrt |
| 4 | stelterlab/phi-4-AWQ | 14B | vLLM | L4 (24GB) | AWQ-INT4 | Durchgefuehrt |
| 5 | mistralai/Ministral-8B-Instruct-2410 | 8B | vLLM | L4 (24GB) | BF16 | Durchgefuehrt |
| 6 | ISTA-DASLab/gemma-3-27b-it-GPTQ-4b-128g | 27B | vLLM | L40S (48GB) | GPTQ-INT4 | Durchgefuehrt |
| 7 | Qwen/Qwen3-32B-AWQ | 32B | vLLM | L40S (48GB) | AWQ | Durchgefuehrt |
| 8 | ~~Llama-3.3-70B-Instruct~~ | 70B | ~~vLLM~~ | ~~4xA10G~~ | ~~AWQ-INT4~~ | Keine GPU-Kapazitaet |

## Methodik: Evaluations-Metriken

### Erweiterungen gegenueber Phase 6

Phase 6 verwendete ausschliesslich Embedding-basierte und regelbasierte Metriken.
Fuer Phase 7 wurden drei Erweiterungen aktiviert:

**1. Faithfulness (LLM-as-Judge):**
In Phase 6 zurueckgestellt, da die Unterschiede zwischen Synthesis-Modi gering
waren. Fuer den LLM-Vergleich ist Faithfulness wichtiger: Verschiedene LLMs
koennten unterschiedlich stark aus parametrischem Wissen halluzinieren.
Claude Haiku 4.5 als Evaluator vermeidet Self-Evaluation Bias.

**2. Latenz-Percentile (p50, p95, p99):**
Der Durchschnitt verschleiert Ausreisser. Besonders bei `tree_summarize`
(mehrere sequenzielle LLM-Calls) sind die p95/p99-Werte fuer die
Produktionstauglichkeit entscheidend.

**3. GPU-Time Pricing:**
Self-hosted Modelle haben keine Token-Kosten. Stattdessen:
`cost = synthesis_ms / 1000 / 3600 * gpu_hourly_rate`.
Der GPU-Stundenpreis wird pro Experiment konfiguriert ($0.98/h L4, $1.86/h L40S).

### Metriken-Uebersicht

| Metrik | Typ | Neu in Phase 7? | Misst |
|--------|-----|:---:|-------|
| Keyword Coverage | Rule-based | - | Faktische Vollstaendigkeit |
| Answer Relevance | Embedding | - | Adressiert die Antwort die Frage? |
| Hallucination Score | Embedding | - | Basiert die Antwort auf den Quellen? |
| Source Attribution | Embedding | - | Werden die Quellen effektiv genutzt? |
| Faithfulness | LLM-as-Judge | Ja | Sind alle Claims durch Quellen belegt? |
| Synthesis ms (avg, p50, p95, p99) | Messung | p50/p95/p99 neu | Latenz-Verteilung |
| GPU-Time Cost | Berechnung | Ja | Infrastrukturkosten |

### Quality Composite Score

Gewichteter Score aus allen Metriken (normalisiert auf [0, 1]):

| Metrik | Gewicht |
|--------|---------|
| Answer Relevance | 35% |
| Keyword Coverage | 25% |
| Source Attribution | 20% |
| Hallucination Penalty (1 - Score) | 10% |
| Faithfulness | 10% |

### Cost Efficiency

`Quality Composite Score / Total Cost (USD)` — hoeher ist besser.

## Ergebnisse

### Quality Ranking

| Rank | Modell | Quality | Relevance | Keywords | Halluc. | Src Attr. | Faithful. |
|------|--------|:---:|:---:|:---:|:---:|:---:|:---:|
| 1 | Qwen3-32B-AWQ | **0.862** | 0.884 | **0.929** | 0.779 | 1.000 | 0.98 |
| 2 | Qwen3-8B | 0.861 | 0.888 | 0.912 | 0.779 | 1.000 | **1.00** |
| 3 | Phi-4-AWQ | 0.853 | **0.901** | 0.869 | **0.754** | 1.000 | 0.96 |
| 4 | GPT-4o-mini | 0.834 | 0.904 | 0.779 | 0.758 | 1.000 | 0.98 |
| 5 | Gemma-3-27B GPTQ | 0.810 | 0.879 | 0.727 | 0.775 | 1.000 | 0.98 |
| 6 | Ministral-8B | 0.766 | 0.864 | 0.585 | **0.789** | 1.000 | 0.96 |
| 7 | GPT-4o | 0.762 | 0.852 | 0.596 | 0.775 | 1.000 | 0.92 |

Alle Modelle: 0 failed queries, Source Attribution durchgehend 1.000.

### Latenz

| Rank | Modell | Avg (ms) | p50 (ms) | p95 (ms) | p99 (ms) | Hosting |
|------|--------|-------:|-------:|-------:|-------:|---------|
| 1 | GPT-4o | 817 | 708 | 1,384 | 1,592 | API |
| 2 | Gemma-3-27B GPTQ | 1,514 | 1,517 | 1,978 | 2,333 | L40S |
| 3 | GPT-4o-mini | 2,130 | 2,022 | 3,278 | 4,238 | API |
| 4 | Ministral-8B | 2,258 | 1,560 | 5,728 | 9,061 | L4 |
| 5 | Phi-4-AWQ | 5,643 | 4,966 | 9,521 | 10,266 | L4 |
| 6 | Qwen3-32B-AWQ | 10,335 | 9,334 | 15,240 | 22,309 | L40S |
| 7 | Qwen3-8B | 21,529 | 19,605 | 36,595 | 51,467 | L4 |

### Kosten

| Rank | Modell | Hosting | Total Cost | Cost/Query | Cost Efficiency |
|------|--------|---------|----------:|----------:|---:|
| 1 | GPT-4o-mini | API | $0.0133 | $0.000250 | 62.8 |
| 2 | Ministral-8B | vLLM/L4 | $0.0326 | $0.000615 | 23.5 |
| 3 | Gemma-3-27B GPTQ | vLLM/L40S | $0.0415 | $0.000782 | 19.5 |
| 4 | Phi-4-AWQ | vLLM/L4 | $0.0814 | $0.001536 | 10.5 |
| 5 | GPT-4o | API | $0.1981 | $0.003738 | 3.8 |
| 6 | Qwen3-32B-AWQ | vLLM/L40S | $0.2830 | $0.005340 | 3.0 |
| 7 | Qwen3-8B | vLLM/L4 | $0.2989 | $0.005640 | 2.9 |

**Hinweis zu GPU-Kosten:** Die vLLM-Kosten beruecksichtigen nur die Inferenz-Zeit
(synthesis_ms * gpu_hourly_rate). Nicht enthalten: Node-Startup-Zeit (~5-10 Min),
Modell-Download (~2-5 Min), Idle-Zeit zwischen Queries. Bei nur 53 Queries dominieren
diese Fixkosten — in Produktion mit kontinuierlichem Traffic waere der Anteil minimal.

## Analyse

### 1. GPT-4o ist nicht das beste Modell

Das ueberraschendste Ergebnis: **GPT-4o (teuerstes API-Modell) belegt den letzten Platz**
bei der Quality. Keyword Coverage (0.596) und Faithfulness (0.92) sind die niedrigsten
aller Modelle.

Moegliche Erklaerung: GPT-4o tendiert zu kuerzeren, praeziseren Antworten. Das ist fuer
allgemeine Chatbot-Nutzung oft vorteilhaft, fuehrt aber bei unserem Eval-Setup dazu,
dass weniger Keywords abgedeckt werden. Der Qualitaets-Score wird stark von Keyword
Coverage (25%) und Answer Relevance (35%) getrieben.

**Lektion:** Modellqualitaet ist task-spezifisch. Benchmarks und Preise korrelieren
nicht mit der Performance auf einer konkreten Aufgabe.

### 2. Qwen3 Thinking Mode: Qualitaet auf Kosten der Latenz

Qwen3-Modelle (8B und 32B-AWQ) generieren standardmaessig `<think>...</think>`
Reasoning-Tokens vor der eigentlichen Antwort. Dieser Thinking Mode konnte trotz
`--override-generation-config '{"enable_thinking": false}'` nicht deaktiviert werden.

**Auswirkung:**
- **Latenz:** 5-10x langsamer als vergleichbare Modelle (8B: 21.5s vs Ministral-8B: 2.3s)
- **Qualitaet:** Beste Keyword Coverage (32B: 0.929, 8B: 0.912) und hoechste Quality Scores
- **Kosten:** Durch die hohe Latenz sind auch die GPU-Kosten am hoechsten

Die Thinking-Tokens erzeugen ausfuehrlichere, detailliertere Antworten — aehnlich
dem Effekt des `detailed`-Prompts in Phase 6, aber modell-inhaerent. Fuer Batch-
Verarbeitung (kein Latenz-Constraint) waere Qwen3 der Quality-Winner.

### 3. Gemma-3-27B GPTQ: Schnellstes Self-Hosted Modell

Gemma-3-27B GPTQ auf der L40S ist mit 1,514ms schneller als GPT-4o-mini (2,130ms).
Drei Faktoren:

1. **L40S Bandbreite:** ~900 GB/s (vs. L4: 300 GB/s) → schnelleres Token-Decoding
2. **Quantisierung (GPTQ-INT4):** ~14GB VRAM → reichlich KV-Cache-Platz
3. **Kein Thinking Mode:** Direkte Antwort ohne Reasoning-Overhead

Die Qualitaet (0.810) liegt allerdings unter GPT-4o-mini (0.834) — hauptsaechlich
wegen niedrigerer Keyword Coverage (0.727 vs 0.779).

### 4. API vs. Self-Hosted

| Dimension | API gewinnt | Self-Hosted gewinnt |
|-----------|-------------|---------------------|
| **Qualitaet** | - | Qwen3-32B-AWQ (0.862) > GPT-4o-mini (0.834) |
| **Latenz** | GPT-4o (817ms) | Gemma-3-27B (1,514ms) < GPT-4o-mini (2,130ms) |
| **Kosten (53 Queries)** | GPT-4o-mini ($0.013) | - |
| **Kosten (Produktion, 24/7)** | - | Fixe GPU-Kosten vs. linear skalierendes Token-Pricing |
| **Betriebsaufwand** | Zero Ops | K8s, GPU-Management, Modell-Updates |

**Fazit:** Self-Hosted ist bei Qualitaet und Latenz konkurrenzfaehig. Der entscheidende
Faktor ist der Betriebsaufwand — wer die K8s/GPU-Infrastruktur bereits hat, profitiert.
Fuer gelegentliche Nutzung ist GPT-4o-mini kosteneffizienter.

### 5. Small-Tier Vergleich (8B/14B auf L4)

| Modell | Quality | Latenz | Besonderheit |
|--------|---------|--------|-------------|
| Qwen3-8B | 0.861 | 21,529ms | Thinking Mode → hohe Qualitaet, extreme Latenz |
| Phi-4-AWQ | 0.853 | 5,643ms | Beste Answer Relevance (0.901), moderate Latenz |
| Ministral-8B | 0.766 | 2,258ms | Schnell, aber niedrigste Keyword Coverage |

Ministral-8B bestaetigt, dass die L4 grundsaetzlich schnell genug ist (~2.3s/Query).
Die Qwen3-Langsamkeit ist modell-spezifisch (Thinking Mode), nicht hardware-bedingt.

### 6. Faithfulness und Source Attribution

Source Attribution ist bei allen Modellen 1.000 — alle nutzen die bereitgestellten
Quellen. Faithfulness variiert von 0.92 (GPT-4o) bis 1.00 (Qwen3-8B), ist aber
insgesamt hoch. Diese Metriken differenzieren kaum zwischen den Modellen.

Die aussagekraeftigsten Metriken in dieser Phase sind **Keyword Coverage** (Spread:
0.585–0.929) und **Answer Relevance** (Spread: 0.852–0.904).

## Entscheidung

### Empfehlungen nach Use Case

| Use Case | Empfehlung | Quality | Latenz | Kosten |
|----------|-----------|---------|--------|--------|
| **Produktion (Latenz-kritisch)** | Gemma-3-27B GPTQ auf L40S | 0.810 | 1,514ms | GPU |
| **Produktion (Convenience)** | GPT-4o-mini | 0.834 | 2,130ms | API Token |
| **Batch / Offline** | Qwen3-32B-AWQ auf L40S | 0.862 | 10,335ms | GPU |
| **Budget / Prototyping** | GPT-4o-mini | 0.834 | 2,130ms | $0.013/53 Queries |
| **Maximale Qualitaet** | Qwen3-32B-AWQ | 0.862 | 10,335ms | $0.283/53 Queries |

### FINAL_PIPELINE

Es gibt kein einzelnes "bestes" Modell. Die Wahl haengt vom Use Case ab:
- `BASELINE_LLM_BALANCED` = **GPT-4o-mini** (Quality 0.834, $0.013, 2.1s)
- `BASELINE_LLM_QUALITY` = **Qwen3-32B-AWQ** (Quality 0.862, $0.283, 10.3s)
- `BASELINE_LLM_LATENCY` = **Gemma-3-27B GPTQ** (Quality 0.810, $0.042, 1.5s)

## Gesamtkosten Phase 7

| Posten | Kosten |
|--------|--------|
| GPT-4o-mini API (53 Queries) | ~$0.013 |
| GPT-4o API (53 Queries) | ~$0.198 |
| vLLM L4 (3 Modelle, ~90 Min) | ~$1.50 |
| vLLM L40S (2 Modelle, ~60 Min) | ~$1.86 |
| Faithfulness (Claude Haiku 4.5, 7x53 Queries) | ~$2.50 |
| **Gesamt** | **~$6.07** |

Ohne Faithfulness waere Phase 7 fuer ~$3.50 durchfuehrbar gewesen.

## Operationelle Erkenntnisse

### vLLM + LlamaIndex Integration

LlamaIndex's `OpenAI` LLM-Klasse ruft intern `openai_modelname_to_contextsize()` auf,
was fuer non-OpenAI Modellnamen (z.B. `Qwen/Qwen3-8B`) fehlschlaegt.
**Fix:** `OpenAILike` aus `llama-index-llms-openai-like` verwenden, das einen manuellen
`context_window` Parameter akzeptiert.

### K8s Resource Requests

Die g6e.xlarge hat 4 vCPU / 32 GiB, aber K8s-System-Daemons reservieren ~0.5–1 vCPU
und ~2–4 GiB. Requests auf `cpu: "3"`, `memory: "28Gi"` setzen (nicht die volle
Instanz-Kapazitaet), sonst scheitert der Cluster Autoscaler mit `NodeResourcesFit`.

### TorchAO vs. Standard AWQ

Nicht alle "AWQ"-Modelle auf HuggingFace verwenden dasselbe Format. TorchAO-quantisierte
Modelle (z.B. `pytorch/gemma-3-27b-it-AWQ-INT4`) benoetigen `torchao>=0.10.0`, das in
vLLM v0.14 nicht enthalten ist. GPTQ-Varianten funktionieren zuverlaessiger.

### GPU-Kapazitaet

g5.12xlarge (4x A10G) war in eu-central-1 nicht verfuegbar. Bei Multi-GPU-Experimenten
sollte ein Fallback (z.B. g6e.12xlarge mit 4x L40S) eingeplant werden, oder die
Experimente in einer Region mit besserer Verfuegbarkeit durchgefuehrt werden.

## Dateien

- `scripts/pipeline/run_synthesis_eval.py` — Synthesis Evaluation Pipeline (erweitert)
- `scripts/pipeline/run_llm_comparison.py` — Vergleichsreport-Generator
- `src/rag_experiments/synthesis/response_synthesizer.py` — vLLM/OpenAILike Integration
- `src/rag_experiments/evaluation/llm_metrics.py` — GPT-4o Pricing, Faithfulness
- `src/rag_experiments/evaluation/mlflow_logger.py` — Percentile-Logging
- `k8s/vllm/vllm-small.yaml` — vLLM Deployment L4 (8B/14B)
- `k8s/vllm/vllm-mid.yaml` — vLLM Deployment L40S (27B/32B)
- `k8s/vllm/vllm-large.yaml` — vLLM Deployment 4xA10G (70B)
- `workflows/llm-shootout-pipeline.yaml` — Argo Workflow
- `data/evaluation/results/synthesis__*__vllm_*_eval.json` — Rohdaten (5 vLLM)
- `data/evaluation/results/synthesis__*__openai_*_eval.json` — Rohdaten (2 API)
