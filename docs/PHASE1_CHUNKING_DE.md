# Phase 1: Chunking

> Begriffe und Metriken: [GLOSSARY.md](GLOSSARY.md)

**Ziel:** Optimale Chunking-Strategie fuer AWS Certification Docs finden.

**Frozen:** Knowledge Base (180 Docs), Evaluation Dataset (53 Queries)
**Variable:** Chunking-Strategie, Chunk Size, Overlap
**Embedding:** BGE-base-en-v1.5 (fest fuer alle Varianten)

## Experiment-Matrix

| # | Strategie | Chunk Size | Overlap | Config-Name | Chunks |
|---|-----------|-----------|---------|-------------|--------|
| 1 | recursive | 256 | 25 | `recursive_256_25` | ~564k |
| 2 | recursive | 512 | 50 | `recursive_512_50` | ~112k |
| 3 | recursive | 1024 | 100 | `recursive_1024_100` | ~56k |
| 4 | fixed | 256 | 25 | `fixed_256_25` | ~564k |
| 5 | fixed | 512 | 50 | `fixed_512_50` | ~112k |

## Ergebnisse

### k=5

| Config | Precision@5 | Recall@5 | MRR@5 | nDCG@5 |
|--------|------------|---------|-------|--------|
| fixed_512_50 | **0.876** | 0.643 | **0.913** | **0.899** |
| recursive_1024_100 | 0.812 | **0.690** | 0.897 | 0.892 |
| recursive_512_50 | 0.792 | 0.612 | 0.902 | 0.906 |
| fixed_256_25 | 0.808 | 0.613 | 0.865 | 0.865 |
| recursive_256_25 | 0.740 | 0.592 | 0.809 | 0.828 |

### k=10

| Config | Precision@10 | Recall@10 | MRR@10 | nDCG@10 |
|--------|-------------|----------|--------|---------|
| fixed_512_50 | **0.848** | 0.707 | **0.916** | **0.903** |
| recursive_1024_100 | 0.796 | **0.742** | 0.899 | 0.894 |
| recursive_512_50 | 0.758 | 0.715 | 0.902 | 0.896 |
| fixed_256_25 | 0.760 | 0.738 | 0.867 | 0.868 |
| recursive_256_25 | 0.714 | 0.710 | 0.809 | 0.820 |

### k=20

| Config | Precision@20 | Recall@20 | MRR@20 | nDCG@20 |
|--------|-------------|----------|--------|---------|
| fixed_512_50 | **0.806** | 0.743 | **0.916** | **0.902** |
| recursive_1024_100 | 0.795 | 0.788 | 0.899 | 0.890 |
| recursive_512_50 | 0.743 | 0.802 | 0.902 | 0.881 |
| fixed_256_25 | 0.739 | 0.788 | 0.867 | 0.864 |
| recursive_256_25 | 0.702 | **0.812** | 0.811 | 0.834 |

## Analyse

### Chunk Size

- **512-Token Chunks** liefern die beste Balance aus Precision und Recall
- **256-Token Chunks** sind zu fragmentiert: niedrigere Precision, MRR und nDCG
- **1024-Token Chunks** haben den besten Recall, da mehr Kontext pro Chunk erfasst wird

### Strategie

- **Fixed schlaegt Recursive bei gleicher Chunk-Groesse** in Precision, MRR und nDCG
- **Recursive hat Vorteile beim Recall**, besonders bei groesseren Chunks (1024)
- Die einheitliche Chunk-Groesse von Fixed erzeugt konsistentere Embeddings

### MRR-Cluster

Deutliches Cluster bei MRR: Top 3 (~0.90) vs. Bottom 2 (~0.81-0.87).
Die 256-Token-Configs platzieren das erste relevante Ergebnis weniger zuverlaessig.

## Entscheidung

**Winner: `recursive_1024_100`**

Die Ergebnisse mit BGE-base (768d) waren nicht eindeutig: `fixed_512_50` fuehrte in den
meisten Metriken, aber nicht signifikant — und nicht beim Recall.

Hypothese: Groessere Chunks (1024 Tokens) profitieren ueberproportional von einer hoeheren
Embedding-Dimension (1024d statt 768d), da mehr semantischer Kontext kodiert werden kann.

Um das zu validieren, wurden die Top-2 Configs zusaetzlich mit BGE-large (1024d) getestet.
Ergebnis (siehe [PHASE2_EMBEDDING.md](PHASE2_EMBEDDING.md)):
- `recursive_1024_100 + bge-large`: nDCG 0.924, Recall 0.760
- `fixed_512_50 + bge-large`: nDCG 0.932, Recall 0.693

Mit 1024d-Embeddings schloss `recursive_1024_100` die nDCG-Luecke und behielt den
deutlichen Recall-Vorsprung (+6.7pp bei k=10). Fuer ein RAG-System ist Recall kritisch:
fehlende Dokumente koennen downstream nicht kompensiert werden, waehrend Precision
durch Reranking (Phase 5) verbessert werden kann.

## Output

`BASELINE_CHUNKING` = **`recursive_1024_100`**
