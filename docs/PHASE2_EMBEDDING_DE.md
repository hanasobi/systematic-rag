# Phase 2: Embedding

> Begriffe und Metriken: [GLOSSARY.md](GLOSSARY.md)

**Ziel:** Bestes Embedding-Modell fuer unsere Docs finden.

**Frozen:** Knowledge Base, `BASELINE_CHUNKING` = `recursive_1024_100`
**Variable:** Embedding-Modell
**Vector DB:** ChromaDB (fest)

## Experiment-Matrix

| # | Modell | Typ | Dimension | Config-Name |
|---|--------|-----|-----------|-------------|
| 1 | BAAI/bge-base-en-v1.5 | bge | 768 | `recursive_1024_100__bge-base-en-v1.5` |
| 2 | BAAI/bge-large-en-v1.5 | bge | 1024 | `recursive_1024_100__bge-large-en-v1.5` |
| 3 | intfloat/e5-large-v2 | e5 | 1024 | `recursive_1024_100__e5-large-v2` |

Zusaetzlich wurden `fixed_512_50` Configs mit bge-base und bge-large getestet,
um den Embedding-Effekt ueber verschiedene Chunking-Strategien zu validieren.

## Ergebnisse

### Hauptvergleich: recursive_1024_100

#### k=5

| Modell | Precision@5 | Recall@5 | MRR@5 | nDCG@5 |
|--------|------------|---------|-------|--------|
| **e5-large-v2** | 0.888 | **0.673** | **0.955** | **0.937** |
| bge-large-en-v1.5 | **0.884** | 0.653 | 0.940 | 0.934 |
| bge-base-en-v1.5 | 0.812 | 0.690 | 0.897 | 0.892 |

#### k=10

| Modell | Precision@10 | Recall@10 | MRR@10 | nDCG@10 |
|--------|-------------|----------|--------|---------|
| **e5-large-v2** | 0.862 | **0.785** | **0.955** | **0.932** |
| bge-large-en-v1.5 | **0.864** | 0.760 | 0.940 | 0.924 |
| bge-base-en-v1.5 | 0.796 | 0.742 | 0.899 | 0.894 |

#### k=20

| Modell | Precision@20 | Recall@20 | MRR@20 | nDCG@20 |
|--------|-------------|----------|--------|---------|
| **e5-large-v2** | **0.855** | **0.838** | **0.955** | **0.924** |
| bge-large-en-v1.5 | 0.835 | 0.825 | 0.941 | 0.916 |
| bge-base-en-v1.5 | 0.795 | 0.788 | 0.899 | 0.890 |

### Kreuzvalidierung: fixed_512_50

| Modell | Precision@10 | Recall@10 | MRR@10 | nDCG@10 |
|--------|-------------|----------|--------|---------|
| bge-large-en-v1.5 | 0.866 | 0.693 | 0.949 | 0.932 |
| bge-base-en-v1.5 | 0.848 | 0.707 | 0.916 | 0.903 |

Der Effekt des Embedding-Upgrades (bge-base -> bge-large) ist konsistent ueber
beide Chunking-Strategien: ~3pp nDCG-Verbesserung.

## Analyse

### e5-large-v2 vs. bge-large-en-v1.5

Der Unterschied ist gering, aber e5-large-v2 gewinnt konsistent:
- **MRR**: 0.955 vs. 0.940 -- e5 platziert das erste relevante Ergebnis zuverlaessiger auf Rang 1
- **Recall@10**: 0.785 vs. 0.760 -- e5 findet mehr relevante Dokumente
- **nDCG**: 0.932 vs. 0.924 -- leicht bessere Ranking-Qualitaet
- **Precision**: praktisch gleich (0.862 vs. 0.864)

### bge-base vs. Large-Modelle

Der Sprung von bge-base (768d) zu den Large-Modellen (1024d) ist deutlich:
- nDCG@10: +3-4pp (0.894 -> 0.924-0.932)
- MRR@10: +4-6pp (0.899 -> 0.940-0.955)
- Die hoehere Dimensionalitaet erfasst feinere semantische Unterschiede

### Gesamtranking aller 8 Konfigurationen (k=10, nach nDCG)

| Rank | Config | Embedding | nDCG@10 | Recall@10 | MRR@10 |
|------|--------|-----------|---------|----------|--------|
| 1 | fixed_512_50 | bge-large | 0.932 | 0.693 | 0.949 |
| 2 | **recursive_1024_100** | **e5-large-v2** | **0.932** | **0.785** | **0.955** |
| 3 | recursive_1024_100 | bge-large | 0.924 | 0.760 | 0.940 |
| 4 | fixed_512_50 | bge-base | 0.903 | 0.707 | 0.916 |
| 5 | recursive_512_50 | bge-base | 0.896 | 0.715 | 0.902 |
| 6 | recursive_1024_100 | bge-base | 0.894 | 0.742 | 0.899 |
| 7 | fixed_256_25 | bge-base | 0.868 | 0.738 | 0.867 |
| 8 | recursive_256_25 | bge-base | 0.820 | 0.710 | 0.809 |

`fixed_512_50 + bge-large` und `recursive_1024_100 + e5-large-v2` haben nahezu
identische nDCG-Werte (0.932), aber `recursive_1024_100 + e5-large-v2` hat
deutlich besseren Recall (0.785 vs. 0.693) und MRR (0.955 vs. 0.949).

## Entscheidung

**Winner: `intfloat/e5-large-v2`**

Begruendung: Hoechster MRR (0.955), bester Recall (0.785 bei k=10, 0.838 bei k=20),
und gleichwertiger nDCG. In Kombination mit `recursive_1024_100` ergibt sich die
beste Balance aus Ranking-Qualitaet und Abdeckung.

## Output

`BASELINE_EMBEDDING` = **`intfloat/e5-large-v2`** (1024d)

Eingefrorene Konfiguration fuer Phase 3:
- Chunking: `recursive_1024_100`
- Embedding: `intfloat/e5-large-v2`
- Index: `recursive_1024_100__e5-large-v2`
