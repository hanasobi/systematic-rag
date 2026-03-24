"""BM25 sparse vector encoder for keyword-based retrieval.

Converts documents and queries into sparse vectors compatible with Qdrant's
native sparse vector search. The dot product of a query vector and a document
vector yields the BM25 score, enabling efficient keyword search inside the
vector database without external ranking libraries.

BM25 Formula (decomposed for sparse vectors):
    Document vector value per term:
        tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / avgdl))

    Query vector value per term:
        idf = log((N - df + 0.5) / (df + 0.5) + 1)

    BM25 score = dot_product(query_vector, document_vector)
               = sum(idf_t * tf_component_t) for shared terms t

Parameters:
    k1 (float): Controls term frequency saturation. Higher k1 gives more
        weight to repeated terms (slower saturation). Default: 1.5.
    b (float): Controls document length normalization. b=0 means no length
        normalization; b=1 means full normalization. Default: 0.75.

Usage:
    >>> encoder = BM25SparseEncoder(k1=1.5, b=0.75)
    >>> encoder.fit(["doc one text", "doc two text", ...])
    >>> doc_vec = encoder.encode_document("doc one text")
    >>> query_vec = encoder.encode_query("search terms")
    >>> # Upload doc_vec to Qdrant, search with query_vec
    >>> encoder.save("bm25_vocab.json")
    >>> loaded = BM25SparseEncoder.load("bm25_vocab.json")
"""

import json
import logging
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# English stopwords (common function words with low information content).
# Kept as a module-level frozenset for fast O(1) lookups during tokenization.
# ---------------------------------------------------------------------------
STOPWORDS: frozenset = frozenset({
    "a", "about", "above", "after", "again", "against", "all", "am", "an",
    "and", "any", "are", "aren't", "as", "at", "be", "because", "been",
    "before", "being", "below", "between", "both", "but", "by", "can",
    "can't", "cannot", "could", "couldn't", "did", "didn't", "do", "does",
    "doesn't", "doing", "don't", "down", "during", "each", "few", "for",
    "from", "further", "get", "got", "had", "hadn't", "has", "hasn't",
    "have", "haven't", "having", "he", "her", "here", "hers", "herself",
    "him", "himself", "his", "how", "i", "if", "in", "into", "is", "isn't",
    "it", "its", "itself", "just", "let", "ll", "me", "might", "more",
    "most", "mustn't", "my", "myself", "no", "nor", "not", "now", "of",
    "off", "on", "once", "only", "or", "other", "our", "ours", "ourselves",
    "out", "over", "own", "re", "same", "shan't", "she", "should",
    "shouldn't", "so", "some", "such", "than", "that", "the", "their",
    "theirs", "them", "themselves", "then", "there", "these", "they",
    "this", "those", "through", "to", "too", "under", "until", "up", "ve",
    "very", "was", "wasn't", "we", "were", "weren't", "what", "when",
    "where", "which", "while", "who", "whom", "why", "will", "with",
    "won't", "would", "wouldn't", "you", "your", "yours", "yourself",
    "yourselves",
})


@dataclass
class SparseVector:
    """Sparse vector representation with parallel index/value arrays.

    Compatible with Qdrant's SparseVector format. Only non-zero dimensions
    are stored, making this memory-efficient for high-dimensional sparse data
    like BM25 term vectors.

    Attributes:
        indices: Dimension indices where non-zero values exist.
        values: Corresponding non-zero values (same length as indices).
    """

    indices: List[int] = field(default_factory=list)
    values: List[float] = field(default_factory=list)


class BM25SparseEncoder:
    """BM25-based sparse vector encoder for keyword retrieval.

    Builds a vocabulary from a document corpus, computes IDF weights, and
    encodes documents/queries as sparse vectors. The dot product of a query
    vector and a document vector equals the BM25 relevance score.

    This design stores TF components in document vectors and IDF values in
    query vectors, so the dot product naturally produces the full BM25 score.

    Workflow:
        1. fit() on the document corpus to build vocabulary and IDF values
        2. encode_document() for each document (during indexing)
        3. encode_query() for search queries (during retrieval)
        4. save()/load() for persistence across pipeline stages

    Args:
        k1: Term frequency saturation parameter. Higher values give more
            weight to term repetition. Range: [0, inf). Default: 1.5.
        b: Document length normalization. 0 = no normalization,
            1 = full normalization relative to average doc length. Default: 0.75.
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b

        # Populated by fit()
        self.token_to_id: Dict[str, int] = {}
        self.idf: List[float] = []
        self.doc_count: int = 0
        self.avg_doc_length: float = 0.0

    @staticmethod
    def tokenize(text: str) -> List[str]:
        """Tokenize text into lowercase alphanumeric tokens.

        Applies a simple but effective tokenization pipeline:
        1. Lowercase the text
        2. Extract alphanumeric tokens via regex
        3. Remove English stopwords
        4. Filter tokens shorter than 2 characters

        This approach avoids external NLP dependencies (no NLTK/spaCy) while
        providing adequate tokenization for BM25 keyword matching.

        Args:
            text: Raw input text.

        Returns:
            List of cleaned, lowercased tokens.
        """
        # Extract all alphanumeric sequences (splits on hyphens, underscores,
        # punctuation, whitespace, etc.)
        tokens = re.findall(r"[a-z0-9]+", text.lower())

        # Remove stopwords and very short tokens (single characters carry
        # little information for keyword search)
        return [t for t in tokens if t not in STOPWORDS and len(t) >= 2]

    def fit(self, documents: List[str]) -> "BM25SparseEncoder":
        """Build vocabulary and compute IDF from a document corpus.

        Scans all documents to:
        1. Build a token-to-ID mapping (vocabulary)
        2. Count document frequencies (df) per token
        3. Compute IDF using the BM25 formula: log((N - df + 0.5) / (df + 0.5) + 1)
        4. Compute average document length for length normalization

        Args:
            documents: List of document texts to build the vocabulary from.
                Typically the full corpus that will be indexed.

        Returns:
            self (for method chaining: ``encoder = BM25SparseEncoder().fit(docs)``)
        """
        if not documents:
            self.token_to_id = {}
            self.idf = []
            self.doc_count = 0
            self.avg_doc_length = 0.0
            return self

        self.doc_count = len(documents)

        # Tokenize all documents and track document frequencies
        doc_freq: Counter = Counter()
        total_tokens = 0

        for doc in documents:
            tokens = self.tokenize(doc)
            total_tokens += len(tokens)
            # Count each unique token once per document (document frequency)
            unique_tokens = set(tokens)
            for token in unique_tokens:
                doc_freq[token] += 1

        self.avg_doc_length = total_tokens / self.doc_count if self.doc_count > 0 else 0.0

        # Build vocabulary: assign sequential IDs sorted by token for
        # deterministic ordering across runs
        self.token_to_id = {
            token: idx for idx, token in enumerate(sorted(doc_freq.keys()))
        }

        # Compute IDF for each token using BM25 variant:
        #   idf(t) = log((N - df(t) + 0.5) / (df(t) + 0.5) + 1)
        # The +1 inside log ensures IDF is always positive, even for terms
        # appearing in more than half the corpus.
        n = self.doc_count
        self.idf = [0.0] * len(self.token_to_id)
        for token, idx in self.token_to_id.items():
            df = doc_freq[token]
            self.idf[idx] = math.log((n - df + 0.5) / (df + 0.5) + 1)

        logger.info(
            "BM25 vocabulary built: %d terms from %d documents (avg length: %.1f)",
            len(self.token_to_id),
            self.doc_count,
            self.avg_doc_length,
        )
        return self

    def encode_document(self, text: str) -> SparseVector:
        """Encode a document as a sparse vector with BM25 TF components.

        Each dimension corresponds to a vocabulary term. The value is the
        BM25 term frequency component (without IDF):

            value = tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / avgdl))

        IDF is not included here because it will come from the query vector.
        The dot product of query_vector (IDF) and doc_vector (TF component)
        gives the full BM25 score.

        Args:
            text: Document text to encode.

        Returns:
            SparseVector with indices (term IDs) and values (TF components).
        """
        tokens = self.tokenize(text)
        if not tokens:
            return SparseVector()

        # Count term frequencies in this document
        tf_counts = Counter(tokens)
        doc_length = len(tokens)

        indices = []
        values = []

        for token, tf in tf_counts.items():
            if token not in self.token_to_id:
                continue

            idx = self.token_to_id[token]

            # BM25 TF component (saturated term frequency with length norm):
            #   tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / avgdl))
            #
            # - Numerator: tf * (k1+1) scales linearly with tf
            # - Denominator: saturates the score as tf grows
            # - Length normalization: b controls how much longer documents
            #   are penalized (dl / avgdl ratio)
            if self.avg_doc_length > 0:
                length_norm = 1 - self.b + self.b * (doc_length / self.avg_doc_length)
            else:
                length_norm = 1.0

            denominator = tf + self.k1 * length_norm
            tf_component = tf * (self.k1 + 1) / denominator

            indices.append(idx)
            values.append(tf_component)

        return SparseVector(indices=indices, values=values)

    def encode_documents(self, texts: List[str]) -> List[SparseVector]:
        """Encode multiple documents as sparse vectors (batch version).

        Args:
            texts: List of document texts.

        Returns:
            List of SparseVector objects, one per document.
        """
        return [self.encode_document(text) for text in texts]

    def encode_query(self, query: str) -> SparseVector:
        """Encode a query as a sparse vector with IDF values.

        Each dimension corresponds to a vocabulary term present in the query.
        The value is the term's IDF weight. When dot-multiplied with a
        document vector (which contains TF components), the result is the
        full BM25 relevance score.

        Duplicate query terms are included only once (their IDF is the same
        regardless of repetition in the query).

        Args:
            query: Query text to encode.

        Returns:
            SparseVector with indices (term IDs) and values (IDF weights).
        """
        tokens = self.tokenize(query)
        if not tokens:
            return SparseVector()

        # Use unique tokens only (IDF doesn't change with query term repetition)
        seen = set()
        indices = []
        values = []

        for token in tokens:
            if token in seen or token not in self.token_to_id:
                continue
            seen.add(token)

            idx = self.token_to_id[token]
            indices.append(idx)
            values.append(self.idf[idx])

        return SparseVector(indices=indices, values=values)

    def save(self, path: str) -> None:
        """Save encoder state to a JSON file.

        Persists all state needed to reconstruct the encoder: vocabulary,
        IDF values, corpus statistics, and BM25 parameters. This allows
        the encoder to be fitted once during indexing and reloaded during
        retrieval without access to the original corpus.

        Args:
            path: File path for the JSON output.
        """
        data = {
            "token_to_id": self.token_to_id,
            "idf": self.idf,
            "doc_count": self.doc_count,
            "avg_doc_length": self.avg_doc_length,
            "k1": self.k1,
            "b": self.b,
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
        logger.info("BM25 encoder saved to %s (%d terms)", path, len(self.token_to_id))

    @classmethod
    def load(cls, path: str) -> "BM25SparseEncoder":
        """Load encoder state from a JSON file.

        Reconstructs a fully functional encoder from a previously saved
        JSON file. The loaded encoder can encode queries and documents
        identically to the original.

        Args:
            path: Path to a JSON file created by save().

        Returns:
            Reconstructed BM25SparseEncoder instance.
        """
        with open(path) as f:
            data = json.load(f)

        encoder = cls(k1=data["k1"], b=data["b"])
        encoder.token_to_id = data["token_to_id"]
        encoder.idf = data["idf"]
        encoder.doc_count = data["doc_count"]
        encoder.avg_doc_length = data["avg_doc_length"]
        logger.info("BM25 encoder loaded from %s (%d terms)", path, len(encoder.token_to_id))
        return encoder
