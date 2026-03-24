"""RAG Experiments package.

RAG (Retrieval-Augmented Generation) experimentation framework for evaluating
embedders, chunkers, vectorstores, and retrieval strategies.
Uses dependency injection and Strategy pattern for flexible, testable components.

Imports are lazy to avoid loading heavy dependencies (torch, weaviate, etc.)
when only lightweight modules are needed (e.g. MLflowLogger).
"""


def __getattr__(name):
    """Lazy import: only load modules when accessed."""
    _imports = {
        # Core
        "RAGEngine": (".rag_engine", "RAGEngine"),
        "HybridRAGEngine": (".hybrid_rag_engine", "HybridRAGEngine"),
        "RAGConfig": (".config", "RAGConfig"),
        "ChangeTracker": (".change_tracker", "ChangeTracker"),
        # Base classes
        "Chunker": (".base", "Chunker"),
        "Embedder": (".base", "Embedder"),
        "VectorStore": (".base", "VectorStore"),
        "DocumentLoader": (".base", "DocumentLoader"),
        "Reranker": (".base", "Reranker"),
        "Evaluator": (".base", "Evaluator"),
        # Concrete implementations
        "BGEEmbedder": (".embedders", "BGEEmbedder"),
        "E5Embedder": (".embedders", "E5Embedder"),
        "FixedChunker": (".chunkers", "FixedChunker"),
        "RecursiveChunker": (".chunkers", "RecursiveChunker"),
        "ChromaVectorStore": (".vectorstores", "ChromaVectorStore"),
        "QdrantVectorStore": (".vectorstores", "QdrantVectorStore"),
        "PDFLoader": (".loaders", "PDFLoader"),
        "HTMLLoader": (".loaders", "HTMLLoader"),
        "SentenceTransformerReranker": (
            ".rerankers", "SentenceTransformerReranker"
        ),
        "SimilarityReranker": (".rerankers", "SimilarityReranker"),
        "LLMReranker": (".rerankers", "LLMReranker"),
        "LlamaIndexEvaluator": (
            ".evaluators", "LlamaIndexEvaluator"
        ),
    }

    if name in _imports:
        module_path, attr = _imports[name]
        import importlib
        module = importlib.import_module(module_path, __package__)
        return getattr(module, attr)

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__version__ = "0.1.0"
__all__ = [
    # Core
    "RAGEngine",
    "HybridRAGEngine",
    "RAGConfig",
    "ChangeTracker",
    # Base classes (for type hints and custom implementations)
    "Chunker",
    "Embedder",
    "VectorStore",
    "DocumentLoader",
    "Reranker",
    "Evaluator",
    # Concrete implementations
    "BGEEmbedder",
    "E5Embedder",
    "FixedChunker",
    "RecursiveChunker",
    "ChromaVectorStore",
    "QdrantVectorStore",
    "PDFLoader",
    "HTMLLoader",
    "SentenceTransformerReranker",
    "SimilarityReranker",
    "LLMReranker",
    "LlamaIndexEvaluator",
]
