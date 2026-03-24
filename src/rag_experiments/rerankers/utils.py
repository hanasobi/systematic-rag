"""Shared utilities for rerankers - chunks/nodes conversion."""

from typing import List, Dict, Any
from llama_index.core.schema import NodeWithScore, TextNode


def chunks_to_nodes(chunks: List[Dict[str, Any]]) -> List[NodeWithScore]:
    """Convert RAGEngine chunks to LlamaIndex nodes.

    Args:
        chunks: RAGEngine chunks with content, metadata, distance, id

    Returns:
        List of NodeWithScore objects for use with LlamaIndex rerankers

    Example:
        >>> chunks = [
        ...     {'content': 'SageMaker is...', 'metadata': {...}, 'distance': 0.2, 'id': 'chunk_1'}
        ... ]
        >>> nodes = chunks_to_nodes(chunks)
        >>> # nodes[0].node.text == 'SageMaker is...'
        >>> # nodes[0].score == 0.9 (converted from distance 0.2)
    """
    nodes = []
    for chunk in chunks:
        node = TextNode(
            text=chunk['content'],
            metadata=chunk.get('metadata', {}),
            id_=chunk.get('id', '')
        )

        # Convert distance to score (lower distance = higher score)
        # Assuming cosine distance [0, 2], invert to score [0, 1]
        distance = chunk.get('distance', 1.0)
        score = max(0.0, 1.0 - (distance / 2.0))

        nodes.append(NodeWithScore(node=node, score=score))

    return nodes


def nodes_to_chunks(nodes: List[NodeWithScore]) -> List[Dict[str, Any]]:
    """Convert LlamaIndex nodes back to RAGEngine chunks.

    Args:
        nodes: LlamaIndex NodeWithScore objects

    Returns:
        List of chunk dictionaries compatible with RAGEngine

    Example:
        >>> # After reranking with LlamaIndex
        >>> reranked_nodes = reranker.postprocess_nodes(nodes, query_str=query)
        >>> chunks = nodes_to_chunks(reranked_nodes)
        >>> # Returns chunks in reranked order
    """
    chunks = []
    for node in nodes:
        # Convert score back to distance
        # Explicitly convert to Python float for JSON serialization
        score = float(node.score if node.score is not None else 0.5)
        distance = float(max(0.0, (1.0 - score) * 2.0))

        # Get text content (handle both TextNode and BaseNode)
        content = getattr(node.node, 'text', '') or node.node.get_content()

        chunks.append({
            'content': content,
            'metadata': node.node.metadata,
            'distance': distance,
            'score': score,  # Include for transparency
            'id': node.node.id_
        })

    return chunks
