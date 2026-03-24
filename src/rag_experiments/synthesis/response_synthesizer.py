"""Response synthesis using LlamaIndex."""

from typing import List, Dict, Any, Optional
from dataclasses import dataclass
from contextlib import contextmanager
import logging
import time
import warnings

from llama_index.core import get_response_synthesizer
from llama_index.core.response_synthesizers.type import ResponseMode
from llama_index.core.schema import TextNode, NodeWithScore
from llama_index.core.prompts import PromptTemplate
# Lazy imports for LLM providers - imported only when needed
# from llama_index.llms.openai import OpenAI
# from llama_index.llms.anthropic import Anthropic
# from llama_index.llms.mistralai import MistralAI

from ..defaults import DEFAULT_LLM_PROVIDER, DEFAULT_LLM_MODEL, DEFAULT_RESPONSE_MODE
from ..evaluation.llm_metrics import CostTracker

logger = logging.getLogger(__name__)


# Custom QA prompt template with length constraint and negative test handling
DEFAULT_QA_TEMPLATE = PromptTemplate(
    "Context information from multiple sources is below.\n"
    "---------------------\n"
    "{context_str}\n"
    "---------------------\n"
    "Given the context information and no prior knowledge, answer the query.\n"
    "Keep your answer under 500 characters.\n"
    "\n"
    "IMPORTANT: For queries asking 'What is X?' or requesting definitions/explanations:\n"
    "- The context must contain actual explanatory content about X, "
    "not just mentions or references.\n"
    "- If X is only mentioned in passing without sufficient detail "
    "to answer, use the fallback message.\n"
    "\n"
    "If the context does not contain sufficient information to answer the query reliably, "
    "respond with: 'Based on the provided information, a reliable answer cannot be given.'\n"
    "Query: {query_str}\n"
    "Answer: "
)


@dataclass
class UsageTracker:
    """Track timing and token usage for synthesis calls.

    Attributes:
        start_time: Start timestamp (seconds since epoch)
        end_time: End timestamp (seconds since epoch)
        latency_ms: Total latency in milliseconds
    """
    start_time: float = 0.0
    end_time: float = 0.0
    latency_ms: float = 0.0


class ResponseSynthesizer:
    """Synthesize responses from retrieved chunks using LlamaIndex.

    Wraps LlamaIndex's response synthesis to work with our RAG engine's chunk format.
    Supports multiple LLM providers and response modes.

    Example:
        >>> from llama_index.llms.openai import OpenAI
        >>>
        >>> synthesizer = ResponseSynthesizer(
        ...     llm_provider="openai",
        ...     model_name="gpt-4o-mini",
        ...     response_mode="tree_summarize"
        ... )
        >>>
        >>> chunks = [
        ...     {'content': 'SageMaker is a managed ML service...', 'distance': 0.2},
        ...     {'content': 'It provides training tools...', 'distance': 0.3}
        ... ]
        >>>
        >>> result = synthesizer.synthesize("What is SageMaker?", chunks)
        >>> print(result['response'])
        "Amazon SageMaker is a fully managed machine learning service..."
    """

    def __init__(
        self,
        llm_provider: str = DEFAULT_LLM_PROVIDER,
        model_name: str = DEFAULT_LLM_MODEL,
        response_mode: str = DEFAULT_RESPONSE_MODE,
        api_key: Optional[str] = None,
        endpoint_url: Optional[str] = None,
        custom_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        gpu_hourly_rate: float = 0.98
    ):
        """Initialize response synthesizer.

        Args:
            llm_provider: LLM provider ('openai', 'anthropic', 'mistral', or 'vllm')
                (default from defaults.DEFAULT_LLM_PROVIDER)
            model_name: Model name (e.g., 'gpt-4o-mini', 'claude-3-haiku-20240307',
                'llama-3.1-8b-instruct' for vLLM)
                (default from defaults.DEFAULT_LLM_MODEL)
            response_mode: Response synthesis mode
                (tree_summarize, refine, compact, simple_summarize)
                (default from defaults.DEFAULT_RESPONSE_MODE)
            api_key: Optional API key (if not set in environment)
            endpoint_url: Optional custom endpoint URL (required for vLLM provider)
            custom_prompt: Optional custom prompt template string. Must include
                {context_str} and {query_str} placeholders. If not provided,
                uses DEFAULT_QA_TEMPLATE.
            temperature: Optional sampling temperature (0.0 = deterministic,
                higher = more creative). None uses provider default.
            gpu_hourly_rate: Hourly GPU cost for vLLM time-based pricing
                (default: 0.98 for g6.xlarge L4 in eu-central-1)

        Note:
            Default values imported from defaults.py (single source of truth).
            For vLLM provider, endpoint_url should point to vLLM server
            (e.g., 'http://vllm-server.rag-experiments-dev.svc.cluster.local:8000/v1')
        """
        self.llm_provider = llm_provider
        self.model_name = model_name
        self.response_mode = ResponseMode(response_mode)
        self.endpoint_url = endpoint_url
        self.temperature = temperature
        self.gpu_hourly_rate = gpu_hourly_rate

        # Build optional kwargs (LlamaIndex uses Pydantic — None is not accepted)
        temp_kwargs = {"temperature": temperature} if temperature is not None else {}

        # Initialize LLM (lazy imports to avoid dependency issues)
        if llm_provider == "openai":
            from llama_index.llms.openai import OpenAI
            self.llm = OpenAI(
                model=model_name, api_key=api_key, **temp_kwargs
            )
        elif llm_provider == "anthropic":
            from llama_index.llms.anthropic import Anthropic
            self.llm = Anthropic(
                model=model_name, api_key=api_key, **temp_kwargs
            )
        elif llm_provider == "mistral":
            from llama_index.llms.mistralai import MistralAI
            self.llm = MistralAI(
                model=model_name, api_key=api_key, **temp_kwargs
            )
        elif llm_provider == "vllm":
            if not endpoint_url:
                raise ValueError(
                    "endpoint_url is required for vLLM provider. "
                    "Example: 'http://vllm-svc.ml-models.svc.cluster.local:8000/v1'"
                )
            # OpenAILike avoids LlamaIndex's model-name-to-context-size
            # lookup that fails for non-OpenAI names (e.g. 'Qwen/Qwen3-8B')
            from llama_index.llms.openai_like import OpenAILike
            self.llm = OpenAILike(
                model=model_name,
                api_key="EMPTY",
                api_base=endpoint_url,
                context_window=4096,  # matches vLLM --max-model-len
                is_chat_model=True,
                **temp_kwargs
            )
        else:
            raise ValueError(
                f"Unsupported LLM provider: {llm_provider}. "
                "Supported: 'openai', 'anthropic', 'mistral', 'vllm'"
            )

        # Create synthesizer with custom prompt template
        # Use custom prompt if provided, otherwise use default
        prompt_template = (
            PromptTemplate(custom_prompt) if custom_prompt
            else DEFAULT_QA_TEMPLATE
        )
        self.synthesizer = get_response_synthesizer(
            llm=self.llm,
            response_mode=self.response_mode,  # Pass enum directly
            summary_template=prompt_template,  # Use custom or default prompt
            use_async=False
        )

        logger.info(
            f"ResponseSynthesizer initialized with {llm_provider}/{model_name} "
            f"(mode: {response_mode})"
        )

    def synthesize(
        self,
        query: str,
        chunks: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Synthesize response from retrieved chunks.

        Args:
            query: User query
            chunks: Retrieved chunks from RAGEngine.retrieve()
                   Each chunk: {'content': str, 'metadata': dict, 'distance': float, 'id': str}

        Returns:
            {
                'response': str,  # Synthesized response
                'source_nodes': List[dict],  # Source chunks used with scores
                'metadata': dict  # Synthesis metadata (mode, provider, model)
            }

        Example:
            >>> chunks = [
            ...     {'content': 'SageMaker is a managed ML service...', 'distance': 0.2},
            ...     {'content': 'It provides tools for training...', 'distance': 0.3}
            ... ]
            >>> result = synthesizer.synthesize("What is SageMaker?", chunks)
            >>> print(result['response'])
            "Amazon SageMaker is a fully managed machine learning service..."
        """
        if not chunks:
            return {
                'response': "No relevant information found.",
                'source_nodes': [],
                'metadata': {
                    'response_mode': self.response_mode.value,
                    'llm_provider': self.llm_provider,
                    'model': self.model_name,
                    'tokens': {
                        'prompt': 0,
                        'completion': 0,
                        'total': 0
                    },
                    'cost': {
                        'prompt_cost': 0.0,
                        'completion_cost': 0.0,
                        'total_cost': 0.0
                    },
                    'latency_ms': 0.0
                }
            }

        # Convert chunks to LlamaIndex nodes
        nodes = self._chunks_to_nodes(chunks)

        # Synthesize response with timing
        with self._track_usage() as tracker:
            response = self.synthesizer.synthesize(
                query=query,
                nodes=nodes
            )

        # Extract token counts
        tokens = self._extract_tokens(response, query=query, nodes=nodes)

        # Calculate costs (pass latency for vLLM time-based pricing)
        costs = self._calculate_costs(tokens, latency_ms=tracker.latency_ms)

        return {
            'response': str(response),
            'source_nodes': [
                {
                    'content': (
                        getattr(node.node, 'text', '')
                        or node.node.get_content()
                    ),
                    'metadata': node.node.metadata,
                    'score': node.score
                }
                for node in response.source_nodes
            ],
            'metadata': {
                'response_mode': self.response_mode.value,
                'llm_provider': self.llm_provider,
                'model': self.model_name,
                'tokens': tokens,
                'cost': costs,
                'latency_ms': tracker.latency_ms
            }
        }

    @contextmanager
    def _track_usage(self):
        """Context manager to track token usage and timing.

        Yields:
            UsageTracker: Tracker object with timing information

        Example:
            >>> with synthesizer._track_usage() as tracker:
            ...     response = self.synthesizer.synthesize(query, nodes)
            >>> print(f"Latency: {tracker.latency_ms}ms")
        """
        tracker = UsageTracker()
        tracker.start_time = time.time()
        try:
            yield tracker
        finally:
            tracker.end_time = time.time()
            tracker.latency_ms = (tracker.end_time - tracker.start_time) * 1000

    def _extract_tokens(
        self,
        response: Any,
        query: Optional[str] = None,
        nodes: Optional[List[NodeWithScore]] = None
    ) -> Dict[str, Any]:
        """Extract token counts from LlamaIndex response.

        Tries to extract actual token counts from response metadata.
        Falls back to estimation if metadata unavailable.

        Args:
            response: LlamaIndex response object
            query: Query string (for estimation fallback)
            nodes: Node list (for estimation fallback)

        Returns:
            {
                'prompt': int,        # Prompt tokens
                'completion': int,    # Completion tokens
                'total': int,         # Total tokens
                'estimated': bool     # True if tokens were estimated
            }
        """
        # Try to get metadata from response
        metadata = getattr(response, 'metadata', {})

        # Debug: Log metadata structure to understand token extraction issues
        logger.debug(
            f"Token metadata extraction - Response type: {type(response).__name__}, "
            f"Metadata keys: {list(metadata.keys())}, "
            f"Metadata content: {metadata}"
        )

        # OpenAI-style metadata
        if 'prompt_tokens' in metadata:
            return {
                'prompt': metadata['prompt_tokens'],
                'completion': metadata['completion_tokens'],
                'total': metadata['total_tokens'],
                'estimated': False
            }

        # Anthropic-style metadata
        if 'input_tokens' in metadata:
            input_tokens = metadata['input_tokens']
            output_tokens = metadata['output_tokens']
            return {
                'prompt': input_tokens,
                'completion': output_tokens,
                'total': input_tokens + output_tokens,
                'estimated': False
            }

        # Fallback to estimation
        # Note: Token estimation is working correctly; no need to warn
        # metadata structure varies by provider and may not always be available

        # Estimate based on text length
        prompt_tokens = 0
        if query:
            prompt_tokens += CostTracker.estimate_tokens(query)
        if nodes:
            for node in nodes:
                node_text = getattr(node.node, 'text', '')
                prompt_tokens += CostTracker.estimate_tokens(node_text)

        # Add overhead for system prompt, formatting, etc. (~20% typical)
        prompt_tokens = int(prompt_tokens * 1.2)

        response_text = str(response) if response else ""
        completion_tokens = CostTracker.estimate_tokens(response_text)

        return {
            'prompt': prompt_tokens,
            'completion': completion_tokens,
            'total': prompt_tokens + completion_tokens,
            'estimated': True
        }

    def _calculate_costs(
        self,
        tokens: Dict[str, Any],
        latency_ms: Optional[float] = None
    ) -> Dict[str, Any]:
        """Calculate costs using CostTracker or GPU time-based pricing.

        Args:
            tokens: Token counts dict with 'prompt', 'completion', 'total'
            latency_ms: Synthesis latency in milliseconds (for vLLM GPU time-based pricing)

        Returns:
            For API providers (openai, anthropic, mistral):
            {
                'prompt_cost': float,
                'completion_cost': float,
                'total_cost': float,
                'estimated': bool (preserved from tokens if present),
                'warning': str (if model not found)
            }

            For vLLM provider:
            {
                'prompt_cost': 0.0,  # Not applicable for GPU time-based
                'completion_cost': 0.0,  # Not applicable for GPU time-based
                'total_cost': float,
                'gpu_hours': float,
                'pricing_model': 'gpu_time',
                'gpu_hourly_rate': 0.53
            }
        """
        # vLLM uses GPU time-based pricing
        if self.llm_provider == "vllm":
            if latency_ms is None:
                logger.warning("latency_ms not provided for vLLM cost calculation")
                gpu_hours = 0.0
            else:
                # Convert latency to hours
                gpu_hours = latency_ms / 1000.0 / 3600.0

            total_cost = gpu_hours * self.gpu_hourly_rate

            return {
                'prompt_cost': 0.0,  # Not applicable for time-based
                'completion_cost': 0.0,  # Not applicable for time-based
                'total_cost': total_cost,
                'gpu_hours': gpu_hours,
                'pricing_model': 'gpu_time',
                'gpu_hourly_rate': self.gpu_hourly_rate
            }

        # API providers use token-based pricing
        try:
            costs = CostTracker.calculate_cost(
                self.model_name,
                tokens['prompt'],
                tokens['completion']
            )
            # Preserve estimation flag if present
            if tokens.get('estimated'):
                costs['estimated'] = True
            return costs
        except (KeyError, ValueError) as e:
            # Model not in pricing table
            warnings.warn(
                f"Could not calculate costs for model '{self.model_name}': {e}",
                RuntimeWarning
            )
            return {
                'prompt_cost': 0.0,
                'completion_cost': 0.0,
                'total_cost': 0.0,
                'warning': f"Model '{self.model_name}' not in pricing table"
            }

    def _chunks_to_nodes(
        self,
        chunks: List[Dict[str, Any]]
    ) -> List[NodeWithScore]:
        """Convert RAGEngine chunks to LlamaIndex nodes.

        Args:
            chunks: RAGEngine chunks with content, metadata, distance

        Returns:
            List of NodeWithScore objects
        """
        nodes = []
        for chunk in chunks:
            # Create TextNode from chunk
            node = TextNode(
                text=chunk['content'],
                metadata=chunk.get('metadata', {}),
                id_=chunk.get('id', '')
            )

            # Convert distance to score (0-1, where 1 is best)
            # Distance is typically 0-2 from cosine similarity
            distance = chunk.get('distance', 1.0)
            score = max(0.0, 1.0 - (distance / 2.0))

            nodes.append(NodeWithScore(node=node, score=score))

        return nodes
