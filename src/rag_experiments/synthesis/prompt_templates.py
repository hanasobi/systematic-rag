"""Prompt template variants for response synthesis experiments.

Three variants targeting different verbosity levels:
- standard: Balanced (500 chars max), with negative test handling
- concise: Brief answers (300 chars max), 1-2 sentences
- detailed: Comprehensive answers (1000 chars max), with examples
"""

from llama_index.core.prompts import PromptTemplate

from .response_synthesizer import DEFAULT_QA_TEMPLATE


PROMPT_TEMPLATES = {
    "standard": DEFAULT_QA_TEMPLATE,

    "concise": PromptTemplate(
        "Context information is below.\n"
        "---------------------\n"
        "{context_str}\n"
        "---------------------\n"
        "Answer the query in 1-2 sentences. Be precise and factual.\n"
        "Keep your answer under 300 characters.\n"
        "If the context does not contain sufficient information, "
        "respond with: 'Based on the provided information, "
        "a reliable answer cannot be given.'\n"
        "Query: {query_str}\n"
        "Answer: "
    ),

    "detailed": PromptTemplate(
        "Context information from multiple sources is below.\n"
        "---------------------\n"
        "{context_str}\n"
        "---------------------\n"
        "Provide a comprehensive answer to the query. Include key details "
        "and explain technical concepts where relevant.\n"
        "Keep your answer under 1000 characters.\n"
        "If the context does not contain sufficient information, "
        "respond with: 'Based on the provided information, "
        "a reliable answer cannot be given.'\n"
        "Query: {query_str}\n"
        "Answer: "
    ),
}

PROMPT_MAX_LENGTHS = {
    "standard": 500,
    "concise": 300,
    "detailed": 1000,
}
