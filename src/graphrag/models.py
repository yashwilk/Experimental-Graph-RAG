"""
Structured-output schemas used when prompting the LLM, plus the
result objects returned by the query engine.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

from pydantic import BaseModel, Field


class Concepts(BaseModel):
    """LLM structured output for concept extraction."""
    concepts_list: List[str] = Field(description="List of key concepts found in the text")


class AnswerCheck(BaseModel):
    """LLM structured output used to decide whether traversal can stop early."""
    is_complete: bool = Field(description="Whether the current context fully answers the query")
    answer: str = Field(description="The answer, if the context is complete; otherwise empty")


@dataclass
class QueryResult:
    """Everything a caller needs from a query, for logging/debugging/UI."""
    answer: str
    traversal_path: List[int] = field(default_factory=list)
    filtered_content: Dict[int, str] = field(default_factory=dict)
    steps_taken: int = 0
    llm_calls_made: int = 0
    context_truncated: bool = False
