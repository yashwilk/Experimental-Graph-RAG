from typing import List

from pydantic import BaseModel, Field


class Concepts(BaseModel):
    concepts_list: List[str] = Field(description="List of concepts")


class AnswerCheck(BaseModel):
    is_complete: bool = Field(description="Whether the current context provides a complete answer to the query")
    answer: str = Field(description="The current answer based on the context, if any")
