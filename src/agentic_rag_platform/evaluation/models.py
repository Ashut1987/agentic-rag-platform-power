"""Golden-set contracts for retrieval evaluation (Milestone 3 PR-D)."""

from typing import List, Optional

from pydantic import BaseModel, ConfigDict, Field


class GoldenQuestion(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1, max_length=80)
    question: str = Field(min_length=1, max_length=2000)
    # Relevance is judged at document level: a retrieved chunk is relevant
    # when its source path is in this list.
    expected_sources: List[str] = Field(min_length=1)
    notes: Optional[str] = None


class GoldenSet(BaseModel):
    model_config = ConfigDict(extra="forbid")

    questions: List[GoldenQuestion] = Field(min_length=1)
