from typing import Annotated, Any, Dict, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

OutputFormat = Literal["json", "markdown"]
TaskType = Literal["retrieve_answer", "extract", "compare", "agent_invoke"]


class SourceCitation(BaseModel):
    chunk_id: str
    document_id: str
    document_version: str
    source: str
    title: str
    document_type: str
    date: str
    section: str
    chunk_index: int


class RetrieveAnswerTask(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task_type: Literal["retrieve_answer"]
    query: str = Field(min_length=1, max_length=4000)
    document_type: Optional[Literal["txt", "pdf", "docx"]] = None
    source: Optional[str] = Field(default=None, max_length=512)
    output_format: OutputFormat = "json"

    @field_validator("query")
    @classmethod
    def reject_blank_query(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("Query text cannot be blank.")
        return normalized

    @field_validator("source")
    @classmethod
    def normalize_source(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        normalized = value.strip()
        if not normalized:
            raise ValueError("Source filter cannot be blank.")
        return normalized


class ExtractionField(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=80)
    description: Optional[str] = Field(default=None, max_length=500)

    @field_validator("name")
    @classmethod
    def normalize_name(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("Extraction field names cannot be blank.")
        return normalized


class ExtractTask(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task_type: Literal["extract"]
    query: str = Field(min_length=1, max_length=4000)
    fields: list[ExtractionField] = Field(min_length=1, max_length=20)
    document_type: Optional[Literal["txt", "pdf", "docx"]] = None
    source: Optional[str] = Field(default=None, max_length=512)
    output_format: OutputFormat = "json"

    @field_validator("query")
    @classmethod
    def reject_blank_query(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("Query text cannot be blank.")
        return normalized

    @field_validator("source")
    @classmethod
    def normalize_source(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        normalized = value.strip()
        if not normalized:
            raise ValueError("Source filter cannot be blank.")
        return normalized

    @model_validator(mode="after")
    def reject_duplicate_fields(self) -> "ExtractTask":
        names = [field.name.casefold() for field in self.fields]
        if len(names) != len(set(names)):
            raise ValueError("Extraction field names must be unique.")
        return self


class CompareTask(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task_type: Literal["compare"]
    sources: list[str] = Field(min_length=2, max_length=2)
    criteria: list[str] = Field(min_length=1, max_length=10)
    output_format: OutputFormat = "json"

    @field_validator("sources")
    @classmethod
    def validate_sources(cls, values: list[str]) -> list[str]:
        normalized = [value.strip() for value in values]
        if any(not value for value in normalized):
            raise ValueError("Comparison sources cannot be blank.")
        if normalized[0].casefold() == normalized[1].casefold():
            raise ValueError("Comparison requires two distinct sources.")
        return normalized

    @field_validator("criteria")
    @classmethod
    def validate_criteria(cls, values: list[str]) -> list[str]:
        normalized = [value.strip() for value in values]
        if any(not value for value in normalized):
            raise ValueError("Comparison criteria cannot be blank.")
        if len({value.casefold() for value in normalized}) != len(normalized):
            raise ValueError("Comparison criteria must be unique.")
        return normalized


class AgentInvokeTask(BaseModel):
    """Invoke one published governed agent (Milestone 12 #3).

    The ``input`` payload is template-shaped and validated per template at
    dispatch time (allowlisted keys only); the versioned agent identity is
    tenant-resolved from the verified principal, never from client data
    beyond the (tenant_id, agent_name, agent_version) lookup key.
    """

    model_config = ConfigDict(extra="forbid")

    task_type: Literal["agent_invoke"]
    agent_name: str = Field(pattern=r"^[a-z][a-z0-9_-]{0,79}$")
    agent_version: str = Field(pattern=r"^\d+\.\d+\.\d+$")
    input: Dict[str, Any] = Field(default_factory=dict)

    @field_validator("input")
    @classmethod
    def _bounded_input(cls, value: Dict[str, Any]) -> Dict[str, Any]:
        if len(value) > 20:
            raise ValueError("Agent input must have at most 20 fields.")
        if any(not str(key).strip() for key in value):
            raise ValueError("Agent input field names cannot be blank.")
        return value


TaskRequest = Annotated[
    Union[RetrieveAnswerTask, ExtractTask, CompareTask, AgentInvokeTask],
    Field(discriminator="task_type"),
]


class RetrieveAnswerResult(BaseModel):
    task_type: Literal["retrieve_answer"]
    answer: str


class ExtractResult(BaseModel):
    task_type: Literal["extract"]
    values: dict[str, Optional[str]]


class ComparisonFinding(BaseModel):
    criterion: str
    values: dict[str, Optional[str]]
    analysis: str


class CompareResult(BaseModel):
    task_type: Literal["compare"]
    summary: str
    comparisons: list[ComparisonFinding]


class AgentInvokeResult(BaseModel):
    task_type: Literal["agent_invoke"]
    agent_name: str
    agent_version: str
    template_id: str
    # Template output as a plain JSON object (the underlying task result
    # payload for qa_retrieval/extract_structured; {"task_type":
    # "summarise", "summary": ...} for summarise).
    value: Dict[str, Any]


TaskResult = Annotated[
    Union[RetrieveAnswerResult, ExtractResult, CompareResult, AgentInvokeResult],
    Field(discriminator="task_type"),
]


class TaskResponse(BaseModel):
    task_id: str
    task_type: TaskType
    status: Literal["completed"]
    output_format: OutputFormat
    sources: list[SourceCitation]
    warnings: list[str]
    artifact_refs: list[str]
    result: TaskResult
    rendered_output: Optional[str] = None
    # Telemetry signals (M2/M3): chunks retrieved before citation
    # deduplication, and the critic outcome when a critic actually ran.
    # None means "not measured / no critic" rather than a zero/false.
    retrieved_chunk_count: Optional[int] = None
    critic_passed: Optional[bool] = None
