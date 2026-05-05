from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, Field


class Triple(BaseModel):
    subject: str
    predicate: str
    object: str
    subject_type: str = "Unknown"
    object_type: str = "Unknown"
    evidence: str
    source_doc: str
    chunk_id: int


class LLMUsage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class AnswerResult(BaseModel):
    question: str
    answer: str
    supporting_nodes: list[str] = Field(default_factory=list)
    context_items: list[str] = Field(default_factory=list)
    usage: LLMUsage = Field(default_factory=LLMUsage)
    cost_usd: float = 0.0


class BenchmarkQuestion(BaseModel):
    id: str
    question: str
    expected_entities: list[str]
    note: str = ""


class BenchmarkItemResult(BaseModel):
    id: str
    question: str
    expected_entities: list[str]
    graph_answer: str
    vector_answer: str
    graph_correct: bool
    vector_correct: bool
    graph_latency_sec: float
    vector_latency_sec: float
    graph_cost_usd: float
    vector_cost_usd: float


@dataclass(frozen=True)
class ModelPricing:
    input_per_million: float
    output_per_million: float


def normalize_text(value: str) -> str:
    return " ".join(value.lower().strip().split())


def contains_all_expected(answer: str, expected_entities: list[str]) -> bool:
    normalized = normalize_text(answer)
    return all(normalize_text(entity) in normalized for entity in expected_entities)


def as_json_dict(model: BaseModel) -> dict[str, Any]:
    return model.model_dump(mode="json")
