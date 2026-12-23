"""Pydantic models and JSON schemas for pipeline IO contracts."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

QuestionCategory = Literal[
    "objects", "count", "color", "spatial", "attribute", "scene", "style"
]


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    category: QuestionCategory
    q: str
    gold: str
    accepted_aliases: list[str] = Field(default_factory=list)


class QuestionBank(BaseModel):
    model_config = ConfigDict(extra="forbid")

    questions: list[Question]


class JudgeOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    choice: Literal["A", "B", "tie"]
    confidence: int = Field(ge=1, le=5)
    primary_reason: str = Field(max_length=200)


def judge_json_schema() -> dict[str, Any]:
    """Hand-rolled JSON Schema for vLLM `GuidedDecodingParams(json=...)`.

    We do not use `JudgeOutput.model_json_schema()` directly because vLLM's
    xgrammar backend prefers explicit `additionalProperties: false` and
    primitive enum form, which Pydantic's exporter wraps in `anyOf` blocks.
    """
    return {
        "type": "object",
        "properties": {
            "choice": {"type": "string", "enum": ["A", "B", "tie"]},
            "confidence": {"type": "integer", "minimum": 1, "maximum": 5},
            "primary_reason": {"type": "string", "maxLength": 200},
        },
        "required": ["choice", "confidence", "primary_reason"],
        "additionalProperties": False,
    }


def question_bank_gemini_schema() -> dict[str, Any]:
    """Gemini-compatible OpenAPI-subset schema for QuestionBank.

    Gemini's `response_schema` does NOT accept `additionalProperties`, so we
    cannot pass `QuestionBank` (a Pydantic v2 model with extra="forbid")
    directly — its auto-generated schema emits the forbidden field and the
    API returns 400 INVALID_ARGUMENT. This hand-rolled dict mirrors the
    Pydantic model's shape using only fields Gemini accepts.
    """
    return {
        "type": "object",
        "properties": {
            "questions": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "string"},
                        "category": {
                            "type": "string",
                            "enum": list(QuestionCategory.__args__),
                        },
                        "q": {"type": "string"},
                        "gold": {"type": "string"},
                        "accepted_aliases": {
                            "type": "array",
                            "items": {"type": "string"},
                        },
                    },
                    "required": ["id", "category", "q", "gold", "accepted_aliases"],
                },
            },
        },
        "required": ["questions"],
    }
