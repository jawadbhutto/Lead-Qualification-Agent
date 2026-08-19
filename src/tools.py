"""LangChain tools and deterministic business logic for lead qualification."""
from __future__ import annotations

import re
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

try:
    from langchain_core.tools import tool
except ImportError:  # allows tests to run before dependencies are installed
    def tool(func):
        return func

import config
from prompts import (
    CRM_PROMPT,
    EXTRACTION_PROMPT,
    MISSING_PROMPT,
    NEXT_ACTION_PROMPT,
    SERVICE_PROMPT,
)


# ---------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------
class LeadDetails(BaseModel):
    model_config = ConfigDict(extra="forbid")

    lead_name: Optional[str] = None
    company: Optional[str] = None
    industry: Optional[str] = None
    location: Optional[str] = None
    requirement: Optional[str] = None
    timeline: Optional[str] = None
    budget: Optional[str] = None


class ServiceClassification(BaseModel):
    model_config = ConfigDict(extra="forbid")

    services: list[str] = Field(default_factory=list)

    @field_validator("services")
    @classmethod
    def validate_services(cls, value: list[str]) -> list[str]:
        cleaned = []
        for item in value:
            item = str(item).strip()
            if item and item in config.SERVICES and item not in cleaned:
                cleaned.append(item)
        return cleaned or ["Unknown / Other"]


class MissingInformation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    missing_fields: list[str] = Field(default_factory=list)


class NextAction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: str
    reason: str = ""

    @field_validator("action")
    @classmethod
    def validate_action(cls, value: str) -> str:
        value = value.strip()
        return value if value in config.NEXT_ACTIONS else "Ask for missing details"


class CRMNote(BaseModel):
    model_config = ConfigDict(extra="forbid")

    summary: str
    business_problem: str
    possible_solution: str
    missing_information: list[str] = Field(default_factory=list)
    recommended_next_step: str


class ScoreResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    lead_score: int = Field(ge=0, le=100)
    lead_quality: str
    breakdown: dict[str, int] = Field(default_factory=dict)

    @field_validator("lead_quality")
    @classmethod
    def validate_quality(cls, value: str) -> str:
        return value if value in config.QUALITY_LABELS else "Low Fit"


class FinalLeadOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    lead_name: Optional[str] = None
    company: Optional[str] = None
    industry: Optional[str] = None
    location: Optional[str] = None
    requirement: Optional[str] = None
    service_needed: str = "Unknown / Other"
    urgency: Optional[str] = None
    budget_available: Optional[str] = None
    missing_information: list[str]
    lead_score: int = Field(ge=0, le=100)
    lead_quality: str
    recommended_next_action: str
    crm_note: str


# ---------------------------------------------------------------------
# LLM-backed helper functions
# ---------------------------------------------------------------------
def _groq_schema(schema: type[BaseModel]) -> dict:
    """Return a Groq-compatible strict JSON schema.

    Groq strict JSON Schema requires `required` to include every property.
    Pydantic Optional fields remain nullable, so the model can return null
    for unknown values while the schema still satisfies Groq's validator.
    """
    schema_json = schema.model_json_schema()
    properties = schema_json.get("properties", {})
    schema_json["required"] = list(properties.keys())
    schema_json["additionalProperties"] = False
    return schema_json

def _groq_json(schema: type[BaseModel], prompt: str) -> BaseModel:
    """Call Groq JSON Schema mode directly, then validate with Pydantic.

    This avoids ChatGroq.with_structured_output(function_calling) for GPT-OSS,
    which can force an internal tool call and produce the 400 error:
    "Tool choice is required, but model did not call a tool".
    """
    import json
    from groq import Groq

    client = Groq(api_key=config.GROQ_API_KEY)
    schema_json = _groq_schema(schema)

    response = client.chat.completions.create(
        model=config.MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": "Return ONLY JSON that conforms to the provided JSON Schema. Do not add markdown, commentary, or extra keys.",
            },
            {
                "role": "user",
                "content": f"JSON Schema:\n{json.dumps(schema_json, ensure_ascii=False)}\n\nTask:\n{prompt}",
            },
        ],
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": schema.__name__.lower(),
                "strict": True,
                "schema": schema_json,
            },
        },
        temperature=config.TEMPERATURE,
        max_tokens=config.MAX_TOKENS,
        reasoning_effort="medium",
        reasoning_format="hidden",
    )

    content = response.choices[0].message.content or "{}"
    return schema.model_validate(json.loads(content))


@tool
def extract_lead_details(enquiry: str) -> dict:
    """Extract lead name, company, industry, location, requirement, timeline and budget from an enquiry."""
    result = _groq_json(LeadDetails, EXTRACTION_PROMPT.format(enquiry=enquiry))
    return result.model_dump()


@tool
def classify_service_type(enquiry: str) -> dict:
    """Identify one or more requested service categories from an enquiry."""
    result = _groq_json(ServiceClassification, SERVICE_PROMPT.format(enquiry=enquiry))
    return result.model_dump()


@tool
def check_missing_information(enquiry: str, details: dict) -> dict:
    """Identify important information still needed before a proposal or estimate."""
    result = _groq_json(MissingInformation, MISSING_PROMPT.format(details=details))
    return result.model_dump()


# ---------------------------------------------------------------------
# Python business logic - intentionally deterministic
# ---------------------------------------------------------------------
def _calculate_lead_score(
    enquiry: str,
    details: dict,
    service_types: list[str],
    missing_information: list[str] | None = None,
) -> dict:
    """Calculate a 0-100 lead score using fixed Python rules only."""
    text = enquiry.lower()
    points = 0
    breakdown: dict[str, int] = {}

    if details.get("requirement") or any(k in text for k in ["need", "want", "looking for", "help"]):
        breakdown["clear_business_problem"] = 20
        points += 20
    if details.get("industry") or service_types and service_types != ["Unknown / Other"]:
        breakdown["relevant_use_case"] = 20
        points += 20
    if details.get("requirement"):
        breakdown["clear_requirement"] = 20
        points += 20
    if details.get("timeline"):
        breakdown["timeline"] = 15
        points += 15
    if details.get("budget"):
        breakdown["budget"] = 15
        points += 15
    if any(term in text for term in ["crm", "salesforce", "hubspot", "zapier", "make.com", "api", "integration", "whatsapp"]):
        breakdown["tools_or_integrations"] = 10
        points += 10

    score = min(points, 100)
    quality = "Good Fit" if score >= 70 else "Medium Fit" if score >= 40 else "Low Fit"
    return ScoreResult(lead_score=score, lead_quality=quality, breakdown=breakdown).model_dump()


@tool
def calculate_lead_score(
    enquiry: str,
    details: dict,
    service_types: list[str],
    missing_information: list[str],
) -> dict:
    """Call the deterministic Python scoring logic. The LLM cannot invent the score."""
    return _calculate_lead_score(enquiry, details, service_types, missing_information)


@tool
def suggest_next_action(
    details: dict,
    service_types: list[str],
    missing_information: list[str],
    score: int,
    quality: str,
) -> dict:
    """Recommend the best next sales action from a fixed allowed list."""
    result = _groq_json(NextAction, NEXT_ACTION_PROMPT.format(
            details=details,
            services=service_types,
            missing_information=missing_information,
            score=score,
            quality=quality,
        ))
    return result.model_dump()


@tool
def create_mock_crm_note(
    details: dict,
    service_types: list[str],
    missing_information: list[str],
    score: int,
    quality: str,
    next_action: str,
) -> dict:
    """Create a concise CRM-style note from the qualified lead information."""
    result = _groq_json(CRMNote, CRM_PROMPT.format(
            details=details,
            services=service_types,
            missing_information=missing_information,
            score=score,
            quality=quality,
            next_action=next_action,
        ))
    return result.model_dump()


def human_approval_step(payload: dict, approve: bool) -> dict:
    """Save only explicitly approved CRM notes; rejected notes are discarded."""
    import json
    from pathlib import Path
    import config as cfg

    if not approve:
        return {"status": "rejected", "saved": False, "message": "CRM note rejected and not saved."}

    path = Path(cfg.APPROVED_CRM_NOTES_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        records = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    except json.JSONDecodeError:
        records = []
    records.append(payload)
    path.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"status": "approved", "saved": True, "message": "CRM note approved and saved."}
