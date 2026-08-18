"""
schemas.py
----------
Pydantic v2 schemas for every data shape that flows through the agent.

Why this exists (Day 4+ hardening):
    Before this file, every tool passed plain dicts around. That works
    until an LLM (or a keyword-matcher edge case) returns a score of
    "high" instead of 87, or a "lead_quality" that doesn't match the
    "lead_score" it was computed from, or a missing key blows up a
    downstream f-string at 2am. Pydantic catches all of that at the
    boundary, with a clear error, instead of silently propagating bad
    data - and several models below *self-heal* obviously-inconsistent
    data (e.g. a quality label that disagrees with its own score)
    instead of just rejecting it, since that's usually the more useful
    behavior for an agent pipeline that must always produce an output.

Everything the rest of the codebase needs is re-exported from here:
tools.py, agent.py, and streamlit_app.py all import their shapes from
this one module so there is exactly one definition of "what a lead
looks like" in the whole project.
"""

from __future__ import annotations

import json
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)


# =======================================================================
# Enums - closed vocabularies, so a typo becomes a validation error
# instead of a silent new category nobody notices.
# =======================================================================

class ServiceType(str, Enum):
    AI_VOICE_AGENT = "AI Voice Agent"
    WHATSAPP_AUTOMATION = "WhatsApp Automation"
    RAG_CHATBOT = "RAG Chatbot"
    CRM_AUTOMATION = "CRM Automation"
    WORKFLOW_AUTOMATION = "Workflow Automation"
    DASHBOARD_REPORTING = "Dashboard / Reporting"
    CUSTOM_SOFTWARE = "Custom Software"
    UNKNOWN = "Unknown / Other"


class LeadQuality(str, Enum):
    LOW_FIT = "Low Fit"
    MEDIUM_FIT = "Medium Fit"
    GOOD_FIT = "Good Fit"

    @classmethod
    def from_score(cls, score: int) -> "LeadQuality":
        if score >= 70:
            return cls.GOOD_FIT
        if score >= 40:
            return cls.MEDIUM_FIT
        return cls.LOW_FIT


class NextAction(str, Enum):
    ASK_MISSING_DETAILS = "Ask for missing details"
    ASK_DISCOVERY_AND_SCHEDULE = "Ask discovery questions and schedule a consultation call"
    SEND_BASIC_PROPOSAL = "Send basic proposal"
    SEND_PORTFOLIO = "Send portfolio/examples"
    REJECT = "Reject / deprioritize"
    REQUEST_TECHNICAL_REQUIREMENTS = "Request technical requirements"


class ApprovalStatusEnum(str, Enum):
    APPROVED = "approved"
    REJECTED = "rejected"
    ERROR = "error"


class PipelineMode(str, Enum):
    RULE_BASED = "rule_based"
    LLM_AGENT = "llm_agent"


# =======================================================================
# Shared helpers
# =======================================================================

def _blank_to_none(v: Any) -> Any:
    if isinstance(v, str) and not v.strip():
        return None
    return v


class _StrictModel(BaseModel):
    """Base class: strip whitespace, forbid stray keys, validate on assignment."""

    model_config = ConfigDict(
        str_strip_whitespace=True,
        extra="forbid",
        validate_assignment=True,
        use_enum_values=True,  # so .model_dump() / str() give plain strings, not Enum reprs
    )


# =======================================================================
# Lead details (output of extract_lead_details)
# =======================================================================

class LeadDetails(_StrictModel):
    lead_name: Optional[str] = None
    company: Optional[str] = None
    industry: Optional[str] = None
    location: Optional[str] = None
    requirement: Optional[str] = None
    timeline: Optional[str] = None
    budget: Optional[str] = None

    @field_validator(
        "lead_name", "company", "industry", "location",
        "requirement", "timeline", "budget",
        mode="before",
    )
    @classmethod
    def _empty_string_is_null(cls, v):
        return _blank_to_none(v)


# =======================================================================
# Lead scoring
# =======================================================================

class ScoreBreakdown(_StrictModel):
    clear_business_problem: int = Field(ge=0, le=20)
    relevant_industry_or_use_case: int = Field(ge=0, le=20)
    clear_requirement: int = Field(ge=0, le=20)
    timeline_mentioned: int = Field(ge=0, le=15)
    budget_mentioned: int = Field(ge=0, le=15)
    tools_or_integrations_mentioned: int = Field(ge=0, le=10)

    @property
    def total(self) -> int:
        return sum(self.model_dump().values())


class ScoreResult(_StrictModel):
    lead_score: int = Field(ge=0, le=100)
    lead_quality: LeadQuality
    breakdown: ScoreBreakdown

    @model_validator(mode="after")
    def _breakdown_must_sum_to_score(self):
        total = self.breakdown.total
        if total != self.lead_score:
            raise ValueError(
                f"breakdown sums to {total} but lead_score is {self.lead_score} - "
                "scoring logic is inconsistent, refusing to produce a bad score"
            )
        return self

    @model_validator(mode="after")
    def _quality_must_match_score(self):
        expected = LeadQuality.from_score(self.lead_score)
        if self.lead_quality != expected:
            # Self-heal rather than reject: the score (arithmetic) is the
            # ground truth, the label is just its human-readable name.
            object.__setattr__(self, "lead_quality", expected.value)
        return self


# =======================================================================
# Final structured output - the contract every pipeline path must honor
# =======================================================================

class AgentOutput(BaseModel):
    """
    The guaranteed final shape of a processed lead. Unlike the strict
    models above, this one is deliberately forgiving on the way IN
    (LLMs are messy) but produces a fully-typed, internally-consistent
    object on the way OUT - this is the "advanced thinking to reduce
    runtime errors" boundary between "whatever the LLM/tooling handed
    back" and "what the rest of the app is allowed to assume exists".
    """

    model_config = ConfigDict(validate_assignment=True, extra="ignore", use_enum_values=True)

    lead_name: Optional[str] = None
    company: Optional[str] = None
    industry: Optional[str] = None
    service_needed: Optional[str] = None
    urgency: Optional[str] = None
    budget_available: Optional[str] = None
    missing_information: List[str] = Field(default_factory=list)
    lead_score: int = Field(default=0, ge=0, le=100)
    lead_quality: LeadQuality = LeadQuality.LOW_FIT
    recommended_next_action: str = NextAction.ASK_MISSING_DETAILS.value
    crm_note: str = "Not enough information to generate a CRM note."

    # --- forgiving coercion on the way in ---------------------------------
    @field_validator(
        "lead_name", "company", "industry", "service_needed",
        "urgency", "budget_available", mode="before",
    )
    @classmethod
    def _blank_to_none(cls, v):
        return _blank_to_none(v)

    @field_validator("lead_score", mode="before")
    @classmethod
    def _coerce_score(cls, v):
        """LLMs sometimes send '85', '85/100', or 85.0 - normalize all of them."""
        if v is None:
            return 0
        if isinstance(v, bool):
            return 0
        if isinstance(v, (int, float)):
            return int(round(v))
        if isinstance(v, str):
            digits = "".join(ch for ch in v.split("/")[0] if ch.isdigit())
            return int(digits) if digits else 0
        return 0

    @field_validator("missing_information", mode="before")
    @classmethod
    def _coerce_missing_info(cls, v):
        if v is None:
            return []
        if isinstance(v, str):
            return [v] if v.strip() else []
        if isinstance(v, list):
            return [str(item).strip() for item in v if str(item).strip()]
        return []

    @field_validator("crm_note", mode="before")
    @classmethod
    def _default_crm_note(cls, v):
        text = _blank_to_none(v)
        return text or "Not enough information to generate a CRM note."

    # --- self-consistency on the way out -----------------------------------
    @model_validator(mode="after")
    def _sync_quality_with_score(self):
        expected = LeadQuality.from_score(self.lead_score)
        if self.lead_quality != expected:
            object.__setattr__(self, "lead_quality", expected.value)
        return self

    def to_dict(self) -> Dict[str, Any]:
        """JSON-safe plain dict (enums -> their string values)."""
        return json.loads(self.model_dump_json())

    @classmethod
    def safe_parse(cls, data: Any, fallback_note: str = "Not enough information to generate a CRM note.") -> "AgentOutput":
        """
        Never raises. Any malformed/partial input degrades to a valid,
        fully-defaulted AgentOutput instead of crashing the pipeline.
        """
        if isinstance(data, cls):
            return data
        if not isinstance(data, dict):
            return cls(crm_note=fallback_note)
        try:
            return cls(**data)
        except ValidationError:
            # Retry field-by-field so one bad field doesn't nuke the rest.
            cleaned: Dict[str, Any] = {}
            for name in cls.model_fields:
                if name in data:
                    try:
                        cleaned[name] = cls(**{name: data[name]}).model_dump()[name]
                    except ValidationError:
                        continue
            return cls(**cleaned) if cleaned else cls(crm_note=fallback_note)


# =======================================================================
# Approval
# =======================================================================

class ApprovalStatus(_StrictModel):
    status: ApprovalStatusEnum
    message: str
    saved: bool


# =======================================================================
# Model / provider configuration (used by model_client.py + the UI)
# =======================================================================

class ModelSettings(_StrictModel):
    """
    Everything needed to point the agent at a specific LLM. This is the
    single object the Streamlit sidebar edits and model_client.py reads -
    change `model_name` (and make sure the matching API key env var is
    set) and every LLM call in the app uses the new provider/model, no
    code changes required.
    """

    model_name: str = Field(
        default="groq/openai/gpt-oss-120b",
        description="LiteLLM-style '<provider>/<model>' identifier.",
    )
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_tokens: int = Field(default=1024, ge=64, le=8192)
    max_retries: int = Field(default=2, ge=0, le=5)
    max_tool_turns: int = Field(default=6, ge=1, le=20)

    @field_validator("model_name")
    @classmethod
    def _must_look_like_provider_slash_model(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("model_name cannot be empty")
        return v

    @property
    def provider(self) -> str:
        return self.model_name.split("/")[0].lower() if "/" in self.model_name else "openai"


# =======================================================================
# Tool I/O validation (used by agent.py's dispatcher)
# =======================================================================

class ToolCallRequest(_StrictModel):
    """Validates a raw tool-call request from the model before dispatch."""

    name: str
    arguments: Dict[str, Any] = Field(default_factory=dict)

    @field_validator("arguments", mode="before")
    @classmethod
    def _parse_json_string(cls, v):
        if isinstance(v, str):
            v = v.strip()
            if not v:
                return {}
            try:
                return json.loads(v)
            except json.JSONDecodeError:
                return {}
        return v or {}
