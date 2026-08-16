from typing import List, Optional
from pydantic import BaseModel, Field


class LeadDetails(BaseModel):
    lead_name: Optional[str] = None
    company: Optional[str] = None
    industry: Optional[str] = None
    location: Optional[str] = None
    requirement: Optional[str] = None
    timeline: Optional[str] = None
    budget: Optional[str] = None

    tools_or_integrations: List[str] = Field(
        default_factory=list
    )

    lead_volume: Optional[str] = None
    number_of_users: Optional[str] = None
    decision_maker: Optional[str] = None

class ServiceClassification(BaseModel):
    service_categories: List[str] = Field(default_factory=list)
    explanation: str = ""

class MissingInformation(BaseModel):
    missing_information: List[str] = Field(default_factory=list)

class LeadScore(BaseModel):
    score: int
    quality: str
    breakdown: dict

class NextAction(BaseModel):
    recommended_next_action: str
    reason: str

class CRMNote(BaseModel):
    crm_note: str

class FinalLeadOutput(BaseModel):
    lead_name: Optional[str]
    company: Optional[str]
    industry: Optional[str]
    service_needed: str
    urgency: Optional[str]
    budget_available: Optional[str]
    missing_information: List[str]
    lead_score: int
    lead_quality: str
    recommended_next_action: str
    crm_note: str
