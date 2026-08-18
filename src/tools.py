"""
tools.py
--------
The individual tools/functions the agent can call. These are built and
tested as plain Python first (Day 2), with no LLM involved, so their
behavior is predictable and explainable. The agent (src/agent.py) later
exposes some of these as "tools" the LLM can call, and uses the LLM
only for the parts that genuinely need language understanding
(reading the raw enquiry, extracting details, and writing the CRM note).

calculate_lead_score() in particular must NEVER use the LLM - it is a
scoring function that always has to behave the same way for the same
input (Section 6 of the plan).
"""

import re
from typing import Dict, List

from config import SCORE_WEIGHTS, SCORE_RANGES, APPROVED_CRM_NOTES_PATH
from utils import clean_text, null_if_empty, append_json_list
from schemas import ApprovalStatus, ApprovalStatusEnum, LeadDetails, ScoreBreakdown, ScoreResult


# =======================================================================
# 1. extract_lead_details
# =======================================================================

INDUSTRY_KEYWORDS = {
    "Real Estate": ["real estate", "property", "realtor", "buyer leads", "landlord", "tenant"],
    "Home Services": ["home services", "plumb", "hvac", "electric", "cleaning service", "contractor", "renovation"],
    "SaaS / Product": ["saas", "software product", "our platform", "our app", "our software", "subscription product"],
    "E-commerce": ["e-commerce", "ecommerce", "online store", "shopify", "online shop", "d2c"],
    "Healthcare": ["clinic", "hospital", "healthcare", "dental", "patients", "medical practice"],
    "Education": ["school", "university", "students", "e-learning", "academy", "tutoring"],
    "Hospitality": ["hotel", "restaurant", "resort", "hospitality", "bookings", "reservations"],
    "Finance": ["bank", "fintech", "insurance", "loan", "finance company", "accounting firm"],
    "Legal": ["law firm", "legal", "attorney", "lawyer"],
    "Logistics": ["logistics", "delivery", "fleet", "shipping", "warehouse"],
    "Manufacturing": ["manufacturing", "factory", "production line", "manufacturer"],
}

LOCATION_PATTERN = re.compile(
    r"\b(?:in|based in|located in)\s+([A-Z][a-zA-Z]+(?:\s[A-Z][a-zA-Z]+)*)"
)

# A short list of common city/country names to catch "we run ... in Dubai."
KNOWN_LOCATIONS = [
    "Dubai", "Abu Dhabi", "Sharjah", "UAE", "Saudi Arabia", "Riyadh", "Jeddah",
    "Doha", "Qatar", "Kuwait", "Bahrain", "Oman", "Karachi", "Lahore", "Islamabad",
    "Pakistan", "India", "Mumbai", "Delhi", "Bangalore", "USA", "United States",
    "New York", "London", "UK", "United Kingdom", "Canada", "Toronto", "Australia",
    "Sydney", "Singapore", "Egypt", "Cairo",
]

TIMELINE_PATTERNS = [
    (re.compile(r"\bwithin the next month\b", re.I), "Within next month"),
    (re.compile(r"\bnext week\b", re.I), "Within next week"),
    (re.compile(r"\basap\b|\bimmediately\b|\bright away\b|\burgent(ly)?\b", re.I), "ASAP / Urgent"),
    (re.compile(r"\bthis (week|month|quarter)\b", re.I), None),  # captured via group below
    (re.compile(r"\bnext (week|month|quarter|year)\b", re.I), None),
    (re.compile(r"\bwithin (\d+)\s*(day|week|month)s?\b", re.I), None),
    (re.compile(r"\bin (\d+)\s*(day|week|month)s?\b", re.I), None),
]

BUDGET_PATTERN = re.compile(
    r"(?:\$|£|€)\s?\d[\d,]*(?:\.\d+)?(?:\s?(?:k|K|per month|/month|/mo))?"
    r"|(?<![A-Za-z])(?:USD|AED|PKR|INR|Rs\.?)\s?\d[\d,]*(?:\.\d+)?"
    r"|\bbudget of\s+[\d,]+"
    r"|\b\d[\d,]*\s?(?:usd|aed|dollars)\b",
    re.I,
)

NAME_PATTERN = re.compile(r"\bmy name is ([A-Z][a-zA-Z]+(?:\s[A-Z][a-zA-Z]+)?)")
COMPANY_PATTERN = re.compile(
    r"\b(?:at|from|with)\s+([A-Z][a-zA-Z0-9&]+(?:\s[A-Z][a-zA-Z0-9&]+){0,2}\s+"
    r"(?:Inc|LLC|Ltd|Company|Co\.|Group|Agency|Studio))\b"
)


def extract_lead_details(enquiry: str) -> Dict:
    """
    Pull the basic facts out of a raw lead enquiry using keyword and
    pattern matching. Any value that isn't clearly present in the text
    is returned as None - this function never invents information.

    Returns:
        {
          "lead_name": str | None,
          "company": str | None,
          "industry": str | None,
          "location": str | None,
          "requirement": str | None,
          "timeline": str | None,
          "budget": str | None,
        }
    """
    text = clean_text(enquiry)
    if not text:
        return LeadDetails().model_dump()

    lower = text.lower()

    # --- name ---
    name_match = NAME_PATTERN.search(text)
    lead_name = name_match.group(1) if name_match else None

    # --- company ---
    company_match = COMPANY_PATTERN.search(text)
    company = company_match.group(1) if company_match else None

    # --- industry ---
    industry = None
    for label, keywords in INDUSTRY_KEYWORDS.items():
        if any(kw in lower for kw in keywords):
            industry = label
            break

    # --- location ---
    location = None
    for place in KNOWN_LOCATIONS:
        if place.lower() in lower:
            location = place
            break
    if not location:
        loc_match = LOCATION_PATTERN.search(text)
        if loc_match:
            location = loc_match.group(1)

    # --- timeline ---
    timeline = None
    for pattern, label in TIMELINE_PATTERNS:
        match = pattern.search(text)
        if match:
            timeline = label if label else match.group(0).strip().capitalize()
            break

    # --- budget ---
    budget_match = BUDGET_PATTERN.search(text)
    budget = budget_match.group(0).strip() if budget_match else None

    # --- requirement (the raw "what they want" sentence(s)) ---
    # Use the whole enquiry as the requirement signal; classify_service_type
    # turns this into structured categories separately.
    requirement = text if len(text) > 0 else None

    # Validated through the LeadDetails pydantic schema so downstream
    # code (agent.py, the Streamlit UI) can always rely on this exact
    # shape - a typo'd key or an unexpected type fails loudly right here
    # instead of causing a confusing error three functions later.
    details = LeadDetails(
        lead_name=null_if_empty(lead_name),
        company=null_if_empty(company),
        industry=null_if_empty(industry),
        location=null_if_empty(location),
        requirement=null_if_empty(requirement),
        timeline=null_if_empty(timeline),
        budget=null_if_empty(budget),
    )
    return details.model_dump()


# =======================================================================
# 2. classify_service_type
# =======================================================================

SERVICE_TYPE_KEYWORDS = {
    "AI Voice Agent": ["voice agent", "phone calls", "call center", "ivr", "voice bot", "answer calls"],
    "WhatsApp Automation": ["whatsapp"],
    "RAG Chatbot": ["chatbot", "chat bot", "rag", "knowledge base bot", "faq bot", "website chat"],
    "CRM Automation": ["crm", "lead management", "pipeline automation", "hubspot", "salesforce"],
    "Workflow Automation": ["automation", "automate", "workflow", "zapier", "integrate our systems"],
    "Dashboard / Reporting": ["dashboard", "reporting", "analytics", "insights", "reports"],
    "Custom Software": ["custom software", "custom app", "custom system", "build us a platform", "custom development"],
}

# Extra phrase-level cues that strongly imply a category even without the
# exact keyword (keeps the example in the plan working: "reply quickly,
# qualify leads, and book appointments" -> lead response + qualification).
PHRASE_CUES = {
    "WhatsApp Automation": ["respond late on whatsapp", "reply quickly"],
    "CRM Automation": ["qualify leads", "book appointments", "lead qualification"],
}


def classify_service_type(enquiry: str) -> List[str]:
    """
    Identify which service category (or categories) the enquiry is
    asking about, based on keyword matching.

    Returns a list of category labels, e.g. ["WhatsApp Automation",
    "CRM Automation"], or ["Unknown / Other"] if nothing matches.
    """
    text = clean_text(enquiry).lower()
    if not text:
        return ["Unknown / Other"]

    matched = []
    for label, keywords in SERVICE_TYPE_KEYWORDS.items():
        if any(kw in text for kw in keywords):
            matched.append(label)

    for label, phrases in PHRASE_CUES.items():
        if label not in matched and any(p in text for p in phrases):
            matched.append(label)

    if not matched:
        return ["Unknown / Other"]

    # Keep a stable, readable order.
    order = list(SERVICE_TYPE_KEYWORDS.keys())
    matched.sort(key=lambda x: order.index(x) if x in order else 99)
    return matched


# =======================================================================
# 3. check_missing_information
# =======================================================================

def check_missing_information(details: Dict) -> List[str]:
    """
    Look at the extracted lead details and figure out what's still
    needed before a proper proposal or estimate could be sent.

    `details` is the dict returned by extract_lead_details().
    """
    missing = []

    if not details.get("lead_name"):
        missing.append("Lead name")
    if not details.get("company"):
        missing.append("Company name")
    if not details.get("budget"):
        missing.append("Budget range")
    if not details.get("timeline"):
        missing.append("Timeline / urgency")

    # These two are never extractable from a first-touch enquiry with our
    # simple tools, so we flag them as standard discovery questions -
    # unless the enquiry text already happens to mention them.
    requirement_text = (details.get("requirement") or "").lower()

    if not any(term in requirement_text for term in ["crm", "tool we use", "we currently use", "our current system"]):
        missing.append("Current CRM or communication tools")

    if not any(term in requirement_text for term in ["leads per", "per month", "per week", "volume of leads", "leads a month"]):
        missing.append("Expected lead volume")

    if not any(term in requirement_text for term in ["users", "team of", "employees", "seats"]):
        missing.append("Number of users / team size")

    if not any(term in requirement_text for term in ["decision", "i am the owner", "founder", "ceo", "manager"]):
        missing.append("Decision-maker confirmation")

    return missing


# =======================================================================
# 4. calculate_lead_score
# =======================================================================

def calculate_lead_score(enquiry: str, details: Dict, service_types: List[str]) -> Dict:
    """
    Score the lead from 0-100 using plain Python logic (no LLM).

    Scoring factors (see Section 6 of the plan):
        Clear business problem            20
        Relevant industry or use case      20
        Clear requirement                  20
        Timeline mentioned                 15
        Budget mentioned                   15
        Tools or integrations mentioned    10

    Returns:
        {"lead_score": int, "lead_quality": str, "breakdown": {...}}
    """
    text = clean_text(enquiry).lower()
    breakdown = {}

    # Clear business problem: look for problem-indicating language.
    problem_terms = ["missing", "losing", "late", "slow", "struggling", "problem",
                      "issue", "can't keep up", "overwhelmed", "no system", "manually"]
    has_problem = any(term in text for term in problem_terms)
    breakdown["clear_business_problem"] = SCORE_WEIGHTS["clear_business_problem"] if has_problem else 0

    # Relevant industry or use case: did we manage to identify an industry?
    has_industry = bool(details.get("industry"))
    breakdown["relevant_industry_or_use_case"] = (
        SCORE_WEIGHTS["relevant_industry_or_use_case"] if has_industry else 0
    )

    # Clear requirement: did classification find a real service type
    # (i.e. not "Unknown / Other")?
    has_requirement = bool(service_types) and service_types != ["Unknown / Other"]
    breakdown["clear_requirement"] = SCORE_WEIGHTS["clear_requirement"] if has_requirement else 0

    # Timeline mentioned.
    has_timeline = bool(details.get("timeline"))
    breakdown["timeline_mentioned"] = SCORE_WEIGHTS["timeline_mentioned"] if has_timeline else 0

    # Budget mentioned.
    has_budget = bool(details.get("budget"))
    breakdown["budget_mentioned"] = SCORE_WEIGHTS["budget_mentioned"] if has_budget else 0

    # Tools or integrations mentioned.
    tool_terms = ["whatsapp", "crm", "hubspot", "salesforce", "zapier", "shopify",
                  "instagram", "facebook", "api", "our system", "our software"]
    has_tools = any(term in text for term in tool_terms)
    breakdown["tools_or_integrations_mentioned"] = (
        SCORE_WEIGHTS["tools_or_integrations_mentioned"] if has_tools else 0
    )

    score = sum(breakdown.values())
    score = max(0, min(100, score))

    quality = "Low Fit"
    for low, high, label in SCORE_RANGES:
        if low <= score <= high:
            quality = label
            break

    # ScoreResult's validators independently re-check that the breakdown
    # actually sums to `score` and that `quality` matches `score` - this
    # is a deliberate belt-and-suspenders check on the one function in
    # the whole app that must never be wrong (see module docstring).
    result = ScoreResult(
        lead_score=score,
        lead_quality=quality,
        breakdown=ScoreBreakdown(**breakdown),
    )
    return result.model_dump()


# =======================================================================
# 5. suggest_next_action
# =======================================================================

def suggest_next_action(lead_score: int, missing_information: List[str], service_types: List[str]) -> str:
    """
    Recommend the best next step given the score, what's missing, and
    what was requested.
    """
    if service_types == ["Unknown / Other"]:
        return "Request technical requirements"

    if lead_score < 40:
        return "Reject / deprioritize"

    if lead_score >= 70:
        if len(missing_information) <= 2:
            return "Send basic proposal"
        return "Ask discovery questions and schedule a consultation call"

    # Medium fit (40-69)
    if len(missing_information) >= 3:
        return "Ask for missing details"

    return "Send portfolio/examples"


# =======================================================================
# 6. create_mock_crm_note
# =======================================================================

def create_mock_crm_note(
    details: Dict,
    service_types: List[str],
    missing_information: List[str],
    next_action: str,
) -> str:
    """
    Create a short CRM-style summary note: lead summary, business
    problem, possible solution, missing information, and recommended
    next step. This is a template-based (non-LLM) version used by the
    tools/tests; agent.py may ask the LLM to write a more natural
    version of this same note.
    """
    industry = details.get("industry") or "Unspecified industry"
    services = ", ".join(service_types) if service_types else "Unspecified services"

    summary = f"Potential {industry.lower()} lead interested in {services.lower()}."

    if missing_information:
        missing_part = "Missing " + ", ".join(m.lower() for m in missing_information[:3])
        if len(missing_information) > 3:
            missing_part += ", and other details"
        missing_part += "."
    else:
        missing_part = "No major information gaps detected."

    next_part = f"Recommended next step: {next_action.lower()}."

    return f"{summary} {missing_part} {next_part}"


# =======================================================================
# 7. human_approval_step
# =======================================================================

def human_approval_step(crm_note_payload: Dict, approve: bool) -> Dict:
    """
    Gate a CRM note behind a human approval decision.

    If `approve` is True, the payload is appended to
    outputs/approved_crm_notes.json and saved to disk. If False,
    nothing is written.

    Returns a small status dict so callers (main.py / agent.py) know
    what happened.
    """
    if not isinstance(crm_note_payload, dict):
        status = ApprovalStatus(
            status=ApprovalStatusEnum.ERROR,
            message="crm_note_payload must be a dict",
            saved=False,
        )
        return status.model_dump()

    if approve:
        append_json_list(APPROVED_CRM_NOTES_PATH, crm_note_payload)
        status = ApprovalStatus(status=ApprovalStatusEnum.APPROVED, message="CRM note saved.", saved=True)
    else:
        status = ApprovalStatus(status=ApprovalStatusEnum.REJECTED, message="CRM note was not saved.", saved=False)

    return status.model_dump()
