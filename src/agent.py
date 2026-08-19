"""Simple LangChain tool-calling agent for lead qualification."""
from __future__ import annotations

import logging
from typing import Callable, Optional

import config
from prompts import SYSTEM_PROMPT
from tools import (
    LeadDetails,
    calculate_lead_score,
    check_missing_information,
    classify_service_type,
    create_mock_crm_note,
    extract_lead_details,
    human_approval_step,
    suggest_next_action,
)
from utils import clean_text

logger = logging.getLogger(__name__)


def validate_enquiry(enquiry: Optional[str]) -> Optional[str]:
    text = clean_text(enquiry)
    if not text:
        return "empty_input"
    if len(text) < config.MIN_ENQUIRY_LENGTH:
        return "too_short"
    if sum(c.isalpha() for c in text) < 5:
        return "irrelevant_input"
    return None


def _fallback(enquiry: str, reason: str) -> dict:
    msg = {
        "empty_input": "No enquiry text was provided.",
        "too_short": "The enquiry is too short to extract meaningful information.",
        "irrelevant_input": "The input does not appear to be a business enquiry.",
    }.get(reason, "The enquiry could not be processed.")
    return {
        "lead_name": None,
        "company": None,
        "industry": None,
        "location": None,
        "requirement": None,
        "service_needed": "Unknown / Other",
        "urgency": None,
        "budget_available": None,
        "missing_information": ["A usable business enquiry"],
        "lead_score": 0,
        "lead_quality": "Low Fit",
        "recommended_next_action": "Ask for missing details",
        "crm_note": msg,
    }


def _build_agent():
    from langchain.agents import create_agent
    from langchain_groq import ChatGroq

    llm = ChatGroq(
        model=config.MODEL_NAME,
        temperature=config.TEMPERATURE,
        max_tokens=config.MAX_TOKENS,
        max_retries=config.LLM_MAX_RETRIES,
        reasoning_format="hidden",
        reasoning_effort="medium",
    )
    tools = [
        extract_lead_details,
        classify_service_type,
        check_missing_information,
        calculate_lead_score,
        suggest_next_action,
        create_mock_crm_note,
    ]
    return create_agent(
        model=llm,
        tools=tools,
        system_prompt=SYSTEM_PROMPT,
    )


def _content_to_text(content) -> str:
    if isinstance(content, str):
        return content
    return str(content)


def run_agent(enquiry: str, on_step: Callable | None = None) -> dict:
    """Run the simple LangChain agent and normalize its final response."""
    invalid = validate_enquiry(enquiry)
    if invalid:
        return _fallback(enquiry, invalid)

    agent = _build_agent()
    messages = [{"role": "user", "content": clean_text(enquiry)}]
    result = agent.invoke({"messages": messages})

    if on_step:
        on_step("agent_complete", {"message_count": len(result.get("messages", []))})

    final_text = _content_to_text(result["messages"][-1].content)

    # Normalize the final agent message through Groq native JSON Schema mode,
    # then validate it with Pydantic. This avoids the GPT-OSS function-calling
    # structured-output incompatibility in ChatGroq.
    from tools import FinalLeadOutput, _groq_json

    normalized = _groq_json(
        FinalLeadOutput,
        "Normalize this final agent result. Never invent missing facts. "
        "Preserve the Python-calculated score and quality exactly if present. "
        "Use null for unknown scalar values.\n\n" + final_text,
    )
    return normalized.model_dump()


def run_rule_based_pipeline(enquiry: str) -> dict:
    """Small deterministic fallback used by tests/offline demos."""
    invalid = validate_enquiry(enquiry)
    if invalid:
        return _fallback(enquiry, invalid)
    # No LLM fallback: produce safe defaults and score only from Python rules.
    details = {"lead_name": None, "company": None, "industry": None, "location": None, "requirement": clean_text(enquiry), "timeline": None, "budget": None}
    services = ["Unknown / Other"]
    missing = ["Budget", "Timeline", "Current tools/integrations", "Lead volume"]
    score = calculate_lead_score.invoke({
        "enquiry": enquiry,
        "details": details,
        "service_types": services,
        "missing_information": missing,
    })
    return {
        **details,
        "service_needed": services[0],
        "urgency": None,
        "budget_available": None,
        "missing_information": missing,
        "lead_score": score["lead_score"],
        "lead_quality": score["lead_quality"],
        "recommended_next_action": "Ask for missing details",
        "crm_note": "Lead captured. Additional qualification details are required.",
    }


def check_connectivity() -> dict:
    try:
        from langchain_groq import ChatGroq
        llm = ChatGroq(model=config.MODEL_NAME, temperature=0, max_tokens=32, max_retries=1, reasoning_format="hidden")
        response = llm.invoke("Reply with exactly: CONNECTED")
        return {"ok": True, "sample_reply": _content_to_text(response.content)}
    except Exception as exc:
        logger.exception("Connectivity test failed")
        return {"ok": False, "error": str(exc)}
