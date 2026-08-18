"""
agent.py
--------
Wires the tools together into a full lead-qualification pipeline.

Two ways this module can run:

1. run_rule_based_pipeline(enquiry)
   Pure Python, no LLM. This is the safe, deterministic path: same
   input always gives the same output. Used automatically whenever
   there is no API key, the LLM call fails, or the LLM returns
   something that can't be parsed. Also what the tests exercise.

2. run_agent(enquiry, settings=None)
   The "real" tool-calling agent. Sends the enquiry to whichever model
   is configured (see model_client.py / schemas.ModelSettings - any
   LiteLLM-supported provider, e.g. Groq's openai/gpt-oss-120b by
   default) using OpenAI-style function calling, lets the model decide
   when to call the tools from tools.py, feeds the results back, and
   asks the model to write the final CRM note and explain the next
   step in natural language. Lead scoring itself is still always done
   by calculate_lead_score() in plain Python - the model is never
   allowed to make up a score.

Both paths converge on the same validated shape (schemas.AgentOutput)
and both go through human_approval_step() before anything is saved.

Workflow (Section 8 of the plan):
  Lead enquiry received
  -> Details extracted
  -> Service classified
  -> Missing information checked
  -> Lead score calculated
  -> Next action suggested
  -> CRM note generated
  -> Human approval requested
  -> Approved note saved locally
"""

import json
import logging
from typing import Callable, Dict, Optional

import config
import tools
import prompts
import model_client
from model_client import ModelCallError
from schemas import AgentOutput, ModelSettings, ToolCallRequest
from utils import clean_text

logger = logging.getLogger("lead_agent")
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


# =======================================================================
# Input validation (Day 4 error handling)
# =======================================================================

def validate_enquiry(enquiry: Optional[str]) -> Optional[str]:
    """
    Check the raw input before doing any real work.

    Returns None if the enquiry is usable, or an error-reason string
    ("empty_input", "too_short", "irrelevant_input") if not.
    """
    if enquiry is None:
        return "empty_input"

    text = clean_text(enquiry)

    if not text:
        return "empty_input"

    if len(text) < config.MIN_ENQUIRY_LENGTH:
        return "too_short"

    # Very rough irrelevance check: no letters at all, or looks like
    # random keyboard mashing / pure numbers / a single repeated char.
    letters = sum(c.isalpha() for c in text)
    if letters < 5:
        return "irrelevant_input"

    return None


def _blank_output(reason: str, enquiry: str) -> Dict:
    """Build a safe, fully-keyed output for inputs we refuse to process."""
    messages = {
        "empty_input": "No enquiry text was provided.",
        "too_short": "The enquiry is too short to extract meaningful information.",
        "irrelevant_input": "The input does not appear to be a business enquiry.",
    }
    output = AgentOutput(
        missing_information=["Everything - enquiry could not be processed"],
        lead_score=0,
        recommended_next_action="Ask for missing details",
        crm_note=messages.get(reason, "Enquiry could not be processed."),
    )
    return output.to_dict()


# =======================================================================
# Rule-based pipeline (no LLM, always available)
# =======================================================================

def run_rule_based_pipeline(enquiry: str) -> Dict:
    """
    Run the full workflow using only the deterministic tools in
    tools.py. This never raises for a well-formed string input - any
    internal tool failure is caught and degrades gracefully.
    """
    invalid_reason = validate_enquiry(enquiry)
    if invalid_reason:
        return _blank_output(invalid_reason, enquiry or "")

    text = clean_text(enquiry)

    try:
        details = tools.extract_lead_details(text)
    except Exception as exc:  # tool failure handling
        logger.warning("extract_lead_details failed: %s", exc)
        details = {"lead_name": None, "company": None, "industry": None,
                   "location": None, "requirement": text, "timeline": None, "budget": None}

    try:
        service_types = tools.classify_service_type(text)
    except Exception as exc:
        logger.warning("classify_service_type failed: %s", exc)
        service_types = ["Unknown / Other"]

    try:
        missing_information = tools.check_missing_information(details)
    except Exception as exc:
        logger.warning("check_missing_information failed: %s", exc)
        missing_information = ["Budget range", "Timeline / urgency"]

    try:
        score_result = tools.calculate_lead_score(text, details, service_types)
    except Exception as exc:
        logger.warning("calculate_lead_score failed: %s", exc)
        score_result = {"lead_score": 0, "lead_quality": "Low Fit", "breakdown": {}}

    try:
        next_action = tools.suggest_next_action(
            score_result["lead_score"], missing_information, service_types
        )
    except Exception as exc:
        logger.warning("suggest_next_action failed: %s", exc)
        next_action = "Ask for missing details"

    try:
        crm_note = tools.create_mock_crm_note(details, service_types, missing_information, next_action)
    except Exception as exc:
        logger.warning("create_mock_crm_note failed: %s", exc)
        crm_note = "Unable to generate CRM note automatically."

    output = AgentOutput(
        lead_name=details.get("lead_name"),
        company=details.get("company"),
        industry=details.get("industry"),
        service_needed=", ".join(service_types) if service_types else None,
        urgency=details.get("timeline"),
        budget_available=details.get("budget"),
        missing_information=missing_information,
        lead_score=score_result["lead_score"],
        lead_quality=score_result["lead_quality"],
        recommended_next_action=next_action,
        crm_note=crm_note,
    )
    return output.to_dict()


# =======================================================================
# LLM-connected agent - real tool calling via LiteLLM (provider-agnostic)
# =======================================================================

# OpenAI-style function-calling schema - this exact shape works unchanged
# across every provider LiteLLM supports (Groq, OpenAI, Anthropic, ...).
TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "extract_lead_details",
            "description": "Extract lead name, company, industry, location, requirement, timeline and budget from a raw enquiry.",
            "parameters": {
                "type": "object",
                "properties": {"enquiry": {"type": "string"}},
                "required": ["enquiry"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "classify_service_type",
            "description": "Classify which AI/automation service category (or categories) an enquiry is asking about.",
            "parameters": {
                "type": "object",
                "properties": {"enquiry": {"type": "string"}},
                "required": ["enquiry"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_missing_information",
            "description": "Given extracted lead details, list which fields are still missing before a proposal can be prepared.",
            "parameters": {
                "type": "object",
                "properties": {"details": {"type": "object"}},
                "required": ["details"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate_lead_score",
            "description": "Score a lead from 0-100 using fixed Python scoring logic. This is the ONLY source of truth for lead_score - never estimate a score yourself.",
            "parameters": {
                "type": "object",
                "properties": {
                    "enquiry": {"type": "string"},
                    "details": {"type": "object"},
                    "service_types": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["enquiry", "details", "service_types"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "suggest_next_action",
            "description": "Recommend the best next action for a lead given its score and missing information.",
            "parameters": {
                "type": "object",
                "properties": {
                    "lead_score": {"type": "integer"},
                    "missing_information": {"type": "array", "items": {"type": "string"}},
                    "service_types": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["lead_score", "missing_information", "service_types"],
            },
        },
    },
]


def _dispatch_tool(name: str, raw_arguments) -> Dict:
    """Validate + execute one of the tool schemas above, catching all failures."""
    try:
        call = ToolCallRequest(name=name, arguments=raw_arguments or {})
    except Exception as exc:
        logger.warning("Malformed tool call for '%s': %s", name, exc)
        return {"error": f"malformed arguments for {name}: {exc}"}

    tool_input = call.arguments
    try:
        if name == "extract_lead_details":
            return tools.extract_lead_details(tool_input.get("enquiry", ""))
        if name == "classify_service_type":
            return {"service_types": tools.classify_service_type(tool_input.get("enquiry", ""))}
        if name == "check_missing_information":
            return {"missing_information": tools.check_missing_information(tool_input.get("details", {}))}
        if name == "calculate_lead_score":
            return tools.calculate_lead_score(
                tool_input.get("enquiry", ""),
                tool_input.get("details", {}),
                tool_input.get("service_types", []),
            )
        if name == "suggest_next_action":
            return {
                "recommended_next_action": tools.suggest_next_action(
                    tool_input.get("lead_score", 0),
                    tool_input.get("missing_information", []),
                    tool_input.get("service_types", []),
                )
            }
        return {"error": f"Unknown tool: {name}"}
    except Exception as exc:  # tool failure handling
        logger.warning("Tool '%s' failed: %s", name, exc)
        return {"error": str(exc)}


def run_agent(
    enquiry: str,
    settings: Optional[ModelSettings] = None,
    on_step: Optional[Callable[[str, Dict], None]] = None,
) -> Dict:
    """
    Run the lead through the real tool-calling loop against whichever
    model `settings` points to (default: config.MODEL_NAME).

    `on_step`, if given, is called as on_step(event_name, payload) after
    each tool call / model turn - used by the Streamlit UI to render a
    live progress trace. Purely observational; never affects the result.

    Falls back to run_rule_based_pipeline() whenever:
      - no API key is configured for the selected provider
      - the litellm package isn't installed
      - the API call fails after retries (network/auth/rate-limit/etc)
      - the model's final response isn't valid JSON with the required keys
    """
    invalid_reason = validate_enquiry(enquiry)
    if invalid_reason:
        return _blank_output(invalid_reason, enquiry or "")

    settings = settings or model_client.default_settings()

    if not config.has_api_key(settings.model_name):
        logger.info(
            "No API key configured for provider '%s' - using rule-based pipeline.",
            config.provider_for_model(settings.model_name),
        )
        return run_rule_based_pipeline(enquiry)

    text = clean_text(enquiry)

    def _emit(event: str, payload: Dict):
        if on_step:
            try:
                on_step(event, payload)
            except Exception:  # never let a UI callback break the pipeline
                pass

    try:
        messages = [{
            "role": "user",
            "content": (
                f"Lead enquiry:\n\"\"\"{text}\"\"\"\n\n"
                "Use the available tools to extract details, classify the service, "
                "check missing information, calculate the lead score, and suggest the "
                "next action. Then respond with ONLY the final JSON object described "
                "in your instructions - no extra commentary."
            ),
        }]

        final_text = None
        for turn in range(settings.max_tool_turns):
            response = model_client.call_model(
                messages=messages,
                system=prompts.AGENT_SYSTEM_PROMPT,
                tools=TOOL_SCHEMAS,
                settings=settings,
            )

            tool_calls = model_client.extract_tool_calls(response)
            if not tool_calls:
                final_text = model_client.extract_text(response)
                break

            _emit("model_turn", {"turn": turn + 1, "tool_calls": [tc["name"] for tc in tool_calls]})

            messages.append(model_client.assistant_message_with_tool_calls(response))
            for tc in tool_calls:
                result = _dispatch_tool(tc["name"], tc["arguments"])
                _emit("tool_result", {"tool": tc["name"], "input": tc["arguments"], "output": result})
                messages.append(model_client.tool_result_message(tc["id"], result))

        if not final_text:
            logger.warning("Agent loop ended without a final text response - falling back.")
            return run_rule_based_pipeline(enquiry)

        parsed = _parse_json_response(final_text)
        if parsed is None:
            logger.warning("Could not parse LLM final response as JSON - falling back.")
            return run_rule_based_pipeline(enquiry)

        # AgentOutput.safe_parse never raises: malformed/partial fields
        # from the model degrade to safe defaults instead of crashing,
        # and lead_quality is recomputed from lead_score regardless of
        # what the model said, so the two can never disagree.
        output = AgentOutput.safe_parse(parsed)
        _emit("final_output", output.to_dict())
        return output.to_dict()

    except ModelCallError as exc:
        logger.warning("LLM API call failed (%s) - falling back to rule-based pipeline.", exc)
        return run_rule_based_pipeline(enquiry)
    except Exception as exc:  # covers anything else unexpected in the loop
        logger.warning("Agent loop raised an unexpected error (%s) - falling back.", exc)
        return run_rule_based_pipeline(enquiry)


def _parse_json_response(text: str) -> Optional[Dict]:
    """Best-effort extraction of a JSON object from the model's final text."""
    text = (text or "").strip()
    # Strip markdown code fences if present.
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
        text = text.strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Last resort: grab the first {...} block in the text.
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            return json.loads(text[start:end + 1])
        except json.JSONDecodeError:
            return None
    return None


# =======================================================================
# Human approval wrapper
# =======================================================================

def request_human_approval(structured_output: Dict, decision_fn: Callable[[Dict], bool]) -> Dict:
    """
    Ask a human to approve the structured output before it's saved.

    `decision_fn` takes the structured output and returns True/False -
    in main.py this is backed by an input() prompt; in tests/evaluation
    or the Streamlit UI it can be a simple lambda/button handler.
    """
    approve = decision_fn(structured_output)
    return tools.human_approval_step(structured_output, approve)


def process_lead(
    enquiry: str,
    use_llm: bool = True,
    decision_fn: Optional[Callable[[Dict], bool]] = None,
    settings: Optional[ModelSettings] = None,
    on_step: Optional[Callable[[str, Dict], None]] = None,
) -> Dict:
    """
    Full end-to-end entry point: process a lead and (optionally) run it
    through human approval.

    Returns a dict: {"output": <structured JSON>, "approval": <approval status or None>}
    """
    if use_llm:
        output = run_agent(enquiry, settings=settings, on_step=on_step)
    else:
        output = run_rule_based_pipeline(enquiry)

    approval = None
    if decision_fn is not None:
        approval = request_human_approval(output, decision_fn)

    return {"output": output, "approval": approval}
