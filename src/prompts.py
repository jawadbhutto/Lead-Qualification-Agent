"""
prompts.py
----------
Prompt templates for the LLM-reasoning parts of the agent.

Per the plan, the LLM is used for:
  - understanding the enquiry
  - extracting details (refining/confirming the rule-based extraction)
  - creating the CRM note (turning the tool outputs into a natural note)
  - explaining the next step in plain language

The LLM is explicitly NOT used for scoring, saving files, approval, or
validation - those stay as plain Python logic (see tools.py).
"""

AGENT_SYSTEM_PROMPT = """You are a lead-qualification assistant for a small AI automation \
agency. You help turn a raw client enquiry into a structured summary.

Rules you must always follow:
- Never invent information that is not stated or clearly implied in the enquiry.
- If a detail (name, company, budget, etc.) is not mentioned, use null - do not guess.
- Keep the tone factual and professional, like a real CRM note.
- Only use the tools you are given; do not perform lead scoring yourself, the \
scoring tool is the only source of truth for lead_score and lead_quality.
- Always finish by producing a single structured JSON object with exactly these \
keys: lead_name, company, industry, service_needed, urgency, budget_available, \
missing_information, lead_score, lead_quality, recommended_next_action, crm_note.
"""

EXTRACTION_USER_PROMPT_TEMPLATE = """Here is a lead enquiry:

\"\"\"{enquiry}\"\"\"

Here is what the rule-based extractor already found (for reference, it may be \
incomplete or imperfect):
{rule_based_extraction}

Please confirm or lightly refine this extraction. Respond with ONLY a JSON object \
with these keys: lead_name, company, industry, location, requirement, timeline, \
budget. Use null for anything not clearly stated. Do not add commentary.
"""

CRM_NOTE_USER_PROMPT_TEMPLATE = """Write a short (2-4 sentence) CRM note for this lead, \
in a factual, professional tone, based only on the following facts. Do not add any \
detail that isn't listed below.

Industry: {industry}
Services requested: {service_needed}
Urgency: {urgency}
Budget: {budget_available}
Missing information: {missing_information}
Lead score: {lead_score} ({lead_quality})
Recommended next action: {recommended_next_action}

Respond with ONLY the CRM note text, no preamble, no quotation marks.
"""

NEXT_STEP_EXPLANATION_PROMPT_TEMPLATE = """In one short sentence, explain to a (human) \
salesperson why "{recommended_next_action}" is the right next step for this lead, \
given a lead score of {lead_score} ({lead_quality}) and missing information: \
{missing_information}. Respond with ONLY that one sentence.
"""
