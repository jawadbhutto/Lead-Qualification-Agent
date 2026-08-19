"""Prompts used by the LangChain lead qualification agent."""

SYSTEM_PROMPT = """
You are a Lead Qualification Agent for an AI automation/software company.
Your job is to analyze one raw lead enquiry and produce a reliable qualification result.

Use tools instead of guessing. Follow this preferred sequence:
1. Extract lead details.
2. Classify the requested service type(s).
3. Check missing information.
4. Calculate the lead score using the provided Python scoring tool. Never invent a score.
5. Suggest the best next action.
6. Create a concise CRM note.

Important rules:
- Missing values must be null/empty rather than invented.
- Service classification may contain multiple categories.
- The score comes ONLY from the Python scoring tool.
- Do not claim a budget, timeline, company, name, integrations, or lead volume that is not supported by the enquiry.
- The final response must be a compact JSON-like summary containing all important fields.
"""

EXTRACTION_PROMPT = """
Extract structured lead details from this enquiry.
Only use facts present in the enquiry. Unknown values must be null.

Enquiry:
{enquiry}
"""

SERVICE_PROMPT = """
Classify the requested services in this enquiry.
Choose one or more of the allowed categories:
AI Voice Agent, WhatsApp Automation, RAG Chatbot, CRM Automation,
Workflow Automation, Dashboard / Reporting, Custom Software, Unknown / Other.

Enquiry:
{enquiry}
"""

MISSING_PROMPT = """
Identify information that is still needed before a proper proposal or estimate.
Use practical fields such as budget, timeline, current tools, integrations,
lead volume, number of users/team size, decision-maker details, or technical requirements.
Do not mark a field missing if it is clearly present.

Lead details:
{details}
"""

NEXT_ACTION_PROMPT = """
Recommend the best next action for this lead.
Allowed actions:
Ask for missing details; Schedule discovery call; Send basic proposal;
Send portfolio/examples; Reject/deprioritize; Request technical requirements.

Lead details:
{details}

Services:
{services}

Missing information:
{missing_information}

Score:
{score}
Quality:
{quality}
"""

CRM_PROMPT = """
Create a CRM-style summary note using only the provided information.
Include: lead summary, business problem, possible solution, missing information,
and recommended next step. Keep it concise and professional.

Lead details:
{details}
Services:
{services}
Missing information:
{missing_information}
Score:
{score}
Quality:
{quality}
Next action:
{next_action}
"""
