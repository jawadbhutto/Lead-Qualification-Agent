import json

from .llm import ask_llm
from .schemas import LeadDetails


SYSTEM_PROMPT = """
You are a lead information extraction assistant.

Your job is to extract important information from a business
lead enquiry.

IMPORTANT RULES:

1. Extract ONLY information explicitly mentioned in the enquiry.
2. NEVER invent information.
3. If information is unavailable, return null.
4. tools_or_integrations MUST ALWAYS be a JSON list.
5. If there is only one tool, still return it as a list.
6. If no tools are mentioned, return an empty list.
7. Return valid JSON only.

Required JSON fields:

{
    "lead_name": null,
    "company": null,
    "industry": null,
    "location": null,
    "requirement": null,
    "timeline": null,
    "budget": null,
    "tools_or_integrations": [],
    "lead_volume": null,
    "number_of_users": null,
    "decision_maker": null
}
"""


def _ensure_list(value):
    """
    Convert an LLM value into a list.

    Examples:

    "WhatsApp"
        -> ["WhatsApp"]

    ["WhatsApp", "CRM"]
        -> ["WhatsApp", "CRM"]

    None
        -> []

    ""
        -> []
    """

    if value is None:
        return []

    if isinstance(value, list):
        return value

    if isinstance(value, str):

        value = value.strip()

        if not value:
            return []

        # If the model returned comma-separated values
        if "," in value:
            return [
                item.strip()
                for item in value.split(",")
                if item.strip()
            ]

        return [value]

    return [str(value)]


def extract_lead_details(enquiry: str) -> LeadDetails:
    """
    Extract structured lead information from the enquiry.
    """

    user_prompt = f"""
Lead enquiry:

{enquiry}

Extract the requested fields.

Remember:
- tools_or_integrations MUST be a JSON list.
- Do not invent information.
- Return null when a field is unavailable.
"""

    response = ask_llm(
        system_prompt=SYSTEM_PROMPT,
        user_prompt=user_prompt
    )

    # Convert LLM JSON response to Python dictionary
    data = json.loads(response)

    # ------------------------------------------------
    # Normalize tools_or_integrations
    # ------------------------------------------------

    data["tools_or_integrations"] = _ensure_list(
        data.get("tools_or_integrations")
    )

    # ------------------------------------------------
    # Normalize other optional fields
    # ------------------------------------------------

    optional_fields = [
        "lead_name",
        "company",
        "industry",
        "location",
        "requirement",
        "timeline",
        "budget",
        "lead_volume",
        "number_of_users",
        "decision_maker",
    ]

    for field in optional_fields:

        if field not in data:
            data[field] = None

    # ------------------------------------------------
    # Validate using Pydantic
    # ------------------------------------------------

    return LeadDetails.model_validate(data)