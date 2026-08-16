import json
from .llm import ask_llm
from .schemas import LeadDetails, MissingInformation
POTENTIAL_FIELDS = ["Lead name","Company name","Budget range","Current CRM or communication tools","Expected lead volume","Required integrations","Number of users","Decision-maker details","Technical requirements"]
def check_missing_information(enquiry: str, details: LeadDetails) -> MissingInformation:
    system_prompt = """Identify information still needed before a reliable proposal or estimate. Do not list fields clearly provided. Return concise field names and valid JSON: {\"missing_information\":[]}."""
    user_prompt = f"Potential fields:\n{POTENTIAL_FIELDS}\n\nOriginal enquiry:\n{enquiry}\n\nExtracted details:\n{details.model_dump_json(indent=2)}"
    return MissingInformation.model_validate(json.loads(ask_llm(system_prompt, user_prompt)))
