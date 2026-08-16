import json
from .llm import ask_llm
from .schemas import LeadDetails, CRMNote

def create_mock_crm_note(details: LeadDetails, service_categories: list[str], missing_information: list[str], lead_score: int, lead_quality: str, next_action: str) -> CRMNote:
    system_prompt = '''Create a concise CRM note containing lead/business summary, business problem, possible solution, missing information, and recommended next step. Use only supplied facts. Do not invent. Return JSON {"crm_note":""}.'''
    user_prompt = f"Lead details:\n{details.model_dump_json(indent=2)}\n\nServices:\n{service_categories}\n\nMissing information:\n{missing_information}\n\nScore:\n{lead_score}\n\nQuality:\n{lead_quality}\n\nNext action:\n{next_action}"
    return CRMNote.model_validate(json.loads(ask_llm(system_prompt, user_prompt)))
