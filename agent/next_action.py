import json
from .llm import ask_llm
from .schemas import LeadDetails, NextAction

def suggest_next_action(enquiry: str, details: LeadDetails, missing_information: list[str], lead_score: int) -> NextAction:
    system_prompt = '''Recommend exactly ONE best next action. 
    Allowed: Ask for missing details, Schedule discovery call, Send basic proposal, 
    Send portfolio/examples, Reject/deprioritize, Request technical requirements. 
    
    Return JSON {"recommended_next_action":"","reason":""}.'''
    user_prompt = f"Lead enquiry:\n{enquiry}\n\nLead details:\n{details.model_dump_json(indent=2)}\n\nMissing information:\n{missing_information}\n\nLead score:\n{lead_score}"
    return NextAction.model_validate(json.loads(ask_llm(system_prompt, user_prompt)))
