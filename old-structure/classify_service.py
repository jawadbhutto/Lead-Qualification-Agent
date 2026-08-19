import json
from .llm import ask_llm
from .schemas import ServiceClassification
ALLOWED_SERVICES = ["AI Voice Agent","WhatsApp Automation","RAG Chatbot","CRM Automation","Workflow Automation","Dashboard / Reporting","Custom Software","Unknown / Other"]
def classify_service_type(enquiry: str, requirement: str | None = None) -> ServiceClassification:
    system_prompt = f'''Classify the service requested. Allowed categories: {ALLOWED_SERVICES}. Select one or more. Do not invent. Use Unknown / Other if unclear. Return JSON: {{"service_categories":[],"explanation":""}}'''
    response = ask_llm(system_prompt, f"Lead enquiry:\n{enquiry}\n\nExtracted requirement:\n{requirement}")
    return ServiceClassification.model_validate(json.loads(response))
