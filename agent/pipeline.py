from .extract_lead_details import extract_lead_details
from .classify_service import classify_service_type
from .missing_information import check_missing_information
from .scoring import calculate_lead_score
from .next_action import suggest_next_action
from .crm_note import create_mock_crm_note
from .schemas import FinalLeadOutput

def run_agent(enquiry: str) -> FinalLeadOutput:
    details = extract_lead_details(enquiry)
    classification = classify_service_type(enquiry, details.requirement)
    missing = check_missing_information(enquiry, details)
    score = calculate_lead_score(details, classification.service_categories)
    action = suggest_next_action(enquiry, details, missing.missing_information, score.score)
    note = create_mock_crm_note(details, classification.service_categories, missing.missing_information, score.score, score.quality, action.recommended_next_action)
    return FinalLeadOutput(lead_name=details.lead_name, company=details.company, industry=details.industry, service_needed=", ".join(classification.service_categories), urgency=details.timeline, budget_available=details.budget, missing_information=missing.missing_information, lead_score=score.score, lead_quality=score.quality, recommended_next_action=action.recommended_next_action, crm_note=note.crm_note)
